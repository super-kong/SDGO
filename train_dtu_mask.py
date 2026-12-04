#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
import torchvision
from random import randint
from utils.loss_utils import l1_loss, ssim
from fused_ssim import fused_ssim as fast_ssim
from gaussian_renderer import render_fastgs, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, SDGOParams
from torchvision.utils import save_image
from torch import nn
import copy

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False
from utils.fast_utils import compute_gaussian_score_fastgs, sampling_cameras
from scene.sdgo_topology import SDGOTopology
import random


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, sdgo=None):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    sdgo_cfg = sdgo
    sdgo_on = sdgo_cfg is not None and bool(getattr(sdgo_cfg, "sdgo_enable", False))
    sdgo_topology = SDGOTopology(gaussians, sdgo_cfg) if sdgo_on else None
    if sdgo_on:
        print("[SDGO] SDBD/SEGS/SCP enabled; FastGS densification and final prune are bypassed.")

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    optim_start = torch.cuda.Event(enable_timing=True)
    optim_end = torch.cuda.Event(enable_timing=True)
    total_time = 0.0

    test_imgs_dir = os.path.join(dataset.model_path, "test_imgs/")
    os.makedirs(test_imgs_dir, exist_ok=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    bg_mask = None
    loss_accum = 0
    pseudo_stack = None
    for iteration in range(first_iter, opt.iterations + 1):
        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        gt_image = viewpoint_cam.original_image.cuda()

        # ===================== DTU Mask 核心修改 =====================
        # 加载DTU数据集的掩码（屏蔽背景，仅保留物体区域）
        if hasattr(viewpoint_cam, 'gt_alpha_mask'):
            mask = viewpoint_cam.gt_alpha_mask.cuda().unsqueeze(0)  # [1, H, W]
        else:
            mask = None
        # ============================================================

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        render_pkg = render_fastgs(viewpoint_cam, gaussians, pipe, bg, opt.mult, is_train=True, iteration=iteration)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], \
        render_pkg["visibility_filter"], render_pkg["radii"]

        # ===================== 带Mask的损失计算（DTU专用） =====================
        if mask is not None:
            # 仅在Mask有效区域计算Loss（DTU核心）
            image = image * mask
            gt_image = gt_image * mask

        Ll1 = l1_loss(image, gt_image)
        ssim_value = fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        loss = Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        if sdgo_topology is not None:
            loss = (loss +
                    float(sdgo_cfg.sdgo_lambda_s) * sdgo_topology.structural_loss() +
                    float(sdgo_cfg.sdgo_lambda_r) * sdgo_topology.redundancy_loss())
        # ======================================================================

        loss.backward()
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            if iteration > opt.densify_from_iter:
                loss_accum += loss.clone().detach().item()

            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            iter_time = iter_start.elapsed_time(iter_end)
            # 修复：原代码参数传参错误
            training_report(dataset, tb_writer, iteration, loss, l1_loss, iter_time, testing_iterations, scene,
                            render_fastgs, (pipe, background, opt.mult))
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            optim_start.record()
            if sdgo_topology is not None:
                start = int(sdgo_cfg.sdgo_start_iter)
                end = int(sdgo_cfg.sdgo_end_iter)
                interval = max(int(sdgo_cfg.sdgo_interval), 1)
                if start <= iteration <= end and (iteration - start) % interval == 0:
                    train_views = scene.getTrainCameras().copy()
                    info = sdgo_topology.update(iteration, train_views, pipe,
                                                background, opt.mult)
                    print("\n[SDGO iter {}] budget={} splits={} merge_groups={} "
                          "merges={} pruned={} gaussians={}".format(
                              iteration, info["budget"], info["splits"],
                              info["merge_groups"], info["merges"],
                              info["pruned"], info["gaussians"]))
            else:
                if iteration < opt.densify_until_iter:
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter],
                                                                         radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                    if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                        size_threshold = None
                        my_viewpoint_stack = scene.getTrainCameras().copy()
                        camlist = sampling_cameras(my_viewpoint_stack)

                        # The multiview consistent densification of fastgs
                        importance_score, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt,
                                                                                        DENSIFY=True)
                        gaussians.densify_and_prune_fastgs(max_screen_size=size_threshold,
                                                           min_opacity=0.005,
                                                           extent=scene.cameras_extent,
                                                           radii=radii,
                                                           args=opt,
                                                           importance_score=importance_score,
                                                           pruning_score=pruning_score)

                    if iteration % opt.opacity_reset_interval == 0 or (
                            dataset.white_background and iteration == opt.densify_from_iter):
                        gaussians.reset_opacity()

                if iteration % 8000 == 0:
                    my_viewpoint_stack = scene.getTrainCameras().copy()
                    camlist = sampling_cameras(my_viewpoint_stack)

                    _, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt)
                    gaussians.final_prune_fastgs(min_opacity=0.1, pruning_score=pruning_score)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                if iteration % 16 == 0:
                    gaussians.shoptimizer.step()
                    gaussians.shoptimizer.zero_grad(set_to_none=True)

            optim_end.record()
            torch.cuda.synchronize()
            optim_time = optim_start.elapsed_time(optim_end)
            total_time += (iter_time + optim_time) / 1e3

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), dataset.model_path + "/chkpnt" + str(iteration) + ".pth")

    # 保存训练时间
    scene_name = os.path.basename(dataset.model_path)
    time_file_path = os.path.join(dataset.model_path, f"train_time.txt")

    with open(time_file_path, "w", encoding="utf-8") as f:
        f.write(f"{scene_name} training time: {total_time:.4f}")

    print(f"Gaussian number: {gaussians._xyz.shape[0]}")
    print(f"Training time: {total_time}")


def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


# 修复：原函数参数名错误（第一参数应为 dataset，而非 args）
def training_report(dataset, tb_writer, iteration, loss, l1_loss, elapsed, testing_iterations, scene: Scene, renderFunc,
                    renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                              {'name': 'train',
                               'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in
                                           range(len(scene.getTrainCameras()))]})

        for config in validation_configs:
            render_path = os.path.join(dataset.model_path, config['name'], "ours_{}".format(iteration), "renders")
            gts_path = os.path.join(dataset.model_path, config['name'], "ours_{}".format(iteration), "gt")
            os.makedirs(render_path, exist_ok=True)
            os.makedirs(gts_path, exist_ok=True)
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs)
                    image = render_pkg["render"]
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)

                    # ===================== DTU测试集也应用Mask =====================
                    if hasattr(viewpoint, 'gt_alpha_mask'):
                        mask = viewpoint.gt_alpha_mask.cuda().unsqueeze(0)
                        image = image * mask
                        gt_image = gt_image * mask
                    # ============================================================

                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name),
                                             image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_traint".format(viewpoint.image_name),
                                                 gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    torchvision.utils.save_image(image, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
                    torchvision.utils.save_image(gt_image, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    sp = SDGOParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[10000, ])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[10000])
    parser.add_argument("--quiet", action='store_true')
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations,
             args.checkpoint_iterations, args.start_checkpoint, args.debug_from, sp.extract(args))

    print("\nTraining complete.")

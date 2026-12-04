#!/usr/bin/env bash
# SDGO (Structure-Aware Dynamic Gaussian Optimization) training entry point.
#
# Prerequisite: rebuild the rasterizer extension once, because the SDGO
# replay adds per-Gaussian statistics and the expected-depth map:
#   cd submodules/diff-gaussian-rasterization_fastgs && pip install -e . && cd ../..
#   (also rebuild submodules/fused-ssim and submodules/simple-knn if needed)
#
# Paper defaults are already encoded in SDGOParams; this script only sets the
# 30k-iteration schedule and the LLFF three-view / quarter-resolution protocol.

set -e

TIME_TAG="${TIME_TAG:-sdgo_run1}"
SCENES=("fern" "flower" "fortress" "horns" "leaves" "orchids" "room" "trex")
BASE_PATH="output/${TIME_TAG}/llff3_sdgo"
DATA_ROOT="${DATA_ROOT:-./datasets/nerf_llff_data}"

COMMON_ARGS="--eval --n_views 3 -r 4 --iterations 30000 \
  --position_lr_max_steps 30000 --densify_until_iter 15000 \
  --test_iterations 30000 --save_iterations 30000 \
  --sdgo_enable --sdgo_interval 250 --sdgo_start_iter 500 \
  --sdgo_end_iter 15000 --sdgo_seed 0"

for scene in "${SCENES[@]}"; do
    echo "=== SDGO training: ${scene} ==="
    python train.py -s "${DATA_ROOT}/${scene}" -m "${BASE_PATH}/${scene}" ${COMMON_ARGS}
    python render.py -m "${BASE_PATH}/${scene}" -r 4
    python metrics.py -m "${BASE_PATH}/${scene}"
done

python stat_metrics.py --root_dir "${BASE_PATH}" --output_file "${BASE_PATH}/metrics_summary.txt"

# Baseline comparison: same data, original Fast-DropGaussian density control.
# Simply omit --sdgo_enable (all original FastGS options remain untouched).
#
# DTU (masked loss) uses the same switch on the dedicated entry point:
#   python train_dtu_mask.py -s <dtu_scan> -m <out> --eval --n_views 3 \
#     --iterations 30000 --sdgo_enable --sdgo_interval 250 \
#     --sdgo_start_iter 500 --sdgo_end_iter 15000
# (see scripts/train_dtu.sh for the scene list and the original arguments)

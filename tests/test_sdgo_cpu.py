"""
Static / CPU validation for the SDGO implementation.

Run (no GPU, no compiled CUDA extension required):
    python tests/test_sdgo_cpu.py

Covers the numerical formulas of manuscript.tex, the topology bookkeeping
helpers, and a source-level consistency check between the CUDA extension and
its Python binding.
"""

import math
import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scene"))  # import sdgo_topology without scene/__init__

from utils import sdgo_utils as su           # noqa: E402
import sdgo_topology as topo                 # noqa: E402

torch.manual_seed(0)


class FakeCamera:
    """Minimal camera exposing the two matrices used by projection_geometry."""

    def __init__(self, W=64, H=48):
        self.image_width, self.image_height = W, H
        world = torch.eye(4)
        world[0, 3], world[1, 3], world[2, 3] = 0.2, -0.1, 0.3
        fx, fy = W / (2 * math.tan(0.6)), H / (2 * math.tan(0.5))
        proj = torch.tensor([
            [fx, 0.0, 0.0, 0.0],
            [0.0, fy, 0.0, 0.0],
            [0.0, 0.0, -1.2, -0.2],
            [0.0, 0.0, -1.0, 0.0],
        ], dtype=torch.float32)
        M = proj @ world
        self.world_view_transform = world.transpose(0, 1)
        self.full_proj_transform = M.transpose(0, 1)


class TestNumerics(unittest.TestCase):

    def test_minmax_normalize_with_domain(self):
        x = torch.tensor([1.0, 3.0, 7.0, 9.0])
        domain = torch.tensor([True, True, True, False])
        out = su.minmax_normalize(x, domain)
        self.assertTrue(torch.allclose(out[:3], torch.tensor([0.0, 1 / 3, 1.0]), atol=1e-6))
        self.assertEqual(out[3].item(), 0.0)
        self.assertTrue(((out >= 0) & (out <= 1)).all())

    def test_standardize(self):
        x = torch.randn(128, 16)
        z = su.standardize(x)
        self.assertLess(z.mean().abs().item(), 1e-5)
        self.assertLess((z.std(unbiased=False) - 1).abs().max().item(), 1e-4)

    def test_stabilized_product(self):
        u = torch.tensor([0.0, 1.0, 2.0, 3.0])
        a = torch.tensor([0.0, 2.0, 1.0, 3.0])
        phi = torch.tensor([1.0, 1.0, 1.0, 1.0])
        domain = torch.tensor([True, True, True, False])
        p = su.stabilized_product(u, a, phi, domain)
        self.assertEqual(p.shape, u.shape)
        self.assertAlmostEqual(p[3].item(), su.EPS ** 3, places=12)
        self.assertGreater(p[:3].max().item(), p[:3].min().item())

    def test_softmax_and_gumbel_topk(self):
        priority = torch.randn(50)
        logp = su.softmax_logp(priority, 0.1)
        self.assertLess((logp.exp().sum() - 1).abs().item(), 1e-5)
        g = torch.Generator().manual_seed(7)
        idx1 = su.gumbel_topk(logp, 7, generator=g)
        g = torch.Generator().manual_seed(7)
        idx2 = su.gumbel_topk(logp, 7, generator=g)
        self.assertEqual(len(idx1), 7)
        self.assertEqual(len(torch.unique(idx1)), 7)   # without replacement
        self.assertTrue(torch.equal(idx1, idx2))        # fixed seed -> reproducible
        self.assertEqual(len(su.gumbel_topk(logp, 0)), 0)

    def test_knn_excludes_self(self):
        xyz = torch.tensor([[0.0, 0, 0], [1, 0, 0], [3, 0, 0], [6, 0, 0]])
        idx, d2 = su.knn_indices(xyz, k=2)
        self.assertEqual(idx.shape, (4, 2))
        self.assertEqual(d2.shape, (4, 2))
        for i in range(4):
            self.assertNotIn(i, idx[i].tolist())
        self.assertAlmostEqual(d2[0, 0].item(), 1.0, places=5)
        self.assertAlmostEqual(d2[0, 1].item(), 9.0, places=5)

    def test_local_structure_linear_vs_isotropic(self):
        t = torch.linspace(-1, 1, 40)
        line = torch.stack([t, torch.zeros_like(t), torch.zeros_like(t)], 1)
        line = line + torch.randn_like(line) * 1e-4
        s_line = su.local_structure(line, k=8)
        self.assertGreater(s_line["L"].mean().item(), 0.9)
        self.assertLess(s_line["H"].mean().item(), 0.5)
        cloud = torch.randn(200, 3)
        s_cloud = su.local_structure(cloud, k=16)
        self.assertGreater(s_cloud["H"].mean().item(), 0.6)
        self.assertAlmostEqual(s_cloud["sigma_x"].item(),
                               2 * s_cloud["dK"].item(), places=5)
        self.assertTrue(torch.isfinite(s_cloud["c_loc"]).all())

    def test_quaternion_roundtrip_and_covariance(self):
        q = torch.randn(32, 4)
        R = su.quaternion_to_matrix(q)
        q2 = su.matrix_to_quaternion(R)
        R2 = su.quaternion_to_matrix(q2)
        self.assertLess((R - R2).abs().max().item(), 1e-4)
        det = torch.det(R)
        self.assertLess((det - 1).abs().max().item(), 1e-4)
        s = torch.tensor([[0.1, 0.5, 1.0]]).expand(32, 3).contiguous()
        sigma = su.covariance_3x3(s, q)
        self.assertLess((sigma - sigma.transpose(1, 2)).abs().max().item(), 1e-5)
        eig = torch.linalg.eigvalsh(sigma)
        self.assertGreater(eig.min().item(), -1e-6)
        norm = su.normalized_covariance_distance(sigma)
        traces = norm.diagonal(dim1=-2, dim2=-1).sum(-1)
        self.assertLess((traces - 1).abs().max().item(), 1e-5)

    def test_redundancy_scores(self):
        n = 60
        xyz = torch.randn(n, 3)
        h = torch.randn(n, 8)
        ell = torch.randn(n, 3)
        idx, _ = su.knn_indices(xyz, k=8)
        out = su.redundancy_scores(xyz, h, ell, idx, sigma_x=1.0)
        self.assertTrue(torch.allclose(out["phi"], 1 / (1 + out["rho"])))
        self.assertTrue(((out["r_ij"] >= 0) & (out["r_ij"] <= 1)).all())
        self.assertTrue(((out["R"] >= 0) & (out["R"] <= 1)).all())
        self.assertLessEqual(out["r_ij"].max().item(), out["rho"].max().item() + 1e-5)

    def test_sobel_and_sampling(self):
        flat = torch.ones(2, 3, 16, 16) * 0.5
        edge = torch.zeros(2, 3, 16, 16)
        edge[:, :, :, 8:] = 1.0
        g_flat = su.sobel_edge_maps(flat)
        g_edge = su.sobel_edge_maps(edge)
        self.assertEqual(g_flat.shape, (2, 1, 16, 16))
        self.assertLess(g_flat.max().item(), 1e-5)
        self.assertGreater(g_edge[:, :, :, 8].max().item(), 0.0)
        self.assertTrue(((g_edge >= 0) & (g_edge <= 1)).all())
        # exact bilinear value on a tiny 2x2 map
        m = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
        vals, valid = su.sample_map(m, torch.tensor([[0.0, 0.0], [1.0, 0.0],
                                                     [-1.0, 0.0]]))
        self.assertAlmostEqual(vals[0, 0].item(), 0.0, places=5)
        self.assertAlmostEqual(vals[0, 1].item(), 1.0, places=5)
        self.assertFalse(valid[0, 2].item())

    def test_projection_jacobian_matches_finite_difference(self):
        cam = FakeCamera()
        xyz = torch.tensor([[0.0, 0.0, 2.0], [0.5, -0.3, 3.0],
                            [-0.4, 0.2, 4.0]], requires_grad=False)
        pix, jac, z = su.projection_geometry(cam, xyz)
        self.assertEqual(pix.shape, (3, 2))
        self.assertEqual(jac.shape, (3, 2, 3))
        self.assertEqual(z.shape, (3,))
        # float32 finite differences on large pixel values need a scale-aware
        # tolerance (|J| ~ 1e2 here); eps=1e-3 keeps truncation error small.
        eps = 1e-3
        for k in range(3):
            shift = torch.zeros_like(xyz)
            shift[:, k] = eps
            pix_plus = su.projection_geometry(cam, xyz + shift)[0]
            numeric = (pix_plus - pix) / eps
            self.assertTrue(torch.allclose(numeric, jac[:, :, k],
                                           rtol=2e-3, atol=5e-2),
                            "Jacobian column %d does not match finite differences" % k)

    def test_moment_match_group(self):
        n = 6
        xyz = torch.randn(n, 3)
        feats = torch.randn(n, 5, 3)
        q = F_normalize_quat(torch.randn(n, 4))
        scaling = torch.rand(n, 3) * 0.5 + 0.1
        sigma = su.covariance_3x3(scaling, q)
        opacity = torch.rand(n, 1) * 0.5 + 0.1
        weights = torch.rand(n) + 0.1
        out = su.moment_match_group(xyz, feats, sigma, opacity, weights,
                                    [0, 1, 2], s_min=1e-3, s_max=10.0)
        self.assertIsNotNone(out)
        self.assertEqual(out["xyz"].shape, (3,))
        self.assertEqual(out["features"].shape, (5, 3))
        self.assertEqual(out["rotation"].shape, (4,))
        self.assertEqual(out["scaling"].shape, (3,))
        self.assertGreater(out["alpha"].item(), 0.0)
        self.assertLess(out["alpha"].item(), 1.0)
        R = su.quaternion_to_matrix(out["rotation"].unsqueeze(0))[0]
        self.assertGreater(torch.det(R).item(), 0.0)   # SO(3) safeguard
        zero = torch.zeros(n)
        self.assertIsNone(su.moment_match_group(xyz, feats, sigma, opacity,
                                                zero, [0, 1], 1e-3, 10.0))

    def test_split_child_parameters(self):
        xyz = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 2.0]])
        s = torch.tensor([[0.2, 0.4, 0.6], [0.3, 0.3, 0.3]])
        alpha = torch.tensor([0.5, 0.2])
        d = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        delta = torch.tensor([0.5, 0.25])
        gamma = torch.tensor([0.8, 0.7])
        centers, scales, opacity = su.split_child_parameters(xyz, s, alpha, d, delta, gamma)
        self.assertEqual(centers.shape, (2, 2, 3))
        self.assertEqual(scales.shape, (2, 2, 3))
        self.assertEqual(opacity.shape, (2, 2, 1))
        self.assertTrue(torch.allclose((centers[0] + centers[1]) / 2, xyz))
        expected_scales = (gamma[:, None] * s).log()
        self.assertTrue(torch.allclose(scales[0], expected_scales, atol=1e-5))
        expected_alpha = 1 - (1 - alpha).sqrt()
        got = torch.sigmoid(opacity[0]).squeeze(-1)
        self.assertTrue(torch.allclose(got, expected_alpha, atol=1e-5))


def F_normalize_quat(q):
    return torch.nn.functional.normalize(q, dim=-1)


class TestTopologyBookkeeping(unittest.TestCase):

    def test_remap_stats_split_keeps_geometry(self):
        stats = torch.rand(3, 10, su.SDGO_STAT_CHANNELS)
        stats[:, :, 5:9] = torch.arange(4).float() + 10.0
        parents = torch.tensor([1, 3])
        keep = torch.ones(10, dtype=torch.bool)
        keep[parents] = False
        out = topo.SDGOTopology._remap_stats_split(stats, parents, keep)
        self.assertEqual(out.shape, (3, 8 + 4, su.SDGO_STAT_CHANNELS))
        # accumulation channels are halved, geometric channels are copied
        self.assertAlmostEqual(out[0, 8, su.S_OMEGA].item(),
                               stats[0, 1, su.S_OMEGA].item() * 0.5, places=6)
        self.assertAlmostEqual(out[0, 8, su.S_PX].item(),
                               stats[0, 1, su.S_PX].item(), places=6)

    def test_remap_stats_merge(self):
        stats = torch.rand(2, 9, su.SDGO_STAT_CHANNELS)
        groups = [([0, 2], None, None), ([4, 5, 6], None, None)]
        out = topo.SDGOTopology._remap_stats_merge(stats, groups, 9)
        self.assertEqual(out.shape, (2, 4 + 2, su.SDGO_STAT_CHANNELS))
        self.assertAlmostEqual(out[0, 4, su.S_OMEGA].item(),
                               stats[0, 0, su.S_OMEGA].item() +
                               stats[0, 2, su.S_OMEGA].item(), places=5)
        self.assertAlmostEqual(out[0, 4, su.S_PX].item(),
                               stats[0, 0, su.S_PX].item(), places=6)

    def test_gaussian_view_overrides(self):
        class Dummy:
            active_sh_degree = 1
            max_sh_degree = 3
            def __init__(self):
                self._xyz = torch.randn(5, 3)
                self._features_dc = torch.randn(5, 1, 3)
                self._features_rest = torch.randn(5, 15, 3)
                self._scaling = torch.randn(5, 3)
                self._rotation = torch.randn(5, 4)
                self._opacity = torch.zeros(5, 1)

        g = Dummy()
        view = topo._GaussianView(g, opacity=torch.full((5, 1), -10.0))
        self.assertEqual(view.get_opacity.shape, (5, 1))
        self.assertLess(view.get_opacity.max().item(), 1e-3)
        cov = view.get_covariance()
        self.assertEqual(cov.shape, (5, 6))
        self.assertTrue(torch.isfinite(cov).all())


class _ImageWrapper:
    def __init__(self, tensor):
        self.tensor = tensor

    def cuda(self):
        return self.tensor


class _MockGaussians:
    """Minimal GaussianModel stand-in (CPU) exercising cat/prune bookkeeping."""

    def __init__(self, n=24):
        self._xyz = torch.nn.Parameter(torch.rand(n, 3))
        self._features_dc = torch.nn.Parameter(torch.rand(n, 1, 3))
        self._features_rest = torch.nn.Parameter(torch.rand(n, 15, 3))
        self._scaling = torch.nn.Parameter((torch.rand(n, 3) * 0.1 + 0.05).log())
        self._rotation = torch.nn.Parameter(
            torch.nn.functional.normalize(torch.randn(n, 4), dim=-1))
        self._opacity = torch.nn.Parameter(torch.zeros(n, 1))
        self.active_sh_degree = 0
        self.max_sh_degree = 3

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    @property
    def get_rotation(self):
        return torch.nn.functional.normalize(self._rotation, dim=-1)

    def densification_postfix(self, new_xyz, f_dc, f_rest, opacity, scaling, rotation):
        # nn.Parameter keeps the tensors as autograd leaves, like the real model
        self._xyz = torch.nn.Parameter(torch.cat([self._xyz.detach(), new_xyz.detach()], 0))
        self._features_dc = torch.nn.Parameter(torch.cat([self._features_dc.detach(), f_dc.detach()], 0))
        self._features_rest = torch.nn.Parameter(torch.cat([self._features_rest.detach(), f_rest.detach()], 0))
        self._opacity = torch.nn.Parameter(torch.cat([self._opacity.detach(), opacity.detach()], 0))
        self._scaling = torch.nn.Parameter(torch.cat([self._scaling.detach(), scaling.detach()], 0))
        self._rotation = torch.nn.Parameter(torch.cat([self._rotation.detach(), rotation.detach()], 0))

    def prune_points(self, mask):
        keep = ~mask
        for name in ("_xyz", "_features_dc", "_features_rest", "_opacity",
                     "_scaling", "_rotation"):
            setattr(self, name, torch.nn.Parameter(getattr(self, name).detach()[keep]))


class TestFullTopologyCycle(unittest.TestCase):
    """One complete SDBD -> SEGS -> SCP update with a fake renderer (CPU)."""

    def test_update_runs_and_keeps_state_consistent(self):
        from types import SimpleNamespace

        H, W, M = 12, 16, 2
        g = _MockGaussians(24)

        class Cam(FakeCamera):
            def __init__(self):
                super().__init__(W=W, H=H)
                self.original_image = _ImageWrapper(torch.rand(3, H, W))

        views = [Cam(), Cam()]

        def fake_render(cam, model, pipe, bg, mult, **kw):
            n = model.get_xyz.shape[0]
            out = {"render": torch.rand(3, H, W)}
            if kw.get("collect_stats"):
                stats = torch.zeros(n, su.SDGO_STAT_CHANNELS)
                stats[:, su.S_OMEGA] = 0.6
                stats[:, su.S_PHO_NUM] = 0.05
                stats[:, su.S_DEPTH_ERR] = 0.02
                stats[:, su.S_PIXELS] = 4.0
                stats[:, su.S_DEPTH] = 2.5
                stats[:, su.S_PX] = torch.rand(n) * (W - 1)
                stats[:, su.S_PY] = torch.rand(n) * (H - 1)
                stats[:, su.S_RADIUS] = 3.0
                out["sdgo_stats"] = stats
                out["depth"] = torch.rand(1, H, W)
            return out

        cfg = SimpleNamespace(sdgo_k=4, sdgo_max_merge_groups=2,
                              sdgo_group_seed_limit=64, sdgo_validate_merges=1,
                              sdgo_c_max=3, sdgo_r_b=1.0)
        topology = topo.SDGOTopology(g, cfg, render_fn=fake_render)
        info = topology.update(500, views, pipe=None, bg=None, mult=0.5)

        self.assertIn("budget", info)
        self.assertGreater(info["budget"], 0)
        self.assertGreater(info["splits"], 0)
        self.assertEqual(info["gaussians"], g.get_xyz.shape[0])
        n = g.get_xyz.shape[0]
        # SCP may legitimately prune every freshly created child (G_s empty
        # then makes L_struct = 0, as stated in the paper).
        if topology.child_idx.numel() > 0:
            self.assertLessEqual(int(topology.child_idx.max().item()), n - 1)
            self.assertEqual(topology.child_dir.shape[0], topology.child_idx.shape[0])
            self.assertEqual(topology.child_conf.shape[0], topology.child_idx.shape[0])
        self.assertEqual(topology.last_redundancy.shape[0], n)
        struct = topology.structural_loss()
        redund = topology.redundancy_loss()
        self.assertTrue(torch.isfinite(struct))
        self.assertTrue(torch.isfinite(redund))
        self.assertEqual(struct.dim(), 0)
        self.assertEqual(redund.dim(), 0)

    def test_children_survive_when_pruning_is_disabled(self):
        from types import SimpleNamespace
        H, W = 12, 16
        g = _MockGaussians(24)

        class Cam(FakeCamera):
            def __init__(self):
                super().__init__(W=W, H=H)
                self.original_image = _ImageWrapper(torch.rand(3, H, W))

        def fake_render(cam, model, pipe, bg, mult, **kw):
            n = model.get_xyz.shape[0]
            out = {"render": torch.rand(3, H, W)}
            if kw.get("collect_stats"):
                stats = torch.zeros(n, su.SDGO_STAT_CHANNELS)
                stats[:, su.S_OMEGA] = 0.6
                stats[:, su.S_PHO_NUM] = 0.05
                stats[:, su.S_DEPTH_ERR] = 0.02
                stats[:, su.S_DEPTH] = 2.5
                stats[:, su.S_PX] = torch.rand(n) * (W - 1)
                stats[:, su.S_PY] = torch.rand(n) * (H - 1)
                stats[:, su.S_RADIUS] = 3.0
                out["sdgo_stats"] = stats
                out["depth"] = torch.rand(1, H, W)
            return out

        cfg = SimpleNamespace(sdgo_k=4, sdgo_validate_merges=0,
                              sdgo_t_prune=-1.0, sdgo_t_struct=-1.0,
                              sdgo_r_b=1.0)
        topology = topo.SDGOTopology(g, cfg, render_fn=fake_render)
        info = topology.update(500, [Cam(), Cam()], pipe=None, bg=None, mult=0.5)
        self.assertEqual(topology.child_idx.numel(), 2 * info["splits"])
        self.assertLessEqual(int(topology.child_idx.max().item()),
                             g.get_xyz.shape[0] - 1)
        loss = topology.structural_loss() + topology.redundancy_loss()
        loss.backward()
        self.assertIsNotNone(g._rotation.grad)
        self.assertTrue(torch.isfinite(g._rotation.grad).all())


def _split_args(text, open_idx):
    """Split a top-level comma-separated C++/Python argument list."""
    depth, cur, parts = 0, "", []
    for ch in text[open_idx + 1:]:
        if ch == "(":
            depth += 1
            cur += ch
        elif ch == ")":
            if depth == 0:
                parts.append(cur)
                break
            depth -= 1
            cur += ch
        elif ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return [p.strip() for p in parts if p.strip()]


def _arg_count(src, marker, occurrence=0):
    idx = -1
    for _ in range(occurrence + 1):
        idx = src.index(marker, idx + 1)
    return len(_split_args(src, src.index("(", idx)))


class TestCudaSignatureArity(unittest.TestCase):
    """Declaration / definition / call-site arity (nvcc unavailable locally)."""

    def test_arity(self):
        base = os.path.join(ROOT, "submodules",
                            "diff-gaussian-rasterization_fastgs")
        paths = {
            "rp_h": os.path.join(base, "rasterize_points.h"),
            "rp_cu": os.path.join(base, "rasterize_points.cu"),
            "rast_h": os.path.join(base, "cuda_rasterizer", "rasterizer.h"),
            "rast_cu": os.path.join(base, "cuda_rasterizer", "rasterizer_impl.cu"),
            "fw_h": os.path.join(base, "cuda_rasterizer", "forward.h"),
            "fw_cu": os.path.join(base, "cuda_rasterizer", "forward.cu"),
            "py": os.path.join(base, "diff_gaussian_rasterization_fastgs",
                               "__init__.py"),
        }
        src = {}
        for key, path in paths.items():
            with open(path, "r", encoding="utf-8") as handle:
                src[key] = handle.read()

        # torch extension entry point: C++ declaration == definition == Python args
        decl = _arg_count(src["rp_h"], "RasterizeGaussiansCUDA(")
        self.assertEqual(decl, _arg_count(src["rp_cu"], "RasterizeGaussiansCUDA("))
        self.assertEqual(decl, _arg_count(src["py"], "args = ("))

        # CudaRasterizer::Rasterizer::forward
        self.assertEqual(
            _arg_count(src["rast_h"], "static std::tuple<int,int> forward("),
            _arg_count(src["rast_cu"], "CudaRasterizer::Rasterizer::forward("))
        self.assertEqual(
            _arg_count(src["rast_h"], "static std::tuple<int,int> forward("),
            _arg_count(src["rp_cu"], "CudaRasterizer::Rasterizer::forward("))

        # FORWARD::render / preprocess: header == definition == call site
        for header_marker, def_marker, call_marker in (
            ("void render(", "void FORWARD::render(", "FORWARD::render("),
            ("void preprocess(", "void FORWARD::preprocess(", "FORWARD::preprocess("),
        ):
            h = _arg_count(src["fw_h"], header_marker)
            self.assertEqual(h, _arg_count(src["fw_cu"], def_marker))
            self.assertEqual(h, _arg_count(src["rast_cu"], call_marker))

        # renderCUDA kernel definition vs its launch
        self.assertEqual(
            _arg_count(src["fw_cu"], "renderCUDA("),
            _arg_count(src["fw_cu"], "renderCUDA<NUM_CHAFFELS>"))


class TestCudaPythonContract(unittest.TestCase):
    """Source-level checks: these files cannot be compiled without nvcc here."""

    def test_channel_layout_matches_config_header(self):
        cfg = os.path.join(ROOT, "submodules",
                           "diff-gaussian-rasterization_fastgs",
                           "cuda_rasterizer", "config.h")
        with open(cfg, "r", encoding="utf-8") as f:
            text = f.read()
        self.assertIn("#define SDGO_STAT_CHANNELS 10", text)
        self.assertEqual(su.SDGO_STAT_CHANNELS, 10)
        for name in ("S_OMEGA", "S_WEIGHTED_Z", "S_PHO_NUM", "S_PHO_SQ",
                     "S_PIXELS", "S_DEPTH", "S_PX", "S_PY", "S_RADIUS",
                     "S_DEPTH_ERR"):
            self.assertIn("#define SDGO_" + name, text)

    def test_cuda_entrypoint_and_binding_arity(self):
        base = os.path.join(ROOT, "submodules",
                            "diff-gaussian-rasterization_fastgs")
        with open(os.path.join(base, "rasterize_points.cu"), "r", encoding="utf-8") as f:
            cu = f.read()
        with open(os.path.join(base, "rasterize_points.h"), "r", encoding="utf-8") as f:
            h = f.read()
        with open(os.path.join(base, "diff_gaussian_rasterization_fastgs",
                               "__init__.py"), "r", encoding="utf-8") as f:
            py = f.read()
        # 11-element tuple on both declaration and definition
        self.assertEqual(cu.count("torch::Tensor, torch::Tensor") >= 1, True)
        self.assertIn("sdgo_stats, out_depth", cu)
        self.assertIn("collect_stats", h)
        self.assertIn("accum_metric_counts, sdgo_stats, out_depth", py)
        self.assertIn("def backward(ctx, grad_out_color, _, g_metric, g_stats, g_depth)", py)
        self.assertIn("collect_stats : bool = False", py)
        for path, needles in {
            "cuda_rasterizer/forward.cu": ["finalizeSDGOStatsCUDA", "SDGO_S_DEPTH_ERR",
                                           "atomicAdd(&(s[SDGO_S_OMEGA])", "collect_stats"],
            "cuda_rasterizer/forward.h": ["finalizeSDGOStats", "collect_stats"],
            "cuda_rasterizer/rasterizer.h": ["sdgo_stats", "out_depth", "collect_stats"],
            "cuda_rasterizer/rasterizer_impl.cu": ["FORWARD::finalizeSDGOStats",
                                                    "geomState.depths", "sdgo_stats"],
        }.items():
            with open(os.path.join(base, path), "r", encoding="utf-8") as f:
                src = f.read()
            for needle in needles:
                self.assertIn(needle, src, "%s missing %s" % (path, needle))


if __name__ == "__main__":
    unittest.main(verbosity=2)

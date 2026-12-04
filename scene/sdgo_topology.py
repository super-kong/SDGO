"""
SDGO topology update: SDBD -> SEGS -> SCP, and the two auxiliary losses.

Reference: SDGO_src/manuscript.tex, Section "Method" and the default
configuration table in "Implementation Details".

Design notes
------------
* The CUDA rasterizer is called twice per training view at a topology update:
  once for the RGB image / residual map, once (replay) for the per-Gaussian
  statistics.  All statistics are stop-gradient.
* SDBD/SEGS change the primitive count; the statistics are re-mapped to the
  new index space by default.  Set ``sdgo_exact_recollect`` to rerun the
  replay instead (slower, closer to the paper's "recompute after merges").
* Merge validation renders the affected 3x3 image patches before/after each
  proposed merge.  This is the dominant cost of SCP;
  ``sdgo_max_merge_groups`` bounds the number of proposed groups per update.
"""

import math
import torch
import torch.nn.functional as F

from utils.sdgo_utils import (
    EPS, S_OMEGA, S_PHO_NUM, S_PHO_SQ, S_PIXELS, S_DEPTH_ERR, S_RADIUS, S_PX, S_PY,
    minmax_normalize, stabilized_product, softmax_logp, gumbel_topk,
    standardize, local_structure, redundancy_scores, sobel_edge_maps,
    sample_map, projection_geometry, covariance_3x3,
    normalized_covariance_distance, quaternion_to_matrix,
    moment_match_group, split_child_parameters,
)


def _inverse_sigmoid(x):
    x = x.clamp(1e-6, 1 - 1e-6)
    return torch.log(x / (1 - x))


class _GaussianView:
    """A read-only GaussianModel facade with per-index parameter overrides.

    Used to render a proposed SCP merge without mutating the optimizer state.
    """

    def __init__(self, gaussians, xyz=None, features_dc=None, features_rest=None,
                 scaling=None, rotation=None, opacity=None):
        self.active_sh_degree = gaussians.active_sh_degree
        self.max_sh_degree = gaussians.max_sh_degree
        self._xyz = gaussians._xyz.detach() if xyz is None else xyz
        self._features_dc = gaussians._features_dc.detach() if features_dc is None else features_dc
        self._features_rest = gaussians._features_rest.detach() if features_rest is None else features_rest
        self._scaling = gaussians._scaling.detach() if scaling is None else scaling
        self._rotation = gaussians._rotation.detach() if rotation is None else rotation
        self._opacity = gaussians._opacity.detach() if opacity is None else opacity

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
        return F.normalize(self._rotation, dim=-1)

    @property
    def get_features_dc(self):
        return self._features_dc

    @property
    def get_features_rest(self):
        return self._features_rest

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    def get_covariance(self, scaling_modifier=1.0):
        sigma = covariance_3x3(self.get_scaling * scaling_modifier, self.get_rotation)
        return torch.stack([sigma[:, 0, 0], sigma[:, 0, 1], sigma[:, 0, 2],
                            sigma[:, 1, 1], sigma[:, 1, 2], sigma[:, 2, 2]], -1)


class SDGOStats:
    """Container for one multi-view replay pass."""

    def __init__(self, stats, images, depths, edges, views):
        self.stats = stats          # [M,P,10]
        self.images = images        # [M,3,H,W]
        self.depths = depths        # [M,1,H,W]
        self.edges = edges          # [M,1,H,W]
        self.views = views          # list of training cameras

    @property
    def M(self):
        return self.stats.shape[0]

    @property
    def P(self):
        return self.stats.shape[1]


class SDGOTopology:
    """Owns the SDGO state and drives one topology update."""

    def __init__(self, gaussians, cfg, render_fn=None):
        self.g = gaussians
        self.cfg = cfg
        self.render_fn = render_fn
        self.child_idx = torch.empty(0, dtype=torch.long)
        self.child_dir = torch.empty(0, 3)
        self.child_conf = torch.empty(0)
        self.last_redundancy = None
        self.last_info = {}
        seed = int(self.p("seed", 0))
        self.generator = torch.Generator().manual_seed(seed)

    def p(self, name, default):
        """Read ``sdgo_<name>`` from the config with a paper-default fallback."""
        return getattr(self.cfg, "sdgo_" + name, default)

    # ------------------------------------------------------------------
    # statistics collection
    # ------------------------------------------------------------------
    def _render_model(self, cam, model, pipe, bg, mult, **kwargs):
        if self.render_fn is None:
            from gaussian_renderer import render_fastgs
            self.render_fn = render_fastgs
        return self.render_fn(cam, model, pipe, bg, mult, **kwargs)

    def collect(self, viewpoints, pipe, bg, mult):
        """Replay the rasterizer contributor lists over all training views."""
        stats, images, depths, gts = [], [], [], []
        with torch.no_grad():
            for cam in viewpoints:
                gt = cam.original_image.cuda().clamp(0.0, 1.0)
                first = self._render_model(cam, self.g, pipe, bg, mult, is_train=False)
                image = first["render"].clamp(0.0, 1.0)
                # e_m(p) = ||I_m(p) - I_hat_m(p)||_1 (channel mean)
                err = (image - gt).abs().mean(0, keepdim=True).contiguous()
                pkg = self._render_model(cam, self.g, pipe, bg, mult,
                                         is_train=False, collect_stats=True,
                                         error_map=err)
                stats.append(pkg["sdgo_stats"].float())
                depths.append(pkg["depth"].float())
                images.append(image)
                gts.append(gt)
        edges = sobel_edge_maps(torch.stack(gts, 0))
        return SDGOStats(torch.stack(stats, 0), torch.stack(images, 0),
                         torch.stack(depths, 0), edges, list(viewpoints))

    def _aggregate(self, st):
        """omega, nu, U, E, q and projected radius from the replay buffers."""
        omega = st.stats[..., S_OMEGA]                       # [M,P]
        wsum = omega.sum(0) + EPS
        tvis = float(self.p("tvis", 1e-4))
        visible = omega >= tvis
        nu = visible.sum(0).float()
        U_geo = st.stats[..., S_DEPTH_ERR].sum(0) / wsum
        U_pho = st.stats[..., S_PHO_NUM].sum(0) / wsum
        eta_g = float(self.p("eta_g", 0.5))
        U = eta_g * U_geo + (1.0 - eta_g) * U_pho
        edge_samples = []
        for m in range(st.M):
            pix = st.stats[m, :, [S_PX, S_PY]]
            vals, valid = sample_map(st.edges[m:m + 1], pix)
            edge_samples.append(vals[0] * valid[0].float())
        E = sum(omega[m] * edge_samples[m] for m in range(st.M)) / wsum
        return dict(omega=omega, wsum=wsum, visible=visible, nu=nu,
                    U=U, E=E, q=omega.sum(0),
                    radius=st.stats[..., S_RADIUS].max(0).values)

    def _geometry(self):
        """Neighbourhood structure on the CURRENT primitive set."""
        xyz = self.g.get_xyz.detach()
        scaling = self.g.get_scaling.detach()
        rotation = self.g.get_rotation.detach()
        opacity = self.g.get_opacity.detach().squeeze(-1)
        features = torch.cat([self.g._features_dc.detach(),
                              self.g._features_rest.detach()], 1)   # [N,C,3]
        h_bar = standardize(features.flatten(1))
        ell_bar = standardize(scaling.clamp_min(EPS).log())
        struct = local_structure(xyz, int(self.p("k", 16)))
        red = redundancy_scores(xyz, h_bar, ell_bar, struct["idx"],
                                struct["sigma_x"],
                                float(self.p("sigma_h", 0.25)),
                                float(self.p("sigma_s", 0.20)))
        sigma = covariance_3x3(scaling, rotation)
        self.last_redundancy = red["R"].detach()
        return dict(xyz=xyz, scaling=scaling, rotation=rotation,
                    opacity=opacity, features=features, h_bar=h_bar,
                    ell_bar=ell_bar, struct=struct, red=red, sigma=sigma,
                    L=struct["L"], P=struct["P"], H=struct["H"])

    def _structure_score(self, geo, agg):
        xi_l = float(self.p("xi_l", 0.4))
        xi_p = float(self.p("xi_p", 0.4))
        xi_e = float(self.p("xi_e", 0.2))
        return (xi_l * geo["L"] + xi_p * geo["P"] + xi_e * agg["E"]).clamp(0, 1)

    # ------------------------------------------------------------------
    # SDBD + SEGS
    # ------------------------------------------------------------------
    def _sdbd_select(self, agg, geo, A):
        N = geo["xyz"].shape[0]
        nu = agg["nu"]
        candidates = ((nu >= 2) &
                      (geo["opacity"] >= float(self.p("alpha_min", 0.005))) &
                      (agg["radius"] >= float(self.p("r_min", 1.0))))
        if not bool(candidates.any()):
            return candidates, torch.empty(0, dtype=torch.long, device=nu.device), 0
        growth = stabilized_product(agg["U"], A, geo["red"]["phi"], candidates)
        logp = softmax_logp(growth[candidates], float(self.p("tau", 0.10)))
        b0 = min(math.ceil(float(self.p("budget_ratio", 0.02)) * N),
                 int(self.p("budget_cap", 512)))
        budget = min(math.floor(float(self.p("r_b", 1.0)) * b0),
                     int(candidates.sum().item()))
        sel = gumbel_topk(logp, budget, generator=self.generator)
        parents = candidates.nonzero(as_tuple=False).squeeze(-1)[sel]
        return candidates, parents, budget

    def _split_directions(self, parents, geo, st, agg, A, candidates):
        """SEGS: covariance-derived direction + entropy-controlled scale."""
        B = parents.numel()
        device = geo["xyz"].device
        struct = geo["struct"]
        eigvecs = struct["eigvecs"][parents]                 # [B,3,3], columns
        c_loc = struct["c_loc"][parents]
        L, P, H = struct["L"][parents], struct["P"][parents], struct["H"][parents]
        t_l = float(self.p("t_l", 0.50))
        t_p = float(self.p("t_p", 0.30))
        t_h = float(self.p("t_h", 0.85))
        linear = (L >= t_l) & (L >= P)
        planar = (P >= t_p) & (P > L)
        isotropic = (~(linear | planar)) | (H >= t_h)

        d = eigvecs[:, :, 0].clone()                          # v_1 by default
        # isotropic: axis of the largest parent scale component
        R = quaternion_to_matrix(geo["rotation"][parents])
        axis = R.gather(2, geo["scaling"][parents].argmax(-1)
                        .view(-1, 1, 1).expand(-1, 3, 1)).squeeze(-1)
        d[isotropic] = F.normalize(axis[isotropic], dim=-1)

        # planar: sign-invariant residual variation along projected v_1 / v_2
        if bool(planar.any()):
            V = torch.zeros(B, 2, device=device)
            denom = torch.zeros(B, device=device)
            r_e = float(self.p("r_e", 2.0))
            for m in range(st.M):
                pixel, jac, _ = projection_geometry(st.views[m], geo["xyz"][parents])
                for kk in (0, 1):
                    a = (jac @ eigvecs[:, :, kk].unsqueeze(-1)).squeeze(-1)
                    a = F.normalize(a, dim=-1)
                    e_p, v_p = sample_map(st.edges[m:m + 1], pixel + r_e * a)
                    e_m, v_m = sample_map(st.edges[m:m + 1], pixel - r_e * a)
                    valid = (v_p[0].float() * v_m[0].float())
                    weight = agg["omega"][m, parents] * valid
                    V[:, kk] += weight * (e_p[0] - e_m[0]).abs()
                    denom += weight
            has_probe = denom > EPS
            d_planar = eigvecs[:, :, 0].clone()
            choose_second = V[:, 1] > V[:, 0]
            d_planar[choose_second] = eigvecs[choose_second, :, 1]
            accept = planar & has_probe
            d[accept] = d_planar[accept]

        d = F.normalize(d, dim=-1)
        quad = torch.einsum("bi,bij,bj->b", d, c_loc, d).clamp_min(0.0)
        delta = float(self.p("chi", 0.50)) * quad.sqrt()
        gamma = (1.0 - float(self.p("kappa", 0.35)) * H).clamp(
            float(self.p("gamma_min", 0.55)), float(self.p("gamma_max", 0.85)))
        A_tilde = minmax_normalize(A, candidates)
        nu = agg["nu"]
        conf = (A_tilde[parents] * (1.0 - H) *
                (nu[parents] / 3.0).clamp(max=1.0))
        return d, delta, gamma, conf

    def _apply_splits(self, parents, geo, d, delta, gamma, conf):
        """Insert two children per parent, remove the parent, keep child state."""
        g = self.g
        N = g.get_xyz.shape[0]
        B = parents.numel()
        device = g._xyz.device
        centers, scales_log, opacity_logit = split_child_parameters(
            geo["xyz"][parents], geo["scaling"][parents],
            geo["opacity"][parents], d, delta, gamma)
        # interleave as [p0+, p0-, p1+, p1-, ...]
        new_xyz = centers.transpose(0, 1).reshape(2 * B, 3)
        new_scaling = scales_log.transpose(0, 1).reshape(2 * B, 3)
        new_opacity = opacity_logit.transpose(0, 1).reshape(2 * B, 1)
        f_dc = g._features_dc.detach()[parents].repeat_interleave(2, 0)
        f_rest = g._features_rest.detach()[parents].repeat_interleave(2, 0)
        new_rotation = g._rotation.detach()[parents].repeat_interleave(2, 0)

        g.densification_postfix(new_xyz, f_dc, f_rest, new_opacity,
                                new_scaling, new_rotation)
        prune_mask = torch.zeros(N + 2 * B, dtype=torch.bool, device=device)
        prune_mask[parents] = True
        g.prune_points(prune_mask)
        retained = ~prune_mask
        mapping = torch.cumsum(retained.long(), 0) - 1
        j = torch.arange(B, device=device)
        child_orig = torch.stack([N + 2 * j, N + 2 * j + 1], 1).reshape(-1)
        self.child_idx = mapping[child_orig]
        self.child_dir = d.repeat_interleave(2, 0).detach()
        self.child_conf = conf.repeat_interleave(2).detach()
        # keep mask over the OLD primitives (used to re-map replay statistics)
        return retained[:N], prune_mask

    @staticmethod
    def _remap_stats_split(stats, parents, keep_old):
        """Re-map replay statistics after splitting (children inherit half).

        Accumulation channels are split in half; geometric channels
        (depth / projected center / radius) are copied from the parent so
        that patch locations stay valid pixel coordinates.
        """
        kept = stats[:, keep_old, :]
        parent = stats[:, parents, :].clone()
        accum = [S_OMEGA, 1, S_PHO_NUM, S_PHO_SQ, S_PIXELS, S_DEPTH_ERR]
        parent[:, :, accum] = parent[:, :, accum] * 0.5
        children = parent.repeat_interleave(2, dim=1)
        return torch.cat([kept, children], 1)

    # ------------------------------------------------------------------
    # SCP
    # ------------------------------------------------------------------
    def _build_groups(self, geo, st):
        """Conservative clique-style grouping (no transitive chains)."""
        idx = geo["struct"]["idx"]                        # [N,K]
        r_ij = geo["red"]["r_ij"]
        sigma_norm = normalized_covariance_distance(geo["sigma"])   # [N,3,3]
        sigma_j = normalized_covariance_distance(geo["sigma"][idx])  # [N,K,3,3]
        D = (sigma_norm[:, None] - sigma_j).flatten(-2).norm(dim=-1)  # [N,K]
        edge = (r_ij >= float(self.p("t_merge", 0.85))) & \
               (D <= float(self.p("t_sigma", 0.25)))
        # CPU-side graph traversal keeps GPU synchronisation out of the loop
        idx_cpu = idx.cpu()
        edge_cpu = edge.cpu()
        r_cpu = r_ij.cpu()
        R_cpu = geo["red"]["R"].cpu()
        N = idx.shape[0]
        grouped = [False] * N
        groups = []
        c_max = int(self.p("c_max", 4))
        max_groups = int(self.p("max_merge_groups", 16))
        seed_limit = min(N, int(self.p("group_seed_limit", 4096)))
        order = torch.argsort(R_cpu, descending=True).tolist()

        def pair_ok(a, b):
            hit = (idx_cpu[a] == b).nonzero(as_tuple=False)
            return hit.numel() > 0 and bool(edge_cpu[a, hit[0].item()])

        for seed in order[:seed_limit]:
            if len(groups) >= max_groups:
                break
            if grouped[seed]:
                continue
            cand = [(int(j), float(r_cpu[seed, k]))
                    for k, j in enumerate(idx_cpu[seed].tolist())
                    if bool(edge_cpu[seed, k]) and not grouped[int(j)]]
            cand.sort(key=lambda t: -t[1])
            group = [seed]
            for j, _ in cand:
                if len(group) >= c_max:
                    break
                if grouped[j] or j in group:
                    continue
                if all(pair_ok(a, j) and pair_ok(j, a) for a in group):
                    group.append(j)
            if len(group) >= 2:
                groups.append(group)
                for j in group:
                    grouped[j] = True
            else:
                grouped[seed] = True
        return groups

    def _patch_mask(self, st, members, view_ids):
        H, W = st.images.shape[-2:]
        device = st.images.device
        mask = torch.zeros((len(view_ids), 1, H, W), dtype=torch.bool, device=device)
        for vi, m in enumerate(view_ids):
            for i in members:
                cx = int(round(float(st.stats[m, i, S_PX])))
                cy = int(round(float(st.stats[m, i, S_PY])))
                for yy in range(cy - 1, cy + 2):
                    for xx in range(cx - 1, cx + 2):
                        if 0 <= yy < H and 0 <= xx < W:
                            mask[vi, 0, yy, xx] = True
        return mask

    def _render_merge_candidate(self, views, group, merged, pipe, bg, mult):
        """Render the current model with one group replaced by its moment match."""
        g = self.g
        xyz = g._xyz.detach().clone()
        features = torch.cat([g._features_dc.detach(), g._features_rest.detach()], 1).clone()
        scaling = g._scaling.detach().clone()
        rotation = g._rotation.detach().clone()
        opacity = g._opacity.detach().clone()
        anchor = group[0]
        xyz[anchor] = merged["xyz"]
        features[anchor] = merged["features"]
        scaling[anchor] = merged["scaling"]
        rotation[anchor] = merged["rotation"]
        opacity[anchor] = merged["opacity"]
        for other in group[1:]:
            opacity[other] = _inverse_sigmoid(torch.tensor(1e-6, device=opacity.device))
        view_model = _GaussianView(g, xyz=xyz,
                                   features_dc=features[:, 0:1],
                                   features_rest=features[:, 1:],
                                   scaling=scaling, rotation=rotation,
                                   opacity=opacity)
        with torch.no_grad():
            return torch.stack([self._render_model(cam, view_model, pipe, bg, mult,
                                                   is_train=False)["render"].clamp(0, 1)
                                for cam in views], 0)

    def _scp(self, st, agg, geo, pipe, bg, mult):
        N = geo["xyz"].shape[0]
        groups = self._build_groups(geo, st) if self.p("validate_merges", 1) else []
        accepted = []
        if groups:
            with torch.no_grad():
                before = torch.stack([
                    self._render_model(cam, self.g, pipe, bg, mult,
                                       is_train=False)["render"].clamp(0, 1)
                    for cam in st.views], 0)
            dK = geo["struct"]["dK"]
            s_min = float(self.p("s_min_ratio", 0.05)) * dK
            s_max = float(self.p("s_max_ratio", 4.0)) * dK
            for group in groups:
                merged = moment_match_group(
                    geo["xyz"], geo["features"], geo["sigma"],
                    geo["opacity"].unsqueeze(-1), agg["q"],
                    group, s_min, s_max)
                if merged is None:
                    continue
                view_ids = [m for m in range(st.M)
                            if bool(agg["visible"][m, torch.tensor(
                                group, device=agg["visible"].device)].any())]
                if not view_ids:
                    continue
                views = [st.views[m] for m in view_ids]
                after = self._render_merge_candidate(views, group, merged, pipe, bg, mult)
                mask = self._patch_mask(st, group, view_ids)
                before_sel = before[view_ids]
                num = ((before_sel - after).abs() * mask).sum()
                den = (before_sel.abs() * mask).sum() + EPS
                if float(num / den) <= float(self.p("t_render", 0.01)):
                    accepted.append((group, merged, view_ids))

        if accepted:
            g = self.g
            xyz_new, f_dc_new, f_rest_new = [], [], []
            scaling_new, rotation_new, opacity_new = [], [], []
            members_all = []
            for group, merged, _ in accepted:
                members_all.extend(group)
                xyz_new.append(merged["xyz"])
                f_dc_new.append(merged["features"][0:1])
                f_rest_new.append(merged["features"][1:])
                scaling_new.append(merged["scaling"])
                rotation_new.append(merged["rotation"])
                opacity_new.append(merged["opacity"].reshape(1))
            G = len(accepted)
            g.densification_postfix(
                torch.stack(xyz_new, 0), torch.stack(f_dc_new, 0),
                torch.stack(f_rest_new, 0), torch.stack(opacity_new, 0),
                torch.stack(scaling_new, 0), torch.stack(rotation_new, 0))
            prune_mask = torch.zeros(N + G, dtype=torch.bool, device=g._xyz.device)
            prune_mask[torch.tensor(members_all, device=g._xyz.device)] = True
            g.prune_points(prune_mask)
            retained = ~prune_mask
            # merged Gaussians inherit the summed statistics of their members
            st.stats = self._remap_stats_merge(st.stats, accepted, N)
            agg = self._aggregate(st)
            self._remap_state(retained)
            geo = self._geometry()
        return agg, geo, len(accepted), len(groups)

    @staticmethod
    def _remap_stats_merge(stats, accepted, N):
        """Keep non-merged Gaussians, append one accumulator per merged group."""
        members = torch.tensor([i for group, _, _ in accepted for i in group],
                               device=stats.device)
        keep = torch.ones(N, dtype=torch.bool, device=stats.device)
        keep[members] = False
        kept = stats[:, keep, :]
        merged_blocks = []
        for group, _, _ in accepted:
            block = stats[:, torch.tensor(group, device=stats.device), :].sum(1)
            block[:, 5:9] = stats[:, group[0], 5:9]   # geometry from the anchor member
            merged_blocks.append(block)
        merged = torch.stack(merged_blocks, 1)
        return torch.cat([kept, merged], 1)

    def _retention_prune(self, agg, geo, A):
        """Eq. (S_ret) plus the structural safeguard."""
        alpha_t = minmax_normalize(geo["opacity"])
        A_t = minmax_normalize(A)
        R_t = minmax_normalize(geo["red"]["R"])
        nu_t = (agg["nu"] / 3.0).clamp(max=1.0)
        visible_plus = agg["nu"] >= 1
        P_vis = minmax_normalize(
            stabilized_product(agg["U"], A, geo["red"]["phi"], visible_plus),
            visible_plus)
        C_H = A_t * geo["struct"]["H"]
        O = A_t * (1.0 - nu_t)
        b = lambda n, v: float(self.p(n, v))
        score = (b("beta_alpha", 0.20) * alpha_t +
                 b("beta_v", 0.10) * nu_t +
                 b("beta_p", 0.20) * P_vis +
                 b("beta_a", 0.20) * A_t +
                 b("beta_h", 0.10) * C_H +
                 b("beta_o", 0.10) * O -
                 b("beta_r", 0.10) * R_t)
        struct_term = (b("beta_a", 0.20) * A_t +
                       b("beta_h", 0.10) * C_H +
                       b("beta_o", 0.10) * O)
        prune = ((score < b("t_prune", 0.25)) &
                 (struct_term < b("t_struct", 0.30)))
        if bool(prune.any()):
            self.g.prune_points(prune)
            self._remap_state(~prune)
        return int(prune.sum().item())

    def _remap_state(self, retained):
        """Re-index the structural-loss child state after a prune/merge."""
        if self.child_idx.numel() == 0:
            return
        device = retained.device
        self.child_idx = self.child_idx.to(device)
        mapping = torch.cumsum(retained.long(), 0) - 1
        keep = retained[self.child_idx]
        self.child_idx = mapping[self.child_idx[keep]]
        self.child_dir = self.child_dir.to(device)[keep]
        self.child_conf = self.child_conf.to(device)[keep]

    # ------------------------------------------------------------------
    # public entry point + losses
    # ------------------------------------------------------------------
    def update(self, iteration, viewpoints, pipe, bg, mult):
        """Execute SDBD -> SEGS -> SCP at one topology-update iteration."""
        st = self.collect(viewpoints, pipe, bg, mult)
        agg = self._aggregate(st)
        geo = self._geometry()
        A = self._structure_score(geo, agg)

        # ---- SDBD: budgeted parent selection -----------------------------
        candidates, parents, budget = self._sdbd_select(agg, geo, A)
        n_split = int(parents.numel())

        # ---- SEGS: structure-entropy-guided splitting --------------------
        if n_split > 0:
            d, delta, gamma, conf = self._split_directions(
                parents, geo, st, agg, A, candidates)
            keep_old, _ = self._apply_splits(parents, geo, d, delta, gamma, conf)
            st.stats = self._remap_stats_split(st.stats, parents, keep_old)
            if self.p("exact_recollect", 0):
                st = self.collect(viewpoints, pipe, bg, mult)
            agg = self._aggregate(st)
            geo = self._geometry()
            A = self._structure_score(geo, agg)

        # ---- SCP: conservative merging + safeguarded pruning ------------
        agg, geo, n_merged, n_groups = self._scp(st, agg, geo, pipe, bg, mult)
        A = self._structure_score(geo, agg)
        if n_merged > 0 and self.p("exact_recollect", 0):
            st = self.collect(viewpoints, pipe, bg, mult)
            agg = self._aggregate(st)
            geo = self._geometry()
            A = self._structure_score(geo, agg)
        n_pruned = self._retention_prune(agg, geo, A)

        # refresh the redundancy weights used by L_redund for the next
        # interval (the primitive set may have just been pruned)
        self.last_redundancy = self._geometry()["red"]["R"].detach()
        info = dict(iteration=iteration, budget=budget, splits=n_split,
                    merge_groups=n_groups, merges=n_merged, pruned=n_pruned,
                    gaussians=self.g.get_xyz.shape[0])
        self.last_info = info
        return info

    # ------------------------------------------------------------------
    def structural_loss(self):
        """L_struct = mean sg(c_i) (1 - |u_i^T sg(d_i)|) over recent children."""
        if self.child_idx.numel() == 0:
            return self.g._xyz.sum() * 0.0
        device = self.g._xyz.device
        idx = self.child_idx.to(device)
        q = F.normalize(self.g._rotation[idx], dim=-1)
        R = quaternion_to_matrix(q)
        axis = torch.exp(self.g._scaling[idx]).argmax(-1)
        u = R.gather(2, axis.view(-1, 1, 1).expand(-1, 3, 1)).squeeze(-1)
        cos = (u * self.child_dir.to(device)).sum(-1).abs()
        return (self.child_conf.to(device) * (1.0 - cos)).sum() / max(cos.numel(), 1)

    def redundancy_loss(self):
        """L_redund = mean sg(R_i) * alpha_i."""
        if self.last_redundancy is None:
            return self.g._xyz.sum() * 0.0
        R = self.last_redundancy.to(self.g._xyz.device)
        if R.shape[0] != self.g.get_opacity.shape[0]:
            return self.g._xyz.sum() * 0.0
        return (R * self.g.get_opacity.squeeze(-1)).mean()

"""
Numerical building blocks of SDGO (Structure-Aware Dynamic Gaussian
Optimization), transcribed from the Method section of manuscript.tex.

This module is deliberately free of CUDA-extension imports so that every
formula can be unit-tested on CPU.  All tensors are plain torch tensors;
callers decide the device.

Channel layout must stay in sync with cuda_rasterizer/config.h.
"""

import math
import torch
import torch.nn.functional as F

EPS = 1e-8

# ---------------------------------------------------------------------------
# Per-Gaussian statistics produced by the CUDA replay pass
# ---------------------------------------------------------------------------
SDGO_STAT_CHANNELS = 10
S_OMEGA = 0        # sum_p w_i(p)                       -> omega_i^m
S_WEIGHTED_Z = 1   # sum_p w_i(p) * z_i
S_PHO_NUM = 2      # sum_p w_i(p) * e(p)
S_PHO_SQ = 3       # sum_p w_i(p) * e(p)^2
S_PIXELS = 4       # number of contributing pixels
S_DEPTH = 5        # z_i (camera-space depth of the Gaussian center)
S_PX = 6           # projected center x (pixels)
S_PY = 7           # projected center y (pixels)
S_RADIUS = 8       # 3 * sqrt(lambda_max(Sigma_2D)) (pixels)
S_DEPTH_ERR = 9    # omega_i^m * |D_hat(pi(mu_i)) - z_i| / (z_i + eps)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def minmax_normalize(x, domain=None, eps=EPS):
    """Eq. (normalization): clip((x-min)/(max-min+eps), 0, 1).

    ``domain`` is a boolean mask (e.g. the SDBD candidate set A_t or the
    visible set V_t^+).  Values outside the domain are returned as zero.
    """
    x = x.float()
    out = torch.zeros_like(x)
    if domain is None:
        v = x
    else:
        v = x[domain]
    if v.numel() == 0:
        return out
    lo = v.min()
    hi = v.max()
    norm = ((v - lo) / (hi - lo + eps)).clamp(0.0, 1.0)
    if domain is None:
        out = norm
    else:
        out[domain] = norm
    return out


def standardize(x, eps=EPS):
    """Channel-wise population standardization: (x-mu)/(sigma_pop+eps)."""
    mu = x.mean(dim=0, keepdim=True)
    sigma = x.std(dim=0, unbiased=False, keepdim=True)
    return (x - mu) / (sigma + eps)


def stabilized_product(u, a, phi, domain=None, eps=EPS):
    """P_i^grow = (eps + U~)(eps + A~)(eps + Phi~), tildes over `domain`."""
    return ((eps + minmax_normalize(u, domain, eps)) *
            (eps + minmax_normalize(a, domain, eps)) *
            (eps + minmax_normalize(phi, domain, eps)))


def gumbel_topk(logp, budget, generator=None):
    """Gumbel top-k sampling without replacement (Eq. S_t).

    logp : [N] log-probabilities over the candidate set.
    Returns global indices of the B distinct selected parents.
    """
    logp = logp.float()
    n = logp.numel()
    if n == 0 or budget <= 0:
        return torch.empty(0, dtype=torch.long, device=logp.device)
    budget = min(int(budget), n)
    u = torch.rand(n, generator=generator).clamp_(1e-7, 1 - 1e-7).to(logp.device)
    g = -torch.log(-torch.log(u))
    score = logp + g
    k = min(budget, n)
    return torch.topk(score, k, largest=True).indices


def softmax_logp(priority, tau):
    """Numerically stable softmax probabilities from raw growth priorities."""
    z = (priority - priority.max()) / max(float(tau), EPS)
    return z - torch.logsumexp(z, dim=0)


# ---------------------------------------------------------------------------
# Neighbourhood geometry (SDBD / SEGS / SCP)
# ---------------------------------------------------------------------------
def knn_indices(xyz, k=16, chunk_size=1024):
    """Exclude-self K nearest neighbours in squared Euclidean distance.

    Chunked so that an N x N distance matrix is never materialised
    (N ~ 20K in the paper).  Returns (idx [N,K], dist2 [N,K]).
    """
    xyz = xyz.float()
    n = xyz.shape[0]
    if n <= 1:
        return (torch.zeros((n, 1), dtype=torch.long, device=xyz.device),
                torch.full((n, 1), float("inf"), device=xyz.device))
    k_eff = min(int(k), n - 1)
    idx_chunks, dist_chunks = [], []
    for start in range(0, n, int(chunk_size)):
        end = min(start + int(chunk_size), n)
        d2 = torch.cdist(xyz[start:end], xyz).square()
        rows = torch.arange(end - start, device=xyz.device)
        cols = torch.arange(start, end, device=xyz.device)
        d2[rows, cols] = float("inf")
        d2, idx = torch.topk(d2, k_eff, dim=1, largest=False, sorted=True)
        idx_chunks.append(idx)
        dist_chunks.append(d2)
    return torch.cat(idx_chunks, 0), torch.cat(dist_chunks, 0)


def local_structure(xyz, k=16, chunk_size=1024, eps=EPS):
    """Local covariance of the K neighbour centers, Eq. (C_i^loc / L / P / H).

    Returns a dict with:
      idx [N,K], dist2 [N,K], sigma_x (scalar), dK (scalar),
      c_loc [N,3,3], eigvals [N,3] (descending), eigvecs [N,3,3] (columns),
      linearity L [N], planarity P [N], entropy H [N].
    """
    idx, dist2 = knn_indices(xyz, k, chunk_size)
    neigh = xyz[idx]                                   # [N,K,3]
    mean = neigh.mean(dim=1, keepdim=True)
    diff = neigh - mean
    c_loc = torch.einsum("nki,nkj->nij", diff, diff) / max(idx.shape[1], 1)
    c_loc = 0.5 * (c_loc + c_loc.transpose(1, 2))
    eigvals, eigvecs = torch.linalg.eigh(c_loc)        # ascending
    eigvals = eigvals.flip(-1).clamp_min(0.0)
    eigvecs = eigvecs.flip(-1)
    l1, l2, l3 = eigvals.unbind(-1)
    denom = l1 + eps
    linearity = ((l1 - l2) / denom).clamp(0.0, 1.0)
    planarity = ((l2 - l3) / denom).clamp(0.0, 1.0)
    p = (eigvals + eps) / (eigvals.sum(-1, keepdim=True) + 3 * eps)
    entropy = (-(p * p.log()).sum(-1) / math.log(3.0)).clamp(0.0, 1.0)
    dk = dist2[:, -1].clamp_min(0.0).sqrt().median()
    return dict(idx=idx, dist2=dist2, c_loc=c_loc, eigvals=eigvals,
                eigvecs=eigvecs, L=linearity, P=planarity, H=entropy,
                dK=dk, sigma_x=2.0 * dk)


def quaternion_to_matrix(q):
    """Rotation matrix with the same (w,x,y,z) convention as build_rotation()."""
    q = F.normalize(q.float(), dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def matrix_to_quaternion(r):
    """Inverse of quaternion_to_matrix, stable branch selection per row."""
    r = r.float()
    m00, m01, m02 = r[:, 0, 0], r[:, 0, 1], r[:, 0, 2]
    m10, m11, m12 = r[:, 1, 0], r[:, 1, 1], r[:, 1, 2]
    m20, m21, m22 = r[:, 2, 0], r[:, 2, 1], r[:, 2, 2]
    trace = m00 + m11 + m22
    s0 = (trace + 1).clamp_min(EPS).sqrt() * 2
    q0 = torch.stack([s0 / 4, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0], -1)
    s1 = (1 + m00 - m11 - m22).clamp_min(EPS).sqrt() * 2
    q1 = torch.stack([(m21 - m12) / s1, s1 / 4, (m01 + m10) / s1, (m02 + m20) / s1], -1)
    s2 = (1 + m11 - m00 - m22).clamp_min(EPS).sqrt() * 2
    q2 = torch.stack([(m02 - m20) / s2, (m01 + m10) / s2, s2 / 4, (m12 + m21) / s2], -1)
    s3 = (1 + m22 - m00 - m11).clamp_min(EPS).sqrt() * 2
    q3 = torch.stack([(m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, s3 / 4], -1)
    cand = torch.stack([q0, q1, q2, q3], 0)            # [4,N,4]
    diag = torch.stack([trace, m00, m11, m22], 0)      # [4,N]
    branch = diag.argmax(0)                            # [N]
    out = cand[branch, torch.arange(r.shape[0], device=r.device)]
    return F.normalize(out, dim=-1)


def covariance_3x3(scaling, rotation_quat):
    """Sigma = R diag(s^2) R^T, with columns of R the principal axes."""
    r = quaternion_to_matrix(rotation_quat)
    return r @ torch.diag_embed(scaling.float().square()) @ r.transpose(1, 2)


def normalized_covariance_distance(sigma):
    """Sigma / (tr(Sigma) + eps); supports [N,3,3] and [N,K,3,3]."""
    denom = sigma.diagonal(dim1=-2, dim2=-1).sum(-1) + EPS
    return sigma / denom[..., None, None]


def redundancy_scores(xyz, h_bar, ell_bar, idx, sigma_x,
                      sigma_h=0.25, sigma_s=0.20):
    """Eq. (rho / Phi) and Eq. (r_ij / R_i).

    h_bar : [N,C] standardized SH features; ell_bar : [N,3] standardized
    log-scales.  idx : [N,K] neighbour indices.
    """
    xyz_n = xyz[idx]
    h_n = h_bar[idx]
    ell_n = ell_bar[idx]
    dx = (xyz[:, None, :] - xyz_n).square().sum(-1)
    dh = (h_bar[:, None, :] - h_n).square().sum(-1)
    ds = (ell_bar[:, None, :] - ell_n).square().sum(-1)
    sx2 = 2.0 * max(float(sigma_x), EPS) ** 2
    sh2 = 2.0 * float(sigma_h) ** 2
    ss2 = 2.0 * float(sigma_s) ** 2
    common = torch.exp(-dx / sx2 - dh / sh2)
    rho = common.sum(-1)                              # no scale term (Eq. rho)
    phi = 1.0 / (1.0 + rho)
    r_ij = common * torch.exp(-ds / ss2)              # with scale term (Eq. r_ij)
    R_i = r_ij.mean(-1)
    return dict(rho=rho, phi=phi, r_ij=r_ij, R=R_i)


# ---------------------------------------------------------------------------
# Image-space cues (SDBD / SEGS)
# ---------------------------------------------------------------------------
def sobel_edge_maps(images, eps=EPS):
    """Eq. g_m(p): Sobel magnitude on luminance, clipped by the 95th percentile.

    images : [M,3,H,W] in [0,1].  Returns [M,1,H,W].
    """
    images = images.float()
    lum = (0.299 * images[:, 0:1] + 0.587 * images[:, 1:2] +
           0.114 * images[:, 2:3])
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      device=images.device, dtype=images.dtype).view(1, 1, 3, 3)
    # ky = [[-1,-2,-1],[0,0,0],[1,2,1]]
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
                      device=images.device, dtype=images.dtype).view(1, 1, 3, 3)
    # Replicate padding: zero padding would create spurious Sobel responses
    # along the image border and bias E_i for Gaussians near the frame edge.
    lum_pad = F.pad(lum, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(lum_pad, kx)
    gy = F.conv2d(lum_pad, ky)
    mag = (gx.square() + gy.square()).sqrt()
    flat = mag.flatten(1)
    q95 = torch.quantile(flat, 0.95, dim=1).view(-1, 1, 1, 1)
    return (mag / (q95 + eps)).clamp(0.0, 1.0)


def sample_map(maps, pix, align_corners=False):
    """Bilinear sample of [M,1,H,W] maps at pixel coordinates [N,2] (x,y).

    Returns (values [M,N], valid [M,N]); invalid probe points are flagged.
    """
    h, w = maps.shape[-2:]
    x, y = pix[:, 0], pix[:, 1]
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    gx = 2.0 * (x + 0.5) / w - 1.0
    gy = 2.0 * (y + 0.5) / h - 1.0
    grid = torch.stack([gx, gy], -1).view(1, -1, 1, 2).expand(maps.shape[0], -1, -1, -1)
    vals = F.grid_sample(maps.float(), grid, mode="bilinear",
                         padding_mode="border", align_corners=align_corners)
    return vals[:, 0, :, 0], valid.unsqueeze(0).expand(maps.shape[0], -1)


def projection_geometry(camera, xyz):
    """Analytic projection and its Jacobian (used by the planar SEGS probe).

    Uses the same 4x4 convention as the CUDA rasterizer: the stored
    ``full_proj_transform`` is (P @ W)^T, so M = full_proj_transform.T is
    the standard row-major P @ W applied as M @ [x,y,z,1].

    Returns (pixel [N,2], jacobian [N,2,3], view_depth [N]).
    """
    wvt = camera.world_view_transform.float()
    M = camera.full_proj_transform.float().transpose(0, 1)
    xyz = xyz.float()
    ones = torch.ones((xyz.shape[0], 1), device=xyz.device, dtype=xyz.dtype)
    p = torch.cat([xyz, ones], 1)
    hom = p @ M.transpose(0, 1)                        # [N,4]
    w = hom[:, 3:4]
    u, v = hom[:, 0:1], hom[:, 1:2]
    h_img, w_img = camera.image_height, camera.image_width
    ndc_x, ndc_y = u / w, v / w
    pixel = torch.cat([ndc_x * w_img / 2 + w_img / 2 - 0.5,
                       ndc_y * h_img / 2 + h_img / 2 - 0.5], 1)
    jac = torch.zeros((xyz.shape[0], 2, 3), device=xyz.device, dtype=xyz.dtype)
    for col in range(3):
        dw = M[3, col]
        jac[:, 0, col] = (w_img / 2) * (M[0, col] * w.squeeze(1) - dw * u.squeeze(1)) / (w.squeeze(1) ** 2)
        jac[:, 1, col] = (h_img / 2) * (M[1, col] * w.squeeze(1) - dw * v.squeeze(1)) / (w.squeeze(1) ** 2)
    view = p @ wvt.transpose(0, 1)                    # wvt = W^T -> p @ W^T = W @ p
    return pixel, jac, view[:, 2]


# ---------------------------------------------------------------------------
# Moment matching for SCP merges
# ---------------------------------------------------------------------------
def moment_match_group(xyz, features, sigma, opacity, q, members,
                       s_min, s_max, eps=EPS):
    """Eq. (mu_C, h_C, Sigma_C, alpha_C) + eigendecomposition safeguards.

    xyz [N,3], features [N,C,3] (flattened by caller), sigma [N,3,3],
    opacity [N,1] in activated space, q [N] contribution weights.
    Returns a dict of raw (optimizer-space) parameters for ONE merged Gaussian.
    """
    m = torch.as_tensor(members, device=xyz.device, dtype=torch.long)
    qm = q[m]
    qsum = qm.sum()
    if qsum <= eps:
        return None
    wgt = qm / (qsum + eps)
    mu = (wgt[:, None] * xyz[m]).sum(0)
    h = (wgt[:, None, None] * features[m]).sum(0)
    diff = xyz[m] - mu[None, :]
    sigma_c = (wgt[:, None, None] *
               (sigma[m] + diff[:, :, None] * diff[:, None, :])).sum(0)
    sigma_c = 0.5 * (sigma_c + sigma_c.T)
    alpha_c = 1.0 - torch.prod(1.0 - opacity[m].squeeze(-1)).clamp_min(eps)
    vals, vecs = torch.linalg.eigh(sigma_c)
    vals = vals.flip(0).clamp(s_min ** 2, s_max ** 2)
    vecs = vecs.flip(1)
    if torch.det(vecs) < 0:
        vecs[:, -1] *= -1
    rot = matrix_to_quaternion(vecs.unsqueeze(0))[0]
    scale = vals.sqrt().clamp_min(eps)
    return dict(xyz=mu, features=h, rotation=rot, scaling=scale.log(),
                opacity=torch.log(alpha_c.clamp(1e-6, 1 - 1e-6) /
                                  (1 - alpha_c.clamp(1e-6, 1 - 1e-6))),
                qsum=qsum, alpha=alpha_c)


def split_child_parameters(parent_xyz, parent_scaling, parent_opacity,
                           direction, delta, gamma, eps=EPS):
    """Eq. (mu +/- delta d, gamma s, 1 - sqrt(1 - alpha)).

    ``parent_scaling``/``parent_opacity`` are in ACTIVATED space; the
    returned scaling/opacity are in OPTIMIZER (log / logit) space.
    Returns two identical-opacity children as concatenated tensors.
    """
    d = F.normalize(direction.float(), dim=-1)
    delta = delta.reshape(-1, 1)
    gamma = gamma.reshape(-1, 1)
    centers = torch.stack([parent_xyz + delta * d, parent_xyz - delta * d], 0)
    scales = (gamma * parent_scaling).clamp_min(eps).log()
    alpha_p = parent_opacity.reshape(-1)
    alpha_child = (1.0 - (1.0 - alpha_p.clamp(0.0, 1 - 1e-6)).sqrt()).clamp(1e-6, 1 - 1e-6)
    logit = torch.log(alpha_child / (1 - alpha_child)).unsqueeze(-1)
    opacity = logit.expand(2, *logit.shape)
    return centers, scales.expand(2, *scales.shape), opacity

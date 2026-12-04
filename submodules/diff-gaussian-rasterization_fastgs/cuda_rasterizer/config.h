/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_CONFIG_H_INCLUDED
#define CUDA_RASTERIZER_CONFIG_H_INCLUDED

#define NUM_CHAFFELS 3 // Default 3, RGB
#define BLOCK_X 16
#define BLOCK_Y 16

// SDGO: ten float32 accumulators per Gaussian, populated by the optional
// "collect_stats" forward pass. All of them are stop-gradient diagnostics.
// Keep in sync with SDGO_STAT_CHANNELS in utils/sdgo_utils.py.
#define SDGO_STAT_CHANNELS 10
#define SDGO_S_OMEGA      0  // sum_p w_i(p)                      (omega_i^m)
#define SDGO_S_WEIGHTED_Z 1  // sum_p w_i(p) * z_i               (depth numerator)
#define SDGO_S_PHO_NUM    2  // sum_p w_i(p) * e(p)              (attributed residual)
#define SDGO_S_PHO_SQ     3  // sum_p w_i(p) * e(p)^2            (residual 2nd moment)
#define SDGO_S_PIXELS     4  // number of contributing pixels
#define SDGO_S_DEPTH      5  // z_i: Gaussian center depth in camera space
#define SDGO_S_PX         6  // projected center x (pixels)
#define SDGO_S_PY         7  // projected center y (pixels)
#define SDGO_S_RADIUS     8  // 3 * sqrt(lambda_max(Sigma_2D)) (pixels)
#define SDGO_S_DEPTH_ERR  9  // omega_i^m * |D_hat(pi(mu_i)) - z_i| / (z_i + eps)

#endif
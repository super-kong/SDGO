<div align="center">

# SDGO

**Structure-Aware Dynamic Gaussian Optimization for Sparse-View 3D Gaussian Splatting**

Fanhua Kong · Fanglin Lu · Hong Cao · Shan Jiang · Wenrui Wang · Bo Wu
University of Chinese Academy of Sciences · Shanghai Advanced Research Institute, CAS

PyTorch · CUDA · LLFF / Mip-NeRF 360 / DTU

</div>

<p align="center">
  <img src="figures/framework.png" width="100%" alt="SDGO framework"/>
</p>

This repository contains the implementation of **SDGO**, a single-field topology optimization framework for sparse-view 3D Gaussian Splatting. With incomplete SfM initialization and limited photometric evidence, gradient-driven density control tends to overpopulate well-observed regions while missing boundaries and thin structures. SDGO keeps the standard 3DGS rendering equation and instead coordinates **where to grow, how to split and what to consolidate** using shared structural and redundancy cues.

A conventional density-control mode is available for comparison: omitting `--sdgo_enable` uses the standard densification schedule on the same data.

## Highlights

- **SDBD** ranks candidates by self-rendered depth discrepancy, contribution-weighted photometric residuals, KNN linearity/planarity/Sobel edges and neighborhood redundancy, then selects a fixed number of distinct parents with Gumbel top-K sampling.
- **SEGS** places child Gaussians along covariance-derived directions and scales them by the structural entropy of local eigenvalues.
- **SCP** merges redundant groups with moment matching and a 3×3 patch rendering check, then prunes low-retention primitives under a structural safeguard.
- **Renderer-level statistics**: the CUDA rasterizer replays its contributor lists to produce ten stop-gradient float32 accumulators per Gaussian plus the expected depth map. RGB gradients follow the standard 3DGS path.
- **Two regularizers**: `L_struct` aligns recently created children with their inherited direction; `L_redund` suppresses opacity in redundant neighborhoods.

## Results

| Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | AVGE ↓ |
|---|---:|---:|---:|---:|
| LLFF, 3 views, 1/8 resolution | **21.50** | **0.752** | **0.176** | **0.085** |
| LLFF, 3 views, 1/4 resolution | **20.88** | **0.719** | **0.189** | **0.094** |
| Mip-NeRF 360, 12 views | **20.31** | **0.612** | **0.324** | **0.123** |
| DTU, 3 views | **20.26** | **0.869** | **0.103** | **0.071** |

Experiments use a single NVIDIA RTX 4090. On DTU, symmetric CD-L1 is **0.51 mm** and F-score@1mm is **0.516**. AVGE is the geometric mean of PSNR, SSIM and LPIPS. Full comparisons, component ablations and Gaussian-count analysis are reported in the paper.

<p align="center">
  <img src="figures/quality_compare.png" width="100%" alt="Qualitative comparison on LLFF"/>
</p>

<p align="center">
Qualitative comparison on LLFF (3 input views, 1/4 resolution): (a) ground truth, (b) Taming 3DGS, (c) DropGaussian, (d) Fast-DropGaussian, (e) SDGO.
</p>

## Method

Within each topology-update interval, three operations run sequentially on the current primitive set:

1. **SDBD** filters candidates by multi-view visibility, opacity and projected radius, forms a normalized growth priority from discrepancy, structure and redundancy, allocates a budget `min(ceil(0.02N), 512)` and draws distinct parents without replacement.
2. **SEGS** classifies the neighborhood as linear, planar or isotropic, chooses the splitting direction from covariance eigenvectors (or residual probes), and initializes two children with entropy-controlled scale and transmittance-preserving opacity.
3. **SCP** builds conservative merge groups, applies contribution-weighted moment matching, accepts merges only when the affected 3×3 patches render consistently, and prunes using a retention score plus a structural safeguard.

The training objective is `L = L_rgb + lambda_s * L_struct + lambda_r * L_redund` with `lambda_s = 0.05` and `lambda_r = 0.01`. Topology updates run every 250 iterations from iteration 500 to 15,000 within the 30,000-iteration schedule.

| Code | Role |
|---|---|
| `scene/sdgo_topology.py` | statistics replay, SDBD → SEGS → SCP, state remapping, the two losses |
| `utils/sdgo_utils.py` | KNN structure, Sobel edges, Gumbel top-K, projection, moment matching, child init |
| `submodules/diff-gaussian-rasterization_fastgs` | CUDA rasterizer with the ten SDGO statistic channels and the depth map |
| `arguments/__init__.py` | `SDGOParams` defaults |
| `train.py`, `train_dtu_mask.py` | LLFF / Mip-NeRF 360 and DTU training entry points |

## Installation

Requires a CUDA GPU (Compute Capability 7.0+, 24 GB VRAM recommended), a C++ compiler and CUDA SDK 11 (`nvcc` 11.8).

```bash
git clone git@github.com:super-kong/SDGO.git
cd SDGO

conda env create --file environment.yaml
conda activate fast-dropgaussian

pip install -e submodules/diff-gaussian-rasterization_fastgs
pip install -e submodules/simple-knn
pip install -e submodules/fused-ssim
```

The SDGO statistics are produced inside the CUDA rasterizer, so rebuild `diff-gaussian-rasterization_fastgs` whenever its sources change. On Windows, set `DISTUTILS_USE_SDK=1` before building.

## Data

Prepare COLMAP-format scenes under `datasets/`:

```
datasets/
├── nerf_llff_data/{fern,flower,fortress,horns,leaves,orchids,room,trex}/
├── mipnerf360/{bicycle,bonsai,counter,garden,kitchen,room,stump}/
└── dtu/scan*/
```

Cameras and the initial point cloud use the training views only. `--n_views` sets the number of input views and `-r` the downsampling factor (`4` = quarter, `8` = eighth resolution).

## Quick Start

```bash
bash scripts/train_sdgo.sh
```

The script trains all eight LLFF scenes at 3 views / 1/4 resolution / 30k iterations, then renders and evaluates each scene and writes `metrics_summary.txt`. A single scene:

```bash
python train.py -s ./datasets/nerf_llff_data/fern -m output/sdgo/fern \
  --eval --n_views 3 -r 4 --iterations 30000 \
  --position_lr_max_steps 30000 --densify_until_iter 15000 \
  --test_iterations 30000 --save_iterations 30000 \
  --sdgo_enable --sdgo_interval 250 --sdgo_start_iter 500 \
  --sdgo_end_iter 15000 --sdgo_seed 0
```

Other protocols and the baseline:

```bash
# Mip-NeRF 360, 12 views
python train.py -s datasets/mipnerf360/bicycle -m output/sdgo_360/bicycle \
  --eval --n_views 12 -r 8 --iterations 30000 --sdgo_enable

# DTU, masked loss, 3 views
python train_dtu_mask.py -s datasets/dtu/scan24 -m output/sdgo_dtu/scan24 \
  --eval --n_views 3 -r 8 --iterations 30000 --sdgo_enable

# Conventional density control on the same data and schedule
python train.py -s ./datasets/nerf_llff_data/fern -m output/baseline/fern \
  --eval --n_views 3 -r 4 --iterations 30000
```

## Evaluation

```bash
python render.py -m output/sdgo/fern -r 4
python metrics.py -m output/sdgo/fern
python stat_metrics.py --root_dir output/sdgo_run1/llff3_sdgo \
  --output_file output/sdgo_run1/llff3_sdgo/metrics_summary.txt
```

`metrics.py` writes `results.json` with PSNR, SSIM and LPIPS; `stat_metrics.py` aggregates all scenes. DTU geometry additionally uses `metric.py --path <root>` for CD-L1 and F-score.

## Configuration

All paper defaults are in `SDGOParams` (`arguments/__init__.py`) and exposed as `--sdgo_*` on both training entry points. Common flags:

| Flag | Default | Meaning |
|---|---:|---|
| `--sdgo_enable` | off | use SDBD / SEGS / SCP topology updates instead of conventional density control |
| `--sdgo_interval` | `250` | iterations between topology updates |
| `--sdgo_start_iter` / `--sdgo_end_iter` | `500` / `15000` | active window |
| `--sdgo_k` | `16` | KNN neighborhood size |
| `--sdgo_budget_ratio` / `--sdgo_budget_cap` | `0.02` / `512` | growth budget per update |
| `--sdgo_lambda_s` / `--sdgo_lambda_r` | `0.05` / `0.01` | structural / redundancy loss weights |
| `--sdgo_exact_recollect` | `0` | re-render statistics after split and merge instead of index remapping |
| `--sdgo_seed` | `0` | fixed Gumbel sampling seed |

Run `python train.py --help` for the full list (48 SDGO options).

## Tests

```bash
python tests/test_sdgo_cpu.py
```

20 CPU checks cover the formulas, projection geometry, Gumbel top-K, moment matching, child initialization, split/merge/prune state remapping, the two losses, a full mocked SDBD → SEGS → SCP update, and CUDA/Python interface consistency.

## Citation

```bibtex
@misc{kong2026sdgo,
  title  = {SDGO: Structure-Aware Dynamic Gaussian Optimization for Sparse-View 3D Gaussian Splatting},
  author = {Kong, Fanhua and Lu, Fanglin and Cao, Hong and Jiang, Shan and Wang, Wenrui and Wu, Bo},
  year   = {2026},
  note   = {Manuscript}
}

@article{ren2025fastgs,
  title   = {FastGS: Training 3D Gaussian Splatting in 100 Seconds},
  author  = {Ren, Shiwei and Wen, Tianci and Fang, Yongchun and Lu, Biao},
  journal = {arXiv preprint arXiv:2511.04283},
  year    = {2025}
}
```

## Acknowledgements

We thank the authors of [DropGaussian](https://github.com/DCVL-3D/DropGaussian_release), [Taming-3DGS](https://github.com/humansensinglab/taming-3dgs), [Speedy-Splat](https://github.com/j-alex-hanson/speedy-splat), [Abs-GS](https://github.com/TY424/AbsGS), [DashGaussian](https://github.com/YouyuChen0207/DashGaussian) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) for releasing their code.

**License**: see `LICENSE` and `LICENSE_GAUSSIAN_SPLATTING.md`; the licenses of the upstream projects apply to their respective components.

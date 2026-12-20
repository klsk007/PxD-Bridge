# PxD-Bridge (EqV3 OMat-G–EdenGNN-Uni) · v2.3.6

[![arXiv](https://img.shields.io/badge/arXiv-2611.41300-b31b1b.svg)](https://arxiv.org/abs/2611.41300)
[![Release](https://img.shields.io/badge/release-v2.3.6-blue.svg)](https://github.com/klsk007/PxD-Bridge/releases/tag/v2.3.6)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**English** | [简体中文](README_zh.md)

> **A frozen EqV3 backbone improves predictions of charge redistribution under strain and internal displacement.**
>
> **Manuscript** [*A Universal Interatomic Potential Already Knows Electron Density*](https://arxiv.org/abs/2611.41300) ([arXiv:2611.41300](https://arxiv.org/abs/2611.41300) · [PDF](https://arxiv.org/pdf/2611.41300))

<p align="center">
  <img src="assets/fig1_architecture.png" alt="PxD-Bridge architecture: frozen EqV3 OMat-G blocks 2, 4, and Norm (7) extracting dual-parity representations X+ and X- through the Dual-parity Bridge into EdenGNN-Uni Conv. 3" width="56%" />
</p>

**PxD-Bridge** predicts the valence pseudo-density of periodic, nonmagnetic materials by grafting frozen representations from a universal interatomic potential trained on >100M energies and forces (**EqV3 OMat-G**) onto a universal electron-density decoder (**EdenGNN-Uni**) through a dual-parity $O(3)$-equivariant bridge.

- **Two universal checkpoints** ([v2.3.6 release assets](https://github.com/klsk007/PxD-Bridge/releases/tag/v2.3.6)): bundled **`PxD-Distill (zero-DFT)`** (`v2.0.0`, distilled on 50,000 teacher crystals with zero DFT density labels) and **`PxD-Bridge-Uni`** (`pxd-bridge-eqv3-edengnn-dft1616.pt`, adapted on 1,616 real VASP `CHGCAR`s spanning all 87 elements plus 2D/1D/vacuum geometries in 2.83 h on one L40 GPU), alongside all three 7-block `AttnRes` probe checkpoints.
- **Direct VASP `CHGCAR(.gz)` & PAW export (`pxd-predict`, `pxd-npz2chgcar`)**: Pure-Python VASP5 `CHGCAR` generation (zero `f2py`/`pymatgen`), built-in reciprocal-space PAW superposition of atomic densities (`--potcar`), and optional PAW `augmentation occupancies` (`--aug-ckpt`) for direct VASP `ICHARG=1` / `ICHARG=11` restarts.
- **Few-shot domain fine-tuning (`pxd-finetune`)**: Adapts to custom chemistries, surfaces, or functionals from 1–20 `CHGCAR`s in ~0.5–2 min on a single GPU while keeping EqV3 frozen.
- **Continual universal scaling (`pxd-continual`, Beta)**: Memory-mapped Sample Bank + Warmup–Stable–Decay (WSD) + adaptive EMA engine for scaling universal checkpoints across growing VASP repositories without full-dataset retraining.
- **7-block depth-attention attribution (`pxd_bridge.attnres`)**: Full-depth $O(3)$-equivariant Attention-Residual probe across EqV3 blocks `B1..B7` and irreps `0e..4o` (`analysis/depth_attnres/`).

---

## Benchmarks

### Reproducing the transfer and band analyses

Run these commands from the repository root with Python and NumPy. They read the packaged benchmark tables and require no model inference.

```bash
python benchmarks/recompute_transfer.py
python benchmarks/band_scf_100/audit_round2_downstream.py
```

The [ten-epoch replication](benchmarks/three_seed_10epoch_replication.json) has six run summaries, three per arm. All runs cover teacher validation, Strain-100, 578 perturbations and four nanotubes. Bulk-1000 is complete for all pretrained seeds and random seed 922806. The [four-epoch control](benchmarks/three_seed_pretraining_control.json) is an independent experiment normalized by the magnitude of the DFT change. Additional seeds and the shallow readout have summary-level coverage.

The [candidate list](benchmarks/periodic600_candidates.csv) distinguishes the two selection batches and the 578 frozen pairs. The [signed scan](benchmarks/strain200_bidirectional_scan.csv) contains all 200 deformations. The [endpoint file](benchmarks/endpoint_cancellation_578.json) records each model's summed endpoint errors and cancellation fraction for each parent. The stored scores reproduce 106 wins on 126 pairs with worse static endpoints, including 99 wins on the 118 pairs where both students have worse endpoints than the teacher.

The [DFT-1616 validation record](benchmarks/dft1616/checkpoint_validation.json) reports held-out voxels within training structures. Error fell from 0.6621% to 0.4382% at epoch 16. The [downstream audit](benchmarks/band_scf_100/downstream_audit.json) reports paired intervals and separates SCF iterations from elapsed time. All three model grids share EdenGNN-Uni PAW occupancies in band calculations. The [tube settings](benchmarks/band_scf_100/tube_input_settings.json) document CHGCAR restarts. The tube DFT counts lack an independently verified atomic initialization. Only bulk comparisons use the verified `ICHARG=2` baseline.

### 1. Real-space valence density & perturbation response

Unless specified, errors are means on the locked DFT grids as a percentage of the valence electron count $N_e$. No test-specific calibration enters these comparisons. For paired perturbations, $q = V\rho$ on the common fractional grid, $\Delta q = q_{\mathrm{perturbed}} - q_{\mathrm{reference}}$, $E_{\Delta,N_e} = 100\,\mathrm{mean}|\Delta q_{\mathrm{model}} - \Delta q_{\mathrm{DFT}}|/N_e$, and $E_{\Delta,\mathrm{rel}} = 100\,\mathrm{mean}|\Delta q_{\mathrm{model}} - \Delta q_{\mathrm{DFT}}|/\mathrm{mean}|\Delta q_{\mathrm{DFT}}|$.

| Blind DFT benchmark | Observable | EdenGNN-Uni | `PxD-Distill` (`v2.0.0`) | **`PxD-Bridge-Uni` (`DFT-1616`)** | `DFT-1616` wins vs. `v2.0.0` | `DFT-1616` wins vs. Eden |
|---|---|---:|---:|---:|---:|---:|
| **Full `bulk1000` (1,000 crystals)** | Total density $E_\rho$ | 1.2309% | 1.2253% | **1.1077%** | **912 / 1,000** (`-0.1176 pp`) | **807 / 1,000** |
| — 965 non-W bulk crystals | Total density $E_\rho$ | 1.2463% | 1.2407% | **1.1220%** | **877 / 965** | **776 / 965** |
| — **35 W-containing crystals** | Total density $E_\rho$ | 0.8087% | 0.7994% | **0.7122%** | **35 / 35** (`100%`) | **31 / 35** |
| **`strain100` (100 pairs)** | Unstrained $E_\rho(0)$ | 1.1433% | 1.0483% | **0.8706%** | **79 / 100** | **77 / 100** |
| | Strained $E_\rho(u)$ | 1.4017% | 1.2341% | **1.0175%** | **84 / 100** | **89 / 100** |
| | Redistribution $E_{\Delta,N_e}$ | 0.7390% | 0.5937% | **0.4928%** | **93 / 100** | **91 / 100** |
| **Extended 578 pairs (79 elements)** | Unperturbed $E_\rho(0)$ | 0.6845% | 0.6755% | **0.5370%** | **516 / 578** (`89.3%`) | **455 / 578** |
| | Perturbed $E_\rho(u)$ | 0.8352% | 0.7726% | **0.6019%** | **543 / 578** (`93.9%`) | **522 / 578** |
| | **Redistribution $E_{\Delta,N_e}$** | 0.4652% | 0.3829% | **0.3002%** | **565 / 578** (`97.8%`) | **572 / 578** (`99.0%`) |
| | Relative $E_{\Delta,\mathrm{rel}}$ | 5.6462% | 4.6957% | **3.6920%** | **565 / 578** | **572 / 578** |
| — Lattice strain (290 pairs) | $E_{\Delta,N_e}$ | 0.3938% | 0.3338% | **0.2599%** | **281 / 290** (`96.9%`) | **285 / 290** (`98.3%`) |
| — Atomic rattle (288 pairs) | $E_{\Delta,N_e}$ | 0.5371% | 0.4323% | **0.3407%** | **284 / 288** (`98.6%`) | **287 / 288** (`99.7%`) |
| **Four MoS₂ nanotubes (OOD vacuum)** | **Total density $E_\rho$** | 1.0408% | 0.9849% | **0.9500%** | **4 / 4** (`100%`) | **4 / 4** (`100%`) |

Per-crystal and per-element archives: [`benchmarks/dft1616/`](benchmarks/dft1616) ([dft1616_manifest.json](benchmarks/dft1616/dft1616_manifest.json), [bulk1000_scores.csv](benchmarks/dft1616/bulk1000_scores.csv), [strain100_scores.csv](benchmarks/dft1616/strain100_scores.csv), [periodic578_per_pair.csv](benchmarks/dft1616/periodic578_per_pair.csv), [periodic578_by_element.csv](benchmarks/dft1616/periodic578_by_element.csv), [tubes.json](benchmarks/dft1616/tubes.json), [summary.json](benchmarks/dft1616/summary.json); matched Eden-FT-1616 control in [eden_ft1616_control.json](benchmarks/eden_ft1616_control.json)).

### 2. Downstream VASP non-SCF band structures (`ICHARG=11`) & SCF restarts (`ICHARG=1`)

Evaluated across 100 held-out unperturbed and 100 matched perturbed crystals (57 strain + 43 rattle, 68 elements; [`benchmarks/band_scf_100/`](benchmarks/band_scf_100)) plus the out-of-distribution $n=17$ (102-atom) and $n=28$ (168-atom) MoS₂ nanotubes:

| Benchmark | Metric | EdenGNN-Uni | `PxD-Distill (zero-DFT)` | **`PxD-Bridge-Uni`** | `PxD-Bridge-Uni` vs. Eden |
|---|---|---:|---:|---:|---:|
| Unperturbed ($n=100$) | Non-SCF band MAE (meV) | 75.2 | 81.1 | **60.8** | `-19.1%` (`62 / 100` wins) |
| | SCF steps (+PAW aug; DFT: 16.49) | 13.83 | 13.80 | **13.69** | `-1.0%` (`29W/50T/21L`; **`-17.0%`, `90/100` vs. DFT**) |
| Perturbed ($n=100$) | Non-SCF band MAE (meV) | 93.1 | 92.2 | **68.9** | `-26.0%` (`68 / 100` wins) |
| — Atomic rattle ($n=43$) | Non-SCF band MAE (meV) | 109.4 | 102.9 | **70.1** | `-35.9%` (`31 / 43` wins) |
| — Nonmetal band gap ($n=44$) | Gap MAE (meV) | 169.5 | 149.0 | **123.5** | `-27.1%` (`32 / 44` wins) |
| Paired gap shift ($n=43$) | $\|\Delta E_g\|$ MAE (meV) / Pearson $R$ | 105.7 / 0.892 | 78.5 / 0.942 | **70.6 / 0.955** | `-33.2%` (`30 / 43` wins) |
| MoS₂ nanotube ($n=17$, OOD) | Shift-aligned 1D band MAE (meV) | 18.0 | 15.6 | **6.0** | **3× lower** (`-66.6%`) |
| MoS₂ nanotube ($n=28$, OOD) | Shift-aligned 1D band MAE (meV) | 21.0 | 17.5 | **7.9** | **2.7× lower** (`-62.6%`) |

On the two nanotubes PxD-Bridge-Uni has the largest raw errors (142.5 and 216.3 meV). Subtracting the mean signed offset compares dispersion only. The gaps need no alignment. On unperturbed bulk crystals, 90/100 require fewer SCF steps with PxD-Bridge-Uni than with atomic superposition and 79/100 have shorter recorded SCF times.

<details>
<summary><b>Ablation studies: non-pretrained EqV3 control, shallow B1–B3 masking, v1.0.0 baseline &amp; X⁻ parity ablation</b> (click to expand)</summary>

#### Matched non-pretrained EqV3 ablation (frozen random-init backbone)

Trained with a frozen randomly initialized EqV3 backbone (`seed=922806`, parameter SHA-256 `09253cc4e8758732f15adcb5a0447ecaf554a678a4d7fba19074208cef1438e3`) under the exact `v2.0.0` architecture (`2,829,951` trainable parameters), independent per-degree RMS calibration, 50,000 teacher crystals, and 4+6 epoch schedule ([random_eqv3_ablation_locked.json](benchmarks/random_eqv3_ablation_locked.json), [random_eqv3_ablation_578.json](benchmarks/random_eqv3_ablation_578.json), ten-epoch replication in [three_seed_10epoch_replication.json](benchmarks/three_seed_10epoch_replication.json), independent four-epoch control in [three_seed_pretraining_control.json](benchmarks/three_seed_pretraining_control.json), shallow B1–B3 readout in [shallow_b123_ablation.json](benchmarks/shallow_b123_ablation.json)):

| Benchmark | Metric | `v2.0.0` (OMat24 pretrained) | `v2.0.0` (random EqV3) | `v1.0.0` (pretrained) | EdenGNN-Uni | Pretrained vs. random `v2` ($\Delta$ pp / wins) |
|---|---|---:|---:|---:|---:|---:|
| Official teacher validation (1,000) | $R_{\mathrm{val}}$ | **5.6368%** | 6.3078% | 7.1025% | — | **-0.6710 pp** |
| 965 non-W bulk crystals | $E_\rho$ | **1.2407%** | 1.3341% | 1.2881% | 1.2463% | **-0.0934 pp** (`877 / 965`, 90.9%) |
| `strain100` (100 pairs) | Unstrained $E_\rho(0)$ | **1.0483%** | 1.2788% | 1.1719% | 1.1433% | **-0.2305 pp** (`87 / 100`, 87.0%) |
| | Strained $E_\rho(u)$ | **1.2341%** | 1.5540% | 1.3961% | 1.4017% | **-0.3199 pp** (`91 / 100`, 91.0%) |
| | Redistribution $E_{\Delta,N_e}$ | **0.5937%** | 0.7773% | 0.6701% | 0.7390% | **-0.1836 pp** (`95 / 100`, 95.0%) |
| Four MoS₂ nanotubes | Total density $E_\rho$ | **0.9849%** | 1.0692% | 1.0148% | 1.0408% | **-0.0843 pp** (`4 / 4`, 100%) |
| Extended 578 pairs (79 elements) | Unperturbed $E_\rho(0)$ | **0.6755%** | 0.7583% | 0.7161% | 0.6845% | **-0.0827 pp** (`514 / 578`, 88.9%) |
| | Perturbed $E_\rho(u)$ | **0.7726%** | 0.8931% | 0.8095% | 0.8352% | **-0.1205 pp** (`532 / 578`, 92.0%) |
| | Redistribution $E_{\Delta,N_e}$ | **0.3829%** | 0.4681% | 0.3895% | 0.4652% | **-0.0852 pp** (`548 / 578`, 94.8%) |

#### Zero-DFT `v2.0.0` vs. no-$X^-$ ablation & `v1.0.0` ([strain100.csv](benchmarks/strain100.csv), [nanotubes.csv](benchmarks/nanotubes.csv), [periodic_table_578.csv](benchmarks/periodic_table_578.csv))

| Extended blind benchmark ($n$, 79 elements) | Metric | `v2.0.0` (dual-parity) | `v2.0.0` (no-$X^-$) | `v1.0.0` (blocks 2/4/7) | EdenGNN-Uni | `v2.0.0` wins vs. Eden | `v2.0.0` wins vs. `v1.0.0` |
|---|---|---:|---:|---:|---:|---:|---:|
| **All pairs (578)** | Unperturbed $E_\rho(0)$ | **0.6755%** | 0.6757% | 0.7161% | 0.6845% | 287 / 578 (`-0.0090 pp`) | 451 / 578 (`-0.0406 pp`) |
| | Perturbed $E_\rho(u)$ | **0.7726%** | 0.7725% | 0.8095% | 0.8352% | 432 / 578 (`-0.0626 pp`) | 438 / 578 (`-0.0369 pp`) |
| | Redistribution $E_{\Delta,N_e}$ | **0.3829%** | 0.3827% | 0.3895% | 0.4652% | **542 / 578** (`93.8%`) | 337 / 578 (`-0.0066 pp`) |
| — Tension (143) / Compression (147) | $E_{\Delta,N_e}$ | **0.3349%** / **0.3328%** | 0.3340% / 0.3324% | 0.3398% / 0.3494% | 0.3916% / 0.3960% | **129/143** · **134/147** | 85/143 · **100/147** |
| **Atomic rattle (288)** | $E_{\Delta,N_e}$ | **0.4323%** | 0.4325% | 0.4346% | 0.5371% | **279 / 288** (`96.9%`) | 152 / 288 |

</details>

---

## Installation

Use Linux with Python 3.10, a C/Fortran compiler, and PyTorch Geometric extensions matching your PyTorch build (reference environment: PyTorch 2.5.1, `torch-geometric` 2.7.0, `e3nn` 0.5.6, ASE 3.28.0, `vesin` 0.6.2, NumPy 2.2.6, SciPy 1.15.3). Install EqV3 (`fairchem`) and EdenGNN in the same environment:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-index torch-scatter torch-sparse torch-cluster -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
python -m pip install 'e3nn==0.5.6' 'torch-geometric==2.7.0' 'timm==0.4.12'

git clone https://github.com/atomicarchitects/equiformer_v3.git ../equiformer_v3
git -C ../equiformer_v3 checkout a7300c58df683dc99cb48027d5bfd4c887486c48
python -m pip install -e ../equiformer_v3/packages/fairchem-core
export EQV3_ROOT="$(cd ../equiformer_v3 && pwd)"
export PYTHONPATH="$EQV3_ROOT:$EQV3_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

python -m pip install 'edengnn @ git+https://github.com/rubenlee11/EdenGNN.git@aee3b65d0a8ebfe7c0922351b82881165eee5244'
python -m pip install .
```

Keep `EQV3_ROOT` and `EQV3_ROOT/src` on `PYTHONPATH` at runtime (see [EqV3 setup](https://github.com/atomicarchitects/equiformer_v3/blob/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/docs/env_setup.md) and [EdenGNN](https://github.com/rubenlee11/EdenGNN/tree/aee3b65d0a8ebfe7c0922351b82881165eee5244)).

## Quick start (`pxd-predict` & `pxd-npz2chgcar`)

Download the upstream EqV3 OMat-G checkpoint and run the two-atom strained Si check (12 × 12 × 12 grid shape and eight archived deformation-density values):

```bash
curl -fL 'https://huggingface.co/mirror-physics/equiformer_v3/resolve/ca3ce91a7109ecce14cd198b67616a9b290ef64a/checkpoint/omat24_gradient.pt' -o omat24_gradient.pt
pxd-predict examples/Si.vasp si.npz --eqv3 omat24_gradient.pt --grid 12 12 12
python examples/check_prediction.py si.npz
```

Predict total pseudo-density (`SAD + deformation_density`) using `--potcar` or `--sad-chgcar`, exporting `.npz` or VASP5 `CHGCAR(.gz)` directly:

```bash
# Download PxD-Bridge-Uni weights and write VASP5 CHGCAR directly — zero VASP calls required
curl -fL 'https://github.com/klsk007/PxD-Bridge/releases/download/v2.3.6/pxd-bridge-eqv3-edengnn-dft1616.pt' -o pxd-bridge-eqv3-edengnn-dft1616.pt
pxd-predict POSCAR CHGCAR --eqv3 omat24_gradient.pt \
  --weights pxd-bridge-eqv3-edengnn-dft1616.pt \
  --potcar POTCAR --grid 48 48 48

# Append PAW augmentation occupancies for VASP ICHARG=1 / ICHARG=11 restarts
curl -fL 'https://huggingface.co/TrueSavage/EdenGNN/resolve/99750f854c9fa93c81f180e17749ea37e38ac307/mp/vasp/EdenGNN-Uni_vasp_aug.ckpt' -o EdenGNN-Uni_vasp_aug.ckpt
pxd-predict POSCAR CHGCAR.gz --eqv3 omat24_gradient.pt \
  --weights pxd-bridge-eqv3-edengnn-dft1616.pt \
  --potcar POTCAR --grid 48 48 48 \
  --aug-ckpt EdenGNN-Uni_vasp_aug.ckpt

# Save compressed .npz archive (pass --chgcar-out CHGCAR to write both; --normalize-nelect for exact SAD integral)
pxd-predict POSCAR prediction.npz --eqv3 omat24_gradient.pt --potcar POTCAR --grid 48 48 48
pxd-npz2chgcar prediction.npz CHGCAR
```

`.npz` fields are in `e/Å³` on fractional coordinates `(i/Nx, j/Ny, k/Nz)`; `CHGCAR` export automatically writes VASP's Fortran column-major `V * rho`.

---

## Fine-tuning on custom VASP densities (`pxd-finetune`)

Adapt `PxD-Bridge` to specific chemistries, surfaces/interfaces, or functionals from 1–20 VASP `CHGCAR(.gz)` files (~0.5–2 min, < 3 GB VRAM on one GPU with EqV3 frozen):

```bash
# 1-shot or few-shot bridge adaptation (764,656 params; recommended for 1–10 structures)
pxd-finetune \
  --eqv3 omat24_gradient.pt \
  --chgcar ref/CHGCAR.gz --potcar ref/POTCAR \
  --val-chgcar pert/CHGCAR.gz --val-potcar pert/POTCAR \
  --scope bridge --epochs 30 --device cuda -o finetuned_bridge.pt

# Multi-structure joint adaptation (2,829,951 params) from a directory or JSON manifest
pxd-finetune \
  --eqv3 omat24_gradient.pt --data-dir ./vasp_runs \
  --scope joint --epochs 25 --lr 1e-4 --decoder-lr 1.5e-5 --device cuda -o finetuned_joint.pt
```

- **Inputs & scopes**: `--chgcar`, `--data-dir`, or `--manifest dataset.json` (`split`: `"train"|"val"`), with `--scope bridge | joint | decoder`. Supports both 3-depth `DualParityBridge` and 7-depth `AttnResBridge` checkpoints, persistent `--feature-cache-dir`, and `--replay-manifest` (`--replay-ratio`).
- **Safeguards**: Stratified uniform + variance-reduced clipped Horvitz–Thompson $|\Delta\rho|$-importance sampling (`--importance-fraction 0.5`, strictly uniform validation), control-variate neutrality penalty (`--neutrality-weight 0.1`), auto mini-batching (`--grad-accum`), and decoupled L2-SP anchoring (`--anchor-weight 1e-2`, `--weight-decay 0.0`, preserving unseen-element embeddings bitwise).
- **Exploratory calibration** used reference geometries for fitting and the corresponding perturbed geometries for validation and checkpoint selection. The one-shot bridge run on `mp-1228633` reduced full-grid error from 3.4774% to 1.8263% (47.5%). The six-structure joint run reduced mean error on 8,192 fixed validation voxels per crystal from 3.3715% to 1.5284% (54.7%). The [case manifest](benchmarks/few_shot_validation.json) documents both protocols and the limits of the archived scores.

## Continual universal pretraining (`pxd-continual`, Beta)

> **Beta**: Use `pxd-continual` to incrementally scale a **universal foundation checkpoint** across growing multi-element VASP repositories (`1.6k → 5k → 50k` structures) without full-dataset retraining or recency bias. Use `pxd-finetune` above for few-shot domain adaptation.

1. **`ingest`**: Stores `delta.npy` (`rho - SAD`), frozen EqV3 features, and compact importance pools once per structure for bounded-LRU `mmap` streaming (< 1 s startup and < 4 GB RAM at $10^4+$ structures; deduplicated by 24-hex SHA-256 geometry hash; `split="val"` isolated from training).
2. **`train` (Warmup–Stable–Decay + EMA)**: Oversamples newly ingested `--batch-tag` cohorts (`--new-weight 3.0`) alongside rare-element-balanced replay during the **Stable** phase, snapshots `trunk.pt` (live weights + EMA + AdamW `m, v` moments) *before* LR decay for seamless future resumption, then forks an in-memory **Uniform Full-Bank Cooldown** pass to export `pxd-predict`-compatible EMA release weights.

```bash
pxd-continual ingest --bank ./dft_bank --eqv3 omat24_gradient.pt \
  --batch-tag batch_2027_01 --data-dir ./new_vasp_runs

pxd-continual train --bank ./dft_bank \
  --resume-trunk ./trunk.pt --trunk-out ./trunk.pt \
  --base-weights pxd-bridge-eqv3-edengnn-dft1616.pt \
  -o ./pxd-bridge-uni-next.pt \
  --stable-steps 600 --cooldown-steps 200 --device cuda

pxd-continual status --bank ./dft_bank
```

## Mechanistic depth-attention probe (`pxd_bridge.attnres`)

Inspect which internal EqV3 OMat-G blocks (`B1..B7`) and $O(3)$ irreps (`0e..4o`) drive density and perturbation response, or reproduce **Extended Data Fig. 1** ([`analysis/depth_attnres/`](analysis/depth_attnres)):

```python
from ase.io import read
from pxd_bridge.density import Predictor

pred = Predictor("omat24_gradient.pt", weights="pxd-bridge-attnres-dft1616-scratch.pt", device="cuda")
atoms = read("examples/Si.vasp")

probe = pred.probe_attention(atoms)
print(probe["irrep_labels"])     # ('0e', '1o', '2e', '3o', '4e', '1e', '2o', '3e', '4o')
print(probe["matrix"].round(3))  # (9, 7) attention matrix over B1..B7
deform_rho = pred.predict(atoms, shape=(24, 24, 24))
```

```bash
curl -fL 'https://github.com/klsk007/PxD-Bridge/releases/download/v2.3.6/pxd-bridge-attnres-dft1616-scratch.pt' -o pxd-bridge-attnres-dft1616-scratch.pt
python -m pxd_bridge.attnres
python analysis/depth_attnres/plot_depth_attnres.py
```

---

## Checkpoints, changelog & credit

| Artifact | SHA-256 |
|---|---|
| Bundled `PxD-Distill (zero-DFT)` checkpoint (`v2.0.0`) | `10a4f286cd02ef1f52c4964a26a0730c2517784b258849b04a6637c71aeb7f45` |
| Universal `PxD-Bridge-Uni` checkpoint (`pxd-bridge-eqv3-edengnn-dft1616.pt`, recommended) | `9ca1b78fcc28ed005771e2a715d79635a62d596ccc630d4b17b21bff812ae5d2` |
| 7-block `AttnRes` probe — zero-DFT teacher distillation (`pxd-bridge-attnres-zero-dft.pt`) | `c7e885c27d11a99d21e33f3d1718011bfb09f182f0ee79cea4167dd03f08d373` |
| 7-block `AttnRes` probe — teacher → 1,616 DFT (`pxd-bridge-attnres-teacher-to-dft1616.pt`) | `9ea873d8808f4b772f8c88afff4120c7184e62f682a18e14ba77addfcf4bb8cd` |
| 7-block `AttnRes` probe — 1,616 DFT scratch (`pxd-bridge-attnres-dft1616-scratch.pt`) | `181afd757a97e9899c35515a305380f39eaa6c60a9c2ec180403aad77ab5ad19` |
| Frozen EqV3 OMat-G encoder (`omat24_gradient.pt`) | `1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b` |
| EdenGNN-Uni VASP pseudo-density teacher | `b9ea9e299a575c9260ce3841010803149d9b7bf68dba1871f8e43a153ab4d456` |

<details>
<summary><b>Release history (v2.0.0 – v2.3.6)</b> (click to expand)</summary>

- **v2.3.6** consolidates the Python wheel and all five SHA-256-verified checkpoints (`PxD-Distill`, `PxD-Bridge-Uni`, and the three 7-block `AttnRes` probes) into a single release, adds direct `curl` checkpoint download commands in Quick Start, and lowers the build requirement to `setuptools>=64` for offline HPC installations. Prediction weights and benchmark archives are unchanged.
- **v2.3.5** adds the ten-epoch replication summaries, full signed strain scans, candidate selection, endpoint cancellation and downstream audits. The prediction weights are unchanged.
- **v2.3.1 – v2.3.4**: Added `pxd-continual` (Beta) `mmap` Sample Bank + WSD + adaptive EMA continual universal pretraining engine; added 7-block `AttnResBridge` support, `--feature-cache-dir`, and fast header-deduplicated `--replay-manifest` / `--replay-data-dir` to `pxd-finetune`; hardened multi-GPU `cuda:<index>` placement, VASP 6.4+ HDF5 species tokens & fractional-valency / multi-block `POTCAR` parsing, Horvitz–Thompson pure-importance weighting, self-contained WSD trunk resumption, and archived selected control and ablation results (`shallow_b123_ablation.json`, `eden_ft1616_control.json`, `three_seed_pretraining_control.json`, `tube_n28_summary.json`, `dft1616_manifest.json`, `attn_stats_pert_probe.json`).
- **v2.3.0**: Added 7-block $O(3)$-equivariant `AttnResBridge` attribution probe (`pxd_bridge.attnres`), 100-pair downstream VASP `ICHARG=11` band / `ICHARG=1` SCF benchmarks (`benchmarks/band_scf_100/`), and Extended Data Fig. 1 scripts (`analysis/depth_attnres/`).
- **v2.2.0**: Native pure-Python VASP5 `CHGCAR(.gz)` export, optional PAW `augmentation occupancies` (`--aug-ckpt`), `--normalize-nelect`, and `pxd-npz2chgcar`.
- **v2.1.0 – v2.1.1**: Added `pxd-finetune` (stratified uniform + variance-reduced Horvitz–Thompson voxel sampling, neutrality regularization, L2-SP anchoring), built-in reciprocal-space `POTCAR` SAD (`pxd_bridge.sad`), and the universal `PxD-Bridge-Uni` (`DFT-1616`) checkpoint.
- **v2.0.0**: Dual-parity EqV3 representations ($X^+$ and $X^-$) with right-handed inversion, per-degree RMS-normalized full-channel readout, 8 short-range Gaussians ($0.75\text{–}3.75$ Å) + learned scalar projection, 8 cosine-enveloped sinusoidal radial functions + `asinh` neighbor updates, multi-path CG couplings, and lower-variance 50k teacher distillation (`R_val`: `7.1025% → 5.6368%`).

</details>

Please credit the upstream [EquiformerV3 paper](https://arxiv.org/abs/2604.09130) and [EdenGNN paper](https://doi.org/10.1038/s42256-026-01326-5) ([EdenGNN-Uni weights & config](https://huggingface.co/TrueSavage/EdenGNN/tree/99750f854c9fa93c81f180e17749ea37e38ac307/mp/vasp)).

## Acknowledgments

We are deeply grateful to the **EdenGNN team** for openly releasing their pretrained universal VASP pseudo-density weights (`EdenGNN-Uni`), model configurations, pseudopotential specifications (`pseudo.json`), evaluation protocols, and code under the MIT License, and to the **EquiformerV3** and **FAIR Chemistry** teams for releasing the EqV3 OMat-G universal interatomic potential.

## Contact & license

- **Xin Chen** — [xin.chen@iat.cn](mailto:xin.chen@iat.cn)
- PxD-Bridge code and released bridge/decoder checkpoints are licensed under the [MIT License](LICENSE) (upstream EdenGNN notice in [licenses/EdenGNN-MIT.txt](licenses/EdenGNN-MIT.txt); EqV3 OMat-G remains subject to its upstream license).

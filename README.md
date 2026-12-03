# PxD-Bridge (EqV3 OMat-G–EdenGNN-Uni) · v2.1.1

> **Universal potentials can donate representations for electron-density response.**

<p align="center">
  <img src="assets/pxd_bridge_paradigm.png" alt="PxD-Bridge paradigm: frozen EqV3 OMat-G encoder donating dual-parity O(3) representations through DualParityBridge to EdenGNN-Uni density decoder, two-stage teacher-only and DFT-1584 training, and zero-calibration blind benchmark results" width="100%" />
</p>

PxD-Bridge predicts the valence pseudo-density of periodic, nonmagnetic materials. It connects frozen representations from a universal interatomic potential trained on energies and forces (EqV3 OMat-G) to a universal electron-density decoder (EdenGNN-Uni), using only teacher density targets on 50,000 bulk crystals and no new DFT density labels.

Version **2.1.1** refines the fine-tuning optimizer (`pxd-finetune`) with unbiased stratified uniform + Horvitz–Thompson importance voxel sampling, control-variate charge-neutrality regularization, automatic mini-batch gradient accumulation (`--grad-accum`), decoupled L2-SP anchor decay toward the pretrained weights (`weight_decay=0.0`), and a VASP `CHGCAR` negative-scale Cartesian coordinate fix, built on top of the **2.0.0** dual-parity $O(3)$-equivariant bridge (`DualParityBridge`).

This software accompanies *Knowledge Transfer from a Universal Interatomic Potential to a Universal Electron Density Model*. The [v2.1.1 release](https://github.com/klsk007/PxD-Bridge/releases/tag/v2.1.1) includes the installable Python wheel (`pxd-predict` + `pxd-finetune`), the bundled teacher-only `v2.0.0` weights, and the optional real-DFT fine-tuned checkpoints (**`DFT-1584`** [recommended, `v2.1.1`, all 87/87 elements] and `DFT-1544`). Supply the original EqV3 OMat-G encoder checkpoint separately.

## What's new in v2.1.x

- **`pxd-finetune` CLI and Python API (`pxd_bridge.finetune`)**: Few-shot and domain adaptation on user VASP `CHGCAR` / `CHGCAR.gz` files while keeping EqV3 OMat-G frozen (one-shot EqV3 feature caching, unbiased stratified uniform + clipped Horvitz–Thompson $|\Delta\rho|$-importance sampling, control-variate zero-integral neutrality penalty, automatic mini-batch `--grad-accum`, decoupled L2-SP anchor decay toward pretrained weights, and `--scope bridge | joint | decoder`).
- **Built-in VASP PAW SAD (`pxd_bridge.sad`)**: Automatically computes exact reciprocal-space PAW atomic superposition densities directly from single- or multi-species VASP `POTCAR` files (`--potcar`), alongside explicit `--sad-chgcar` support (with `v2.1.1` fixing negative volume scaling factors in Cartesian `CHGCAR` files).
- **Custom weights & POTCAR inference**: `pxd-predict` and `Predictor` now accept `--weights custom.pt` and `--potcar POTCAR` (in addition to `--sad-chgcar`).

## What changed in v2.0.0

1. **Dual-parity EqV3 representations ($X^+$ and $X^-$) with right-handed inversion**: `Encoder` retains both the natural-parity $(-1)^\ell$ and unnatural-parity $-(-1)^\ell$ components ($\ell = 1\dots 4$) from the two EqV3 passes at zero extra inference cost, routing $X^-$ directly into the `1e`, `2o`, `3e`, and `4o` channels while keeping the inverted periodic cell right-handed ($\det C > 0$).
2. **Per-degree RMS-normalized full-channel layer readout**: Normalizes EqV3 blocks 2, 4, and 7 per angular degree before full $128 \to 128$ mixing (fixing the $\sim 15\times$ raw scale mismatch and arbitrary 64/64 split in `v1.0.0`).
3. **Short-range radial coverage and non-saturating neighbor updates**: Replaces the 4 Gaussians ($1.65\text{–}3.75$ Å) and fixed random scalar projection with 8 Gaussians covering $0.75\text{–}3.75$ Å plus a learned $128 \to 6$ scalar projection; replaces monomials $d\dots d^5$ and saturating `tanh` in `NeighborCorrection` with 8 orthogonal Bessel radial basis functions, non-saturating `asinh` standardization, and 16 message channels.
4. **Multi-path Clebsch–Gordan couplings and cleanup**: Expands every active output irrep to multi-path CG tensor products with decoupled direct/tensor-product gates, removes dead parameters (`right[0,5,6]`) and the mathematically zero `64x0o` / `axial` branch, and zero-initializes element embeddings for safe unseen-element fallback.
5. **Lower-variance teacher distillation**: Trained strictly on the same 50,000 bulk teacher structures (4 epochs frozen decoder + 6 epochs joint bridge/decoder; 256 probes/structure; 13-group active hidden-state loss + noiseless teacher coefficient supervision). Official 1,000-crystal validation relative RMSE dropped from **7.1025%** (`v1.0.0`) to **5.6368%** (`v2.0.0`; matched no-$X^-$ ablation: **5.7978%**). Total trainable parameters: 2,829,951 (764,656 bridge + 2,065,295 decoder).

## Zero-calibration benchmarks

All scores below are zero-calibration means (% of total valence electron count), evaluated on the exact locked grids and reference protocols of `v1.0.0`.

| Zero-calibration benchmark | v2.0.0 (dual-parity) | v1.0.0 (blocks 2/4/7) | EdenGNN-Uni | v2.0.0 wins vs Eden | v2.0.0 wins vs v1.0.0 |
|---|---:|---:|---:|---:|---:|
| Official teacher validation $R_{\mathrm{val}}$, 1,000 crystals | **5.6368%** | 7.1025% | — | — | — |
| Total density, 965 non-W bulk crystals | **1.2407%** | 1.2881% | 1.2463% | 439 / 965 | 782 / 965 |
| Total density, 100 unstrained structures | **1.0483%** | 1.1719% | 1.1433% | 70 / 100 | 80 / 100 |
| Total density, 100 strained structures | **1.2341%** | 1.3961% | 1.4017% | 80 / 100 | 81 / 100 |
| Strain-induced charge redistribution, 100 pairs ($E_{\Delta,N_e}$) | **0.5937%** | 0.6701% | 0.7390% | 85 / 100 | 81 / 100 |
| — Tension subset (50 pairs, $E_{\Delta,N_e}$) | **0.5832%** | 0.6425% | 0.7259% | 41 / 50 | 40 / 50 |
| — Compression subset (50 pairs, $E_{\Delta,N_e}$) | **0.6042%** | 0.6977% | 0.7521% | 44 / 50 | 41 / 50 |
| Total density, four MoS₂ nanotubes | **0.9849%** | 1.0148% | 1.0408% | 4 / 4 | 3 / 4 |

The archived paired scores and individual tube errors are in [strain100.csv](benchmarks/strain100.csv) and [nanotubes.csv](benchmarks/nanotubes.csv).

### Extended full-periodic-table blind benchmark (578 pairs, 79 elements)

To evaluate generalization across chemistry and out-of-distribution structural perturbations beyond the original locked sets, we constructed an expanded nonmagnetic VASP blind benchmark (`ISPIN=1`, `ENCUT=520 eV`, `EDIFF=1e-6`, `PREC=Accurate`, `LASPH=.TRUE.`, matched fine FFT grids `NGXF/NGYF/NGZF`, local PAW-PBE potentials matching EdenGNN's `pseudo.json`, disjoint from `strain100`) comprising **578 reference–perturbed pairs** (1–42 atoms/cell, **79 distinct elements**) split between **lattice strain** (290 pairs: 143 tension + 147 compression) and **random atomic displacements / rattle** (288 pairs).

| Extended blind benchmark ($n$, 79 elements) | Metric | v2.0.0 (dual-parity) | v2.0.0 (no-$X^-$ ablation) | v1.0.0 (blocks 2/4/7) | EdenGNN-Uni | v2.0.0 wins vs Eden | v2.0.0 wins vs v1.0.0 |
|---|---|---:|---:|---:|---:|---:|---:|
| **All pairs (578)** | Unperturbed total density $E_\rho(0)$ | **0.6755%** | 0.6757% | 0.7161% | 0.6845% | 287 / 578 (`-0.0090 pp`) | 451 / 578 (`-0.0406 pp`) |
| | Perturbed total density $E_\rho(u)$ | **0.7726%** | 0.7725% | 0.8095% | 0.8352% | 432 / 578 (`-0.0626 pp`) | 438 / 578 (`-0.0369 pp`) |
| | Charge redistribution $E_{\Delta,N_e}$ | **0.3829%** | 0.3827% | 0.3895% | 0.4652% | **542 / 578** (`93.8%`, `-0.0823 pp`) | 337 / 578 (`-0.0066 pp`) |
| | Relative redistribution $E_{\Delta,\mathrm{rel}}$ | **4.6957%** | 4.6895% | 4.8131% | 5.6462% | **542 / 578** (`-0.9505 pp`) | 337 / 578 (`-0.1174 pp`) |
| **Lattice strain (290)** | Perturbed total density $E_\rho(u)$ | **0.7734%** | 0.7743% | 0.8120% | 0.8115% | 186 / 290 (`-0.0381 pp`) | 217 / 290 (`-0.0386 pp`) |
| | Charge redistribution $E_{\Delta,N_e}$ | **0.3338%** | 0.3332% | 0.3447% | 0.3938% | **263 / 290** (`90.7%`, `-0.0600 pp`) | 185 / 290 (`-0.0108 pp`) |
| — Tension (143) | $E_\rho(u)$ / $E_{\Delta,N_e}$ | **0.8227%** / **0.3349%** | 0.8201% / 0.3340% | 0.8571% / 0.3398% | 0.8533% / 0.3916% | 91 / 143 · **129 / 143** | 101 / 143 · 85 / 143 |
| — Compression (147) | $E_\rho(u)$ / $E_{\Delta,N_e}$ | **0.7255%** / **0.3328%** | 0.7297% / 0.3324% | 0.7681% / 0.3494% | 0.7709% / 0.3960% | 95 / 147 · **134 / 147** | **116 / 147** · **100 / 147** |
| **Atomic displacement / rattle (288)** | Perturbed total density $E_\rho(u)$ | **0.7717%** | 0.7707% | 0.8070% | 0.8590% | **246 / 288** (`85.4%`, `-0.0873 pp`) | 221 / 288 (`-0.0353 pp`) |
| | Charge redistribution $E_{\Delta,N_e}$ | **0.4323%** | 0.4325% | 0.4346% | 0.5371% | **279 / 288** (`96.9%`, `-0.1048 pp`) | 152 / 288 (`-0.0023 pp`) |

The full per-crystal scores and bootstrap summary (with 95% confidence intervals) are archived in [periodic_table_578.csv](benchmarks/periodic_table_578.csv) and [periodic_table_578_summary.json](benchmarks/periodic_table_578_summary.json). Note that on these nonmagnetic bulk crystals, `v2.0.0` and its matched no-$X^-$ ablation achieve nearly identical DFT accuracy—showing that most of the real-space DFT gain over `v1.0.0` stems from the per-degree RMS-normalized layer readout, short-range `<1.65 Å` radial coverage, non-saturating neighbor updates, expanded multi-path CG couplings, and dead-channel cleanup—while the dual-parity $X^-$ branch preserves exact $O(3)$ completeness and reduces official teacher validation $R_{\mathrm{val}}$ (`5.6368%` vs `5.7978%`).

### Matched non-pretrained EqV3 ablation (frozen random-init backbone)

To verify that `v2.0.0`'s transfer gains depend on OMat24 interatomic-potential pretraining rather than the stronger `DualParityBridge` and decoder alone, we trained an exact matched control (`v2.0.0 random EqV3`) using a frozen randomly initialized EqV3 backbone (`seed=922806`, parameter SHA-256 `09253cc4e8758732f15adcb5a0447ecaf554a678a4d7fba19074208cef1438e3`, identical to the original paper's `matched_pretraining` control) with the exact same `v2.0.0` architecture (`2,829,951` trainable parameters), independent per-degree RMS scale calibration, 50,000 teacher crystals, and 4+6 epoch schedule.

| Benchmark | Metric | v2.0.0 (OMat24 pretrained) | v2.0.0 (random EqV3) | v1.0.0 (pretrained) | EdenGNN-Uni | Pretrained v2 vs random v2 ($\Delta$ pp / wins) | Random v2 wins vs Eden |
|---|---|---:|---:|---:|---:|---:|---:|
| Official teacher validation (1,000) | $R_{\mathrm{val}}$ | **5.6368%** | 6.3078% | 7.1025% | — | **-0.6710 pp** | — |
| Total density, 965 non-W bulk crystals | $E_\rho$ | **1.2407%** | 1.3341% | 1.2881% | 1.2463% | **-0.0934 pp** (`877 / 965`, 90.9%) | 83 / 965 |
| `strain100` (100 pairs) | Unstrained $E_\rho(0)$ | **1.0483%** | 1.2788% | 1.1719% | 1.1433% | **-0.2305 pp** (`87 / 100`, 87.0%) | 22 / 100 |
| | Strained $E_\rho(u)$ | **1.2341%** | 1.5540% | 1.3961% | 1.4017% | **-0.3199 pp** (`91 / 100`, 91.0%) | 26 / 100 |
| | Redistribution $E_{\Delta,N_e}$ | **0.5937%** | 0.7773% | 0.6701% | 0.7390% | **-0.1836 pp** (`95 / 100`, 95.0%) | 39 / 100 |
| Four MoS₂ nanotubes | Total density $E_\rho$ | **0.9849%** | 1.0692% | 1.0148% | 1.0408% | **-0.0843 pp** (`4 / 4`, 100%) | 0 / 4 |
| Extended 578 pairs (79 elements) | Unperturbed $E_\rho(0)$ | **0.6755%** | 0.7583% | 0.7161% | 0.6845% | **-0.0827 pp** (`514 / 578`, 88.9%) | 77 / 578 |
| | Perturbed $E_\rho(u)$ | **0.7726%** | 0.8931% | 0.8095% | 0.8352% | **-0.1205 pp** (`532 / 578`, 92.0%) | 117 / 578 |
| | Redistribution $E_{\Delta,N_e}$ | **0.3829%** | 0.4681% | 0.3895% | 0.4652% | **-0.0852 pp** (`548 / 578`, 94.8%) | 271 / 578 |
| — Lattice strain (290 pairs) | Redistribution $E_{\Delta,N_e}$ | **0.3338%** | 0.4086% | 0.3447% | 0.3938% | **-0.0748 pp** (`268 / 290`, 92.4%) | 98 / 290 |
| — Atomic rattle (288 pairs) | Redistribution $E_{\Delta,N_e}$ | **0.4323%** | 0.5279% | 0.4346% | 0.5371% | **-0.0956 pp** (`280 / 288`, 97.2%) | 173 / 288 |

Without OMat24 pretraining, the identical `v2.0.0` bridge and decoder underperform both `EdenGNN-Uni` and pretrained `v1.0.0` on every blind benchmark, confirming that OMat24 energy/force pretraining is the essential source of cross-task density transfer while the `v2.0.0` bridge improvements unlock that representation without degrading static accuracy. Full summaries are archived in [random_eqv3_ablation_locked.json](benchmarks/random_eqv3_ablation_locked.json) and [random_eqv3_ablation_578.json](benchmarks/random_eqv3_ablation_578.json), and per-crystal scores on all 578 pairs are included in [periodic_table_578.csv](benchmarks/periodic_table_578.csv).

For the paired metric, define $q=V\rho$ on the common fractional grid and $\Delta q=q_{\mathrm{perturbed}}-q_{\mathrm{reference}}$. The per-crystal error is $100\,\mathrm{mean}_{\mathrm{grid}}|\Delta q_{\mathrm{model}}-\Delta q_{\mathrm{DFT}}|/N_e$, where $N_e$ is the unperturbed valence electron count (and $E_{\Delta,\mathrm{rel}} = 100\,\mathrm{mean}_{\mathrm{grid}}|\Delta q_{\mathrm{model}}-\Delta q_{\mathrm{DFT}}|/\mathrm{mean}_{\mathrm{grid}}|\Delta q_{\mathrm{DFT}}|$). The table averages those percentages with equal weight per crystal. The field called `deformation_density` in the output is the density correction to the atomic superposition **at one geometry**. Compute the paired response from the total fields at both geometries.

## Installation

Use a Linux environment with Python 3.10, a C/Fortran compiler, and the PyTorch Geometric extensions matching the PyTorch build. The reference CPU inference used PyTorch 2.5.1, torch-geometric 2.7.0, e3nn 0.5.6, ASE 3.28.0, vesin 0.6.2, NumPy 2.2.6 and SciPy 1.15.3. EqV3 uses its own fairchem source tree. EdenGNN supplies the neural-network layer definitions.

From the root of this checkout, install the two upstream implementations in the same environment. The example below uses the PyTorch 2.5.1 CUDA 12.1 build, which also supports CPU inference.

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

Keep the EqV3 source root on `PYTHONPATH` when running predictions. Its checkpoint resolves model classes under `experimental`. More environment details are in the [EqV3 setup instructions](https://github.com/atomicarchitects/equiformer_v3/blob/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/docs/env_setup.md) and the [EdenGNN source checkout](https://github.com/rubenlee11/EdenGNN/tree/aee3b65d0a8ebfe7c0922351b82881165eee5244).

## First prediction

Download the upstream OMat24 gradient checkpoint. The inference command verifies the SHA-256 of both checkpoints before use.

```bash
curl -fL 'https://huggingface.co/mirror-physics/equiformer_v3/resolve/ca3ce91a7109ecce14cd198b67616a9b290ef64a/checkpoint/omat24_gradient.pt' -o omat24_gradient.pt
pxd-predict examples/Si.vasp si.npz --eqv3 omat24_gradient.pt --grid 12 12 12
python examples/check_prediction.py si.npz
```

The example is a two-atom Si primitive cell with one lattice vector stretched by 2%. The check compares probe values against the original research implementation. In a CPU comparison over all 1,728 grid points of Si, the maximum absolute difference between the packaged wheel and the research implementation was $5.2\times 10^{-8}$ electrons/Å³.

For a total pseudo-density, pass either a precomputed **superposition of atomic densities** (`--sad-chgcar SAD.CHGCAR`) or a VASP PAW `POTCAR` (`--potcar POTCAR` with `--grid`) so `pxd-predict` computes the matched PAW SAD automatically:

```bash
pxd-predict POSCAR prediction.npz --eqv3 omat24_gradient.pt --sad-chgcar SAD.CHGCAR
# or directly from a VASP POTCAR:
pxd-predict POSCAR prediction.npz --eqv3 omat24_gradient.pt --potcar POTCAR --grid 48 48 48
# or using fine-tuned weights:
pxd-predict POSCAR prediction.npz --eqv3 omat24_gradient.pt --weights finetuned.pt --potcar POTCAR --grid 48 48 48
```

Both fields have units of electrons/Å³ and are indexed as `[i,j,k]` at fractional coordinates `(i/Nx,j/Ny,k/Nz)`. The output always contains `deformation_density`. Supplying `--sad-chgcar` or `--potcar` also writes `pseudo_density = SAD + deformation_density`. Each geometry needs its own atomic reference. The electronic observable is the spin-summed VASP pseudo-valence density. No new self-consistent calculation is used by the predictor.

## Fine-tuning on custom VASP densities

Use `pxd-finetune` to adapt `PxD-Bridge` to new chemistries, surfaces/interfaces, functionals, or PAW variants using as few as 1–20 VASP `CHGCAR` / `CHGCAR.gz` snapshots. The EqV3 OMat-G encoder stays frozen and its dual-parity features are cached once per structure before optimization, keeping peak memory low (< 3 GB) and runtime to ~0.5–2 minutes on a single GPU.

```bash
# 1-shot or few-shot bridge fine-tuning (764,656 trainable params; recommended for 1–10 structures)
pxd-finetune \
  --eqv3 omat24_gradient.pt \
  --chgcar ref/CHGCAR.gz \
  --potcar ref/POTCAR \
  --val-chgcar pert/CHGCAR.gz \
  --val-potcar pert/POTCAR \
  --scope bridge --epochs 30 --device cuda \
  -o finetuned_bridge.pt

# Multi-structure joint fine-tuning (2,829,951 params) from a folder of VASP runs or JSON manifest
pxd-finetune \
  --eqv3 omat24_gradient.pt \
  --data-dir ./vasp_runs \
  --scope joint --epochs 25 --lr 1e-4 --decoder-lr 1.5e-5 --device cuda \
  -o finetuned_joint.pt
```

- **Input options**: `--chgcar` (1 or more files paired with `--potcar` or `--sad-chgcar`), `--data-dir` (subfolders containing `CHGCAR(.gz)` + `POTCAR` or `SAD.CHGCAR(.gz)`), or `--manifest dataset.json` (`[{"chgcar": ..., "potcar": ..., "split": "train"|"val"}]`).
- **Trainable scopes & anti-overfitting safeguards**: `--scope bridge` (default, 764,656 params), `--scope joint` (2,829,951 params, bridge + low-LR decoder), or `--scope decoder` (2,065,295 params). Unbiased stratified uniform + clipped Horvitz–Thompson $|\Delta\rho|$-importance voxel sampling (`--importance-fraction 0.5`), control-variate zero-integral neutrality regularization (`--neutrality-weight 0.1`), automatic mini-batch gradient accumulation (`--grad-accum 0` → `min(8, n_train)`), and decoupled L2-SP anchor decay toward pretrained weights (`--anchor-weight 1e-2`, `--weight-decay 0.0`) prevent overfitting while keeping unseen-element embeddings bitwise intact.
- **Verified `v2.1.1` GPU sanity benchmarks** (unseen perturbed geometries from the extended blind set):
  - **1-shot `--scope bridge`** (`mp-1228633` unperturbed `ref` → unseen rattled `pert`, ~30 s on 1 L40): full-grid $E_\rho$ dropped from **3.4774%** to **1.8263%** (`-1.6511 pp`, `-47.5%` relative; improved over `v2.1.0`'s `1.8844%`).
  - **6-structure `--scope joint`** (6 high-error `ref` crystals → 6 unseen perturbed `pert` crystals via `--manifest`, auto `grad_accum=6`, 1 L40): mean $E_\rho$ dropped monotonically from **3.3715%** to **1.5284%** (`-1.8431 pp`, `-54.7%` relative; improved over `v2.1.0`'s `1.5886%`), with unseen-element (`W`) embeddings preserved bitwise identically.

## Optional real-DFT fine-tuned checkpoints (`DFT-1584` & `DFT-1544`)

Alongside the bundled **teacher-only** checkpoint (trained solely on EdenGNN-Uni targets over 50,000 bulk crystals with zero DFT density labels), the [v2.1.1 release](https://github.com/klsk007/PxD-Bridge/releases/tag/v2.1.1) provides two optional real-DFT fine-tuned checkpoints starting from the bundled `v2.0.0` weights (EqV3 OMat-G frozen, `--scope joint`):

- **`DFT-1584` (recommended, `pxd-bridge-eqv3-edengnn-dft1584.pt`)**: fine-tuned with the **`v2.1.1`** unbiased optimizer (`grad_accum=8`, stratified uniform + clipped Horvitz–Thompson importance sampling, control-variate neutrality penalty `0.1`, `weight_decay=0.0`, decoupled L2-SP `1e-2`, 16 epochs) on **1,584 archived nonmagnetic PAW-PBE VASP `CHGCAR` grids** (1,544 non-W + 40 W crystals) covering **all 87 / 87** EdenGNN training elements (disjoint by MP ID and geometry from all blind test sets).
- **`DFT-1544` (`pxd-bridge-eqv3-edengnn-dft1544.pt`)**: earlier `v2.1.0` run on the 1,544 non-W crystals (86 elements, 8 epochs), retained for transparent comparison.

| Zero-calibration benchmark | Observable | EdenGNN-Uni | Teacher-only (`v2.0.0`) | `DFT-1544` (`v2.1.0`) | **`DFT-1584` (`v2.1.1`)** | `DFT-1584` wins vs. `v2.0.0` | `DFT-1584` wins vs. `DFT-1544` | `DFT-1584` wins vs. Eden |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Full `bulk1000` (1,000, zero exclusions)** | Total density $E_\rho$ | 1.2309% | 1.2253% | 1.1384% | **1.1107%** | **899 / 1,000** (`-0.1146 pp`) | **762 / 1,000** (`-0.0277 pp`) | **804 / 1,000** |
| — 965 non-W bulk crystals | Total density $E_\rho$ | 1.2463% | 1.2407% | 1.1524% | **1.1246%** | **872 / 965** | **741 / 965** | **780 / 965** |
| — **35 W-containing crystals** | Total density $E_\rho$ | 0.8087% | 0.7994% | 0.7511% | **0.7272%** | **27 / 35** (`-0.0722 pp`) | **21 / 35** (`-0.0239 pp`) | **24 / 35** |
| **`strain100` (100 pairs)** | Unstrained $E_\rho(0)$ | 1.1433% | 1.0483% | 0.9172% | **0.9067%** | 72 / 100 | 54 / 100 | 73 / 100 |
| | Strained $E_\rho(u)$ | 1.4017% | 1.2341% | 1.0582% | **1.0405%** | **83 / 100** | 52 / 100 | **89 / 100** |
| | Redistribution $E_{\Delta,N_e}$ | 0.7390% | 0.5937% | 0.5006% | **0.4960%** | **93 / 100** | 54 / 100 | **90 / 100** |
| **Extended 578 pairs (79 elements)** | Unperturbed $E_\rho(0)$ | 0.6845% | 0.6755% | 0.5713% | **0.5417%** | **516 / 578** (`89.3%`) | **436 / 578** (`-0.0296 pp`) | **459 / 578** |
| | Perturbed $E_\rho(u)$ | 0.8352% | 0.7726% | 0.6340% | **0.6057%** | **543 / 578** (`93.9%`) | **431 / 578** (`-0.0283 pp`) | **526 / 578** |
| | **Redistribution $E_{\Delta,N_e}$** | 0.4652% | 0.3829% | 0.3049% | **0.3006%** | **566 / 578** (`97.9%`) | **349 / 578** (`-0.0042 pp`) | **572 / 578** (`99.0%`) |
| | Relative $E_{\Delta,\mathrm{rel}}$ | 5.6462% | 4.6957% | 3.7503% | **3.6975%** | **566 / 578** | **349 / 578** | **572 / 578** |
| — Lattice strain (290 pairs) | $E_{\Delta,N_e}$ | 0.3938% | 0.3338% | 0.2645% | **0.2607%** | **282 / 290** (`97.2%`) | **167 / 290** | **285 / 290** (`147/147` comp.) |
| — Atomic rattle (288 pairs) | $E_{\Delta,N_e}$ | 0.5371% | 0.4323% | 0.3456% | **0.3409%** | **284 / 288** (`98.6%`) | **182 / 288** | **287 / 288** (`99.7%`) |
| **Four MoS₂ nanotubes** | **Total density $E_\rho$** | 1.0408% | 0.9849% | 1.1428% | **0.9731%** | **3 / 4** (`-0.0118 pp`) | **4 / 4** (`-0.1697 pp`) | **4 / 4** (`100%`) |

With the `v2.1.1` unbiased fine-tuning fixes and 40 added W structures, **`DFT-1584` achieves a clean sweep across every single blind benchmark**—eliminating `DFT-1544`'s degradation on vacuum-embedded MoS₂ nanotubes (`1.1428%` → **`0.9731%`**, surpassing even teacher-only `v2.0.0`'s `0.9849%`), cutting `bulk1000` error to **`1.1107%`** (`899/1,000` vs. teacher-only, `762/1,000` vs. `DFT-1544`), lowering the 35 held-out W crystals to **`0.7272%`** (median `0.6254%`), breaking below `0.50%` on `strain100` (`0.4960%`), and winning **99.0% (572 / 578)** against `EdenGNN-Uni` on `periodic578` charge redistribution (**79 / 79** elements better than teacher-only, **58 / 79** better than `DFT-1544`).

Full per-structure, per-pair, and per-element archives are in [`benchmarks/dft1584/`](benchmarks/dft1584) ([bulk1000_scores.csv](benchmarks/dft1584/bulk1000_scores.csv), [strain100_scores.csv](benchmarks/dft1584/strain100_scores.csv), [periodic578_per_pair.csv](benchmarks/dft1584/periodic578_per_pair.csv), [periodic578_by_element.csv](benchmarks/dft1584/periodic578_by_element.csv), [tubes.json](benchmarks/dft1584/tubes.json), [summary.json](benchmarks/dft1584/summary.json)) alongside [`benchmarks/dft1544/`](benchmarks/dft1544).

To run inference with `DFT-1584` after downloading `pxd-bridge-eqv3-edengnn-dft1584.pt` from the [v2.1.1 release](https://github.com/klsk007/PxD-Bridge/releases/tag/v2.1.1):

```bash
pxd-predict POSCAR prediction.npz \
  --eqv3 omat24_gradient.pt \
  --weights pxd-bridge-eqv3-edengnn-dft1584.pt \
  --potcar POTCAR --grid 48 48 48
```

## Checkpoint identity and credit

| Artifact | SHA-256 |
|---|---|
| Included v2.0.0 teacher-only dual-parity bridge and decoder | `10a4f286cd02ef1f52c4964a26a0730c2517784b258849b04a6637c71aeb7f45` |
| Optional DFT-1584 fine-tuned bridge and decoder (`pxd-bridge-eqv3-edengnn-dft1584.pt`, recommended) | `8982779ad150f016d64e99a3a89a92a6df83019cc5f386bce3e7f33d0cbdf1c0` |
| Optional DFT-1544 fine-tuned bridge and decoder (`pxd-bridge-eqv3-edengnn-dft1544.pt`) | `2c73c3da2a32fea35930024951992b561d24cc4f00c535f79d3526ed89b23489` |
| Frozen EqV3 OMat-G encoder | `1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b` |
| EdenGNN-Uni VASP pseudo-density teacher used in training | `b9ea9e299a575c9260ce3841010803149d9b7bf68dba1871f8e43a153ab4d456` |

Please credit the upstream [EquiformerV3 paper](https://arxiv.org/abs/2604.09130) and [EdenGNN paper](https://doi.org/10.1038/s42256-026-01326-5). The student decoder derives from the [EdenGNN-Uni VASP pseudo-density weights and configuration](https://huggingface.co/TrueSavage/EdenGNN/tree/99750f854c9fa93c81f180e17749ea37e38ac307/mp/vasp).

## Acknowledgments

We are deeply grateful to the **EdenGNN team** for their extraordinary commitment to open science: they openly released nearly every detail of their work—including the pretrained universal VASP pseudo-density weights (`EdenGNN-Uni`), model architecture and configurations, pseudopotential specifications (`pseudo.json`), evaluation protocols, and code under the MIT License—which made building, verifying, and extending PxD-Bridge possible. We also thank the **EquiformerV3** and **FAIR Chemistry** teams for releasing the EqV3 OMat-G universal interatomic potential.

## Contact

- **Xin Chen** — [xin.chen@iat.cn](mailto:xin.chen@iat.cn)

## License

PxD-Bridge code and the released bridge/decoder checkpoints (`v2.0.0`, `DFT-1584`, `DFT-1544`) are released under the [MIT License](LICENSE). The accompanying upstream EdenGNN notice is preserved in [licenses/EdenGNN-MIT.txt](licenses/EdenGNN-MIT.txt). The separately supplied EquiformerV3 OMat-G encoder checkpoint remains subject to its upstream license terms.

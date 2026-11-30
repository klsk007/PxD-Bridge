# PxD-Bridge (EqV3 OMat-G–EdenGNN-Uni) · v1.0.0

PxD-Bridge predicts the valence pseudo-density of periodic, nonmagnetic materials. It connects frozen features from a potential trained on energies and forces to a density decoder. On 100 archived crystal deformations, the model predicted charge redistribution with a mean error of **0.6701% of the valence electron count**, compared with **0.7390% for EdenGNN-Uni**. EdenGNN-Uni had the lower mean total-density error on the 965-crystal bulk test.

This software accompanies *Knowledge Transfer from a Universal Interatomic Potential to a Universal Electron Density Model*. The [v1.0.0 release](https://github.com/klsk007/PxD-Bridge/releases/tag/v1.0.0) includes an installable Python wheel and the trained weights for the bridge, layer readout and student decoder. Supply the original EqV3 OMat-G encoder checkpoint separately.

## Model and selection

The readout combines EqV3 blocks 2 and 4 with the normalized output of block 7. For each angular degree, it projects the two intermediate states into separate 64-channel blocks and adds their concatenation to the 128-channel final state. The geometric moments still use the original block-7 scalar channels. A 61-channel equivariant bridge and a 4 Å residual update produce the 842-component atomic state used by EdenGNN-Uni convolution 3 and the density readout.

All transfer targets came from EdenGNN-Uni on 50,000 bulk structures. The multilayer run continued from the jointly trained checkpoint for two epochs (3,126 updates). Epoch 2 had the lowest relative deformation-density RMSE against the teacher on 1,000 validation crystals, 7.1025%. The bridge, readout and decoder together had 2,346,466 trainable parameters in this continuation.

We chose the version to archive after comparing the available checkpoints on the 100-pair redistribution benchmark. The scores below therefore describe that retrospective comparison. The original jointly trained model discussed in the manuscript gave **0.6911% and 63/100**. Its matched block-7-only continuation gave **0.6774% and 65/100**.

| Zero-calibration benchmark | v1.0.0, blocks 2/4/7 | EdenGNN-Uni |
|---|---:|---:|
| Total density, 965 bulk crystals | 1.2881% | 1.2463% |
| Total density, 100 unstrained structures | 1.1719% | 1.1433% |
| Total density, 100 strained structures | 1.3961% | 1.4017% |
| Strain-induced charge redistribution, 100 pairs | 0.6701% | 0.7390% |
| Total density, four MoS₂ nanotubes | 1.0148% | 1.0408% |

The multilayer model gave the smaller redistribution error on 70 of 100 crystals, including 35 of 50 under tension and 35 of 50 under compression. It gave the smaller total-density error on two of the four nanotubes. The archived paired scores and individual tube errors are in [strain100.csv](benchmarks/strain100.csv) and [nanotubes.csv](benchmarks/nanotubes.csv).

For the paired metric, define $q=V\rho$ on the common fractional grid and $\Delta q=q_{\mathrm{strained}}-q_{\mathrm{reference}}$. The per-crystal error is $100\,\mathrm{mean}_{\mathrm{grid}}|\Delta q_{\mathrm{model}}-\Delta q_{\mathrm{DFT}}|/N_e$, where $N_e$ is the unstrained valence electron count. The table averages those percentages with equal weight per crystal. The field called `deformation_density` in the output is the density correction to the atomic superposition **at one geometry**. Compute the paired response from the total fields at both geometries.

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

The example is a two-atom Si primitive cell with one lattice vector stretched by 2%. The check compares probe values against the original research implementation. In a CPU comparison over all grid points, the maximum absolute differences from that implementation were $7.5\times10^{-8}$ electrons/Å³ for Si (1,728 points) and $1.3\times10^{-7}$ electrons/Å³ for fcc Al (504 points).

For a total pseudo-density, pass a **superposition of atomic densities** (SAD) for the same cell, atomic coordinates, species order, PAW choices and FFT grid. The grid dimensions can be read from this file.

```bash
pxd-predict POSCAR prediction.npz --eqv3 omat24_gradient.pt --sad-chgcar SAD.CHGCAR
```

Both fields have units of electrons/Å³ and are indexed as `[i,j,k]` at fractional coordinates `(i/Nx,j/Ny,k/Nz)`. The output always contains `deformation_density`. Supplying a SAD also writes `pseudo_density = SAD + deformation_density`. Each geometry needs its own atomic reference. The electronic observable is the spin-summed VASP pseudo-valence density. No new self-consistent calculation is used by the predictor.

## Checkpoint identity and credit

| Artifact | SHA-256 |
|---|---|
| Included v1.0.0 bridge, readout and decoder | `b73c86f37118e56a3fcc6971804a4b0c7304d307b585c11f992f045f4fbdea7c` |
| Frozen EqV3 OMat-G encoder | `1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b` |
| EdenGNN-Uni VASP pseudo-density teacher used in training | `b9ea9e299a575c9260ce3841010803149d9b7bf68dba1871f8e43a153ab4d456` |
| Joint checkpoint used to initialize the continuation | `a4d339aa63ef2a15afcb78b12e0d0748845932b4eb5faff5b8663d224bdce834` |

Please credit the upstream [EquiformerV3 paper](https://arxiv.org/abs/2604.09130) and [EdenGNN paper](https://doi.org/10.1038/s42256-026-01326-5). The student decoder derives from the [EdenGNN-Uni VASP pseudo-density weights and configuration](https://huggingface.co/TrueSavage/EdenGNN/tree/99750f854c9fa93c81f180e17749ea37e38ac307/mp/vasp). Their [MIT notice](licenses/EdenGNN-MIT.txt) accompanies this version.

# PxD-Bridge (EqV3 OMat-G–EdenGNN-Uni) · v2.3.6

[![arXiv](https://img.shields.io/badge/arXiv-2611.41300-b31b1b.svg)](https://arxiv.org/abs/2611.41300)
[![Release](https://img.shields.io/badge/release-v2.3.6-blue.svg)](https://github.com/klsk007/PxD-Bridge/releases/tag/v2.3.6)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) | **简体中文**

> **冻结的通用原子间势（EqV3 OMat-G）表征能够显著提升晶体在应变与原子位移下的电荷重排预测精度。**
>
> **对应论文**：[*A Universal Interatomic Potential Already Knows Electron Density*](https://arxiv.org/abs/2611.41300)（[arXiv:2611.41300](https://arxiv.org/abs/2611.41300) · [PDF](https://arxiv.org/pdf/2611.41300)）

<p align="center">
  <img src="assets/fig1_architecture.png" alt="PxD-Bridge 架构示意图：冻结的 EqV3 OMat-G 第 2、4、7 层输出经由双宇称 O(3) 等变桥（Dual-parity Bridge）提取自然宇称 X+ 与反宇称 X- 表征，接入 EdenGNN-Uni 第三层卷积解码器" width="56%" />
</p>

**PxD-Bridge**（Potential–Density Bridge，势能–密度桥）通过一个双宇称 $O(3)$-等变接口，将在超过 1 亿条非平衡能量与力数据上预训练的通用原子间势（**EqV3 OMat-G**，全程冻结）嫁接到通用电子密度解码器（**EdenGNN-Uni**），用于预测周期性非磁性材料的三维价电子赝密度。

- **两套通用预训练权重**（见 [v2.3.6 Release 资源](https://github.com/klsk007/PxD-Bridge/releases/tag/v2.3.6)）：仓库内置 **`PxD-Distill (zero-DFT)`**（`v2.0.0`，仅在 50,000 个晶体上蒸馏教师模型，**零额外 DFT 密度标签**）以及 **`PxD-Bridge-Uni`**（`pxd-bridge-eqv3-edengnn-dft1616.pt`，仅用 1,616 个真实 VASP `CHGCAR` 覆盖全部 87 种元素及低维/真空结构，在单张 L40 GPU 上 2.83 小时微调得到），同时完整公开 3 个 7 层 `AttnRes` 深度注意力探针权重。
- **原生 VASP `CHGCAR(.gz)` 与 PAW 导出（`pxd-predict`、`pxd-npz2chgcar`）**：纯 Python 生成 VASP5 `CHGCAR`（无需 `f2py`/`pymatgen`），内置倒空间 PAW 原子叠加密度（`--potcar`），支持附加 PAW 单中心增广占据数（`--aug-ckpt`）直接用于 VASP `ICHARG=1` 自洽重启或 `ICHARG=11` 非自洽能带计算。
- **小样本领域微调（`pxd-finetune`）**：在冻结 EqV3 的前提下，仅需 1–20 个 VASP `CHGCAR`、单卡约 0.5–2 分钟即可适配特定化学体系、表面/界面或泛函。
- **持续通用扩展（`pxd-continual`，Beta）**：基于内存映射样本库（`mmap` Sample Bank）+ Warmup–Stable–Decay（WSD）+ 自适应 EMA 的持续预训练引擎，支持随 VASP 数据库增长平滑扩展通用权重而无需全量重训。
- **7 层深度注意力归因探针（`pxd_bridge.attnres`）**：全深度 $O(3)$-等变残差注意力探针，用于解析 EqV3 各层（`B1..B7`）与各不可约表示通道（`0e..4o`）对静态密度与形变响应的贡献（见 [`analysis/depth_attnres/`](analysis/depth_attnres)）。

---

## 基准评测与一键复现

### 复现迁移评测与下游能带统计分析

在仓库根目录下直接运行以下命令即可复现正文与附表中的全部统计指标和置信区间（仅需 Python 与 NumPy/SciPy/Pandas，**无需 GPU，无需下载外部模型，约 10 秒内完成**）：

```bash
python benchmarks/recompute_transfer.py
python benchmarks/band_scf_100/audit_round2_downstream.py
```

- [十轮三次随机种子复现归档](benchmarks/three_seed_10epoch_replication.json)记录了预训练臂与随机初始化臂各 3 次独立训练的汇总结果（涵盖教师验证集、Strain-100、578 扰动晶体对与 4 根纳米管；Bulk-1000 包含全部 3 个预训练种子与随机种子 922806）。[四轮对照实验](benchmarks/three_seed_pretraining_control.json)为独立的相对变化量归一化对照实验。其余额外种子及浅层 `B1–B3` 消融提供汇总级记录。
- [候选筛选清单](benchmarks/periodic600_candidates.csv)区分了两个抽样批次与最终冻结的 578 对晶体；[正负双向应变扫描表](benchmarks/strain200_bidirectional_scan.csv)包含全部 200 个形变结构；[端点误差抵消归档](benchmarks/endpoint_cancellation_578.json)逐晶体记录了两端点静态误差之和与相减抵消比例（复现双端点均劣于教师的 126 对中 106 胜，以及两学生双端点均劣于教师的 118 对中 99 胜）。
- [DFT-1616 验证记录](benchmarks/dft1616/checkpoint_validation.json)记录训练晶体内部留出体素误差在第 16 轮从 0.6621% 降至 0.4382%。[下游能带与 SCF 审计文件](benchmarks/band_scf_100/downstream_audit.json)给出成对置信区间，并分别统计 SCF 迭代步数与实测耗时。能带计算中三个模型共享 EdenGNN-Uni 的 PAW 单中心占据数以隔离电荷网格贡献；[纳米管输入设置](benchmarks/band_scf_100/tube_input_settings.json)记录了 `CHGCAR` 重启参数（由于纳米管历史 DFT 迭代步数缺乏独立核验的原子叠加初值记录，与 `ICHARG=2` 的严格 SCF 加速对比仅限于体相晶体）。

### 1. 实空间价电子密度与形变电荷重排基准

除特别注明外，误差均在锁定 DFT 网格上以价电子总数 $N_e$ 的百分比表示，评测过程不含任何针对测试集的校准。对成对扰动晶体，在统一分数坐标网格上定义 $q = V\rho$、$\Delta q = q_{\mathrm{perturbed}} - q_{\mathrm{reference}}$、$E_{\Delta,N_e} = 100\,\mathrm{mean}|\Delta q_{\mathrm{model}} - \Delta q_{\mathrm{DFT}}|/N_e$ 及 $E_{\Delta,\mathrm{rel}} = 100\,\mathrm{mean}|\Delta q_{\mathrm{model}} - \Delta q_{\mathrm{DFT}}|/\mathrm{mean}|\Delta q_{\mathrm{DFT}}|$。

| 盲测 DFT 基准 | 指标 | EdenGNN-Uni | `PxD-Distill` (`v2.0.0`) | **`PxD-Bridge-Uni` (`DFT-1616`)** | `DFT-1616` 胜 `v2.0.0` | `DFT-1616` 胜 Eden |
|---|---|---:|---:|---:|---:|---:|
| **全量 `bulk1000`（1,000 晶体）** | 总密度 $E_\rho$ | 1.2309% | 1.2253% | **1.1077%** | **912 / 1,000**（`-0.1176 pp`） | **807 / 1,000** |
| — 965 个无钨体相晶体 | 总密度 $E_\rho$ | 1.2463% | 1.2407% | **1.1220%** | **877 / 965** | **776 / 965** |
| — **35 个含钨体相晶体** | 总密度 $E_\rho$ | 0.8087% | 0.7994% | **0.7122%** | **35 / 35**（`100%`） | **31 / 35** |
| **`strain100`（100 对）** | 未应变 $E_\rho(0)$ | 1.1433% | 1.0483% | **0.8706%** | **79 / 100** | **77 / 100** |
| | 应变后 $E_\rho(u)$ | 1.4017% | 1.2341% | **1.0175%** | **84 / 100** | **89 / 100** |
| | 电荷重排 $E_{\Delta,N_e}$ | 0.7390% | 0.5937% | **0.4928%** | **93 / 100** | **91 / 100** |
| **578 对扰动晶体（79 种元素）** | 未扰动 $E_\rho(0)$ | 0.6845% | 0.6755% | **0.5370%** | **516 / 578**（`89.3%`） | **455 / 578** |
| | 扰动后 $E_\rho(u)$ | 0.8352% | 0.7726% | **0.6019%** | **543 / 578**（`93.9%`） | **522 / 578** |
| | **电荷重排 $E_{\Delta,N_e}$** | 0.4652% | 0.3829% | **0.3002%** | **565 / 578**（`97.8%`） | **572 / 578**（`99.0%`） |
| | 相对重排 $E_{\Delta,\mathrm{rel}}$ | 5.6462% | 4.6957% | **3.6920%** | **565 / 578** | **572 / 578** |
| — 晶格应变子集（290 对） | $E_{\Delta,N_e}$ | 0.3938% | 0.3338% | **0.2599%** | **281 / 290**（`96.9%`） | **285 / 290**（`98.3%`） |
| — 固定晶胞原子微扰（288 对） | $E_{\Delta,N_e}$ | 0.5371% | 0.4323% | **0.3407%** | **284 / 288**（`98.6%`） | **287 / 288**（`99.7%`） |
| **4 根 MoS₂ 纳米管（OOD 真空）** | **总密度 $E_\rho$** | 1.0408% | 0.9849% | **0.9500%** | **4 / 4**（`100%`） | **4 / 4**（`100%`） |

逐晶体与逐元素评测表见 [`benchmarks/dft1616/`](benchmarks/dft1616)（[dft1616_manifest.json](benchmarks/dft1616/dft1616_manifest.json)、[bulk1000_scores.csv](benchmarks/dft1616/bulk1000_scores.csv)、[strain100_scores.csv](benchmarks/dft1616/strain100_scores.csv)、[periodic578_per_pair.csv](benchmarks/dft1616/periodic578_per_pair.csv)、[periodic578_by_element.csv](benchmarks/dft1616/periodic578_by_element.csv)、[tubes.json](benchmarks/dft1616/tubes.json)、[summary.json](benchmarks/dft1616/summary.json)；同数据微调教师对照见 [eden_ft1616_control.json](benchmarks/eden_ft1616_control.json)）。

### 2. 下游 VASP 非自洽能带（`ICHARG=11`）与自洽重启（`ICHARG=1`）

覆盖 100 个留出未扰动晶体及其对应 100 个扰动晶体（57 个应变 + 43 个原子微扰，跨越 68 种元素，见 [`benchmarks/band_scf_100/`](benchmarks/band_scf_100)）以及分布外弯曲一维结构 $n=17$（102 原子）与 $n=28$（168 原子）MoS₂ 纳米管：

| 基准 | 指标 | EdenGNN-Uni | `PxD-Distill (zero-DFT)` | **`PxD-Bridge-Uni`** | `PxD-Bridge-Uni` 对比 Eden |
|---|---|---:|---:|---:|---:|
| 未扰动体相（$n=100$） | 非自洽能带 MAE（meV） | 75.2 | 81.1 | **60.8** | `-19.1%`（`62 / 100` 胜） |
| | SCF 步数（+PAW 增广；DFT: 16.49） | 13.83 | 13.80 | **13.69** | `-1.0%`（`29胜/50平/21负`；**相对 DFT `-17.0%`，`90/100` 更少步**） |
| 扰动体相（$n=100$） | 非自洽能带 MAE（meV） | 93.1 | 92.2 | **68.9** | `-26.0%`（`68 / 100` 胜） |
| — 原子微扰子集（$n=43$） | 非自洽能带 MAE（meV） | 109.4 | 102.9 | **70.1** | `-35.9%`（`31 / 43` 胜） |
| — 非金属带隙（$n=44$） | 带隙 MAE（meV） | 169.5 | 149.0 | **123.5** | `-27.1%`（`32 / 44` 胜） |
| 成对带隙变化（$n=43$） | $\|\Delta E_g\|$ MAE（meV）/ Pearson $R$ | 105.7 / 0.892 | 78.5 / 0.942 | **70.6 / 0.955** | `-33.2%`（`30 / 43` 胜） |
| MoS₂ 纳米管（$n=17$，OOD） | 对齐偏移后一维能带 MAE（meV） | 18.0 | 15.6 | **6.0** | **降低 3 倍**（`-66.6%`） |
| MoS₂ 纳米管（$n=28$，OOD） | 对齐偏移后一维能带 MAE（meV） | 21.0 | 17.5 | **7.9** | **降低 2.7 倍**（`-62.6%`） |

在两根纳米管上，PxD-Bridge-Uni 的原始未对齐误差（142.5 与 216.3 meV）主要来自真空势能零点的刚性常数偏移；减去平均常数偏移后可纯粹评估色散形状，而带隙误差本身无需对齐。在未扰动体相晶体中，PxD-Bridge-Uni 相对原子叠加初值在 90/100 个体系上减少 SCF 步数，在 79/100 个体系上缩短实测 SCF 耗时。

<details>
<summary><b>消融实验：随机初始化 EqV3 对照、浅层 B1–B3 截断、v1.0.0 基线与反宇称 X⁻ 消融</b>（点击展开）</summary>

#### 冻结随机初始化 EqV3 骨干对照（非预训练对照）

在完全相同的 `v2.0.0` 架构（`2,829,951` 个可训练参数）、独立分阶 RMS 标定、50,000 教师晶体与 4+6 轮训练日程下，将预训练 EqV3 替换为冻结随机初始化拷贝（`seed=922806`，参数 SHA-256 `09253cc4e8758732f15adcb5a0447ecaf554a678a4d7fba19074208cef1438e3`；数据文件见 [random_eqv3_ablation_locked.json](benchmarks/random_eqv3_ablation_locked.json)、[random_eqv3_ablation_578.json](benchmarks/random_eqv3_ablation_578.json)、[three_seed_10epoch_replication.json](benchmarks/three_seed_10epoch_replication.json)、[three_seed_pretraining_control.json](benchmarks/three_seed_pretraining_control.json) 及浅层对照 [shallow_b123_ablation.json](benchmarks/shallow_b123_ablation.json)）：

| 基准 | 指标 | `v2.0.0`（OMat24 预训练） | `v2.0.0`（随机 EqV3） | `v1.0.0`（预训练） | EdenGNN-Uni | 预训练 vs. 随机 `v2`（$\Delta$ pp / 胜率） |
|---|---|---:|---:|---:|---:|---:|
| 官方教师验证集（1,000） | $R_{\mathrm{val}}$ | **5.6368%** | 6.3078% | 7.1025% | — | **-0.6710 pp** |
| 965 个无钨体相晶体 | $E_\rho$ | **1.2407%** | 1.3341% | 1.2881% | 1.2463% | **-0.0934 pp**（`877 / 965`，90.9%） |
| `strain100`（100 对） | 未应变 $E_\rho(0)$ | **1.0483%** | 1.2788% | 1.1719% | 1.1433% | **-0.2305 pp**（`87 / 100`，87.0%） |
| | 应变后 $E_\rho(u)$ | **1.2341%** | 1.5540% | 1.3961% | 1.4017% | **-0.3199 pp**（`91 / 100`，91.0%） |
| | 电荷重排 $E_{\Delta,N_e}$ | **0.5937%** | 0.7773% | 0.6701% | 0.7390% | **-0.1836 pp**（`95 / 100`，95.0%） |
| 4 根 MoS₂ 纳米管 | 总密度 $E_\rho$ | **0.9849%** | 1.0692% | 1.0148% | 1.0408% | **-0.0843 pp**（`4 / 4`，100%） |
| 578 对扰动晶体（79 元素） | 未扰动 $E_\rho(0)$ | **0.6755%** | 0.7583% | 0.7161% | 0.6845% | **-0.0827 pp**（`514 / 578`，88.9%） |
| | 扰动后 $E_\rho(u)$ | **0.7726%** | 0.8931% | 0.8095% | 0.8352% | **-0.1205 pp**（`532 / 578`，92.0%） |
| | 电荷重排 $E_{\Delta,N_e}$ | **0.3829%** | 0.4681% | 0.3895% | 0.4652% | **-0.0852 pp**（`548 / 578`，94.8%） |

#### 零 DFT `v2.0.0` vs. 去除 $X^-$ 消融与 `v1.0.0`（[strain100.csv](benchmarks/strain100.csv)、[nanotubes.csv](benchmarks/nanotubes.csv)、[periodic_table_578.csv](benchmarks/periodic_table_578.csv)）

| 盲测基准（$n$，79 种元素） | 指标 | `v2.0.0`（双宇称） | `v2.0.0`（无 $X^-$） | `v1.0.0`（B2/B4/B7） | EdenGNN-Uni | `v2.0.0` 胜 Eden | `v2.0.0` 胜 `v1.0.0` |
|---|---|---:|---:|---:|---:|---:|---:|
| **全部扰动对（578）** | 未扰动 $E_\rho(0)$ | **0.6755%** | 0.6757% | 0.7161% | 0.6845% | 287 / 578（`-0.0090 pp`） | 451 / 578（`-0.0406 pp`） |
| | 扰动后 $E_\rho(u)$ | **0.7726%** | 0.7725% | 0.8095% | 0.8352% | 432 / 578（`-0.0626 pp`） | 438 / 578（`-0.0369 pp`） |
| | 电荷重排 $E_{\Delta,N_e}$ | **0.3829%** | 0.3827% | 0.3895% | 0.4652% | **542 / 578**（`93.8%`） | 337 / 578（`-0.0066 pp`） |
| — 拉伸（143）/ 压缩（147） | $E_{\Delta,N_e}$ | **0.3349%** / **0.3328%** | 0.3340% / 0.3324% | 0.3398% / 0.3494% | 0.3916% / 0.3960% | **129/143** · **134/147** | 85/143 · **100/147** |
| **原子微扰（288）** | $E_{\Delta,N_e}$ | **0.4323%** | 0.4325% | 0.4346% | 0.5371% | **279 / 288**（`96.9%`） | 152 / 288 |

</details>

---

## 环境安装

建议使用 Linux、Python 3.10、C/Fortran 编译器及与 PyTorch 版本匹配的 PyTorch Geometric 扩展（参考环境：PyTorch 2.5.1、`torch-geometric` 2.7.0、`e3nn` 0.5.6、ASE 3.28.0、`vesin` 0.6.2、NumPy 2.2.6、SciPy 1.15.3）。在同一环境中安装 EqV3（`fairchem`）与 EdenGNN：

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

运行时请保持 `EQV3_ROOT` 与 `EQV3_ROOT/src` 在 `PYTHONPATH` 中（参考 [EqV3 安装说明](https://github.com/atomicarchitects/equiformer_v3/blob/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/docs/env_setup.md) 与 [EdenGNN 仓库](https://github.com/rubenlee11/EdenGNN/tree/aee3b65d0a8ebfe7c0922351b82881165eee5244)）。

## 快速开始（`pxd-predict` 与 `pxd-npz2chgcar`）

下载上游 EqV3 OMat-G 权重并运行双原子应变硅校验（核验 $12 \times 12 \times 12$ 网格尺寸及 8 个归档形变密度参考值）：

```bash
curl -fL 'https://huggingface.co/mirror-physics/equiformer_v3/resolve/ca3ce91a7109ecce14cd198b67616a9b290ef64a/checkpoint/omat24_gradient.pt' -o omat24_gradient.pt
pxd-predict examples/Si.vasp si.npz --eqv3 omat24_gradient.pt --grid 12 12 12
python examples/check_prediction.py si.npz
```

通过 `--potcar` 或 `--sad-chgcar` 直接预测总价电子赝密度（`SAD + deformation_density`），并导出为 `.npz` 或 VASP5 `CHGCAR(.gz)`：

```bash
# 下载 PxD-Bridge-Uni 通用权重并直接写出 VASP5 CHGCAR（全过程无需调用 VASP）
curl -fL 'https://github.com/klsk007/PxD-Bridge/releases/download/v2.3.6/pxd-bridge-eqv3-edengnn-dft1616.pt' -o pxd-bridge-eqv3-edengnn-dft1616.pt
pxd-predict POSCAR CHGCAR --eqv3 omat24_gradient.pt \
  --weights pxd-bridge-eqv3-edengnn-dft1616.pt \
  --potcar POTCAR --grid 48 48 48

# 附加 PAW 单中心增广占据数，直接用于 VASP ICHARG=1 / ICHARG=11 重启
curl -fL 'https://huggingface.co/TrueSavage/EdenGNN/resolve/99750f854c9fa93c81f180e17749ea37e38ac307/mp/vasp/EdenGNN-Uni_vasp_aug.ckpt' -o EdenGNN-Uni_vasp_aug.ckpt
pxd-predict POSCAR CHGCAR.gz --eqv3 omat24_gradient.pt \
  --weights pxd-bridge-eqv3-edengnn-dft1616.pt \
  --potcar POTCAR --grid 48 48 48 \
  --aug-ckpt EdenGNN-Uni_vasp_aug.ckpt

# 保存压缩 .npz（可加 --chgcar-out CHGCAR 同时输出两者；加 --normalize-nelect 严格守恒总电子数）
pxd-predict POSCAR prediction.npz --eqv3 omat24_gradient.pt --potcar POTCAR --grid 48 48 48
pxd-npz2chgcar prediction.npz CHGCAR
```

`.npz` 中的密度单位为 `e/Å³`，对应分数坐标 `(i/Nx, j/Ny, k/Nz)`；导出 `CHGCAR` 时会自动按 VASP 规范转换为 Fortran 列优先的 `V * rho`。

---

## 基于自定义 VASP 密度的微调（`pxd-finetune`）

冻结 EqV3 骨干，仅使用 1–20 个自定义 VASP `CHGCAR(.gz)` 文件即可将 `PxD-Bridge` 适配到特定化学体系、表面/界面或泛函（单张 GPU 显存 < 3 GB，约 0.5–2 分钟）：

```bash
# 单样本或极小样本桥接微调（764,656 参数；推荐用于 1–10 个结构）
pxd-finetune \
  --eqv3 omat24_gradient.pt \
  --chgcar ref/CHGCAR.gz --potcar ref/POTCAR \
  --val-chgcar pert/CHGCAR.gz --val-potcar pert/POTCAR \
  --scope bridge --epochs 30 --device cuda -o finetuned_bridge.pt

# 多结构联合微调（2,829,951 参数），支持目录或 JSON 清单输入
pxd-finetune \
  --eqv3 omat24_gradient.pt --data-dir ./vasp_runs \
  --scope joint --epochs 25 --lr 1e-4 --decoder-lr 1.5e-5 --device cuda -o finetuned_joint.pt
```

- **输入与微调范围**：支持 `--chgcar`、`--data-dir` 或 `--manifest dataset.json`（含 `"train"|"val"` 划分），以及 `--scope bridge | joint | decoder`。同时兼容 3 层 `DualParityBridge` 与 7 层 `AttnResBridge` 权重，支持持久化特征缓存 `--feature-cache-dir` 及经验回放 `--replay-manifest`（`--replay-ratio`）。
- **稳定性设计**：分层均匀采样 + 截断降方差 Horvitz–Thompson $|\Delta\rho|$ 重要性采样（`--importance-fraction 0.5`，验证集严格均匀采样）、控制变量电中性惩罚（`--neutrality-weight 0.1`）、梯度累积（`--grad-accum`）以及解耦 L2-SP 锚定正则（`--anchor-weight 1e-2`、`--weight-decay 0.0`，按位保留未见元素的嵌入向量）。
- **探索性小样本标定**：仅在未扰动参考构型上拟合，并在对应扰动构型上做验证与早停选模。`mp-1228633` 单样本桥接微调将全网格误差从 3.4774% 降至 1.8263%（降幅 47.5%）；6 结构联合微调将每晶体 8,192 个固定验证体素的平均误差从 3.3715% 降至 1.5284%（降幅 54.7%）。完整协议与边界说明见 [few_shot_validation.json](benchmarks/few_shot_validation.json)。

## 持续通用预训练（`pxd-continual`，Beta）

> **Beta**：适用于随多元素 VASP 数据库持续增长（如 `1.6k → 5k → 50k` 结构）增量扩展**通用基础权重**而无需全量重训或产生新样本偏置；小样本领域微调请使用上方的 `pxd-finetune`。

1. **`ingest`**：对每个结构一次性写入 `delta.npy`（`rho - SAD`）、冻结 EqV3 特征及紧凑重要性采样池，支持有界 LRU `mmap` 流式读取（$10^4+$ 结构启动 < 1 秒、内存 < 4 GB；按 24 位十六进制 SHA-256 构型哈希自动去重；`split="val"` 严格隔离）。
2. **`train`（Warmup–Stable–Decay + EMA）**：在 **Stable** 阶段对新入库 `--batch-tag` 批次过采样（`--new-weight 3.0`）并混合稀有元素均衡回放；在学习率衰减*之前*保存 `trunk.pt`（含实时权重、EMA 与 AdamW `m, v` 动量）以便后续无缝续训，再在内存中分叉执行**全库均匀 Cooldown** 导出可直接用于 `pxd-predict` 的 EMA 权重。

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

## 机制解析：7 层深度注意力探针（`pxd_bridge.attnres`）

用于解析 EqV3 OMat-G 内部 7 个模块（`B1..B7`）与 9 组 $O(3)$ 不可约表示通道（`0e..4o`）在静态密度与形变响应中的层间路由权重，或复现 **Extended Data Fig. 1**（见 [`analysis/depth_attnres/`](analysis/depth_attnres)）：

```python
from ase.io import read
from pxd_bridge.density import Predictor

pred = Predictor("omat24_gradient.pt", weights="pxd-bridge-attnres-dft1616-scratch.pt", device="cuda")
atoms = read("examples/Si.vasp")

probe = pred.probe_attention(atoms)
print(probe["irrep_labels"])     # ('0e', '1o', '2e', '3o', '4e', '1e', '2o', '3e', '4o')
print(probe["matrix"].round(3))  # (9, 7) 注意力矩阵（对应 B1..B7）
deform_rho = pred.predict(atoms, shape=(24, 24, 24))
```

```bash
curl -fL 'https://github.com/klsk007/PxD-Bridge/releases/download/v2.3.6/pxd-bridge-attnres-dft1616-scratch.pt' -o pxd-bridge-attnres-dft1616-scratch.pt
python -m pxd_bridge.attnres
python analysis/depth_attnres/plot_depth_attnres.py
```

---

## 模型权重校验码、版本记录与致谢

| 权重 / 文件 | SHA-256 校验码 |
|---|---|
| 内置 `PxD-Distill (zero-DFT)` 权重（`v2.0.0`） | `10a4f286cd02ef1f52c4964a26a0730c2517784b258849b04a6637c71aeb7f45` |
| 通用 `PxD-Bridge-Uni` 权重（`pxd-bridge-eqv3-edengnn-dft1616.pt`，推荐） | `9ca1b78fcc28ed005771e2a715d79635a62d596ccc630d4b17b21bff812ae5d2` |
| 7 层 `AttnRes` 探针 — 零 DFT 教师蒸馏（`pxd-bridge-attnres-zero-dft.pt`） | `c7e885c27d11a99d21e33f3d1718011bfb09f182f0ee79cea4167dd03f08d373` |
| 7 层 `AttnRes` 探针 — 教师 → 1,616 DFT 微调（`pxd-bridge-attnres-teacher-to-dft1616.pt`） | `9ea873d8808f4b772f8c88afff4120c7184e62f682a18e14ba77addfcf4bb8cd` |
| 7 层 `AttnRes` 探针 — 1,616 DFT 从头训练（`pxd-bridge-attnres-dft1616-scratch.pt`） | `181afd757a97e9899c35515a305380f39eaa6c60a9c2ec180403aad77ab5ad19` |
| 冻结上游 EqV3 OMat-G 编码器（`omat24_gradient.pt`） | `1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b` |
| 上游 EdenGNN-Uni VASP 赝密度教师模型 | `b9ea9e299a575c9260ce3841010803149d9b7bf68dba1871f8e43a153ab4d456` |

<details>
<summary><b>版本变更记录（v2.0.0 – v2.3.6）</b>（点击展开）</summary>

- **v2.3.6**：将 Python wheel 包与全部 5 个带 SHA-256 校验码的权重文件（`PxD-Distill`、`PxD-Bridge-Uni` 及 3 个 7 层 `AttnRes` 探针）统一汇总至同一 Release，补充快速开始中的 `curl` 一键下载命令，并将构建依赖降至 `setuptools>=64` 以方便离线超算环境安装；模型权重与评测归档保持不变。
- **v2.3.5**：补充 10 轮三次随机种子复现汇总、完整双向应变扫描表、候选筛选清单、端点误差抵消及下游审计结果；预测权重保持不变。
- **v2.3.1 – v2.3.4**：新增 `pxd-continual`（Beta）`mmap` 样本库 + WSD + 自适应 EMA 持续通用预训练引擎；为 `pxd-finetune` 增加 7 层 `AttnResBridge` 支持、`--feature-cache-dir` 及快速去重回放参数；加固多卡 `cuda:<index>`、VASP 6.4+ HDF5 元素标记与多块 `POTCAR` 解析、纯重要性 Horvitz–Thompson 权重与自包含 WSD 续训，并归档多项消融与纳米管汇总数据（`shallow_b123_ablation.json`、`eden_ft1616_control.json`、`three_seed_pretraining_control.json`、`tube_n28_summary.json`、`dft1616_manifest.json`、`attn_stats_pert_probe.json`）。
- **v2.3.0**：新增 7 层 $O(3)$-等变 `AttnResBridge` 深度归因探针（`pxd_bridge.attnres`）、100 对下游 VASP `ICHARG=11` 能带 / `ICHARG=1` SCF 基准（`benchmarks/band_scf_100/`）及 Extended Data Fig. 1 绘图脚本（`analysis/depth_attnres/`）。
- **v2.2.0**：原生纯 Python VASP5 `CHGCAR(.gz)` 导出、可选 PAW 增广占据数（`--aug-ckpt`）、`--normalize-nelect` 与 `pxd-npz2chgcar`。
- **v2.1.0 – v2.1.1**：新增 `pxd-finetune`、内置倒空间 `POTCAR` 原子叠加密度模块（`pxd_bridge.sad`）与通用 `PxD-Bridge-Uni`（`DFT-1616`）权重。
- **v2.0.0**：引入右手空间反演双宇称表征（$X^+$ 与 $X^-$）、分阶 RMS 归一化全通道读出、8 组短程高斯基（$0.75\text{–}3.75$ Å）+ 学习标量投影、8 组余弦包络正弦径向基 + `asinh` 邻域更新、多路径 CG 耦合及低方差 50k 教师蒸馏（`R_val` 从 `7.1025%` 降至 `5.6368%`）。

</details>

使用本仓库时请同时引用上游 [EquiformerV3 论文](https://arxiv.org/abs/2604.09130) 与 [EdenGNN 论文](https://doi.org/10.1038/s42256-026-01326-5)（[EdenGNN-Uni 权重与配置](https://huggingface.co/TrueSavage/EdenGNN/tree/99750f854c9fa93c81f180e17749ea37e38ac307/mp/vasp)）。

## 致谢

衷心感谢 **EdenGNN 团队**在 MIT 协议下开源其通用 VASP 赝密度预训练权重（`EdenGNN-Uni`）、模型配置、赝势规范（`pseudo.json`）、评测协议与代码，以及 **EquiformerV3** 与 **FAIR Chemistry 团队**开源 EqV3 OMat-G 通用原子间势模型。

## 联系与开源协议

- **陈鑫（Xin Chen）** — [xin.chen@iat.cn](mailto:xin.chen@iat.cn)
- PxD-Bridge 代码与公开的桥接/解码器权重采用 [MIT 协议](LICENSE) 发布（上游 EdenGNN 许可声明见 [licenses/EdenGNN-MIT.txt](licenses/EdenGNN-MIT.txt)；上游 EqV3 OMat-G 遵循其原始开源协议）。

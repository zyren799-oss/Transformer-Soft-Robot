# 历史结果快照

这是目录重组前的记录。下文的旧路径和命令仅供查阅；现行目录和入口见 [项目 README](../README.md)。

这是以 **2026-10-06** 的独立归档为基础的工作区，下方另记录后续 PCS 对比。原归档把 1003 Transformer
主模型、训练与评估代码、模型权重、仿真/实物数据、对照模型、实验结果、论文图和
SoRoSim 验证放进同一个目录。打包过程只复制文件，没有移动、覆盖或删除原项目。

GitHub 版本发布完整说明和汇总指标，不包含下文引用的本地归档、原始数据、权重和脚本。可运行的命令需在完整本地工作区中执行。

## 保留的模型与数据

- **三套仿真模型：** Energy Elastic PCS、六应变 Cosserat PCS、MuJoCo。六应变求解器等共享代码仍在 `1003_model_release/`，不能整目录删除。
- **五种预测网络：** Timer、iTransformer、五层 MLP（`128 / 64 / 128 / 32 / 16`）、两层 MLP（`144 / 144`）、五层等宽 MLP（`32 / 32 / 32 / 32 / 32`）。
- **小数据集：** `output/nominal_small30_no_angles/{pcs,six_strain,mujoco}/data/` 各保留 `scans.npz` 和 `metadata.json`。0429 实测保留在 `1003_model_release/data/physical/0429/`，只用于评估。
- **历史大 PCS：** 原始训练数据 `pcs_scan_training/random_offset_15000/` 已从本地删除，权重和报告仍保留。两层 MLP 的旧权重在 `output/pcs_itransformer_15k_matched42/mlp_two/`，五层等宽 MLP 的在 `output/pcs_mlp_five_capacity_15k_seed42/w32/`。这两个旧权重使用布线角度，尚未在本轮不输入布线角度的小数据集上训练。

## 当前结果：三种仿真数据与 0429 实测（不输入布线角度）

**这轮的结论：** 不知道目标档末端时，Energy Elastic 训练的 Timer 在 0429 上十盘平均误差最低（**6.406 mm**）；知道目标档实测末端时，Energy Elastic 训练的 iTransformer 加末端修正后，其余九盘误差最低（**2.670 mm**）。两个数字的观测条件和评分范围不同，不应直接对比。

### 实验设置

- **三种训练数据：** 原版 Energy Elastic PCS、旧版六应变 Cosserat、MuJoCo。三者使用同一批指令和共享物理常数：骨架 80 GPa、泊松比 0.30、半径 0.60 mm，绳索轴向刚度 \(EA=238.565\) N。不使用 0429 拟合的参数、拉量修正或坐标旋转。旧版 Cosserat 保留六应变方程，但使用对齐后的物理参数。
- **小数据集：** 200 组随机布线，每组 6 个准静态姿态，拉量起点随组变化，相邻档位相差 5 mm，最大拉量 29.995 mm。按整组划分为 160 / 20 / 20 组，对应训练、验证、测试 **800 / 100 / 100 对**。这不是旧固定网格，也不是连续滚动预测。
- **统一输入输出：** 两档拉量 + 上一档十个可动盘的 XYZ，共 32 个输入数；输出下一档十盘 XYZ，形状为 `[10, 3]`。布线角度只在生成仿真数据时使用。固定底座不计分，输出的第十盘是末端。
- **训练设置：** 每种数据单独训练 Timer、iTransformer 和五层 MLP，共九套权重，不混合训练。统一 seed 42、80 轮、batch size 64；五层 MLP 隐层宽度为 `128 / 64 / 128 / 32 / 16`。

### 指标说明

下表每格为 **Mean / 坐标 RMSE**，单位都是 mm，越低越好。Mean 是先求每个盘的三维欧氏距离，再对盘和样本取平均；坐标 RMSE 是对所有被评分的 XYZ 分量误差平方取平均，再开方。两者不是同一个指标，也不应把这里的坐标 RMSE 与三维距离的 RMSE 混用。本轮数值由保存的逐样本预测重算。

### PCS 与 MuJoCo：各自仿真测试集

每行用该数据源训练的权重预测该仿真器的 **100 对留出样本**。三套测试集的布线和拉量指令一致，但各自的目标形状由不同求解器生成。这里不使用目标末端修正。

| 训练与测试数据 | 模型 | 十盘：Mean / RMSE | 末端：Mean / RMSE |
| --- | --- | ---: | ---: |
| Energy Elastic PCS | Timer | 3.238 / 2.443 | **6.003 / 3.936** |
| Energy Elastic PCS | iTransformer | **2.971 / 2.266** | 7.391 / 4.810 |
| Energy Elastic PCS | 五层 MLP | 12.054 / 8.432 | 23.143 / 14.579 |
| 六应变 Cosserat PCS | Timer | 2.928 / 2.178 | **5.207 / 3.442** |
| 六应变 Cosserat PCS | iTransformer | **2.699 / 2.079** | 6.620 / 4.431 |
| 六应变 Cosserat PCS | 五层 MLP | 11.169 / 8.002 | 22.892 / 14.638 |
| MuJoCo | Timer | 2.998 / 2.212 | **5.175 / 3.422** |
| MuJoCo | iTransformer | **2.689 / 2.059** | 6.551 / 4.313 |
| MuJoCo | 五层 MLP | 11.015 / 7.857 | 21.973 / 14.089 |

三套仿真里，iTransformer 的十盘误差都最低，Timer 的末端误差都最低。不同仿真器的目标形状不同，不能用这张表判断哪套数据训练出来的模型在实测上更准。

### 0429 实测：直接预测与末端修正

九套权重在同一批 **6 组布线、29 对实测姿态**上评估，目标拉量为 10–30 mm。直接预测只看上一档实测形状和两档拉量；末端修正额外使用**目标档的实测末端 XYZ**，按 \((i/10)^2\) 将末端偏移分配给第 \(i\) 个可动盘。修正不更新权重。最后两列都只评分**同样的九个非末端盘**；末端直接给定，不计入修正后的成绩。

| 训练数据 | 模型 | 直接预测：十盘 | 直接预测：末端 | 九盘：修正前 | 九盘：修正后 |
| --- | --- | ---: | ---: | ---: | ---: |
| Energy Elastic PCS | Timer | **6.406 / 5.072** | 17.025 / 10.712 | 5.226 / 3.979 | 3.376 / 2.259 |
| Energy Elastic PCS | iTransformer | 6.803 / 5.266 | **16.277 / 10.323** | 5.750 / 4.356 | **2.670 / 1.703** |
| Energy Elastic PCS | 五层 MLP | 10.007 / 7.405 | 27.064 / 16.493 | 8.111 / 5.541 | 8.415 / 5.766 |
| 六应变 Cosserat | Timer | 6.495 / 5.110 | 16.931 / 10.686 | 5.335 / 4.040 | 3.274 / 2.162 |
| 六应变 Cosserat | iTransformer | 7.029 / 5.425 | 17.149 / 10.773 | 5.904 / 4.451 | 2.938 / 1.904 |
| 六应变 Cosserat | 五层 MLP | 9.033 / 6.833 | 25.921 / 15.706 | 7.157 / 4.946 | 8.242 / 5.752 |
| MuJoCo | Timer | 6.506 / 5.124 | 17.030 / 10.780 | 5.336 / 4.033 | 3.441 / 2.246 |
| MuJoCo | iTransformer | 6.861 / 5.325 | 16.954 / 10.644 | 5.739 / 4.349 | 3.110 / 2.017 |
| MuJoCo | 五层 MLP | 9.104 / 6.956 | 26.882 / 16.257 | 7.129 / 4.939 | 8.558 / 5.961 |
| 不训练 | 复制上一档 | 15.788 / 11.643 | 38.416 / 22.389 | 13.273 / 9.743 | 4.137 / 2.708 |

六个 Transformer 的非末端误差均下降，三个五层 MLP 则都上升。Energy Elastic iTransformer 的九盘误差下降约 54%，也优于应用了同样修正的复制基线（4.137 mm）。这是单次小样本评估；29 对相邻姿态可能共享测量点，不等于 29 次独立实验。

### 共同 MuJoCo 测试集：冻结权重

九套权重都在**同一批 MuJoCo 的 100 对测试样本**上打分，上一档和评分目标都来自 MuJoCo。权重冻结，不重新训练。每格为 **Mean / 坐标 RMSE**（mm）。

| 训练数据 | 模型 | 直接预测：十盘 | 直接预测：末端 | 九盘：修正前 | 九盘：修正后 |
| --- | --- | ---: | ---: | ---: | ---: |
| Energy Elastic PCS | Timer | 2.981 / 2.223 | 5.197 / 3.416 | 2.735 / 2.048 | 2.866 / 2.290 |
| Energy Elastic PCS | iTransformer | **2.537 / 1.924** | 6.169 / 4.046 | 2.133 / 1.515 | 2.217 / 1.593 |
| Energy Elastic PCS | 五层 MLP | 11.598 / 8.066 | 21.932 / 13.820 | 10.450 / 7.146 | 14.303 / 9.917 |
| 六应变 Cosserat | Timer | 2.981 / 2.213 | **5.157 / 3.412** | 2.739 / 2.037 | 2.892 / 2.265 |
| 六应变 Cosserat | iTransformer | 2.724 / 2.087 | 6.558 / 4.384 | 2.297 / 1.644 | 2.524 / 1.873 |
| 六应变 Cosserat | 五层 MLP | 11.297 / 8.058 | 22.931 / 14.630 | 10.005 / 6.954 | 14.128 / 9.899 |
| MuJoCo | Timer | 2.998 / 2.212 | 5.175 / 3.422 | 2.756 / 2.033 | 2.937 / 2.281 |
| MuJoCo | iTransformer | 2.689 / 2.059 | 6.551 / 4.313 | 2.260 / 1.625 | 2.493 / 1.860 |
| MuJoCo | 五层 MLP | 11.015 / 7.857 | 21.973 / 14.089 | 9.797 / 6.822 | 13.704 / 9.673 |
| 不训练 | 复制上一档 | 9.265 / 6.686 | 19.368 / 11.653 | 8.143 / 5.881 | 3.699 / 2.407 |

在共同 MuJoCo 测试集上，Energy Elastic iTransformer 的十盘误差最低；三个 Timer 的十盘 Mean 均约为 3.0 mm。三个五层 MLP 的直接预测都未超过复制基线。末端修正使用的是 MuJoCo 给出的目标档末端；九套模型修正后的九盘 Mean 和 RMSE 均上升，与 0429 实测的 Transformer 结果不同。

**数据与报告：** GitHub 上已有的 Mean 汇总见 [metrics.json](https://github.com/zyren799-oss/Transformer-Soft-Robot/blob/main/results/nominal-30mm-0429/metrics.json)。本地完整数据、权重及逐样本预测位于 `output/nominal_small30_no_angles/`；0429 和共同 MuJoCo 的逐样本预测分别在其 `eval_0429_tip_anchor_all/` 和 `eval_mujoco_tip_anchor/` 子目录。

## 历史结果：大 PCS 数据集与 0429 实测（输入布线角度）

以下为历史结果。大 PCS 原始训练数据已删除，现有权重和报告可查，但不能再从本地原始数据重训这轮实验。

这组实验与下文的旧版 1003 状态估计不同。五个模型都用固定碟片角度、前一档与当前的拉绳量，以及**前一档十片碟片中心的 XYZ** 作为输入；标签是**当前十片碟片中心的 XYZ**（含末端，共 30 个坐标），不预测轴向。例如用 15 mm 的十片形状预测 20 mm 的十片形状。直接预测不看当前末端，末端修正则在预测后给所有模型使用同一当前实测末端 XYZ。

使用同一大 PCS 数据集和按角度扫描组划分的 **87,600 / 1,200 / 1,200** 对训练、验证及测试样本。本表记录 seed 42、20 轮、batch size 512 的运行。0429 未用于训练或微调，冻结 PCS 权重后测试 **6 组、29 对**名义相差 5 mm 的实测工况。相邻配对可能共享测量点，不等于 29 次独立实验。

### 平均三维距离误差（mm）

| 模型 | 可训练参数 | 大 PCS：十片直接预测 | 0429：十片直接预测 | 0429：中间九片，修正前 → 修正后 |
| --- | ---: | ---: | ---: | ---: |
| 调参后 Timer | 46,851 | 1.172 | **3.767** | 3.316 → **2.019** |
| 调参后 iTransformer | 47,139 | **1.101** | 3.871 | 3.371 → 2.357 |
| 原版五层 MLP（128、64、128、32、16） | 28,526 | 3.928 | 4.755 | 4.392 → 4.019 |
| 原版两层 MLP（144、144） | 32,862 | 1.547 | 3.957 | **3.289** → 2.563 |
| 五层 MLP（每层 32） | 6,910 | 4.573 | 5.018 | 4.398 → 4.855 |

### 坐标 RMSE（mm）

对被评分的所有 XYZ 坐标误差平方取平均，再开方；与上表的平均三维距离不同。修正后的指标不计入作为观测使用的末端。

| 模型 | 大 PCS：十片直接预测 | 0429：十片直接预测 | 0429：中间九片，修正前 → 修正后 |
| --- | ---: | ---: | ---: |
| 调参后 Timer | 1.000 | **2.824** | 2.419 → **1.318** |
| 调参后 iTransformer | **0.870** | 3.048 | 2.574 → 1.513 |
| 原版五层 MLP | 2.727 | 3.210 | 2.917 → 2.523 |
| 原版两层 MLP | 1.166 | 2.978 | **2.371** → 1.649 |
| 五层 MLP（每层 32） | 3.261 | 3.508 | 2.949 → 3.077 |

iTransformer 的 PCS 直接预测误差最低。0429 上，Timer 的十片直接预测误差最低；但只看修正前的中间九片，原版两层 MLP 更准。使用同样的末端修正后，Timer 的九片坐标 RMSE 比原版五层 MLP 低约 **48%**，比原版两层 MLP 低约 **20%**。每层 32 的 MLP 是低参数量对照，不能代替表现更强的两层 MLP。当前结果比较的是同样输入下的预测效果，不是等参数量对比，也不能单独证明 Timer 更善于利用时间历史；PCS 样本是相隔 5 mm 的准静态状态，并非动态时序。

本地 PCS 训练报告、权重和逐样本预测位于 `output/pcs_tuned_adapters_15k_seed42/`、`output/pcs_itransformer_15k_matched42/` 与 `output/pcs_mlp_five_capacity_15k_seed42/`；0429 分组报告及逐样本预测位于 `output/pcs_mlp_five_capacity_0429_seed42/`。坐标 RMSE 由保存的预测重算。

## 旧版 1003 归档

以下 1003 命令和完整性说明仅供历史参考。旧版仿真训练数据已从本地删除，归档不再完整。

正式报告模型是 1003 Transformer：输入为 11 个碟片 token，每个 token 7 维；
主干为 `d_model=192`、8 个注意力头、6 层 Transformer encoder、576 维 FFN，
共有 **2,305,734** 个可训练参数。位置头输出 10 个可动碟片的三维坐标，方向头
输出末端碟片局部轴向单位向量。训练只使用仿真数据。

状态估计不修改绳长和碟片角度，也不更新网络权重。它根据已知末端位置与末端轴向，
用梯度下降优化第一个自注意力层之前的 `H0 [11,192]`，再由冻结的 Transformer
解码完整形状。正式配置为 `offset_0p20`、Adam、300 步、学习率 0.05。

## 目录

```text
transformer_shape_state_estimation_project_20261006/
├── 1003_model_release/          # 主项目：代码、模型、数据、结果、论文与图
│   ├── models/1003/             # 正式1003模型
│   ├── models/report1_mlp_2305k/# 同容量结构化残差MLP
│   ├── models/plain_mlp/        # 普通全连接MLP基线
│   ├── data/simulation/         # 10万组完整数据与1 mm体素过滤数据
│   ├── data/physical/           # 0429、UIUC/Gatech及有荷载实物数据
│   ├── python/                  # 训练、推理、状态估计、统计和绘图代码
│   ├── physics_cpp/             # C++/Python物理模型与数据生成代码
│   ├── reports/                 # JSON指标和NPZ逐样本预测
│   └── paper/                   # RoboSoft论文工程和全部图片
├── sorosim_validation/          # SoRoSim独立验证代码、工具箱与250组结果
├── tools/                       # 本归档的便捷入口和完整性检查
├── requirements.txt
├── FILE_MANIFEST.txt            # 所有文件与大小（打包时生成）
└── SHA256SUMS.txt                # 全文件校验和（打包时生成）
```

更细的实验说明见 `1003_model_release/README.md`，全部复现实验命令见
`1003_model_release/RUN_COMMANDS.md`。

## 关键文件

- 正式权重：`1003_model_release/models/1003/1003_transformer.pt`
- 权重 SHA-256：`850b4045d887ce6945a3e47270f8f2bfda8ff9f190f38a5492e05dc958531a7c`
- 未过滤 10 万组数据：`1003_model_release/data/simulation/static_100k_complete.csv`
- 固定仿真前向结果：`1003_model_release/reports/unfiltered_from_filtered_best/forward_benchmark.json`
- 35 组实物状态估计：`1003_model_release/reports/unfiltered_from_filtered_best/physical_state_estimation.json`
- 逐样本预测：同一报告目录中的 NPZ 文件
- 250 组无外载 SoRoSim 结果：`sorosim_validation/results/no_load_250/`
- SoRoSim 交互式预览：`sorosim_validation/results/no_load_250/state_estimation/interactive_preview.html`

历史 JSON 报告中的绝对路径记录的是实验当时的原始位置，作为来源信息保留；可执行
Python 和 shell 入口的默认路径已经改成相对本归档的位置。

## 环境

推荐 Python 3.10 或更高版本。CUDA 不是必须的，但训练和批量状态估计建议使用 GPU。

```bash
cd /path/to/transformer_shape_state_estimation_project_20261006
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

重算 chain-rule/Cosserat 物理基线需要 MATLAB 和 Optimization Toolbox；重建
SoRoSim 真值需要 MATLAB 及归档内的 SoRoSim 工具箱。直接读取现有报告和运行神经
网络推理不需要 MATLAB。

## 快速运行

先验证核心文件：

```bash
python tools/verify_package.py --deep
```

用 1003 模型做一次前向预测：

```bash
python tools/predict_1003.py \
  --pull-mm 20 \
  --angles-deg 0 10 -5 0 20 0 0 -10 5 0 \
  --device auto \
  --output output/one_forward_result.json
```

输入限制为绳索拉动量 0--40 mm、Disk2--Disk11 十个旋转角各
`-180°--180°`。输出含固定基座和十个可动碟片的坐标，以及末端轴向单位向量。

根据末端位置与方向做 H0 梯度状态估计：

```bash
python tools/estimate_1003_state.py \
  --pull-mm 20 \
  --angles-deg 0 10 -5 0 20 0 0 -10 5 0 \
  --tip-position-mm 15 -8 250 \
  --tip-direction 0.10 -0.05 0.99 \
  --device auto \
  --output output/one_state_estimate.json
```

`tip-position-mm` 与训练/评估采用同一机械臂基坐标系；`tip-direction` 会自动
单位化。中间碟片坐标只作为输出，不进入优化目标。

## 训练和评估

从最佳过滤模型初始化并在未过滤 10 万组数据上复现 1003 微调：

```bash
cd 1003_model_release
python python/train_compact_0930_transformer.py \
  --csv data/simulation/static_100k_complete.csv \
  --out-dir models/1003_reproduced \
  --reference-split-npz models/compact_0930_d192_l6_ff576/split_indices.npz \
  --initial-state models/compact_0930_d192_l6_ff576/compact_0930_transformer.pt \
  --reuse-initial-scalers --d-model 192 --nhead 8 --num-layers 6 \
  --ff-dim 576 --epochs 100 --batch-size 512 --lr 4e-5 \
  --warmup-epochs 0 --eta-min-ratio 0.25 --no-amp
```

重新运行固定前向、MuJoCo 和实物评估：

```bash
python python/evaluate_unfiltered_from_filtered_best.py
```

该命令会覆盖其目标报告文件；如需严格保留归档结果，请先复制 `reports/`，或把脚本
中的输出目录改到新位置。更多八层、token、过滤/未过滤、MLP 和论文绘图命令见
`1003_model_release/RUN_COMMANDS.md`。

## 已归档的正式结果

- 14,909 组固定仿真测试：坐标 RMSE 0.656 mm；全碟片平均欧氏误差
  0.837 mm，P90 1.665 mm；末端轴向平均误差 0.613°。
- 35 组实物状态估计：全碟片平均误差 3.256 mm，P90 5.532 mm，
  88.57% 的误差不超过 5.4 mm；末端轴向平均误差 2.402°，P90 5.150°。

这些数值来自归档中的固定报告，不是重新估算。物理数据从未用于训练、标准化或模型
选择。末端“方向”是轴向单位向量，不包含绕该轴的滚转角。

SoRoSim 的 250 组全角域无外部载荷测试是域外压力测试；虽然没有末端外力，但保留
重力和碟片自重。它与训练用 chain-rule/PCS 数据存在明显域差，因此结果不作为论文
正式主结果，仍完整保留以便继续研究。

## 完整性

`FILE_MANIFEST.txt` 列出除两个清单文件自身外的全部内容文件及字节数；
`SHA256SUMS.txt` 校验除自身外的全部文件。解压后可在根目录运行：

```bash
sha256sum -c SHA256SUMS.txt
python tools/verify_package.py --deep
```

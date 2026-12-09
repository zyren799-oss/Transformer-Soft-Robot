# 独立 Cosserat 前向运动学模型

这个目录是从当前 `pcs_cosserat/cosserat_rod.py` 物理模型中拆出的独立 Python 版本，不依赖 3DGS、CUDA 或 MATLAB。Python 便于后续多进程批量生成数据，也能直接保存为 NumPy 数据集。

## 输入和输出

- 输入 1：电机侧绳索拉动长度，单位 m（命令行使用 mm）。
- 输入 2：10 个活动碟片的独立旋转角，按 disk1 到 disk10 排列。
- disk0 是固定基座，不在角度输入中。
- 输出 `positions_m` 的形状为 `(11, 3)`，第 0 行是固定基座，后 10 行是活动碟片中心。
- 只需要活动碟片时使用 `result.disk_positions_m`，形状为 `(10, 3)`。

角度表示每个导绳碟片相对局部 Cosserat 杆截面的独立自转，不是串联刚性机械臂中会向后传播的关节角。碟片角通过改变绳孔路径影响平衡形状。

默认采用右手坐标系：基座位于原点，直臂沿 `-Z` 悬垂。所有内部物理量使用 SI 单位。

## 单次计算

```python
import numpy as np
from cosserat_forward_kinematics import CosseratForwardKinematics

model = CosseratForwardKinematics()

# 电机侧拉绳 10 mm，disk1..disk10 的角度（度）
angles_deg = np.array([0, 10, -5, 0, 20, 0, 0, -10, 5, 0])
result = model.forward(
    commanded_pull_length_m=10e-3,
    disk_angles_rad=np.deg2rad(angles_deg),
)

print(result.positions_m)       # 固定基座 + 10 个活动碟片，(11, 3)
print(result.disk_positions_m)  # 仅 10 个活动碟片，(10, 3)
print(result.tendon_tension_n, result.residual_norm, result.success)
```

命令行等价调用：

```bash
python -m cosserat_forward_kinematics \
  --pull-mm 10 \
  --angles-deg 0 10 -5 0 20 0 0 -10 5 0 \
  --output output/one_fk_result.json
```

当前实验标定中 `actuation_transmission_ratio=0.6`，所以电机侧命令 10 mm 对应模型中的有效缩短 6 mm。若输入已经是有效几何缩短，可调用 `model.forward_effective_pull(...)`。

## 修改物理参数

直接复制并编辑 `default_parameters.json`。可调整：

- 段长、杨氏模量、泊松比和背骨半径；
- 绳索路由半径、等效绳刚度和初始方位角；
- 每个活动碟片质量、重力和传动比例；
- RK4 积分步数、连续求解步长和残差阈值；
- 输出坐标系的基座位置与旋转矩阵。

Python 中加载自定义配置：

```python
from cosserat_forward_kinematics import (
    CosseratForwardKinematics,
    load_configuration,
)

p, solver, base_p, base_R = load_configuration("my_parameters.json")
model = CosseratForwardKinematics(p, solver, base_p, base_R)
```

## 大规模数据生成

下面使用拉丁超立方在 11 维输入空间采样，并用多个进程求解：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m cosserat_forward_kinematics.generate_dataset \
  --samples 10000 \
  --pull-min-mm 0 --pull-max-mm 20 \
  --angle-min-deg -90 --angle-max-deg 90 \
  --workers 8 \
  --output output/cosserat_fk_10k.npz
```

NPZ 中主要数组：

- `commanded_pull_lengths_m`: `(N,)`
- `effective_pull_lengths_m`: `(N,)`
- `disk_angles_rad`: `(N, 10)`
- `positions_m`: `(N, 11, 3)`
- `moving_disk_positions_m`: `(N, 10, 3)`
- `tendon_tensions_n`, `residual_norms`, `success`: `(N,)`

默认只保存位置以减小体积；增加 `--save-orientations` 可保存 `(N, 11, 3, 3)` 的碟片姿态。输出旁边会生成同名 `.metadata.json`，记录参数和成功率。失败样本由 `success=False` 标记，对应位置为 `NaN`。

也可以使用 CSV 明确给出命令：首行为 `pull_mm,disk1_deg,...,disk10_deg`，然后传入 `--commands-csv commands.csv`。

对连续轨迹，直接调用 `forward_batch`，或者把上一帧作为 `previous` 传给 `forward`，可显著减少求解时间。

## 验证

```bash
python -m unittest cosserat_forward_kinematics.test_model -v
```

注意：当前模型和原模型一样采用单根、无摩擦且始终张紧的绳索。若某组命令算出负张力，该状态对真实绳索不具备物理意义，批量数据使用前应按 `tendon_tensions_n >= 0` 再筛选。

## 生成旧版 90 列 CSV 格式的 10 万组数据

`generate_legacy_csv.py` 对齐
`Data_random_Lact_rotations_100000_1/all_samples_20260314_045400.csv` 的列名和单位：

- `Lact(m)`：直接作为有效拉绳缩短量，不额外乘传动比例；
- `Disk2_deg` 到 `Disk11_deg`：对应当前模型的十个活动碟片；
- 位置以 cm 保存，并同时写入旋转输入形状和零旋转静态基线；
- 坐标沿用旧 CSV：disk0 位于原点，直臂沿 `+Z`，旧 MATLAB 图中通过反转 Z 轴显示向下；
- 保存末端方向单位向量；
- 十个角度独立均匀采样，不进行相邻角度差过滤；
- 默认初始绳孔方位角为 0，因此零旋转时在 XZ 平面弯曲。

直接运行预设脚本：

```bash
bash run_generate_100000.sh
```

可通过环境变量修改进程数，例如：

```bash
WORKERS=12 bash run_generate_100000.sh
```

输出目录为 `output/Data_random_Lact_rotations_100000_cosserat_fk/`。除 CSV 外，脚本还会输出诊断 NPZ 和元数据 JSON；任何未收敛行在 CSV 中保留输入、输出位置写为 `NaN`，并在诊断文件中标记 `success=False`。

## C++ 高速生成器

`cpp/cosserat_dataset.cpp` 将 Cosserat 残差、RK4 积分和 Levenberg-Marquardt
求解全部编译为本机代码，并通过 OpenMP 并行。它先对相邻样本直接 warm-start，只有直接求解失败时才启动 continuation，适合 10 万组离线采集。

编译并生成 10 万组：

```bash
bash run_generate_100000_cpp.sh
```

默认使用 24 个线程，也可以通过环境变量调整：

```bash
THREADS=20 bash run_generate_100000_cpp.sh
```

C++ 输出位于 `output/Data_random_Lact_0_5cm_rotations_100000_cosserat_cpp/`，包含兼容的
90 列主 CSV、逐样本诊断 CSV 和参数元数据 JSON。程序每秒刷新已完成数量、速度和 ETA。

## C++ 动态轨迹数据生成器

`cpp/cosserat_dynamics_dataset.cpp` 使用当前 Cosserat 模型生成与旧动态 PCS 数据兼容的
74 列 transition CSV。默认配置为 2500 条轨迹、每条 160 步，共 40 万行：

- Lact 范围为 0–5 cm，旋盘角度范围为 -180° 到 180°；
- 45% 轨迹从零控制起步，35% 从近零控制起步，其余从全范围随机控制起步；
- 每步 Lact 增量不超过 0.4 mm，每个旋盘角度增量不超过 1.5°；
- 每行保存当前碟片位置、下一步碟片位置和 `exitflag_next`；
- 轨迹级 OpenMP 并行，随机种子按轨迹固定，因此线程数变化不影响采样命令。

正式生成命令：

```bash
THREADS=24 bash run_generate_dynamic_2500_cpp.sh
```

输出位于 `output/Dynamic_Cosserat_2500x160_Lact_0_5cm/`，包含主 CSV、逐 transition
诊断 CSV 和参数元数据 JSON。

## 静态形状 Transformer 替代模型

`train_static_shape_transformer.py` 使用新的 0–5 cm 静态 Cosserat 数据训练网络。
模型不独立回归十个绝对点，而是预测十段相邻碟片位移，再从固定基座累计重建整条形状；
训练损失同时约束位置、段向量、段长、切向、曲率和末端方向。训练命令：

```bash
bash run_train_static_shape_transformer.sh
```

单组推理示例：

```bash
/home/robot/miniconda3/envs/sam2/bin/python \
  predict_static_shape_transformer.py \
  --pull-mm 20 \
  --angles-deg 0 10 -5 0 20 0 0 -10 5 0
```

模型和测试指标保存在 `output/NN_static_shape_transformer_cosserat_0_5cm/`。

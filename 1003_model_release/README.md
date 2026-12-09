# 1003 模型完整归档

该目录是1003模型的独立副本。原始项目中的文件没有被移动或删除。

1003是一个2,305,734参数的Transformer：先从表现最好的1 mm体素过滤模型
严格加载权重与三个标准化器，再在完整10万组纯仿真数据上以低学习率微调。
实物数据和MuJoCo数据只用于测试，不参与训练或模型选择。

## 最重要的入口

- 最终权重：`models/1003/1003_transformer.pt`
- 完整训练目录：
  `models/compact_0930_d192_l6_ff576_unfiltered_from_filtered_best/`
- 总实验说明：`docs/1003_EXPERIMENTS.md`
- 14页主图：
  `paper/robosoft2027_shape_estimation/figures/1003/1003_main_figures.pdf`
- 全部35组实物三维预览：
  `paper/robosoft2027_shape_estimation/figures/1003/physical_all_previews/physical_all_cases.pdf`
- 全部128组MuJoCo三维预览：
  `paper/robosoft2027_shape_estimation/figures/1003/simulation_all_previews/simulation_all_cases.pdf`
- 运行命令：`RUN_COMMANDS.md`
- 机器可读清单：`MANIFEST.json`

## 八层注意力消融

已在不改变 token、隐藏宽度、注意力头数、前馈层宽度和训练/测试划分的条件下，
把 encoder 从6层增加到8层并完成全部固定测试。八层模型参数量为3,047,622。

- 实验说明：`docs/1003_8L_EXPERIMENTS.md`
- 最终权重：`models/1003_8layer/1003_8layer_transformer.pt`
- 全部报告：`reports/1003_8layer/`
- 配对统计：`reports/1003_8layer_paired_comparison.json`
- 5页对比图：
  `paper/robosoft2027_shape_estimation/figures/1003_8layer_comparison/1003_6layer_vs_8layer_all_figures.pdf`

八层模型的前向坐标RMSE从0.656 mm降至0.593 mm，但实物形状状态估计的
平均误差从3.256 mm增至4.158 mm，P90从5.532 mm增至7.557 mm。因此，
该模型保留为深度消融实验，不替换六层1003论文主模型。

## 前向相邻角差 Token 消融

原 token 的第一维恒为零。本实验把它改为当前碟片到下一碟片的角度差，末端
token 用零填充，并直接在未过滤的10万组仿真数据上从随机初始化训练。

- 实验说明：`docs/1003_NEXT_ANGLE_DELTA_EXPERIMENTS.md`
- 最终权重：
  `models/1003_next_angle_delta_unfiltered_direct/1003_next_angle_delta_transformer.pt`
- 全部报告：`reports/1003_next_angle_delta_unfiltered_direct/`
- 严格受控配对统计：`reports/1003_next_angle_delta_direct_token_ablation.json`
- 5页对比图：
  `paper/robosoft2027_shape_estimation/figures/1003_next_angle_delta/1003_next_angle_delta_all_figures.pdf`

该 token 将实物方向平均误差降至1.447度、MuJoCo方向平均误差降至0.335度，
但前向与实物形状误差均变差。因此它保留为 token 消融，不替换正式1003。

## 目录说明

- `models/`：1003、八层消融、相邻角差token消融、过滤初始化模型、Report1和同参数量MLP。
- `data/simulation/`：完整10万组数据和1 mm体素过滤数据。
- `data/physical/0429/`：35组实物状态估计原始数据。
- `data/mujoco/`：固定128组独立MuJoCo验证数据。
- `python/`：训练、前向测试、状态估计与统计代码。
- `matlab/`、`matlab_physics/`：chain-rule/Cosserat基线及批处理入口。
- `physics_cpp/`：C++/Python前向物理模型副本。
- `reports/`：主模型和消融模型的JSON统计、NPZ逐样本结果和配对bootstrap检验。
- `paper/`：RoboSoft论文工程、全部PDF/SVG/400-dpi PNG图和绘图脚本。
- `docs/`：1003、过滤模型、Report1及随机种子实验说明。

## 核心结果

- 固定仿真测试集：坐标RMSE 0.656 mm，逐碟片平均0.837 mm，P90 1.665 mm。
- 实物状态估计：平均3.256 mm，P90 5.532 mm，88.57%误差不超过5.4 mm。
- 实物末端方向：平均2.402度，P90 5.150度。
- MuJoCo状态估计：平均4.475 mm，P90 9.620 mm。
- MuJoCo末端方向：平均0.932度，P90 1.676度。

## 数据边界

模型训练只使用 `data/simulation/` 中的仿真CSV。`data/physical/` 和
`data/mujoco/` 严格作为测试数据。当前监督的朝向是末端局部z轴方向向量，
不是包含轴向滚转角的完整SO(3)姿态。

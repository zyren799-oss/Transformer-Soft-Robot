# 共同 MuJoCo 迁移验证结果

本报告对应仓库的 [cross_mujoco 配对数据](../../simulation_datasets/cross_mujoco/README.md)。表格覆盖 Method1、Method2、Method3 的 36 个配置，每个配置训练 3 个种子，共 108 次训练。本轮结论针对这套准静态共同测试，历史 0429 实测沿用其原有实验记录。

## 实验设置

三种仿真器为同一批 200 条走线求解六个相邻静态平衡状态，相邻档位的拉量增加 5 mm。Energy Elastic PCS、六应变 Cosserat 和 MuJoCo 3.14.0 使用匹配的指令、名义物理参数和走线级划分。对任一训练来源，三种方法读取相同的目标标签和划分。训练、验证和测试各含 160、20、20 条走线，对应 800、100、100 个相邻状态对。

| 方法 | 推理输入 |
| --- | --- |
| Method1 | 上一档和目标档拉量，上一档十盘 XYZ |
| Method2 | 目标档拉量和十盘设定角 |
| Method3 | 目标档拉量、十盘设定角和上一档十盘 XYZ |

每种方法分别在单一仿真来源上训练，使用种子 42、43、44，训练 80 轮，批大小 64。iTransformer 和 Timer 的学习率为 0.002，两种 MLP 为 0.001。权重按训练来源的验证集选定，随后冻结，并统一在 MuJoCo 留出的 20 条走线、100 个目标上评分。Method1 和 Method3 读取上一档真实 MuJoCo 形状。目标档形状只用于计算误差，各方法均直接预测十个可动盘的位置。

## 误差指标

Mean 为逐目标、逐盘的 XYZ 欧氏距离平均值。坐标 RMSE 对所有目标、评分盘和 XYZ 分量计算后开平方。末端指标只取最后一个可动盘。每个表格单元格依次给出三种子平均的 Mean / 坐标 RMSE，单位 mm。RMSE 先按种子计算，再对三个种子取平均。

复制上一档形状的基线在十盘上为 **9.507 / 7.250 mm**，在末端为 **20.566 / 13.023 mm**。

## 十盘结果

| 训练来源 | 网络 | Method1 | Method2 | Method3 |
| --- | --- | ---: | ---: | ---: |
| Energy Elastic PCS | iTransformer | 2.411 / 1.723 | 14.538 / 10.900 | 2.586 / 1.891 |
| Energy Elastic PCS | Timer | 2.599 / 1.894 | 16.649 / 12.585 | 2.874 / 2.070 |
| Energy Elastic PCS | MLP-A | 8.060 / 5.596 | 18.584 / 13.902 | 7.422 / 5.123 |
| Energy Elastic PCS | MLP-B | 11.652 / 8.273 | 22.674 / 16.942 | 8.074 / 5.573 |
| 六应变 Cosserat | iTransformer | 2.479 / 1.859 | 12.307 / 9.211 | 2.624 / 2.004 |
| 六应变 Cosserat | Timer | 2.712 / 2.033 | 11.913 / 9.304 | 2.718 / 2.028 |
| 六应变 Cosserat | MLP-A | 8.312 / 5.792 | 16.558 / 12.438 | 7.818 / 5.484 |
| 六应变 Cosserat | MLP-B | 11.597 / 8.285 | 19.475 / 14.944 | 8.034 / 5.604 |
| MuJoCo | iTransformer | 2.521 / 1.892 | 11.203 / 8.438 | 2.627 / 2.049 |
| MuJoCo | Timer | 2.706 / 2.046 | 11.347 / 8.899 | 2.728 / 2.069 |
| MuJoCo | MLP-A | 8.415 / 5.892 | 15.897 / 11.789 | 7.642 / 5.380 |
| MuJoCo | MLP-B | 12.285 / 8.741 | 18.693 / 14.341 | 8.157 / 5.755 |

## 末端结果

| 训练来源 | 网络 | Method1 | Method2 | Method3 |
| --- | --- | ---: | ---: | ---: |
| Energy Elastic PCS | iTransformer | 5.225 / 3.304 | 29.990 / 19.669 | 5.645 / 3.756 |
| Energy Elastic PCS | Timer | 5.373 / 3.399 | 34.159 / 21.685 | 5.689 / 3.621 |
| Energy Elastic PCS | MLP-A | 15.836 / 10.341 | 38.149 / 24.512 | 15.627 / 9.812 |
| Energy Elastic PCS | MLP-B | 25.413 / 16.062 | 48.129 / 30.929 | 16.668 / 10.618 |
| 六应变 Cosserat | iTransformer | 5.665 / 3.767 | 25.487 / 16.676 | 6.142 / 4.247 |
| 六应变 Cosserat | Timer | 5.995 / 3.909 | 25.794 / 17.031 | 5.858 / 3.861 |
| 六应变 Cosserat | MLP-A | 16.566 / 10.840 | 34.234 / 22.084 | 17.221 / 10.881 |
| 六应变 Cosserat | MLP-B | 24.861 / 15.778 | 44.183 / 28.743 | 17.066 / 10.796 |
| MuJoCo | iTransformer | 5.876 / 3.866 | 23.942 / 15.819 | 6.415 / 4.465 |
| MuJoCo | Timer | 6.100 / 3.964 | 25.448 / 16.666 | 6.174 / 4.002 |
| MuJoCo | MLP-A | 16.627 / 10.989 | 33.109 / 21.237 | 16.591 / 10.568 |
| MuJoCo | MLP-B | 25.088 / 16.109 | 43.042 / 27.823 | 17.739 / 11.387 |

## 迁移结果解读

- **Method1 和 Method3 的注意力模型保持了接近同域的精度。** 两个跨仿真来源的十盘 Mean 分别为 2.411–2.712 mm 和 2.586–2.874 mm。四个跨域组合相对各自同域模型的误差变化，Method1 为 −0.111 至 +0.006 mm，Method3 为 −0.041 至 +0.146 mm。
- **从 Energy Elastic PCS 迁移时，Method1 的两种注意力网络都略低于 Method3。** iTransformer 的十盘 Mean 为 2.411 与 2.586 mm，Timer 为 2.599 与 2.874 mm。从六应变 Cosserat 迁移时，Method3 相对 Method1 的十盘差值分别为 +0.145 和 +0.006 mm，两者的走线配对 bootstrap 区间均包含零。两种方法的输入构成不同，差值应按整套方法解释。
- **Method2 的 PCS 迁移误差高于同域。** iTransformer 和 Timer 的十盘 Mean 分别增加 3.334 mm（95% 区间 1.974–4.719 mm）和 5.302 mm（3.482–7.304 mm）。同一训练来源及网络下，加入上一档形状的 Method3 在全部 12 个组合中的十盘和末端 Mean 都低于 Method2。
- **Method3 的两种 MLP 优于对应的 Method1 MLP。** 在两个跨仿真来源上，Method3 的 MLP 十盘 Mean 为 7.422–8.074 mm，Method1 为 8.060–11.652 mm。四组比较按相同网络、相同训练来源配对。

汇总 CSV 的区间为「跨仿真训练减去同方法、同网络、同种子的 MuJoCo 训练」的十盘 Mean 差值。先在三个种子上平均差值，再对 20 条测试走线做 10,000 次配对 bootstrap，按走线保留其五个目标。区间描述这批测试走线的采样不确定性，种子波动单列在 CSV 的最小值和最大值字段。

该实验覆盖匹配名义物理参数下、拉量增加 5 mm 的准静态单步预测。Method1 和 Method3 的结果以可观测上一档完整形状为条件。连续运动、回拉、递推和实物跨域泛化需要相应的独立实验。

## Results 英文段落

We evaluated frozen checkpoints from three training simulators on the same 100 held-out MuJoCo targets from 20 routing configurations. Each reported metric was averaged over three training seeds. For iTransformer trained on Energy Elastic PCS, the mean ten-disk position errors of Method1, Method2, and Method3 were 2.411, 14.538, and 2.586 mm, respectively. For six-strain Cosserat training, the corresponding errors were 2.479, 12.307, and 2.624 mm. The MuJoCo-trained counterparts achieved 2.521, 11.203, and 2.627 mm, and copying the previous shape yielded 9.507 mm. Under the same protocol, Method2 with Timer incurred a 5.302 mm increase after PCS-to-MuJoCo transfer, with a 95% paired route-bootstrap interval of 3.482 to 7.304 mm. Methods 1 and 3 used the observed previous shape and achieved cross-simulator ten-disk errors of 2.411–2.874 mm across the two attention backbones. These values characterize single-step prediction between quasi-static equilibria at a 5 mm pull increment.

**Suggested table caption.** Frozen cross-simulator predictions on 100 held-out MuJoCo targets from 20 routing configurations. Each cell reports mean Euclidean position error / coordinate RMSE in mm, averaged over three training seeds. The tip is the last movable disk.

## 数据文件

| 文件 | 内容 |
| --- | --- |
| [summary.csv](summary.csv) | 36 个配置的十盘和末端 Mean、坐标 RMSE、种子范围及迁移差值区间 |
| [per_seed.csv](per_seed.csv) | 108 个 MuJoCo 评估的逐种子 Mean、坐标 RMSE 和 P90 |
| [共享仿真数据](../../simulation_datasets/cross_mujoco/README.md) | 三套配对扫描、配置元数据及校验值 |
| [实验归档](../../results/cross_mujoco/README.md) | 108 个模型权重、各次训练参数和逐样本预测 |

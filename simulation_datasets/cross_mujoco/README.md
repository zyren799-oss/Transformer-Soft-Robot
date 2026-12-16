# 三种方法的共同 MuJoCo 迁移验证

这套数据用于比较 Method1、Method2、Method3 在 Energy Elastic PCS、六应变 Cosserat 和 MuJoCo 上分别训练后，冻结模型在同一批 MuJoCo 目标上的单步预测误差。生成时使用共同的名义物理参数和随机种子 42，MuJoCo 版本为 3.14.0。

| 训练来源 | 数据 | 元数据 |
| --- | --- | --- |
| Energy Elastic PCS | [scans.npz](energy_elastic_pcs/scans.npz) | [metadata.json](energy_elastic_pcs/metadata.json) |
| 六应变 Cosserat | [scans.npz](six_strain_cosserat/scans.npz) | [metadata.json](six_strain_cosserat/metadata.json) |
| MuJoCo | [scans.npz](mujoco/scans.npz) | [metadata.json](mujoco/metadata.json) |

三套数据共用 200 条走线、每条走线的六档拉量，以及相邻档位的配对索引。每步拉量增加 5 mm。盘中心坐标由各自的仿真器求解，单位为 mm，相对于底座，+Z 向下。每条走线只属于一个划分。

| 划分 | 走线 | 相邻状态对 |
| --- | ---: | ---: |
| 训练 | 160 | 800 |
| 验证 | 20 | 100 |
| 测试 | 20 | 100 |

**共同测试集取自 `mujoco/scans.npz`。** 用 `split[h1_scan_idx] == "test"` 筛出 100 对，再通过 `h1_target_idx` 取目标档十个可动盘的 XYZ。Method1 和 Method3 从同一份 MuJoCo 文件读取 `h1_history_idx` 对应的上一档形状。Method2 读取该目标档的拉量和走线角。

训练时用 `--data` 指定对应来源的 NPZ。评估时把这份 MuJoCo NPZ 传给 [共同评估脚本](../../Method3/evaluate_mujoco.py) 的 `--data`。三个文件的校验值见 [SHA256SUMS.txt](SHA256SUMS.txt)。在本目录运行 `shasum -a 256 -c SHA256SUMS.txt` 可核对文件。

最新的十盘与末端结果、逐种子数据和英文 Results 段落见[共同 MuJoCo 迁移验证结果](../../docs/cross_mujoco/README.md)。

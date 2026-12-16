# 共同 MuJoCo 迁移实验归档

本目录保存三种方法、四个网络、三个训练来源和三个种子的 108 个冻结模型。所有模型都在相同的 100 个 MuJoCo 留出目标上评分。表格、指标说明和英文 Results 段落见[结果文档](../../docs/cross_mujoco/README.md)。

| 文件 | 内容 |
| --- | --- |
| [report.json](report.json) | MuJoCo 评估指标、配对迁移差值、测试集校验值和每个模型的文件路径 |
| [predictions.npz](predictions.npz) | 扫描 ID、目标档、拉量、走线角、真实形状、复制上一档基线和 108 组预测 |
| [checkpoints/](checkpoints/) | 按 `方法/训练来源/网络/种子` 排列的模型权重与训练报告 |

每个模型目录的 `report.json` 记录实际训练超参数、最佳轮次、验证误差和来源内留出成绩。Method1 保存 `itransformer.pt`、`timer.pt` 或 `mlp.pt`，Method2 和 Method3 保存 `model.pt`。报告里的文件路径相对于仓库根目录。预测 NPZ 中的模型键与评估报告一致，例如 `Method3_pcs_itransformer_seed42`。每个模型输出为 `[100, 10, 3]`，坐标单位 mm。

在仓库根目录安装 `requirements.txt` 后，可用下列命令复核 PCS 训练、种子 42 的 MLP-A 在三个方法下的迁移结果。

```sh
python Method3/evaluate_mujoco.py \
  --data simulation_datasets/cross_mujoco/mujoco/scans.npz \
  --run-method1 pcs mlp_5layer_128_64_128_32_16 results/cross_mujoco/checkpoints/Method1/pcs/mlp_5layer_128_64_128_32_16/42 \
  --run-method2 results/cross_mujoco/checkpoints/Method2/pcs/mlp_5layer_128_64_128_32_16/42 \
  --run results/cross_mujoco/checkpoints/Method3/pcs/mlp_5layer_128_64_128_32_16/42 \
  --output output/cross_mujoco_recheck
```

复核 Timer 或 iTransformer 时，先检出对应的上游代码。

| 网络 | 上游修订 | 检出目录 |
| --- | --- | --- |
| iTransformer | [Time-Series-Library `4e938a1`](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e) | `output/upstream_tsl/` |
| Timer | [Large-Time-Series-Model `1ff8d1a`](https://github.com/thuml/Large-Time-Series-Model/tree/1ff8d1afc073182e6d46022069ff32470ab47945) | `output/upstream_timer/` |

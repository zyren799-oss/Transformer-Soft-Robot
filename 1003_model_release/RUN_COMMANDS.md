# 1003模型复现命令

以下命令均从本目录执行。训练需要安装PyTorch；绘图需要NumPy、SciPy和
Matplotlib；重新生成MuJoCo真值需要MuJoCo；物理基线先验需要MATLAB与
Optimization Toolbox。

## 直接使用最终模型

最终模型位于：

```text
models/1003/1003_transformer.pt
```

检查文件哈希：

```bash
sha256sum models/1003/1003_transformer.pt
```

预期结果：

```text
850b4045d887ce6945a3e47270f8f2bfda8ff9f190f38a5492e05dc958531a7c
```

## 从过滤模型继续微调，复现1003

```bash
python python/train_compact_0930_transformer.py \
  --csv data/simulation/static_100k_complete.csv \
  --out-dir models/compact_0930_d192_l6_ff576_unfiltered_from_filtered_best_reproduced \
  --reference-split-npz models/compact_0930_d192_l6_ff576/split_indices.npz \
  --initial-state models/compact_0930_d192_l6_ff576/compact_0930_transformer.pt \
  --reuse-initial-scalers \
  --d-model 192 \
  --nhead 8 \
  --num-layers 6 \
  --ff-dim 576 \
  --epochs 100 \
  --batch-size 512 \
  --lr 4e-5 \
  --warmup-epochs 0 \
  --eta-min-ratio 0.25 \
  --no-amp
```

训练随机过程可能造成很小的数值波动。归档权重是论文结果所用的固定检查点。

## 重新运行全部1003评估

```bash
python python/evaluate_unfiltered_from_filtered_best.py
python python/compare_1003_paired_effect.py
```

第一条命令会依次运行固定仿真前向测试、128组MuJoCo状态估计和35组实物
状态估计。已有报告均保留在 `reports/unfiltered_from_filtered_best/`。

## 八层注意力消融

八层最终权重位于：

```text
models/1003_8layer/1003_8layer_transformer.pt
```

检查文件哈希：

```bash
sha256sum models/1003_8layer/1003_8layer_transformer.pt
```

预期结果：

```text
cd143cc7874ae8be5a6f0520702ec8b74f25c5a5e962fc7ba96c30df465dbb59
```

从八层过滤数据检查点继续微调：

```bash
python python/train_compact_0930_transformer.py \
  --csv data/simulation/static_100k_complete.csv \
  --out-dir models/1003_8layer_reproduced \
  --reference-split-npz models/1003_8layer_filtered/split_indices.npz \
  --initial-state models/1003_8layer_filtered/compact_0930_transformer.pt \
  --reuse-initial-scalers \
  --d-model 192 \
  --nhead 8 \
  --num-layers 8 \
  --ff-dim 576 \
  --epochs 100 \
  --batch-size 512 \
  --lr 4e-5 \
  --warmup-epochs 0 \
  --eta-min-ratio 0.25 \
  --no-amp
```

重新运行八层的固定前向、MuJoCo、实物测试和配对检验：

```bash
python python/evaluate_1003_8layer.py
python python/compare_1003_8layer_effect.py
python paper/robosoft2027_shape_estimation/tools/generate_1003_8layer_comparison.py
```

八层模型没有替换六层1003。详细原因见 `docs/1003_8L_EXPERIMENTS.md`。

## 前向相邻角差 Token 消融

最终权重位于：

```text
models/1003_next_angle_delta_unfiltered_direct/1003_next_angle_delta_transformer.pt
```

检查文件哈希：

```bash
sha256sum models/1003_next_angle_delta_unfiltered_direct/1003_next_angle_delta_transformer.pt
```

预期结果：

```text
0f003546bd8909506fb2fcbf43900c09b95bbe42101db00b0f945c77bc89c562
```

直接使用未过滤10万组仿真数据从头训练：

```bash
python python/train_compact_0930_transformer.py \
  --csv data/simulation/static_100k_complete.csv \
  --out-dir models/1003_next_angle_delta_reproduced \
  --reference-split-npz models/compact_0930_d192_l6_ff576/split_indices.npz \
  --token-mode next_angle_delta \
  --d-model 192 \
  --nhead 8 \
  --num-layers 6 \
  --ff-dim 576 \
  --epochs 300 \
  --patience 40 \
  --batch-size 512 \
  --eval-batch-size 4096 \
  --num-workers 2 \
  --lr 8e-4 \
  --weight-decay 1e-5 \
  --warmup-epochs 10 \
  --eta-min-ratio 0.05 \
  --orientation-weight 1.0 \
  --huber-beta 0.01 \
  --seed 42 \
  --no-amp \
  --device cuda
```

重新运行全部固定测试、两组配对统计和绘图：

```bash
python python/evaluate_1003_next_angle_delta.py
python python/compare_1003_next_angle_delta_effect.py
python python/compare_next_angle_delta_direct_token_ablation.py
python paper/robosoft2027_shape_estimation/tools/generate_1003_next_angle_delta_comparison.py
```

详细结论见 `docs/1003_NEXT_ANGLE_DELTA_EXPERIMENTS.md`。

## 重新绘图

```bash
python paper/robosoft2027_shape_estimation/tools/generate_1003_figures.py
python paper/robosoft2027_shape_estimation/tools/generate_1003_experiment_figures.py
python paper/robosoft2027_shape_estimation/tools/generate_1003_all_previews.py
```

输出目录为 `paper/robosoft2027_shape_estimation/figures/1003/`。

## 重新生成MuJoCo验证集

```bash
python python/generate_report1_mujoco_validation.py \
  --csv data/simulation/static_100k_complete.csv \
  --split models/compact_0930_d192_l6_ff576_unfiltered/split_indices.npz \
  --output reports/report1_mujoco_validation.npz \
  --report reports/report1_mujoco_validation.json \
  --num-samples 128 \
  --seed 930
```

这一步会重新进行动力学仿真，通常不需要为了阅读论文结果而执行。

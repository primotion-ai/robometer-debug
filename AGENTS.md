# Yuheng 模型训练与评测

截至 2026-11-13，本仓库用于展示和比较的两组模型是 ICL AstraLabel 4B 和 ICL AstraLabel 27B LoRA。下文路径默认相对仓库根目录。

## 模型与权重

| 模型 | 实际训练配置 | 已评测的 checkpoint 步数 | 展示用权重 |
| --- | --- | --- | --- |
| Yuheng-4B | `logs/icl_4b_astralabel_001/config.yaml`，冻结视觉编码器，训练语言模型和进度头 | 3000、6000、9000、12000、15000 | `logs/icl_4b_astralabel_001/checkpoint-3000/` |
| Yuheng-27B | `logs/icl_27b_lora_astralabel_001/config.yaml`，冻结骨干，在全注意力层的 Q/K/V/O 投影上训练 LoRA（rank 256、alpha 64）和进度头 | 500、1000、1500、2000、2500 | `logs/icl_27b_lora_astralabel_001/checkpoint-1500/`，合并后的推理权重在其 `Yuheng-27B/` 子目录 |

两次训练均使用 BF16 计算，每卡 batch size 16，学习率 1e-5。启动入口分别是 `run_scripts/icl/single.sh 4b` 和 `run_scripts/icl/27b_lora_single.sh`。复现实验时，以表中对应 run 的实际配置和 `training_manifest.json` 为准。独立推理仓库在 `/mnt_slow/liuzihao/project/Yuheng-Inference`。

## 一个训练样本如何生成

1. **固定数据范围。** 图像来自 `/mnt/dataset/robometer-1m`，进度来自 `/mnt/dataset/robometer-1m-astralabel` 的 `frame_labels[].progress`。按 `dataset_mix` 逐集选择，排除 Robometer OOD 和 RoboReward Train。只使用已纳入且有效的标注，跳过待标、退回待重标、人工暂缓等轨迹。任务用 `(dataset_id, group_id)` 标识。启动时冻结成员及 train/validation 划分，按轨迹留出约 1% 验证。27B 复用 4B 的同一份清单。
2. **选参考帧。** 从 Astra 判为成功或次优的轨迹中，随机抽 3–11 个不同帧并按时间排序。任一相邻进度下降就放弃这次抽样。原始进度差小于 0.01 的相邻点组成平台，每个平台随机保留一帧。最终至少留两个锚点，且首末进度有正跨度。
3. **选 query。** 在同任务、同一数据划分内先抽轨迹再抽帧，允许参考轨迹本身，也允许失败轨迹。query 的原始进度必须落在参考首末进度的闭区间。每轮只查 8 个候选帧的元数据，最多 5 轮。每卡每轮尝试 2 倍 batch size 的参考候选，保留有效样本并补齐，选定后才读图。
4. **监督和推理。** 用参考首末进度将锚点和 query 归一化至 [0,1]。训练 prompt 展示 instruction、参考图及其归一化百分比、query 图。用 query 与相邻锚点的进度距离分配软标签，优化交叉熵。例如参考进度为 50%、60%、100%，query 为 90%，则 prompt 锚点为 0%、20%、100%，query 目标为 80%，分类权重为 [0, 0.25, 0.75]。推理时用锚点概率对锚点进度求加权平均，得到每个 query 帧的标量进度。

数据筛选见 `robometer/icl_progress/astra.py`，采样与监督见 `robometer/icl_progress/targets.py`，prompt 和模型见 `robometer/icl_progress/collator.py`、`robometer/icl_progress/model.py`。详细训练说明见 `robometer/icl_progress/README.md`。

## 当前 OOD 测试

下表使用冻结基准 `/mnt_slow/liuzihao/project/progress_model_baseline/benchmarks/ood_1101_20261108_v1/`。共 90 个任务、1101 条轨迹、31,088 帧，包括网页已标注的原 OOD 502 条（已排除叠毛巾）、成功轨迹截半得到的 259 条 `-half` 和 RoboFAC 的 340 条。

RoboFAC 的 20 条 1024×1024 轨迹已在原目录缩至 512×512。既有评测分数沿用缩图前的结果。

1. **先预测。** 读取 `inputs.jsonl` 每条记录中的 `icl_reference`，使用其中的参考轨迹、帧下标和显式进度，沿用训练 prompt，对该轨迹的每一帧预测，包括作为参考的轨迹。每个模型生成一份 `predictions.jsonl`，按 `trajectory_id` 对齐 `frame_indices` 和 `progress` 数组。
2. **再评分。** 真值在 `targets.jsonl`，固定帧对在 `pairs.jsonl`。同轨迹 35,232 对，跨轨迹 23,040 对，跨轨迹只在同参考组、同进度尺度内比较。预测和真值都把绝对进度差 ≤ 0.1 判为约等，其余判为大于或小于。三类关系一致记 1 分，各自按帧对总数归一化。
3. **读汇总。** 末帧进度按低于 1/3、从 1/3 到低于 2/3、至少 2/3 分为失败、次优、成功。末帧一致率比较预测与真值的类别。汇总表的 `average` 是同轨迹准确率、跨轨迹准确率和末帧一致率三者的算术平均。逐帧 MAE 单列，单位为进度百分点。

| 展示用 checkpoint | 同轨迹 | 跨轨迹 | 末帧一致率 | MAE | average |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B step 3000 | 73.05% | 72.77% | 74.11% | 11.28 | 73.31% |
| 27B LoRA step 1500 | 74.03% | 74.22% | 78.75% | 9.81 | 75.66% |

全部 10 个 checkpoint 的汇总在 `eval_astra_bench/outputs/ood_1101_astralabel_all_ckpts_20261111/complete_metrics.csv`。同目录下的 `run_sweep.py`、`score.py` 和各模型子目录分别对应批量推理入口、评分入口和逐轨迹预测。

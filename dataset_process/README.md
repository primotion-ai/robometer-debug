# LIBERO 按任务合并

`merge_libero.py` 读取五个成功缓存和五个失败缓存，按完整 `task` 字符串精确分组。
仅保留至少有一条成功轨迹的任务。不会改写 instruction、质量标签或对视频重新编码。

此前转换结果（本项目生成的数据已按要求删除，改用同事版本）：
112 个不同 instruction 中保留 111 个，含 5,659 条成功和
6,191 条失败，总计 11,850 条。保留的 111 个任务均同时包含成功和失败。
排除 `pick up the butter and put it in the basket` 的 50 条失败轨迹。

## 运行

从项目根目录运行：

```bash
.venv/bin/python dataset_process/merge_libero.py --output-root /mnt/dataset/robometer-1m/libero_all_custom --dry-run
.venv/bin/python dataset_process/merge_libero.py --output-root /mnt/dataset/robometer-1m/libero_all_custom
```

默认输入 `/mnt/dataset/robometer-1m`；重新转换时必须显式指定 `--output-root`，
选择数据集存储目录下尚不存在的目录，避免与同事的版本混淆。下方路径仅为重新生成示例。
输出目录已存在时拒绝覆盖；重复转换请指定新的 `--output-root`。

```bash
.venv/bin/python dataset_process/merge_libero.py \
  --input-root /mnt/dataset/robometer-1m \
  --output-root /mnt/dataset/robometer-1m/libero_all_custom \
  --suites 10 90 goal object spatial \
  --asset-mode symlink
```

默认 `symlink` 只生成元数据和软链接，依赖源帧/embedding 文件继续存在。
需要独立搬迁的副本时，使用 `--asset-mode copy` 和新的输出目录；这会复制媒体资产。

## 输出结构

```text
libero_all/
  manifest.json
  tasks.csv
  excluded_tasks.json
  libero_task_<instruction的稳定哈希>/
    dataset_info.json
    index_mappings.json
    processed_dataset/
    frames/
    embeddings/
  ... 共111个任务子集
```

`libero_all` 只是一层集合目录，不另行生成包含全部轨迹的总子集。
任务完整名称、成功/失败数量以及 suite 来源见 `tasks.csv`。
每个子集沿用 Robometer 的 Dataset.save_to_disk + index_mappings.json 格式。
新增 `source_dataset_key`、`source_suite`、`source_row_index`，保留原始 `id`、
`data_source` 和 `frames_path`（原视频来源，仅作溯源）。实际帧读取使用 `frames`。
`frames` 和 `embeddings_path` 相对于集合根目录解析。

## 分组口径

这里的任务指相同的 instruction 字符串，不等同于 LIBERO 原始环境/场景 ID。
`90` 套件在当前缓存中有 74 个不同 instruction；同一 instruction 可能覆盖不同场景。
跨 suite 的两个同名 instruction 也会合并，且可从来源字段区分：

- `pick up the book and place it in the back compartment of the caddy`：10、90。
- `turn on the stove`：90、goal。

脚本不推断同义句，不自动划分训练/测试，不改项目现有配置。

## 加载

```python
import json
import os
from pathlib import Path
from datasets import Dataset

root = Path('/mnt/dataset/robometer-1m/libero_all_custom')
manifest = json.loads((root / 'manifest.json').read_text())
keys = [item['subset'] for item in manifest['task_subsets']]
os.environ['ROBOMETER_PROCESSED_DATASETS_PATH'] = str(root)
first_task = Dataset.load_from_disk(str(root / keys[0] / 'processed_dataset'))
# 项目 DataConfig 的 train_datasets / eval_datasets 使用所选 keys。
```

不要直接把 `data.train_datasets` 设为 `[libero_all]`：项目已有同名别名指向旧缓存。
新集合使用 manifest 中的 `libero_task_...` 子集键。选用原训练加载器时，仍会执行其
原有短轨迹过滤；这里的 11,850 是转换输出条数。

## 验证

```bash
.venv/bin/python -m unittest dataset_process.test_merge_libero -v
```

测试覆盖只失败任务剔除、成功/失败合并、可空字段对齐、局部索引重建、资产路径、
软链接/复制模式、已有输出保护和缺失资产不发布输出。

# RH20T human/robot 标准缓存

`merge_rh20t.py` 将 human 和 robot 合并成与其他数据集一致的单个缓存。
相同 instruction 的轨迹通过 `index_mappings.json` 中的 `task_indices` 分组，
不再为每个任务创建一级缓存目录。不进行逐条配对，不做数量配平或质量过滤。
共 145 个任务：human 14,225 条、robot 15,744 条，合计 29,969 条，全部为 `successful`。

## 生成与位置

```bash
.venv/bin/python dataset_process/merge_rh20t.py
.venv/bin/python -m unittest dataset_process.test_merge_rh20t -v
```

默认输入 `/mnt/dataset/robometer-1m`，默认输出 `/mnt/dataset/robometer-1m/rh20t_all`。
已有输出拒绝覆盖；重建或 dry-run 时通过 `--output-root` 指定尚不存在的目录。
数据本体仅放在上述数据集目录；项目下不保留数据副本或入口软链接。

```text
/mnt/dataset/robometer-1m/rh20t_all/
  processed_dataset/
  frames/
  embeddings/
  dataset_info.json
  index_mappings.json
  trajectory_sources.json
  task_source_indices.json
  manifest.json
  tasks.csv
```

`frames` / `embeddings_path` 以共同数据集根目录 `/mnt/dataset/robometer-1m` 为基准，
例如 `rh20t_all/frames/<id>.npz`，与原加载器一致。
默认 `--asset-mode copy` 将帧和 embedding 复制成实体文件，生成可独立搬迁的数据集。
已有软链接缓存可用 `.venv/bin/python dataset_process/materialize_rh20t.py` 原地实体化；
逐文件比较源内容与复制文件的 SHA-256，通过后替换链接。
两组任务集合不一致、ID 冲突、缺失资产或来源标志异常会报错。

## 加载与按来源抽样

环境变量设置为共同根目录，配置中的数据集名直接使用 `rh20t_all`：

```bash
export ROBOMETER_PROCESSED_DATASETS_PATH=/mnt/dataset/robometer-1m
# data.train_datasets: [rh20t_all]
# data.eval_datasets: [rh20t_all]  # 仅表示加载方式，没有自动划分训练/测试
```

```python
import json
import random
from pathlib import Path
from datasets import Dataset

root = Path('/mnt/dataset/robometer-1m/rh20t_all')
ds = Dataset.load_from_disk(str(root / 'processed_dataset'))
indices = json.loads((root / 'index_mappings.json').read_text())
by_task = json.loads((root / 'task_source_indices.json').read_text())
task = next(iter(by_task))  # 替换成需要的完整 instruction
robot_row = ds[random.choice(by_task[task]['robot'])]
human_row = ds[random.choice(by_task[task]['human'])]
all_task_rows = ds.select(indices['task_indices'][task])
# 全数据集按来源抽样可使用 indices['robot_trajectories'] / ['human_trajectories']。
```

`trajectory_sources.json` 列表与 `processed_dataset` 行顺序一致，每项含
`row_index`（从 0 开始）、`id`、`task`、`source_group`（human 或 robot）、
`source_dataset_key`、`source_row_index`。`task_source_indices.json` 按完整 instruction
提供 human / robot 行号列表，行号同样指向总缓存，不是任务内局部行号。
所有记录保留原 ID、标签、`is_robot`、`data_source` 及原始来源字段。
若下游过滤、打乱或拼接数据，使用记录中的 `source_group` / `is_robot` 重新建索引，
或通过 `id` 对齐来源；原始索引不可直接用于重新排序后的数据。

本项目此前生成的 LIBERO 数据已删除，脚本保留供参考；后续使用同事版本。
数据集本体存放在数据集存储目录，项目下不保留软链接。

搬迁时复制完整 `rh20t_all` 目录并保持目录名，在新机器上将
`ROBOMETER_PROCESSED_DATASETS_PATH` 设置为其父目录。`frames_path` 是原始视频的
溯源字段，加载帧使用相对路径字段 `frames`，embedding 使用 `embeddings_path`。

## OOD 成功轨迹前半段扩增

`augment_ood_half.py` 使用冻结 `ood_web_r6_v1` 中 Astra `success` 的 259 个 ID，
只扩增 `/mnt/dataset/robometer-1m` 内对应的六个子集，排除毛巾和未进入 bench 的轨迹。
默认仅输出计划；首次执行扩增时运行：

```bash
.venv/bin/python -m dataset_process.augment_ood_half
.venv/bin/python -m dataset_process.augment_ood_half --apply
```

新 ID 为 `<parent_id>-half`，保留存储帧 0–15，质量暂定 `suboptimal`，
`partial_success` 保持空值。NPZ 和逐帧 DINOv2 embedding 同步截取前 16 帧，
文本 embedding 保留。新行追加到原行之后，原行和原始资产不变；
更新 Arrow、索引和子集总数，保持原 schema。新行 `frames_path` 为空，
父轨迹原始 MP4 路径保存在 `augmentation_half.json` 中。

每个子集的 `augmentation_half.json` 保存父子 ID、行号、任务 ID、截取范围及哈希。
被替换的元数据和执行日志存放在 `/mnt/dataset/.robometer-ood-half-backups/<run>/`。
全部数据先在该目录构建并逐项验证，再发布；发布失败时恢复原元数据。
重复执行遇到已有 `-half` ID 会拒绝写入，不会重复追加。
此操作不更新网页 Astra 数据、慢盘 OOD 副本或冻结评测清单；新轨迹暂不进入原 r6 计分。

## RoboFAC 导入

`convert_robofac.py` 从官方 QA 提取 instruction 与二元成功判定，不直接采用存在冲突的
仿真 episode JSON `success`。真实视频路径经过校验，历史路径仅在文件名唯一时回退匹配。

固定种子 `20261106`，真机每任务抽 5 成功、15 失败，仅 above；仿真排除 ToolsTask，
按 `domain + canonical family + exact instruction` 分组，仅保留成功数 >2 且失败数 >4
的任务，每任务抽 2 成功、3 失败。最终 50 个任务、340 条轨迹，118 成功、222 失败。
同种子在输入遍历顺序变化时仍选出相同轨迹；UUID 由源视频相对路径稳定生成。

```bash
.venv/bin/python -m dataset_process.convert_robofac
# 先将脚本 MODELS 中固定版本的 DINOv2 与 MiniLM 缓存到 Hugging Face 本地缓存。
HF_HUB_OFFLINE=1 .venv/bin/python -m dataset_process.convert_robofac --apply --device cuda:0
.venv/bin/python -m unittest dataset_process.test_convert_robofac -v
```

目标为 `/mnt/dataset/robometer-1m/RoboFAC`。默认只输出计划，目标已存在时拒绝覆盖。
视频按 `rint(linspace(0,N-1,32))` 取帧，包含首尾，存 RGB uint8 NPZ。
1024×1024 的帧用 BOX 滤波缩至 512×512，其余尺寸沿用源视频尺寸。
头信息与实际解码帧数不符、少于 32 帧或抽取失败均中止，不静默替换抽样结果。
使用现有预处理同款 DINOv2-base / all-MiniLM-L12-v2 生成视频和文本 embeddings，
`lang_vector` 同步保存 MiniLM 文本向量。源视频仍保留在原始下载目录。

除标准 `processed_dataset/`、`frames/`、`embeddings/`、`dataset_info.json` 和
`index_mappings.json` 外，保存 `selection_config.json`、`tasks.json`、
`trajectory_manifest.json`、`source_qa_checksums.json`、`task_id_indices.json` 和校验结果。
轨迹清单按 Arrow 行顺序保存源视频路径、原始 ID、QA 依据、抽帧下标、时间戳和校验和。
`tasks.json` 保留配额不足的任务及其可用数量；ToolsTask 在分组前直接排除。

Arrow 保留原 instruction 于 `task`，额外提供 `task_id`、`domain`、`task_family`。
其中 4 条 instruction 同时出现在真机与仿真，因此有 50 个任务 ID、46 条不同文本。
标准 `index_mappings.json` 延续原加载器按 instruction 建索引的约定；如需严格保持
真机/仿真任务独立，使用 `task_id_indices.json`，不要仅按 `task` 文本分组。
全部资产、索引和来源元数据通过校验后才将临时目录发布为最终目录。

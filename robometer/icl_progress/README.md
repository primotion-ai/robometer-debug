# ICL reference-conditioned progress

Independent ICL training path. It does not instantiate
RBM heads or use preference, success, rewind, or the original progress-label
pipeline. Existing Robometer entrypoints are unchanged.

## Astra training (default for 4B, 27B and 27B LoRA)

The `astra` backend reads completed labels from
`/mnt/dataset/robometer-1m-astralabel` and media from the original NPZ paths.
`configs/base.yaml` explicitly lists all 14 imported datasets in `data.dataset_mix`.
OOD and RoboReward Train are disabled; the other 12 are enabled. An enabled
collection contributes only valid, completed trajectories. An empty collection
contributes no samples. No dataset or website files are modified.

### Fixed membership and status

At startup, global rank zero copies the standalone backup
`<labels_root>/_platform/backups/latest.sqlite3` to a temporary local file and
reads it in immutable/read-only mode. This is a backup snapshot, not a live
website connection. Its timestamp/availability depends on the label producer.
`data.status_backup` can explicitly select a different standalone backup.

Eligibility joins `records`, `groups`, `results`, and `workspace_hidden_groups`.
Require `decision.status=included` and a unique completed result. Exclude hidden
or disabled groups, pending group/trajectory returns, **any** outstanding
`human_review` disposition (including relabel), excluded/unreviewed records,
missing-media/source-changed records, and records without results. A resolved
return is not sufficient by itself: a valid result must still exist. Old labels
left by returned/excluded trajectories are never used. Missing required tables,
ambiguous results, missing media or invalid labels stop preparation with an error.
No website fallback or model annotation call is made.

The run saves `training_manifest.json`: exact trajectory IDs, `(dataset_id,
group_id)` identities, instructions, original NPZ paths, label paths/hashes,
Astra outcomes, fixed train/validation membership, source backup hash and dataset
revisions. Current group IDs, not instruction strings, determine task identity.
All ranks verify the same manifest hash. Every checkpoint includes a copy and
its hash; resume **requires** that copy and never refreshes the dataset pool.

Labels are read/validated at startup and progress arrays cached in memory;
images are loaded only after sampling. The membership manifest does not duplicate
images or full annotation payloads. Training assumes selected source files stay
unchanged, as agreed; resume verifies label hashes. `frame_labels[].progress`
is used, **not** `base_progress` or original dataset quality. Paths under
`/root/nas/dataset` are mapped to `/mnt/dataset` by `data.path_maps`. LIBERO's
per-original-subset paths and RH20T's merged paths use the same loader.

A stable trajectory hash holds out `data.validation_fraction=0.01`. Both ICL and
query must belong to the same split: validation trajectories cannot leak into
training as references or queries. Tasks without a viable success/suboptimal
ICL in that split are reported and cannot produce samples. If validation has no
usable ICL at all, startup fails unless evaluation is explicitly disabled.

### Sampling and supervision

Each candidate ICL comes from an **Astra success or suboptimal** trajectory.
Uniformly sample K in 3..11 (bounded by trajectory length), then K distinct time
indices and sort them. Reject any decreasing selected progress sequence.

Main experiment: `data.plateau_policy=random_keep_one`. Adjacent progress gaps
strictly below `data.plateau_threshold=0.01` form connected plateau runs, measured
in original [0,1] progress. Keep one uniformly random frame from each run.
Exactly 0.01 is not a plateau; chained small gaps belong to one run. Keep two or
more surviving anchors with positive endpoint span. `[.5,.5,1]` may become
`[.5,1]`; `[.500,.508,.516]` collapses to one point and is rejected.
Ablation: `data.plateau_policy=keep`, retaining all sampled nondecreasing anchors.

After removal, let the surviving endpoints be a,b. Query candidates are sampled
uniformly by trajectory, then frame, from **all valid trajectories of the same
task and split**, including failures and the ICL trajectory itself. Query indices
may coincide with reference indices. Each round checks 8 frames without reading
images. Choose uniformly among candidates with progress q in [a,b]. After 5
unsuccessful rounds, discard this ICL and refill.

Each per-GPU batch draws exactly **2B metadata candidates per round**, retaining
successful ICL/query pairs while refilling. An emergency `max_candidate_rounds`
(default 100) raises an error rather than returning a short batch or hanging.
Impossible ICL trajectories are screened using metadata before sampling.
`data.source_balanced=true` samples enabled datasets with usable ICL uniformly,
then ICL trajectories uniformly; false weights datasets by ICL trajectory count.

Normalize both references and query using `(p-a)/(b-a)`. For `[.5,.6,1]` and query
`.9`, the prompt anchors are `[0%,20%,100%]`, query supervision is `.8`, and the
soft classification target is `[0,.25,.75]`. Interpolation uses progress distance,
never time or anchor index. For the keep ablation, mass assigned to a repeated
progress value is shared equally among its anchors. Exact endpoints/anchors are
valid targets. The scorer's scalar anchor feature and validation expected
progress also use these actual normalized anchor values.

Only soft-target cross-entropy is optimized. Padded anchors are masked out.
Current-frame progress, Astra outcome, time indices and source labels never enter
the model prompt. Reference progress is explicitly shown with the existing
reference/query role wording. Legacy callers that omit explicit reference
progress continue to use uniform anchor positions.

Sampling logs include candidate attempts, ICL rejections, query-search failures,
query rounds, successful candidate pairs, and the sum/count of retained spans.
Counters cover all 2B candidates; span statistics cover only the final B samples.

### Configuration and launch

```bash
# Freeze one shared pool for 4B/27B and both ablations; no image/model loading.
.venv/bin/python -m robometer.icl_progress.astra --model 4b \
  --output /tmp/icl_astra_manifest.json

# Existing launchers now default to Astra for these models.
RUN_NAME=icl_astra_4b bash run_scripts/icl/single.sh 4b \
  data.manifest=/tmp/icl_astra_manifest.json
RUN_NAME=icl_astra_27b bash run_scripts/icl/single.sh 27b \
  data.manifest=/tmp/icl_astra_manifest.json

# Keep-plateau ablation, using exactly the same membership manifest.
RUN_NAME=icl_astra_27b_keep bash run_scripts/icl/single.sh 27b \
  data.manifest=/tmp/icl_astra_manifest.json data.plateau_policy=keep

# Exclude another collection when creating a NEW manifest/run.
bash run_scripts/icl/single.sh 4b --dry-run data.dataset_mix.libero_all=false
```

The `/tmp` path above is a single-host example. For multi-node jobs use a shared
persistent manifest path. Omitting `data.manifest` creates a fresh membership
snapshot in the run directory. Different backbone/plateau recipes may reuse one
manifest, but its dataset selection and train/validation split settings must
match. Checkpoint resume additionally requires unchanged model/data configuration.

`data.workers` remains per GPU. `data.max_pixels` controls image sizing;
`data.max_trajectories_per_source` is a deterministic per-dataset/per-split debug
cap and may leave too few validation references. No training is started by the
manifest command. Existing full-size model batch capacities should be rechecked
for this new data distribution.

### Historical temporal backend

`data.backend=temporal` retains successful original-cache sampling, same-trajectory
queries, uniform prompt anchors and temporal interpolation. `data.datasets`,
`exclude_datasets` and `candidate_extra` apply to this legacy backend, not Astra.
397B remains on that historical backend with 2..11 references. Existing checkpoint
inference interfaces and head tensor shapes are unchanged. Switching an old
training checkpoint to Astra is a new experiment, not an exact-state resume.

## Presets

| Model | Parallelism | Precision | Per-GPU batch | LR | Steps | Save |
|---|---|---|---:|---:|---:|---:|
| 4b | DDP | BF16 compute / FP32 training states | 32 | 1e-5 | 15,000 | 3,000 |
| 27b | FSDP FULL_SHARD | BF16 compute / FP32 training states | 16 | 1e-5 | 5,000 | 1,000 |
| 397b | FSDP FULL_SHARD | FP16 parameters, gradients, AdamW moments | 4 | 5e-6 | 2,000 | 1,000 |

Default per-GPU batch sizes follow the Robometer qwen4b/qwen27b/qwen397b
recipes. The 4B peak LR is now 1e-5; 27B/397B LRs are unchanged. Astra 4B was
short-tested at batch 16/GPU on eight B200s; default batch 32 capacity has not
been revalidated for the Astra data distribution. Each ICL sample can
contain up to 12 images, so equal batch counts do not imply equal memory usage.
Accumulation is
1; cosine LR reaches zero at max_steps, with 10% warmup. Vision is frozen. 4B/27B
use non-reentrant Transformers gradient checkpointing; 397B uses FSDP activation
checkpointing on all language/vision blocks and AdamW eps=1e-4. 27B/397B reuse FLA;
397B also reuses the existing eager-expert backward and shared-expert FP16 fixes.
The 397B full training path still requires real multi-node validation.

No extra loss or loss-threshold rejection is used. Nonfinite loss/gradient windows
are rejected on all ranks after backward, without optimizer/scheduler advancement;
only successful updates count toward max_steps. Rejection count is bounded and
logged. This does not guarantee the numerical stability of pure FP16 training.

## Launch

From the repository root, with the existing mounted uv `.venv`:

```bash
# Full single-node training, eight GPUs by default
RUN_NAME=icl_4b_001 bash run_scripts/icl/single.sh 4b
RUN_NAME=icl_27b_001 bash run_scripts/icl/single.sh 27b

# Short debug, W&B/evaluation/checkpoint saving forcibly disabled
RUN_NAME=icl_4b_debug bash run_scripts/icl/debug.sh 4b
RUN_NAME=icl_27b_debug bash run_scripts/icl/debug.sh 27b

# Fast data setup for smoke tests, retaining real cached images
RUN_NAME=icl_4b_small bash run_scripts/icl/debug.sh 4b \
  data.max_trajectories_per_source=100

# Inspect configuration/command without keys, model loading or training
bash run_scripts/icl/single.sh 27b --dry-run
```

Multi-node: platform executes the command once per container/node, with matching
RUN_NAME, MASTER_ADDR and MASTER_PORT. The 27B default is four nodes: NNODES=4,
NPROC_PER_NODE=8, WORLD_SIZE=32, NODE_RANK=0..3. Each GPU uses batch 16 and 10
training workers; global batch is 512 with accumulation=1. The 397B default remains
five nodes: NNODES=5, NPROC_PER_NODE=8, WORLD_SIZE=40, NODE_RANK=0..4.
Explicit platform NNODES overrides the default; configure the actual allocation
consistently. NPROC_PER_NODE=auto is supported.

```bash
RUN_NAME=icl_27b_32gpu_001 bash /mnt/liuzihao/project/robometer/run_scripts/icl/multi.sh 27b
RUN_NAME=icl_397b_40gpu_001 bash /mnt/liuzihao/project/robometer/run_scripts/icl/multi.sh 397b
# Same launcher supports 27b (and 4b DDP) on multiple nodes.
```

All scripts disable HTTP/HTTPS/ALL/W&B proxy environment variables and set
NO_PROXY=*. Formal training uses W&B on global rank 0 only, reading the ignored
.secrets/wandb_api_key or WANDB_API_KEY_FILE. Debug never reads a key. Use
logging.wandb=false in the normal launcher for offline validation runs.

Single-node 397B retains full-parameter training with CPU offload by default,
not a claim that the node has enough memory. CPU offload requires accumulation=1.

## Checkpoints and resume

### 27B full-attention LoRA

The independent `27b_lora` recipe uses batch 16/GPU and workers 10/GPU,
2,500 updates, save/evaluate every 500. Its 250-step linear warmup reaches
LR 1e-5, followed by cosine decay to zero over the remaining 2,250 updates. The default data path now uses the Astra sampling and fixed membership
described above (3–11 sampled references, possibly reduced to two). LoRA uses r=256, alpha=64 (ordinary alpha/r scaling=0.25), dropout=0.05,
bias=none, no quantization. Only the exact language full-attention Q/K/V/O paths
receive adapters: 16 layers, 64 projections, 167,772,160 adapter parameters.
The 2,839,809 ICL head parameters also train; all original backbone parameters
(including linear attention, MLP, embeddings and vision) are frozen. The Q
projection includes this architecture's attention gate output.

Storage remains FP32 with BF16 autocast, FLA/SDPA and non-reentrant gradient
checkpointing. FSDP FULL_SHARD uses PEFT's policy to separately wrap trainable
adapter/head leaves and frozen backbone blocks. The installed optional torchao
version is incompatible with PEFT's quantized dispatcher; this unquantized recipe
explicitly selects PEFT's ordinary Linear implementation without changing the
shared environment. Portable exports should be loaded using the helper below.

```bash
# Single-node 8-GPU debug: SAME batch 16 and workers 10, three updates.
# W&B, evaluation and checkpoint writes are forcibly disabled.
RUN_NAME=icl_27b_lora_debug_001 bash run_scripts/icl/27b_lora_debug.sh

# Full single-node training: four GPUs by default (W&B on global rank 0).
RUN_NAME=icl_27b_lora_single_001 bash run_scripts/icl/27b_lora_single.sh

# Astra 8-GPU training: explicitly override the four-GPU launcher default.
# Batch 16/GPU gives global batch 128; 2,500 updates and checkpoints every 500.
GPUS_PER_NODE=8 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  RUN_NAME=icl_27b_lora_astralabel_001 bash run_scripts/icl/27b_lora_single.sh \
  train.batch_size=16 data.manifest=/absolute/path/to/training_manifest.json

# Platform: once per node, NNODES=2, NPROC_PER_NODE=8, WORLD_SIZE=16,
# NODE_RANK=0..1, common MASTER_ADDR/MASTER_PORT/RUN_NAME. Global batch=256.
RUN_NAME=icl_27b_lora_16gpu_001 bash /mnt/liuzihao/project/robometer/run_scripts/icl/27b_lora_multi.sh
```

The LoRA multi-node default is two nodes; explicit platform topology takes
precedence. The original full-parameter 27B default remains four nodes. These
wrappers also accept `--dry-run` and dotted overrides. Single-node formal training
defaults to four GPUs (global batch 64, workers 10/GPU); explicit GPUS_PER_NODE
overrides this default. Single-node debug remains eight GPUs (global batch 128).
Per-GPU batch, LR, total updates and checkpoint/evaluation intervals are unchanged.
Use a new run name for each fresh experiment.

LoRA checkpoints retain the full sharded Accelerate training state for resume,
including frozen weights; they are NOT adapter-only training checkpoints. Each
also exports a portable `lora_export/` containing `adapter_model.safetensors`,
`adapter_config.json`, `icl_head.safetensors`, and `icl_model_config.yaml`.
Export gathers full model state to rank-0 CPU temporarily, then writes only the
adapter/head tensors. Allow approximately 100 GiB CPU memory for this gathering.
The portable files omit optimizer/RNG/data cursor and require the original base
model for inference. To load them before distributed wrapping:

```python
from omegaconf import OmegaConf
from robometer.icl_progress.model import load_model
from robometer.icl_progress.lora import load_adapter_head

export = '/absolute/path/to/checkpoint-1000/lora_export'
model, processor = load_model(OmegaConf.load(export + '/icl_model_config.yaml'))
load_adapter_head(model, export)
model.eval()
```

Full training resume uses the checkpoint directory (not `lora_export/`):

```bash
RUN_NAME=icl_27b_lora_16gpu_001 bash run_scripts/icl/27b_lora_multi.sh \
  train.resume=/absolute/path/to/logs/icl_27b_lora_16gpu_001/checkpoint-1000
```

Historical LoRA validation before the Astra sampler change: 11 CPU tests passed, including adapter/head export round-trip, frozen
parameter checks, launcher isolation, and a reduced real Qwen3.5 model's backward
through frozen linear-attention layers with gradient checkpointing (CPU reference
kernels). The full 27B architecture was checked on meta tensors for exact target
scope and parameter counts. A two-GPU tiny FSDP run verified nonzero-rank meta
loading, accumulation=2, three updates, evaluation, all three checkpoints and
resume from update 1. Exported adapter/head tensors exactly match the full
checkpoint; resumed losses differ by at most 4.2e-5. A subsequent full-size 27B
LoRA smoke test completed three updates on eight B200 GPUs with batch=2/GPU,
workers=10, FLA and gradient checkpointing. Every rank passed optimizer-state
coverage checks; there were no nonfinite skips or OOMs. Peak PyTorch allocation
was 22.07 GiB/GPU (including loading). GPUs were shared with another job, so the
25.6/24.6/5.6-second update times do not establish dedicated-node throughput.
W&B, evaluation and checkpoint saving were disabled. Batch=16 capacity, full-size
checkpoint saving and physical two-node communication remain unvalidated.
Local evidence (not versioned): `reports/icl_lora_validation_20261021/bs2_8gpu.json`.

### Training state

`checkpoint-N` is an Accelerate training-state checkpoint (including the ICL head,
optimizer, scheduler, RNG and successful-update/data cursor), not an original RBM
checkpoint or a standalone Hugging Face model export. Under FSDP it is sharded.
The checkpoint also contains icl_config.yaml, processor/ and icl_state.json.
A final checkpoint is saved if the last step was not already a scheduled save.
There is no automatic checkpoint deletion.

Resume requires the same model/data config, seed, max_steps, world size, local
batch and accumulation. Use the same overrides that defined the original run:

```bash
RUN_NAME=icl_27b_001 bash run_scripts/icl/single.sh 27b \
  train.resume=/absolute/path/to/logs/icl_27b_001/checkpoint-1000
```

Sampler indices resume directly at the consumed-batch cursor, so prefetched but
unconsumed candidates are not incorrectly skipped. A new experiment needs a new
RUN_NAME; existing output directories are never deleted automatically.

## Validation

Astra update (2026-10-27): 23 ICL tests passed, including synthetic status-backup
filtering, immutable membership/resume, bounded metadata sampling, plateau/tie
handling, progress-based metrics, and the local 4B/27B processors with reduced
real Qwen3-VL/Qwen3.5 forward/backward. Four existing benchmark model-I/O tests
also passed, preserving legacy prompt/input compatibility. Real Astra metadata
was read-only preflighted, with 64-sample batches filled for both splits without
image reads. A two-GPU tiny LoRA FSDP run exercised accumulation=2, evaluation,
checkpoint export and resume: membership stayed byte-identical even after the
synthetic source backup was removed, and the next training loss matched exactly.
These checks do not constitute full-size 4B/27B training or memory-capacity tests.

CPU tests: `.venv/bin/python -m unittest discover -s tests/icl -v`.
All 23 ICL tests were rerun successfully on 2026-10-30.
Training logs, membership manifests, checkpoint outputs and dataset audit reports
are local experiment artifacts; they are not required source files and are not
versioned with this implementation.
Run evidence is stored under logs/icl_validation. Real backbone smoke tests use
short runs, local data, no W&B and no full-model checkpoint writes; the small
FSDP integration harness separately verifies checkpoint/resume and evaluation.

Validated on this eight-B200 node (2026-10-08), using the full eligible data pool:

| Backbone | Batch/GPU | References | Successful updates | Peak allocated/GPU |
|---|---:|---|---:|---|
| 4B | 8 | random 2–11 | 3 + evaluation | 79.5 GiB |
| 27B | 4 | fixed 11 (maximum-context smoke) | 3 + evaluation | 54.6–55.1 GiB |

Canonical logs are `4b_fullpool_smoke_002.log` and
`27b_fullpool_smoke_002.log`. Both verify AdamW moment coverage against every
rank's live trainable parameters. Earlier 27B smoke runs are superseded: they
exposed stale optimizer references after FSDP meta-parameter materialization.
The optimizer is now constructed after model wrapping, with runtime checks.
The last two updates took about 1.4–1.6 seconds (4B) and 2.6–3.1 seconds (27B);
these short runs do not establish sustained throughput or worst-case memory.

Eight CPU tests, all nine launcher dry-runs, and real processor checks for all
three backbones passed. A two-GPU tiny FSDP model with nonzero-rank meta loading
tested accumulation=2, sharded checkpoint saving, evaluation, and resume from
update 1 through update 3. Resumed losses matched within 1e-4, not bitwise.
397B passed local architecture/processor/FLA/wrap-class checks only; its weights,
forward/backward, memory capacity and multi-node training remain unvalidated.

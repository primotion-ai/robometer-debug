# Mechanistic Interpretability for Yuheng ICL Progress VLMs (`mech_interp`)

Standalone mechanistic interpretability toolkit for **Yuheng-4B** (`Qwen3-VL-4B-Instruct` + ICL progress head) and **Yuheng-27B** (`Qwen3.8-27B` hybrid Gated DeltaNet + 16 LoRA full-attention layers + ICL progress head), without modifying frozen `eval_astra_bench` evaluation code.

## Shared Base Checkpoints

- Grounded-SAM2 video segmentation checkpoints are stored in `/mnt_slow/base_model`:
  - `/mnt_slow/base_model/sam2.1-hiera-large` (`facebook/sam2.1-hiera-large` HF + native `.pt` weights)
  - `/mnt_slow/base_model/mm_grounding_dino_large_all`

## Module Structure

### Core Infrastructure
- `data.py`: Loads OOD subset trajectories, human-verified dense semantic progress curves, and Stage-A reference keyframe mappings directly from Progress-Studio archives (`/mnt/dataset/robometer-1m-astralabel`), and parses exact token spans (`ref_prefix_spans`, `ref_vision_spans`, `ref_anchor_positions`, `ref_full_spans`, `query_vision_span`, `query_pos`, `query_all_span`).
- `loader.py`: Custom standalone model loader (`load_mech_model`) and `MechInterpController`:
  - Supports `yuheng_4b`, `temporal_4b`, `base_4b`, `yuheng_27b`, `temporal_27b`, and `base_27b` (`LoRA disabled` via PEFT context manager).
  - Registers a custom `mech_interp` attention interface in HuggingFace `ALL_ATTENTION_FUNCTIONS` (numerically verified against `sdpa` to `< 1e-3`) to capture post-RoPE, post-QKNorm reference attention mass (`Hop 1` & `Hop 2`), semantic 4-region cross-image patch routing, single-backward Writer attributions, and 4D causal knockout masks.
  - Captures residual-stream hidden states across all backbone layers (`input_embed`, `layer_00..L-1`, `final_norm`) and the `256-D` `query_projection` readout bottleneck.

### Batch 1 — Semantic Bracketing Attention (Stages 1 & 2)
- `bracketing_analysis.py` (**Stage 1**): Computes Macro-Balanced Bracketing Attention Mass (`Macro-BAM`), State-Conditioned Dynamic Gain (`Dynamic-BAM`), signed offset decay curves $M(\Delta)$, Pointer-Writer co-localization, and bilinear readout alignment.
- `knockout_analysis.py` (**Stage 2**): Performs causal Reference Attention Knockout (`keep_only_bracket`, `keep_random_2_non_bracket`, `knockout_bracket`, `knockout_all_refs`) and circuit-level `Top-5% Pointer∩Writer` head ablation vs. `Random-5%` head controls.
- `plot_results.py` & `run_batch1.py`: Generates Figures 1–5 (`outputs/figures/fig1..fig5`), summary CSVs, and `REPORT_BATCH1.md`.

### Batch 2 — Object-Centricity & Cross-Embodiment Invariance (Stages 3, 4a & 4b)
- `sam2_segmenter.py`: Grounded-SAM2 video segmentation into 4 disjoint semantic regions (`object`, `container`, `embodiment`, `background`), exact `(8, 10)` Qwen visual patch token area projection, QA contact sheets (`sam2_qa_cucumber.jpg`, `sam2_qa_xarm.jpg`), and smooth background-infilled counterfactual occlusion.
- `region_attention_analysis.py` (**Stage 3**): Computes area-normalized spatial attention enrichment matrices (`Query Region -> Reference Region` in Hop 1, `query_pos -> Reference/Query Region` in Hop 2) across all heads and Batch-1 `Top-5% Pointer∩Writer` circuit heads on both Cross-Embodiment Cucumber (`Human Ref -> Human / YAM Gripper / Wuji Dexterous Hand`) and USC xArm OOD (`27` independent trajectories).
- `counterfactual_occlusion_analysis.py` (**Stage 4a**): Evaluates pixel-space counterfactual interventions (`clean`, `mask_embodiment`, `mask_bg_emb_matched`, `mask_object`, `mask_bg_obj_matched`, `mask_task_fg`) with area-matched background controls and per-1%-area causal sensitivity ratios.
- `probing_analysis.py` (**Stage 4b**): Evaluates layer-by-layer Information Bottleneck linear probes across `67` multi-embodiment trajectories (`8` embodiments, `20+` viewpoints): Leave-One-Embodiment-Out (LOEO) Cross-Embodiment Progress $R^2$, Trajectory-Grouped Embodiment & Within-Robot Viewpoint classification accuracy, intrinsic variance shares ($\eta^2$), and `256-D` Cross-Embodiment Progress Cosine Similarity Matrices.
- `plot_batch2.py` & `run_batch2.py`: Generates Figures 6–10 (`outputs/figures/fig6..fig10`), summary CSVs, `batch2_summary.json`, and `REPORT_BATCH2.md`.

## Quick Start

### Run Batch 1 (Stages 1 & 2) across 4 GPUs
```bash
USE_TF=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/mnt/liuzihao/project/robometer/.venv/bin/python -m mech_interp.run_batch1 \
  --parallel-4gpu \
  --output-dir /mnt/liuzihao/project/robometer/mech_interp/outputs
```

### Run Batch 2 (Stages 3, 4a & 4b) across 4 GPUs
```bash
USE_TF=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/mnt/liuzihao/project/robometer/.venv/bin/python -m mech_interp.run_batch2 \
  --parallel-4gpu \
  --output-dir /mnt/liuzihao/project/robometer/mech_interp/outputs
```

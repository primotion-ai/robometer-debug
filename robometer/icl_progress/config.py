from pathlib import Path

from omegaconf import OmegaConf


def load_config(model, overrides=()):
    root = Path(__file__).parent / 'configs'
    recipes = [root / 'base.yaml']
    if model == '27b_lora':
        recipes.append(root / '27b.yaml')
    recipes.append(root / f'{model}.yaml')
    cfg = OmegaConf.merge(*(OmegaConf.load(path) for path in recipes))
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    cfg.model.name = model
    lora = cfg.model.get('lora')
    if model == '27b_lora' and lora is None:
        raise ValueError('27b_lora requires its LoRA configuration')
    if lora is not None:
        if model != '27b_lora' or not cfg.model.freeze_vision or cfg.model.precision != 'bf16':
            raise ValueError('LoRA is isolated to the 27b_lora BF16 recipe with frozen vision')
        if lora.r < 1 or lora.alpha <= 0 or not 0 <= lora.dropout < 1:
            raise ValueError('Require positive LoRA rank/alpha and dropout in [0,1)')
        if lora.bias != 'none' or list(lora.target_modules) != ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            raise ValueError('ICL LoRA only supports full-attention Q/K/V/O, with bias=none')
    if not 2 <= cfg.data.min_keyframes <= cfg.data.max_keyframes <= 11:
        raise ValueError('Require 2 <= min_keyframes <= max_keyframes <= 11')
    if not 0 < cfg.data.validation_fraction < 1:
        raise ValueError('validation_fraction must be strictly between 0 and 1')
    if cfg.train.batch_size < 1 or cfg.train.gradient_accumulation_steps < 1 or cfg.train.max_steps < 1:
        raise ValueError('Batch size, accumulation and max_steps must be positive')
    if cfg.data.workers < 0 or cfg.data.max_candidate_rounds < 1:
        raise ValueError('workers must be nonnegative and max_candidate_rounds positive')
    if cfg.data.max_trajectories_per_source is not None and cfg.data.max_trajectories_per_source < 1:
        raise ValueError('max_trajectories_per_source must be positive or null')
    if cfg.train.eval_steps < 0 or cfg.train.save_steps < 0 or cfg.train.eval_batches < 1:
        raise ValueError('eval/save_steps must be nonnegative and eval_batches positive')
    if not 0 <= cfg.train.warmup_ratio <= 1 or cfg.train.learning_rate <= 0:
        raise ValueError('Require warmup_ratio in [0,1] and positive learning_rate')
    if cfg.data.backend not in ('astra', 'temporal'):
        raise ValueError('data.backend must be astra or temporal')
    if cfg.data.backend == 'astra':
        if cfg.data.min_keyframes < 3:
            raise ValueError('Astra samples at least 3 frames before plateau removal')
        if cfg.data.plateau_policy not in ('random_keep_one', 'keep') or not 0 < cfg.data.plateau_threshold <= 1:
            raise ValueError('Invalid Astra plateau policy/threshold')
        if cfg.data.current_candidates_per_round < 1 or cfg.data.current_max_rounds < 1:
            raise ValueError('Current-frame candidates and rounds must be positive')
        if not cfg.data.dataset_mix or not any(cfg.data.dataset_mix.values()):
            raise ValueError('Enable at least one Astra dataset')
        if any(type(v) is not bool for v in cfg.data.dataset_mix.values()):
            raise ValueError('dataset_mix values must be explicit booleans')
        if cfg.data.exclude_datasets:
            raise ValueError('Use dataset_mix switches for Astra, not exclude_datasets')
    if cfg.data.backend == 'temporal' and cfg.data.candidate_extra != 1:
        raise ValueError('Each batch must start with B+1 candidates')
    if cfg.model.precision not in ('bf16', 'pure_fp16'):
        raise ValueError('precision must be bf16 or pure_fp16')
    if cfg.model.precision == 'pure_fp16' and model != '397b':
        raise ValueError('pure_fp16 is isolated to 397b')
    if cfg.model.precision == 'pure_fp16' and not cfg.model.gradient_checkpointing:
        raise ValueError('397b pure FP16 requires full FSDP activation checkpointing')
    return cfg

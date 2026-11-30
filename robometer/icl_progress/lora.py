"""Full-attention-only Q/K/V/O adapters and portable ICL adapter/head exports."""
from copy import deepcopy
from pathlib import Path

from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from torch import nn

HEADS = (
    'anchor_projection.',
    'query_projection.',
    'query_vis_projection.',
    'scorer.',
    'memory_query_projection.',
    'memory_slot_projection.',
    'memory_op_head.',
    'memory_drop_scorer.',
)
PROJECTIONS = ('q_proj', 'k_proj', 'v_proj', 'o_proj')


def _language_layers_prefix(backbone):
    if hasattr(backbone, 'model') and hasattr(backbone.model, 'language_model'):
        return 'model.language_model.layers'
    return 'language_model.layers'


def full_attention_targets(backbone):
    """Explicit paths prevent matching MLP, vision or linear-attention modules."""
    types = backbone.config.text_config.layer_types
    prefix = _language_layers_prefix(backbone)
    layers = backbone.get_submodule(prefix)
    if len(types) != len(layers):
        raise ValueError('Layer configuration does not match backbone')
    targets = []
    for index, kind in enumerate(types):
        if kind != 'full_attention':
            continue
        for projection in PROJECTIONS:
            name = f'{prefix}.{index}.self_attn.{projection}'
            if not isinstance(backbone.get_submodule(name), nn.Linear):
                raise TypeError(f'Expected full-attention Linear projection: {name}')
            targets.append(name)
    if not targets:
        raise ValueError('No full-attention Q/K/V/O projections found')
    return targets


def attach_lora(backbone, cfg):
    from peft.tuners.lora.layer import Linear as LoRALinear
    targets = full_attention_targets(backbone)
    backbone.requires_grad_(False)
    config = LoraConfig(r=int(cfg.r), lora_alpha=int(cfg.alpha), lora_dropout=float(cfg.dropout),
                        target_modules=targets, bias='none', use_rslora=False, use_dora=False,
                        init_lora_weights=True)
    # These verified nn.Linear targets are not quantized. Select PEFT's standard
    # implementation directly: the installed optional torchao 0.13 package is
    # older than PEFT's quantized dispatcher supports. No global monkey-patch.
    config._register_custom_module({nn.Linear: LoRALinear})
    adapted = get_peft_model(backbone, config)
    # PEFT may shorten a long target list to suffixes during injection. Keep the
    # explicit paths for auditing and for loading exports into the same scope.
    adapted.peft_config['default'].target_modules = set(targets)
    return adapted


def audit_lora(model):
    config = model.backbone.peft_config['default']
    expected = {f'backbone.base_model.model.{path}.lora_{side}.default.weight'
                for path in config.target_modules for side in ('A', 'B')}
    actual = {name for name, param in model.named_parameters()
              if param.requires_grad and name.startswith('backbone.')}
    if actual != expected:
        raise RuntimeError(f'Unexpected LoRA trainable scope: missing={expected-actual}, extra={actual-expected}')
    for name, param in model.named_parameters():
        if not name.startswith('backbone.') and (not name.startswith(HEADS) or not param.requires_grad):
            raise RuntimeError(f'ICL head must be fully trainable: {name}')
    adapters = sum(p.numel() for n, p in model.named_parameters() if n in expected)
    heads = sum(p.numel() for n, p in model.named_parameters() if n.startswith(HEADS))
    return dict(rank=config.r, alpha=config.lora_alpha, dropout=config.lora_dropout,
                full_attention_layers=len(config.target_modules) // 4,
                adapted_projections=len(config.target_modules), adapter_parameters=adapters,
                head_parameters=heads, trainable_parameters=adapters + heads,
                target_modules=sorted(config.target_modules))


def write_lora_export(model, full_state, directory, model_cfg):
    """Rank-0 only. full_state has canonical unwrapped keys, including under FSDP."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = model.backbone.peft_config['default']
    adapter_state = {}
    # PEFT's installed exporter matches named_modules against state keys; nested
    # FSDP wrappers make those names differ. Our fixed A/B-only recipe can use
    # canonical FULL_STATE_DICT keys directly and remove the adapter name, exactly
    # as PEFT's portable format requires. Validate every expected matrix.
    for target in config.target_modules:
        for side in ('A', 'B'):
            source = f'backbone.base_model.model.{target}.lora_{side}.default.weight'
            value = full_state[source]
            if value.ndim != 2 or value.shape[0 if side == 'A' else 1] != config.r:
                raise RuntimeError(f'Adapter tensor was not fully gathered: {source}: {value.shape}')
            adapter_state[source.removeprefix('backbone.').replace('.default.', '.')] = value
    heads = {key: value for key, value in full_state.items() if key.startswith(HEADS)}
    names = [key.replace('_fsdp_wrapped_module.', '').replace('_checkpoint_wrapped_module.', '')
             for key, _ in model.named_parameters()]
    expected_heads = {key for key in names if key.startswith(HEADS)}
    if not adapter_state or not heads:
        raise RuntimeError(f'Adapter export must contain both LoRA weights and ICL head; '
                           f'adapters={len(adapter_state)}, heads={len(heads)}, '
                           f'state_keys={list(full_state)[:12]}')
    if set(heads) != expected_heads:
        raise RuntimeError(f'Incomplete ICL head export: missing={expected_heads - set(heads)}')
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in adapter_state.items()},
              str(directory / 'adapter_model.safetensors'))
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in heads.items()},
              str(directory / 'icl_head.safetensors'))
    config = deepcopy(model.backbone.peft_config['default'])
    config.inference_mode = True
    config.base_model_name_or_path = model_cfg.path
    config.save_pretrained(directory)
    OmegaConf.save(model_cfg, directory / 'icl_model_config.yaml')


def load_adapter_head(model, directory):
    """Load an export into an unwrapped model built with the same LoRA recipe.

    This is for inference or a fresh fine-tune, not optimizer/cursor resume.
    Call before FSDP preparation. Full training resume uses train.resume.
    """
    directory = Path(directory)
    saved = LoraConfig.from_pretrained(str(directory))
    current = model.backbone.peft_config['default']
    for key in ('r', 'lora_alpha', 'lora_dropout', 'target_modules', 'bias', 'use_rslora', 'use_dora'):
        if getattr(saved, key) != getattr(current, key):
            raise ValueError(f'Export LoRA configuration mismatch: {key}')
    adapter = load_file(str(directory / 'adapter_model.safetensors'))
    expected = get_peft_model_state_dict(model.backbone, save_embedding_layers=False)
    if adapter.keys() != expected.keys() or any(adapter[k].shape != expected[k].shape for k in expected):
        raise ValueError('Adapter keys/shapes do not match model')
    heads = load_file(str(directory / 'icl_head.safetensors'))
    expected_heads = {name: p for name, p in model.named_parameters() if name.startswith(HEADS)}
    if heads.keys() != expected_heads.keys() or any(heads[k].shape != expected_heads[k].shape for k in heads):
        raise ValueError('Head keys/shapes do not match model')
    set_peft_model_state_dict(model.backbone, adapter)
    result = model.load_state_dict(heads, strict=False)
    if result.unexpected_keys:
        raise ValueError(f'Unexpected head keys: {result.unexpected_keys}')

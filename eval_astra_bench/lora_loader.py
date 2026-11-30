"""Load the training recipe's frozen base plus portable LoRA and ICL heads."""
import json
from pathlib import Path


def load_icl_lora(checkpoint, *, device_map='single', base_model=None, max_gpu_weight_gib=32):
    import torch
    from omegaconf import OmegaConf
    from transformers import AutoProcessor
    from safetensors.torch import load_file
    from peft import get_peft_model_state_dict
    from robometer.icl_progress.model import load_model
    from robometer.icl_progress.lora import load_adapter_head, HEADS

    checkpoint = Path(checkpoint).resolve()
    cfg = OmegaConf.load(checkpoint/'icl_config.yaml')
    state = json.loads((checkpoint/'icl_state.json').read_text())
    if cfg.model.name != '27b_lora' or state['model'] != cfg.model.name or cfg.model.precision != 'bf16':
        raise ValueError('Expected matching BF16 ICL 27B LoRA training configuration')
    if device_map not in ('single', 'auto'):
        raise ValueError('device_map must be single or auto')
    if not torch.cuda.is_available():
        raise RuntimeError('ICL LoRA inference requires CUDA')
    export = checkpoint/'lora_export'
    saved_cfg = OmegaConf.load(export/'icl_model_config.yaml')
    if OmegaConf.to_container(saved_cfg) != OmegaConf.to_container(cfg.model):
        raise ValueError('Portable export model configuration differs from checkpoint')
    if base_model:
        cfg.model.path = str(base_model)
    cfg.model.gradient_checkpointing = False
    if cfg.model.attention == 'flash_attention_4':
        from transformers.utils import is_flash_attn_4_available

        if not is_flash_attn_4_available():
            cfg.model.attention = 'sdpa'
    # Exact training backbone construction, key mapping, FP32 parameters and FLA.
    print(f'Loading frozen base {cfg.model.path} plus {export}', flush=True)
    # Legacy ICL exports predate the CausalLM backbone and CoT/memory heads.
    model, _ = load_model(cfg.model, enable_cot_heads=False)
    load_adapter_head(model, export)
    # Check every exported adapter/head tensor, not only PEFT's partial-load return.
    actual_adapter = get_peft_model_state_dict(model.backbone, save_embedding_layers=False)
    actual_heads = {k:v for k,v in model.state_dict().items() if k.startswith(HEADS)}
    counts = {}
    for filename, actual in [('adapter_model.safetensors',actual_adapter),('icl_head.safetensors',actual_heads)]:
        expected = load_file(str(export/filename))
        if set(expected) != set(actual):
            raise ValueError(f'Export keys differ after loading: {filename}')
        for key,tensor in expected.items():
            if tensor.dtype != torch.float32 or actual[key].dtype != tensor.dtype or not torch.equal(tensor,actual[key].cpu()):
                raise ValueError(f'Export tensor mismatch after loading: {key}')
        counts[filename] = len(expected)
    del actual_adapter, actual_heads, expected
    if any(t.is_meta for t in list(model.parameters())+list(model.buffers())):
        raise ValueError('Unmaterialized LoRA model tensors')
    size = sum(p.numel()*p.element_size() for p in model.parameters())
    model.eval().requires_grad_(False)
    placement = {'': 0}
    if device_map == 'single':
        if size > torch.cuda.mem_get_info(0)[0]-8*2**30:
            raise RuntimeError('Insufficient GPU memory for FP32 base plus activation reserve')
        model.to('cuda:0')
    else:
        from accelerate import infer_auto_device_map, dispatch_model
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
        if max_gpu_weight_gib <= 0:
            raise ValueError('max_gpu_weight_gib must be positive')
        # Budget for FP32 parameters plus BF16 autocast copies and activations.
        memory = {i: int(min(max_gpu_weight_gib*2**30,
                            max(0, torch.cuda.mem_get_info(i)[0]-12*2**30)/1.6))
                  for i in range(torch.cuda.device_count())}
        memory['cpu'] = 0
        placement = infer_auto_device_map(model, max_memory=memory, dtype=torch.float32,
            no_split_module_classes=['Qwen3_5DecoderLayer', 'Qwen3_5VisionModel'])
        if any(str(v) in ('cpu', 'disk') for v in placement.values()):
            raise RuntimeError('Insufficient GPU memory within the requested weight budgets')
        if '' not in placement:
            for head in ('anchor_projection', 'query_projection', 'scorer'):
                for key in list(placement):
                    if key == head or key.startswith(head+'.'):
                        del placement[key]
                placement[head] = 0
        print(f'GPU weight budgets (bytes): {memory}; placement: {placement}', flush=True)
        model = dispatch_model(model, device_map=placement, main_device=torch.device('cuda:0'))
        # The ICL head indexes the returned hidden states using GPU-0 positions.
        add_hook_to_module(model.backbone, AlignDevicesHook(execution_device='cuda:0', io_same_device=True), append=True)
    processor = AutoProcessor.from_pretrained(checkpoint/'processor',local_files_only=True)
    report = dict(checkpoint=str(checkpoint),model=cfg.model.name,format='frozen_base_plus_lora_export_and_icl_head',
                  base_model=str(Path(cfg.model.path).resolve()),parameter_dtype='torch.float32',
                  compute_autocast='bfloat16',training_state=state,lora_audit=model.lora_audit,
                  export_tensors_verified_exactly=counts,missing_keys=[],unexpected_keys=[],
                  device_map=placement,input_policy='fixed_reference_images_plus_independent_query',
                  max_gpu_weight_gib=max_gpu_weight_gib if device_map=='auto' else None)
    print(f'Loaded and verified LoRA/head: {counts}; weights={size/2**30:.2f} GiB',flush=True)
    return model,processor,cfg,report

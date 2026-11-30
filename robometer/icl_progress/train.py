"""Standalone Accelerate training: multi-task CoT + progress + memory pool with SwanLab."""
import argparse
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration, DistributedDataParallelKwargs, InitProcessGroupKwargs, broadcast_object_list, gather_object, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from scripts.launch_b200 import disable_network_proxies
from .config import SUPPORTED_MODELS, load_config
from .data import TrajectoryStore, ICLBatchDataset
from .collator import ICLCollator, SAMPLING_STAT_KEYS
from .model import load_model


@dataclass
class Cursor:
    updates: int = 0
    consumed_batches: int = 0
    skipped_updates: int = 0

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, values):
        for key, value in values.items():
            setattr(self, key, value)


def _swanlab_scalars(values):
    scalars = {}
    for key, value in values.items():
        if key in ('phase', 'step'):
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            scalars[key] = float(value)
        elif key == 'peak_allocated_gib_by_rank' and isinstance(value, (list, tuple)) and value:
            scalars['system/peak_gib_max'] = float(max(value))
            for idx, gib in enumerate(value):
                scalars[f'system/peak_gib_rank{idx}'] = float(gib)
    return scalars


def log_event(accelerator, output, values, step=None, swan_run=None):
    if not accelerator.is_main_process:
        return
    print('[ICL] ' + json.dumps(values, ensure_ascii=False), flush=True)
    with (output / 'metrics.jsonl').open('a') as stream:
        stream.write(json.dumps(values, ensure_ascii=False) + '\n')
    if step is not None and swan_run is not None:
        scalars = _swanlab_scalars(values)
        if scalars:
            swan_run.log(scalars, step=step)


@torch.no_grad()
def evaluate(model, loader, accelerator):
    model.eval()
    # [0:loss, 1:mae, 2:adj_hits, 3:n_queries, 4:loss_prog, 5:loss_lm, 6:loss_mem_op,
    #  7:mem_op_hits, 8:loss_mem_drop_sum, 9:drop_active_batches, 10:drop_tp, 11:drop_fp,
    #  12:drop_fn, 13:drop_correct_slots, 14:drop_total_slots, 15:has_cot_count]
    totals = torch.zeros(16, dtype=torch.float64, device=accelerator.device)
    for batch in loader:
        out = model(**batch)
        probs = out['logits'].float().softmax(-1)
        k = batch['anchor_mask'].sum(-1)
        anchors = batch.get('anchor_progress')
        if anchors is None:
            anchors = torch.arange(probs.shape[1], device=probs.device)[None, :] / (k[:, None] - 1)
        predicted = (probs * anchors).sum(-1)
        target = (batch['labels'] * anchors).sum(-1)
        hits = batch['labels'].gather(1, probs.argmax(-1, keepdim=True)).squeeze(-1) > 0
        n = float(len(probs))

        totals[0] += out['loss'].float().double() * n
        totals[1] += (predicted - target).abs().sum().double()
        totals[2] += hits.float().sum().double()
        totals[3] += n
        totals[4] += out.get('loss_prog', out['loss']).float().double() * n

        if 'loss_lm' in out:
            totals[5] += out['loss_lm'].float().double() * n
            totals[15] += n
        if 'loss_mem_op' in out and 'memory_op_logits' in out and 'memory_op_labels' in batch:
            totals[6] += out['loss_mem_op'].float().double() * n
            op_pred = out['memory_op_logits'].argmax(-1)
            totals[7] += (op_pred == batch['memory_op_labels']).float().sum().double()
        if 'loss_mem_drop' in out and 'memory_drop_logits' in out and 'memory_drop_valid' in batch:
            slot_mask = batch['memory_mask'] & batch['memory_drop_valid'][:, None]
            active_slots = slot_mask.sum().double()
            if active_slots > 0:
                totals[8] += out['loss_mem_drop'].float().double() * active_slots
                totals[9] += active_slots
                pred_drop = (out['memory_drop_logits'].float().sigmoid() >= 0.5) & slot_mask
                true_drop = (batch['memory_drop_targets'] >= 0.5) & slot_mask
                totals[10] += (pred_drop & true_drop).sum().double()
                totals[11] += (pred_drop & (~true_drop) & slot_mask).sum().double()
                totals[12] += ((~pred_drop) & true_drop & slot_mask).sum().double()
                totals[13] += ((pred_drop == true_drop) & slot_mask).sum().double()
                totals[14] += active_slots

    totals = accelerator.reduce(totals, reduction='sum').cpu().tolist()
    model.train()
    n_tot = max(totals[3], 1.0)
    metrics = {
        'eval/loss': totals[0] / n_tot,
        'eval/loss_prog': totals[4] / n_tot,
        'eval/progress_mae': totals[1] / n_tot,
        'eval/adjacent_anchor_accuracy': totals[2] / n_tot,
        'eval/queries': int(totals[3]),
    }
    if totals[15] > 0:
        cot_n = totals[15]
        metrics['eval/loss_lm'] = totals[5] / cot_n
        metrics['eval/loss_mem_op'] = totals[6] / cot_n
        metrics['eval/mem_op_accuracy'] = totals[7] / cot_n
    if totals[9] > 0:
        metrics['eval/loss_mem_drop'] = totals[8] / totals[9]
        tp, fp, fn = totals[10], totals[11], totals[12]
        metrics['eval/mem_drop_slot_accuracy'] = totals[13] / max(totals[14], 1.0)
        denom_f1 = 2.0 * tp + fp + fn
        metrics['eval/mem_drop_f1'] = (2.0 * tp / denom_f1) if denom_f1 > 0 else 0.0
    return metrics


def audit_fp16(model, optimizer, accelerator):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
    for name, p in model.named_parameters():
        if p.is_floating_point() and p.dtype != torch.float16:
            raise RuntimeError(f'397b parameter is not FP16: {name}: {p.dtype}')
    if accelerator.scaler is not None or accelerator.mixed_precision != 'no':
        raise RuntimeError('397b must not use AMP GradScaler or FP32 master parameters')
    blocks = {id(m) for m in model.modules() if type(m).__name__ in
              {'Qwen3_5MoeDecoderLayer', 'Qwen3_5MoeVisionBlock'}}
    wrapped = {id(m._checkpoint_wrapped_module) for m in model.modules() if isinstance(m, CheckpointWrapper)}
    if not blocks or not blocks.issubset(wrapped):
        raise RuntimeError('397b requires activation checkpoints on every language and vision block')
    for state in optimizer.state.values():
        for key in ('exp_avg', 'exp_avg_sq'):
            if key in state and state[key].dtype != torch.float16:
                raise RuntimeError(f'397b optimizer {key} is not FP16')
    return len(blocks)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--model', choices=list(SUPPORTED_MODELS), required=True)
    args, overrides = parser.parse_known_args()
    if any('=' not in s for s in overrides):
        parser.error('Overrides must be dotted key=value')
    disable_network_proxies(os.environ)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    cfg = load_config(args.model, overrides)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    torch.set_num_interop_threads(2)
    pure = cfg.model.precision == 'pure_fp16'
    cot_cfg = cfg.data.get('cot')
    cot_enabled = bool(cfg.data.backend == 'astra' and cot_cfg and cot_cfg.enabled)

    # FSDP's plugin captures current_device in its meta materialization closure
    # before Accelerator finishes distributed state initialization.
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))
    accelerator = Accelerator(
        mixed_precision='no' if pure else 'bf16',
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        dataloader_config=DataLoaderConfiguration(split_batches=False, dispatch_batches=False),
        log_with=None,
        step_scheduler_with_optimizer=False,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False),
                         InitProcessGroupKwargs(timeout=timedelta(minutes=30))],
    )
    if pure and not (accelerator.state.fsdp_plugin and accelerator.state.fsdp_plugin.activation_checkpointing):
        raise ValueError('397b requires the ICL multi/single launcher with FSDP activation checkpointing')
    set_seed(cfg.train.seed)
    output = Path(cfg.train.output_dir)
    if output.exists() and any(output.iterdir()) and not cfg.train.resume:
        raise ValueError(f'Output directory already exists: {output}; choose a new RUN_NAME or resume')
    accelerator.wait_for_everyone()
    output.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        OmegaConf.save(cfg, output / ('resume_config.yaml' if cfg.train.resume else 'config.yaml'))

    swan_run = None
    if accelerator.is_main_process and cfg.logging.swanlab:
        import swanlab
        swan_run = swanlab.init(
            project=cfg.logging.project,
            name=output.name,
            config=OmegaConf.to_container(cfg, resolve=True),
            log_dir=str(output / 'swanlog'),
            mode='online',
            on_online_error='offline',
        )

    log_event(accelerator, output, {'phase': 'data_loading', 'model': args.model, 'cot_enabled': cot_enabled},
              swan_run=swan_run)
    if cfg.data.backend == 'astra':
        from .astra import AstraTrajectoryStore, prepare_manifest
        status = [None]
        if accelerator.is_main_process:
            try:
                prepare_manifest(cfg.data, output, cfg.train.resume)
            except Exception as exc:
                status[0] = f'{type(exc).__name__}: {exc}'
        broadcast_object_list(status)
        if status[0]:
            raise ValueError('Astra data preparation failed: ' + status[0])
        error = None
        try:
            store = AstraTrajectoryStore(cfg.data, output / 'training_manifest.json')
        except Exception as exc:
            error = f'rank {accelerator.process_index}: {type(exc).__name__}: {exc}'
        errors = [e for e in gather_object([error]) if e]
        if errors:
            raise ValueError('Astra manifest validation failed: ' + '; '.join(errors))
        identities = gather_object([store.manifest_sha256])
        if len(set(identities)) != 1:
            raise ValueError('All ranks must read the same training membership manifest')
    else:
        store = TrajectoryStore(cfg.data)
    # Reject an unusable validation pool before allocating the backbone.
    if cfg.train.eval_steps > 0 and not store.indices['validation']:
        raise ValueError('No eligible validation ICL; increase validation_fraction or set eval_steps=0')
    if accelerator.is_main_process:
        store.save_summary(output / 'data_summary.json')
    log_event(accelerator, output, {
        'phase': 'data_ready',
        'train_sources': len(store.indices['train']),
        'train_trajectories': sum(len(v) for v in store.indices['train'].values()),
        'validation_trajectories': sum(len(v) for v in store.indices['validation'].values()),
        'instruction_banks': len(getattr(store, 'instruction_banks', {})),
        'sampling': dict(getattr(store, 'sampling_summary', {})),
    }, swan_run=swan_run)

    model, processor = load_model(cfg.model, enable_cot_heads=cot_enabled)
    if hasattr(model, 'lora_audit'):
        log_event(accelerator, output, {'phase': 'lora_audit', **model.lora_audit}, swan_run=swan_run)
        if accelerator.state.fsdp_plugin is not None:
            from peft.utils.other import fsdp_auto_wrap_policy
            # Separate trainable adapter/head leaves from frozen backbone weights.
            accelerator.state.fsdp_plugin.auto_wrap_policy = fsdp_auto_wrap_policy(model)
    log_event(accelerator, output, {
        'phase': 'model_loaded',
        'parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'precision': cfg.model.precision,
        'freeze_vision': cfg.model.freeze_vision,
    }, swan_run=swan_run)
    # Meta materialization on nonzero FSDP ranks replaces Parameter objects.
    # Build AdamW only AFTER wrapping so every rank optimizes live parameters.
    model = accelerator.prepare_model(model)
    epsilon = 1e-4 if pure else 1e-8
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
        eps=epsilon,
        foreach=False if pure else None,
        fused=False,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        math.ceil(cfg.train.max_steps * cfg.train.warmup_ratio),
        cfg.train.max_steps,
    )
    optimizer, scheduler = accelerator.prepare(optimizer, scheduler)
    live = {id(p) for p in model.parameters() if p.requires_grad}
    bound = {id(p) for group in optimizer.param_groups for p in group['params']}
    if live != bound or any(p.is_meta for group in optimizer.param_groups for p in group['params']):
        raise RuntimeError('Optimizer parameters must exactly match live, materialized trainable parameters')

    cursor = Cursor()
    accelerator.register_for_checkpointing(cursor)
    if cfg.train.resume:
        checkpoint = Path(cfg.train.resume)
        meta = json.loads((checkpoint / 'icl_state.json').read_text())
        for name, expected in [('world_size', accelerator.num_processes), ('batch_size', cfg.train.batch_size),
                               ('accumulation', cfg.train.gradient_accumulation_steps)]:
            if meta[name] != expected:
                raise ValueError(f'Resume requires unchanged {name}')
        if meta['model'] != args.model:
            raise ValueError('Cannot resume a different backbone')
        saved = OmegaConf.load(checkpoint / 'icl_config.yaml')
        for section in ('model', 'data'):
            if OmegaConf.to_container(saved[section]) != OmegaConf.to_container(cfg[section]):
                raise ValueError(f'Resume requires unchanged {section} configuration')
        if saved.train.seed != cfg.train.seed or saved.train.max_steps != cfg.train.max_steps:
            raise ValueError('Resume requires unchanged seed/max_steps to preserve sampling and LR schedule')
        accelerator.load_state(str(checkpoint))
    if pure:
        count = audit_fp16(model, optimizer, accelerator)
        log_event(accelerator, output, {'phase': 'precision_audit', 'checkpointed_blocks': count, 'dtype': 'float16'},
                  swan_run=swan_run)
    if cursor.updates >= cfg.train.max_steps:
        log_event(accelerator, output, {'phase': 'already_complete', **cursor.state_dict()}, swan_run=swan_run)
        if swan_run is not None:
            swan_run.finish()
        accelerator.end_training()
        return

    max_memory = int(cot_cfg.max_memory) if cot_cfg is not None else 4
    collator = ICLCollator(processor, cfg.data.root, cfg.data.max_keyframes, cfg.data.max_pixels,
                           max_memory=max_memory, cot_enabled=cot_enabled)
    world = accelerator.num_processes
    length = (cfg.train.max_steps * cfg.train.gradient_accumulation_steps + cfg.train.max_skipped_updates *
              cfg.train.gradient_accumulation_steps + 1) * world
    train_data = ICLBatchDataset(store, cfg.data, cfg.train.batch_size, length, cfg.train.seed,
                                 offset=cursor.consumed_batches * world)
    options = dict(batch_size=1, collate_fn=collator, num_workers=cfg.data.workers,
                   pin_memory=True, persistent_workers=cfg.data.workers > 0)
    loader = accelerator.prepare(DataLoader(train_data, shuffle=False, **options))
    eval_loader = None
    if cfg.train.eval_steps > 0:
        eval_data = ICLBatchDataset(store, cfg.data, cfg.train.batch_size, cfg.train.eval_batches * world,
                                    cfg.train.seed + 100000, split='validation')
        eval_loader = accelerator.prepare(DataLoader(eval_data, shuffle=False, **options))
    if accelerator.is_main_process:
        processor.save_pretrained(output / 'processor')
    log_event(accelerator, output, {
        'phase': 'training',
        'world_size': world,
        'batch_per_gpu': cfg.train.batch_size,
        'gradient_accumulation_steps': cfg.train.gradient_accumulation_steps,
        'global_batch': world * cfg.train.batch_size * cfg.train.gradient_accumulation_steps,
        'max_keyframes': cfg.data.max_keyframes,
        'loss': 'multitask_cot_progress_memory' if cot_enabled else 'anchor_soft_cross_entropy',
    }, swan_run=swan_run)

    def save():
        path = output / f'checkpoint-{cursor.updates}'
        accelerator.wait_for_everyone()
        accelerator.save_state(str(path))
        if cfg.model.get('lora') is not None:
            from .lora import write_lora_export
            # Collective on all ranks; full weights are offloaded to rank-0 CPU.
            # Export only adapters + head, while save_state retains exact resume state.
            state = accelerator.get_state_dict(model)
            if accelerator.is_main_process:
                write_lora_export(accelerator.unwrap_model(model), state, path / 'lora_export', cfg.model)
            del state
        if accelerator.is_main_process:
            if cfg.data.backend == 'astra':
                shutil.copyfile(output / 'training_manifest.json', path / 'training_manifest.json')
            OmegaConf.save(cfg, path / 'icl_config.yaml')
            processor.save_pretrained(path / 'processor')
            (path / 'icl_state.json').write_text(json.dumps({**cursor.state_dict(), 'world_size': world,
                'batch_size': cfg.train.batch_size, 'accumulation': cfg.train.gradient_accumulation_steps,
                'model': args.model, 'manifest_sha256': getattr(store, 'manifest_sha256', None)}, indent=2))
        accelerator.wait_for_everyone()
        log_event(accelerator, output, {'phase': 'checkpoint', 'step': cursor.updates, 'path': str(path)},
                  swan_run=swan_run)

    optimizer.zero_grad(set_to_none=True)
    model.train()
    # [0:total, 1:prog, 2:lm, 3:mem_op, 4:mem_drop_weighted_sum, 5:drop_active_slots,
    #  6:mem_op_hits, 7:thinking_count, 8:sample_count]
    metrics_acc = torch.zeros(9, dtype=torch.float64, device=accelerator.device)
    bad_window = torch.zeros((), dtype=torch.int32, device=accelerator.device)
    sampling_totals = torch.zeros(len(SAMPLING_STAT_KEYS), dtype=torch.float64, device=accelerator.device)
    step_start = time.monotonic()
    last_saved = -1

    for batch in loader:
        if cursor.updates >= cfg.train.max_steps:
            break
        if 'sampling_stats' in batch:
            sampling_totals += batch['sampling_stats'].sum(0)
        with accelerator.accumulate(model):
            outputs = model(**batch)
            loss = outputs['loss']
            metrics_acc[0] += loss.detach().float().double()
            metrics_acc[1] += outputs.get('loss_prog', loss).detach().float().double()
            if 'loss_lm' in outputs:
                metrics_acc[2] += outputs['loss_lm'].detach().float().double()
            if 'loss_mem_op' in outputs:
                metrics_acc[3] += outputs['loss_mem_op'].detach().float().double()
            if 'loss_mem_drop' in outputs and 'drop_active_slots' in outputs:
                active = outputs['drop_active_slots'].detach().double()
                metrics_acc[4] += outputs['loss_mem_drop'].detach().float().double() * active
                metrics_acc[5] += active
            if 'memory_op_logits' in outputs and 'memory_op_labels' in batch:
                op_hits = (outputs['memory_op_logits'].detach().argmax(-1) == batch['memory_op_labels']).float().sum().double()
                metrics_acc[6] += op_hits
            if 'thinking_mask' in batch:
                metrics_acc[7] += batch['thinking_mask'].float().sum().double()
            metrics_acc[8] += float(batch['labels'].shape[0])

            bad_window |= (~torch.isfinite(loss.detach())).int()
            accelerator.backward(loss)
            cursor.consumed_batches += 1
            if not accelerator.sync_gradients:
                continue
            norm = accelerator.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
            bad_window |= (~torch.isfinite(norm)).int()
            bad = accelerator.reduce(bad_window, reduction='sum').item() > 0
            if bad:
                cursor.skipped_updates += 1
                log_event(accelerator, output, {'phase': 'skipped_nonfinite', **cursor.state_dict()}, swan_run=swan_run)
                optimizer.zero_grad(set_to_none=True)
                metrics_acc.zero_(); bad_window.zero_(); sampling_totals.zero_()
                if cursor.skipped_updates > cfg.train.max_skipped_updates:
                    raise RuntimeError('Exceeded nonfinite update limit')
                step_start = time.monotonic()
                continue
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            cursor.updates += 1

        reduced = accelerator.reduce(metrics_acc, reduction='sum').cpu().tolist()
        denom_batches = float(world * cfg.train.gradient_accumulation_steps)
        mean_loss = reduced[0] / denom_batches
        mean_prog = reduced[1] / denom_batches
        if cursor.updates == 1:
            state_numel = sum(state['exp_avg'].numel() for state in optimizer.state.values() if 'exp_avg' in state)
            param_numel = sum(p.numel() for p in model.parameters() if p.requires_grad)
            counts = accelerator.gather(torch.tensor([[param_numel, state_numel]], device=accelerator.device)).cpu().tolist()
            if sum(params for params, _ in counts) == 0 or any(moments != params for params, moments in counts):
                raise RuntimeError(f'AdamW state coverage does not match trainable parameter shards: {counts}')
            log_event(accelerator, output, {'phase': 'optimizer_audit', 'parameter_and_moment_numel_by_rank': counts},
                      swan_run=swan_run)
            if pure:
                audit_fp16(model, optimizer, accelerator)
        peak = torch.tensor(torch.cuda.max_memory_allocated() / 2**30, device=accelerator.device)
        peaks = accelerator.gather(peak.reshape(1)).cpu().tolist()
        sampling_values = accelerator.reduce(sampling_totals, reduction='sum').cpu().tolist()
        sampling_metrics = {f'sampling/{k}': v for k, v in zip(SAMPLING_STAT_KEYS, sampling_values)}
        update_log = {
            'phase': 'update',
            'step': cursor.updates,
            'train/loss': mean_loss,
            'train/loss_prog': mean_prog,
            'train/grad_norm': float(norm),
            'train/lr': scheduler.get_last_lr()[0],
            'train/seconds': time.monotonic() - step_start,
            'peak_allocated_gib_by_rank': peaks,
            'skipped_updates': cursor.skipped_updates,
            **sampling_metrics,
        }
        if cot_enabled:
            update_log['train/loss_lm'] = reduced[2] / denom_batches
            update_log['train/loss_mem_op'] = reduced[3] / denom_batches
            if reduced[5] > 0:
                update_log['train/loss_mem_drop'] = reduced[4] / reduced[5]
            if reduced[8] > 0:
                update_log['train/mem_op_accuracy'] = reduced[6] / reduced[8]
                update_log['train/thinking_ratio'] = reduced[7] / reduced[8]
        log_event(accelerator, output, update_log, step=cursor.updates, swan_run=swan_run)
        metrics_acc.zero_(); bad_window.zero_(); sampling_totals.zero_()
        if eval_loader is not None and cursor.updates % cfg.train.eval_steps == 0:
            log_event(accelerator, output, {'phase': 'eval', 'step': cursor.updates,
                       **evaluate(model, eval_loader, accelerator)}, step=cursor.updates, swan_run=swan_run)
        if cfg.train.save_steps > 0 and cursor.updates % cfg.train.save_steps == 0:
            save(); last_saved = cursor.updates
        step_start = time.monotonic()

    if cursor.updates < cfg.train.max_steps:
        raise RuntimeError('Data stream ended before the requested successful updates')
    if cfg.train.save_steps > 0 and last_saved != cursor.updates:
        save()
    log_event(accelerator, output, {'phase': 'complete', **cursor.state_dict()}, swan_run=swan_run)
    if swan_run is not None:
        swan_run.finish()
    accelerator.end_training()


if __name__ == '__main__':
    main()

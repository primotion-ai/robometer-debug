"""Explicit reference/memory/recent/query roles with zero-vocab-expansion CoT targets."""
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from robometer.data.datasets.helpers import resolve_processed_path


SAMPLING_STAT_KEYS = ('candidate_attempts', 'invalid_icl', 'query_exhausted', 'query_rounds',
                      'paired_candidates', 'span_sum', 'retained_samples')

MEMORY_OP_NAMES = ('keep', 'add', 'replace', 'remove')


def format_slot_list(drop_slots):
    return ', '.join(f'Memory {int(slot) + 1}' for slot in drop_slots)


def format_memory_op(memory_op, drop_slots):
    if memory_op == 0:
        return 'keep'
    if memory_op == 1:
        return 'add'
    slots_str = format_slot_list(drop_slots)
    if memory_op == 2:
        return f'replace (drop {slots_str})' if slots_str else 'replace'
    if memory_op == 3:
        return f'remove (drop {slots_str})' if slots_str else 'remove'
    raise ValueError(f'Unknown memory_op: {memory_op}')


def format_memory_reason(memory_op, drop_slots, add_reason='', rem_reason=''):
    add_reason = (add_reason or '').strip()
    rem_reason = (rem_reason or '').strip()
    if memory_op == 0:
        return 'No memory update is needed; the current memory pool remains sufficient for tracking task progress.'
    if memory_op == 1:
        return add_reason or 'Add the current frame to preserve key task-relevant visual evidence.'
    slots_str = format_slot_list(drop_slots)
    if memory_op == 2:
        parts = []
        if add_reason:
            parts.append(f'Add current frame: {add_reason}')
        if rem_reason:
            parts.append(f'Drop {slots_str}: {rem_reason}' if slots_str else f'Drop old frame: {rem_reason}')
        return ' '.join(parts) or f'Replace {slots_str} with the current frame.'
    if memory_op == 3:
        if rem_reason:
            return f'Drop {slots_str}: {rem_reason}' if slots_str else rem_reason
        return f'Drop {slots_str} because it is no longer needed.' if slots_str else 'Remove obsolete memory frame.'
    raise ValueError(f'Unknown memory_op: {memory_op}')


def build_conversation(task, reference_images, query_image, max_pixels=None, reference_progress=None):
    """Legacy progress-only conversation builder (preserved for backward compatibility)."""
    content = [{'type': 'text', 'text': (
        f'Task: {task}\nThe following ordered reference keyframes define relative progress for this query. '
        'The first reference means 0% and the last means 100% of this reference segment, '
        'not necessarily completion of the entire task.\nBEGIN REFERENCE KEYFRAMES\n')}]
    extras = {} if max_pixels is None else {'max_pixels': int(max_pixels)}
    k = len(reference_images)
    progress = np.linspace(0, 1, k) if reference_progress is None else np.asarray(reference_progress)
    if (k < 2 or len(progress) != k or not np.isfinite(progress).all() or
            progress[0] != 0 or progress[-1] != 1 or np.any(np.diff(progress) < 0)):
        raise ValueError('Reference progress must be nondecreasing and span [0,1]')
    for i, img in enumerate(reference_images):
        content.extend([{'type': 'text', 'text': f'Reference {i + 1} of {k}, progress {100 * progress[i]:.4f}%:\n'},
                        {'type': 'image', 'image': img, **extras}])
    content.extend([
        {'type': 'text', 'text': '\nEND REFERENCE KEYFRAMES\nCURRENT QUERY IMAGE (not a reference):\n'},
        {'type': 'image', 'image': query_image, **extras},
        {'type': 'text', 'text': '\nLocate the current state relative to the reference keyframes. Relative progress:'},
    ])
    return [{'role': 'user', 'content': content}]


def build_cot_user_conversation(
    task,
    reference_images,
    memory_images,
    recent_images,
    recent_progress,
    query_image,
    max_pixels=None,
    reference_progress=None,
    reference_descriptions=None,
):
    """Build the V2 user message with Reference Keyframes (+ optional per-frame descriptions), Memory Pool, Recent Frames, and Query."""
    extras = {} if max_pixels is None else {'max_pixels': int(max_pixels)}
    k = len(reference_images)
    progress = np.linspace(0, 1, k) if reference_progress is None else np.asarray(reference_progress)
    if (k < 2 or len(progress) != k or not np.isfinite(progress).all() or
            progress[0] != 0 or progress[-1] != 1 or np.any(np.diff(progress) < 0)):
        raise ValueError('Reference progress must be nondecreasing and span [0,1]')
    if len(recent_images) != len(recent_progress):
        raise ValueError('recent_images and recent_progress length mismatch')
    if reference_descriptions is not None and len(reference_descriptions) != k:
        raise ValueError('reference_descriptions and reference_images length mismatch')

    content = [{'type': 'text', 'text': (
        f'Task: {task}\nThe following ordered reference keyframes define relative progress for this query. '
        'The first reference means 0% and the last means 100% of this reference segment, '
        'not necessarily completion of the entire task.\nBEGIN REFERENCE KEYFRAMES\n')}]
    for i, img in enumerate(reference_images):
        desc = (reference_descriptions[i] or '').strip() if reference_descriptions is not None else ''
        content.extend([
            {'type': 'text', 'text': f'Reference {i + 1} of {k}, progress {100 * progress[i]:.4f}%:\n'},
            {'type': 'image', 'image': img, **extras},
            {'type': 'text', 'text': f'\n{desc} \n' if desc else '\n'},
        ])
    content.append({'type': 'text', 'text': 'END REFERENCE KEYFRAMES\n'})

    if memory_images:
        content.append({'type': 'text', 'text': (
            f'BEGIN MEMORY POOL ({len(memory_images)} frames from earlier in the current trajectory)\n')})
        for j, img in enumerate(memory_images):
            content.extend([
                {'type': 'text', 'text': f'Memory {j + 1}:\n'},
                {'type': 'image', 'image': img, **extras},
            ])
        content.append({'type': 'text', 'text': '\nEND MEMORY POOL\n'})
    else:
        content.append({'type': 'text', 'text': 'BEGIN MEMORY POOL (empty)\nNone.\nEND MEMORY POOL\n'})

    if recent_images:
        content.append({'type': 'text', 'text': (
            'BEGIN RECENT FRAMES (earlier frames from the current trajectory with approximate relative progress)\n')})
        for r, (img, rp) in enumerate(zip(recent_images, recent_progress)):
            content.extend([
                {'type': 'text', 'text': f'Recent {r + 1}, progress {100 * rp:.4f}%:\n'},
                {'type': 'image', 'image': img, **extras},
            ])
        content.append({'type': 'text', 'text': '\nEND RECENT FRAMES\n'})
    else:
        content.append({'type': 'text', 'text': 'BEGIN RECENT FRAMES (none)\nEND RECENT FRAMES\n'})

    content.extend([
        {'type': 'text', 'text': 'CURRENT QUERY IMAGE (not a reference):\n'},
        {'type': 'image', 'image': query_image, **extras},
        {'type': 'text', 'text': (
            '\nAnalyze the current query frame and whether the memory pool '
            'should be updated, then provide the progress estimate and memory update decision.')},
    ])
    return [{'role': 'user', 'content': content}]


def build_cot_assistant_text(cot, reference_progress=None):
    """Build assistant continuation text after Qwen3.5's chat-template prompt prefix."""
    op_text = format_memory_op(cot['memory_op'], cot['memory_drop_slots'])
    structured = f'Progress Estimate:\nMemory Update: {op_text}'
    if not cot.get('thinking_mode', True):
        return f'{structured}<|im_end|>'

    query_desc = (cot.get('query_description') or '').strip()
    mem_reason = format_memory_reason(
        cot['memory_op'], cot['memory_drop_slots'], cot.get('add_reason', ''), cot.get('rem_reason', '')
    )
    thought = f'[Current Frame]\n{query_desc}\n\n[Memory Analysis]\n{mem_reason}'
    return f'{thought}\n</think>\n\n{structured}<|im_end|>'


def _find_subsequence(seq, pattern, start=0):
    n = len(pattern)
    limit = len(seq) - n + 1
    for pos in range(start, limit):
        if seq[pos:pos + n] == pattern:
            return pos
    return -1


def resolve_reference_anchor_positions(
    ids_list,
    vis_starts,
    vis_ends,
    k,
    reference_progress,
    reference_descriptions,
    tokenizer,
    end_ref_pattern,
):
    """Locate per-keyframe anchor token indices: last token of description if present, else <|vision_end|>."""
    if not reference_descriptions or not any((d or '').strip() for d in reference_descriptions):
        return [int(vis_ends[idx]) for idx in range(k)]

    positions = []
    for idx in range(k):
        desc = (reference_descriptions[idx] or '').strip()
        vis_end = int(vis_ends[idx])
        if not desc:
            positions.append(vis_end)
            continue
        if idx + 1 < k:
            next_hdr = f'Reference {idx + 2} of {k}, progress {100 * float(reference_progress[idx + 1]):.4f}%:\n'
            hdr_ids = tokenizer.encode(next_hdr, add_special_tokens=False)
            next_vs = int(vis_starts[idx + 1])
            boundary = next_vs - len(hdr_ids)
            if boundary <= vis_end or ids_list[boundary:next_vs] != hdr_ids:
                raise ValueError(f'Reference {idx + 2} header alignment mismatch after keyframe {idx + 1} description')
        else:
            boundary = _find_subsequence(ids_list, end_ref_pattern, start=vis_end + 1)
            if boundary <= vis_end:
                raise ValueError('Missing END REFERENCE KEYFRAMES after final keyframe description')

        pos = boundary - 1
        while pos > vis_end and tokenizer.decode([ids_list[pos]], skip_special_tokens=False).strip() == '':
            pos -= 1
        if pos <= vis_end:
            raise ValueError(f'Empty tokenized description span for keyframe {idx + 1}')
        positions.append(pos)
    return positions


class ICLCollator:
    def __init__(self, processor, root, max_keyframes=11, max_pixels=None, max_memory=4, cot_enabled=True):
        self.processor, self.root = processor, Path(root)
        self.max_keyframes, self.max_pixels = int(max_keyframes), max_pixels
        self.max_memory = int(max_memory)
        self.cot_enabled = bool(cot_enabled)
        tok = processor.tokenizer
        self.start_token = tok.convert_tokens_to_ids('<|vision_start|>')
        self.end_token = tok.convert_tokens_to_ids('<|vision_end|>')
        self.im_start_token = tok.convert_tokens_to_ids('<|im_start|>')
        self.think_token = tok.convert_tokens_to_ids('<think>')
        self.end_think_token = tok.convert_tokens_to_ids('</think>')
        self.end_ref_pattern = tok.encode('END REFERENCE KEYFRAMES\n', add_special_tokens=False)
        self.prog_pattern = tok.encode('Progress Estimate:', add_special_tokens=False)
        self.mem_pattern = tok.encode('Memory Update:', add_special_tokens=False)
        self.colon_token = self.prog_pattern[-1]
        self.newline_token = tok.encode('\n', add_special_tokens=False)[0]
        self.processor.tokenizer.padding_side = 'right'

    @staticmethod
    def _pil(frame):
        if frame.ndim == 3 and frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
            frame = np.transpose(frame, (1, 2, 0))
        if frame.dtype != np.uint8:
            raise ValueError(f'Expected uint8 cached frames, got {frame.dtype}')
        return Image.fromarray(frame).convert('RGB')

    def _load_images(self, path, indices, expected_frames):
        unique_order = list(dict.fromkeys(indices))
        with np.load(path, allow_pickle=False) as cached:
            frames = cached['frames']
            shape = tuple(int(x) for x in cached['shape']) if 'shape' in cached else None
            if frames.ndim == 4:
                array = frames
            elif shape and frames.size == int(np.prod(shape)):
                array = frames.reshape(shape)
            else:
                array = None
            count = len(frames) if array is None else len(array)
            if (expected_frames is not None and count != expected_frames) or any(i < 0 or i >= count for i in unique_order):
                raise ValueError(f'Frame metadata does not match cache: {path}')
            loaded = {}
            if array is not None:
                for i in unique_order:
                    loaded[i] = self._pil(array[i])
            else:
                for i in unique_order:
                    with Image.open(io.BytesIO(frames[i].tobytes())) as image:
                        loaded[i] = image.convert('RGB')
        return [loaded[i] for i in indices]

    def _collate_legacy(self, packed):
        conversations, selections = [], []
        for sample in packed['samples']:
            row, selected = sample['trajectory'], sample['selection']
            query_row = sample.get('query_trajectory', row)
            path = Path(resolve_processed_path(row['frames'], str(self.root)))
            query_path = Path(resolve_processed_path(query_row['frames'], str(self.root)))
            indices = list(selected.keyframes)
            ref_count = row.get('num_frames', (row.get('frames_shape') or [None])[0])
            query_count = query_row.get('num_frames', (query_row.get('frames_shape') or [None])[0])
            if query_path == path:
                images = self._load_images(path, indices + [selected.query], ref_count)
                refs, query = images[:-1], images[-1]
            else:
                refs = self._load_images(path, indices, ref_count)
                query = self._load_images(query_path, [selected.query], query_count)[0]
            conversations.append(build_conversation(row['task'], refs, query, self.max_pixels,
                                                    getattr(selected, 'anchor_progress', None)))
            selections.append(selected)
        texts = [self.processor.apply_chat_template(c, tokenize=False, add_generation_prompt=False)
                 for c in conversations]
        patch_size = self.processor.image_processor.patch_size
        images, _ = process_vision_info(conversations, image_patch_size=patch_size)
        inputs = self.processor(text=texts, images=images, padding=True, truncation=False,
                                do_resize=False, return_tensors='pt')
        batch = len(selections)
        positions = torch.zeros(batch, self.max_keyframes, dtype=torch.long)
        key_mask = torch.zeros(batch, self.max_keyframes, dtype=torch.bool)
        labels = torch.zeros(batch, self.max_keyframes, dtype=torch.float32)
        anchor_progress = torch.zeros_like(labels)
        for i, selected in enumerate(selections):
            k = len(selected.keyframes)
            ends = torch.nonzero(inputs['input_ids'][i] == self.end_token, as_tuple=False).flatten()
            if len(ends) != k + 1:
                raise ValueError(f'Expected {k} references plus one query; found {len(ends)} images')
            positions[i, :k] = ends[:k]
            key_mask[i, :k] = True
            labels[i, :k] = torch.tensor(selected.target)
            anchor_progress[i, :k] = torch.tensor(getattr(selected, 'anchor_progress', tuple(np.linspace(0, 1, k))))
        query_positions = inputs['attention_mask'].sum(-1) - 1
        inputs.update(anchor_positions=positions, query_positions=query_positions,
                      anchor_mask=key_mask, labels=labels)
        if any(hasattr(selected, 'anchor_progress') for selected in selections):
            inputs['anchor_progress'] = anchor_progress
        if 'sampling_stats' in packed:
            stats = packed['sampling_stats']
            inputs['sampling_stats'] = torch.tensor([[stats.get(k, 0) for k in SAMPLING_STAT_KEYS]], dtype=torch.float64)
        return dict(inputs)

    def __call__(self, items):
        if len(items) != 1:
            raise ValueError('Outer DataLoader batch_size must be 1 (each item is a full GPU batch)')
        packed = items[0]
        if not self.cot_enabled or not any('cot' in s for s in packed['samples']):
            return self._collate_legacy(packed)

        conversations, texts, selections, cots = [], [], [], []
        for sample in packed['samples']:
            row, selected, cot = sample['trajectory'], sample['selection'], sample['cot']
            query_row = sample.get('query_trajectory', row)
            path = Path(resolve_processed_path(row['frames'], str(self.root)))
            query_path = Path(resolve_processed_path(query_row['frames'], str(self.root)))
            ref_indices = list(selected.keyframes)
            mem_indices = list(cot['memory_indices'])
            rec_indices = list(cot['recent_indices'])
            q_list = mem_indices + rec_indices + [selected.query]
            ref_count = row.get('num_frames', (row.get('frames_shape') or [None])[0])
            query_count = query_row.get('num_frames', (query_row.get('frames_shape') or [None])[0])
            if query_path == path:
                all_imgs = self._load_images(path, ref_indices + q_list, ref_count)
                k, m, r = len(ref_indices), len(mem_indices), len(rec_indices)
                refs = all_imgs[:k]
                mems = all_imgs[k:k + m]
                recs = all_imgs[k + m:k + m + r]
                query_img = all_imgs[-1]
            else:
                refs = self._load_images(path, ref_indices, ref_count)
                q_imgs = self._load_images(query_path, q_list, query_count)
                m, r = len(mem_indices), len(rec_indices)
                mems = q_imgs[:m]
                recs = q_imgs[m:m + r]
                query_img = q_imgs[-1]

            anchor_prog = getattr(selected, 'anchor_progress', tuple(np.linspace(0, 1, len(refs))))
            ref_descs = cot.get('ref_descriptions')
            user_conv = build_cot_user_conversation(
                cot['task'], refs, mems, recs, cot['recent_progress'], query_img,
                max_pixels=self.max_pixels, reference_progress=anchor_prog,
                reference_descriptions=ref_descs,
            )
            thinking = bool(cot.get('thinking_mode', True))
            prompt_text = self.processor.apply_chat_template(
                user_conv, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
            )
            assistant_text = build_cot_assistant_text(cot, anchor_prog)
            conversations.append(user_conv)
            texts.append(prompt_text + assistant_text)
            selections.append(selected)
            cots.append(cot)

        patch_size = self.processor.image_processor.patch_size
        images, _ = process_vision_info(conversations, image_patch_size=patch_size)
        inputs = self.processor(text=texts, images=images, padding=True, truncation=False,
                                do_resize=False, return_tensors='pt')

        batch = len(selections)
        seq_len = inputs['input_ids'].shape[1]
        anchor_positions = torch.zeros(batch, self.max_keyframes, dtype=torch.long)
        anchor_mask = torch.zeros(batch, self.max_keyframes, dtype=torch.bool)
        labels = torch.zeros(batch, self.max_keyframes, dtype=torch.float32)
        anchor_progress = torch.zeros_like(labels)

        memory_positions = torch.zeros(batch, self.max_memory, dtype=torch.long)
        memory_mask = torch.zeros(batch, self.max_memory, dtype=torch.bool)
        memory_op_labels = torch.zeros(batch, dtype=torch.long)
        memory_drop_targets = torch.zeros(batch, self.max_memory, dtype=torch.float32)
        memory_drop_valid = torch.zeros(batch, dtype=torch.bool)

        prog_query_positions = torch.zeros(batch, dtype=torch.long)
        query_vis_positions = torch.zeros(batch, dtype=torch.long)
        mem_query_positions = torch.zeros(batch, dtype=torch.long)
        lm_labels = inputs['input_ids'].clone()
        thinking_mask = torch.zeros(batch, dtype=torch.bool)

        tok = self.processor.tokenizer
        for i, (selected, cot) in enumerate(zip(selections, cots)):
            ids_tensor = inputs['input_ids'][i]
            attn_tensor = inputs['attention_mask'][i]
            valid_len = int(attn_tensor.sum().item())
            ids_list = ids_tensor[:valid_len].tolist()

            k = len(selected.keyframes)
            m = len(cot['memory_indices'])
            r = len(cot['recent_indices'])
            starts = torch.nonzero(ids_tensor[:valid_len] == self.start_token, as_tuple=False).flatten()
            ends = torch.nonzero(ids_tensor[:valid_len] == self.end_token, as_tuple=False).flatten()
            expected_images = k + m + r + 1
            if len(ends) != expected_images or len(starts) != expected_images:
                raise ValueError(
                    f'Expected {expected_images} images (K={k}, M={m}, R={r}, Q=1); '
                    f'found starts={len(starts)}, ends={len(ends)}'
                )

            anchor_prog_i = getattr(selected, 'anchor_progress', tuple(np.linspace(0, 1, k)))
            ref_anchor_pos = resolve_reference_anchor_positions(
                ids_list,
                starts,
                ends,
                k,
                anchor_prog_i,
                cot.get('ref_descriptions'),
                tok,
                self.end_ref_pattern,
            )
            anchor_positions[i, :k] = torch.tensor(ref_anchor_pos, dtype=torch.long)
            anchor_mask[i, :k] = True
            labels[i, :k] = torch.tensor(selected.target, dtype=torch.float32)
            anchor_progress[i, :k] = torch.tensor(anchor_prog_i, dtype=torch.float32)
            query_vis_positions[i] = ends[-1]

            if m > 0:
                memory_positions[i, :m] = ends[k:k + m]
                memory_mask[i, :m] = True

            # Locate the assistant turn boundary after the final <|im_start|>.
            im_starts = [idx for idx, tok_id in enumerate(ids_list) if tok_id == self.im_start_token]
            if not im_starts:
                raise ValueError('Missing <|im_start|> token in tokenized CoT sequence')
            asst_im_start = im_starts[-1]

            try:
                end_think_pos = ids_list.index(self.end_think_token, asst_im_start)
            except ValueError as exc:
                raise ValueError('Missing </think> token in assistant response') from exc

            prog_start = _find_subsequence(ids_list, self.prog_pattern, start=end_think_pos + 1)
            if prog_start < 0:
                raise ValueError('Missing "Progress Estimate:" after </think>')
            prog_colon = prog_start + len(self.prog_pattern) - 1

            mem_start = _find_subsequence(ids_list, self.mem_pattern, start=prog_colon + 1)
            if mem_start < 0:
                raise ValueError('Missing "Memory Update:" after "Progress Estimate:"')
            mem_colon = mem_start + len(self.mem_pattern) - 1

            if ids_list[prog_colon] != self.colon_token or ids_list[mem_colon] != self.colon_token:
                raise ValueError('Colon anchor alignment mismatch in CoT structured output')

            thinking = bool(cot.get('thinking_mode', True))
            thinking_mask[i] = thinking
            if thinking:
                try:
                    think_pos = ids_list.index(self.think_token, asst_im_start)
                except ValueError as exc:
                    raise ValueError('Missing <think> token in thinking-mode assistant response') from exc
                assistant_start = think_pos + 2 if (think_pos + 1 < valid_len and ids_list[think_pos + 1] == self.newline_token) else think_pos + 1
            else:
                # Fast mode: prompt ends with <think>\n\n</think>\n\n; supervise starting at "Progress Estimate:".
                assistant_start = prog_start

            lm_labels[i, :assistant_start] = -100
            if valid_len < seq_len:
                lm_labels[i, valid_len:] = -100

            prog_query_positions[i] = prog_colon
            mem_query_positions[i] = mem_colon
            op = int(cot['memory_op'])
            memory_op_labels[i] = op
            if op in (2, 3) and m > 0:
                memory_drop_valid[i] = True
                for slot in cot['memory_drop_slots']:
                    if not 0 <= int(slot) < m:
                        raise ValueError(f'Drop slot {slot} out of bounds for M={m}')
                    memory_drop_targets[i, int(slot)] = 1.0

        inputs.update(
            anchor_positions=anchor_positions,
            query_positions=prog_query_positions,
            query_vis_positions=query_vis_positions,
            anchor_mask=anchor_mask,
            labels=labels,
            anchor_progress=anchor_progress,
            lm_labels=lm_labels,
            memory_positions=memory_positions,
            memory_mask=memory_mask,
            memory_query_positions=mem_query_positions,
            memory_op_labels=memory_op_labels,
            memory_drop_targets=memory_drop_targets,
            memory_drop_valid=memory_drop_valid,
            thinking_mask=thinking_mask,
        )
        if 'sampling_stats' in packed:
            stats = packed['sampling_stats']
            inputs['sampling_stats'] = torch.tensor([[stats.get(k, 0) for k in SAMPLING_STAT_KEYS]], dtype=torch.float64)
        return dict(inputs)

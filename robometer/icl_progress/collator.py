"""Explicit reference/query roles using standard Qwen image boundary tokens."""
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from robometer.data.datasets.helpers import resolve_processed_path


SAMPLING_STAT_KEYS = ('candidate_attempts', 'invalid_icl', 'query_exhausted', 'query_rounds',
                      'paired_candidates', 'span_sum', 'retained_samples')

def build_conversation(task, reference_images, query_image, max_pixels=None, reference_progress=None):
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


class ICLCollator:
    def __init__(self, processor, root, max_keyframes=11, max_pixels=None):
        self.processor, self.root = processor, Path(root)
        self.max_keyframes, self.max_pixels = max_keyframes, max_pixels
        self.end_token = processor.tokenizer.convert_tokens_to_ids('<|vision_end|>')
        self.processor.tokenizer.padding_side = 'right'

    @staticmethod
    def _pil(frame):
        if frame.ndim == 3 and frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
            frame = np.transpose(frame, (1, 2, 0))
        if frame.dtype != np.uint8:
            raise ValueError(f'Expected uint8 cached frames, got {frame.dtype}')
        return Image.fromarray(frame).convert('RGB')

    def _load_images(self, path, indices, expected_frames):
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
            if (expected_frames is not None and count != expected_frames) or any(i < 0 or i >= count for i in indices):
                raise ValueError(f'Frame metadata does not match cache: {path}')
            if array is not None:
                return [self._pil(array[i]) for i in indices]
            images = []
            for i in indices:
                with Image.open(io.BytesIO(frames[i].tobytes())) as image:
                    images.append(image.convert('RGB'))
            return images

    def __call__(self, items):
        if len(items) != 1:
            raise ValueError('Outer DataLoader batch_size must be 1 (each item is a full GPU batch)')
        packed = items[0]
        conversations, selections = [], []
        for sample in packed['samples']:
            row, selected = sample['trajectory'], sample['selection']
            query_row = sample.get('query_trajectory', row)
            path = Path(resolve_processed_path(row['frames'], str(self.root)))
            query_path = Path(resolve_processed_path(query_row['frames'], str(self.root)))
            # Metadata sampling is already complete. Read only the chosen media;
            # reuse a single decompression when reference and query share a file.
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
        # Last non-padding token follows the query and can attend to all images.
        query_positions = inputs['attention_mask'].sum(-1) - 1
        inputs.update(anchor_positions=positions, query_positions=query_positions,
                      anchor_mask=key_mask, labels=labels)
        if any(hasattr(selected, 'anchor_progress') for selected in selections):
            inputs['anchor_progress'] = anchor_progress
        if 'sampling_stats' in packed:
            stats = packed['sampling_stats']
            inputs['sampling_stats'] = torch.tensor([[stats.get(k, 0) for k in SAMPLING_STAT_KEYS]], dtype=torch.float64)
        return dict(inputs)

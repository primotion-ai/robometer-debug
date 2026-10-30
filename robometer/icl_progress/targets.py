"""Temporal interpolation onto the reference images, never fixed global bins."""
import bisect
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrameSelection:
    keyframes: tuple[int, ...]
    query: int
    target: tuple[float, ...]


def soft_target(keyframes, query):
    if len(keyframes) < 2 or any(a >= b for a, b in zip(keyframes, keyframes[1:])):
        raise ValueError('Keyframes must be distinct and chronologically ordered')
    if not keyframes[0] < query < keyframes[-1] or query in keyframes:
        raise ValueError('Query must be strictly internal and not a keyframe')
    right = bisect.bisect_right(keyframes, query)
    left = right - 1
    alpha = (query - keyframes[left]) / (keyframes[right] - keyframes[left])
    target = [0.0] * len(keyframes)
    target[left], target[right] = 1.0 - alpha, alpha
    return tuple(target)


def select_frames(num_frames, min_keyframes, max_keyframes, rng):
    # A complete candidate needs at least K keyframes + one distinct query.
    upper = min(max_keyframes, num_frames - 1)
    if upper < min_keyframes:
        return None
    count = int(rng.integers(min_keyframes, upper + 1))
    keys = sorted(int(x) for x in rng.choice(num_frames, count, replace=False))
    # Sample uniformly from available interior frames without allocating an
    # array the length of the video. Empty individual intervals are valid.
    gaps = np.array([b - a - 1 for a, b in zip(keys, keys[1:])], dtype=np.int64)
    available = int(gaps.sum())
    if not available:
        return None
    offset = int(rng.integers(available))
    for left, gap in zip(keys, gaps):
        if offset < gap:
            query = left + 1 + offset
            return FrameSelection(tuple(keys), query, soft_target(keys, query))
        offset -= int(gap)
    raise AssertionError('Unreachable query selection')


def collect_batch(draw, batch_size, max_rounds=100):
    """B+1 candidates first; retain first B valid samples, refill if needed."""
    valid = []
    attempts = 0
    for round_index in range(max_rounds):
        count = batch_size + 1 if round_index == 0 else batch_size - len(valid) + 1
        candidates = [draw() for _ in range(count)]
        attempts += count
        valid.extend(sample for sample in candidates if sample is not None)
        if len(valid) >= batch_size:
            return valid[:batch_size], attempts
    raise RuntimeError(f'Cannot fill a batch of {batch_size} after {attempts} candidates')


@dataclass(frozen=True)
class ProgressSelection:
    keyframes: tuple[int, ...]
    query: int
    target: tuple[float, ...]
    anchor_progress: tuple[float, ...]
    query_progress: float


def plateau_edge(left, right, threshold):
    # A decimal boundary such as 0.51 - 0.50 must not fall below 1% due to
    # floating-point subtraction. Exact equality is always a plateau.
    delta = right - left
    return delta == 0 or (delta < threshold and not math.isclose(delta, threshold, rel_tol=0, abs_tol=1e-12))


def progress_soft_target(anchors, query):
    """Interpolate distinct progress groups; equally share mass across ties."""
    values = np.asarray(anchors, dtype=np.float64)
    if len(values) < 2 or not np.isfinite(values).all() or np.any(np.diff(values) < 0) or values[-1] <= values[0]:
        raise ValueError('Require finite nondecreasing anchors with positive span')
    if not np.isfinite(query) or not values[0] <= query <= values[-1]:
        raise ValueError('Query progress must be inside the retained anchor range')
    distinct = np.unique(values)
    right = int(np.searchsorted(distinct, query))
    target = np.zeros(len(values), dtype=np.float64)
    if right < len(distinct) and distinct[right] == query:
        mask = values == query
        target[mask] = 1 / mask.sum()
    else:
        left = right - 1
        alpha = (query - distinct[left]) / (distinct[right] - distinct[left])
        for value, weight in [(distinct[left], 1 - alpha), (distinct[right], alpha)]:
            mask = values == value
            target[mask] = weight / mask.sum()
    return tuple(float(v) for v in target)


def select_progress_keys(progress, min_keyframes, max_keyframes, rng, policy='random_keep_one', threshold=0.01):
    upper = min(max_keyframes, len(progress))
    if upper < min_keyframes:
        return None
    count = int(rng.integers(min_keyframes, upper + 1))
    keys = sorted(int(i) for i in rng.choice(len(progress), count, replace=False))
    if any(progress[a] > progress[b] for a, b in zip(keys, keys[1:])):
        return None
    if policy == 'random_keep_one':
        runs = [[keys[0]]]
        for previous, current in zip(keys, keys[1:]):
            if plateau_edge(progress[previous], progress[current], threshold):
                runs[-1].append(current)
            else:
                runs.append([current])
        keys = [run[int(rng.integers(len(run)))] for run in runs]
    elif policy != 'keep':
        raise ValueError(f'Unknown plateau policy: {policy}')
    if len(keys) < 2 or progress[keys[-1]] <= progress[keys[0]]:
        return None
    return tuple(keys)


def has_valid_icl(progress, min_keyframes, policy, threshold):
    """Existence of a nondecreasing subsequence with a surviving positive edge.

    Metadata-only O(T²) dynamic programming excludes impossible candidate pools;
    sampling itself still uses the requested uniform random time indices.
    """
    n = len(progress)
    plain, valid = [1] * n, [0] * n
    for j in range(n):
        for i in range(j):
            if progress[i] > progress[j]:
                continue
            plain[j] = max(plain[j], plain[i] + 1)
            if valid[i]:
                valid[j] = max(valid[j], valid[i] + 1)
            edge = (not plateau_edge(progress[i], progress[j], threshold) if policy == 'random_keep_one'
                    else progress[j] > progress[i])
            if edge:
                valid[j] = max(valid[j], plain[i] + 1)
        if valid[j] >= min_keyframes:
            return True
    return False


def collect_progress_batch(draw, batch_size, max_rounds=100):
    """Exactly 2B metadata candidates per round; keep successes while refilling."""
    valid = []
    for round_index in range(max_rounds):
        candidates = [draw() for _ in range(2 * batch_size)]
        valid.extend(x for x in candidates if x is not None)
        if len(valid) >= batch_size:
            return valid[:batch_size], (round_index + 1) * 2 * batch_size
    raise RuntimeError(f'Cannot fill {batch_size} Astra samples after {max_rounds * 2 * batch_size} '
                       'metadata candidates; inspect task coverage/rejection rates or increase max_candidate_rounds')

"""Ordered event windows and action-aligned returns for LFM-1b."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .settings import HISTORY_SIZE
from .util import TrainingBatch


def event_columns(events):
    """Keep the original row order, including events with equal timestamps."""
    if events["session_id"].isna().any():
        raise ValueError("Missing session ID")
    sessions = events["session_id"].to_numpy()
    if "timestamp" in events:
        times = events["timestamp"]
        if not pd.api.types.is_numeric_dtype(times):
            times = pd.to_datetime(times, utc=True, errors="raise")
        if times.isna().any():
            raise ValueError("Missing event timestamp")
        values = times.to_numpy()
        if ((sessions[1:] == sessions[:-1]) & (values[1:] < values[:-1])).any():
            raise ValueError("Events must be chronological within a session")
    return events["item_id"].to_numpy(), sessions


def prefix_lengths(items, groups, catalog, width):
    if not 1 <= width <= HISTORY_SIZE:
        raise ValueError("Invalid history width")
    if not len(items) or items.shape != groups.shape or items.ndim != 1:
        raise ValueError("Expected parallel, nonempty vectors of items and sessions")
    if items.dtype.kind not in "iu" or items.min() < 0 or items.max() >= catalog:
        raise ValueError("Invalid item ID in event split")
    starts = np.r_[True, groups[1:] != groups[:-1]]
    if starts.sum() != len(np.unique(groups)):
        raise ValueError("Each session must be contiguous and ordered by time")
    index = np.arange(len(items))
    start = np.maximum.accumulate(np.where(starts, index, 0))
    return np.minimum(index - start, width)


def histories(items, index, lengths, width, pad):
    """Right-pad the items preceding each target, even at session start."""
    offsets = np.arange(width)
    valid = offsets < lengths[:, None]
    at = index[:, None] - lengths[:, None] + offsets
    history = np.full(at.shape, pad, dtype=np.int64)
    history[valid] = items[at[valid]]
    return history


class LFMReplay(Dataset):
    """Build training examples from indexed events, long-tail IDs and frozen vectors."""

    def __init__(self, events, tail, embeddings, width=HISTORY_SIZE):
        if tail.ndim != 1 or tail.dtype.kind != "b" or not tail.any():
            raise ValueError("Expected a nonempty long-tail mask over the catalog")
        self.item_num = len(tail)
        self.state_size = width
        items, groups = event_columns(events)
        lengths = prefix_lengths(items, groups, self.item_num, width)
        if (embeddings.ndim != 2 or not embeddings.shape[1]
                or embeddings.shape[0] not in (self.item_num, self.item_num + 1)):
            raise ValueError("Frozen item embeddings must match the model catalog")
        vectors = embeddings[:self.item_num].detach().cpu().float().numpy()
        if not np.isfinite(vectors).all():
            raise ValueError("Nonfinite item embeddings")
        vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8)
        vectors = np.pad(vectors, ((0, 1), (0, 0)))
        tail = np.r_[tail, False]
        history = np.empty((len(items), width), dtype=np.int64)
        returns = np.empty((*history.shape, 3), dtype=np.float32)
        steps = np.arange(width + 1)
        pairs = np.maximum(1, steps * (steps + 1) // 2)

        # Bound the temporary [events, window, embedding] allocation.
        block = 8192
        for start in range(0, len(items), block):
            stop = min(start + block, len(items))
            rows = slice(start, stop)
            size = lengths[rows]
            prefix = histories(items, np.arange(start, stop), size, width, self.item_num)
            history[rows] = prefix
            # Append the label only when computing the observed training returns.
            sequence = np.pad(prefix, ((0, 0), (0, 1)), constant_values=self.item_num)
            sequence[np.arange(len(size)), size] = items[rows]
            remaining = size[:, None] - steps[:-1]
            returns[rows, :, 0] = np.maximum(remaining, 0)
            novelty = tail[sequence[:, 1:]]
            returns[rows, :, 1] = novelty[:, ::-1].cumsum(axis=1)[:, ::-1]

            # Div is the change in mean pairwise similarity from each prefix
            # to the observed endpoint. A singleton has zero similarity.
            v = vectors[sequence]
            dots = (v * (v.cumsum(axis=1) - v)).sum(axis=2)
            similarity = dots.cumsum(axis=1) / pairs
            end = np.take_along_axis(similarity, size[:, None], axis=1)
            returns[rows, :, 2] = np.where(remaining > 0, end - similarity[:, :-1], 0)

        self.history = torch.from_numpy(history)
        self.returns = torch.from_numpy(returns)
        self.next_item = torch.from_numpy(items.astype(np.int64, copy=True))

    def __len__(self):
        return len(self.next_item)

    def __getitem__(self, index):
        return TrainingBatch(self.history[index], self.returns[index], self.next_item[index])

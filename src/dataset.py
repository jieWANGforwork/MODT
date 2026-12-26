"""Read the original training split, keeping IDs and all RTGs in the same row."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .settings import HISTORY_SIZE, DATASETS
from .util import TrainingBatch


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
_BLOCK_ROWS = 32768


def _channel(folder, name, shape):
    path = folder / f"{name}_train.npy"
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape == (*shape, 1):
        array = array[..., 0]
    if array.shape != shape or array.dtype.kind not in "iuf":
        raise ValueError(f"{path} must be numeric with shape {shape}, got {array.shape}")
    return array


def _check_rows(ok, start, message):
    if not ok.all():
        row = start + int(np.flatnonzero(~ok)[0])
        raise ValueError(f"Training row {row}: {message}")


def _check_div_returns(div, averages, valid, lengths, start):
    """Archive columns are S_2, ..., S_(L+1). Training uses the actual endpoint."""
    terminal = averages[np.arange(len(lengths)), (lengths - 1).clip(min=0)]
    prefix = np.zeros_like(averages)
    prefix[:, 1:] = averages[:, :-1]  # S_1 = 0
    expected = terminal[:, None] - prefix
    match = np.isclose(div, expected, rtol=1e-5, atol=1e-6)
    _check_rows((~valid | match).all(axis=1), start, "Div must equal S_final - S_t")


def _read_history(block, labels, pad, width, start):
    """Check the raw replay window against its history and scalar next item."""
    history = np.asarray(block["state"].tolist())
    future = np.asarray(block["next_state"].tolist())
    for window in (history, future):
        if window.shape != (len(block), width) or window.dtype.kind not in "iu":
            raise ValueError(f"Expected integer replay windows of width {width} at row {start}")
    valid = history != pad
    lengths = valid.sum(axis=1)
    _check_rows(((history >= 0) & (history <= pad)).all(axis=1), start, "invalid item ID")
    _check_rows((valid == (np.arange(width) < lengths[:, None])).all(axis=1),
                start, "history must be right padded")
    # Both archives report length one for a completely padded history.
    declared = block["len_state"].to_numpy()
    _check_rows((declared == lengths) | ((lengths == 0) & (declared == 1)),
                start, "invalid len_state")
    _check_rows(block["len_next_states"].to_numpy() == np.minimum(lengths + 1, width),
                start, "invalid len_next_states")
    expected = history.copy()
    full = lengths == width
    expected[full, :-1] = history[full, 1:]
    expected[np.arange(len(block)), np.minimum(lengths, width - 1)] = labels
    _check_rows((future == expected).all(axis=1), start, "next_state disagrees with state/action")
    return history, valid, lengths


class ReplayDataset(Dataset):
    """CPU training samples from trusted local replay pickles and numeric RTG files.

    The legacy format stores Nov on raw next_state. For externally prepared
    action-aligned channels pass their directory as aligned_returns_dir.
    """

    def __init__(self, dataset: str, *, data_root=DATA_ROOT, aligned_returns_dir=None):
        if dataset not in DATASETS:
            raise ValueError(f"Unknown dataset {dataset}")
        self.dataset = dataset
        folder = Path(data_root)
        if not (folder / "data_statis.df").is_file():
            folder = folder / dataset
        stats = pd.read_pickle(folder / "data_statis.df").iloc[0]
        self.item_num = int(stats["item_num"])
        self.state_size = int(stats["state_size"])
        if self.item_num < 1 or not 1 <= self.state_size <= HISTORY_SIZE:
            raise ValueError("Invalid catalog size or history width")
        legacy = aligned_returns_dir is None
        if legacy and dataset not in ("rc15", "retail_rocket"):
            raise ValueError("The legacy Nov layout is only known for RC15 and RetailRocket")
        source = folder if legacy else Path(aligned_returns_dir)

        # Keep the split's original order. Shuffle only complete samples in DataLoader.
        items = pd.read_pickle(folder / "sampled_train.df")["item_id"].to_numpy(copy=True)
        replay = pd.read_pickle(folder / "replay_buffer.df")
        n = len(replay)
        if n == 0 or len(items) != n:
            raise ValueError("Training split and replay must have the same nonzero row count")
        labels = replay["action"].to_numpy()
        if labels.dtype.kind not in "iu":
            raise ValueError("Replay action must contain integer item IDs")
        _check_rows((labels >= 0) & (labels < self.item_num), 0, "invalid final action")
        _check_rows(items == labels, 0, "sampled_train item_id and replay action disagree")

        shape = (n, self.state_size)
        acc, nov, div = (_channel(source, key + "_rtgs", shape)
                         for key in ("acc", "nov", "div"))
        positions = None
        if legacy and (source / "nov_poss_train.npy").is_file():
            positions = _channel(source, "nov_poss", shape)
        averages = None
        if legacy and (source / "div_avgsim_train.npy").is_file():
            averages = _channel(source, "div_avgsim", shape)
        histories = np.empty(shape, dtype=np.int64)
        values = np.empty((*shape, 3), dtype=np.float32)
        for start in range(0, n, _BLOCK_ROWS):
            rows = slice(start, start + _BLOCK_ROWS)
            h, valid, lengths = _read_history(
                replay.iloc[rows], labels[rows], self.item_num, self.state_size, start,
            )
            histories[rows] = h
            out = values[rows]
            out[..., 0], out[..., 1], out[..., 2] = acc[rows], nov[rows], div[rows]
            if legacy:
                if averages is not None:
                    _check_div_returns(div[rows], averages[rows], valid, lengths, start)
                if positions is not None:
                    # Guard against a second shift of a pre-aligned Nov cache.
                    flags = positions[rows]
                    expected = flags[:, ::-1].cumsum(axis=1)[:, ::-1]
                    _check_rows((nov[rows] == expected).all(axis=1), start,
                                "Nov does not match the original next_state flags")
                # Short window: next_state = [x1,...,xL,y], but actions = [x2,...,xL,y].
                # Full window: next_state has already dropped x1. Keep all ten slots.
                short = (lengths > 0) & (lengths < self.state_size)
                out[short, :-1, 1] = nov[rows][short, 1:]
            out[~valid] = 0
            _check_rows(np.isfinite(out).all(axis=(1, 2)), start, "nonfinite return")

        self.history = torch.from_numpy(histories)
        self.returns = torch.from_numpy(values)
        self.next_item = torch.from_numpy(labels.astype(np.int64, copy=True))

    def __len__(self):
        return len(self.next_item)

    def __getitem__(self, index):
        return TrainingBatch(self.history[index], self.returns[index], self.next_item[index])

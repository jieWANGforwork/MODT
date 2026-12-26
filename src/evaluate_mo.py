"""Full-catalog inference and session metrics for ordered next-item events."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .diversity import initial_returns
from .settings import DATASETS, HISTORY_SIZE

if TYPE_CHECKING:
    from ..MODT4R import MODT


@torch.no_grad()
def score_next(model: MODT, history: Tensor, returns: Tensor, *, dataset: str,
               alpha: float = 1.0, div_scale: float = 1.0,
               div_embeddings: Tensor | None = None, use_prepared_div: bool = False) -> Tensor:
    """Score all items from the history alone. No next-item labels are accepted."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset}")
    device = model.item_embeddings.weight.device
    history, returns = history.to(device), returns.to(device)
    if use_prepared_div and div_embeddings is not None:
        raise ValueError("Choose either prepared Div or frozen item embeddings")
    if not use_prepared_div and (dataset != "lfm1w" or div_embeddings is not None):
        if div_embeddings is None:
            raise ValueError("Supply local item embeddings or prepared Div returns")
        returns = initial_returns(history, returns, item_num=model.item_num,
                                  div_embeddings=div_embeddings)
    if div_scale != 1:
        returns = returns.clone()
        returns[..., 2] *= div_scale
    was_training = model.training
    model.eval()
    try:
        user, action = model.forward_eval(history, returns)
        return torch.add(action, user, alpha=alpha)
    finally:
        model.train(was_training)


def prefix_inputs(items, groups, tail, *, width=HISTORY_SIZE, acc_offset=0,
                  novelty="threshold", epsilon=0.2):
    """Build right-padded prefixes. Item at event i never enters prefix i."""
    if not 1 <= width <= HISTORY_SIZE or not 0 <= epsilon <= 1:
        raise ValueError("Invalid window width or novelty threshold")
    if not len(items) or items.shape != groups.shape or items.ndim != 1:
        raise ValueError("Expected parallel, nonempty vectors of items and sessions")
    if items.dtype.kind not in "iu" or items.min() < 0 or items.max() >= len(tail):
        raise ValueError("Invalid item ID in evaluation split")
    starts = np.r_[True, groups[1:] != groups[:-1]]
    if starts.sum() != len(np.unique(groups)):
        raise ValueError("Each session must be contiguous and ordered by time")
    index = np.arange(len(items))
    start = np.maximum.accumulate(np.where(starts, index, 0))
    length = np.minimum(index - start, width)
    offset = np.arange(width)
    valid = offset < length[:, None]
    at = index[:, None] - length[:, None] + offset
    pad = len(tail)
    history = np.r_[items.astype(np.int64), pad][np.where(valid, at, -1)]
    acc = (length[:, None] + acc_offset - offset) * valid
    # Observed actions are x2 through xp. The next action is unknown.
    flags = np.zeros_like(history)
    flags[:, :-1] = np.r_[tail, False][history[:, 1:]]
    if novelty == "max":
        goal = length > 0
    elif novelty == "off":
        goal = np.zeros(len(items), dtype=bool)
    elif novelty == "threshold":
        goal = (length > 1) & (flags.sum(1) >= epsilon * (length - 1))
    else:
        raise ValueError(f"Unknown novelty rule {novelty}")
    flags[index, np.maximum(length - 1, 0)] = goal
    nov = flags[:, ::-1].cumsum(1)[:, ::-1]
    returns = np.stack((acc, nov), axis=-1).astype(np.float32)
    return torch.from_numpy(history), torch.from_numpy(returns)


def session_metrics(ranking, targets, sessions, tail):
    n = len(targets)
    if not n or ranking.shape != (n, 20) or targets.shape != (n,) or sessions.shape != (n,):
        raise ValueError("Expected a Top-20 and one session ID per target")
    if tail.ndim != 1 or tail.dtype.kind != "b" or not tail.any():
        raise ValueError("Supply a nonempty boolean long-tail mask over the catalog")
    for ids in (ranking, targets):
        if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(tail):
            raise ValueError("Invalid item ID")
    if (np.diff(np.sort(ranking, axis=1), axis=1) == 0).any():
        raise ValueError("Each ranked list must contain distinct items")
    hits = (ranking == targets[:, None]).sum(axis=0)
    scores = {}
    for k in (10, 20):
        scores[f"HR@{k}"] = int(hits[:k].sum()) / n
        scores[f"NDCG@{k}"] = float((hits[:k] / np.log2(np.arange(k) + 2)).sum() / n)
    for k in (5, 10, 20):
        covered = np.unique(ranking[:, :k])
        scores[f"CVd@{k}"] = len(covered) / len(tail)
        scores[f"CVn@{k}"] = int(tail[covered].sum()) / int(tail.sum())
    return scores


@torch.no_grad()
def evaluate(model, events, tail, embeddings, *, dataset, batch_size, width=HISTORY_SIZE,
             alpha=1.0, div_scale=1.0, acc_offset=0, novelty="threshold", epsilon=0.2):
    """Use every event, including each session's initial empty prefix."""
    if len(tail) != model.item_num or len(tail) < 20:
        raise ValueError("The catalog must match the model and contain at least 20 items")
    if batch_size < 1 or events["session_id"].isna().any():
        raise ValueError("Invalid batch size or missing session ID")
    y = events["item_id"].to_numpy()
    sessions = events["session_id"].to_numpy()
    if "timestamp" in events:
        times = events["timestamp"]
        if not pd.api.types.is_numeric_dtype(times):
            times = pd.to_datetime(times, utc=True, errors="raise")
        if times.isna().any():
            raise ValueError("Missing event timestamp")
        values = times.to_numpy()
        if ((sessions[1:] == sessions[:-1]) & (values[1:] < values[:-1])).any():
            raise ValueError("Evaluation events must be chronological within a session")
    h, r = prefix_inputs(y, sessions, tail, width=width, acc_offset=acc_offset,
                         novelty=novelty, epsilon=epsilon)
    embeddings = embeddings.to(model.item_embeddings.weight.device)
    ids = []
    for history, returns in zip(h.split(batch_size), r.split(batch_size)):
        scores = score_next(model, history, returns, dataset=dataset, alpha=alpha,
                            div_scale=div_scale, div_embeddings=embeddings)
        ids.append(scores.topk(20, dim=1).indices.cpu().numpy())
        del scores
    return session_metrics(np.concatenate(ids), y, sessions, tail)

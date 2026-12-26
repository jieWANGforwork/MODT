"""Interfaces for already prepared returns. No reward generation or file discovery."""

from typing import NamedTuple

import torch
from torch import Tensor


class TrainingBatch(NamedTuple):
    history: Tensor      # [B, T] with right padding at ID item_num
    returns: Tensor      # [B, T, 3] in Acc, Nov, Div order
    next_item: Tensor    # [B] final observed action


def stack_returns(acc: Tensor, nov: Tensor, div: Tensor) -> Tensor:
    """Accept individual [B,T] or [B,T,1] channels without changing their values."""
    def channel(x):
        if x.ndim == 3 and x.shape[-1] == 1:
            return x.squeeze(-1)
        if x.ndim != 2:
            raise ValueError("Each return channel must have shape [B,T] or [B,T,1]")
        return x

    return torch.stack([channel(acc), channel(nov), channel(div)], dim=-1)


def align_inputs(history, returns, next_item, item_num, max_length):
    """Align a_t = x_(t+1). Inference leaves the last action blank."""
    if (history.ndim != 2 or not history.size(0)
            or not 1 <= history.size(1) <= max_length):
        raise ValueError(f"Expected a nonempty batch of histories of length 1..{max_length}")
    if history.dtype != torch.long:
        raise TypeError("Item IDs must be torch.long")
    if returns.shape != (*history.shape, 3) or returns.device != history.device:
        raise ValueError("Supply aligned [B,T,3] returns on the history device")
    valid = history != item_num
    if (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("Only right padding is supported")
    if ((history < 0) | (history > item_num)).any():
        raise ValueError("History contains an invalid item ID")
    returns = returns.masked_fill(~valid.unsqueeze(-1), 0)
    if not torch.isfinite(returns).all():
        raise ValueError("Nonfinite return at a valid timestep")

    actions = torch.full_like(history, item_num)
    actions[:, :-1] = history[:, 1:]
    last = (valid.sum(dim=1) - 1).clamp_min(0)
    if next_item is not None:
        if (next_item.shape != history.shape[:1] or next_item.dtype != torch.long
                or next_item.device != history.device):
            raise ValueError("Expected next_item as [B] long on the history device")
        if ((next_item < 0) | (next_item >= item_num)).any():
            raise ValueError("Final action must be a real item")
        actions.scatter_(1, last[:, None], next_item[:, None])
        actions.masked_fill_(~valid, item_num)
    return actions, returns, valid, last

"""Prefix similarity for the diversity return at inference time."""

import torch
from torch import Tensor


def initial_returns(history: Tensor, returns: Tensor, *, item_num: int,
                    div_embeddings: Tensor) -> Tensor:
    """Keep Acc/Nov and set Div to -1 - S_t for every observed history prefix."""
    if history.ndim != 2 or history.dtype != torch.long:
        raise ValueError("Expected history as [B,T] long item IDs")
    if ((history < 0) | (history > item_num)).any():
        raise ValueError("History contains an invalid item ID")
    if returns.shape not in ((*history.shape, 2), (*history.shape, 3)):
        raise ValueError("Supply Acc/Nov as [B,T,2] or Acc/Nov/Div as [B,T,3]")
    if (div_embeddings.ndim != 2 or div_embeddings.size(1) == 0
            or div_embeddings.size(0) not in (item_num, item_num + 1)):
        raise ValueError("Frozen item embeddings must match the model catalog")

    valid = history != item_num
    ids = history.masked_fill(~valid, 0)
    items = torch.nn.functional.embedding(ids, div_embeddings.detach().to(history.device)).float()
    items = items / (items.norm(dim=-1, keepdim=True) + 1e-8)
    items = items.masked_fill(~valid.unsqueeze(-1), 0)
    # Each new item adds its dot products with all preceding items exactly once.
    previous = items.cumsum(dim=1) - items
    pair_sum = (items * previous).sum(dim=-1).cumsum(dim=1)
    count = valid.cumsum(dim=1)
    pairs = count * (count - 1) // 2
    similarity = pair_sum / pairs.clamp_min(1)  # S_1 = 0 in the training archive
    div = -1.0 - similarity
    values = torch.cat((returns[..., :2].to(history.device), div.unsqueeze(-1)), dim=-1)
    return values.masked_fill(~valid.unsqueeze(-1), 0)

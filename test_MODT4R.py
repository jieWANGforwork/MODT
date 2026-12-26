"""Evaluate local checkpoints or import recommend() for an individual batch."""
from __future__ import annotations

from torch import Tensor

if __package__:
    from .MODT4R import MODT
    from .src.evaluate_mo import score_next
else:
    from MODT4R import MODT
    from src.evaluate_mo import score_next


def recommend(model: MODT, history: Tensor, returns: Tensor, *, dataset: str, k: int,
              alpha: float = 1.0, div_scale: float = 1.0, div_embeddings: Tensor | None = None,
              use_prepared_div: bool = False):
    """Return item IDs and scores in descending order, both shaped [B, k]."""
    if not 1 <= k <= model.item_num:
        raise ValueError("k must lie within the item catalog")
    scores = score_next(model, history, returns, dataset=dataset, alpha=alpha, div_scale=div_scale,
                        div_embeddings=div_embeddings, use_prepared_div=use_prepared_div)
    values, indices = scores.topk(k, dim=-1, sorted=True)
    return indices, values


if __name__ == "__main__":
    if __package__:
        from .src.cli import evaluate_main
    else:
        from src.cli import evaluate_main
    evaluate_main(MODT)

"""Joint paper objective and Adam updates on replay data or caller-supplied batches."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from inspect import signature
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from .dataset import DATA_ROOT, ReplayDataset
from .util import TrainingBatch

if TYPE_CHECKING:
    from ..MODT4R import MODT


class ReturnWeights(NamedTuple):
    """Loss coefficients in the same order as the three model inputs."""
    acc: float = 1.0
    nov: float = 1.0
    div: float = 1.0


class Losses(NamedTuple):
    total: Tensor
    user: Tensor
    action: Tensor
    returns: Tensor


def training_batches(samples: Dataset | None = None, *, dataset: str, shuffle: bool,
                     batch_size: int = 256, data_root=DATA_ROOT, aligned_returns_dir=None) -> DataLoader:
    """Shuffle entire (history, returns, next_item) rows."""
    if samples is None:
        samples = ReplayDataset(dataset, data_root=data_root,
                                aligned_returns_dir=aligned_returns_dir)
    elif aligned_returns_dir is not None or data_root != DATA_ROOT:
        raise ValueError("Specify either prepared samples or replay paths")
    if isinstance(samples, ReplayDataset) and samples.dataset != dataset:
        raise ValueError("Replay and requested datasets disagree")
    return DataLoader(samples, batch_size=batch_size, shuffle=shuffle)


def _item_ce(head: nn.Linear, features: Tensor, labels: Tensor) -> Tensor:
    """Exact full-catalog CE. Bound the number of logits kept live on LFM."""
    def project(x, y):
        return F.cross_entropy(head(x), y, reduction="none")

    rows = max(1, (16 * 1024 * 1024) // head.out_features)
    if features.size(0) <= rows:
        return project(features, labels)
    # Recompute only the final linear projection and CE during backpropagation.
    options = {"use_reentrant": False} if "use_reentrant" in signature(checkpoint).parameters else {}
    return torch.cat([
        checkpoint(project, x, y, **options) if torch.is_grad_enabled() and x.requires_grad
        else project(x, y)
        for x, y in zip(features.split(rows), labels.split(rows))
    ])


def objective(model: MODT, batch: TrainingBatch, *, beta: float,
              weights: ReturnWeights = ReturnWeights()) -> Losses:
    out = model(batch.history, batch.returns, batch.next_item)
    user = _item_ce(model.s_fc, out.user_state, batch.next_item).mean()
    mask = out.valid
    lengths = mask.sum(dim=1)
    if not mask.any():
        zero = user.new_zeros(())
        return Losses(user, user, zero, zero)

    # Apply 1/T per trajectory, then average the nonempty trajectories.
    def average(values):
        sums = values.new_zeros(mask.shape).masked_scatter(mask, values).sum(dim=1)
        return (sums / lengths.clamp_min(1)).sum() / (lengths > 0).sum()

    action = average(_item_ce(
        model.DT.predict_action, out.action_states[mask], out.actions[mask],
    ))
    # Sum the three squared errors, without an extra division by three.
    squared = (out.predicted_returns[mask] - out.returns[mask]).square()
    regression = average((squared * squared.new_tensor(weights)).sum(dim=-1))
    total = user + action
    if beta != 0:
        total = total + beta * regression
    return Losses(total, user, action, regression)


def train(model: MODT, batches: Iterable[TrainingBatch], *, beta: float,
          learning_rate: float, interval: int, validate: Callable[[MODT, int], None],
          weights: ReturnWeights = ReturnWeights(), drop_after: int | None = None,
          late_dropout: float | None = None) -> int:
    """Consume an explicit stream of updates. The caller controls its duration."""
    if interval <= 0:
        raise ValueError("The checkpoint interval must be positive")
    if (drop_after is None) != (late_dropout is None):
        raise ValueError("Specify both drop_after and late_dropout or neither")
    if drop_after is not None and (drop_after < 0 or not 0 <= late_dropout < 1):
        raise ValueError("Invalid dropout schedule")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    device = model.item_embeddings.weight.device
    step = 0
    model.train()
    for step, batch in enumerate(batches, 1):
        if drop_after is not None and step == drop_after + 1:
            for layer in model.modules():
                if isinstance(layer, nn.Dropout):
                    layer.p = late_dropout
        batch = TrainingBatch(*(x.to(device) for x in batch))
        optimizer.zero_grad(set_to_none=True)
        losses = objective(model, batch, beta=beta, weights=weights)
        if not torch.isfinite(losses.total):
            raise FloatingPointError(f"Nonfinite training loss at update {step}")
        losses.total.backward()
        optimizer.step()
        if step % interval == 0:
            model.eval()
            try:
                with torch.no_grad():
                    validate(model, step)
            finally:
                model.train()
    return step

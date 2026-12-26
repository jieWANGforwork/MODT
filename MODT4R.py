"""MODT4R model. The caller supplies item histories and all three return channels."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

if __package__:
    from .models.MoTrans import MultiobjectiveDecisionTransformer
    from .models.SASRecModules import MultiHeadAttention, PositionwiseFeedForward
    from .src.settings import HISTORY_SIZE
    from .src.util import align_inputs
else:
    from models.MoTrans import MultiobjectiveDecisionTransformer
    from models.SASRecModules import MultiHeadAttention, PositionwiseFeedForward
    from src.settings import HISTORY_SIZE
    from src.util import align_inputs


class Trajectory(NamedTuple):
    user_state: Tensor          # [B, D] at the last observed item
    action_states: Tensor       # [B, T, D] before the corresponding action
    predicted_returns: Tensor   # [B, T, 3]
    actions: Tensor             # [B, T]
    returns: Tensor             # [B, T, 3]
    valid: Tensor               # [B, T]
    last: Tensor                # [B]


class MODT(nn.Module):
    state_size = HISTORY_SIZE
    hidden_size = 64

    def __init__(self, item_num: int, *, dropout: float, inner_size: int,
                 n_head: int = 1, activation: str = "relu"):
        super().__init__()
        if item_num <= 0 or inner_size <= 0 or n_head <= 0 or self.hidden_size % n_head:
            raise ValueError("Invalid catalog size, GPT inner size or head count")
        self.item_num = item_num
        d = self.hidden_size
        self.item_embeddings = nn.Embedding(item_num + 1, d, padding_idx=item_num)
        self.positional_embeddings = nn.Embedding(self.state_size, d)
        nn.init.normal_(self.item_embeddings.weight[:-1], 0, 0.01)
        nn.init.normal_(self.positional_embeddings.weight, 0, 0.01)

        self.emb_dropout = nn.Dropout(dropout)
        self.ln_1 = nn.LayerNorm(d)
        self.ln_2 = nn.LayerNorm(d)
        self.ln_3 = nn.LayerNorm(d)
        self.mh_attn = MultiHeadAttention(d, num_heads=1, dropout_rate=dropout)
        self.feed_forward = PositionwiseFeedForward(d, d, dropout)
        self.s_fc = nn.Linear(d, item_num)
        self.DT = MultiobjectiveDecisionTransformer(
            d, item_num, self.state_size, inner_size=inner_size, dropout=dropout,
            n_head=n_head, activation=activation,
        )

    def user_trans(self, history: Tensor, valid: Tensor) -> Tensor:
        pos = torch.arange(history.size(1), device=history.device)
        items = self.item_embeddings(history) * self.hidden_size ** 0.5
        seq = self.emb_dropout(items + self.positional_embeddings(pos))
        seq = seq.masked_fill(~valid.unsqueeze(-1), 0)
        attended = self.mh_attn(self.ln_1(seq), seq, valid)
        states = self.ln_3(self.feed_forward(self.ln_2(attended)))
        return states.masked_fill(~valid.unsqueeze(-1), 0)

    def forward(self, history: Tensor, returns: Tensor,
                next_item: Tensor | None = None) -> Trajectory:
        actions, returns, valid, last = align_inputs(
            history, returns, next_item, self.item_num, self.state_size,
        )
        states = self.user_trans(history, valid)
        rows = torch.arange(history.size(0), device=history.device)
        returns = returns.to(dtype=states.dtype)
        action_states, predicted_returns = self.DT(
            states, self.item_embeddings(actions), returns, valid,
        )
        return Trajectory(states[rows, last], action_states, predicted_returns,
                          actions, returns, valid, last)

    def forward_eval(self, history: Tensor, returns: Tensor) -> tuple[Tensor, Tensor]:
        """Project only the final states to the full catalog. No target argument."""
        out = self(history, returns)
        rows = torch.arange(history.size(0), device=history.device)
        user = self.s_fc(out.user_state)
        action = self.DT.predict_action(out.action_states[rows, out.last])
        return user, action


def main():
    if __package__:
        from .src.cli import train_main
    else:
        from src.cli import train_main
    train_main(MODT)


if __name__ == "__main__":
    main()

"""UserTrans blocks adapted from the copied SASRec modules."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_in, d_hid, dropout):
        super().__init__()
        self.w_1 = nn.Conv1d(d_in, d_hid, 1)
        self.w_2 = nn.Conv1d(d_hid, d_in, 1)
        self.layer_norm = nn.LayerNorm(d_in)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        output = self.w_2(F.relu(self.w_1(x.transpose(1, 2))))
        return self.layer_norm(self.dropout(output.transpose(1, 2)) + x)


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout_rate):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("Head width must be integral")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.linear_q = nn.Linear(hidden_size, hidden_size)
        self.linear_k = nn.Linear(hidden_size, hidden_size)
        self.linear_v = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, queries, keys, valid):
        batch, steps, dim = queries.shape

        def heads(x):
            return x.reshape(batch, steps, self.num_heads, self.head_dim).transpose(1, 2)

        q = heads(self.linear_q(queries))
        k = heads(self.linear_k(keys))
        v = heads(self.linear_v(keys))
        scores = (q @ k.transpose(-1, -2)) * self.head_dim ** -0.5
        # Layer-normalized queries can sum to zero for real items.
        # Only the original item IDs determine which positions are valid.
        causal = torch.ones(steps, steps, dtype=torch.bool, device=keys.device).tril()
        allowed = causal & valid[:, None, None, :]
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1).masked_fill(~allowed, 0)
        output = (self.dropout(weights) @ v).transpose(1, 2).reshape(batch, steps, dim)
        return (queries + output).masked_fill(~valid.unsqueeze(-1), 0)

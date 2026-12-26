"""Five input tokens per step, as in the MODT4R architecture figure."""

import torch
from torch import nn
from transformers import GPT2Config

from .model import TrajectoryModel
from .trajectory_gpt2 import GPT2Model


class MultiobjectiveDecisionTransformer(TrajectoryModel):
    tokens_per_step = 5

    def __init__(self, state_dim, act_dim, max_length, *, inner_size, dropout,
                 n_head, activation):
        super().__init__(state_dim, act_dim, max_length)
        context = max_length * self.tokens_per_step
        config = GPT2Config(
            vocab_size=1, n_embd=state_dim, n_ctx=context, n_positions=context,
            n_layer=1, n_head=n_head, n_inner=inner_size,
            activation_function=activation, embd_pdrop=dropout,
            resid_pdrop=dropout, attn_pdrop=dropout, use_cache=False,
        )
        # The copied trajectory GPT does not add a second position embedding.
        self.transformer = GPT2Model(config)
        self.embed_timestep = nn.Embedding(max_length, state_dim)
        # R_o * E_o, with no additive bias on the input side.
        self.embed_return_acc = nn.Linear(1, state_dim, bias=False)
        self.embed_return_nov = nn.Linear(1, state_dim, bias=False)
        self.embed_return_div = nn.Linear(1, state_dim, bias=False)
        self.embed_ln = nn.LayerNorm(state_dim)

        self.predict_acc = nn.Linear(state_dim, 1)
        self.predict_nov = nn.Linear(state_dim, 1)
        self.predict_div = nn.Linear(state_dim, 1)
        self.predict_action = nn.Linear(state_dim, act_dim)

    def forward(self, states, action_embeddings, returns, valid):
        batch, steps, dim = states.shape
        time = self.embed_timestep(torch.arange(steps, device=states.device))
        acc, nov, div = returns.split(1, dim=-1)
        tokens = torch.stack((
            states, self.embed_return_acc(acc), self.embed_return_nov(nov),
            self.embed_return_div(div), action_embeddings,
        ), dim=2)
        tokens = self.embed_ln(tokens + time[None, :, None, :])
        mask = valid.repeat_interleave(self.tokens_per_step, dim=1)
        hidden = self.transformer(
            inputs_embeds=tokens.flatten(1, 2), attention_mask=mask,
            return_dict=True,
        ).last_hidden_state.reshape(batch, steps, self.tokens_per_step, dim)
        # Each target comes from the preceding token. The action at t is
        # visible to future steps only, never to its own prediction.
        hidden = hidden.masked_fill(~valid[:, :, None, None], 0)
        predicted_returns = torch.cat((
            self.predict_acc(hidden[:, :, 0]),
            self.predict_nov(hidden[:, :, 1]),
            self.predict_div(hidden[:, :, 2]),
        ), dim=-1)
        # Delay full-catalog projection until the caller selects positions.
        return hidden[:, :, 3], predicted_returns

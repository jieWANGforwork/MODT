"""Small in-memory regression cases. No dataset or checkpoint is read."""

import unittest

import torch
from torch.nn import functional as F

if __package__ and "." in __package__:
    from ..MODT4R import MODT
    from ..src.diversity import initial_returns
    from ..src.evaluate_mo import score_next
    from ..src.train import ReturnWeights, objective
    from ..src.util import TrainingBatch, stack_returns
else:
    from MODT4R import MODT
    from src.diversity import initial_returns
    from src.evaluate_mo import score_next
    from src.train import ReturnWeights, objective
    from src.util import TrainingBatch, stack_returns


class PaperStructure(unittest.TestCase):
    def setUp(self):
        self.model = MODT(9, dropout=0.0, inner_size=32).eval()
        self.history = torch.tensor([[0, 1, 2, 9]])
        self.returns = torch.arange(self.history.numel() * 3, dtype=torch.float32).view(1, -1, 3)
        self.returns[:, -1] = 0

    def test_action_alignment_and_no_current_target_leak(self):
        a = self.model(self.history, self.returns, torch.tensor([3]))
        b = self.model(self.history, self.returns, torch.tensor([4]))
        blank = self.model(self.history, self.returns)
        self.assertEqual(a.actions.tolist(), [[1, 2, 3, 9]])
        self.assertEqual(blank.actions.tolist(), [[1, 2, 9, 9]])
        for other in (b, blank):
            torch.testing.assert_close(a.action_states, other.action_states)
            torch.testing.assert_close(a.predicted_returns, other.predicted_returns)

    def test_causal_prefix_and_return_order(self):
        original = self.model(self.history, self.returns)
        changed = self.model(torch.tensor([[0, 1, 7, 9]]), self.returns)
        torch.testing.assert_close(original.action_states[:, :2], changed.action_states[:, :2])
        for j in range(3):
            values = self.returns.clone()
            values[:, 1, j] += 7
            other = self.model(self.history, values)
            torch.testing.assert_close(original.predicted_returns[:, 1, :j + 1],
                                       other.predicted_returns[:, 1, :j + 1])

    def test_padding_singleton_and_full_context(self):
        x = torch.tensor([[0, 1, 2] + [9] * 7])
        r = F.pad(self.returns, (0, 0, 0, 6), value=float("nan"))
        scores = score_next(self.model, x, r, dataset="lfm1w", alpha=0.2)
        user, action = self.model.forward_eval(self.history, self.returns)
        self.assertEqual(scores.shape, (1, 9))
        torch.testing.assert_close(scores, action + 0.2 * user)
        self.assertEqual(stack_returns(*self.returns.split(1, -1)).shape, (1, 4, 3))

    def test_return_reduction_and_zero_beta(self):
        batch = TrainingBatch(self.history, self.returns, torch.tensor([3]))
        out = self.model(*batch)
        expected = (out.predicted_returns[0, :3] - self.returns[0, :3]).square().sum() / 3
        losses = objective(self.model, batch, beta=0.6)
        torch.testing.assert_close(losses.returns, expected)
        torch.testing.assert_close(losses.total, losses.user + losses.action + 0.6 * expected)
        zero = objective(self.model, batch, beta=0.0)
        torch.testing.assert_close(zero.total, zero.user + zero.action)

    def test_weighted_objective_is_ordered_by_channel(self):
        batch = TrainingBatch(self.history, self.returns, torch.tensor([3]))
        result = self.model(*batch)
        mse = (result.predicted_returns[result.valid] - result.returns[result.valid]).square().mean(0)
        for i in range(3):
            weights = ReturnWeights(*[float(i == j) for j in range(3)])
            loss = objective(self.model, batch, beta=1, weights=weights)
            torch.testing.assert_close(loss.returns, mse[i])

    def test_empty_history_does_not_invent_an_action(self):
        batch = TrainingBatch(torch.full_like(self.history, 9), self.returns, torch.tensor([2]))
        losses = objective(self.model, batch, beta=0.8)
        self.assertTrue(torch.isfinite(losses.total))
        torch.testing.assert_close(losses.total, losses.user)

    def test_initial_div_uses_observed_prefix_only(self):
        embeddings = torch.tensor([[1., 0.], [0.6, 0.8], [-1., 0.]])
        history = torch.tensor([[0, 1, 2, 3], [0, 1, 0, 3], [3, 3, 3, 3]])
        supplied = self.returns.expand(3, -1, -1).clone()
        before = supplied.clone()
        values = initial_returns(history, supplied, item_num=3,
                                 div_embeddings=embeddings)
        torch.testing.assert_close(supplied, before)
        torch.testing.assert_close(values[:2, :, :2], supplied[:2, :, :2])
        # S_1=0, S_2=0.6. A change at position three cannot change either prefix.
        expected = torch.tensor([[-1., -1.6, -1. + 1. / 3., 0.],
                                 [-1., -1.6, -1. - 2.2 / 3., 0.]])
        torch.testing.assert_close(values[:2, :, 2], expected)
        self.assertTrue((values[2] == 0).all())

    def test_score_next_defaults_to_initial_div(self):
        embeddings = torch.eye(self.model.item_num)
        expected = self.returns.clone()
        expected[:, :3, 2] = -1.
        for dataset in ("rc15", "retail_rocket"):
            prepared = score_next(self.model, self.history, expected, dataset=dataset,
                                  use_prepared_div=True)
            for channels in (self.returns, self.returns[..., :2]):
                actual = score_next(self.model, self.history, channels, dataset=dataset,
                                    div_embeddings=embeddings)
                torch.testing.assert_close(actual, prepared)

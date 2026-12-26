"""Small deterministic checks for ranking, prefix alignment and session boundaries."""
import unittest

import numpy as np
import torch

if __package__ and "." in __package__:
    from ..src.evaluate_mo import prefix_inputs, session_metrics
else:
    from src.evaluate_mo import prefix_inputs, session_metrics


class SessionEvaluation(unittest.TestCase):
    def test_all_metrics_share_the_same_ranked_lists(self):
        top = np.stack([np.arange(20), np.arange(1, 21), np.arange(20)])
        sessions = np.array([7, 7, 100])
        tail = np.arange(24) >= 10
        scores = session_metrics(top, np.array([0, 2, 19]), sessions, tail)
        self.assertEqual(len(scores), 10)
        self.assertAlmostEqual(scores["HR@10"], 2 / 3)
        self.assertEqual(scores["HR@20"], 1)
        self.assertAlmostEqual(scores["NDCG@10"], (1 + 1 / np.log2(3)) / 3)
        self.assertAlmostEqual(scores["NDCG@20"], (1 + 1 / np.log2(3) + 1 / np.log2(21)) / 3)
        for k in (5, 10, 20):
            self.assertAlmostEqual(scores[f"CVd@{k}"], (k + 1) / len(tail))
            self.assertAlmostEqual(scores[f"CVn@{k}"], max(0, k + 1 - 10) / tail.sum())

    def test_event_is_not_visible_until_next_prefix(self):
        items = np.arange(9)
        sessions = np.arange(9) // 5
        tail = np.arange(12) % 2 == 0
        h, r = prefix_inputs(items, sessions, tail, width=3, novelty="max")
        self.assertTrue((h[[0, 5]] == len(tail)).all())
        self.assertTrue((r[[0, 5]] == 0).all())
        self.assertEqual(h[4].tolist(), items[1:4].tolist())
        items[3] += 1
        new_h, new_r = prefix_inputs(items, sessions, tail, width=3, novelty="max")
        self.assertTrue(torch.equal(h[:4], new_h[:4]))
        self.assertTrue(torch.equal(r[:4], new_r[:4]))
        self.assertFalse(torch.equal(r[4], new_r[4]))

    def test_reject_noncontiguous_sessions(self):
        with self.assertRaisesRegex(ValueError, "contiguous"):
            prefix_inputs(np.arange(3), np.array([1, 2, 1]), np.ones(3, dtype=bool))

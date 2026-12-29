"""LFM event windows, observed returns and the command-line workflow."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ and "." in __package__:
    from ..MODT4R import MODT
    from ..src.cli import _events, evaluate_main, train_main
    from ..src.evaluate_mo import prefix_inputs
    from ..src.events import LFMReplay
else:
    from MODT4R import MODT
    from src.cli import _events, evaluate_main, train_main
    from src.evaluate_mo import prefix_inputs
    from src.events import LFMReplay


class LFMEvents(unittest.TestCase):
    def setUp(self):
        self.events = pd.DataFrame({
            "session_id": [8, 8, 8, 8, 8, 9, 9],
            "item_id": [0, 1, 0, 2, 1, 1, 0],
            "timestamp": [1, 1, 2, 3, 4, 1, 2],
        })
        self.tail = np.array([False, True, True])
        self.vectors = torch.eye(3)

    def test_observed_returns_and_rolling_window(self):
        samples = LFMReplay(self.events, self.tail, self.vectors, width=3)
        h, _ = prefix_inputs(self.events.item_id.to_numpy(), self.events.session_id.to_numpy(),
                             self.tail, width=3)
        self.assertTrue(torch.equal(h, samples.history))
        self.assertEqual(samples[4].history.tolist(), [1, 0, 2])
        self.assertEqual(samples[4].next_item.item(), 1)
        self.assertEqual(samples[4].returns[:, 0].tolist(), [3, 2, 1])
        self.assertEqual(samples[4].returns[:, 1].tolist(), [2, 2, 1])
        # In [0, 1, 0, 2] one of six pairs matches, compared with one
        # of three pairs in its final observed prefix [0, 1, 0].
        np.testing.assert_allclose(samples[3].returns[:, 2], [1 / 6, 1 / 6, -1 / 6])
        self.assertEqual(samples[5].history.tolist(), [3, 3, 3])
        self.assertFalse(samples[5].returns.any())
        self.assertEqual(samples[6].returns[:, 1].tolist(), [0, 0, 0])

    def test_invalid_events(self):
        for key, value, message in (("item_id", 3, "item ID"),
                                    ("session_id", 9, "contiguous"),
                                    ("timestamp", -1, "chronological")):
            with self.subTest(key=key):
                events = self.events.copy()
                events.loc[2, key] = value
                with self.assertRaisesRegex(ValueError, message):
                    LFMReplay(events, self.tail, self.vectors)

    def test_prepared_split_and_ambiguous_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.events.to_pickle(root / "sampled_train.df")
            pd.testing.assert_frame_equal(_events(root, "lfm1w", "train"), self.events)
            (root / "sampled_train.csv").touch()
            with self.assertRaisesRegex(ValueError, "Ambiguous split"):
                _events(root, "lfm1w", "train")

    def test_csv_training_and_split_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = self.events.rename(columns={"session_id": "userId", "item_id": "itemId"})
            data.to_csv(root / "sampled_train.csv", index=False)
            np.save(root / "less_items.npy", np.array([1, 2]))
            np.save(root / "vectors.npy", np.eye(24, dtype=np.float32))
            args = ["--dataset", "lfm1w", "--data_path", str(root), "--item_num", "24",
                    "--models_path", str(root / "models"), "--device", "cpu", "--inner_size", "16"]
            with contextlib.redirect_stdout(io.StringIO()):
                train_main(MODT, args + ["--steps", "1"])
            for split in ("val", "test"):
                path = root / f"sampled_{split}.csv"
                data.to_csv(path, index=False)
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    evaluate_main(MODT, args + ["--split", split, "--novelty", "max",
                                               "--lambda", "-0.5", "--h", "-1"])
                result = json.loads(output.getvalue())
                self.assertEqual(result["split"], split)
                expected = {f"{name}@{k}" for name in ("HR", "NDCG") for k in (10, 20)}
                expected.update(f"{name}@{k}" for name in ("CVd", "CVn") for k in (5, 10, 20))
                self.assertEqual(set(result["metrics"]), expected)
                path.unlink()

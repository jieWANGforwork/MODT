"""File-to-batch regression cases with tiny, synthetic replay rows."""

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
    from ..src.cli import evaluate_main, train_main
    from ..src.dataset import ReplayDataset
    from ..src.train import training_batches
    from ..src.util import TrainingBatch, align_inputs
else:
    from MODT4R import MODT
    from src.cli import evaluate_main, train_main
    from src.dataset import ReplayDataset
    from src.train import training_batches
    from src.util import TrainingBatch, align_inputs


class ReplayAlignment(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "rc15"
        self.folder.mkdir()
        self.pad = 30
        self.sequences = [
            ([], 1), ([1], 2), ([1, 2, 3], 4), (list(range(9)), 9),
            (list(range(10)), 10), ([2, 2], 2),
        ]
        rows = []
        flags = []
        self.targets = []
        for history, target in self.sequences:
            nxt = (history + [target])[-10:]
            rows.append(dict(
                state=self.padded(history), len_state=max(len(history), 1), action=target,
                next_state=self.padded(nxt), len_next_states=len(nxt),
            ))
            flags.append([int(x in {2, 3, 9}) for x in self.padded(nxt)])
            self.targets.append(target)
        pd.DataFrame(rows).to_pickle(self.folder / "replay_buffer.df")
        pd.DataFrame({"item_id": self.targets}).to_pickle(self.folder / "sampled_train.df")
        pd.DataFrame({"item_num": [self.pad], "state_size": [10]}).to_pickle(
            self.folder / "data_statis.df")
        flags = np.array(flags)
        self.nov = flags[:, ::-1].cumsum(axis=1)[:, ::-1]
        self.acc = np.arange(len(rows) * 10).reshape(len(rows), 10)
        self.div = self.acc * 0.125 - 1
        np.save(self.folder / "nov_poss_train.npy", flags)
        self.write_returns(self.folder, self.nov)

    def padded(self, values):
        return list(values) + [self.pad] * (10 - len(values))

    def write_returns(self, path, nov):
        for key, values in zip(("acc", "nov", "div"), (self.acc, nov, self.div)):
            np.save(path / f"{key}_rtgs_train.npy", values)

    def test_file_to_model_alignment(self):
        batches = training_batches(dataset="rc15", data_root=self.root, shuffle=False)
        batch = next(iter(batches))
        self.assertIsInstance(batch, TrainingBatch)
        actions, rtg, valid, _ = align_inputs(*batch, self.pad, 10)
        self.assertEqual(rtg.dtype, torch.float32)
        for i, (history, target) in enumerate(self.sequences):
            expected = history[1:] + [target] if history else []
            self.assertEqual(actions[i].tolist(), self.padded(expected))
            self.assertEqual(valid[i].sum().item(), len(expected))
            self.assertTrue((rtg[i, len(expected):] == 0).all())
            for j in range(len(expected)):
                nov = sum(item in {2, 3, 9} for item in expected[j:])
                self.assertEqual(rtg[i, j].tolist(), [self.acc[i, j], nov, self.div[i, j]])
        np.testing.assert_array_equal(np.load(self.folder / "nov_rtgs_train.npy"), self.nov)

    def test_already_aligned_inputs_are_preserved(self):
        other = self.root / "aligned"
        other.mkdir()
        expected = self.nov.copy()
        expected[2] = [2, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        self.write_returns(other, expected)
        data = ReplayDataset("rc15", data_root=self.root, aligned_returns_dir=other)
        self.assertEqual(data[2].returns[:3, 1].tolist(), [2, 1, 0])

    def test_reject_shifted_file_order(self):
        pd.DataFrame({"item_id": self.targets[::-1]}).to_pickle(self.folder / "sampled_train.df")
        with self.assertRaisesRegex(ValueError, "sampled_train"):
            ReplayDataset("rc15", data_root=self.root)

    def test_train_then_evaluate_in_temporary_directory(self):
        out = self.root / "snapshots"
        events = pd.DataFrame({"item_id": self.targets, "session_id": np.arange(len(self.targets)) // 3})
        events["timestamp"] = pd.date_range("2000-01-01", periods=len(events), freq="s",
                                            tz="UTC").astype(str)
        np.save(self.folder / "less_items.npy", np.arange(self.pad // 2))
        embedding = self.root / "vectors.npy"
        np.save(embedding, np.eye(self.pad, dtype=np.float32))
        args = ["--dataset", "rc15", "--data_path", str(self.folder), "--models_path", str(out),
                "--batch_size", "4", "--inner_size", "16", "--device", "cpu"]
        with contextlib.redirect_stdout(io.StringIO()):
            train_main(MODT, args + ["--steps", "2", "--drop_after", "1", "--late_dropout", "0"])
        expected = {
            "HR@10", "NDCG@10", "HR@20", "NDCG@20",
            "CVd@5", "CVn@5", "CVd@10", "CVn@10", "CVd@20", "CVn@20",
        }
        for split in ("val", "test"):
            with self.subTest(split=split):
                events.to_pickle(self.folder / f"sampled_{split}.df")
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    evaluate_main(MODT, args + ["--split", split, "--div_embeddings", str(embedding)])
                result = json.loads(output.getvalue())
                self.assertEqual(result["checkpoint"], "modt4r_2iter.pth")
                self.assertEqual(result["split"], split)
                self.assertEqual(set(result["metrics"]), expected)
                self.assertTrue(np.isfinite(list(result["metrics"].values())).all())

    def test_detect_double_shift(self):
        wrong = self.nov.copy()
        wrong[2, :-1] = self.nov[2, 1:]
        self.write_returns(self.folder, wrong)
        with self.assertRaisesRegex(ValueError, "Nov"):
            ReplayDataset("rc15", data_root=self.root)

    def test_div_uses_observed_terminal_during_training(self):
        averages = np.full_like(self.div, -1.0)
        self.div.fill(-1.0)
        for i, (history, _) in enumerate(self.sequences):
            length = len(history)
            if length:
                scores = np.linspace(0.6, 0.2, length)
                averages[i, :length] = scores
                self.div[i, :length] = scores[-1] - np.r_[0., scores[:-1]]
        np.save(self.folder / "div_avgsim_train.npy", averages)
        self.write_returns(self.folder, self.nov)
        data = ReplayDataset("rc15", data_root=self.root)
        torch.testing.assert_close(data[2].returns[:3, 2], torch.tensor([0.2, -0.4, -0.2]))
        self.div[2, 1] *= -1
        self.write_returns(self.folder, self.nov)
        with self.assertRaisesRegex(ValueError, "Div must equal"):
            ReplayDataset("rc15", data_root=self.root)

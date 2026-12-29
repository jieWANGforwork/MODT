"""Train with MODT4R.py and score with test_MODT4R.py. Both support --help.

Point --data_path at a trusted, local data directory. Training reads
data_statis.df, sampled_train.df, replay_buffer.df and the three return
channels through ReplayDataset. Supply --aligned_returns_dir for channels
already aligned to actions. Use --models_path for a fresh run directory.

Evaluation uses sampled_val.df or sampled_test.df, the catalog statistics,
long-tail IDs, frozen item embeddings and a local --checkpoint. Select
--split val when tuning. With no checkpoint argument the last step is used.
For comparable runs, supply the same architecture arguments to both commands.
"""
from __future__ import annotations

import argparse
import json
import random
from inspect import signature
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .dataset import DATA_ROOT, ReplayDataset
from .evaluate_mo import evaluate
from .events import LFMReplay
from .settings import DATASETS, HISTORY_SIZE
from .train import ReturnWeights, train, training_batches


def _parser(description):
    parser = argparse.ArgumentParser(description=description, epilog=(
        "For lfm1w, place sampled_<split>.csv in --data_path with userId, itemId and "
        "timestamp columns in chronological order per user. Use zero-based item IDs, "
        "the same --item_num across splits, --tail_path and --div_embeddings. "
        "The training split supplies all three returns. Prepared replay data can "
        "also be used with --aligned_returns_dir during training."
    ))
    parser.add_argument("--dataset", choices=DATASETS, default="retail_rocket")
    parser.add_argument("--data_path", type=Path, help="Trusted folder with the selected split")
    parser.add_argument("--item_num", type=int, help="LFM catalog size when data_statis.df is absent")
    parser.add_argument("--tail_path", type=Path, help="Local long-tail IDs (.npy or trusted pickle)")
    parser.add_argument("--div_embeddings", type=Path, help="Frozen item vectors (.npy or tensor)")
    parser.add_argument("--trust_embedding_module", action="store_true",
                        help="Allow unpickling a trusted legacy embedding module")
    parser.add_argument("--models_path", type=Path, help="Local checkpoint directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--inner_size", type=int, default=512)
    parser.add_argument("--n_head", type=int, default=1)
    parser.add_argument("--activation_function", default="relu")
    parser.add_argument("--dropout_rate", "--dropout", type=float, default=0.1)
    parser.add_argument("--eval_iter", type=int, default=10000, help="Snapshot interval in steps")
    return parser


def _paths(parser, args):
    if args.batch_size < 1 or args.eval_iter < 1:
        parser.error("batch_size and eval_iter must be positive")
    data = args.data_path or DATA_ROOT / args.dataset
    if args.item_num is not None and (args.dataset != "lfm1w" or args.item_num < 1):
        parser.error("--item_num requires lfm1w and a positive catalog size")
    if not (data / "data_statis.df").is_file():
        if args.item_num is None or getattr(args, "aligned_returns_dir", None) is not None:
            parser.error("Provide data_statis.df or use --item_num with LFM events")
    return data, args.models_path or Path("checkpoints") / args.dataset


def _catalog(data, args):
    path = data / "data_statis.df"
    if not path.is_file():
        return args.item_num, HISTORY_SIZE
    stats = pd.read_pickle(path).iloc[0]
    catalog = int(stats["item_num"])
    if args.item_num is not None and args.item_num != catalog:
        raise ValueError("--item_num disagrees with data_statis.df")
    return catalog, int(stats["state_size"])


def _events(data, dataset, split):
    path = data / f"sampled_{split}.df"
    if dataset == "lfm1w":
        csv_path = path.with_suffix(".csv")
        if csv_path.is_file() and path.is_file():
            raise ValueError(f"Ambiguous split: provide only one of {path.name} and {csv_path.name}")
        if not path.is_file():
            columns = ["userId", "itemId", "timestamp"]
            events = pd.read_csv(csv_path, usecols=columns)
            return events.rename(columns={"userId": "session_id", "itemId": "item_id"})
    return pd.read_pickle(path)


def _resources(args, data, directory, catalog):
    name = "less_popular_items.pkl" if args.dataset == "retail_rocket" else "less_items.npy"
    tail = _tail_mask(args.tail_path or data / name, catalog)
    path = directory / "gru_embedding.pt"
    if args.dataset == "lfm1w" and (data / "vectors.npy").is_file():
        path = data / "vectors.npy"
    vectors = _read_embeddings(args.div_embeddings or path, args.trust_embedding_module)
    # The original LFM GRU vocabulary appends three special tokens after the items.
    if args.dataset == "lfm1w" and len(vectors) == catalog + 3:
        vectors = vectors[:catalog]
    return tail, vectors


def _network(cls, args, item_num):
    return cls(item_num, dropout=args.dropout_rate, inner_size=args.inner_size,
               n_head=args.n_head, activation=args.activation_function).to(args.device)


def train_main(cls, argv=None):
    parser = _parser("Train MODT4R on replay data or indexed LFM sampled_train.csv events")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps", type=int, help="Override epochs with an exact update budget")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1.0, help="Return loss multiplier")
    parser.add_argument("--acc_weight", type=float, default=1.0)
    parser.add_argument("--nov_weight", type=float, default=1.0)
    parser.add_argument("--div_weight", type=float, default=1.0)
    parser.add_argument("--drop_after", type=int)
    parser.add_argument("--late_dropout", type=float)
    parser.add_argument("--aligned_returns_dir", type=Path,
                        help="Folder with returns already aligned to the actions")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    data, directory = _paths(parser, args)
    if args.epochs < 1 or (args.steps is not None and args.steps < 1):
        parser.error("epochs and steps must be positive")
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    if args.dataset == "lfm1w" and args.aligned_returns_dir is None:
        catalog, width = _catalog(data, args)
        events = _events(data, args.dataset, "train")
        tail, vectors = _resources(args, data, directory, catalog)
        samples = LFMReplay(events, tail, vectors, width)
        del events, tail, vectors
    else:
        if args.tail_path or args.div_embeddings or args.trust_embedding_module or args.item_num:
            parser.error("Replay training reads the prepared channels from disk")
        samples = ReplayDataset(args.dataset, data_root=data,
                                aligned_returns_dir=args.aligned_returns_dir)
    loader = training_batches(samples, dataset=args.dataset, shuffle=True, batch_size=args.batch_size)
    model = _network(cls, args, samples.item_num)
    steps = args.steps or args.epochs * len(loader)
    epochs = (steps + len(loader) - 1) // len(loader)
    batches = (batch for _ in range(epochs) for batch in loader)
    directory.mkdir(parents=True, exist_ok=True)

    def save(network, step):
        path = directory / f"modt4r_{step}iter.pth"
        with path.open("xb") as handle:
            torch.save(network.state_dict(), handle)
        print(f"Saved {path}", flush=True)

    done = train(model, islice(batches, steps), beta=args.beta, learning_rate=args.lr,
                 weights=ReturnWeights(args.acc_weight, args.nov_weight, args.div_weight),
                 interval=args.eval_iter, validate=save, drop_after=args.drop_after,
                 late_dropout=args.late_dropout)
    if done % args.eval_iter:
        save(model, done)


def _load_tensor_file(path):
    # Older PyTorch releases only support trusted local pickle checkpoints.
    options = {"weights_only": True} if "weights_only" in signature(torch.load).parameters else {}
    return torch.load(path, map_location="cpu", **options)


def _read_embeddings(path, trust_module=False):
    if path.suffix == ".npy":
        values = torch.from_numpy(np.load(path, allow_pickle=False))
    elif trust_module:
        # Explicit opt-in for legacy nn.Embedding objects from a trusted source.
        kw = {"weights_only": False} if "weights_only" in signature(torch.load).parameters else {}
        values = torch.load(path, map_location="cpu", **kw)
        if isinstance(values, torch.nn.Embedding):
            values = values.weight.detach()
    else:
        values = _load_tensor_file(path)
    if isinstance(values, dict):
        values = values["weight"]
    if not isinstance(values, torch.Tensor) or values.ndim != 2 or not torch.isfinite(values).all():
        raise ValueError("Provide a finite matrix of frozen item embeddings")
    return values.float()


def _tail_mask(path, catalog):
    ids = (np.load(path, allow_pickle=False) if path.suffix == ".npy"
           else np.asarray(pd.read_pickle(path)))
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= catalog or len(np.unique(ids)) != len(ids)):
        raise ValueError("Expected unique in-catalog long-tail item IDs")
    mask = np.zeros(catalog, dtype=bool)
    mask[ids] = True
    return mask


def _checkpoints(parser, args, directory):
    if args.checkpoint is not None:
        if args.start_step is not None or args.end_step is not None:
            parser.error("Pass one checkpoint or a range, not both")
        return [args.checkpoint]
    if args.start_step is not None or args.end_step is not None:
        start = args.start_step if args.start_step is not None else 1
        end = args.end_step if args.end_step is not None else start + 1
        if start < 1 or end <= start:
            parser.error("Use a positive start_step and an exclusive, larger end_step")
        return [directory / f"modt4r_{i * args.eval_iter}iter.pth" for i in range(start, end)]
    files = {}
    for path in directory.glob("modt4r_*iter.pth"):
        step = path.stem[len("modt4r_"):-len("iter")]
        if step.isdigit() and path.is_file():
            files[int(step)] = path
    if not files:
        parser.error("Specify --checkpoint or a --models_path with local checkpoints")
    return [files[max(files)]]


def evaluate_main(cls, argv=None):
    parser = _parser("Evaluate MODT4R on an ordered local session split")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--start_step", type=int, help="First checkpoint index")
    parser.add_argument("--end_step", type=int, help="Exclusive last checkpoint index")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--alpha", type=float, default=1.0, help="Weight of the UserTrans logits")
    parser.add_argument("--div_scale", "--lambda", type=float, default=1.0,
                        help="Multiplier for the diversity return")
    parser.add_argument("--acc_offset", "--h", type=int, default=0,
                        help="Offset for each valid accuracy return")
    parser.add_argument("--novelty", choices=("max", "off", "threshold"), default="threshold")
    parser.add_argument("--epsilon", type=float, default=0.2)
    args = parser.parse_args(argv)
    data, directory = _paths(parser, args)
    paths = _checkpoints(parser, args, directory)
    catalog, width = _catalog(data, args)
    events = _events(data, args.dataset, args.split)
    tail, embeddings = _resources(args, data, directory, catalog)
    model = _network(cls, args, catalog)
    for path in paths:
        state = _load_tensor_file(path)
        model.load_state_dict(state.get("model", state), strict=True)
        metrics = evaluate(model, events, tail, embeddings, dataset=args.dataset,
                           batch_size=args.batch_size, width=width,
                           alpha=args.alpha, acc_offset=args.acc_offset, div_scale=args.div_scale,
                           novelty=args.novelty, epsilon=args.epsilon)
        print(json.dumps({"checkpoint": path.name, "split": args.split, "metrics": metrics}))

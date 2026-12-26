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
from .settings import DATASETS
from .train import ReturnWeights, train, training_batches


def _parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", choices=DATASETS, default="retail_rocket")
    parser.add_argument("--data_path", type=Path,
                        help="Trusted folder with data_statis.df and the selected split")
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
    if not (data / "data_statis.df").is_file():
        parser.error("Provide --data_path with the local data_statis.df file")
    return data, args.models_path or Path("checkpoints") / args.dataset


def _network(cls, args, item_num):
    return cls(item_num, dropout=args.dropout_rate, inner_size=args.inner_size,
               n_head=args.n_head, activation=args.activation_function).to(args.device)


def train_main(cls, argv=None):
    parser = _parser("Train MODT4R using a local replay buffer and three return channels")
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
    parser.add_argument("--tail_path", type=Path, help="Local long-tail IDs (.npy or trusted pickle)")
    parser.add_argument("--div_embeddings", type=Path, help="Frozen item vectors (.npy or tensor)")
    parser.add_argument("--trust_embedding_module", action="store_true",
                        help="Allow unpickling a trusted legacy embedding module")
    parser.add_argument("--alpha", type=float, default=1.0, help="Weight of the UserTrans logits")
    parser.add_argument("--div_scale", type=float, default=1.0)
    parser.add_argument("--acc_offset", type=int, default=0)
    parser.add_argument("--novelty", choices=("max", "off", "threshold"), default="threshold")
    parser.add_argument("--epsilon", type=float, default=0.2)
    args = parser.parse_args(argv)
    data, directory = _paths(parser, args)
    paths = _checkpoints(parser, args, directory)
    stats = pd.read_pickle(data / "data_statis.df").iloc[0]
    catalog = int(stats["item_num"])
    events = pd.read_pickle(data / f"sampled_{args.split}.df")
    name = "less_popular_items.pkl" if args.dataset == "retail_rocket" else "less_items.npy"
    tail = _tail_mask(args.tail_path or data / name, catalog)
    embeddings = _read_embeddings(args.div_embeddings or directory / "gru_embedding.pt",
                                  args.trust_embedding_module)
    model = _network(cls, args, catalog)
    for path in paths:
        state = _load_tensor_file(path)
        model.load_state_dict(state.get("model", state), strict=True)
        metrics = evaluate(model, events, tail, embeddings, dataset=args.dataset,
                           batch_size=args.batch_size, width=int(stats["state_size"]),
                           alpha=args.alpha, acc_offset=args.acc_offset, div_scale=args.div_scale,
                           novelty=args.novelty, epsilon=args.epsilon)
        print(json.dumps({"checkpoint": path.name, "split": args.split, "metrics": metrics}))

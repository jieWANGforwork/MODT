# MODT4R: Multi-Objective Decision Transformer for Recommendation

Research code accompanying the paper **"Beyond Accuracy: Decision Transformers for Reward-Driven Multi-Objective Recommendations"**, published in *IEEE Transactions on Knowledge and Data Engineering* (TKDE), 2025.

[Paper (DOI)](https://doi.org/10.1109/TKDE.2025.3582506) · [Open-access manuscript](https://eprints.gla.ac.uk/357379/) · [IEEE Xplore](https://ieeexplore.ieee.org/document/11072516)

## Overview

MODT4R formulates multi-objective sequential recommendation as supervised sequence modelling. It targets three objectives:

- **Accuracy**: recommend the next item in an interaction sequence.
- **Novelty**: promote items from the long tail of the training distribution.
- **Diversity**: promote items that differ from a user's previous interactions.

The implementation has two principal components:

1. **User State Transformer (UserTrans)** encodes the ordered item history.
2. **Multi-objective Transformer (MoTrans)** uses the state, previous action, and cumulative accuracy, novelty, and diversity returns to predict actions.

For a detailed definition of the objectives, return construction, and inference-time trade-offs, see the paper.

> [!IMPORTANT]
> This repository currently contains the model, training, and evaluation source code only. It does **not** include raw or processed datasets, preprocessing scripts, pretrained checkpoints, auxiliary evaluation artefacts, fixed random seeds, or the exact configurations used to produce the paper's tables. A clone of this repository alone is therefore not sufficient to reproduce the published results.

## Repository layout

```text
.
├── MODT4R.py                 # Model wrapper and training entry point
├── test_MODT4R.py            # Checkpoint evaluation entry point (not a unit test)
├── conda_env.yml             # Historical Conda environment
├── data/
│   └── README.md             # Placeholder; processed data are not included
├── models/
│   ├── MoTrans.py            # Multi-objective Decision Transformer
│   ├── SASRecModules.py      # UserTrans attention and feed-forward blocks
│   ├── model.py              # Base trajectory-model interface
│   └── trajectory_gpt2.py    # GPT-2 backbone used by MoTrans
└── src/
    ├── evaluate_mo.py        # Ranking, coverage, novelty, and repetition metrics
    └── util.py               # Data loading and utility functions
```

## Environment

The supplied environment file describes the historical software stack used by this code:

- Python 3.8.5
- PyTorch 1.8.1
- Transformers 4.5.1
- NumPy 1.20.3
- CUDA Toolkit 10.x
- Weights & Biases 0.9.1

Create the environment from the repository root:

```bash
conda env create --file conda_env.yml
conda activate decision-transformer-rec
python -m pip install setproctitle
```

`setproctitle` is imported by both entry points but is not listed in `conda_env.yml`. Pandas is also required and is normally supplied by the `anaconda` metapackage in that file.

### Hardware assumption

The current entry points assume an NVIDIA CUDA device. `MODT4R.py` sets `CUDA_VISIBLE_DEVICES=0`, while `test_MODT4R.py` sets it to `3`; both then query the name of CUDA device 0 unconditionally. Adjust those source-level device selections for your machine before running. The current scripts do not support CPU-only execution without a small code change.

## Data preparation

The paper reports experiments on RC15, RetailRocket, and LFM-1b. The training CLI in this snapshot accepts `rc15` and `retail_rocket`; the evaluation CLI additionally accepts `lfm`. Dataset downloading and preprocessing are not included, so users must construct the processed artefacts described below while respecting the original datasets' terms.

Paths are joined by direct string concatenation in the current code. Always pass `--data_path` and `--models_path` with a trailing `/`, and create the checkpoint directory before training.

### Training artefacts

Place the following files in the directory supplied through `--data_path`:

| File | Required content |
| --- | --- |
| `data_statis.df` | Pickled pandas DataFrame whose first row contains `state_size` and `item_num`. |
| `replay_buffer.df` | Pickled pandas DataFrame with `state`, `len_state`, `action`, `next_state`, `len_next_states`, `is_buy`, and `is_done`. |
| `acc_rtgs_train.npy` | Accuracy-return sequences aligned row-for-row with `replay_buffer.df`. |
| `nov_rtgs_train.npy` | Novelty-return sequences aligned row-for-row with `replay_buffer.df`. |
| `div_rtgs_train.npy` | Diversity-return sequences aligned row-for-row with `replay_buffer.df`. |

The loader expects `state` and `next_state` to be fixed-length integer sequences and each return file to provide a return value per sequence position. Item IDs are assumed to be contiguous in `[0, item_num - 1]`; `item_num` itself is used as the padding ID. The architecture and paper configuration use sequences of length 10, and the hard-coded MoTrans context supports at most 10 interaction positions.

Although `is_buy` and `is_done` are loaded, the current training loss does not use them.

### Evaluation artefacts

Evaluation additionally expects:

| Location | File | Required content |
| --- | --- | --- |
| Data directory | `sampled_test.df` | Pickled pandas DataFrame with timestamp-ordered `session_id` and `item_id` rows. |
| Data directory | `less_popular_items.pkl` | Pickled collection of long-tail item IDs used to construct novelty returns. |
| Data directory | `less_items.npy` | NumPy array of long-tail item IDs used by the coverage calculation for normal user-supplied paths. |
| Model directory | `gru_embedding.pt` | Serialized embedding module expected by the evaluation entry point. |
| Model directory | `embs_sims.npy` | Item-by-item similarity matrix indexed by the processed item IDs. |
| Model directory | `modt4r_<step>iter.pth` | Model state dictionary written by the training script. |

The alternative `evaluate_m3_acce` helper in `src/evaluate_mo.py` is not called by the provided entry point. It requires additional precomputed `test_*.npy` arrays if used directly.

> [!WARNING]
> Pandas pickle files, Python pickle files, and PyTorch `.pt`/`.pth` files can execute code while loading. Only use artefacts from trusted sources.

## Training

The following is an illustrative RetailRocket run, not a claim of exact paper reproduction:

```bash
export MODT_DATA_DIR=/absolute/path/to/processed/retail_rocket
export MODT_MODEL_DIR=/absolute/path/to/modt4r_checkpoints
mkdir -p "${MODT_MODEL_DIR}"

python MODT4R.py \
  --dataset retail_rocket \
  --data_path "${MODT_DATA_DIR}/" \
  --models_path "${MODT_MODEL_DIR}/" \
  --lr 0.001 \
  --eval_iter 10000 \
  --epochs 20 \
  --batch_size 256 \
  --hidden_factor 64 \
  --embed_dim 128 \
  --n_layer 1 \
  --n_head 1 \
  --dropout_rate 0.1 \
  --dropout 0.1 \
  --loss_type preds
```

`--data_path`, `--models_path`, `--lr`, and `--eval_iter` have `None` defaults in the parser but are required in practice. The example learning rate is only a valid starting point; it is not identified as the tuned value for every dataset.

Checkpoints are written every `eval_iter` optimizer steps as:

```text
<models_path>/modt4r_<step>iter.pth
```

### Loss modes

| `--loss_type` | Objective used by the current implementation |
| --- | --- |
| `preds` (default) | UserTrans next-item cross-entropy plus MoTrans action cross-entropy. |
| `act_preds` | MoTrans action cross-entropy only. |
| `rew_preds` | Both action losses plus mean-squared error for the three predicted returns. |

`--hidden_factor` controls the item and transformer hidden width. In the current code, `--embed_dim` controls the MoTrans feed-forward inner width through `n_inner = 4 * embed_dim`. `hidden_factor` must be divisible by `n_head`.

## Evaluation

The intended checkpoint-range interface is:

```bash
python test_MODT4R.py \
  --dataset retail_rocket \
  --data_path "${MODT_DATA_DIR}/" \
  --models_path "${MODT_MODEL_DIR}/" \
  --eval_iter 10000 \
  --start_step 1 \
  --end_step 2 \
  --hidden_factor 64 \
  --embed_dim 128 \
  --n_layer 1 \
  --n_head 1 \
  --epsilon 0.2
```

The end step is exclusive. With the values above, only `modt4r_10000iter.pth` is selected.

### Reported metrics

The evaluation helper prints:

- Hit Rate and NDCG at 5, 10, and 20;
- catalogue coverage at 1, 5, 10, and 20;
- long-tail-item coverage at 1, 5, 10, and 20; and
- average within-session recommendation repetitions at 5, 10, and 20.

The scalar returned as `val_metrics` is the sum of HR and NDCG over the three cut-offs; inspect the printed values for the individual metrics.

### Known evaluation blockers in this snapshot

The evaluation command is **not runnable as committed** without resolving the following source inconsistencies:

1. `test_MODT4R.py` imports `src.utils`, but the repository contains `src/util.py`.
2. `MODT.forward_eval` returns `(supervised_output, last_preds)`, while `evaluate_m3` treats the return value as one score tensor. The repository does not specify the inference-time score combination needed to resolve that mismatch.
3. `--avg_sim` and the loaded `gru_embedding.pt` are passed into `evaluate_m3`, but they do not affect the active evaluation path.

These issues are documented rather than silently patched here because choosing the score combination changes the evaluated method. Consult the paper and verify the intended inference configuration before reporting results.

## Reproducibility notes

- Keep the item-ID mapping identical across the replay buffer, test sessions, long-tail sets, embedding module, similarity matrix, and checkpoints.
- Preserve interaction order within each `session_id` in `sampled_test.df`.
- Ensure every reward array has the same number of rows and sequence length as `replay_buffer.df`.
- Record the full command, selected checkpoint, dataset preprocessing, hardware, and package versions for every result.
- The scripts do not set random seeds, so repeated training runs are not guaranteed to be bitwise identical.
- Paper hyperparameters and dataset construction details should be taken from the published article; CLI defaults alone should not be interpreted as the complete paper configuration.

## Citation

If this repository or the associated method is useful in your research, please cite:

```bibtex
@article{wang2025beyond,
  author  = {Wang, Jie and Karatzoglou, Alexandros and Arapakis, Ioannis and Jose, Joemon M. and Ge, Xuri},
  title   = {Beyond Accuracy: Decision Transformers for Reward-Driven Multi-Objective Recommendations},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  year    = {2025},
  volume  = {37},
  number  = {9},
  pages   = {5004--5016},
  doi     = {10.1109/TKDE.2025.3582506}
}
```

## Acknowledgements

MODT4R builds on the [Decision Transformer](https://arxiv.org/abs/2106.01345) formulation. The GPT-2 implementation in `models/trajectory_gpt2.py` retains the upstream OpenAI, Hugging Face, and NVIDIA copyright and Apache 2.0 notice.

## License

No repository-level license file is included in this snapshot. Consequently, the repository should not be described as MIT-licensed, and no general permission to use, modify, or redistribute the code is granted by the repository as published. The licensing terms of the article and third-party code are separate from the licensing of this repository.

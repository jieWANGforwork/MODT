# Data preparation

Supply your own local files. The commands read the directory passed to `--data_path`, or `data/<dataset>` by default. The supported dataset names are `lfm1w`, `rc15` and `retail_rocket`. Use a separate folder for each dataset and a separate `--models_path` for each run.

## LFM-1b week

Start with indexed listening events for the chosen week. Keep users in separate train, validation and test groups. Group each user's events contiguously in chronological order and preserve the order of ties. Assign each track one integer index in `[0, item_num)` and use the same mapping in every split, the embedding matrix and the long-tail list.

```text
lfm1w/
  sampled_train.csv
  sampled_val.csv
  sampled_test.csv
  less_items.npy
  vectors.npy
```

Every CSV needs a header and these columns. Additional columns are ignored.

| Column | Meaning |
| --- | --- |
| `userId` | User ID identifying a sequence, with no missing values |
| `itemId` | Zero-based integer track index |
| `timestamp` | Event time, numeric or parseable as a date and time |

Pass the shared catalog size with `--item_num`. Never infer it from the largest index in one split. Only the split needed by the command is read. A prepared `sampled_<split>.df` can replace its CSV when it follows the event table schema below. Keep one format per split.

[Training](../src/events.py) uses up to ten previous tracks for each target. It constructs accuracy, novelty and diversity returns in action order from the observed training sequence. [Inference](../src/evaluate_mo.py) builds its prefix without the current target. Neither command needs a separate replay buffer for this CSV workflow.

## Shared item resources

- `--tail_path` selects a one-dimensional array of distinct, in-range long-tail item IDs. The default is `less_items.npy` for LFM-1b and RC15, and `less_popular_items.pkl` for RetailRocket. A numeric NumPy file works for all three. Record how the list was defined. For a new split, determine popularity using training events only and keep the list fixed for evaluation.
- `--div_embeddings` selects a finite matrix of frozen item vectors. Use a numeric `.npy` array of shape `[item_num, embedding_dim]` with row i corresponding to item i. LFM-1b also accepts a zero padding row at the end. The LFM default is `vectors.npy` in the data directory when present. Otherwise the loader looks for `gru_embedding.pt` in the model directory. A PyTorch tensor or a state dictionary with a `weight` entry is supported.
- Use only trusted files for pandas pickles, PyTorch checkpoints and legacy embedding modules. Loading a serialized embedding module requires explicit `--trust_embedding_module`. Do not use this option for untrusted downloads.

## RC15 and RetailRocket replay data

Set `--dataset rc15` or `--dataset retail_rocket`. The following `.df` files are pickled pandas DataFrames. For replay training and evaluation, `data_statis.df` supplies `item_num` and `state_size` in the first row. The history width T must be between 1 and 10. Use the same width across splits.

| File | Required contents |
| --- | --- |
| `sampled_train.df` | One `item_id` per training event, in replay row order |
| `sampled_val.df`, `sampled_test.df` | Ordered events with `session_id` and `item_id`. Include `timestamp` to check chronology |
| `replay_buffer.df` | Columns `state`, `len_state`, `action`, `next_state` and `len_next_states` |
| `acc_rtgs_train.npy`, `nov_rtgs_train.npy`, `div_rtgs_train.npy` | Numeric returns of shape `[N, T]` or `[N, T, 1]`, one row per training event |

Each `state` contains previous item IDs, right-padded with `item_num`. The scalar `action` equals that row's training item. Append the action and keep the last T items to form `next_state`, padding on the right if needed. Lengths count real items. An empty history may use a declared length of zero or one.

The legacy layout stores novelty returns on `next_state`. The [replay loader](../src/dataset.py) shifts short histories to align the actions. Optional `nov_poss_train.npy` and `div_avgsim_train.npy` enable consistency checks. If all three channels are already action-aligned, pass their directory through `--aligned_returns_dir` to avoid shifting novelty a second time. This prepared replay option also works for LFM-1b with the same statistics, event and replay tables.

When evaluating, supply the frozen vectors and long-tail IDs described above. The checkpoint architecture, catalog mapping and item resources must match the training run.

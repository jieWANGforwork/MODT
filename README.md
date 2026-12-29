# MODT4R

Multi-objective Decision Transformers for sequential recommendation. The model conditions the next-item prediction on accuracy, novelty and diversity returns.

[Beyond Accuracy: Decision Transformers for Reward-Driven Multi-Objective Recommendations](https://ieeexplore.ieee.org/abstract/document/11072516) · IEEE Transactions on Knowledge and Data Engineering, 2025

## Installation

Use Python 3.11. The [Conda environment](conda_env.yml) pins the runtime packages and installs PyTorch from PyPI.

```bash
conda env create -f conda_env.yml
conda activate decision-transformer-rec
python -m unittest discover -v
```

For a CPU-only Linux environment, use a fresh Python 3.11 virtual environment and install the CPU wheel first.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.2.6 pandas==2.3.3 transformers==4.57.6
python -m unittest discover -v
```

For other accelerator builds, select a compatible [PyTorch wheel](https://pytorch.org/get-started/previous-versions/). The tests use synthetic data and run without a GPU. No pretrained language model is downloaded.

## Training and evaluation

Prepare [the input files](data/README.md) for `lfm1w`, `rc15` or `retail_rocket`. Run the following commands from the repository root. For LFM-1b, set `DATA_DIR` to the folder containing the indexed splits, long-tail IDs and vectors. Set `ITEM_COUNT` to the size of the shared catalog and `RUN_DIR` to a fresh checkpoint directory.

```bash
python MODT4R.py --dataset lfm1w --data_path "$DATA_DIR" \
  --item_num "$ITEM_COUNT" --models_path "$RUN_DIR"

python test_MODT4R.py --dataset lfm1w --data_path "$DATA_DIR" \
  --item_num "$ITEM_COUNT" --models_path "$RUN_DIR" --split val

python test_MODT4R.py --dataset lfm1w --data_path "$DATA_DIR" \
  --item_num "$ITEM_COUNT" --checkpoint "$CHECKPOINT" --split test
```

Training writes `modt4r_<step>iter.pth`. Without `--checkpoint`, evaluation uses the highest numbered step in the run directory. Select a checkpoint and inference options on validation data, set `CHECKPOINT` to that file, and keep the same model architecture and inference options for testing.

The evaluation command accepts `--alpha` for the user score weight, `--lambda` (alias `--div_scale`) for the diversity multiplier, `--h` (alias `--acc_offset`) for the accuracy offset and `--novelty` for the novelty rule. See `python MODT4R.py --help` and `python test_MODT4R.py --help` for all options. The defaults provide a starting point and are not tuned dataset settings.

## Metrics

[Evaluation](src/evaluate_mo.py) ranks the full catalog once per event. The first event in each session has an empty history. All ten metrics use prefixes of the same ranked list.

| Metric | Cutoffs | Definition |
| --- | --- | --- |
| HR | 10, 20 | Fraction of events with the target in the top K |
| NDCG | 10, 20 | Mean discounted gain for the single target item |
| CVd | 5, 10, 20 | Fraction of catalog items recommended at least once |
| CVn | 5, 10, 20 | Fraction of the supplied long-tail set recommended at least once |

## Citation

```bibtex
@article{wang2025beyond,
  title={Beyond Accuracy: Decision Transformers for Reward-Driven Multi-Objective Recommendations},
  author={Wang, Jie and Karatzoglou, Alexandros and Arapakis, Ioannis and Jose, Joemon M and Ge, Xuri},
  journal={IEEE Transactions on Knowledge and Data Engineering},
  year={2025},
  publisher={IEEE}
}
```

## Acknowledgments and license

This work builds on [Decision Transformer](https://arxiv.org/abs/2106.01345). Original MODT code is distributed under the [MIT License](LICENSE). The adapted [GPT-2 implementation](models/trajectory_gpt2.py) retains its upstream copyright notices and is covered by the [Apache License 2.0](LICENSES/Apache-2.0.txt). Datasets and external embeddings are not included.

# MODT4R: Multi-Objective Decision Transformer for Recommendations

**Paper:** [Beyond Accuracy: Decision Transformers for Reward-Driven Multi-Objective Recommendations](https://ieeexplore.ieee.org/abstract/document/11072516)

---

## 📖 Overview

MODT4R implements a novel multi-objective decision transformer framework for sequential recommendation systems. This work leverages decision transformers to optimize multiple objectives simultaneously, including accuracy, diversity, and novelty in recommendations.

### Main Scripts

- [MODT4R.py](MODT4R.py) trains the model.
- [test_MODT4R.py](test_MODT4R.py) evaluates a trained model on the validation or test split.

---

## 🛠️ Environment Setup

### Prerequisites

- Python 3.8.5
- CUDA 10+ (for GPU support)
- Anaconda/Miniconda

### Installation

```bash
conda env create -f conda_env.yml
conda activate decision-transformer-rec
```

---

## 📊 Evaluation Metrics

- Hit rate (HR@K) and normalized discounted cumulative gain (NDCG@K)
- Catalog coverage (CVd@K)
- Long-tail item coverage (CVn@K)

---

## 📝 Citation

```bibtex
@article{wang2025beyond,
  title={Beyond Accuracy: Decision Transformers for Reward-Driven Multi-Objective Recommendations},
  author={Wang, Jie and Karatzoglou, Alexandros and Arapakis, Ioannis and Jose, Joemon M and Ge, Xuri},
  journal={IEEE Transactions on Knowledge and Data Engineering},
  year={2025},
  publisher={IEEE}
}
```

---

## 🤝 Acknowledgments

This work builds upon several foundational works:

- [Decision Transformer](https://arxiv.org/abs/2106.01345) - Offline RL with transformers

---


---

## 📄 License

This project is released under the MIT License. See `LICENSE` file for details.

---



## MODT4R: XXX</sub>


This repo contains model definitions, training configurations, training/sampling code and evaluation code for our paper XXX. 


We
XXX.

## Setup

We provide an [`environment.yml`](environment.yml) file that can be used to create a Conda environment.
If an error occurs, please configure the environment according to your own situation. This document only provides the necessary installation.

```bash
conda env create -f environment.yml
conda activate MODT
```

## Training: PDiT

We provide a training script for PDiT in [`train_PDiT.py`](train_PDiT.py). 

```bash
python train_PDiT.py --config ./configs/PDiT/train.yaml

```


## License
All rights reserved.

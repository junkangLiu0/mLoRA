# mLoRA: LoRA-based Continual Learning

This repository contains the mLoRA implementation organized following the code structure of [LoDA: Task-Driven Subspace Decomposition for Knowledge Sharing and Isolation in LoRA-based Continual Learning (ICML 2026)](https://github.com/HHHLF/LoDA_ICML2026).

## Dataset preparation

- Set `data_path` in the corresponding configuration under [exps/mlora](./exps/mlora/).
- **CIFAR-100** is downloaded automatically when needed.
- **ImageNet-R**, **ImageNet-A**, and **CUB-200**: follow the dataset preparation instructions in [PILOT: A Pre-Trained Model-Based Continual Learning Toolbox](https://github.com/sun-hailong/LAMDA-PILOT).
- The ImageNet-A configurations use `./data/imagenet-a` by default. Update this path to match your local dataset location.

## Environment

We recommend creating a clean Python environment before running this project. The refactored mLoRA implementation was checked with Python 3.10 and PyTorch 2.0.1.

```bash
conda create -n mlora python=3.10 -y
conda activate mlora
pip install --upgrade pip
pip install -r requirements.txt
```

The network uses a pretrained ViT-B/16 checkpoint. Make sure the pretrained weights are accessible in your environment before starting training.

## Train

Run the following commands from the repository root. The argument `--device "0"` specifies the GPU ID used for training.

### ImageNet-A (20 Tasks)

```bash
python main.py --device "0" --config ./exps/mlora/imga20.json
```

### ImageNet-A (50 Tasks)

```bash
python main.py --device "0" --config ./exps/mlora/imga50.json
```

### ImageNet-R (20 Tasks)

```bash
python main.py --device "0" --config ./exps/mlora/imgr20.json
```

### CIFAR-100 (10 Tasks)

```bash
python main.py --device "0" --config ./exps/mlora/cifar100.json
```

### CUB-200 (20 Tasks)

```bash
python main.py --device "0" --config ./exps/mlora/cub20.json
```


Explicit generalized or non-whitening initialization recipes take precedence over `RRS`. For implementation details and compatibility notes, see [mLoRA code documentation](./docs/mlora.md).

## Code structure

| File | Description |
| --- | --- |
| [methods/mlora.py](./methods/mlora.py) | Incremental training, evaluation, classifier alignment, and spectrum recording |
| [models/network_mlora.py](./models/network_mlora.py) | Vision Transformer wrapper and per-task cosine classifiers |
| [models/decomposed_mlora.py](./models/decomposed_mlora.py) | LoRA factors, attention, task switching, and merging |
| [utils/mlora_initialization.py](./utils/mlora_initialization.py) | Whitening, generalized covariance, and non-whitening input bases |
| [utils/mlora_optim.py](./utils/mlora_optim.py) | Optimizer and learning-rate scheduler construction |
| [exps/mlora](./exps/mlora/) | Dataset and task configurations |
| [tests/test_mlora_refactor.py](./tests/test_mlora_refactor.py) | CPU regression tests for initialization and two-task training |

The default mLoRA merge adds the scaled S-branch update directly to the backbone. Historical statistics retain the original accumulation policy. Existing configuration fields and checkpoint parameter names are preserved.

## Validation

Run the focused CPU tests without downloading pretrained weights or datasets:

```bash
python -m unittest discover -s tests -p 'test_mlora_refactor.py'
```

All six focused tests passed. In addition, 20 configurations were compared against the implementation before refactoring, each over two tasks. Model weights, historical statistics, inference outputs, and random-number states matched exactly. These checks use a small CPU backbone; they are not full ImageNet-A benchmark results.

The focused tests use a small CPU backbone and do not require datasets or
pretrained checkpoints. Full benchmark training requires the prepared data and
pretrained ViT weights.

## Project layout

```text
mLoRA/
├── README.md
├── requirements.txt
├── main.py
├── trainer.py
├── muon.py / muonp.py / sam.py
├── exps/mlora/
├── methods/
├── models/
├── utils/
├── docs/
└── tests/
```

The package contains the entry point, trainer, backbone utilities, mLoRA modules,
and configurations. Extract it, install the requirements, prepare the datasets,
and run the commands above from the extracted `mLoRA` directory.

The supplied CIFAR-100 configuration is included unchanged as both
[exps/mlora/cifar100.json](./exps/mlora/cifar100.json) and
[exps/mlora/file_cifar100.json](./exps/mlora/file_cifar100.json).
It runs seeds 1993, 1996, and 1997 with Muon and auxiliary SGD, an auxiliary
learning rate of 0.005, a main learning rate of 0.0001, rank 64, and CA/GAO disabled.

```bash
python main.py --device "0" --config ./exps/mlora/file_cifar100.json
```

The supplied configuration only replaces the CIFAR-100 preset. Other dataset
configurations retain their existing hyperparameters.


## Acknowledgements

We acknowledge the following projects for their code and resources:

- [LoDA](https://github.com/HHHLF/LoDA_ICML2026)
- [PILOT: A Pre-Trained Model-Based Continual Learning Toolbox](https://github.com/sun-hailong/LAMDA-PILOT)

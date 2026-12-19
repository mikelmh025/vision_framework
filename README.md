# Vision experiments in PyTorch

Train an image classifier on a long-tailed version of CIFAR-10. Change the class distribution, loss or backbone in YAML and compare runs in TensorBoard.

## Run a quick check

```sh
python -m pip install -r requirements.txt
python smoke_test.py
```

This trains ResNet-18 for two batches on synthetic 32 × 32 images and runs evaluation. It uses temporary logs and needs no dataset or pretrained weights. The accuracy on random inputs has no benchmark meaning.

## Train on CIFAR-10

```sh
python main.py --config configs/default.yaml
tensorboard --logdir results
```

Run from the repository root. The first run downloads CIFAR-10 and ImageNet weights. The default configuration uses 100 epochs and a target ratio of 0.1 between the last and first classes. The loop checks both the epoch limit and any positive `global_iteration` limit at epoch boundaries. Each run saves its configuration, logs and periodic checkpoints under `results/`.

For a short run on real data, use [default_debug.yaml](configs/cifar10/default_debug.yaml). To start from random weights, set `model.pretrained` to `false`.

## Design an experiment

| Change | Where to start |
| --- | --- |
| Class imbalance | Set `train.imbalance_factor` in [the base configuration](configs/default.yaml). Try 1.0 and 0.1 with the same seeds. |
| Architecture | [Model factory](models/model_factory.py) |
| Objective | [Loss functions](loss_factory.py) and [training loops](train_loops) |
| Optimization | [Optimizers and schedules](optimizer_factory.py) |

The experimental DROPS loop also needs `cvxpy`. Clothing1M++ uses separate local data and split files. See [its configuration](configs/clothing1mpp/default.yaml) before running.

# Vision experiments in PyTorch

[**Preview the class distribution**](https://mikelmh025.github.io/Minghao-web-page/projects/#balance)

Train an image classifier on a long-tailed version of CIFAR-10. Change the class distribution, loss or backbone in YAML and compare runs in TensorBoard.

## Run a quick check

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python smoke_test.py
```

The tests check splits, sampling and evaluation. The smoke test trains ResNet-18 for two batches on synthetic 32 × 32 images and runs evaluation. It uses temporary logs and needs no dataset or pretrained weights. The accuracy on random inputs has no benchmark meaning.

## Train on CIFAR-10

```sh
python main.py --config configs/default.yaml
tensorboard --logdir results
```

Run from the repository root. The first run downloads CIFAR-10 and ImageNet weights. The default configuration uses 100 epochs and a target ratio of 0.1 between the last and first classes. The default loop stops after the requested epochs or a positive `global_iteration` step limit, whichever comes first. Each run saves its configuration, logs and periodic checkpoints under `results/`.

For a short run on real data, use [default_debug.yaml](configs/cifar10/default_debug.yaml). To start from random weights, set `model.pretrained` to `false`.

## Train on your own images

Create matching class folders in `datasets/photos/train/` and `datasets/photos/test/`, for example `cat/` and `dog/` inside both. Edit [configs/custom.yaml](configs/custom.yaml) to set the paths and `num_classes`, then run the following command.

```sh
python main.py --config configs/custom.yaml
```

The example trains one epoch from scratch. It reserves 20% of the training folder for validation, keeping at least one training image per class. For a separate validation folder set `data.val_dir` with the same class names. Only training uses random crops and flips. Validation and test images use deterministic resizing and normalization.

Set `train.imbalance_factor` to 1 to retain all training samples. Smaller positive values apply an exponential cap in class order, keeping at least one image per present class. Enable `train.imbalance_is_upsampling` to sample with replacement up to the largest retained class count.

## Design an experiment

| Change | Where to start |
| --- | --- |
| Class imbalance | Set `train.imbalance_factor` in [the base configuration](configs/default.yaml). Try 1.0 and 0.1 with the same seeds. |
| Architecture | [Model factory](models/model_factory.py) |
| Objective | [Loss functions](loss_factory.py) and [training loops](train_loops) |
| Optimization | [Optimizers and schedules](optimizer_factory.py) |

The experimental DROPS loop also needs `cvxpy`. Clothing1M++ uses separate local data and split files. See [its configuration](configs/clothing1mpp/default.yaml) before running.

"""Run a full CIFAR-shaped training and evaluation pass without downloads."""
import random
import tempfile
from unittest.mock import patch

import numpy as np
import torch

import main
from datasets import CIFAR10
import utils


def synthetic_data(root, train, transform, download):
    dataset = CIFAR10.__new__(CIFAR10)
    dataset.transform = transform
    dataset.target_transform = None
    dataset.data = np.random.default_rng(42).integers(
        0, 256, (20, 32, 32, 3), dtype=np.uint8
    )
    dataset.targets = list(range(10)) * 2
    return dataset


if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    config = utils.load_config("configs/default.yaml")
    config["model"]["pretrained"] = False
    config["train"].update(epochs=1, batch_size=10, num_workers=0, train_size=0.8, global_iteration=100,
                           imbalance_factor=1, train_on_full=True, print_every=1)
    config["test"].update(batch_size=10, num_workers=0)
    with tempfile.TemporaryDirectory() as tmp, patch("datasets.CIFAR10", synthetic_data):
        config["general"].update(save_root=tmp, save_model_dir=tmp)
        main.main(config)

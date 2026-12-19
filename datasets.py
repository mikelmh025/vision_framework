"""Data splits, image transforms and class sampling for supervised classification."""

import copy
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder, MNIST


def get_loaders(config, full_package):
    print('==> Preparing data..')
    trainset, testset, valset = get_dataset(config, *get_transform(config))
    get_imbalance_loader(config, full_package, trainset)
    train, test = config['train'], config['test']
    train_options = dict(batch_size=train['batch_size'], num_workers=train['num_workers'])
    eval_options = dict(batch_size=test['batch_size'], num_workers=test['num_workers'])
    full_package['trainloader'] = DataLoader(trainset, shuffle=True, **train_options)
    full_package['valloader'] = DataLoader(valset, shuffle=False, **eval_options)
    full_package['testloader'] = DataLoader(testset, shuffle=False, **eval_options)

    if train['loop_type'] == 'peer':
        for key in ('peerloader_x', 'peerloader_y'):
            sampler = RandomSampler(trainset, replacement=True)
            full_package[key] = DataLoader(trainset, sampler=sampler, **train_options)
    return full_package


def _select_rows(dataset, indices):
    """Keep image references, samples and labels aligned, including repeats."""
    if isinstance(dataset, ImageFolder):
        dataset.samples = [dataset.samples[i] for i in indices]
        dataset.imgs = dataset.samples
        dataset.targets = [label for _, label in dataset.samples]
    else:
        dataset.data = dataset.data[indices]
        if torch.is_tensor(dataset.targets):
            dataset.targets = dataset.targets[indices]
        else:
            dataset.targets = np.asarray(dataset.targets)[indices]


def split_train_val(config, trainset):
    """Split by index so a validation transform can be assigned independently."""
    size = config['train']['train_size']
    count = int(size * len(trainset)) if 0 < size < 1 else int(size)
    if not 0 < count < len(trainset):
        raise ValueError('train_size must leave nonempty training and validation sets.')
    order = torch.randperm(len(trainset)).tolist()
    if isinstance(trainset, ImageFolder):
        # Tiny folders can lose a whole class in an unconstrained random split.
        if count < len(trainset.classes):
            raise ValueError('Increase train_size to include each class or supply data.val_dir.')
        first, other = {}, []
        for i in order:
            label = trainset.targets[i]
            if label in first:
                other.append(i)
            else:
                first[label] = i
        order = list(first.values()) + other

    # Only replace the changed attributes. Keep the large source arrays shared
    # until the two indexed subsets have been materialized.
    valset = copy.copy(trainset)
    _select_rows(valset, order[count:])
    if not config['train']['train_on_full']:
        trainset = copy.copy(trainset)
        _select_rows(trainset, order[:count])
    return trainset, valset


def get_imbalance_loader(config, full_package, data_set):
    train = config['train']
    labels = np.asarray(data_set.targets)
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    counts = get_cls_num(labels, train['imbalance_factor'], config['data']['num_classes'])
    selected = get_cls_idx(counts, labels, train['imbalance_is_upsampling'])
    _select_rows(data_set, selected)
    full_package['imbalance_info'] = {
        'samples_per_cls': np.bincount(labels[selected], minlength=len(counts)).tolist(),
        'selected_idx': selected,
    }
    return full_package


def _custom_folders(config, train_transform, test_transform):
    data = config['data']
    keys = ['train_dir', 'test_dir']
    if data.get('val_dir'):
        keys.append('val_dir')
    elif config['train']['train_on_full']:
        raise ValueError('Supply data.val_dir with train_on_full to keep validation independent.')
    paths = [Path(data[key]).resolve() for key in keys]
    if len(set(paths)) != len(paths) or any(a in b.parents for a in paths for b in paths):
        raise ValueError('Use separate, non-nested train_dir, test_dir and val_dir folders.')

    trainset = ImageFolder(paths[0], transform=train_transform)
    if len(trainset.classes) != data['num_classes']:
        raise ValueError(f"data.num_classes must match the {len(trainset.classes)} training folders.")

    def evaluation_set(path):
        dataset = ImageFolder(path, transform=test_transform)
        if dataset.class_to_idx != trainset.class_to_idx:
            raise ValueError(f'Class folders in {path} must match {trainset.classes}.')
        return dataset

    testset = evaluation_set(paths[1])
    if len(paths) == 3:
        valset = evaluation_set(paths[2])
    else:
        trainset, valset = split_train_val(config, trainset)
        valset.transform = test_transform
    return trainset, testset, valset


def get_dataset(config, train_transform, test_transform, download=True):
    data = config['data']
    name = data['dataset_name'].lower()
    if name == 'custom':
        return _custom_folders(config, train_transform, test_transform)
    if name == 'clothing1mpp':
        from loaders.clothing1mpp import Clothing1mPP

        paths = {key: data[key] for key in ('root', 'full_label_json_path', 'split_path')}
        options = dict(image_size=data['image_size'], debug=config['train']['debug'],
                       label_types=data['label_types'])
        trainset = Clothing1mPP(paths, split='train', transform=train_transform, **options)
        options.update(pre_load=trainset.pre_load, transform=test_transform)
        valset = Clothing1mPP(paths, split='val', **options)
        testset = Clothing1mPP(paths, split='test', **options)
        return trainset, testset, valset

    datasets = {'cifar10': CIFAR10, 'cifar100': CIFAR100, 'mnist': MNIST}
    if name not in datasets:
        raise ValueError(f'Unknown dataset {name}. Use cifar10, cifar100, mnist, custom or clothing1mpp.')
    dataset = datasets[name]
    trainset = dataset(root=data['train_dir'], train=True, transform=train_transform, download=download)
    testset = dataset(root=data['test_dir'], train=False, transform=test_transform, download=download)
    trainset, valset = split_train_val(config, trainset)
    valset.transform = test_transform
    return trainset, testset, valset


def get_transform(config):
    data = config['data']
    name = data['dataset_name'].lower()
    size = data['image_size']
    statistics = {
        'cifar10': ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        'cifar100': ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        'mnist': ((0.1307,) * 3, (0.3081,) * 3),
        'clothing1mpp': ((0.6959, 0.6537, 0.6371), (0.3113, 0.3192, 0.3214)),
        'custom': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    }
    if name not in statistics:
        raise ValueError(f'Unknown dataset {name}.')
    common = [transforms.Resize((size, size))]
    augment = [transforms.RandomCrop(size, padding=4)]
    if name == 'mnist':
        common.append(transforms.Grayscale(num_output_channels=3))
    else:
        augment.append(transforms.RandomHorizontalFlip())
    finish = [transforms.ToTensor(), transforms.Normalize(*statistics[name])]
    return transforms.Compose(common + augment + finish), transforms.Compose(common + finish)


def get_cls_num(y_train, imb_factor=None, cls_num=10):
    """Cap each class by an exponential schedule, retaining every available class."""
    labels = np.asarray(y_train)
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('The sampler needs one integer class per image.')
    if not labels.size or labels.min() < 0 or labels.max() >= cls_num:
        raise ValueError('Training labels must be nonempty and in range for data.num_classes.')
    available = np.bincount(labels, minlength=cls_num).tolist()
    if imb_factor is None or imb_factor == 1:
        return available
    if not 0 < imb_factor <= 1:
        raise ValueError('imbalance_factor must be greater than zero and at most one.')
    largest = max(available)
    return [
        min(count, max(1, int(largest * imb_factor ** (i / max(1, cls_num - 1)))))
        for i, count in enumerate(available)
    ]


def get_cls_idx(num_per_cls, y_train, is_upsampling=False):
    """Sample without replacement, then optionally match the largest retained class."""
    labels = np.asarray(y_train).reshape(-1)
    selected = []
    target = max(num_per_cls)
    for cls, count in enumerate(num_per_cls):
        candidates = np.flatnonzero(labels == cls).tolist()
        indices = random.sample(candidates, count)
        if is_upsampling and indices:
            indices += random.choices(indices, k=target - count)
        selected.extend(indices)
    return selected

"""Offline checks using temporary class folders and small tensors."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import datasets
import utils
from train_loops.default import train_epoch_default
from train_loops.train_control import train_control


class FolderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = utils.load_config('configs/custom.yaml')
        for split in ('train', 'test'):
            self.config['data'][split + '_dir'] = str(self.root / split)
            for label, n in [('cat', 4), ('dog', 6)]:
                self.make_class(split, label, n if split == 'train' else 2)
        self.config['test']['batch_size'] = 2
        torch.manual_seed(4)

    def make_class(self, split, label, n):
        folder = self.root / split / label
        folder.mkdir(parents=True)
        for i in range(n):
            image = Image.new('RGB', (12, 19), (20 * i, 150, 64))
            image.save(folder / f'{i}.png')

    def test_training_on_real_folder_layout(self):
        import main
        self.config['general'].update(save_root=str(self.root), save_model_dir=str(self.root))
        self.config['train'].update(global_iteration=1, print_every=0)
        main.main(self.config)
        self.assertTrue((self.root / 'summaries/train').is_dir())

    def test_random_split_uses_independent_images_and_test_transform(self):
        loaders = datasets.get_loaders(self.config, {})
        train = loaders['trainloader'].dataset
        val = loaders['valloader'].dataset
        test = loaders['testloader'].dataset
        self.assertEqual((len(train), len(val), len(test)), (8, 2, 4))
        self.assertEqual(len(set(train.samples) & set(val.samples)), 0)
        self.assertEqual(set(train.targets), {0, 1})
        self.assertIsNot(train.transform, val.transform)
        self.assertIs(val.transform, test.transform)
        self.assertEqual(loaders['valloader'].batch_size, 2)
        self.assertEqual(tuple(next(iter(loaders['trainloader']))[0].shape), (8, 3, 96, 96))
        for split in (train, val, test):
            self.assertEqual(split.class_to_idx, {'cat': 0, 'dog': 1})
            self.assertIs(split.imgs, split.samples)
            self.assertEqual([label for _, label in split.samples], split.targets)

    def test_dedicated_validation_and_upsampling(self):
        for label in ('cat', 'dog'):
            self.make_class('val', label, 1)
        self.config['data']['val_dir'] = str(self.root / 'val')
        self.config['train']['imbalance_is_upsampling'] = True
        loaders = datasets.get_loaders(self.config, {})
        train = loaders['trainloader'].dataset
        self.assertEqual(np.bincount(train.targets).tolist(), [6, 6])
        self.assertEqual(loaders['imbalance_info']['samples_per_cls'], [6, 6])
        self.assertEqual(len(loaders['valloader'].dataset), 2)
        self.assertEqual(len(set(train.samples)), 10)

    def test_label_map_and_overlap_are_checked(self):
        self.config['data']['num_classes'] = 3
        with self.assertRaisesRegex(ValueError, 'num_classes'):
            datasets.get_loaders(self.config, {})
        self.config['data']['num_classes'] = 2
        (self.root / 'test' / 'cat').rename(self.root / 'test' / 'bird')
        with self.assertRaisesRegex(ValueError, 'Class folders'):
            datasets.get_loaders(self.config, {})
        self.config['data']['test_dir'] = self.config['data']['train_dir']
        with self.assertRaisesRegex(ValueError, 'separate'):
            datasets.get_loaders(self.config, {})


class SamplingTests(unittest.TestCase):
    def test_cifar_formula(self):
        labels = np.repeat(np.arange(10), 5000)
        self.assertEqual(datasets.get_cls_num(labels, 0.1),
                         [5000, 3871, 2997, 2320, 1796, 1391, 1077, 834, 645, 500])

    def test_upsampling_uses_retained_counts_and_preserves_nonempty_classes(self):
        labels = np.array([0, 1, 1, 1, 2, 2])
        self.assertEqual(datasets.get_cls_num(labels, 1, 3), [1, 3, 2])
        self.assertEqual(datasets.get_cls_num(labels, 0.01, 3), [1, 1, 1])
        ids = datasets.get_cls_idx([1, 2, 1], labels, is_upsampling=True)
        self.assertEqual(np.bincount(labels[ids]).tolist(), [2, 2, 2])

    def test_drops_weights_adapt_to_observed_counts(self):
        from train_loops.prior_train import prior_drops
        config = utils.load_config('configs/cifar10/drops.yaml')
        config['train']['drops'].update(re_weight_type='none')
        package = dict(config=config, imbalance_info={'samples_per_cls': [4, 2, 1]})
        prior_drops(package)
        self.assertEqual(package['imbalance_info']['samples_per_cls'], [4, 4, 4])
        torch.testing.assert_close(package['drops_info']['alpha_y'], torch.full((3,), 3.0))

    def test_unknown_loop_fails_immediately(self):
        with self.assertRaisesRegex(ValueError, 'Unknown training loop'):
            train_control({}, 'typo')

    def test_step_limit_is_exact_and_loss_survives_logging(self):
        from unittest.mock import Mock
        model = torch.nn.Linear(2, 2)
        config = {'train': dict(global_iteration=2, print_every=1, debug=False, eval_freq=0),
                  'general': {'save_model_dir': ''}}
        package = dict(config=config, model=model, trainloader=[(torch.eye(2), torch.tensor([0, 1]))] * 4,
                       valloader=[], criterion=torch.nn.CrossEntropyLoss(), epoch=0, it_global=0,
                       device='cpu', optimizer=torch.optim.SGD(model.parameters(), lr=0.001),
                       summary_writers={'train': Mock(), 'eval': Mock(), 'fp_log_res': Mock()})
        self.assertGreater(train_epoch_default(package), 0)
        self.assertEqual(package['it_global'], 2)
        self.assertEqual(package['epoch'], 1)

import unittest

import torch
from test import test_default as evaluate


class EvaluationTests(unittest.TestCase):
    def test_column_labels_do_not_broadcast(self):
        model = torch.nn.Sequential(torch.nn.Dropout(0.9), torch.nn.Identity())
        batches = [
            (torch.eye(2), torch.tensor([[0], [1]])),
            (torch.tensor([[1., 0.]]), torch.tensor([[1]])),
        ]
        package = dict(testloader=batches, model=model, criterion=None, device="cpu",
                       config={"test": {"debug": False}})
        self.assertAlmostEqual(evaluate(package), 200 / 3)
        self.assertFalse(model.training)

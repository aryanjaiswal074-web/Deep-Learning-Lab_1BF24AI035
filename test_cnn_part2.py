"""Offline checks for Part 2. No download or training run is required."""

import unittest
from unittest.mock import call, patch

import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

import cnn_part2 as lab


class TestResidualAndTransfer(unittest.TestCase):
    def test_torchvision_cifar10(self):
        # Small stand-ins exercise the download calls and the real split logic offline.
        class FakeCIFAR:
            classes = [str(i) for i in range(10)]

            def __init__(self, count, colour):
                self.targets = list(range(10)) * count
                self.data = np.full((len(self), 2, 2, 3), colour, dtype=np.uint8)

            def __len__(self):
                return len(self.targets)

        raw = (FakeCIFAR(1200, 0), FakeCIFAR(200, 255))
        with patch.object(lab.datasets, "CIFAR10", side_effect=raw) as load:
            training, testing = lab.load_cifar10()
        self.assertEqual(load.call_args_list, [
            call(root="./data", train=True, download=True),
            call(root="./data", train=False, download=True),
        ])
        train, val, test, classes = lab.make_data(training, testing)
        self.assertEqual(classes, raw[0].classes)
        for split, per_class in [(train, 1000), (val, 200), (test, 200)]:
            x, y = split.tensors
            self.assertEqual(x.shape, (10 * per_class, 3, 2, 2))
            self.assertEqual(y.bincount().tolist(), [per_class] * 10)
            self.assertEqual(split.augment, split is train)
            self.assertTrue(torch.all(x == (1 if split is test else 0)))

    def test_identity_when_residual_branch_is_zero(self):
        x = torch.randn(2, 3, 8, 8)
        for use_skip in [False, True]:
            block = lab.Block(3, use_skip).eval()
            with torch.no_grad():
                for parameter in block.parameters():
                    parameter.zero_()
                expected = x.relu() if use_skip else torch.zeros_like(x)
                torch.testing.assert_close(block(x), expected)

    def test_matched_initializations_and_shapes(self):
        plain, residual = lab.scratch_pair()
        for name, weight in plain.state_dict().items():
            torch.testing.assert_close(weight, residual.state_dict()[name])
        for model in (plain, residual):
            self.assertEqual(tuple(model(torch.zeros(2, 3, 32, 32)).shape), (2, 10))
            self.assertEqual(sum(p.numel() for p in model.parameters()), 105442)

    def test_augmentation_is_training_only(self):
        x, y = torch.rand(3, 3, 32, 32), torch.arange(3)
        with patch.object(lab, "AUGMENT", side_effect=lambda z: z.flip(2)) as augment:
            train, val = lab.Images(x, y, True), lab.Images(x, y)
            torch.testing.assert_close(train[0][0], x[0].flip(2))
            torch.testing.assert_close(val[0][0], x[0])
            self.assertEqual(augment.call_count, 1)

    def test_frozen_and_partial_training(self):
        # Supply the same architecture offline to check which parameters can change.
        with patch.object(lab, "mobilenet_v3_small", return_value=mobilenet_v3_small(weights=None)):
            frozen, partial = lab.transfer_pair()
        torch.testing.assert_close(frozen.classifier.weight, partial.classifier.weight)
        for model, mode in [(frozen, "Frozen"), (partial, "Partial")]:
            lab.set_mode(model, mode, True)
            first_bn = next(m for m in model.features.modules() if isinstance(m, nn.BatchNorm2d))
            moments = first_bn.running_mean.clone()
            self.assertFalse(first_bn.training)
            self.assertFalse(any(p.requires_grad for p in model.features[:-2].parameters()))
            self.assertTrue(all(p.requires_grad for p in model.classifier.parameters()))
            self.assertEqual(model.features[-1].training, mode == "Partial")
            self.assertEqual(all(p.requires_grad for p in model.features[-2:].parameters()),
                             mode == "Partial")
            opt = lab.make_optimizer(model, mode)
            trainable = {id(p) for p in model.parameters() if p.requires_grad}
            optimized = {id(p) for group in opt.param_groups for p in group["params"]}
            self.assertEqual(trainable, optimized)
            loss = model(lab.prepare(torch.rand(3, 3, 32, 32), True)).sum()
            loss.backward()
            opt.step()
            torch.testing.assert_close(first_bn.running_mean, moments)
            self.assertEqual(any(p.grad is not None for p in model.features.parameters()),
                             mode == "Partial")
            lab.set_mode(model, mode, False)
            self.assertFalse(any(m.training for m in model.modules()))

    def test_grad_cam_uses_the_selected_class(self):
        model = nn.Module()
        model.features = nn.Identity()
        model.avgpool = nn.AdaptiveAvgPool2d(1)
        model.classifier = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.classifier.weight.copy_(torch.eye(2))
        model.requires_grad_(False)
        image = torch.tensor([[[[2., 0.], [0., 0.]], [[0., 0.], [0., 1.]]]])
        first, guess = lab.grad_cam(model, image)
        second, _ = lab.grad_cam(model, image, target=1)
        self.assertEqual(guess, 0)
        self.assertGreater(first[0, 0], first[-1, -1])
        self.assertGreater(second[-1, -1], second[0, 0])
        zero, _ = lab.grad_cam(model, torch.zeros_like(image))
        self.assertTrue(np.isfinite(zero).all() and zero.max() == 0)


if __name__ == "__main__":
    unittest.main()

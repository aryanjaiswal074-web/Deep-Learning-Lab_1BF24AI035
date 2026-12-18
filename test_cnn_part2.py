"""Offline checks for Part 2. No download or training run is required."""

import hashlib
import io
import pickle
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import cnn_part2 as lab


class TestResidualAndTransfer(unittest.TestCase):
    def test_download_and_read_cifar_batches(self):
        # A miniature CIFAR archive lets the test check all six batches offline.
        metadata = {"label_names": [str(i) for i in range(10)]}
        files = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
        contents = {"batches.meta": metadata}
        for i, name in enumerate(files):
            rgb = np.repeat(np.array([i, i + 1, i + 2], dtype=np.uint8), 1024)
            contents[name] = {"data": rgb[None, :], "labels": [i]}
        buffer = io.BytesIO()
        with tarfile.open(mode="w:gz", fileobj=buffer) as archive:
            for name, item in contents.items():
                data = pickle.dumps(item)
                info = tarfile.TarInfo("cifar-10-batches-py/" + name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        payload = buffer.getvalue()
        digest = hashlib.sha256(payload).hexdigest()

        def download(url, path, hash_prefix, progress):
            self.assertEqual((url, hash_prefix), (lab.CIFAR_URL, digest))
            Path(path).write_bytes(payload)

        with tempfile.TemporaryDirectory() as root, patch.object(lab, "CIFAR_SHA256", digest):
            with patch.object(torch.hub, "download_url_to_file", side_effect=download) as fetch:
                train, test = lab.load_cifar10(root)
                lab.cifar_archive(root)
                fetch.assert_called_once()
            self.assertEqual(train.classes, metadata["label_names"])
            self.assertEqual(train.data.shape, (5, 3, 32, 32))
            np.testing.assert_array_equal(train.targets, np.arange(5))
            np.testing.assert_array_equal(test.targets, [5])
            np.testing.assert_array_equal(test.data[0, :, 0, 0], [5, 6, 7])

    def test_invalid_archive_rejected_before_reading(self):
        with tempfile.TemporaryDirectory() as root, patch.object(pickle, "load") as read:
            (Path(root) / "cifar-10-python.tar.gz").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "Invalid CIFAR-10 archive"):
                lab.load_cifar10(root)
            read.assert_not_called()

    def test_balanced_subsets(self):
        names = [str(i) for i in range(10)]

        def fake_split(count, value):
            labels = np.tile(np.arange(10), count)
            data = np.full((len(labels), 3, 2, 2), value, dtype=np.uint8)
            return lab.Split(data, labels, names)

        train, val, test, classes = lab.make_data(fake_split(1200, 0), fake_split(200, 255))
        self.assertEqual(classes, names)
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
        with patch.object(lab, "augment_image", side_effect=lambda z: z.flip(2)) as augment:
            train, val = lab.Images(x, y, True), lab.Images(x, y)
            torch.testing.assert_close(train[0][0], x[0].flip(2))
            torch.testing.assert_close(val[0][0], x[0])
            self.assertEqual(augment.call_count, 1)

    def test_frozen_and_partial_training(self):
        # Supply the same architecture offline to check which parameters can change.
        state = lab.MobileNetSmall().state_dict()
        with patch.object(torch.hub, "load_state_dict_from_url", return_value=state):
            frozen, partial = lab.transfer_pair()
        torch.testing.assert_close(frozen.features[0][0].weight, state["features.0.0.weight"])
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

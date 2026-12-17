"""Offline checks. Run with python -m unittest -v after installation."""

import unittest

import numpy as np
import torch
from torch.nn import functional as F

from cnn_part1 import BasicCNN, conv2d, max_pool2d, output_size


class TestImageOperations(unittest.TestCase):
    def test_worked_example(self):
        image = np.arange(1, 17).reshape(4, 4)
        kernel = np.array([[1, 0], [0, -1]])
        np.testing.assert_array_equal(conv2d(image, kernel), np.full((3, 3), -5))
        np.testing.assert_array_equal(max_pool2d(image), [[6, 8], [14, 16]])

    def test_kernel_stride_and_padding(self):
        for k, s, p, expected in [(3, 1, 0, 30), (5, 1, 0, 28),
                                  (3, 2, 0, 15), (3, 1, 1, 32)]:
            self.assertEqual(output_size(32, k, s, p), expected)

    def test_convolution_matches_torch(self):
        rng = np.random.default_rng(7)
        image = rng.normal(size=(9, 11)).astype("float32")
        for h, w, s, p in [(3, 3, 1, 1), (5, 5, 2, 0), (2, 3, 3, 1)]:
            kernel = rng.normal(size=(h, w)).astype("float32")
            expected = F.conv2d(torch.tensor(image)[None, None],
                                torch.tensor(kernel)[None, None], stride=s, padding=p)
            np.testing.assert_allclose(conv2d(image, kernel, s, p),
                                       expected[0, 0].numpy(), atol=2e-6)

    def test_pooling_matches_torch_with_negative_values(self):
        image = -np.arange(1, 64, dtype="float32").reshape(7, 9)
        for k, s in [(2, 2), (3, 1), (3, 2)]:
            expected = F.max_pool2d(torch.tensor(image)[None, None], k, s)
            np.testing.assert_array_equal(max_pool2d(image, k, s), expected[0, 0].numpy())

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            max_pool2d(np.zeros((2, 2)), size=3)
        with self.assertRaises(ValueError):
            conv2d(np.zeros((4, 4)), np.ones((3, 3)), stride=0)

    def test_cnn_output(self):
        model = BasicCNN().eval()
        with torch.no_grad():
            scores = model(torch.zeros(2, 3, 32, 32))
        self.assertEqual(tuple(scores.shape), (2, 10))


if __name__ == "__main__":
    unittest.main()

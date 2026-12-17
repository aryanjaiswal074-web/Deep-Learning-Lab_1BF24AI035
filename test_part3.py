"""Offline tests for the text classifiers, gradients, masking and MFCCs."""

import unittest

import numpy as np
import torch

import part3a_ag_news as news
import part3b_spoken_digits as speech


class TextTests(unittest.TestCase):
    def test_vocabulary_and_right_padding(self):
        vocab = news.vocabulary(["Football League", "football"])
        ids, _ = news.encode(["football politics"], [1], vocab)[0]
        self.assertEqual(ids[0].item(), vocab["football"])
        self.assertEqual(ids[1].item(), 1)
        self.assertEqual(ids[2:].sum().item(), 0)

    def test_padding_cannot_change_scores(self):
        sample = torch.tensor([[2, 3, 4, 5, 6, 7]])
        padded = torch.nn.functional.pad(sample, (0, 8))
        for model in news.make_models(12).values():
            torch.testing.assert_close(model(sample), model(padded))

    def test_gate_starts_neutral_and_learns(self):
        models = news.make_models(12)
        x = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 0]])
        plain, gated = models["CNN"], models["Gated CNN"]
        torch.testing.assert_close(plain(x), gated(x))
        torch.nn.functional.cross_entropy(gated(x), torch.tensor([2])).backward()
        for gate in gated.gates:
            self.assertGreater(gate.weight.grad.abs().sum().item(), 0)

    def test_topic_metrics(self):
        a, f1, matrix = news.metrics([0, 1, 2, 3], [0, 1, 2, 2])
        self.assertEqual(a, 75)
        self.assertAlmostEqual(f1, 100 * (1 + 1 + 2 / 3) / 4)
        self.assertEqual(matrix[3, 2], 1)


class SpeechTests(unittest.TestCase):
    def test_mfcc_shape_and_silence(self):
        features = speech.mfcc(np.zeros(1000))
        self.assertEqual(features.shape, (11, 13))
        self.assertTrue(np.isfinite(features).all())

    def test_all_bptt_gradients(self):
        rows = speech.gradient_check()
        self.assertEqual(sum(row[1] for row in rows), 47)
        self.assertLess(max(row[2] for row in rows), 1e-6)

    def test_padded_frames_do_not_affect_loss_or_gradients(self):
        p = speech.initialize(3, 5, 2, dtype=np.float64)
        x = np.random.default_rng(11).normal(size=(2, 8, 3))
        lengths, labels = np.array([8, 4]), np.array([1, 0])
        loss, grad = speech.loss_and_gradients(p, x, lengths, labels)
        x[1, 4:] = 100
        changed, other = speech.loss_and_gradients(p, x, lengths, labels)
        self.assertAlmostEqual(loss, changed)
        for k in p:
            np.testing.assert_allclose(grad[k], other[k])
        probs, hidden, _ = speech.forward(p, x, lengths)
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        self.assertTrue(np.all(hidden[5:, 1] == 0))


if __name__ == "__main__":
    unittest.main()

import io
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.modality_prior import ModalityPriors, diagonal_kl


class PriorTests(unittest.TestCase):
    def setUp(self):
        self.model = ModalityPriors(["FDG", "T1w"], (1, 1, 1, 2), 3, 2)
        self.first, self.second = self.model.priors
        self.ids = torch.tensor([[0], [1], [0]])
        self.past = self.maps([[1, 9], [50, 55], [3, 5]])

    @staticmethod
    def maps(rows):
        return torch.tensor(rows, dtype=torch.float32).view(-1, 1, 1, 1, 2).requires_grad_()

    def test_warmup_gradients_and_frozen_reference(self):
        self.model.enqueue(self.past, self.ids)
        current = self.maps([[6, 8], [100, 120]])
        self.assertEqual(self.model(current, self.ids[:2], 1), (0., 0.))
        self.assertFalse(self.first.initialized)
        match, anchor = self.model(current, self.ids[:2], 2)
        self.assertTrue(self.first.initialized)
        self.assertFalse(self.second.initialized)  # one historical mean
        self.assertEqual(anchor.item(), 0.)
        self.assertEqual(self.first.seen.item(), 2)
        self.assertEqual(self.first.reference_mean.flatten().tolist(), [2., 7.])
        self.assertEqual(self.first.reference_logvar.exp().flatten().tolist(), [1., 4.])
        (match + anchor).backward()
        self.assertIsNone(self.past.grad)
        self.assertGreater(current.grad[0].norm(), 0.)
        self.assertEqual(current.grad[1].norm(), 0.)
        self.assertGreater(self.first.mean.grad.norm(), 0.)
        self.assertGreater(self.first.logvar.grad.norm(), 0.)
        self.assertIsNone(self.second.mean.grad)
        torch.optim.SGD(self.model.parameters(), lr=0.1).step()
        self.model.enqueue(current, self.ids[:2])
        _, anchor = self.model(current[:1], torch.tensor([0]), 3)
        self.assertGreater(anchor.item(), 0.)
        self.assertEqual(self.first.reference_mean.flatten().tolist(), [2., 7.])
        self.assertFalse(self.first.bank.requires_grad)

    def test_fifo_and_resume(self):
        self.model.enqueue(self.past, self.ids)
        new = self.maps([[5, 5], [6, 6], [7, 7], [8, 8]])
        self.model(new, torch.zeros(4, dtype=torch.long), 2)
        self.model.enqueue(new, torch.zeros(4, dtype=torch.long))
        self.assertEqual(self.first.bank.flatten().tolist(), [6., 6., 7., 7., 8., 8.])
        self.assertEqual(self.second.seen.item(), 1)
        checkpoint = io.BytesIO()
        torch.save(self.model.state_dict(), checkpoint)
        checkpoint.seek(0)
        restored = ModalityPriors(["FDG", "T1w"], (1, 1, 1, 2), 3, 2)
        restored.load_state_dict(torch.load(checkpoint, weights_only=True))
        for model in (self.model, restored):
            model.enqueue(self.past, self.ids)
        self.assertEqual(restored.priors[0].bank.flatten().tolist(), [1., 9., 3., 5., 8., 8.])
        torch.testing.assert_close(restored(self.past, self.ids, 3), self.model(self.past, self.ids, 3))

    def test_kl_direction_and_normalization(self):
        a, b = torch.tensor([1., 4.]), torch.tensor([-1., 0.5])
        u, v = torch.tensor([2., 0.5]), torch.tensor([1., 3.])
        q = torch.distributions.Normal(a, u.sqrt())
        p = torch.distributions.Normal(b, v.sqrt())
        torch.testing.assert_close(diagonal_kl(a, u.log(), b, v.log()),
                                   torch.distributions.kl_divergence(q, p).mean())

    def test_constant_history_and_active_modality_average(self):
        for _ in range(2):
            self.model.enqueue(self.past, self.ids)
        x = self.maps([[2, 1], [50, 55]])
        match, anchor = self.model(x, self.ids[:2], 2)
        self.assertTrue(torch.isfinite(match + anchor))
        single_match, _ = self.model(x[:1], self.ids[:1], 2)
        torch.testing.assert_close(match, single_match / 2)


if __name__ == "__main__":
    unittest.main()

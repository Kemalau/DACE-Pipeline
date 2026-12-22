import unittest

try:
    import torch
except ImportError:
    torch = None
else:
    from dace.retention import RETENTION_SCALE, retention_edit


@unittest.skipIf(torch is None, "Requires PyTorch")
class RetentionTests(unittest.TestCase):
    def test_full_sequence_forward(self):
        x = torch.zeros(1, 85, 2, dtype=torch.bfloat16)
        vec = RETENTION_SCALE * torch.tensor([1.0, -0.5])
        y = retention_edit(x, vec, [(range(85), 5)])
        self.assertEqual((y != x).any(-1).sum().item(), 37)
        self.assertTrue((y[0, :37, 0] == -2).all())
        self.assertTrue((y[0, :37, 1] == 1).all())
        self.assertTrue(torch.equal(y[:, 37:], x[:, 37:]))

    def test_short_answers_and_padding(self):
        x = torch.ones(3, 85, 1)
        items = [(range(7), 5), (range(85), 9), (range(60), 1)]
        y = retention_edit(x, torch.tensor([-2.0]), items)
        self.assertEqual((y != x).sum(1).flatten().tolist(), [7, 41, 33])
        self.assertTrue(torch.equal(x, torch.ones_like(x)))

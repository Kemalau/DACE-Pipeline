import unittest

import numpy as np

from dace.ranking import scores_for

try:
    import torch
except ImportError:
    torch = None
else:
    from dace.attribution import window_gradient


@unittest.skipIf(torch is None, "Requires PyTorch")
class AttributionTests(unittest.TestCase):
    def test_ranking_changes_with_full_window(self):
        grad = torch.zeros(1, 36, 2)
        grad[0, 2, 0] = 5  # last prompt token
        grad[0, 0, 1] = 2
        grad[0, 3, 1] = 2  # first answer position
        grad[0, 34, 1] = 2  # 32nd answer position
        grad[0, 35, 0] = 100  # outside the window
        g = window_gradient(grad, [(range(36), 3)])
        torch.testing.assert_close(g, torch.tensor([5.0, 6.0]))
        delta = np.ones((1, 2))
        self.assertEqual(scores_for(delta, grad[:, 2].numpy())["dace"].argmax(), 0)
        self.assertEqual(scores_for(delta, g[None].numpy())["dace"].argmax(), 1)

    def test_matches_uniform_offset_derivative_and_microbatches(self):
        items = [(range(n), 3) for n in (4, 8, 40)]
        x = torch.ones(3, 40, 2, requires_grad=True)
        offset = torch.zeros(2, requires_grad=True)
        mask = torch.arange(40)[None, :] < torch.tensor([4, 8, 35])[:, None]
        shifted = x + mask[..., None] * offset
        weights = torch.tensor([0.5, 0.5, -1.0])
        # Nonzero gradients even in padding, to test explicit exclusion.
        (shifted.square().sum((1, 2)) * weights).sum().backward()
        full = window_gradient(x.grad, items)
        split = window_gradient(x.grad[:2], items[:2]) + window_gradient(
            x.grad[2:], items[2:]
        )
        torch.testing.assert_close(full, offset.grad)
        torch.testing.assert_close(split, full)

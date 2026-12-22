import unittest
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None
else:
    from dace.lens import accumulate


@unittest.skipIf(torch is None, "Requires PyTorch")
class LensTests(unittest.TestCase):
    def setUp(self):
        weight = torch.tensor([[1.0, 2.0, 0.0], [3.0, 1.0, 0.0], [0.0, 4.0, 2.0]])
        self.weight = weight

        class CausalBlock(torch.nn.Module):
            def forward(self, x):
                return (x.cumsum(1) @ weight.T,)

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Identity(), CausalBlock()])

            def forward(self, inputs_embeds, use_cache):
                return self.layers[1](self.layers[0](inputs_embeds))

        embedding = torch.nn.Embedding(10, 3)
        self.model = SimpleNamespace(
            model=Decoder(),
            config=SimpleNamespace(hidden_size=3),
            get_input_embeddings=lambda: embedding,
        )

    def test_causal_sum_and_passage_weighting(self):
        sums = {0: torch.zeros(3, 3)}
        # Two and four valid positions give 3 and 10 causal pairs.
        for length in (5, 7):
            accumulate(self.model, list(range(length)), sums, row_batch=2, skip=2)
        torch.testing.assert_close(sums[0] / 2, self.weight * ((3 / 2 + 10 / 4) / 2))
        for block in self.model.model.layers:
            self.assertFalse(block._forward_hooks)

    def test_empty_window_and_invalid_source(self):
        with self.assertRaises(ValueError):
            accumulate(self.model, [1, 2, 3], {0: torch.zeros(3, 3)}, 1, 2)
        with self.assertRaises(ValueError):
            accumulate(self.model, [1, 2, 3], {1: torch.zeros(3, 3)}, 1, 0)

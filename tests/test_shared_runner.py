import unittest

import numpy as np

from dace.protocol import layer_devices
from dace.ranking import top_positive
from recipes.llama70b import unpack


class SharedRunnerTests(unittest.TestCase):
    def test_never_pad_selection(self):
        scores = np.zeros(100)
        scores[19] = 1
        with self.assertRaisesRegex(ValueError, "Not enough positive"):
            top_positive(scores, 90)
        scores[25] = 1
        np.testing.assert_array_equal(top_positive(scores, 2), [19, 25])

    def test_layer_devices(self):
        for layers, count in [(80, 4), (32, 3), (15, 1)]:
            mapping = layer_devices(layers, count)
            self.assertEqual(mapping["model.embed_tokens"], 0)
            self.assertEqual(mapping["lm_head"], count - 1)
            ids = [mapping[f"model.layers.{i}"] for i in range(layers)]
            self.assertEqual(ids, sorted(ids))
            sizes = [ids.count(i) for i in range(count)]
            self.assertLessEqual(max(sizes) - min(sizes), 1)
        with self.assertRaises(ValueError):
            layer_devices(2, 3)

    def test_bank_splits_and_validation(self):
        for dsse, held in [(True, 30), (False, 100)]:
            data = dict(
                dsse=dsse,
                rows=[dict(prompt=str(i), response="answer") for i in range(held + 2)],
                dev={"x": [dict(prompt="dev", pos=["a"], neg=["b"])]},
                test={"x": [dict(id=1, prompt="test")]},
            )
            bank = unpack(data)["x"]
            self.assertEqual(len(bank["held"]), held)
            self.assertEqual(bank["train"], data["rows"][:2])
            self.assertEqual(bank["suite"], "dsse" if dsse else "emerge")
            data["test"]["x"][0]["prompt"] = "DEV"
            with self.assertRaisesRegex(ValueError, "leakage"):
                unpack(data)

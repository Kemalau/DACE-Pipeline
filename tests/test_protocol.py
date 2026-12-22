import unittest

from dace.protocol import DOSE, kept_pct


class ProtocolTests(unittest.TestCase):
    def test_default_magnitude(self):
        self.assertEqual(DOSE, 2)

    def test_percentage(self):
        self.assertEqual(kept_pct(3, 1, 1.5), 75)
        self.assertEqual(kept_pct(3, 1, 4), -50)
        self.assertEqual(kept_pct(3, 1, 0), 150)

    def test_nonpositive_gain(self):
        self.assertIsNone(kept_pct(3, 3, 2))
        self.assertIsNone(kept_pct(3, 4, 2))

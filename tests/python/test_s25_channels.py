import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/termux'))
from s25_channels import analyze, align


class StereoTests(unittest.TestCase):
    def test_direction(self):
        x = np.random.default_rng(47).integers(-10000, 10000, 48000)
        for lag in (-11, 0, 13):
            y = np.roll(x, -lag)
            result = analyze(np.column_stack((x, y)))
            self.assertEqual(result['lag_samples'], lag)
            self.assertGreater(result['aligned_correlation'], .99)
            self.assertEqual(result['equal_fraction']==1, lag==0)
            np.testing.assert_array_equal(align(y,lag)[24:-24], x[24:-24])

    def test_missing_channel(self):
        x = np.random.default_rng(23).normal(size=4800)
        with self.assertRaises(ValueError):
            analyze(np.column_stack((x, np.zeros_like(x))))


if __name__ == '__main__':
    unittest.main()

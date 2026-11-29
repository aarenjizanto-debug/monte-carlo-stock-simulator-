import math
import unittest

import numpy as np

from experiment import DRIFT, INITIAL, VOLATILITY, YEARS, exact_below
from gbm import simulate


class ExperimentTests(unittest.TestCase):
    def test_distribution_splits_at_median(self):
        median = INITIAL * math.exp((DRIFT - VOLATILITY**2 / 2) * YEARS)
        self.assertAlmostEqual(exact_below(median), 0.5)

    def test_pair_shocks_cancel_at_every_step(self):
        prices = simulate(steps=7, paths=6, antithetic=True)
        times = np.linspace(0, YEARS, len(prices))
        expected = (DRIFT - VOLATILITY**2 / 2) * times
        pair_log_means = (np.log(prices[:, :3] / INITIAL) + np.log(prices[:, 3:] / INITIAL)) / 2
        np.testing.assert_allclose(pair_log_means, np.tile(expected[:, None], (1, 3)), atol=1e-14)

    def test_incomplete_pair_rejected(self):
        with self.assertRaises(ValueError):
            simulate(paths=3, antithetic=True)

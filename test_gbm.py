import unittest

import numpy as np

from gbm import simulate


class GBMTests(unittest.TestCase):
    def test_full_horizon_without_noise(self):
        prices = simulate(volatility=0, years=2, steps=4, paths=3)
        expected = 100 * np.exp(0.08 * np.linspace(0, 2, 5))
        np.testing.assert_allclose(prices, np.tile(expected[:, None], (1, 3)))

    def test_seed_reproduces_paths(self):
        np.testing.assert_array_equal(simulate(steps=3, paths=5), simulate(steps=3, paths=5))

    def test_terminal_log_return_moments(self):
        returns = np.log(simulate(steps=10, paths=20000)[-1] / 100)
        sigma = 0.25
        n = returns.size
        self.assertLess(abs(returns.mean() - (0.08 - sigma**2 / 2)), 5 * sigma / np.sqrt(n))
        self.assertLess(abs(returns.var(ddof=1) - sigma**2), 5 * sigma**2 * np.sqrt(2 / (n - 1)))

    def test_invalid_inputs(self):
        for kwargs in ({"initial": 0}, {"volatility": -1}, {"steps": 0}, {"paths": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                simulate(**kwargs)

"""Geometric Brownian motion with annual drift and volatility."""
import numpy as np


def simulate(initial=100, drift=0.08, volatility=0.25, years=1, steps=250,
             paths=10000, seed=42):
    if not all(np.isfinite([initial, drift, volatility, years])):
        raise ValueError("Model parameters must be finite")
    if initial <= 0 or years <= 0 or volatility < 0:
        raise ValueError("Use positive price and time, and nonnegative volatility")
    if any(type(n) is not int or n < 1 for n in (steps, paths)):
        raise ValueError("Steps and paths must be positive integers")
    dt = years / steps
    rng = np.random.default_rng(seed)
    prices = np.empty((steps + 1, paths))
    prices[0] = initial
    for t in range(1, steps + 1):
        shocks = rng.standard_normal(paths)
        prices[t] = prices[t - 1] * np.exp(
            (drift - volatility**2 / 2) * dt + volatility * np.sqrt(dt) * shocks
        )
    return prices

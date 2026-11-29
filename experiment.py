"""Compare two Monte Carlo estimators at equal terminal-price budgets."""
from math import erfc, log, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gbm import simulate

INITIAL, DRIFT, VOLATILITY, YEARS = 100.0, 0.08, 0.25, 1.0
THRESHOLDS = np.array([80, 100, 120])
PATHS, REPEATS, SEED = 2048, 256, 42


def exact_below(threshold):
    """Probability that the model's terminal price is below the threshold."""
    log_drift = (DRIFT - VOLATILITY**2 / 2) * YEARS
    z = (log(threshold / INITIAL) - log_drift) / (VOLATILITY * sqrt(YEARS))
    return erfc(-z / sqrt(2)) / 2


def run():
    exact = np.array([exact_below(k) for k in THRESHOLDS])
    errors = []
    for paired, stream in zip((False, True), np.random.SeedSequence(SEED).spawn(2)):
        estimates = []
        for trial_seed in stream.spawn(REPEATS):
            terminal = simulate(INITIAL, DRIFT, VOLATILITY, YEARS, steps=1,
                                paths=PATHS, seed=trial_seed, antithetic=paired)[-1]
            estimates.append((terminal[:, None] < THRESHOLDS).mean(axis=0))
        errors.append(np.sqrt(np.mean((np.asarray(estimates) - exact)**2, axis=0)))
    return exact, np.array(errors)


def plot(errors):
    x = np.arange(len(THRESHOLDS))
    fig, ax = plt.subplots(figsize=(7.0, 3.5), layout="constrained")
    for i, (label, color) in enumerate([("Independent draws", "#345781"),
                                        ("Antithetic pairs", "#00816d")]):
        ax.bar(x + (i - 0.5) * 0.34, 100 * errors[i], 0.34, label=label, color=color)
    ax.set(xticks=x, xticklabels=THRESHOLDS, xlabel="Terminal price threshold",
           ylabel="RMSE (percentage points)", title="Error at the same 2,048-price budget")
    ax.legend(frameon=False)
    ax.spines[["right", "top"]].set_visible(False)
    out = Path(__file__).resolve().parent / "results.svg"
    with plt.rc_context({"svg.hashsalt": "gbm", "svg.fonttype": "none"}):
        fig.savefig(out, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    probabilities, rmse = run()
    print("Threshold   Exact (%)   Independent RMSE (pp)   Paired RMSE (pp)")
    for k, p, independent, paired in zip(THRESHOLDS, probabilities, *rmse):
        print(f"{k:9}   {100*p:9.4f}   {100*independent:21.4f}   {100*paired:16.4f}")
    plot(rmse)

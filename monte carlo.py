import matplotlib.pyplot as plt
import numpy as np

from gbm import simulate


def main():
    initial, drift, volatility, years = 100, 0.08, 0.25, 1
    prices = simulate(initial, drift, volatility, years)
    terminal = prices[-1]
    exact_mean = initial * np.exp(drift * years)
    se = terminal.std(ddof=1) / np.sqrt(terminal.size)
    print(f"Simulated mean {terminal.mean():.4f} | exact mean {exact_mean:.4f} "
          f"| Monte Carlo standard error {se:.4f}")

    fig, (paths_ax, density_ax) = plt.subplots(2, 1, constrained_layout=True)
    paths_ax.plot(np.linspace(0, years, len(prices)), prices[:, :50], linewidth=0.6)
    paths_ax.set(title="50 simulated price paths", xlabel="Years", ylabel="Price")
    density_ax.hist(terminal, bins=60, density=True, alpha=0.55, label="Simulation")
    x = np.linspace(terminal.min(), terminal.max(), 500)
    log_mean = np.log(initial) + (drift - volatility**2 / 2) * years
    log_sd = volatility * np.sqrt(years)
    density = np.exp(-0.5 * ((np.log(x) - log_mean) / log_sd)**2)
    density_ax.plot(x, density / (x * log_sd * np.sqrt(2 * np.pi)), label="Exact GBM")
    density_ax.set(title="Terminal prices across all paths", xlabel="Price", ylabel="Density")
    density_ax.legend()
    plt.show()


if __name__ == "__main__":
    main()

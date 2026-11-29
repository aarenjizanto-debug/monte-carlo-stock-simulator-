# QuantLab India & Monte Carlo research

[Equity scanner](#related-project--quantlab-india) · [Monte Carlo experiment](#monte-carlo-stock-simulator) · [Run the code](#reproduce)

## Related project — QuantLab India

QuantLab India is my automated trading platform for Indian equities and derivatives. The scanner below shows how the system evaluates individual instruments before sending an order to Zerodha through Kite Connect.

![QuantLab scanner showing IRFC as a buy candidate and RELIANCE on watch](docs/quantlab-equity-scanner.webp)

*QuantLab India equity scanner, 29 November 2026. IRFC is flagged as a buy candidate while RELIANCE remains on watch. Both rows are awaiting entry.*

In this snapshot, IRFC’s 9-period exponential moving average is above its 21-period average, and the scanner flags a buy candidate. RELIANCE shows the reverse ordering and stays on watch. Both rows show the NIFTY 50 index signal as SELL. The index signal and the individual stock signal can differ.

QuantLab uses real capital for live equity orders. The account also has the NSE futures and options (NFO) segment enabled. A broker fill is a separate event from the signal shown here.

## Monte Carlo stock simulator


With an annual drift of 8%, how often does a simulated stock finish the year **below** its starting price? Under geometric Brownian motion with 25% annual volatility, the exact answer is **42.27%**. That known answer makes it possible to test how efficiently a simulation estimates the probability.

![Root mean squared errors for independent and antithetic sampling at three terminal price thresholds. Numerical values appear in the table below.](results.svg)

## Experiment

Both estimators start at 100 and evaluate 2,048 terminal prices per trial. The baseline uses independent normal shocks. The second uses 1,024 shocks and their negatives, pairing an upward shock with a downward shock. Each method runs 256 trials on separate reproducible random streams. The table reports root mean squared error (RMSE) against the exact probability across those trials. Smaller values indicate a more accurate estimate at this budget.

| Finish below | Exact probability | Independent RMSE | Paired RMSE |
| ---: | ---: | ---: | ---: |
| 80 | 13.8392% | 0.8309 pp | 0.6868 pp |
| 100 | 42.2696% | 1.1926 pp | 0.5860 pp |
| 120 | 70.3428% | 1.1051 pp | 0.7786 pp |

Here **pp** means percentage points. Pairing had its largest benefit at the starting-price threshold, cutting measured RMSE by about 51%. The smaller gain at 80 is informative. At the model median, exactly one member of almost every pair finishes below the threshold, so pairs give an essentially exact 50/50 split there. A threshold far below the median often misses both members. The benefit depends on the question being estimated.

## Model and checks

The model assumes constant drift, constant volatility, and independent normal log-return increments across disjoint time intervals. For horizon $T$, the terminal log return is normal with mean $(\mu-\sigma^2/2)T$ and variance $\sigma^2 T$. The benchmark evaluates this normal distribution directly. An exact one-step GBM draw suffices for a terminal-price question. The separate path visualization uses 250 intervals so the trajectory is visible.

With seed 42 and 10,000 independent paths, the path simulation gives a mean terminal price of **108.5989** against an exact **108.3287**, with estimated Monte Carlo standard error **0.2766**. Tests also check the zero-volatility path at every time step, the terminal log-return moments, and cancellation of the paired shocks.

The parameters are illustrative. Interpreting 42.27% as a forecast for a real stock would require evidence for the chosen parameters and model. The comparison measures error at equal terminal-price counts. Runtime was not benchmarked.

## Reproduce

Tested with NumPy 2.3.5 and Matplotlib 3.10.8. From the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py
python "monte carlo.py"
```

[experiment.py](experiment.py) prints the table and regenerates the chart. [monte carlo.py](monte%20carlo.py) plots 50 sample paths and overlays the exact lognormal density on the histogram of all 10,000 terminal prices. Both use [gbm.py](gbm.py).

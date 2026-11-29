# Monte Carlo stock simulator

How closely does a finite sample of simulated stock prices match the distribution predicted by geometric Brownian motion (GBM)?

## Reproduce the experiment

With Python 3, run the following commands in the repository directory.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python "monte carlo.py"
```

Start at 100, assume 8% annual drift and 25% annual volatility, and advance each of 10,000 independent paths through 250 intervals over one year. Seed 42 makes the draw reproducible. The first plot shows 50 paths for legibility. The histogram uses every terminal price.

## What to check

Each interval adds a normal log return with mean (drift − volatility²/2) × dt and variance volatility² × dt. Consequently the exact one-year mean price is 100 × exp(0.08), about 108.33. Compare the simulated mean with this value in units of its printed Monte Carlo standard error. The overlay also checks the shape of the terminal distribution.

Try quadrupling the path count while keeping the model parameters fixed. The standard error should roughly halve. The realized error on a single seed can move either way.

Drift and volatility here are assumptions. The simulation quantifies sampling error under the model. It supplies no empirical evidence for those assumptions or for a trading edge.

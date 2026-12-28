# Monte Carlo Portfolio Optimizer

A Python simulation that tests 20,000 random portfolio allocations to find
the best risk-adjusted one, measured by the Sharpe ratio.

## How it works
1. Loads 6 years of market data for 4 assets.
2. Generates 20,000 random allocations.
3. Calculates the return, volatility and Sharpe ratio of each.
4. Picks the allocation with the highest Sharpe ratio and compares it with
   an equal-weighted portfolio.

## Results
The selected allocation had a 14.3% higher Sharpe ratio than the
equal-weighted benchmark.

## Built with
Python, NumPy, Pandas, Matplotlib

## Limitations
The result is based on historical data and doesn't guarantee future
performance.

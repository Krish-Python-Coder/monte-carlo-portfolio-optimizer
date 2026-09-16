"""
portfolio_optimizer.py
------------------------
Monte Carlo portfolio optimizer.

Simulates thousands of random portfolio allocations across a set of stocks,
evaluates each one's expected return, risk, and Sharpe ratio, and identifies
the allocation with the best risk-adjusted return. Results are benchmarked
against a naive equal-weight portfolio and visualized as an efficient frontier.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_price_data(tickers, start="2019-01-01", end="2024-01-01"):
    """
    Downloads daily closing prices for the given tickers via yfinance.
    Falls back to synthetic price data if no internet connection is
    available, so the script can still be run and tested offline.
    """
    try:
        import yfinance as yf
        data = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)["Close"]
        data = data.dropna()
        print(f"Downloaded {len(data)} days of real data for {list(tickers)}.")
        return data
    except Exception:
        print("Could not download real data -- using synthetic sample data instead.")
        dates = pd.bdate_range(start=start, end=end)
        np.random.seed(1)
        prices = {}
        for i, ticker in enumerate(tickers):
            drift = 0.0002 + 0.0001 * i
            noise = 0.010 + 0.003 * i
            daily_changes = np.random.normal(loc=drift, scale=noise, size=len(dates))
            prices[ticker] = 100 * np.exp(np.cumsum(daily_changes))
        return pd.DataFrame(prices, index=dates)


def simulate_portfolios(mean_daily_returns, cov_matrix, num_portfolios, risk_free_rate):
    """
    Runs the Monte Carlo simulation: generates `num_portfolios` random
    weightings, and computes each one's annualized return, risk, and
    Sharpe ratio.

    Returns (results_return, results_risk, results_sharpe, all_weights).
    """
    num_stocks = len(mean_daily_returns)
    results_return = np.zeros(num_portfolios)
    results_risk = np.zeros(num_portfolios)
    results_sharpe = np.zeros(num_portfolios)
    all_weights = np.zeros((num_portfolios, num_stocks))

    for i in range(num_portfolios):
        # Generate random weights that sum to 1
        weights = np.random.random(num_stocks)
        weights /= np.sum(weights)
        all_weights[i, :] = weights

        # Annualized expected return
        portfolio_return = np.sum(mean_daily_returns * weights) * 252

        # Annualized risk (volatility), accounting for how stocks move together
        portfolio_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
        portfolio_risk = np.sqrt(portfolio_variance) * np.sqrt(252)

        # Sharpe ratio: excess return earned per unit of risk taken
        sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_risk

        results_return[i] = portfolio_return
        results_risk[i] = portfolio_risk
        results_sharpe[i] = sharpe_ratio

    return results_return, results_risk, results_sharpe, all_weights


def portfolio_stats(weights, mean_daily_returns, cov_matrix, risk_free_rate):
    """Computes annualized return, risk, and Sharpe ratio for a single portfolio weighting."""
    portfolio_return = np.sum(mean_daily_returns * weights) * 252
    portfolio_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    portfolio_risk = np.sqrt(portfolio_variance) * np.sqrt(252)
    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_risk
    return portfolio_return, portfolio_risk, sharpe_ratio


def plot_efficient_frontier(results_risk, results_return, results_sharpe,
                             best_risk, best_return, equal_risk, equal_return, out_path):
    """Plots every simulated portfolio on a risk/return scatter, colored by Sharpe ratio."""
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(results_risk, results_return, c=results_sharpe, cmap="viridis", s=8, alpha=0.5)
    plt.colorbar(scatter, label="Sharpe Ratio")
    plt.scatter(best_risk, best_return, c="red", marker="*", s=400, label="Best Sharpe portfolio")
    plt.scatter(equal_risk, equal_return, c="black", marker="X", s=200, label="Equal-weight portfolio")
    plt.title("Monte Carlo Simulation: Risk vs. Return for Random Portfolios")
    plt.xlabel("Expected Annual Risk (Volatility)")
    plt.ylabel("Expected Annual Return")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nChart saved as {out_path}")


def main():
    tickers = ["AAPL", "MSFT", "JNJ", "XOM"]
    num_portfolios = 20000
    risk_free_rate = 0.03

    # Get historical prices and convert to daily returns
    prices = get_price_data(tickers, start="2019-01-01", end="2024-01-01")
    daily_returns = prices.pct_change().dropna()
    mean_daily_returns = daily_returns.mean()
    cov_matrix = daily_returns.cov()

    # Run the simulation
    results_return, results_risk, results_sharpe, all_weights = simulate_portfolios(
        mean_daily_returns, cov_matrix, num_portfolios, risk_free_rate
    )

    # Identify the best-performing portfolio (highest Sharpe ratio)
    best_index = np.argmax(results_sharpe)
    best_weights = all_weights[best_index]
    best_return, best_risk, best_sharpe = results_return[best_index], results_risk[best_index], results_sharpe[best_index]

    # Compare against a simple equal-weight baseline
    equal_weights = np.array([1 / len(tickers)] * len(tickers))
    equal_return, equal_risk, equal_sharpe = portfolio_stats(equal_weights, mean_daily_returns, cov_matrix, risk_free_rate)

    # Report results
    print(f"\nSimulated {num_portfolios:,} random portfolios across {tickers}\n")

    print("BEST PORTFOLIO FOUND (highest Sharpe ratio):")
    for ticker, weight in zip(tickers, best_weights):
        print(f"  {ticker}: {weight:.1%}")
    print(f"  Expected annual return:  {best_return:.1%}")
    print(f"  Expected annual risk:    {best_risk:.1%}")
    print(f"  Sharpe ratio:            {best_sharpe:.2f}")

    print("\nEQUAL-WEIGHT PORTFOLIO (baseline, for comparison):")
    for ticker, weight in zip(tickers, equal_weights):
        print(f"  {ticker}: {weight:.1%}")
    print(f"  Expected annual return:  {equal_return:.1%}")
    print(f"  Expected annual risk:    {equal_risk:.1%}")
    print(f"  Sharpe ratio:            {equal_sharpe:.2f}")

    improvement = (best_sharpe - equal_sharpe) / abs(equal_sharpe) * 100
    print(f"\nOptimized portfolio improves Sharpe ratio by {improvement:.1f}% over equal-weighting.")

    plot_efficient_frontier(results_risk, results_return, results_sharpe,
                             best_risk, best_return, equal_risk, equal_return,
                             out_path="efficient_frontier.png")


if __name__ == "__main__":
    main()
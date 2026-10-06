"""Ornstein-Uhlenbeck (OU) model: fitting and simulation for ENF drift.

The OU process is a mean-reverting stochastic model:

    dX = theta * (mu - X) dt + sigma dW

  - mu     : long-run mean (the grid's average frequency)
  - theta  : mean-reversion speed (how strongly it is pulled back to mu)
  - sigma  : volatility of the random drift

It is the natural model for ENF because grid frequency wanders randomly but
is continually regulated back towards nominal. This module fits the three
parameters to a real ENF series and simulates synthetic series from them.

Fitting uses the fact that the *exact* discretisation of an OU process is an
AR(1) process:

    X[t+1] = a + b * X[t] + e,   b = exp(-theta * dt)

so a simple linear regression of each sample on the previous one recovers the
parameters analytically. Simulation uses the same exact discretisation (not a
Euler approximation), so synthetic series have the correct statistics even for
large dt.
"""

from __future__ import annotations

import numpy as np


def fit_ou(x: np.ndarray, dt: float) -> dict:
    """Fit OU parameters to a 1-D series sampled at interval ``dt`` seconds.

    Returns a dict with theta, mu, sigma, plus the AR(1) coefficients for
    transparency.
    """
    x = np.asarray(x, dtype=np.float64)

    # Estimate mu directly as the sample mean. This is the natural estimator of
    # the long-run frequency and, crucially, lets us centre the series before
    # the regression. ENF values sit near 50-60 Hz while the variation is only
    # ~0.01 Hz, so regressing the raw (un-centred) values causes catastrophic
    # floating-point cancellation -> a spurious b ~= 1 and an exploding mu.
    mu = float(x.mean())
    y = x - mu
    y0, y1 = y[:-1], y[1:]

    # AR(1) coefficient through the origin on the centred series: y1 = b * y0.
    b = float(np.dot(y0, y1) / np.dot(y0, y0))
    b = min(max(b, 1e-6), 1 - 1e-9)       # keep theta finite and positive

    theta = -np.log(b) / dt
    resid = y1 - b * y0
    var_resid = resid.var(ddof=1)
    sigma = np.sqrt(var_resid * 2.0 * theta / (1.0 - b ** 2))

    return {"theta": theta, "mu": mu, "sigma": sigma, "ar_a": mu * (1.0 - b), "ar_b": b}


def simulate_ou(
    theta: float,
    mu: float,
    sigma: float,
    n: int,
    dt: float,
    seed: int | None = None,
    x0: float | None = None,
) -> np.ndarray:
    """Simulate an OU series of length ``n`` using exact discretisation.

    Parameters mirror ``fit_ou``. ``x0`` defaults to ``mu`` (start at the mean).
    """
    rng = np.random.default_rng(seed)
    b = np.exp(-theta * dt)
    step_sd = sigma * np.sqrt((1.0 - b ** 2) / (2.0 * theta))

    x = np.empty(n)
    x[0] = mu if x0 is None else x0
    noise = rng.standard_normal(n)
    for i in range(1, n):
        x[i] = mu + b * (x[i - 1] - mu) + step_sd * noise[i]
    return x


def stationary_std(theta: float, sigma: float) -> float:
    """Theoretical stationary standard deviation of an OU process: sigma/sqrt(2 theta)."""
    return sigma / np.sqrt(2.0 * theta)

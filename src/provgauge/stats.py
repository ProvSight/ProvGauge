"""Small statistics helpers with no dependencies."""

from __future__ import annotations

import math


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default).

    Returns (0.0, 1.0) when n is zero, because no data constrains the value.
    """
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    """Cohen's kappa for two binary raters over the same items.

    Returns None when there are no items. Returns 1.0 when both raters give one
    identical constant verdict, because chance correction is undefined there and
    the raters agree on every item.
    """
    n = len(a)
    if n == 0 or n != len(b):
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected >= 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts.

    `b` counts pairs where only the first arm is correct and `c` pairs where only the
    second is. Under the null hypothesis each discordant pair falls either way with
    probability 0.5, so the test is a binomial test on min(b, c).
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _tango_statistic(b: int, c: int, n: int, delta: float) -> float:
    """Tango's score statistic for the paired difference p(b) - p(c) = delta.

    `b` counts pairs where only the first arm is correct and `c` pairs where only the
    second is. The variance uses the maximum-likelihood estimate of the second
    discordant probability under the restriction that the difference equals `delta`
    (Tango 1998, Statistics in Medicine 17:891-908). At delta = 0 the statistic equals
    the McNemar statistic (b - c) / sqrt(b + c).
    """
    w = -b - c + (2 * n - b + c) * delta
    q21 = (math.sqrt(max(0.0, w * w + 8 * n * c * delta * (1 - delta))) - w) / (4 * n)
    var = n * (2 * q21 + delta * (1 - delta))
    num = b - c - n * delta
    if var <= 0.0:
        return 0.0 if num == 0 else math.copysign(math.inf, num)
    return num / math.sqrt(var)


def paired_score_ci(x: list[bool], y: list[bool], *, level: float = 0.95) -> tuple[float, float]:
    """Tango score interval for mean(x) - mean(y) over paired binary outcomes.

    The interval holds every difference that the score test does not reject at the
    given level. Unlike a percentile bootstrap, it keeps close to its nominal coverage
    when few pairs are discordant (Fagerland, Lydersen and Laake 2014, Statistics in
    Medicine 33:2850-2875). Returns (-1.0, 1.0) when there are no pairs.
    """
    n = len(x)
    if n == 0 or n != len(y):
        return -1.0, 1.0
    b = sum(1 for p, q in zip(x, y, strict=True) if p and not q)
    c = sum(1 for p, q in zip(x, y, strict=True) if q and not p)
    z = _normal_quantile(1 - (1 - level) / 2)
    est = (b - c) / n

    def solve(target: float, lo: float, hi: float) -> float:
        # The statistic decreases in delta, so bisection finds where it crosses target.
        for _ in range(100):
            mid = (lo + hi) / 2
            if _tango_statistic(b, c, n, mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    edge = 1.0 - 1e-12
    lower = -1.0 if _tango_statistic(b, c, n, -edge) <= z else solve(z, -edge, est)
    upper = 1.0 if _tango_statistic(b, c, n, edge) >= -z else solve(-z, est, edge)
    return lower, upper


def _normal_quantile(p: float) -> float:
    """Inverse of the standard normal distribution function, by bisection on erf."""
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def paired_mde(n: int, discordant_rate: float, z_alpha: float = 1.959964, z_power: float = 0.841621) -> float:
    """Smallest accuracy difference a paired McNemar test detects at 80% power and alpha 0.05.

    Uses the normal approximation n = (z_alpha + z_power)^2 * p_disc / delta^2. The
    discordant rate is floored at 1/n, so a run with no discordant pairs does not report
    an MDE of zero.
    """
    if n <= 0:
        return 1.0
    p = max(discordant_rate, 1 / n)
    return min(1.0, (z_alpha + z_power) * math.sqrt(p / n))

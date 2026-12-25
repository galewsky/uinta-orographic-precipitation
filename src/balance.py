"""Monthly accumulation and melt. Temperatures at 3000 m, elevations in m, precipitation in mm."""

import numpy as np

season = np.array([31, 28, 31, 30, 0, 0, 0, 0, 0, 31, 30, 31])
fractions = season / season.sum()


def curves(T, gamma):
    # Breakpoints of accumulation and melt at -1, 0 and +2 deg C.
    result = []
    for t in T:
        z = np.sort(
            np.r_[
                -40000.0,
                40000.0,
                (3000 + (t[:, None] - np.array([-1.0, 0.0, 2.0])) / gamma).ravel(),
            ]
        )
        temp = t - gamma * (z[:, None] - 3000)
        F = np.clip(1 - temp / 2, 0, 1) @ fractions
        M = 5 * 365 / 12 * np.maximum(temp + 1, 0).sum(1)
        req = np.divide(M, F, out=np.full_like(M, np.inf), where=F > 0)
        result.append((z, F, M, req))
    return result


def solve(p, t):
    p = np.asarray(p, dtype=float)
    if np.any(~np.isfinite(p)) or np.any(p <= 0):
        raise ValueError("Expected positive finite annual precipitation")
    lo = np.full_like(p, -10000.0)
    hi = np.full_like(p, 12000.0)
    for i in range(41):
        mid = (hi + lo) / 2
        temp = t - 0.0065 * (mid[..., None] - 3000)
        f = (np.clip(1 - temp / 2, 0, 1) * fractions).sum(-1)
        acc = p * f >= 5 * 365 / 12 * np.maximum(temp + 1, 0).sum(-1)
        lo = np.where(acc, lo, mid)
        hi = np.where(acc, mid, hi)
    return (hi + lo) / 2

import numpy as np
from scipy.ndimage import map_coordinates


def strips(raw, angle, dx=1, full=True):
    # Wind from degrees clockwise from north. Sample at 1 km midpoints.
    along = np.arange(-160 if full else -80, 80) + 0.5
    cross = np.arange(-80, 80) + 0.5
    a = np.deg2rad(angle)
    u, v = -np.sin(a), -np.cos(a)
    xx = (346 + u * along[None, :] - v * cross[:, None]) / dx - 0.5
    yy = (384 + v * along[None, :] + u * cross[:, None]) / dx - 0.5
    assert (
        xx.min() >= 0
        and xx.max() < raw.shape[1] - 1
        and yy.min() >= 0
        and yy.max() < raw.shape[0] - 1
    )
    return map_coordinates(raw, [yy, xx], order=1, prefilter=False).reshape(16, -1, len(along))


def maxbg(sorted_r, supply):
    # r descending. Solve mean(max(b+r,0))=supply for b in mm/day.
    # All prefixes must have sum(r[:k])+k*b <= n*supply.
    n = sorted_r.shape[-1]
    return ((n * supply - np.cumsum(sorted_r, axis=-1)) / np.arange(1, n + 1)).min()


def limit(raw, angle, U, W):
    rates = strips(raw, angle, full=False)
    return maxbg(np.sort(rates.reshape(16, -1), axis=1)[:, ::-1], U * W * 86400 / 160000)

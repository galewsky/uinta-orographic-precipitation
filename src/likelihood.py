"""Integrate the archived 23-glacier likelihood over active days and background."""

import numpy as np
from numba import njit


@njit(cache=True)
def grid(fields, scales, background, indices, indptr, weights, curves, obs):
    result = np.full((len(fields), scales.shape[1], len(background)), -np.inf, np.float32)
    for i in range(len(fields)):
        for d, scale in enumerate(scales[i]):
            loss = np.zeros(len(background))
            for j in range(len(obs)):
                # Sort the glacier pixels by the background needed to make them wet.
                start, end = indptr[j], indptr[j + 1]
                value = fields[i, indices[start:end]] * scale
                order = np.argsort(-value)
                wet = 0
                area = 0.0
                intercept = 0.0
                z, F, M, req = curves[j]
                k = len(z) - 2
                for b, bg in enumerate(background):
                    if loss[b] > 110:
                        continue
                    while wet < len(order) and value[order[wet]] + bg > 0:
                        pixel = order[wet]
                        wt = weights[start + pixel]
                        area += wt
                        intercept += wt * value[pixel]
                        wet += 1
                    p = area * bg + intercept
                    if p <= 0:
                        loss[b] = np.inf
                        continue
                    while k > 0 and req[k] < p:
                        k -= 1
                    den = p * (F[k + 1] - F[k]) - (M[k + 1] - M[k])
                    if den <= 0:
                        loss[b] = np.inf
                        continue
                    ela = z[k] + (M[k] - p * F[k]) * (z[k + 1] - z[k]) / den
                    loss[b] += 0.5 * ((ela - obs[j]) / 100.0) ** 2
            for b in range(len(background)):
                if loss[b] <= 110:
                    result[i, d, b] = -loss[b]
    return result

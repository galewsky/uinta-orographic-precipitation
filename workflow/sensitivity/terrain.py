"""Recompute both cloud delays, preserving the signed field and strip budget."""

import sys
import time

import numpy as np
from numba import njit
from scipy.fft import ifft2

from flow import limit
from invert import prior
from model import Model
from paths import REVIEW as R


@njit
def spectral(k, l, kh2, spec, u, v, N, H, tau, out):
    for j in range(len(l)):
        for i in range(len(k)):
            sig = u * k[i] + v * l[j]
            if sig == 0:
                out[j, i] = 0
            else:
                m2 = (N * N / (sig * sig) - 1) * kh2[j, i]
                if m2 > 0:
                    m = np.sign(sig) * np.sqrt(m2) + 0j
                else:
                    m = 1j * np.sqrt(-m2)
                out[j, i] = spec[j, i] * (1j * sig / ((1 - 1j * m * H) * (1 + 1j * sig * tau) ** 2))


def run(start, npart):
    a = prior()
    model = Model(1)
    f = model.f
    # The archived response uses d/212 with fmax=1. Do the transform with the same scaling.
    params = np.column_stack(
        (
            a.direction_from_deg,
            np.log(a.speed),
            np.log(a.H),
            a.T_lowest_C,
            a.days / 212,
            np.zeros(len(a)),
        )
    )
    x, ok, info = model.transform(params)
    assert ok.all()
    out = np.empty_like(f.spectrum)
    t = time.time()
    ix = np.arange(start, len(a), npart)
    y = np.empty((2, len(ix), len(f.indices)), np.float64)
    z = np.empty((2, len(ix)))
    from core import readfields

    baseline, cap = readfields()
    peak = np.zeros(2)
    for j, i in enumerate(ix):
        theta = x[i, 0] * np.pi / 180
        U, N, H, C = np.exp(x[i, 1:5])
        for l, tau in enumerate((500.0, 2000.0, 1000.0)):
            spectral(
                f.k[0],
                f.l[:, 0],
                f.kh2,
                f.spectrum,
                -U * np.sin(theta),
                -U * np.cos(theta),
                N,
                H,
                tau,
                out,
            )
            m = f.pad
            r = (
                ifft2(out, overwrite_x=True).real[m:-m, m:-m]
                * C
                * 86400
                * f.season_days
                / a.days.iat[i]
            )
            if j % 700 == 0:
                f.tau = tau
                np.testing.assert_allclose(
                    f.signed_orographic_field(x[i]) / a.days.iat[i], r, atol=1.0e-7
                )
            sites = r.ravel()[f.indices]
            ceiling = limit(r, x[i, 0], U, info["TCWV_mm"][i])
            if tau == 1000:
                peak = np.maximum(
                    peak, [np.max(np.abs(sites - baseline[i])), abs(ceiling - cap[i])]
                )
                if peak.max() > 1.0e-6:
                    raise ArithmeticError((i, peak))
            else:
                y[l, j] = sites
                z[l, j] = ceiling
        if j % 250 == 0:
            print(start, j, len(ix), round(time.time() - t, 1), flush=True)
    np.savez(R / f"tau{start}.npz", idx=ix, fields=y, limits=z, peak=peak)
    print("Rechecked baseline", len(ix), "peak errors (mm/day)", peak)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))

"""Closed-form waves, exact water budgets, and the physical sampling footprint."""

import copy

import numpy as np
import pytest
from scipy.fft import fft2, fftfreq
from scipy.optimize import brentq
from terrain import spectral

from flow import limit, maxbg, strips


def wave(sb, h):
    f = copy.copy(sb.f)
    f.pad = 1
    f.spectrum = fft2(h)
    f.k = 2 * np.pi * fftfreq(h.shape[1], 1000)[None, :]
    f.l = 2 * np.pi * fftfreq(h.shape[0], 1000)[:, None]
    f.kh2 = f.k**2 + f.l**2
    return f


def test_flat_terrain_and_zero_frequency(sb):
    f = wave(sb, np.full((16, 32), 1552.0))
    x = np.r_[270.0, np.log([10.0, 0.009, 2200.0, 0.003]), 400.0]
    np.testing.assert_array_equal(f.signed_orographic_field(x), 0.0)
    np.testing.assert_array_equal(f.annual_field(x), 400.0)
    assert limit(np.zeros((620, 540)), 270, 10.0, 10.0) == pytest.approx(54.0)


@pytest.mark.parametrize("mode", [1, 19])
@pytest.mark.parametrize("angle", [270, 90, 225])
def test_periodic_ridge(sb, mode, angle):
    # A real periodic cosine has one positive and one negative Fourier mode.
    # Choosing two wavelengths probes propagating and evanescent modes.
    n = 64
    k = mode * 2 * np.pi / (n * 1000)
    phase = np.broadcast_to(k * 1000 * np.arange(n), (16, n))
    f = wave(sb, 80 * np.cos(phase))
    U, N, H, C = 12.0, 0.009, 2400.0, 0.004
    u = -U * np.sin(np.deg2rad(angle))
    v = -U * np.cos(np.deg2rad(angle))
    s = u * k
    m = (
        np.copysign(k * np.sqrt((N / s) ** 2 - 1), s)
        if abs(s) < N
        else 1j * k * np.sqrt(1 - (N / s) ** 2)
    )
    factor = 1j * s / ((1 - 1j * m * H) * (1 + 1j * s * 1000) ** 2)
    expected = 80 * np.abs(factor) * np.cos(phase + np.angle(factor)) * C * 86400 * 212
    x = np.r_[angle, np.log([U, N, H, C]), 400.0]
    got = f.signed_orographic_field(x)
    np.testing.assert_allclose(got, expected[1:-1, 1:-1], rtol=1e-10, atol=1.0e-8)
    np.testing.assert_allclose(f.annual_field(x), np.maximum(400 + got, 0), atol=1e-8)
    out = np.empty_like(f.spectrum)
    spectral(f.k[0], f.l[:, 0], f.kh2, f.spectrum, u, v, N, H, 1000.0, out)
    np.testing.assert_allclose(np.fft.ifft2(out).real * C * 86400 * 212, expected, atol=1.0e-8)


@pytest.mark.parametrize("angle", [225.0, 244.0, 270.0, 300.0, 315.0])
def test_water_limit_against_direct_integration(angle):
    y, x = np.indices((620, 540))
    r = 60 * np.sin(x / 7.0) - 32 * np.cos(y / 5.0)
    z = strips(r, angle, full=False)
    assert z.shape == (16, 10, 160)
    if angle == 270:
        np.testing.assert_allclose(z.reshape(160, 160), r[304:464, 266:426], atol=1e-10)

    def excess(b):
        return np.maximum(z + b, 0).mean((1, 2)).max() - 86400 * 10 * 10 / 160000

    cap = limit(r, angle, 10, 10)
    assert abs(cap - brentq(excess, -300, 300)) < 1e-9
    assert excess(cap - 1e-5) < 0 < excess(cap + 1e-5)


def test_one_strip_can_reject_a_storm():
    r = np.zeros((16, 1600))
    r[7, :800] = 120
    assert r.mean() < 54
    assert maxbg(r, 54) < 0
    assert maxbg(np.zeros_like(r), 54) == 54


def test_all_glacier_cells_inside_rotating_square(sb):
    y, x = np.unravel_index(sb.f.indices, sb.f.h.shape)
    # The half diagonal of each 1 km pixel is included in this conservative test.
    assert (np.hypot(x + 0.5 - 346, y + 0.5 - 384) + np.sqrt(0.5)).max() < 80

import numpy as np
from scipy.fft import fft2, fftfreq

from balance import curves, fractions
from paths import B

R = B / "bayesian-sb-western-v1"
NAMES = ["direction_from_deg", "U_m_s", "N_s", "H_m", "C_eff_kg_m3"]
LOW = np.array([0.0, np.log(2), np.log(0.0002), np.log(500), np.log(1e-6)])
HIGH = np.array([360.0, np.log(30), np.log(0.02), np.log(6000), np.log(0.1)])
BASE = "g6.5_c9.3_a1.0"


def physical(x):
    return np.r_[x[0] % 360, np.exp(x[1:])]


class Forward:
    def __init__(self, resolution=1, case=BASE, tau=1000):
        d = np.load(R / f"inputs/terrain-{resolution}km.npz")
        h = d["terrain"]
        self.h = h
        self.dx = float(d["dx"])
        self.pad = int(d["pad"])
        self.weights = d["weights"]
        self.n = len(self.weights)
        pad = self.pad
        a = np.pad(h - h.mean(), pad, mode="edge").astype(np.float64)
        ramp = np.sin(np.linspace(0, np.pi / 2, pad)) ** 2
        a *= (
            np.r_[ramp, np.ones(h.shape[0]), ramp[::-1]][:, None]
            * np.r_[ramp, np.ones(h.shape[1]), ramp[::-1]][None, :]
        )
        self.spectrum = fft2(a)
        self.k = 2 * np.pi * fftfreq(a.shape[1], self.dx)[None, :]
        self.l = 2 * np.pi * fftfreq(a.shape[0], self.dx)[:, None]
        self.kh2 = self.k**2 + self.l**2
        self.tau = tau
        flat = self.weights.reshape(self.n, -1)
        self.indices = np.flatnonzero(flat.sum(axis=0) > 0)
        self.W = flat[:, self.indices]
        g = np.load(R / "inputs/glacier-response.npz")
        self.observed = g["observed_ELA"]
        self.fractions = fractions
        self.season_days = 212
        self.case = case
        self.T = g[case + "_T"]
        self.gamma = float(g[case + "_gamma"])
        self.curves = curves(self.T, self.gamma)

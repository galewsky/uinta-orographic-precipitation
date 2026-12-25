"""Separate SB-closure inversion; existing forward model and files are read-only."""

import numpy as np

from forward_background import BackgroundForward
from thermo import primary

LOW = np.array([180, np.log(2), np.log(500), -30, 0, 0.0])
HIGH = np.array([540, np.log(30), np.log(6000), 10, 1, 5000.0])
NAMES = ["direction_unwrapped", "log_U", "log_H", "T_C", "activity_scaled", "P_background_mm"]


class Model:
    def __init__(self, resolution=1):
        self.f = BackgroundForward(resolution=resolution)
        self.fmax = 1.0

    def transform(self, y):
        y = np.asarray(y)
        h = np.exp(y[..., 2])
        z = primary(y[..., 3] + 273.15, h, 83000.0)
        n = np.sqrt(np.maximum(z["N2"], 0))
        f = y[..., 4] * self.fmax
        c = f * z["Cw"]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.stack(
                [y[..., 0], y[..., 1], np.log(n), y[..., 2], np.log(c), y[..., 5]], axis=-1
            )
        valid = (n >= 0.0002) & (n <= 0.02) & (c >= 1e-6) & (c <= 0.1) & (f > 0) & (f <= self.fmax)
        return (
            x,
            valid,
            dict(
                N_s=n,
                H_m=h,
                C_eff=c,
                Cw=z["Cw"],
                activity_fraction=f,
                active_days=f * self.f.season_days,
                TCWV_mm=z["W_inf"],
                gamma_K_km=z["gamma"] * 1000,
            ),
        )

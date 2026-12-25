"""Standard SB background variant: truncate AFTER adding background precipitation.

P(x,y)=max(P_inf + C_eff * raw_SB(x,y) * seconds_in_season, 0).
P_inf is uniform seasonal precipitation in mm, NOT background vapor or lake flux.
Uses the same prescribed monthly fractions as the orographic component.
"""

import numpy as np
from scipy.fft import ifft2

from forward import Forward, physical


class BackgroundForward(Forward):
    def signed_orographic_field(self, x):
        theta, U, N, H, C = physical(x[:5])
        theta = np.deg2rad(theta)
        u = -U * np.sin(theta)
        v = -U * np.cos(theta)
        sigma = u * self.k + v * self.l
        m2 = (N * N / np.where(sigma == 0, 1, sigma * sigma) - 1) * self.kh2
        m = np.where(
            m2 >= 0, np.sign(sigma) * np.sqrt(np.maximum(m2, 0)), 1j * np.sqrt(np.maximum(-m2, 0))
        )
        transfer = 1j * sigma / ((1 - 1j * m * H) * (1 + 1j * sigma * self.tau) ** 2)
        transfer[sigma == 0] = 0
        raw = ifft2(self.spectrum * transfer).real
        raw = raw[self.pad : -self.pad, self.pad : -self.pad]
        return raw * C * 86400 * self.season_days

    def annual_field(self, x):
        return np.maximum(x[5] + self.signed_orographic_field(x), 0)

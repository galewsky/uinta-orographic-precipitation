"""Explicit SB-equivalent closures; positive Gamma denotes cooling with height."""

import numpy as np

G = 9.80665
RD = 287.05
RV = 461.5
EPS = 0.622
CP = 1004.7
SB_RV = 461.0
SB_L = 2.5e6


def es(T):
    return 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))


def rs(T, p):
    return EPS * es(T) / (p - es(T))


def rho_s(T):
    return es(T) / (RV * T)


def gm(T, p):
    r = rs(T, p)
    L = 2.501e6 - 2370 * (T - 273.15)
    return G / CP * (1 + L * r / (RD * T)) / (1 + L * L * r * EPS / (CP * RD * T * T))


def profile(T0, gamma, p0, top=1000.0, dz=50.0):
    T0, gamma = np.broadcast_arrays(T0, gamma)
    z = np.arange(0, top + 0.1, dz)
    T = T0[..., None] - gamma[..., None] * z
    p = np.empty_like(T)
    p[..., 0] = p0
    for j in range(1, len(z)):
        tm = 0.5 * (T[..., j - 1] + T[..., j])
        pp = p[..., j - 1]
        guess = pp * np.exp(-G * dz / (RD * tm))
        for _ in range(4):
            r = rs(tm, np.sqrt(pp * guess))
            tv = tm * (1 + r / EPS) / (1 + r)
            guess = pp * np.exp(-G * dz / (RD * tv))
        p[..., j] = guess
    return z, T, p


def primary(T0, H, p0=83000.0, local=False):
    T0, H = np.broadcast_arrays(T0, H)
    gamma = SB_RV * T0 * T0 / (SB_L * H)
    if local:
        mean_gm = gm(T0, p0)
    else:
        z, T, p = profile(T0, gamma, p0)
        mean_gm = np.trapezoid(gm(T, p), z, axis=-1) / 1000.0
    n2 = G / T0 * (mean_gm - gamma)
    rho = rho_s(T0)
    return dict(
        gamma=gamma,
        gm=mean_gm,
        N2=n2,
        Cw=rho * mean_gm / gamma,
        W_inf=rho * H,
        W_3km=rho * H * (-np.expm1(-3000 / H)),
    )

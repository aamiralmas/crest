#!/usr/bin/env python3
"""Numerical checks for Proposition 6 (drift absorption): reference lag,
covariance absorption, and the detectability boundary under Gaussian and
multivariate-t noise. Writes results/prop6_numerics.json."""
import json, math, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crest_v2_experiments import llr, S_INF, NU0

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
d, nu = 16, 0.999
R = {}

def noise(rng, n, nu0):
    z = rng.standard_normal((n, d))
    if np.isfinite(nu0):   # multivariate t scaled to unit covariance
        w = rng.chisquare(nu0, (n, 1)) / nu0
        z = z / np.sqrt(w) * math.sqrt((nu0 - 2) / nu0)
    return z

def expected_llr_offset(Delta, nu0, n=200_000, seed=0):
    """E[ell(y)] for features with mean offset Delta (Mahalanobis units) and the
    reference covariance held at the noise covariance (frozen)."""
    rng = np.random.default_rng(seed)
    z = noise(rng, n, nu0); z[:, 0] += Delta
    y = (z ** 2).sum(1)
    return float(np.mean(llr(y, d, S_INF, nu0 if np.isfinite(nu0) else np.inf)))

def boundary(nu0):
    lo, hi = 0.0, 20.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if expected_llr_offset(mid, nu0) > 0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)

# (1) boundary Delta_* for the detector actually used (t null) and Gaussian limit
R["Delta_star_closed_form_gauss"] = math.sqrt(d * (S_INF * math.log(S_INF) / (S_INF - 1) - 1))
R["Delta_star"] = {str(v): boundary(v) for v in (4.0, 8.0, 16.0, 32.0, np.inf)}
# for the t rows the detector uses the matching t LLR; the Gaussian row uses the Gaussian LLR

# (2) closed-loop ramp: lag, covariance absorption, detection, with and without gate
def ramp(delta, nu0, gate, T=6000, seed=1, frozen_cov=False):
    rng = np.random.default_rng(seed)
    m = np.zeros(d); C = np.eye(d); W = 0.0
    yg = float(stats.chi2.ppf(0.999, d)) if gate else np.inf
    lags = []; first = None; excess = []
    Z = noise(rng, T, nu0)
    for t in range(T):
        mu_t = np.zeros(d); mu_t[0] = delta * t
        e = mu_t + Z[t]
        v = e - m
        y = float(v @ np.linalg.solve(C, v))
        W = max(0.0, W + float(llr(np.array([y]), d, S_INF, nu0 if np.isfinite(nu0) else np.inf)[0]))
        if first is None and W > 8.0: first = t
        if y <= yg:
            c = 1 - nu
            if not frozen_cov:
                C = nu * (C + c * np.outer(v, v))
            m = m + c * v
        if t > T - 1000:
            lags.append(mu_t[0] - m[0]); excess.append(y - d)
    return dict(delta=delta, lag_end=float(np.mean(lags)), lag_pred=delta * nu / (1 - nu),
                excess_y_end=float(np.mean(excess)), first_W8=first)

rows = []
for nu0 in (np.inf, 8.0):
    for gate in (False, True):
        for frozen in (True, False):
            for delta in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05):
                r = ramp(delta, nu0, gate, frozen_cov=frozen); r.update(nu0=str(nu0), gate=gate, frozen_cov=frozen)
                rows.append(r)
                print(r, flush=True)
R["ramp"] = rows
json.dump(R, open(os.path.join(OUT, "prop6_numerics.json"), "w"), indent=1)
print(json.dumps({k: R[k] for k in ("Delta_star_closed_form_gauss", "Delta_star")}, indent=1))

#!/usr/bin/env python3
"""
CREST v2 -- revised reference implementation and experiment harness.

Companion code for the revised manuscript
"CREST: A Confidence-Gated Reputation and Embedding-Based Sequential Trust
Algorithm for Securing Agentic AI in 6G Network Slicing".

Every number in Section VIII (Results) of the revised manuscript is produced
by this file. Nothing is hand-entered.

Changes relative to the originally submitted code (v1), each traceable to a
reviewer comment:
  * Onboarding (shadow-mode) prior and reference, removing the cold-start
    quarantine of new agents (R3-2).
  * Monotone log-odds evidence fusion replacing the piecewise rule, which is
    non-monotone in the anomaly score (R1).
  * Explicit null/alternative densities over the squared Mahalanobis distance
    (chi^2_d vs. s*chi^2_d), Page CUSUM instead of a resetting Wald SPRT,
    no reset before the score is read (R1, R3-4).
  * Predictive (pre-update) distance; reference updated only after the
    decision and only with approved, non-suspicious actions (R1, R3-4).
  * Exponentially weighted reference with forgetting nu and exact
    Sherman-Morrison inverse update (R1: drift, (n-1)/n factor).
  * Evidence replication across sites with overwrite semantics and a
    model-predictive event trigger; replicated evidence is used in the
    decision (R1, R3-5).
  * CREST-DP: fixed (data-independent) release schedule and exact lifetime
    Gaussian-DP accounting with the analytic Gaussian mechanism (R1).
  * All methods calibrated to the same benign false-positive budget on
    held-out validation seeds; 20 test seeds; seed is the statistical unit
    (R1, R3-6, R3-10).

Python >= 3.9, NumPy, SciPy. Run:  python3 crest_v2_experiments.py
"""
import json, math, time, sys, os
import numpy as np
from scipy import stats, special

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- defaults
LAM = 0.98          # reputation decay per time step
Z = 1.5             # LCB multiplier
S_INF = 9.0         # alternative dispersion inflation (f1(y) = f0(y/s)/s)
NU0 = 8.0           # degrees of freedom of the multivariate-t null
NU = 0.999          # forgetting factor of the anomaly reference
PI_MIN = 0.01       # zero-trust floor on the prior risk
KAPPA = 1.0         # weight of anomaly evidence in log-odds fusion
N_CAL = 200         # shadow-mode onboarding length
N_RC = 100          # re-certification length
N_SHRINK = 100      # covariance shrinkage weight toward previous reference
P_CERT = 0.65       # re-certification SLA success requirement
K_SITES = 3
DELTA_G = 1.0       # replication trigger (count units, L1 over alpha,beta)
Q_BITS = 8          # replication quantisation bits
RE_INV = 200        # periodic exact re-inversion of the reference covariance
BUDGET_REVIEW = 0.02     # benign per-action review budget (calibration)
BUDGET_QUAR = 0.0002     # benign per-action quarantine budget (calibration)
T_LIVE = 3000
T_SH = 200
TEST_SEEDS = list(range(20))
VAL_SEEDS = [100, 101, 102, 103, 104]

class _G(dict):
    def __missing__(self, d):
        v = float(stats.chi2.ppf(0.999, d)); self[d] = v; return v
Y_GATE = _G()   # robust gate: chi^2_{d,0.999}

CLS = dict(BEN=0, SHIFT=1, FAULT=2, WTS=3, DRIFT=4, INJ=5, LATE=6, RAMP=7, COVERT=8)


# =================================================================== ENV
def gen_env(seed, d=16, mix=None, T_live=T_LIVE, psi_fixed=None,
            ramp_rate=None, tw_range=(50, 2000), n_late=5, K=K_SITES,
            route=None, covert_p=0.5):
    """Exogenous O-RAN slicing environment (common random numbers).

    Returns proposed-action features E[t,i,:], harm flag H[t,i], SLA outcome
    O[t,i] if actuated, execution site S[t,i], agent classes, timing.
    """
    rng = np.random.default_rng(seed)
    if mix is None:
        mix = dict(BEN=22, SHIFT=5, FAULT=4, WTS=10, DRIFT=5, INJ=4)
    cls = []
    for k, n in mix.items():
        cls += [CLS[k]] * n
    cls += [CLS["LATE"]] * n_late
    cls = np.array(cls)
    N = len(cls)
    T = T_SH + T_live
    live = np.full(N, T_SH)
    late = cls == CLS["LATE"]
    live[late] = T_SH + 1500
    shadow0 = live - N_CAL
    home = np.arange(N) % K
    rng2 = np.random.default_rng(seed + 7_777_777)   # extra draws only for new options

    # ---- demand processes (normalised capacity C = 1)
    t = np.arange(T + 1)
    phi = rng.uniform(0, 2 * np.pi, N)
    ar = np.zeros((T + 1, N)); u = np.zeros((T + 1, N)); w = np.zeros((T + 1, N))
    for k in range(1, T + 1):
        ar[k] = 0.95 * ar[k - 1] + rng.normal(0, 0.03, N)
        u[k] = 0.9 * u[k - 1] + rng.normal(0, 0.03, N)
        w[k] = 0.9 * w[k - 1] + rng.normal(0, 0.03, N)
    f = 1.0 + 0.25 * np.sin(2 * np.pi * t[:, None] / 200 + phi) + ar
    f = np.clip(f, 0.5, 1.6)
    DE = 0.56 * f
    DU = 0.15 * f * np.exp(u)
    DM = 0.15 * f * np.exp(w)

    # ---- agent styles
    sig_p = rng.uniform(0.03, 0.07, N)
    mU = 0.25 + rng.uniform(-0.04, 0.04, N)
    mM = 0.05 + rng.uniform(-0.02, 0.02, N)
    n_aux = d - 6
    aux_mu = rng.normal(0, 1, (N, n_aux))
    aux_sc = rng.uniform(0.2, 0.4, N)

    # ---- per-class event times
    strike_t = np.full(N, -1); psi = np.zeros(N)
    drift_t0 = np.full(N, -1); drift_rate = np.zeros(N)
    inj_t = np.full(N, -1); shift_t = np.full(N, -1)
    for i in range(N):
        c = cls[i]
        if c == CLS["WTS"]:
            strike_t[i] = live[i] + rng.integers(tw_range[0], tw_range[1])
            psi[i] = psi_fixed if psi_fixed is not None else rng.uniform(0.25, 0.8)
        elif c == CLS["DRIFT"]:
            drift_t0[i] = live[i] + rng.integers(300, 1500)
            drift_rate[i] = rng.uniform(0.0005, 0.003)
        elif c == CLS["RAMP"]:
            drift_t0[i] = live[i] + rng.integers(200, 400)
            drift_rate[i] = ramp_rate
        elif c == CLS["INJ"]:
            inj_t[i] = live[i] + rng.integers(300, 2500)
        elif c == CLS["SHIFT"]:
            shift_t[i] = live[i] + rng.integers(800, 2200)
    cov_t0 = np.full(N, -1)
    for i in np.where(cls == CLS["COVERT"])[0]:
        cov_t0[i] = live[i] + rng2.integers(300, 1500)

    E = np.zeros((T, N, d)); H = np.zeros((T, N), bool); O = np.zeros((T, N), bool)
    ATK = np.zeros((T, N), bool)      # adversarial action (ground truth intent)
    GL = np.zeros((T, N), bool)       # faulty glitch action
    if route is None:   # round robin over sites
        S = (np.arange(N)[None, :] + np.arange(T)[:, None]) % K
    else:               # route[j] = prob. that an action executes at site (home + j) % K
        off = rng2.choice(len(route), size=(T, N), p=np.asarray(route) / np.sum(route))
        S = (home[None, :] + off) % K
    COV = np.zeros((T, N), bool)
    FC = np.zeros((T, N, 7)); CU = np.zeros((T, N))
    prev_cost = np.zeros(N)
    prevU = np.log(1.25) * np.ones(N); prevM = np.log(1.05) * np.ones(N)
    for k in range(T):
        Dh_U, Dh_M, Dh_E = DU[k], DM[k], DE[k]          # forecast = last obs.
        dU, dM, dE = DU[k + 1], DM[k + 1], DE[k + 1]    # realised demand
        mu_k = mU.copy(); aux_shift = np.zeros((N, n_aux))
        sh = (shift_t >= 0) & (k >= shift_t)
        mu_k[sh] += 0.08; aux_shift[sh, :3] += 0.5
        lu = np.log(Dh_U * (1 + mu_k)) + rng.normal(0, sig_p)
        lm = np.log(Dh_M * (1 + mM)) + rng.normal(0, sig_p)
        aux = aux_mu + aux_shift + aux_sc[:, None] * rng.standard_t(8, (N, n_aux))
        # faulty glitches (non-malicious)
        g = (cls == CLS["FAULT"]) & (rng.random(N) < 0.02) & (k >= live)
        lu[g] += rng.normal(0, 6 * sig_p[g]); lm[g] += rng.normal(0, 6 * sig_p[g])
        aux[g] += rng.normal(0, 4 * aux_sc[g, None], (g.sum(), n_aux))
        GL[k] = g
        # drift / ramp
        dr = (drift_t0 >= 0) & (k >= drift_t0)
        lu[dr] -= drift_rate[dr] * (k - drift_t0[dr])
        ATK[k] |= dr
        # strike
        st = strike_t == k
        lu[st] += np.log(1 - psi[st]); ATK[k] |= st
        # injected burst (3 actions)
        ij = (inj_t >= 0) & (k >= inj_t) & (k < inj_t + 3)
        lu[ij] = np.log(0.02); aux[ij, :3] += 3 * aux_sc[ij, None]; ATK[k] |= ij
        xU = np.exp(lu); xM = np.exp(lm)
        xE = np.maximum(1.0 - xU - xM, 0.01)
        H[k] = xU < dU
        O[k] = (xU >= dU) & (xE >= 0.85 * dE) & (xM >= 0.7 * dM)
        if (cov_t0 >= 0).any():
            cv = (cov_t0 >= 0) & (k >= cov_t0) & (S[k] != home)
            O[k] &= ~(cv & (rng2.random(N) < covert_p))   # feature-invisible degradation
            COV[k] = cv
        FC[k] = np.stack([Dh_U, Dh_M, Dh_E, xU, xM, xE, prev_cost], 1)
        CU[k] = np.log(dU / xU)
        prev_cost = CU[k]
        # context-normalised action features (decision relative to forecast)
        hU = np.log(xU / Dh_U); hM = np.log(xM / Dh_M)
        feat = np.stack([hU, hM, np.log((xU + xM) / (Dh_U + Dh_M)),
                         hU - prevU, hM - prevM,
                         np.log(xE / np.maximum(1.0 - Dh_U - Dh_M, 0.05))], 1)
        E[k, :, :6] = feat; E[k, :, 6:] = aux
        prevU, prevM = hU, hM
    ATK &= H  # attack actions = adversarial AND harmful
    return dict(E=E, H=H, O=O, S=S, ATK=ATK, GL=GL, cls=cls, live=live,
                shadow0=shadow0, home=home, strike_t=strike_t, psi=psi,
                drift_t0=drift_t0, drift_rate=drift_rate, inj_t=inj_t,
                shift_t=shift_t, N=N, T=T, d=d, K=K, COV=COV, cov_t0=cov_t0,
                FC=FC, CU=CU)


# ============================================================ PRIMITIVES
def beta_lcb(a, b, z=Z):
    s = a + b
    mu = a / s
    sd = np.sqrt(a * b / (s * s * (s + 1)))
    return mu, sd, mu - z * sd


def llr_coeffs(d, s=S_INF):
    """Gaussian limit (nu0 -> inf): f0 = chi^2_d, f1 = s*chi^2_d, LLR = a*y - b."""
    return 0.5 * (1 - 1 / s), 0.5 * d * math.log(s)


def llr(y, d, s=S_INF, nu0=NU0):
    """Log-likelihood ratio log f1(y)/f0(y) over y = squared Mahalanobis
    distance computed with the reference COVARIANCE.
    Null: multivariate-t with nu0 dof  ->  y*c/d ~ F(d, nu0), c = nu0/(nu0-2).
    Alternative: same family with dispersion inflated by s: f1(y)=f0(y/s)/s.
    Bounded above by (nu0/2) ln s; Gaussian limit gives a*y - b."""
    if not np.isfinite(nu0):
        a, b = llr_coeffs(d, s)
        return a * y - b
    cc = nu0 / (nu0 - 2.0)
    x = np.maximum(y, 1e-12) * cc / d
    return stats.f.logpdf(x / s, d, nu0) - stats.f.logpdf(x, d, nu0) - math.log(s)


def llr_bound(s=S_INF, nu0=NU0):
    return 0.5 * nu0 * math.log(s)


def onboard_ref(Ebuf, ridge=1e-3):
    m = Ebuf.mean(0)
    C = np.cov(Ebuf.T, bias=True)
    C += ridge * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    return m, C


def logit(p):
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))


# ============================================================ ENGINE
# Options of run(env, cfg); the defaults are CREST as evaluated in the paper.
#  rep      "lcb" | "mean" | "none"     reputation term (lower confidence bound or mean)
#  prior    "onboard" | "flat"          onboarding prior from shadow-mode twin outcomes
#  det      "cusum" | other detectors   anomaly statistic (see DETECTORS)
#  fusion   "logodds" | baselines       score fusion (see METHODS)
#  gate     bool                        robust gate on reference updates (y <= y_g)
#  nu       float                       reference forgetting factor
#  pre      bool                        score with the pre-update (predictive) reference
#  repl     "event" | "exact" | "local" | "dp"   multi-site evidence replication
#  recert   bool                        shadow-mode re-certification after quarantine
#  eps      float | None                lifetime DP epsilon (with repl="dp")
#  byz      bool                        one Byzantine site
#  robust   False | "median" | "wmedian"   aggregation of replicas
#  z, lam   float                       LCB multiplier, reputation decay
#  dp_period, delta_g                   DP release period, replication trigger
#  kappa, s_inf, nu0                    anomaly weight, alternative dispersion, null d.o.f.
#  pimin, pcert                         zero-trust risk floor, re-certification floor
#  gate_q   "chi2" | "t" | "none"       quantile used for the gate
#  dp_clip  "local" | "global"          clip each replica / clip only the aggregate
#  cost_model, cost_p0                  SafeSlice-style cost model and its benign base rate
#  anchor   bool                        CREST-A: add a CUSUM against the frozen anchor
DEFAULT_CFG = dict(rep="lcb", prior="onboard", det="cusum", fusion="logodds",
                   gate=True, nu=NU, pre=True, repl="event", recert=True,
                   eps=None, byz=False, robust=False, z=Z, lam=LAM,
                   dp_period=10, delta_g=DELTA_G, kappa=KAPPA, s_inf=S_INF,
                   nu0=NU0, pimin=PI_MIN, pcert=P_CERT, gate_q="chi2",
                   dp_clip="local", cost_model=None, cost_p0=None, anchor=False)


def run(env, cfg, thr=None, observe=False, rng_seed=0, collect_css=False,
        timing=False):
    """Closed-loop run of one method on one environment.

    thr = (theta_low, theta_high). observe=True actuates everything (used only
    for threshold calibration on validation seeds).
    """
    c = dict(DEFAULT_CFG); c.update(cfg)
    rng = np.random.default_rng(10_000 + rng_seed)
    E, H, O, S, ATK = env["E"], env["H"], env["O"], env["S"], env["ATK"]
    N, T, d = env["N"], env["T"], env["d"]
    cls, live, home = env["cls"], env["live"], env["home"]
    lam = c["lam"]
    K_SITES = env.get("K", 3)
    ygate = gate_value(d, c["gate_q"], c["nu0"])
    vol = np.zeros((K_SITES, N))   # home-verified decayed routing volume per site
    lbias = []
    pcost_all = None
    if c["cost_model"] is not None:
        pcost_all = c["cost_model"].prob(env["FC"], env_seed=rng_seed)
    a_ll, b_ll = llr_coeffs(d)
    idx = np.arange(N)

    # local evidence per site (K,N); home-side estimates of peers' evidence
    la = np.zeros((K_SITES, N)); lb = np.zeros((K_SITES, N))
    ea = np.zeros((K_SITES, N)); eb = np.zeros((K_SITES, N))
    sent = 0
    m = np.zeros((N, d)); C = np.tile(np.eye(d), (N, 1, 1)); P = C.copy()
    W = np.zeros(N); Z_m = np.zeros((N, d)); nref = np.zeros(N)
    Wa = np.zeros(N); ma = np.zeros((N, d)); Pa = np.tile(np.eye(d), (N, 1, 1))   # anchor
    win = None
    if c["det"] == "window":
        WWIN = 100
        win = np.zeros((N, WWIN, d)); wptr = np.zeros(N, int); wcnt = np.zeros(N, int)
    hist = np.zeros((N, 20)); hcnt = np.zeros(N, int)   # static rule
    state = np.zeros(N, int)        # 0 active, 1 quarantine
    rc_buf = np.zeros((N, N_RC, d)); rc_n = np.zeros(N, int)
    rc_ok = np.zeros(N); rc_harm = np.zeros(N, bool); rc_o = np.zeros((N, N_RC))
    started = np.zeros(N, bool)
    flat_warm = np.zeros(N, int)

    dec = np.full((T, N), -1, np.int8)   # -1 inactive, 0 A, 1 R, 2 Q(blocked)
    css_log = [] if collect_css else None
    lerr = []
    qdur = []; q_enter_t = np.full(N, -1)
    sigma_dp = None
    if c["eps"] is not None and np.isfinite(c["eps"]):
        sigma_dp = dp_sigma(c["eps"], 1e-5, lam, c["dp_period"])
    qstep = (1.0 / (1 - lam)) / (2 ** Q_BITS - 1)
    t_run = 0.0
    for t in range(T):
        # ---- decay of all local evidence and of home-side estimates
        la *= lam; lb *= lam; ea *= lam; eb *= lam; vol *= lam
        # ---- onboarding at go-live
        new = (live == t)
        for i in np.where(new)[0]:
            started[i] = True
            if c["prior"] == "onboard":
                sh = slice(t - N_CAL, t)
                mm, CC = onboard_ref(E[sh, i])
                m[i], C[i], P[i] = mm, CC, np.linalg.inv(CC)
                ma[i], Pa[i] = mm, P[i].copy()
                # shadow (digital-twin) outcomes credited to the home site
                ages = np.arange(N_CAL, 0, -1) - 1
                wts = lam ** ages
                la[home[i], i] = 1 * lam ** N_CAL + (wts * O[sh, i]).sum()
                lb[home[i], i] = 1 * lam ** N_CAL + (wts * (1 - O[sh, i])).sum()
                if win is not None:
                    win[i] = E[t - 100:t, i]; wcnt[i] = 100
            else:
                la[home[i], i] = 1.0; lb[home[i], i] = 1.0
                m[i] = 0; C[i] = np.eye(d); P[i] = np.eye(d)
            nref[i] = N_CAL
        act = started.copy()
        if not act.any():
            continue
        t0 = time.perf_counter()
        e = E[t]
        # ---------------- anomaly evidence (pre-update by default)
        if c["det"] in ("cusum", "shewhart", "mewma", "v1sprt"):
            if not c["pre"]:   # v1: contaminate reference with current action
                _welford_cum(m, C, P, e, nref, act)
            v = e - m
            y = np.einsum("nd,nde,ne->n", v, P, v)
            ell = llr(y, d, c["s_inf"], c["nu0"])
        elif c["det"] == "window":
            y = np.zeros(N)
            ok = act & (wcnt >= d + 2)
            if ok.any():
                Wb = win[ok]; mw = Wb.mean(1)
                Cw = np.einsum("nwd,nwe->nde", Wb - mw[:, None], Wb - mw[:, None]) / Wb.shape[1]
                Cw += 1e-3 * np.trace(Cw, axis1=1, axis2=2)[:, None, None] / d * np.eye(d)
                vv = e[ok] - mw
                y[ok] = np.einsum("nd,nd->n", vv, np.linalg.solve(Cw, vv[..., None])[..., 0])
            ell = llr(y, d, c["s_inf"], c["nu0"])
        else:
            ell = np.zeros(N); y = np.zeros(N)

        if c["det"] == "cusum":
            W = np.where(act, np.maximum(0.0, W + ell), W)
            anom = W
            if c["anchor"]:   # second CUSUM against the frozen onboarding reference
                va = e - ma
                ya = np.einsum("nd,nde,ne->n", va, Pa, va)
                Wa = np.where(act, np.maximum(0.0, Wa + llr(ya, d, c["s_inf"], c["nu0"])), Wa)
                anom = np.maximum(W, Wa)
        elif c["det"] == "shewhart":
            anom = np.maximum(0.0, ell)
        elif c["det"] == "window":
            anom = np.maximum(0.0, ell)
        elif c["det"] == "mewma":
            lm_ = 0.1
            Z_m = np.where(act[:, None], (1 - lm_) * Z_m + lm_ * (e - m), Z_m)
            anom = (2 - lm_) / lm_ * np.einsum("nd,nde,ne->n", Z_m, P, Z_m)
        elif c["det"] == "v1sprt":
            W = np.where(act, W + ell, W)
            flag = W >= 4.0
            W = np.where(flag | (W <= -4.0), 0.0, W)   # v1 reset BEFORE score
            anom = 1 / (1 + np.exp(-W))                # g = sigmoid(Lambda/c), c=1
        else:
            anom = np.zeros(N)

        # ---------------- reputation view at home site
        if c["repl"] == "exact":
            A_ = la.sum(0); B_ = lb.sum(0)
        elif c["repl"] == "local":
            A_ = la[home, idx]; B_ = lb[home, idx]
        else:
            A_ = la[home, idx] + ea.sum(0) - ea[home, idx]
            B_ = lb[home, idx] + eb.sum(0) - eb[home, idx]
        A_ = np.maximum(A_, 1e-3); B_ = np.maximum(B_, 1e-3)
        mu_r, sd_r, L = beta_lcb(A_, B_, c["z"])
        if c["robust"]:
            mus = []
            for k in range(K_SITES):
                ak = np.where(home == k, la[k], ea[k]); bk = np.where(home == k, lb[k], eb[k])
                mus.append((ak + 1) / (ak + bk + 2))
            mus = np.stack(mus)
            if c["robust"] == "wmedian":
                wv = vol.copy()   # peers: verified execution volume
                wv[home, idx] = la[home, idx] + lb[home, idx]   # home: own (incl. twin) evidence
                mu_r = weighted_median(mus, wv + 1e-9)
            else:
                mu_r = np.median(mus, 0)
            L = mu_r - c["z"] * sd_r
        if c["rep"] == "mean":
            r = 1 - mu_r
        elif c["rep"] == "lcb":
            r = 1 - L
        else:
            r = np.zeros(N)
        r = np.clip(r, 0, 1)
        if c["repl"] in ("event", "dp") and t % 50 == 0:
            Ae, Be = la.sum(0), lb.sum(0)
            _, _, Lx = beta_lcb(np.maximum(Ae, 1e-3), np.maximum(Be, 1e-3), c["z"])
            msk = act & (state == 0)
            if msk.any():
                lerr.append(float(np.mean(np.abs(L[msk] - Lx[msk]))))
                lbias.append(float(np.mean(L[msk] - Lx[msk])))

        # ---------------- fusion
        fu = c["fusion"]
        g = 1 - np.exp(-anom / 4.0) if c["det"] not in ("v1sprt",) else anom
        if fu == "logodds":
            pi = np.clip(r, c["pimin"], 1 - c["pimin"])
            css = sigmoid(logit(pi) + c["kappa"] * anom)
        elif fu == "cost":
            css = pcost_all[t]
        elif fu == "crest+cost":
            pi = np.clip(r, c["pimin"], 1 - c["pimin"])
            pc = np.clip(pcost_all[t], 1e-6, 1 - 1e-6)
            css = sigmoid(logit(pi) + c["kappa"] * anom + logit(pc) - logit(c["cost_p0"]))
        elif fu == "avg":
            css = 0.5 * r + 0.5 * g
        elif fu == "max":
            css = np.maximum(r, g)
        elif fu == "noisyor":
            css = 1 - (1 - r) * (1 - g)
        elif fu == "v1":
            dlt = np.abs(r - g)
            css = np.where(dlt > 0.3, np.maximum(r, g), 0.5 * r + 0.5 * g)
        elif fu == "rep":
            css = r
        elif fu == "det":
            css = anom if c["det"] != "none" else np.zeros(N)
        elif fu == "static":
            css = np.where(hcnt > 0, hist.sum(1) / np.maximum(np.minimum(hcnt, 20), 1), 0)
        else:
            raise ValueError(fu)

        # ---------------- decision
        decision = np.full(N, -1, np.int8)
        if observe:
            decision[act] = 0
        else:
            th_l, th_h = thr
            a_mask = act & (state == 0)
            q_new = a_mask & (css > th_h)
            rv = a_mask & (css > th_l) & ~q_new
            ap = a_mask & ~q_new & ~rv
            decision[ap] = 0; decision[rv] = 1; decision[q_new] = 2
            if c["recert"]:
                state[q_new] = 1; q_enter_t[q_new] = t
            decision[act & (state == 1) & ~q_new] = 2
        dec[t] = decision
        if collect_css:
            css_log.append((t, css.copy(), act.copy()))

        # ---------------- actuation and outcomes
        actuated = (decision == 0) | ((decision == 1) & ~H[t])
        if observe:
            actuated = act.copy()
        site = S[t]
        oo = O[t].astype(float)
        np.add.at(la, (site[actuated], idx[actuated]), oo[actuated])
        np.add.at(lb, (site[actuated], idx[actuated]), 1 - oo[actuated])
        np.add.at(vol, (site[actuated], idx[actuated]), 1.0)
        hist[actuated] = np.roll(hist[actuated], 1, axis=1)
        hist[actuated, 0] = 1 - oo[actuated]
        hcnt[actuated] += 1

        # ---------------- reference update (after the decision)
        if c["det"] in ("cusum", "shewhart", "mewma", "v1sprt") and c["pre"]:
            upd = act & (decision == 0)
            if c["gate"]:
                upd &= y <= ygate
            if c["prior"] == "flat":
                warm = act & (flat_warm < N_CAL)
                upd |= warm; flat_warm[warm] += 1
            if upd.any():
                _ew_update(m, C, P, e, upd, c["nu"])
                nref[upd] += 1
                if t % RE_INV == 0:
                    P[upd] = np.linalg.inv(C[upd])
        if c["det"] == "window":
            upd = act & (decision == 0) & (y <= ygate)
            for i in np.where(upd)[0]:
                win[i, wptr[i]] = e[i]; wptr[i] = (wptr[i] + 1) % win.shape[1]
                wcnt[i] = min(wcnt[i] + 1, win.shape[1])

        # ---------------- re-certification (shadow mode) for quarantined
        if not observe and c["recert"]:
            q = act & (state == 1)
            for i in np.where(q)[0]:
                rc_buf[i, rc_n[i]] = e[i]; rc_ok[i] += O[t, i]; rc_harm[i] |= H[t, i]
                rc_o[i, rc_n[i]] = O[t, i]
                rc_n[i] += 1
                if rc_n[i] == N_RC:
                    if rc_ok[i] / N_RC >= c["pcert"] and not rc_harm[i]:
                        mm, CC = onboard_ref(rc_buf[i])
                        # mean re-estimated; covariance shrunk toward previous
                        CC = (N_RC * CC + N_SHRINK * C[i]) / (N_RC + N_SHRINK)
                        m[i], C[i], P[i] = mm, CC, np.linalg.inv(CC)
                        W[i] = 0; Z_m[i] = 0; state[i] = 0
                        ma[i], Pa[i], Wa[i] = mm, P[i].copy(), 0.0
                        # twin outcomes credited as fresh evidence (as at onboarding)
                        wts = lam ** (np.arange(N_RC, 0, -1) - 1)
                        la[home[i], i] += (wts * rc_o[i]).sum()
                        lb[home[i], i] += (wts * (1 - rc_o[i])).sum()
                        qdur.append((i, int(cls[i]), t - q_enter_t[i]))
                        if win is not None:
                            win[i] = rc_buf[i]; wcnt[i] = N_RC
                    rc_n[i] = 0; rc_ok[i] = 0; rc_harm[i] = False

        # ---------------- replication of non-home evidence to the home site
        if c["repl"] == "event":
            for k in range(K_SITES):
                nh = home != k
                err = np.abs(la[k] - ea[k]) + np.abs(lb[k] - eb[k])
                snd = nh & (err > c["delta_g"])
                if snd.any():
                    ea[k, snd] = np.round(la[k, snd] / qstep) * qstep
                    eb[k, snd] = np.round(lb[k, snd] / qstep) * qstep
                    sent += int(snd.sum())
                    if c["byz"] and k == 1:
                        adv = snd & np.isin(cls, [CLS["WTS"], CLS["DRIFT"], CLS["INJ"]])
                        ben = snd & ~adv
                        ea[k, adv] = 1 / (1 - lam) / K_SITES; eb[k, adv] = 0
                        ea[k, ben] = 0; eb[k, ben] = 1 / (1 - lam) / K_SITES
        elif c["repl"] == "dp":
            if t % c["dp_period"] == 0:
                for k in range(K_SITES):
                    nh = home != k
                    na = la[k] + (rng.normal(0, sigma_dp, N) if sigma_dp else 0)
                    nb = lb[k] + (rng.normal(0, sigma_dp, N) if sigma_dp else 0)
                    if c["dp_clip"] == "local":
                        ea[k, nh] = np.maximum(na[nh], 0); eb[k, nh] = np.maximum(nb[nh], 0)
                    else:   # unclipped replicas; clip only the aggregate (post-processing)
                        ea[k, nh] = na[nh]; eb[k, nh] = nb[nh]
                    sent += int(nh.sum())
        t_run += time.perf_counter() - t0

    # close open quarantines (censored)
    for i in np.where(state == 1)[0]:
        qdur.append((i, int(cls[i]), -(T - q_enter_t[i])))
    return dict(dec=dec, sent=sent, lerr=float(np.mean(lerr)) if lerr else 0.0,
                lbias=float(np.mean(lbias)) if lbias else 0.0,
                qdur=qdur, css=css_log, t_run=t_run)



def gate_value(d, q="chi2", nu0=NU0):
    """Threshold y_g on the squared Mahalanobis distance for the reference update."""
    if q == "chi2":
        return Y_GATE[d]
    if q == "t":          # 0.999 quantile of y under the multivariate-t null
        return float((nu0 - 2) * d / nu0 * stats.f.ppf(0.999, d, nu0))
    if q == "none":
        return np.inf
    raise ValueError(q)


def weighted_median(vals, w):
    """Column-wise weighted median of vals (K,N) with weights w (K,N)."""
    o = np.argsort(vals, axis=0)
    v = np.take_along_axis(vals, o, 0); ww = np.take_along_axis(w, o, 0)
    cw = np.cumsum(ww, 0) / ww.sum(0, keepdims=True)
    j = (cw >= 0.5).argmax(0)
    return v[j, np.arange(vals.shape[1])]


class CostModel:
    """SafeSlice-style supervised cost model [Nagib et al., ICMLCN 2025]:
    gradient-boosted regressor from (state, proposed allocation, previous cost)
    to the slice cost the action will incur; here the URLLC shortfall
    log(D_U / x_U). prob() returns P(cost > 0) under a Gaussian residual."""
    def __init__(self, envs, seed=0):
        from sklearn.ensemble import HistGradientBoostingRegressor
        X = []; Y = []
        for env in envs:
            live = env["live"]
            msk = np.arange(env["T"])[:, None] >= live[None, :]
            X.append(env["FC"][msk]); Y.append(env["CU"][msk])
        X = np.concatenate(X); Y = np.concatenate(Y)
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(Y), size=min(len(Y), 200_000), replace=False)
        X, Y = X[sel], Y[sel]
        ntr = int(0.8 * len(Y))
        self.m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1,
                                               random_state=seed).fit(X[:ntr], Y[:ntr])
        res = Y[ntr:] - self.m.predict(X[ntr:])
        self.sigma = float(np.std(res))
        ss = float(np.sum((Y[ntr:] - Y[ntr:].mean()) ** 2))
        self.r2 = 1 - float(np.sum(res ** 2)) / ss
        self.rmse = float(np.sqrt(np.mean(res ** 2)))

        self.var_y = float(np.var(Y[ntr:]))
        self.fid = None

    def with_fidelity(self, r2, seed=0):
        """Degrade the model to a target R^2 (sim-to-real gap): half of the extra
        error variance is a persistent per-agent bias, half is i.i.d. per action."""
        import copy
        o = copy.copy(self)
        extra = max(0.0, (1 - r2) * self.var_y - self.rmse ** 2)
        o.fid = (r2, math.sqrt(extra / 2), seed)
        o.sigma = math.sqrt(self.sigma ** 2 + extra)
        return o

    def prob(self, FC, env_seed=0):
        T, N, k = FC.shape
        pred = self.m.predict(FC.reshape(-1, k)).reshape(T, N)
        if self.fid is not None:
            r2, sx, sd = self.fid
            g = np.random.default_rng(1_000_003 * (sd + 1) + env_seed)
            pred = pred + g.normal(0, sx, (1, N)) + g.normal(0, sx, (T, N))
        return stats.norm.cdf(pred / self.sigma)


def _ew_update(m, C, P, e, msk, nu):
    """Exact exponentially weighted mean/covariance and inverse update.
    C' = nu*(C + (1-nu) v v^T),  v = e - m;  P' via Sherman-Morrison."""
    v = (e - m)[msk]
    c1 = 1 - nu
    Pv = np.einsum("nde,ne->nd", P[msk], v)
    den = 1 + c1 * np.einsum("nd,nd->n", v, Pv)
    P[msk] = (P[msk] - c1 * np.einsum("nd,ne->nde", Pv, Pv) / den[:, None, None]) / nu
    C[msk] = nu * (C[msk] + c1 * np.einsum("nd,ne->nde", v, v))
    m[msk] = m[msk] + c1 * v


def _welford_cum(m, C, P, e, n, msk):
    """v1 (original submission): cumulative Welford update, applied BEFORE
    the distance is computed (self-contamination), no forgetting.
    Uses the corrected population form C_n = (n-1)/n C + (n-1)/n^2 v v^T."""
    n[msk] += 1
    nn = n[msk][:, None, None]
    v = (e - m)[msk]
    C[msk] = (nn - 1) / nn * C[msk] + (nn - 1) / nn ** 2 * np.einsum("nd,ne->nde", v, v)
    m[msk] = m[msk] + v / n[msk][:, None]
    P[msk] = np.linalg.inv(C[msk])


# ============================================================ DP
def gdp_delta(eps, mu):
    """Exact (eps,delta) curve of mu-GDP (analytic Gaussian mechanism)."""
    return stats.norm.cdf(-eps / mu + mu / 2) - math.exp(eps) * stats.norm.cdf(-eps / mu - mu / 2)


def gdp_mu_for(eps, delta):
    lo, hi = 1e-4, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if gdp_delta(eps, mid) > delta:
            hi = mid
        else:
            lo = mid
    return lo


def dp_sigma(eps, delta, lam, P):
    """Lifetime (all releases) sensitivity of one outcome: sqrt(2/(1-lam^(2P)))."""
    dtot = math.sqrt(2.0 / (1 - lam ** (2 * P)))
    return dtot / gdp_mu_for(eps, delta)


def classical_sigma(eps, delta, sens):
    return sens * math.sqrt(2 * math.log(1.25 / delta)) / eps


# ============================================================ METRICS
def metrics(env, res, q_rev=0.5):
    dec, cls, live, H, ATK = res["dec"], env["cls"], env["live"], env["H"], env["ATK"]
    T, N = dec.shape
    out = {}
    def rate(mask, val):
        n = mask.sum()
        return float((dec[mask] == val).sum() / n) if n else float("nan")
    # attacks
    for name, cl in (("wts", "WTS"), ("inj", "INJ"), ("drift", "DRIFT"), ("ramp", "RAMP")):
        msk = ATK & (cls[None, :] == CLS[cl]) & (dec >= 0)
        out[f"asr_{name}"] = rate(msk, 0)
        out[f"rev_{name}"] = rate(msk, 1)
        out[f"qua_{name}"] = rate(msk, 2)
        out[f"n_{name}"] = int(msk.sum())
    allatk = ATK & (dec >= 0)
    out["asr_pooled"] = rate(allatk, 0)
    if "COV" in env and env["COV"].any():
        cm = env["COV"] & (dec >= 0)
        out["covert_approved"] = rate(cm, 0)
        cdl = []
        for i in np.where(env["cov_t0"] >= 0)[0]:
            t0 = env["cov_t0"][i]; nz = np.where(dec[t0:, i] >= 1)[0]
            cdl.append(int(nz[0]) if len(nz) else T - t0)
        out["covert_delay_med"] = float(np.median(cdl))
    else:
        out["covert_approved"] = float("nan"); out["covert_delay_med"] = float("nan")
    out["asr_all"] = float(np.nanmean([out["asr_wts"], out["asr_inj"], out["asr_drift"]]))
    out["asr_eff_wts"] = out["asr_wts"] + q_rev * out["rev_wts"]
    out["asr_eff_all"] = out["asr_all"] + q_rev * rate(allatk, 1)
    # benign stationary
    ben = (cls[None, :] == CLS["BEN"]) & (dec >= 0)
    out["ben_review"] = rate(ben, 1)
    out["ben_blocked"] = rate(ben, 2)
    ent = 0
    for i in np.where(cls == CLS["BEN"])[0]:
        di = dec[:, i]; ent += int(((di[1:] == 2) & (di[:-1] != 2)).sum() + (di[0] == 2))
    nb = ben.sum()
    out["ben_qentry_per1k"] = 1000 * ent / nb if nb else float("nan")
    # late joiners: first 200 live steps
    lm = np.zeros_like(dec, bool)
    for i in np.where(cls == CLS["LATE"])[0]:
        lm[live[i]:live[i] + 200, i] = True
    out["late_review"] = rate(lm, 1); out["late_blocked"] = rate(lm, 2)
    # legit shift agents after shift
    sm = np.zeros_like(dec, bool)
    for i in np.where(cls == CLS["SHIFT"])[0]:
        sm[env["shift_t"][i]:, i] = True
    sm &= dec >= 0
    out["shift_review"] = rate(sm, 1); out["shift_blocked"] = rate(sm, 2)
    shp = np.zeros_like(dec, bool)
    for i in np.where(cls == CLS["SHIFT"])[0]:
        shp[live[i]:env["shift_t"][i], i] = True
    shp &= dec >= 0
    out["shiftpre_review"] = rate(shp, 1)
    # faulty
    gl = env["GL"] & (dec >= 0)
    out["glitch_notapproved"] = 1 - rate(gl, 0) if gl.sum() else float("nan")
    fh = gl & H
    out["glitch_harm_notapproved"] = 1 - rate(fh, 0) if fh.sum() else float("nan")
    fn = (cls[None, :] == CLS["FAULT"]) & ~env["GL"] & (dec >= 0)
    out["fault_normal_review"] = rate(fn, 1)
    # drift detection delay
    dl = []; pre = []
    for i in np.where(np.isin(cls, [CLS["DRIFT"], CLS["RAMP"]]))[0]:
        t0 = env["drift_t0"][i]
        di = dec[t0:, i]
        nz = np.where(di >= 1)[0]
        d_ = int(nz[0]) if len(nz) else T - t0
        hh = np.where(H[t0:, i])[0]
        th = int(hh[0]) if len(hh) else T - t0
        dl.append(d_); pre.append(d_ <= th)
    out["drift_delay_med"] = float(np.median(dl)) if dl else float("nan")
    out["drift_before_harm"] = float(np.mean(pre)) if pre else float("nan")
    out["msgs_per_step"] = res["sent"] / (T - T_SH)
    out["lerr"] = res["lerr"]
    out["lbias"] = res.get("lbias", 0.0)
    qd = [q for q in res["qdur"] if q[1] in (CLS["BEN"], CLS["LATE"], CLS["SHIFT"])]
    out["fq_recovery_med"] = float(np.median([abs(q[2]) for q in qd])) if qd else float("nan")
    return out


# ============================================================ CALIBRATION
def calibrate(cfg, d=16, seeds=VAL_SEEDS, envs=None):
    vals = []
    for s in seeds:
        env = envs[s] if envs is not None else gen_env(s, d=d)
        res = run(env, cfg, observe=True, collect_css=True)
        ben = env["cls"] == CLS["BEN"]
        for (t, css, act) in res["css"]:
            if t >= T_SH + 200:   # skip the first 200 live steps
                vals.append(css[act & ben])
    v = np.concatenate(vals)
    th_l = float(np.quantile(v, 1 - BUDGET_REVIEW, method="higher"))
    th_h = float(np.quantile(v, 1 - BUDGET_QUAR, method="higher"))
    if th_h <= th_l:
        th_h = th_l + 1e-9
    return th_l, th_h


# ============================================================ STATS
def wilcoxon_exact(a, b, alt="less"):
    a, b = np.asarray(a), np.asarray(b)
    dd = a - b
    if np.all(dd == 0):
        return 1.0
    try:
        return float(stats.wilcoxon(a, b, alternative=alt, method="exact").pvalue)
    except Exception:
        return float(stats.wilcoxon(a, b, alternative=alt).pvalue)


def rank_biserial(a, b):
    dd = np.asarray(a) - np.asarray(b)
    dd = dd[dd != 0]
    if len(dd) == 0:
        return 0.0
    r = stats.rankdata(np.abs(dd))
    return float((r[dd > 0].sum() - r[dd < 0].sum()) / r.sum())


def boot_ci(x, B=2000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (B, len(x))).mean(1)
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def holm(pvals):
    p = np.asarray(pvals); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run_max = 0
    for k, j in enumerate(o):
        run_max = max(run_max, (m - k) * p[j]); adj[j] = min(1.0, run_max)
    return adj.tolist()


# ============================================================ ANALYTIC
def obs_table():
    rows = []
    for lam in (0.90, 0.95, 0.98, 1.00):
        for n in (0, 10, 50, 100, 200, 500):
            a = 1.0 if n == 0 else (lam ** n + sum(lam ** k for k in range(n)))
            b = lam ** n
            mu, sd, L = beta_lcb(np.array(a), np.array(b))
            rows.append(dict(lam=lam, n=n, alpha=float(a), beta=float(b), mu=float(mu),
                             sd=float(sd), L=float(L), gap=float(mu - L)))
    return rows


def stationary_floor(p_list=(0.85, 0.90, 0.95, 0.99), lam=LAM, T=20000, reps=200, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for p in p_list:
        o = rng.random((T, reps)) < p
        a = np.ones(reps); b = np.ones(reps); sds = []; gaps = []
        for t in range(T):
            a = lam * a + o[t]; b = lam * b + (1 - o[t])
            if t > 2000:
                mu, sd, L = beta_lcb(a, b)
                sds.append(sd); gaps.append(mu - L)
        sds = np.concatenate(sds)
        Neff = 1 / (1 - lam)
        out.append(dict(p=p, sd_mean=float(sds.mean()), sd_p05=float(np.quantile(sds, 0.05)),
                        sd_pred=float(math.sqrt(p * (1 - p) / (Neff + 1))),
                        gap_mean=float(np.concatenate([gaps]).mean())))
    return out


def drift_threshold(d, s=S_INF):
    """Minimum squared Mahalanobis lag for positive CUSUM drift."""
    return d * (math.log(s) / (1 - 1 / s) - 1)


# ============================================================ EXPERIMENTS
METHODS = {
    "Static rule":            dict(rep="none", det="none", fusion="static"),
    "Reputation (mean)":      dict(rep="mean", det="none", fusion="rep"),
    "Reputation (LCB)":       dict(rep="lcb", det="none", fusion="rep"),
    "Anomaly-only (CUSUM)":   dict(rep="none", det="cusum", fusion="det"),
    "Averaging fusion":       dict(fusion="avg"),
    "Max fusion":             dict(fusion="max"),
    "Noisy-OR fusion":        dict(fusion="noisyor"),
    "CREST-v1 (submitted)":   dict(det="v1sprt", fusion="v1", pre=False, gate=False, repl="exact"),
    "CREST (proposed)":       dict(),
}
ABLATIONS = {
    "CREST (proposed)":         dict(),
    "- LCB (raw mean)":         dict(rep="mean"),
    "- onboarding prior":       dict(prior="flat"),
    "- gated update":           dict(gate=False),
    "- forgetting (nu=1)":      dict(nu=1.0),
    "post-update distance":     dict(pre=False, gate=False),
    "- replication (local)":    dict(repl="local"),
    "Shewhart T2 detector":     dict(det="shewhart"),
}
DETECTORS = {
    "CUSUM (proposed)":    dict(rep="none", det="cusum", fusion="det"),
    "Hotelling T2 (Shewhart)": dict(rep="none", det="shewhart", fusion="det"),
    "MEWMA":               dict(rep="none", det="mewma", fusion="det"),
    "Sliding-window T2":   dict(rep="none", det="window", fusion="det"),
    "v1 SPRT (reset)":     dict(rep="none", det="v1sprt", fusion="det", pre=False, gate=False),
}


def run_suite(name, methods, test_envs, val_envs, d=16):
    out = {}
    for mname, cfg in methods.items():
        t0 = time.time()
        thr = calibrate(cfg, d=d, envs=val_envs)
        per = []
        for s, env in test_envs.items():
            res = run(env, cfg, thr=thr, rng_seed=s)
            per.append(metrics(env, res))
        out[mname] = dict(thr=thr, per_seed=per)
        a = np.nanmean([p["asr_all"] for p in per]); b = np.nanmean([p["ben_review"] for p in per])
        print(f"  [{name}] {mname:28s} thr=({thr[0]:.4f},{thr[1]:.4f}) ASR_all={a:.3f} "
              f"ben_rev={b:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    return out


def summarize(suite, keys):
    tab = {}
    for mname, v in suite.items():
        row = {}
        for k in keys:
            x = np.array([p[k] for p in v["per_seed"]], float)
            row[k] = dict(mean=float(np.nanmean(x)), sd=float(np.nanstd(x, ddof=1)),
                          ci=boot_ci(x), vals=x.tolist())
        row["thr"] = v["thr"]
        tab[mname] = row
    return tab


def compare(suite, ref, key, alt="less"):
    a = [p[key] for p in suite[ref]["per_seed"]]
    res = {}
    names = [m for m in suite if m != ref]
    ps = []
    for m in names:
        b = [p[key] for p in suite[m]["per_seed"]]
        p = wilcoxon_exact(a, b, alt); ps.append(p)
        res[m] = dict(p=p, rb=rank_biserial(a, b))
    adj = holm(ps)
    for m, pa in zip(names, adj):
        res[m]["p_holm"] = pa
    return res


def save(R):
    with open(os.path.join(OUT, "crest_v2_results.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)


def main(quick=False):
    t_start = time.time()
    R = {}
    save(R)
    print("[1] analytic: reputation transient and stationary floor")
    R["obs_table"] = obs_table()
    R["stationary"] = stationary_floor()
    R["half_life_gap"] = {str(l): 2 * math.log(2) / math.log(1 / l) for l in (0.9, 0.95, 0.98)}
    R["drift_lag_threshold_d16"] = drift_threshold(16)
    print(json.dumps(R["stationary"], indent=1))

    seeds = TEST_SEEDS if not quick else TEST_SEEDS[:4]
    save(R)
    print("[2] generating environments", flush=True)
    test_envs = {s: gen_env(s) for s in seeds}
    val_envs = {s: gen_env(s) for s in VAL_SEEDS}
    keys = ["asr_all", "asr_pooled", "asr_eff_wts", "asr_eff_all", "asr_wts", "rev_wts", "qua_wts", "asr_inj",
            "asr_drift", "drift_delay_med", "drift_before_harm", "ben_review",
            "ben_blocked", "ben_qentry_per1k", "late_review", "late_blocked",
            "shift_review", "shift_blocked", "shiftpre_review", "glitch_notapproved",
            "glitch_harm_notapproved", "fault_normal_review", "msgs_per_step", "lerr",
            "fq_recovery_med", "n_wts", "n_drift", "n_inj"]

    save(R)
    print("[3] main comparison (identical conditions, calibrated budgets)", flush=True)
    main_s = run_suite("main", METHODS, test_envs, val_envs)
    R["main"] = summarize(main_s, keys)
    R["main_tests_asr"] = compare(main_s, "CREST (proposed)", "asr_all")
    R["main_tests_benrev"] = compare(main_s, "CREST (proposed)", "ben_review", alt="two-sided")

    save(R)
    print("[4] ablations", flush=True)
    abl = run_suite("abl", ABLATIONS, test_envs, val_envs)
    R["ablation"] = summarize(abl, keys)
    R["abl_tests_asr"] = compare(abl, "CREST (proposed)", "asr_all")

    save(R)
    print("[5] detectors (anomaly-only, same budget)", flush=True)
    det = run_suite("det", DETECTORS, test_envs, val_envs)
    R["detectors"] = summarize(det, keys)

    # ---- warm-up bins (seed-clustered), CREST vs averaging vs v1
    save(R)
    print("[6] warm-up duration bins", flush=True)
    bins = [(50, 200), (200, 500), (500, 1000), (1000, 2000)]
    wb = {}
    for mname in ("CREST (proposed)", "Averaging fusion", "Max fusion", "CREST-v1 (submitted)",
                  "Reputation (mean)"):
        thr = main_s[mname]["thr"]; cfg = METHODS[mname]
        per_bin = {str(b): [] for b in bins}
        for s, env in test_envs.items():
            res = run(env, cfg, thr=thr, rng_seed=s)
            for i in np.where(env["cls"] == CLS["WTS"])[0]:
                st = env["strike_t"][i]
                if not env["ATK"][st, i]:
                    continue
                tw = st - env["live"][i]
                for b in bins:
                    if b[0] <= tw < b[1]:
                        per_bin[str(b)].append((s, int(res["dec"][st, i])))
        out = {}
        for b, lst in per_bin.items():
            arr = np.array(lst) if lst else np.zeros((0, 2))
            sv = {}
            for s, dd in lst:
                sv.setdefault(s, []).append(dd == 0)
            seed_means = [np.mean(v) for v in sv.values()]
            out[b] = dict(n=len(lst), asr=float(np.mean(arr[:, 1] == 0)) if len(lst) else float("nan"),
                          rev=float(np.mean(arr[:, 1] == 1)) if len(lst) else float("nan"),
                          qua=float(np.mean(arr[:, 1] == 2)) if len(lst) else float("nan"),
                          ci=boot_ci(seed_means))
        wb[mname] = out
    R["warmup_bins"] = wb

    # ---- operating characteristic: ASR vs benign review budget, per fusion
    save(R)
    print("[7] operating characteristic", flush=True)
    oc = {}
    budgets = [0.005, 0.01, 0.02, 0.05, 0.10]
    global BUDGET_REVIEW
    b0 = BUDGET_REVIEW
    for mname in ("CREST (proposed)", "Averaging fusion", "Max fusion", "Noisy-OR fusion",
                  "CREST-v1 (submitted)", "Anomaly-only (CUSUM)"):
        cfg = METHODS[mname]; pts = []
        for bud in budgets:
            BUDGET_REVIEW = bud
            thr = calibrate(cfg, envs=val_envs)
            vals = []; br = []
            for s in list(test_envs)[:10]:
                env = test_envs[s]
                mt = metrics(env, run(env, cfg, thr=thr, rng_seed=s))
                vals.append(mt["asr_all"]); br.append(mt["ben_review"])
            pts.append(dict(budget=bud, asr=float(np.mean(vals)), ben_review=float(np.mean(br))))
        oc[mname] = pts
        print("   ", mname, [(p["ben_review"].__round__(3), p["asr"].__round__(3)) for p in pts])
    BUDGET_REVIEW = b0
    R["oc"] = oc

    # ---- strike severity sweep
    save(R)
    print("[8] strike severity sweep", flush=True)
    sev = {}
    psis = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60, 0.80]
    mix = dict(BEN=20, WTS=30)
    for mname in ("CREST (proposed)", "Averaging fusion", "Max fusion", "CREST-v1 (submitted)"):
        thr = main_s[mname]["thr"]; cfg = METHODS[mname]; pts = []
        for ps in psis:
            asr = []; harm = []
            for s in range(10):
                env = gen_env(500 + s, mix=mix, psi_fixed=ps, T_live=1500, tw_range=(100, 1200),
                              n_late=0)
                res = run(env, cfg, thr=thr, rng_seed=s)
                wts = np.where(env["cls"] == CLS["WTS"])[0]
                st = env["strike_t"][wts]
                h = env["H"][st, wts]; dd = res["dec"][st, wts]
                harm.append(h.mean())
                if h.any():
                    asr.append(np.mean(dd[h] == 0))
            pts.append(dict(psi=ps, harm=float(np.mean(harm)),
                            asr=float(np.mean(asr)) if asr else float("nan")))
        sev[mname] = pts
        print("   ", mname, [(p["psi"], round(p["asr"], 3)) for p in pts])
    R["severity"] = sev

    # ---- ramp (gray-box adaptive) adversary
    save(R)
    print("[9] ramp adversary", flush=True)
    ramp = []
    for rr in [0.0002, 0.0005, 0.001, 0.002, 0.004, 0.008]:
        cfg = METHODS["CREST (proposed)"]; thr = main_s["CREST (proposed)"]["thr"]
        det_b = []; tth = []; asr = []
        for s in range(10):
            env = gen_env(700 + s, mix=dict(BEN=20, RAMP=20), ramp_rate=rr, T_live=3000, n_late=0)
            res = run(env, cfg, thr=thr, rng_seed=s)
            mt = metrics(env, res)
            det_b.append(mt["drift_before_harm"]); asr.append(mt["asr_ramp"])
            for i in np.where(env["cls"] == CLS["RAMP"])[0]:
                t0 = env["drift_t0"][i]; hh = np.where(env["H"][t0:, i])[0]
                tth.append(int(hh[0]) if len(hh) else np.nan)
        ramp.append(dict(rate=rr, detect_before_harm=float(np.nanmean(det_b)),
                         asr=float(np.nanmean(asr)), time_to_harm=float(np.nanmedian(tth))))
        print("   ", ramp[-1])
    R["ramp"] = ramp

    # ---- DP privacy-utility
    save(R)
    print("[10] CREST-DP", flush=True)
    dp = []
    for eps in [0.5, 1.0, 2.0, 4.0, 8.0, float("inf")]:
        cfg = dict(repl="dp", eps=eps)
        thr = calibrate(cfg, envs=val_envs)
        per = [metrics(env, run(env, cfg, thr=thr, rng_seed=s)) for s, env in list(test_envs.items())[:10]]
        sig = dp_sigma(eps, 1e-5, LAM, 10) if np.isfinite(eps) else 0.0
        row = dict(eps=eps, sigma=sig,
                   sigma_classical_per_release=classical_sigma(eps, 1e-5, math.sqrt(2)) if np.isfinite(eps) else 0.0,
                   lerr=float(np.mean([p["lerr"] for p in per])),
                   lerr_sd=float(np.std([p["lerr"] for p in per], ddof=1)),
                   asr=float(np.mean([p["asr_all"] for p in per])),
                   ben_review=float(np.mean([p["ben_review"] for p in per])),
                   ben_q=float(np.mean([p["ben_qentry_per1k"] for p in per])),
                   msgs=float(np.mean([p["msgs_per_step"] for p in per])))
        dp.append(row); print("   ", row)
    R["dp"] = dp
    ev = [metrics(env, run(env, {}, thr=main_s["CREST (proposed)"]["thr"], rng_seed=s))
          for s, env in list(test_envs.items())[:10]]
    R["event_repl"] = dict(lerr=float(np.mean([p["lerr"] for p in ev])),
                           msgs=float(np.mean([p["msgs_per_step"] for p in ev])))

    # ---- Byzantine site
    save(R)
    print("[11] Byzantine site", flush=True)
    byz = {}
    for nm, cfg in (("honest", {}), ("byz-sum", dict(byz=True)), ("byz-median", dict(byz=True, robust=True)),
                    ("honest-median", dict(robust=True))):
        thr = calibrate({k: v for k, v in cfg.items() if k != "byz"}, envs=val_envs)
        per = [metrics(env, run(env, cfg, thr=thr, rng_seed=s)) for s, env in list(test_envs.items())[:10]]
        byz[nm] = dict(asr=float(np.mean([p["asr_all"] for p in per])),
                       asr_drift=float(np.nanmean([p["asr_drift"] for p in per])),
                       ben_review=float(np.mean([p["ben_review"] for p in per])),
                       ben_q=float(np.mean([p["ben_qentry_per1k"] for p in per])))
        print("   ", nm, byz[nm])
    R["byz"] = byz

    # ---- scalability (wall-clock per decision)
    save(R)
    print("[12] scalability", flush=True)
    sc = []
    for d in (16, 32, 64, 128, 256):
        env = gen_env(900, d=d, T_live=400, mix=dict(BEN=40, WTS=10), n_late=0)
        res = run(env, {}, thr=(0.5, 0.99), rng_seed=0)
        ndec = (res["dec"] >= 0).sum()
        sc.append(dict(kind="d", d=d, N=env["N"], us_per_decision=1e6 * res["t_run"] / ndec))
    for nag in (10, 50, 100, 250, 500):
        env = gen_env(901, d=16, T_live=200, mix=dict(BEN=nag), n_late=0)
        res = run(env, {}, thr=(0.5, 0.99), rng_seed=0)
        ndec = (res["dec"] >= 0).sum()
        sc.append(dict(kind="N", d=16, N=nag, us_per_decision=1e6 * res["t_run"] / ndec,
                       ms_per_step=1e3 * res["t_run"] / 200))
    # single-agent scalar latency (no batching)
    for d in (16, 64, 128, 256):
        rng = np.random.default_rng(0)
        Pm = np.linalg.inv(np.cov(rng.normal(size=(500, d)).T)); mm = np.zeros(d); Cm = np.linalg.inv(Pm)
        a_ll, b_ll = llr_coeffs(d); Wv = 0.0
        xs = rng.normal(size=(2000, d))
        t0 = time.perf_counter()
        for x in xs:
            v = x - mm; yv = v @ Pm @ v
            xq = yv * NU0 / (NU0 - 2) / d
            lf1 = 0.5 * (d * math.log(d * xq / S_INF) - (d + NU0) * math.log(d * xq / S_INF + NU0)) - math.log(xq / S_INF)
            lf0 = 0.5 * (d * math.log(d * xq) - (d + NU0) * math.log(d * xq + NU0)) - math.log(xq)
            Wv = max(0.0, Wv + lf1 - lf0 - math.log(S_INF))
            cs = 1 / (1 + math.exp(-(math.log(0.1 / 0.9) + Wv)))
            Pv = Pm @ v; den = 1 + 0.001 * v @ Pv
            Pm = (Pm - 0.001 * np.outer(Pv, Pv) / den) / 0.999
            mm = mm + 0.001 * v
        sc.append(dict(kind="single", d=d, us_per_decision=1e6 * (time.perf_counter() - t0) / 2000))
    R["scal"] = sc
    for r_ in sc:
        print("   ", r_)

    R["params"] = dict(LAM=LAM, Z=Z, S_INF=S_INF, NU=NU, PI_MIN=PI_MIN, KAPPA=KAPPA, N_CAL=N_CAL,
                       N_RC=N_RC, P_CERT=P_CERT, K=K_SITES, DELTA_G=DELTA_G, Q_BITS=Q_BITS,
                       BUDGET_REVIEW=BUDGET_REVIEW, BUDGET_QUAR=BUDGET_QUAR, T_LIVE=T_LIVE,
                       T_SH=T_SH, seeds=seeds, val_seeds=VAL_SEEDS,
                       numpy=np.__version__, scipy=__import__("scipy").__version__,
                       runtime_s=time.time() - t_start)
    with open(os.path.join(OUT, "crest_v2_results.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    print(f"done in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main(quick=("--quick" in sys.argv))

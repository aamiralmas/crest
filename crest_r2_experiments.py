#!/usr/bin/env python3
"""
Additional experiments for the CREST paper.

  E1 pub    end-to-end comparison with a published pre-execution safety layer
            (SafeSlice-style supervised cost model) at several model fidelities,
            and its fusion with CREST; anchored CREST variant
  E2 sens   one-at-a-time sensitivity of every CREST hyperparameter
  E3 repl   value of multi-site replication: feature-invisible (covert)
            degradation at remote sites, K in {3, 6, 12}
  E4 byz    Byzantine site under heterogeneous routing: equal vs verified-volume
            weighted median
  E5 dp     zero-clipping bias in CREST-DP: clip each replica vs clip the aggregate
  E6 fresh  confirmation on 20 seeds never used during development (200-219)
  E7 ramp   gray-box ramp attacker, CREST vs anchored CREST

All methods are calibrated to the same benign budgets on validation seeds
100-104, exactly as in crest_v2_experiments.py. Writes results/r2_results.json.
Run:  python3 crest_r2_experiments.py            (about 45 min on 2 cores)
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crest_v2_experiments as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "r2_results.json")
TEST = list(range(20))
FRESH = list(range(200, 220))
MIX_COV = dict(BEN=22, SHIFT=5, FAULT=4, WTS=10, DRIFT=5, INJ=4, COVERT=6)
ROUTE_HET = (0.6, 0.3, 0.1)
_ENV = {}
_CM = {}


def env(seed, **kw):
    key = (seed, tuple(sorted((k, str(v)) for k, v in kw.items())))
    if key not in _ENV:
        if len(_ENV) > 60:
            _ENV.clear()
        _ENV[key] = C.gen_env(seed, **kw)
    return _ENV[key]


def cost_model(r2=None):
    if "base" not in _CM:
        _CM["base"] = C.CostModel([env(s) for s in C.VAL_SEEDS])
    cm = _CM["base"] if r2 is None else _CM["base"].with_fidelity(r2)
    # benign base rate on validation seeds (for the naive-Bayes fusion)
    pb = []
    for s in C.VAL_SEEDS:
        e = env(s)
        p = cm.prob(e["FC"], env_seed=s)
        msk = (np.arange(e["T"])[:, None] >= e["live"][None, :]) & (e["cls"][None, :] == C.CLS["BEN"])
        pb.append(p[msk])
    return cm, float(np.mean(np.concatenate(pb)))


def resolve(cfg):
    cfg = dict(cfg)
    if "cm" in cfg:
        r2 = cfg.pop("cm")
        cm, p0 = cost_model(None if r2 == "native" else r2)
        cfg["cost_model"] = cm; cfg["cost_p0"] = p0
    return cfg


def job(spec):
    t0 = time.time()
    exp, name, cfg, envkw, seeds, calcfg = spec
    cfg = resolve(cfg)
    calcfg = resolve(calcfg) if calcfg is not None else cfg
    val = {s: env(s, **envkw) for s in C.VAL_SEEDS}
    thr = C.calibrate(calcfg, envs=val)
    per = []
    if exp == "ramp":
        for rr in (0.0002, 0.0005, 0.001, 0.002, 0.004, 0.008):
            dbh, asr, tth = [], [], []
            for s in range(10):
                e = C.gen_env(700 + s, mix=dict(BEN=20, RAMP=20), ramp_rate=rr, T_live=3000, n_late=0)
                mt = C.metrics(e, C.run(e, cfg, thr=thr, rng_seed=s))
                dbh.append(mt["drift_before_harm"]); asr.append(mt["asr_ramp"])
            per.append(dict(rate=rr, detect_before_harm=float(np.nanmean(dbh)), asr=float(np.nanmean(asr))))
    else:
        for s in seeds:
            e = env(s, **envkw)
            per.append(C.metrics(e, C.run(e, cfg, thr=thr, rng_seed=s)))
    return dict(exp=exp, name=name, thr=thr, per_seed=per, secs=time.time() - t0)


def specs():
    L = []
    # ---------------- E1 published-system comparison
    for nm, cfg in [("CREST", {}),
                    ("Anomaly-only (CUSUM)", dict(rep="none", fusion="det")),
                    ("CREST-A (anchored)", dict(anchor=True)),
                    ("SafeSlice-CM, native", dict(fusion="cost", cm="native")),
                    ("SafeSlice-CM, R2=0.94", dict(fusion="cost", cm=0.94)),
                    ("SafeSlice-CM, R2=0.90", dict(fusion="cost", cm=0.90)),
                    ("CREST+CM, native", dict(fusion="crest+cost", cm="native")),
                    ("CREST+CM, R2=0.94", dict(fusion="crest+cost", cm=0.94)),
                    ("CREST+CM, R2=0.90", dict(fusion="crest+cost", cm=0.90))]:
        L.append(("pub", nm, cfg, {}, TEST, None))
    # ---------------- E2 sensitivity
    sweeps = [("lam", [0.95, 0.99, 0.995]), ("z", [0.0, 1.0, 2.5]), ("kappa", [0.5, 2.0]),
              ("s_inf", [4.0, 16.0]), ("nu0", [4.0, 16.0, float("inf")]),
              ("nu", [0.99, 0.995, 0.9995]), ("pimin", [0.001, 0.05]),
              ("pcert", [0.5, 0.75]), ("gate_q", ["t"])]
    for p, vals in sweeps:
        for v in vals:
            L.append(("sens", f"{p}={v}", {p: v}, {}, TEST, None))
    # ---------------- E3 replication value
    for K in (3, 6, 12):
        kw = dict(mix=MIX_COV, K=K, covert_p=0.8)
        for nm, cfg in [("CREST", {}), ("CREST, local evidence only", dict(repl="local")),
                        ("Anomaly-only (CUSUM)", dict(rep="none", fusion="det")),
                        ("SafeSlice-CM, native", dict(fusion="cost", cm="native"))]:
            L.append(("repl", f"K={K}|{nm}", cfg, kw, TEST, None))
    # ---------------- E4 Byzantine site, heterogeneous routing
    kw = dict(route=ROUTE_HET)
    for nm, cfg in [("honest, sum", {}), ("Byzantine, sum", dict(byz=True)),
                    ("honest, median", dict(robust="median")), ("Byzantine, median", dict(byz=True, robust="median")),
                    ("honest, weighted median", dict(robust="wmedian")),
                    ("Byzantine, weighted median", dict(byz=True, robust="wmedian"))]:
        cal = {k: v for k, v in cfg.items() if k != "byz"}
        L.append(("byz", nm, cfg, kw, TEST[:10], cal))
    # ---------------- E5 DP clipping
    for eps in (0.5, 1.0, 4.0):
        for clip in ("local", "global"):
            L.append(("dp", f"eps={eps}|{clip}", dict(repl="dp", eps=eps, dp_clip=clip), {}, TEST[:10], None))
    # ---------------- E6 fresh seeds
    for nm, cfg in [("CREST", {}), ("Anomaly-only (CUSUM)", dict(rep="none", fusion="det")),
                    ("Averaging fusion", dict(fusion="avg")), ("CREST-A (anchored)", dict(anchor=True))]:
        L.append(("fresh", nm, cfg, {}, FRESH, None))
    # ---------------- E7 ramp
    for nm, cfg in [("CREST", {}), ("CREST-A (anchored)", dict(anchor=True))]:
        L.append(("ramp", nm, cfg, {}, None, None))
    return L


def main():
    L = specs()
    if "--list" in sys.argv:
        for s in L:
            print(s[0], s[1])
        return
    only = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")]
    # --only=<exp> re-runs one group and keeps the others already on disk
    keep = os.path.exists(OUT) and ("--resume" in sys.argv or only)
    R = json.load(open(OUT)) if keep else {}
    if only:
        for k in [k for k in R if k.split("::")[0] in only]:
            del R[k]
    todo = [s for s in L if f"{s[0]}::{s[1]}" not in R and (not only or s[0] in only)]
    # record the held-out fit of the cost model (reported in the paper)
    cost_model()
    cm = _CM["base"]
    json.dump({"r2": cm.r2, "rmse": cm.rmse, "sigma": cm.sigma},
              open(os.path.join(os.path.dirname(OUT), "costmodel_fit.json"), "w"), indent=1)
    print(f"{len(todo)} jobs", flush=True)
    with Pool(2) as pool:
        for res in pool.imap_unordered(job, todo):
            R[f"{res['exp']}::{res['name']}"] = res
            json.dump(R, open(OUT, "w"), default=float)
            ps = res["per_seed"]
            if res["exp"] == "ramp":
                print(res["exp"], res["name"], [(p["rate"], round(p["asr"], 3)) for p in ps], flush=True)
            else:
                f = lambda k: round(float(np.nanmean([p[k] for p in ps])), 4)
                print(f"{res['exp']:5s} {res['name']:38s} ASR={f('asr_all')} wts={f('asr_wts')} "
                      f"drift={f('asr_drift')} benrev={f('ben_review')} benblk={f('ben_blocked')} "
                      f"cov={f('covert_approved')} lerr={f('lerr')} lbias={f('lbias')} ({res['secs']:.0f}s)",
                      flush=True)


if __name__ == "__main__":
    main()

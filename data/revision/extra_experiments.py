"""Additional experiments for the revised manuscript, run from the public openEMS cell database.

    PYTHONPATH=<repo> python extra_experiments.py --repo <repo> --out <dir> --part {repro,seeds,lambda,tolerance,layouts}

repro      check that the stored calibration and seeds 0-4 are reproduced in this environment
seeds      E1: 20 seeds, N_max = 40, proposed vs random search / GA / PSO (rank-sum tests)
lambda     E2: lambda_cf sweep, proposed and PSO (trade-off between rho_wc and size of the change)
tolerance  E3: fabrication Monte Carlo (per-cell R1 error and eps_r draw), baseline vs optimized
layouts    E4: baseline and optimized parameters evaluated on 40 independent random layouts xi
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from metasurface_optimizer.optimization import robust_cf as rc

A = None
CTX = {}


def setup(repo):
    R = json.load(open(Path(repo) / "data/results/robust_cf_results.json"))
    hf = rc.load_hf(Path(repo) / "data/openems/cell_database")
    lf = rc.LFCells()
    g = hf.G[list(hf.h).index(3.0), int(np.argmin(np.abs(hf.eps - 4.4)))][list(np.round(hf.k2, 4)).index(0.92), list(np.round(hf.gap, 4)).index(0.12)]
    lf.fit(hf.r1, hf.f, np.array([[complex(v) for v in row] for row in g]))  # Eq. 17, as in examples/07_robust_cf_study.py
    CTX.update(R=R, hf=hf, lf=lf, Mh=rc.ArrayModel(hf, lf), Ml=rc.ArrayModel(lf, lf))
    return CTX


def l1(x):
    return float(np.sum(np.abs(rc.to_u(np.asarray(x)) - rc.to_u(rc.X0))))


def nchanged(x, tol=0.01):
    return int(np.sum(np.abs(rc.to_u(np.asarray(x)) - rc.to_u(rc.X0)) > tol))


def _job(args):
    method, seed, lam, nmax, repo = args
    if not CTX:
        setup(repo)
    Mh, Ml = CTX["Mh"], CTX["Ml"]
    ho, lo = rc.Objective(Mh, lam_cf=lam), rc.Objective(Ml, lam_cf=lam)
    t = time.time()
    if method == "proposed":
        r = rc.CounterfactualOptimizer(ho, lo, rc.CFConfig(n_max=nmax, seed=seed)).run()
    else:
        r = {"random_search": rc.random_search, "genetic_algorithm": rc.genetic_algorithm, "particle_swarm": rc.particle_swarm}[method](ho, nmax, seed)
    x = np.array(r["x_best"])
    rep = rc.report(Mh, x)
    full = rc.Objective(Mh, lam_cf=1.0)(x)  # J with the paper's lambda_cf = 1 for comparability
    return {"method": method, "seed": seed, "lam": lam, "x": x.tolist(), "rho_wc": rep["rho_wc"], "J_lam1": full["J"],
            "J_own": r["y_best"]["J"], "l1": l1(x), "k": nchanged(x), "rho_min_normal": rep["rho_min_normal"],
            "fbw": rep["fbw_pct"], "frac10": rep["fraction_band_10dB"], "time_s": time.time() - t,
            "curve": [(p["n_hf"], p["best_rho_wc"]) for p in r["curve"]] if "curve" in r else None}


def pool_map(jobs, nproc):
    with Pool(nproc) as p:
        return p.map(_job, jobs, chunksize=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--nproc", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    c = setup(a.repo)
    R, Mh, hf, lf = c["R"], c["Mh"], c["hf"], c["lf"]
    t0 = time.time()

    if a.part == "repro":
        res = {"baseline_rho_wc": rc.report(Mh, rc.X0)["rho_wc"], "stored_baseline": R["baseline"]["rho_wc"]}
        res["stored_vs_recomputed_best"] = [(r["seed"], r["report"]["rho_wc"], rc.report(Mh, np.array(r["x_best"]))["rho_wc"]) for r in R["proposed"]]
        runs = pool_map([("proposed", s, 1.0, 40, a.repo) for s in range(5)], a.nproc)
        res["rerun"] = [(r["seed"], r["rho_wc"], r["J_own"], r["x"]) for r in runs]
        res["stored"] = [(r["seed"], r["report"]["rho_wc"], r["y_best"]["J"], r["x_best"]) for r in R["proposed"]]

    elif a.part == "seeds":
        seeds = list(range(20))
        jobs = [(m, s, 1.0, 40, a.repo) for m in ("proposed", "particle_swarm", "genetic_algorithm", "random_search") for s in seeds]
        runs = pool_map(jobs, a.nproc)
        res = {"runs": runs}

    elif a.part == "lambda":
        lams = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
        jobs = [(m, s, lam, 40, a.repo) for m in ("proposed", "particle_swarm") for lam in lams for s in range(10)]
        res = {"runs": pool_map(jobs, a.nproc)}

    elif a.part == "tolerance":
        xo = np.array(R["proposed"][R["best_seed"]]["x_best"]) if isinstance(R["best_seed"], int) else None
        xo = np.array(next(r["x_best"] for r in R["proposed"] if r["seed"] == R["best_seed"]))
        rng = np.random.default_rng(2026)
        res = {"x_opt": xo.tolist()}
        for sig_r in (0.0, 0.025, 0.05, 0.10):
            for name, x in (("baseline", rc.X0), ("optimized", xo)):
                R1 = Mh.layout(x)
                mins, fr, wcs = [], [], []
                for it in range(200 if sig_r > 0 else 1):
                    R1p = np.clip(R1 + rng.normal(0, sig_r, R1.shape), rc.R1_MIN, rc.R1_MAX)
                    eps = float(rng.uniform(4.2, 4.6)) if sig_r > 0 else 4.4
                    # sigma = 0: the realized etching error replaces the statistical phase-error term
                    r = Mh.rho(x, sigma=0.0, eps_set=(eps,), thetas=(0.0,), R1=R1p)[0, 0, 0]
                    mins.append(float(r.min())); fr.append(float((r >= 10).mean()))
                res[f"{name}_{sig_r}"] = {"min_rho": mins, "frac10": fr}
                print(name, sig_r, np.mean(mins), np.percentile(mins, 5), np.mean(fr), flush=True)

    elif a.part == "layouts":
        xo = np.array(next(r["x_best"] for r in R["proposed"] if r["seed"] == R["best_seed"]))
        res = {"x_opt": xo.tolist()}
        for name, x in (("baseline", rc.X0), ("optimized", xo)):
            v = []
            for s in range(1, 41):
                rep = rc.report(rc.ArrayModel(hf, lf, seed=s), x)
                v.append({"seed": s, "rho_wc": rep["rho_wc"], "rho_min_normal": rep["rho_min_normal"], "frac10": rep["fraction_band_10dB"]})
            res[name] = v
            print(name, np.mean([q["rho_wc"] for q in v]), np.min([q["rho_wc"] for q in v]), flush=True)
    res["elapsed_s"] = time.time() - t0
    (out / f"{a.part}.json").write_text(json.dumps(res, default=float))
    print("done", a.part, round(res["elapsed_s"]), "s", flush=True)


if __name__ == "__main__":
    main()

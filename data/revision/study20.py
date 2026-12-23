"""examples/07_robust_cf_study.py with 20 seeds and a process pool (same steps, same settings); long runs measured in J.

    OMP_NUM_THREADS=1 PYTHONPATH=<repo>:. python study20.py <repo> <out.json>
"""
import importlib.util, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from metasurface_optimizer.optimization import robust_cf as rc
from metasurface_optimizer.solvers.ring_disc_array import FIG2_F_GHZ, FIG2_PHASE_DEG, FIG2_R1_MM

REPO, OUT = Path(sys.argv[1]), sys.argv[2]
spec = importlib.util.spec_from_file_location("s07", REPO / "examples/07_robust_cf_study.py"); s07 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s07)
SEEDS = list(range(20))
G = {}

def ctx():
    if not G:
        hf = rc.load_hf(REPO / "data/openems/cell_database"); lf = rc.LFCells()
        g_all = np.array([[complex(v) for v in row] for row in (hf.G[list(hf.h).index(3.0), int(np.argmin(np.abs(hf.eps - 4.4)))][list(np.round(hf.k2, 4)).index(0.92), list(np.round(hf.gap, 4)).index(0.12)])])
        G.update(hf=hf, lf=lf, g_all=g_all, fit=lf.fit(hf.r1, hf.f, g_all))
        G.update(Mh=rc.ArrayModel(hf, lf), Ml=rc.ArrayModel(lf, lf))
    return G

VARIANTS = {"full": (dict(), dict()), "no_physics_prior": (dict(physics_prior=False), dict()), "no_phase_error_term": (dict(), dict(sigma=0.0)),
            "nominal_objective": (dict(), dict(robust=False)), "no_counterfactual_penalty": (dict(), dict(lam_cf=0.0)),
            "mean_only_acquisition": (dict(uncertainty=False), dict())}

def prop(a):
    name, s = a
    c = ctx(); ckw, okw = VARIANTS[name]
    r = rc.CounterfactualOptimizer(rc.Objective(c["Mh"], **okw), rc.Objective(c["Ml"], **okw), rc.CFConfig(n_max=40, seed=s, **ckw)).run()
    x = np.array(r["x_best"]); rep = rc.report(c["Mh"], x); full = rc.Objective(c["Mh"])(x)
    out = {"variant": name, "seed": s, "x_best": r["x_best"], "report": rep, "J": full["J"], "changed": s07.changed(r["x_best"]),
           "l1": float(np.sum(np.abs(rc.to_u(x) - rc.to_u(rc.X0)))), "time_s": r["time_s"]}
    if name == "full":
        out.update(curve=r["curve"], pred_log=r["pred_log"], y_best=r["y_best"])
    return out

def base(a):
    m, s, n = a
    c = ctx(); fn = {"random_search": rc.random_search, "genetic_algorithm": rc.genetic_algorithm, "particle_swarm": rc.particle_swarm}[m]
    r = fn(rc.Objective(c["Mh"]), n, s); x = np.array(r["x_best"])
    return {"method": m, "seed": s, "budget": n, "x_best": r["x_best"], "y_best": r["y_best"], "report": rc.report(c["Mh"], x),
            "changed": s07.changed(r["x_best"]), "l1": float(np.sum(np.abs(rc.to_u(x) - rc.to_u(rc.X0)))), "curve": r["curve"]}

if __name__ == "__main__":
    t0 = time.time(); c = ctx(); hf, lf, Mh = c["hf"], c["lf"], c["Mh"]; R = {}
    R["calibration_fit"] = c["fit"]
    R["baseline"] = rc.report(Mh, rc.X0)
    with Pool(4) as p:
        P = p.map(prop, [(v, s) for v in VARIANTS for s in SEEDS], chunksize=1)
        B = p.map(base, [(m, s, 40) for m in ("random_search", "genetic_algorithm", "particle_swarm") for s in SEEDS], chunksize=1)
    R["proposed"] = [q for q in P if q["variant"] == "full"]
    R["ablation"] = {v: [{"seed": q["seed"], "rho_wc": q["report"]["rho_wc"], "J": q["J"], "changed": len(q["changed"]), "l1": q["l1"]} for q in P if q["variant"] == v] for v in VARIANTS}
    R["baselines"] = {m: [q for q in B if q["method"] == m] for m in ("random_search", "genetic_algorithm", "particle_swarm")}
    R["elapsed_s"] = time.time() - t0
    json.dump(R, open(OUT, "w"), default=float)
    print("done study20", round(R["elapsed_s"]), "s", flush=True)

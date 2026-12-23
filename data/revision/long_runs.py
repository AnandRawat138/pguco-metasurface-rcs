"""E1b: 600-evaluation runs of the surrogate-free baselines (20 seeds): evaluations needed to reach the proposed method's
20-seed mean objective J and mean rho_wc."""
import json, sys
from multiprocessing import Pool
import numpy as np
sys.argv += []
import extra_experiments as ee
from metasurface_optimizer.optimization import robust_cf as rc
REPO, OUT = sys.argv[1], sys.argv[2]

def job(a):
    m, s = a
    if not ee.CTX: ee.setup(REPO)
    fn = {"random_search": rc.random_search, "genetic_algorithm": rc.genetic_algorithm, "particle_swarm": rc.particle_swarm}[m]
    r = fn(rc.Objective(ee.CTX["Mh"]), 600, s)
    return {"method": m, "seed": s, "curve": [(p["n_hf"], p["best_J"], p["best_rho_wc"]) for p in r["curve"]]}

if __name__ == "__main__":
    with Pool(4) as p:
        res = p.map(job, [(m, s) for m in ("particle_swarm", "genetic_algorithm", "random_search") for s in range(20)], chunksize=1)
    json.dump(res, open(OUT, "w"))

"""Shared setup: reproduces the submitted study's models from the public database (no new physics)."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from metasurface_optimizer.optimization import robust_cf as rc

D = json.load(open(REPO / "data/results/robust_cf_results.json"))
BETA = D["calibration"]["lf_vs_openems_beta"]
XOPT = np.array([r for r in D["proposed"] if r["seed"] == D["best_seed"]][0]["x_best"])
X0 = rc.X0.copy()
C0 = 299792458.0

def models(seed=1):
    hf = rc.load_hf(REPO / "data/openems/cell_database")
    lf = rc.LFCells(beta=dict(BETA))
    return hf, lf, rc.ArrayModel(hf, lf, seed=seed)

def cell_gammas(M, x, eps, theta, pol, R1=None):
    """Per-cell Gamma (N, F_BAND) exactly as in the submitted HF model (full-wave normal + circuit angular ratio)."""
    x = np.asarray(x, float)
    k2, k3, h = x[4], x[5], x[6]
    R1 = M.layout(x) if R1 is None else R1
    G = rc._apply(M.cells.table(k2, k3, h, eps), rc._weights(M.r1_grid, R1.ravel()))
    if theta:
        G = G * rc._apply(M.lf.ratio(M.lf.r1, k2, k3, h, eps, theta, pol), rc._weights(M.lf.r1, R1.ravel()))
    return G, R1

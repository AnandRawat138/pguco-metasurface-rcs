"""JMMCT revision checks (PO, submitted cell model: openEMS normal incidence + circuit angular ratio).
(1) Is the 4-angle grid {0,10,20,30} deg enough? Worst case recomputed on a 1-deg grid 0..30 deg.
(2) Bistatic PO patterns at normal incidence (sigma_delta = 0), phi = 0 and 45 deg cuts, relative to the
    equal-size PEC plate's specular peak."""
import json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import rc, models, cell_gammas, X0, XOPT, C0
hf, lf, M = models(seed=1)
out = {}
for name, x in (("baseline", X0), ("optimized", XOPT)):
    r4 = M.rho(x)                                   # (eps, theta4, pol, F)
    r31 = M.rho(x, thetas=tuple(float(t) for t in range(31)))
    i4 = np.unravel_index(np.argmin(r4), r4.shape); i31 = np.unravel_index(np.argmin(r31), r31.shape)
    out[name] = {"rho_wc_4angles": float(r4.min()), "scen_4": [rc.EPS_SET[i4[0]], rc.THETA_SET[i4[1]], rc.POLS[i4[2]], float(rc.F_BAND[i4[3]])],
                 "rho_wc_1deg": float(r31.min()), "scen_1deg": [rc.EPS_SET[i31[0]], int(i31[1]), rc.POLS[i31[2]], float(rc.F_BAND[i31[3]])]}
    print(name, out[name], flush=True)
# bistatic cuts
n = rc.N_SIDE; P = rc.PERIOD * 1e-3; xs = (np.arange(n) - (n - 1) / 2) * P
th = np.radians(np.linspace(-90, 90, 1801))
cuts = {}
for f in (7.0, 9.5, 12.0):
    j = int(np.argmin(np.abs(rc.F_BAND - f))); k = 2 * np.pi * f * 1e9 / C0
    cuts[f] = {}
    for name, x in (("PEC", None), ("baseline", X0), ("optimized", XOPT)):
        g = -np.ones((n, n)) if x is None else cell_gammas(M, x, 4.4, 0.0, "TE")[0][:, j].reshape(n, n)
        for phi in (0.0, 45.0):
            u = np.sin(th) * np.cos(np.radians(phi)); v = np.sin(th) * np.sin(np.radians(phi))
            Ex = np.exp(1j * k * np.outer(u, xs)); Ey = np.exp(1j * k * np.outer(v, xs))
            af = np.einsum("ti,ij,tj->t", Ex, g, Ey)
            el = (np.sinc(k * u * P / (2 * np.pi)) * np.sinc(k * v * P / (2 * np.pi))) ** 2 * np.cos(th) ** 2
            cuts[f][f"{name}_phi{phi:g}"] = (10 * np.log10(np.abs(af) ** 2 * el / n ** 4 + 1e-30)).tolist()
out["bistatic"] = {"theta_deg": np.degrees(th).tolist(), "cuts": {str(k): v for k, v in cuts.items()}}
json.dump(out, open("dense_bistatic.json", "w"))
for f in cuts:
    print(f, {k: round(max(v), 2) for k, v in cuts[f].items()})

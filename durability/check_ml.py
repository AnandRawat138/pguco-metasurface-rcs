"""Checks of the cover-layer MoM (pmom_ml) before it is used:
1. no cover reproduces data/mom/pmom.solve;
2. a cover of air (eps_r = 1) changes only the phase of Gamma;
3. lossless FR4 and lossless cover: |Gamma| = 1 (no grating lobes, so all power is reflected);
4. without a pattern, Gamma_bg equals an independent transmission-line (ABCD) calculation."""
import json
import numpy as np
from pmom_ml import KernelML, solve_ml, Cell, ring_disc_mask, specular_terms, eps_complex, C0
from pmom import Kernel, solve

n, a = 64, 10e-3
mask = ring_disc_mask(n, a, 3.2e-3, 0.9175, 0.7222)
cell = Cell(mask)
out = {}
for f in (7e9, 10e9, 12e9):
    for pol, th in (("TE", 0.0), ("TE", 30.0), ("TM", 30.0)):
        g0 = solve(cell, Kernel(n, a, f, th), pol)["gamma"]
        g1 = solve_ml(cell, KernelML(n, a, f, th), pol)["gamma"]
        ga = solve_ml(cell, KernelML(n, a, f, th, cover=[(1.0, 0.0, 2e-3)]), pol)["gamma"]
        gl = solve_ml(cell, KernelML(n, a, f, th, cover=[(3.3, 0.0, 0.5e-3), (3.2, 0.0, 0.25e-3)], tan_d=0.0), pol)["gamma"]
        out[f"{f/1e9:g}GHz_{pol}{th:g}"] = {"pmom": [g0.real, g0.imag], "no_cover_diff": abs(g1 - g0),
                                           "air_cover_mag_diff": abs(abs(ga) - abs(g0)), "lossless_mag": abs(gl)}
        print(f"{f/1e9:5.1f} GHz {pol} {th:4.0f} deg | no-cover diff {abs(g1-g0):.1e} | air-cover |G| diff {abs(abs(ga)-abs(g0)):.1e} | lossless |G| {abs(gl):.5f}")

# 4. independent ABCD chain at normal incidence, no pattern
f = 10e9; k0 = 2 * np.pi * f / C0
cover = [(4.6, 0.015, 0.5e-3, 0.0), (3.2, 0.04, 0.25e-3, 0.0)]
eps_sub = 4.4 * (1 - 0.02j); h = 3e-3
eta0 = 376.730313668
def abcd(eps, d):
    n_ = np.sqrt(eps); n_ = n_ if n_.imag <= 0 else -n_
    Z = eta0 / n_; b = k0 * n_ * d
    return np.array([[np.cos(b), 1j * Z * np.sin(b)], [1j * np.sin(b) / Z, np.cos(b)]])
Zl = 1j * eta0 / np.sqrt(eps_sub) * np.tan(k0 * np.sqrt(eps_sub) * h)
Mtot = np.eye(2)
for er, td, d, sg in reversed(cover):
    Mtot = Mtot @ abcd(eps_complex(er, td, sg, f), d)
Zin = (Mtot[0, 0] * Zl + Mtot[0, 1]) / (Mtot[1, 0] * Zl + Mtot[1, 1])
G_abcd = (Zin - eta0) / (Zin + eta0)
G_ml = specular_terms(f, np.array(0.0), eps_sub, h, cover)["TE"][0]
print(f"no pattern, 10 GHz: ABCD {G_abcd:.6f}  pmom_ml {G_ml:.6f}  diff {abs(G_abcd-G_ml):.1e}")
out["bg_abcd_diff"] = abs(G_abcd - G_ml)
json.dump(out, open("check_ml.json", "w"), indent=1)

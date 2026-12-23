"""Verification of the periodic MoM against independent closed-form limits (logged to verify_analytic.json):
(1) fully metallized cell on the grounded slab -> Gamma = -1 exactly (TE/TM, 0 and 30 deg);
(2) free-standing inductive strip grating (w/a = 0.1, a/lambda = 0.1), TE at 0/30/45 deg, vs Marcuvitz
    X/Z_TE = (a cos(theta)/lambda) ln csc(pi w / 2a), Gamma = -1/(1 + 2jX)  [Waveguide Handbook, 1951];
(3) free-standing capacitive strip grating (gap g/a = 0.1), normal incidence, vs B/Y0 = (4a/lambda) ln csc(pi g / 2a);
(4) power balance |Gamma|^2 + |T|^2 = 1 for the lossless free-standing gratings;
(5) TE = TM and zero cross-polarization for the circular ring-disc cell at normal incidence; phi = 0 vs 45 deg at 20 deg."""
import json, numpy as np
from pmom import Cell, Kernel, solve, ring_disc_mask
a = 10e-3; out = {}
c = Cell(np.ones((32, 32), bool))
out["full_metal"] = {f"{th}_{p}": solve(c, Kernel(32, a, 10e9, th), p)["gamma"].__repr__() for th in (0, 30) for p in ("TE", "TM")}
f = 3e9; lam = 299792458 / f
for N in (64, 128, 256):
    cc = (np.arange(N) + 0.5) * a / N; w = 0.1 * a
    m = np.zeros((N, N), bool); m[np.abs(cc - a / 2) < w / 2, :] = True; cell = Cell(m)
    wq = m[:, 0].sum() * a / N  # realized (pixel-quantized) width
    for th in (0, 30, 45):
        g = solve(cell, Kernel(N, a, f, th, grounded=False), "TE")["gamma"]
        X = (a * np.cos(np.radians(th)) / lam) * np.log(1 / np.sin(np.pi * wq / (2 * a)))
        gm = -1 / (1 + 2j * X)
        out[f"ind_N{N}_th{th}"] = {"mom": [g.real, g.imag], "marcuvitz": [gm.real, gm.imag], "abs_diff": abs(g - gm),
                                   "power": abs(g) ** 2 + abs(1 + g) ** 2, "w_realized_mm": wq * 1e3}
    gq = a - (~m[:, 0]).sum() * 0  # placeholder
    m2 = np.zeros((N, N), bool); m2[np.abs(cc - a / 2) < 0.45 * a, :] = True; cell2 = Cell(m2)
    gap = a - m2[:, 0].sum() * a / N
    g = solve(cell2, Kernel(N, a, f, 0, grounded=False), "TM")["gamma"]
    B = (4 * a / lam) * np.log(1 / np.sin(np.pi * gap / (2 * a))); gm = -1j * B / (2 + 1j * B)
    out[f"cap_N{N}"] = {"mom": [g.real, g.imag], "marcuvitz": [gm.real, gm.imag], "abs_diff": abs(g - gm), "power": abs(g) ** 2 + abs(1 + g) ** 2,
                        "gap_realized_mm": gap * 1e3}
c = Cell(ring_disc_mask(128, a, 3e-3, 0.92, 0.80))
for fr in (8e9, 10.8e9):
    k = Kernel(128, a, fr, 0); te, tm = solve(c, k, "TE"), solve(c, k, "TM")
    k0, k45 = Kernel(128, a, fr, 20), Kernel(128, a, fr, 20, phi_deg=45)
    out[f"ring_{fr/1e9:g}"] = {"TE_minus_TM": abs(te["gamma"] - tm["gamma"]), "xpol": max(abs(te["xpol"]), abs(tm["xpol"])),
                               "phi0_vs_45_TE": abs(solve(c, k0, "TE")["gamma"] - solve(c, k45, "TE")["gamma"]),
                               "phi0_vs_45_TM": abs(solve(c, k0, "TM")["gamma"] - solve(c, k45, "TM")["gamma"])}
json.dump(out, open("verify_analytic.json", "w"), indent=1, default=str)
for k, v in out.items(): print(k, v)

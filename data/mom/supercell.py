"""Local-periodicity (dissimilar-neighbour coupling) test with the periodic MoM.
An M x M window of the seed-1 layout is solved as one super-cell (period M*10 mm, 128 pixels per cell), so the
coupling between its dissimilar neighbours is included exactly; the physical-optics/Eq. 5 prediction for the same
periodic super-array is the mean of the M*M single-cell (locally periodic) Gammas computed by the same MoM and mesh.
Usage: python3 supercell.py DESIGN(baseline|optimized) WINDOW_ROW WINDOW_COL M THETA POL"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from pmom import Cell, Kernel, solve, ring_disc_mask
from common import models, X0, XOPT
design, r0, c0, M, th, pol = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
FREQS = [float(v) for v in sys.argv[7].split(",")] if len(sys.argv) > 7 else [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
x = X0 if design == "baseline" else XOPT
hf, lf, Mod = models(seed=1)
R1 = Mod.layout(x)[r0:r0 + M, c0:c0 + M]  # R1[ix, iy] in mm; row index along x
k2, k3 = x[4], x[5]
n = int(sys.argv[8]) if len(sys.argv) > 8 else 128; a = 10e-3
big = np.zeros((M * n, M * n), bool)
for i in range(M):
    for j in range(M):
        big[i * n:(i + 1) * n, j * n:(j + 1) * n] = ring_disc_mask(n, a, R1[i, j] * 1e-3, k2, k3)
csc = Cell(big)
res = {"design": design, "window": [r0, c0], "M": M, "theta": th, "pol": pol, "R1_mm": R1.tolist(), "rows": []}
for f in FREQS:
    t = time.time()
    single = []
    ker1 = Kernel(n, a, f * 1e9, th)
    for i in range(M):
        for j in range(M):
            single.append(solve(Cell(ring_disc_mask(n, a, R1[i, j] * 1e-3, k2, k3)), ker1, pol)["gamma"])
    po = np.mean(single)
    kerM = Kernel(M * n, M * a, f * 1e9, th, Q=4)
    s = solve(csc, kerM, pol, restart=int(os.environ.get("PMOM_RESTART", 300)), maxiter=int(os.environ.get("PMOM_MAXITER", 60000)))
    row = {"f": f, "po": [po.real, po.imag], "sc": [s["gamma"].real, s["gamma"].imag], "iters": s["iters"], "flag": int(s["flag"]),
           "po_dB": 20 * np.log10(abs(po)), "sc_dB": 20 * np.log10(abs(s["gamma"])), "diff_abs": abs(s["gamma"] - po), "t": time.time() - t}
    res["rows"].append(row)
    print(design, f, f"PO {row['po_dB']:.2f} dB  super-cell {row['sc_dB']:.2f} dB  |diff| {row['diff_abs']:.3f}  it {s['iters']} flag {s['flag']}  {row['t']:.0f}s", flush=True)
    json.dump(res, open(f"supercell_{design}_{r0}_{c0}_M{M}_th{th:g}_{pol}_n{n}.json", "w"))

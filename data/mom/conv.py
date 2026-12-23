"""Mesh convergence of the periodic MoM: baseline cell R1 = 3 mm (and 4.5, 1.5 mm), normal and 30 deg TE/TM."""
import numpy as np, time, json, sys
from pmom import Cell, Kernel, solve, ring_disc_mask
a = 10e-3; N = int(sys.argv[1]); out = {}
for R1 in (1.5, 3.0, 4.5):
    c = Cell(ring_disc_mask(N, a, R1 * 1e-3, 0.92, 0.80))
    for f in (7.2, 8.0, 9.0, 10.8, 12.0):
        t = time.time(); k0 = Kernel(N, a, f * 1e9, 0); k30 = Kernel(N, a, f * 1e9, 30)
        g0 = solve(c, k0, "TE"); te = solve(c, k30, "TE", x0=None); tm = solve(c, k30, "TM")
        out[f"{R1}_{f}"] = {"g0": [g0["gamma"].real, g0["gamma"].imag], "te30": [te["gamma"].real, te["gamma"].imag],
                            "tm30": [tm["gamma"].real, tm["gamma"].imag], "iters": [g0["iters"], te["iters"], tm["iters"]],
                            "flags": [g0["flag"], te["flag"], tm["flag"]], "time_s": time.time() - t}
        print(N, R1, f, np.degrees(np.angle(g0["gamma"])).round(2), round(abs(g0["gamma"]), 4), out[f"{R1}_{f}"]["iters"], round(time.time() - t, 1), flush=True)
json.dump(out, open(f"conv_N{N}.json", "w"))

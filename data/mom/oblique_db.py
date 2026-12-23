"""Oblique-incidence cell database with the periodic MoM (N = 128 pixels per 10 mm cell, 0.078 mm).
Families: baseline (kappa2 0.92, kappa3 0.80) and optimized (0.9175, 0.7222), h = 3 mm, tan d = 0.02.
Grid: R1 = 1.5:0.25:4.5 mm, f = 7.0:0.2:12.0 GHz, eps_r in {4.2, 4.4, 4.6}, theta in {0, 10, 20, 30} deg, TE and TM.
Usage: python3 oblique_db.py WORKER NWORKERS  (frequencies split round-robin)."""
import sys, json, time
import numpy as np
from pmom import Cell, Kernel, solve, ring_disc_mask
a, N = 10e-3, 128
FAM = {"baseline": (0.92, 0.80), "optimized": (0.9174818735242746, 0.7222400804014761)}
R1S = np.round(np.arange(1.5, 4.5001, 0.25), 3); FS = np.array(sorted(set(np.round(np.arange(7.0, 12.0001, 0.4), 3)) | {12.0}))
w, nw = int(sys.argv[1]), int(sys.argv[2])
cells = {(fam, r): Cell(ring_disc_mask(N, a, r * 1e-3, *FAM[fam])) for fam in FAM for r in R1S}
out = open(f"oblique_db_w{w}.jsonl", "a")
DONE = {tuple(b) for b in json.load(open("done_blocks.json"))}
TODO = [(f, eps, th) for f in FS for eps in (4.2, 4.4, 4.6) for th in (0.0, 10.0, 20.0, 30.0) if (float(f), eps, th) not in DONE]
for bi, (f, eps, th) in enumerate(TODO):
    if bi % nw != w: continue
    if True:
        if True:
            t = time.time(); ker = Kernel(N, a, f * 1e9, th, eps_r=eps)
            for (fam, r), c in cells.items():
                for pol in (("TE",) if th == 0 else ("TE", "TM")):
                    s = solve(c, ker, pol)
                    out.write(json.dumps({"fam": fam, "r1": float(r), "f": float(f), "eps": eps, "th": th, "pol": pol,
                                          "re": s["gamma"].real, "im": s["gamma"].imag, "xpol": abs(s["xpol"]),
                                          "iters": s["iters"], "flag": int(s["flag"])}) + "\n")
            out.flush()
            print(w, f, eps, th, round(time.time() - t, 1), flush=True)

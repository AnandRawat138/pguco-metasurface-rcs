"""RCS reduction of the 30 x 30 board with and without a protective cover, by the cover-layer MoM (pmom_ml).

Method (the paper's PO / Eq. 5 model, with MoM cells): Gamma of the board = mean of the 900 locally periodic
cell coefficients of the seed-1 layout; specular reduction against a bare metal plate of the same size
= -20 log10 |mean Gamma|. Every cell is solved with the same 64-pixel mesh as the super-cell runs; cells that give
the same pixel mask are solved once. The reference plate is the uncovered metal skin, because that is what the
board replaces on the aircraft.

Usage: python cover_rcs.py            (all covers, normal incidence, 7-12 GHz)
       python cover_rcs.py retune     (radius scale factor scan under the selected cover)
       python cover_rcs.py oblique    (30 deg TE/TM for no cover and the selected cover)"""
import sys, json, time, hashlib
from pathlib import Path
from multiprocessing import Pool
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / "data" / "mom"))
from pmom_ml import KernelML, solve_ml, Cell, ring_disc_mask  # noqa: E402

N, A = 64, 10e-3
FREQS = [7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0]
ADH = (3.0, 0.02, 0.10e-3)     # epoxy film adhesive, 0.10 mm
PU = (3.2, 0.04, 0.25e-3)      # polyurethane rain-erosion coating, 0.25 mm
COVERS = {  # listed from the pattern upward: (eps_r, tan_d, thickness m[, conductivity S/m])
    "none": [],
    "eglass_0.5": [ADH, (4.6, 0.015, 0.50e-3), PU],
    "quartz_0.5": [ADH, (3.3, 0.005, 0.50e-3), PU],
    "quartz_0.25": [ADH, (3.3, 0.005, 0.25e-3), (3.2, 0.04, 0.15e-3)],
    "eglass_1.0": [ADH, (4.6, 0.015, 1.00e-3), PU],
    "cfrp_0.5_on_top": [ADH, (10.0, 0.0, 0.50e-3, 1.0e4)],
}
SELECTED = "quartz_0.5"


def layout(design):
    from common import models, X0, XOPT
    x = X0 if design == "baseline" else XOPT
    _, _, Mod = models(seed=1)
    return Mod.layout(x), float(x[4]), float(x[5])


def _job(args):
    cover, f, th, pol, masks, hsub = args
    ker = KernelML(N, A, f * 1e9, th, cover=cover, h=hsub)
    return [solve_ml(Cell(m), ker, pol)["gamma"] for m in masks]


def board_gamma(design, cover, freqs=FREQS, th=0.0, pol="TE", scale=1.0, pool=None, hsub=3.0e-3):
    R1, k2, k3 = layout(design)
    keys, uniq, idx = {}, [], []
    for r in R1.ravel():
        m = ring_disc_mask(N, A, r * scale * 1e-3, k2, k3)
        h = hashlib.sha1(np.packbits(m).tobytes()).hexdigest()
        if h not in keys:
            keys[h] = len(uniq); uniq.append(m)
        idx.append(keys[h])
    idx = np.array(idx)
    res = (pool.map if pool else map)(_job, [(cover, f, th, pol, uniq, hsub) for f in freqs])
    G = np.array([np.mean(np.array(g)[idx]) for g in res])
    return G, len(uniq)


def red_db(G):
    return (-20 * np.log10(np.abs(G))).tolist()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "covers"
    t0 = time.time()
    with Pool(6) as pool:
        if mode == "covers":
            out = {"freqs_GHz": FREQS, "mesh": N, "covers": {k: [list(map(list, c))] for k, c in COVERS.items()}, "rows": {}}
            for design in ("optimized", "baseline"):
                for name, cov in COVERS.items():
                    G, nu = board_gamma(design, cov, pool=pool)
                    r = red_db(G)
                    out["rows"][f"{design}|{name}"] = {"reduction_dB": r, "min_dB": min(r), "gamma": [[g.real, g.imag] for g in G], "unique_cells": nu}
                    print(f"{design:9s} {name:16s} min {min(r):6.2f} dB | " + " ".join(f"{v:5.1f}" for v in r), flush=True)
            json.dump(out, open(HERE / "cover_rcs.json", "w"), indent=1)
        elif mode == "retune":   # argv[2]: comma list of FR4_mm:radius_scale pairs; results are added to cover_retune.json
            fn = HERE / "cover_retune.json"
            out = json.load(open(fn)) if fn.exists() else {"freqs_GHz": FREQS, "cover": SELECTED, "rows": {}}
            for pair in sys.argv[2].split(","):
                hmm, s = (float(v) for v in pair.split(":"))
                G, nu = board_gamma("optimized", COVERS[SELECTED], scale=s, pool=pool, hsub=hmm * 1e-3)
                r = red_db(G)
                out["rows"][f"h{hmm:.2f}_s{s:.3f}"] = {"fr4_mm": hmm, "scale": s, "reduction_dB": r, "min_dB": min(r), "unique_cells": nu}
                print(f"FR4 {hmm:.2f} mm scale {s:.3f} min {min(r):6.2f} dB | " + " ".join(f"{v:5.1f}" for v in r), flush=True)
                json.dump(out, open(fn, "w"), indent=1)
        elif mode == "oblique":
            scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
            out = {"freqs_GHz": FREQS, "theta": 30, "scale_selected": scale, "rows": {}}
            for name, s in (("none", 1.0), (SELECTED, 1.0), (SELECTED, scale)):
                for pol in ("TE", "TM"):
                    G, _ = board_gamma("optimized", COVERS[name], th=30.0, pol=pol, scale=s, pool=pool)
                    r = red_db(G)
                    out["rows"][f"{name}|{pol}|scale{s:.2f}"] = {"reduction_dB": r, "min_dB": min(r)}
                    print(f"{name:12s} {pol} scale {s:.2f} min {min(r):6.2f} dB | " + " ".join(f"{v:5.1f}" for v in r), flush=True)
            json.dump(out, open(HERE / f"cover_oblique.json", "w"), indent=1)
    print(f"{time.time() - t0:.0f} s")

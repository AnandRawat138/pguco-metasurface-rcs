"""Direct cover-layer MoM check of the re-designed covered board (not through the lookup table):
frequencies between the 0.5 GHz design grid, 30 deg TE and TM, and FR4 eps_r 4.2 / 4.6.
Usage: python verify_covered.py H_MM     (layout from optimize_layout.json)  -> verify_covered.json"""
import sys, json, hashlib, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / "data" / "mom"))
from pmom_ml import KernelML, solve_ml, Cell, ring_disc_mask  # noqa: E402
from cover_rcs import COVERS, SELECTED, N, A  # noqa: E402
from common import XOPT  # noqa: E402

K2, K3 = float(XOPT[4]), float(XOPT[5])


COVER = [COVERS[SELECTED]]


def job(a):
    f, th, pol, eps, h, masks, cov = a
    ker = KernelML(N, A, f * 1e9, th, cover=cov, eps_r=eps, h=h)
    return [solve_ml(Cell(m), ker, pol)["gamma"] for m in masks]


def run(pool, R1, h, freqs, th=0.0, pol="TE", eps=4.4):
    keys, uniq, idx = {}, [], []
    for r in np.ravel(R1):
        m = ring_disc_mask(N, A, r * 1e-3, K2, K3); k = hashlib.sha1(np.packbits(m).tobytes()).hexdigest()
        if k not in keys:
            keys[k] = len(uniq); uniq.append(m)
        idx.append(keys[k])
    res = pool.map(job, [(f, th, pol, eps, h, uniq, COVER[0]) for f in freqs])
    return [float(-20 * np.log10(abs(np.mean(np.array(g)[idx])))) for g in res]


if __name__ == "__main__":
    if sys.argv[1] == "bare":   # the uncovered paper design, same MoM and cases, for comparison
        from common import models
        hmm, COVER[0] = 3.0, []
        R1 = models(seed=1)[2].layout(XOPT); tag = "bare"
    else:
        hmm = float(sys.argv[1]); tag = f"h{hmm:.2f}"
        R1 = np.array(json.load(open(HERE / "optimize_layout.json"))["rows"][tag]["R1_mm"])
    h = hmm * 1e-3
    fine = [round(7.0 + 0.25 * i, 2) for i in range(21)]
    half = [round(7.0 + 0.5 * i, 2) for i in range(11)]
    out = {"fr4_mm": hmm, "cover": SELECTED if COVER[0] else "none", "cases": {}}
    t0 = time.time()
    with Pool(7) as pool:
        for name, kw, fr in (("normal_0.25GHz", {}, fine), ("TE30", dict(th=30.0, pol="TE"), half), ("TM30", dict(th=30.0, pol="TM"), half),
                             ("eps4.2", dict(eps=4.2), half), ("eps4.6", dict(eps=4.6), half)):
            r = run(pool, R1, h, fr, **kw)
            out["cases"][name] = {"freqs_GHz": fr, "reduction_dB": r, "min_dB": min(r)}
            print(f"{name:15s} min {min(r):5.2f} dB | " + " ".join(f"{v:5.1f}" for v in r), flush=True)
            json.dump(out, open(HERE / f"verify_{tag}.json", "w"), indent=1)
    print(f"{time.time() - t0:.0f} s")

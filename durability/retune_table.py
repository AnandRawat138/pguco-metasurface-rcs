"""Retune of the covered board: FR4 thickness h and one common scale factor on all ring/disc radii.

For each h, every distinct 64-pixel cell mask that a radius in 1.2-5.4 mm can produce is solved once with the
cover-layer MoM (7-12 GHz). Any radius scale is then an exact lookup at this mesh, so the scale scan is free.
Board reduction = -20 log10 |mean of the 900 cell Gammas| (seed-1 layout), as in cover_rcs.py.
Usage: python retune_table.py 2.5,2.6,2.7,2.8      -> retune_table_h<h>.npz, retune_scan.json"""
import sys, json, hashlib, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / "data" / "mom"))
from cover_rcs import COVERS, SELECTED, FREQS, N, A, _job, layout  # noqa: E402
from pmom_ml import ring_disc_mask  # noqa: E402

R_GRID = np.round(np.arange(1.2, 5.4, 0.002), 4)
SCALES = np.round(np.arange(0.85, 1.2001, 0.005), 3)


def key(m):
    return hashlib.sha1(np.packbits(m).tobytes()).hexdigest()


def build(hmm, pool, k2, k3):
    fn = HERE / f"retune_table_h{hmm:.2f}.npz"
    if fn.exists():
        d = np.load(fn); return d["ridx"], d["G"]
    keys, uniq, ridx = {}, [], []
    for r in R_GRID:
        m = ring_disc_mask(N, A, r * 1e-3, k2, k3); h = key(m)
        if h not in keys:
            keys[h] = len(uniq); uniq.append(m)
        ridx.append(keys[h])
    t = time.time()
    G = np.array(pool.map(_job, [(COVERS[SELECTED], f, 0.0, "TE", uniq, hmm * 1e-3) for f in FREQS]))  # (F, n_masks)
    print(f"h {hmm:.2f} mm: {len(uniq)} masks, {time.time() - t:.0f} s", flush=True)
    np.savez(fn, ridx=np.array(ridx), G=G, R_GRID=R_GRID)
    return np.array(ridx), G


def board(R1, s, ridx, G):
    r = np.round(R1.ravel() * s, 3)
    j = np.clip(np.searchsorted(R_GRID, r - 1e-9), 0, len(R_GRID) - 1)
    # nearest grid radius (grid step 2 um, far below the 156 um pixel)
    j = np.where((j > 0) & (np.abs(R_GRID[j - 1] - r) < np.abs(R_GRID[j] - r)), j - 1, j)
    return G[:, ridx[j]].mean(axis=1)


if __name__ == "__main__":
    hs = [float(v) for v in sys.argv[1].split(",")]
    R1, k2, k3 = layout("optimized")
    fn = HERE / "retune_scan.json"
    out = json.load(open(fn)) if fn.exists() else {"cover": SELECTED, "freqs_GHz": FREQS, "rows": {}}
    with Pool(7) as pool:
        for hmm in hs:
            ridx, G = build(hmm, pool, k2, k3)
            best = None
            for s in SCALES:
                red = -20 * np.log10(np.abs(board(R1, s, ridx, G)))
                row = {"fr4_mm": hmm, "scale": float(s), "reduction_dB": red.tolist(), "min_dB": float(red.min())}
                out["rows"][f"h{hmm:.2f}_s{s:.3f}"] = row
                if best is None or row["min_dB"] > best["min_dB"]:
                    best = row
            print(f"h {hmm:.2f} best scale {best['scale']:.3f} min {best['min_dB']:.2f} dB | " +
                  " ".join(f"{v:5.1f}" for v in best["reduction_dB"]), flush=True)
            json.dump(out, open(fn, "w"), indent=1)

"""Re-design of the layout for the covered board, with the paper's own layout rule (Eq. 11) and the cover-aware MoM.

Eq. 11: the 30 x 30 board has 4 interleaved sub-lattices s; sub-lattice s is tuned at frequency f_s, and each of its
cells gets the radius R1 whose reflection phase at f_s best matches its random target phase phi*_n (seed 1).
Here the phase curve phi(R1; f_s) is the covered cell's (cover-layer MoM table of retune_table.py at FR4 thickness h),
kappa2 and kappa3 stay at the optimized values, R1 is limited to the paper's 1.5-4.5 mm. The four f_s are searched
exhaustively on the table's 0.5 GHz grid; the objective is the worst reduction over 7-12 GHz.
Usage: python optimize_layout.py 2.5,2.6,2.7,2.8   -> optimize_layout.json"""
import sys, json, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / "data" / "mom"))
from retune_table import R_GRID  # noqa: E402
from cover_rcs import FREQS  # noqa: E402
from common import models  # noqa: E402

_, _, MOD = models(seed=1)
PHI = MOD.phi_star; SUB = MOD.sub
FINE = (R_GRID >= 1.5) & (R_GRID <= 4.5)


def make_layout(fidx, G, ridx):
    """fidx: 4 indices into FREQS. Returns grid index (into R_GRID) of every cell."""
    gi = np.nonzero(FINE)[0]
    J = np.empty(PHI.shape, int)
    for s in range(4):
        ph = np.exp(1j * np.angle(G[fidx[s], ridx[gi]]))
        m = SUB == s
        d = np.abs(ph[None, :] - np.exp(1j * PHI[m])[:, None])
        J[m] = gi[np.argmin(d, axis=1)]
    return J


def evaluate(J, G, ridx):
    return -20 * np.log10(np.abs(G[:, ridx[J.ravel()]].mean(axis=1)))


if __name__ == "__main__":
    hs = [float(v) for v in sys.argv[1].split(",")]
    out = {"freqs_GHz": FREQS, "rows": {}}
    for hmm in hs:
        d = np.load(HERE / f"retune_table_h{hmm:.2f}.npz"); G, ridx = d["G"], d["ridx"]
        best = None
        nF = len(FREQS)
        for comb in itertools.combinations(range(nF), 4):   # f1 < f2 < f3 < f4 as in the paper
            J = make_layout(comb, G, ridx)
            red = evaluate(J, G, ridx)
            if best is None or red.min() > best[0]:
                best = (red.min(), comb, red, J)
        mn, comb, red, J = best
        R1 = R_GRID[J]
        row = {"fr4_mm": hmm, "f_s_GHz": [FREQS[i] for i in comb], "min_dB": float(mn), "reduction_dB": red.tolist(),
               "R1_mm": R1.tolist(), "R1_range_mm": [float(R1.min()), float(R1.max())]}
        out["rows"][f"h{hmm:.2f}"] = row
        print(f"h {hmm:.2f}  f_s {row['f_s_GHz']}  min {mn:.2f} dB | " + " ".join(f"{v:5.1f}" for v in red), flush=True)
    fn = HERE / "optimize_layout.json"
    old = json.load(open(fn)) if fn.exists() else {"freqs_GHz": FREQS, "rows": {}}
    old["rows"].update(out["rows"]); json.dump(old, open(fn, "w"), indent=1)

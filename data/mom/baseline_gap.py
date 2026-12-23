"""R7.5: why the reconstructed baseline gives 7.2 dB at 12 GHz. Uses only existing openEMS data:
(1) 0.05 mm database (paper) vs the 0.035 mm baseline-family table, each with its own layout (Eq. 11);
(2) per-subarray coherent sums at 12 GHz; (3) 40 layouts; (4) a frequency-scaling sensitivity of the cell curves."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import rc, models, X0
hf, lf, M = models(seed=1)
F = rc.F_BAND
rows = list(csv.DictReader(open(str(Path(__file__).resolve().parents[1] / "openems/song2016_cell_table_res035.csv"))))
r1 = np.unique([float(r["r1_mm"]) for r in rows]); ff = np.unique([float(r["f_ghz"]) for r in rows])
T = np.zeros((len(r1), len(ff)), complex)
for r in rows:
    T[np.searchsorted(r1, float(r["r1_mm"])), np.searchsorted(ff, float(r["f_ghz"]))] = float(r["re"]) + 1j * float(r["im"])
T35 = np.array([[np.interp(f, ff, T[i].real) + 1j * np.interp(f, ff, T[i].imag) for f in F] for i in range(len(r1))])

class Fixed:  # cell model returning one table
    def __init__(s, tab, r1): s.tab, s.r1 = tab, r1
    def table(s, *a): return s.tab

def rho_normal(cells, r1grid, seed=1, x=X0):
    m = rc.ArrayModel(cells, lf, seed=seed, r1_grid=r1grid)
    R1 = m.layout(x)
    G = rc._apply(cells.table(x[4], x[5], x[6], 4.4), rc._weights(r1grid, R1.ravel()))
    return -20 * np.log10(np.abs(G.sum(0)) / G.shape[0]), G, R1, m

out = {"f_GHz": F.tolist()}
r05, G05, R05, m05 = rho_normal(hf, hf.r1)
r35, G35, R35, _ = rho_normal(Fixed(T35, r1), r1)
out["rho_mesh005"] = r05.tolist(); out["rho_mesh0035"] = r35.tolist()
# subarray contributions at 12 GHz (fraction of the total coherent field)
j = len(F) - 1
sub = m05.sub.ravel()
out["subarray_sum_12GHz"] = [complex(G05[sub == s, j].sum() / G05.shape[0]).__repr__() for s in range(4)]
out["subarray_mean_gamma_12GHz_abs"] = [float(abs(G05[sub == s, j].mean())) for s in range(4)]
out["total_abs_12GHz"] = float(abs(G05[:, j].mean()))
# 40 layouts with each table
out["layouts_12GHz_mesh005"] = [float(rho_normal(hf, hf.r1, seed=s)[0][j]) for s in range(1, 41)]
out["layouts_12GHz_mesh0035"] = [float(rho_normal(Fixed(T35, r1), r1, seed=s)[0][j]) for s in range(1, 41)]
out["layouts_min_band_mesh005"] = [float(rho_normal(hf, hf.r1, seed=s)[0].min()) for s in range(1, 41)]
# sensitivity: shift every cell curve in frequency by a factor (resonances up by s), layout redone
base = hf.table(0.92, 0.80, 3.0, 4.4)  # (r1, F)
fsel = hf.f
full = hf.G[list(hf.h).index(3.0), int(np.argmin(np.abs(hf.eps - 4.4)))]
ik2 = int(np.argmin(np.abs(hf.k2 - 0.92))); ig = int(np.argmin(np.abs(hf.gap - 0.12)))
Gfull = full[ik2, ig]  # (r1, all f)
sens = {}
for s in (-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03):
    tab = np.array([[np.interp(f / (1 + s), fsel, Gfull[i].real) + 1j * np.interp(f / (1 + s), fsel, Gfull[i].imag) for f in F] for i in range(len(hf.r1))])
    rr = rho_normal(Fixed(tab, hf.r1), hf.r1)[0]
    sens[f"{s:+.2f}"] = {"rho_12": float(rr[j]), "rho_min": float(rr.min()), "f_min": float(F[rr.argmin()]), "band10": [float(F[rr >= 10].min()) if (rr>=10).any() else None]}
out["freq_scaling_sensitivity"] = sens
json.dump(out, open("baseline_gap.json", "w"), indent=1)
print("rho 12 GHz: 0.05 mm %.2f  0.035 mm %.2f" % (r05[j], r35[j]))
print("min over band: 0.05 %.2f @%.1f, 0.035 %.2f @%.1f" % (r05.min(), F[r05.argmin()], r35.min(), F[r35.argmin()]))
print("10 dB up to: 0.05", F[r05 >= 10].max(), "first fail", F[np.argmax(r05 < 10)] , " 0.035 first fail", F[np.argmax(r35 < 10)] if (r35<10).any() else None)
print("subarray |mean Gamma| at 12 GHz", out["subarray_mean_gamma_12GHz_abs"], "total", out["total_abs_12GHz"])
a = np.array(out["layouts_12GHz_mesh005"]); b = np.array(out["layouts_12GHz_mesh0035"])
print("40 layouts rho12: 0.05 %.2f±%.2f [%.2f %.2f]; 0.035 %.2f±%.2f [%.2f %.2f]" % (a.mean(), a.std(), a.min(), a.max(), b.mean(), b.std(), b.min(), b.max()))
for k, v in sens.items(): print(k, v)

import json, glob, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import rc, models, X0, XOPT
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "lines.linewidth": 1.2, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
BLUE, ORANGE, GRAY, GREEN = "#2a6fbb", "#d9731a", "#6b6b6b", "#2e8b57"
OUT = "figures/"
rows = [json.loads(l) for fn in glob.glob("oblique_db_w*.jsonl") for l in open(fn) if l.strip().endswith("}")]
DB = {(r["fam"], r["eps"], r["th"], r["pol"], r["r1"], r["f"]): r["re"] + 1j * r["im"] for r in rows}
hf, lf, M = models()
R1S = np.round(np.arange(1.5, 4.5001, 0.25), 3)
# ---- Fig: MoM vs openEMS at normal incidence (baseline cell, eps 4.4)
fig, ax = plt.subplots(figsize=(3.4, 2.4))
T = hf.table(0.92, 0.80, 3.0, 4.4)
cols = [BLUE, ORANGE, GREEN, GRAY]
for c, f in zip(cols, (7.2, 8.0, 9.0, 11.0)):
    j = int(np.argmin(np.abs(rc.F_BAND - f)))
    ax.plot(hf.r1, np.degrees(np.unwrap(np.angle(T[:, j]))), "-", color=c, label=f"{f:g} GHz")
    g = np.array([DB[("baseline", 4.4, 0.0, "TE", float(r), f)] for r in R1S])
    ph = np.degrees(np.unwrap(np.angle(g)))
    ph += 360 * np.round((np.degrees(np.unwrap(np.angle(T[:, j])))[0] - ph[0]) / 360)
    ax.plot(R1S, ph, "o", ms=3, mfc="none", color=c)
ax.set_xlabel("$R_1$ (mm)"); ax.set_ylabel("Reflection phase (deg)")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=c, lw=1.2) for c in cols] + [Line2D([], [], color="k", lw=1.2), Line2D([], [], color="k", ls="none", marker="o", mfc="none", ms=3)]
ax.legend(h, ["7.2 GHz", "8 GHz", "9 GHz", "11 GHz", "openEMS", "MoM"], ncol=2, fontsize=6.5, loc="lower left")
fig.tight_layout(); fig.savefig(OUT + "mom_vs_openems.pdf"); plt.close(fig)
# ---- Fig: angular ratio, circuit vs MoM, 30 deg (baseline cell, eps 4.4)
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.2), sharey=True)
FSg = sorted({k[5] for k in DB if k[0] == "baseline" and k[1] == 4.4 and k[2] == 30.0})
for ax, pol in zip(axs, ("TE", "TM")):
    for c, r in zip(cols, (2.0, 3.0, 4.0)):
        rm = np.array([DB[("baseline", 4.4, 30.0, pol, r, f)] / DB[("baseline", 4.4, 0.0, "TE", r, f)] for f in FSg])
        ax.plot(FSg, np.degrees(np.angle(rm)), "o", ms=2.5, color=c)
        ff = np.linspace(7, 12, 101)
        rcir = lf.gamma(ff, np.array([r]), 0.92, 0.80, 3.0, 4.4, 30.0, pol) / lf.gamma(ff, np.array([r]), 0.92, 0.80, 3.0, 4.4, 0.0, pol)
        ax.plot(ff, np.degrees(np.angle(rcir[0])), "-", color=c, label=f"$R_1$={r:g} mm")
    ax.set_title(f"{pol}, 30$^\\circ$", fontsize=8); ax.set_xlabel("Frequency (GHz)")
axs[0].set_ylabel(r"arg $\Gamma(30^\circ)/\Gamma(0)$ (deg)"); axs[1].legend(fontsize=6, loc="lower right", handlelength=1.2)
fig.tight_layout(); fig.savefig(OUT + "angular_ratio.pdf"); plt.close(fig)
# ---- Fig: specular reduction, nominal normal incidence and worst case, three cell models
W = json.load(open("worstcase_mom.json")); F = rc.F_BAND
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
for ax, name, c in zip(axs, ("baseline", "optimized"), (BLUE, ORANGE)):
    w = W[name]
    ax.plot(F, w["circuit"]["nominal_curve"], "-", color=c, label="normal, $\\varepsilon_r$=4.4 (openEMS cells)")
    ax.plot(F, w["mom_selfconsistent"]["nominal_normal_curve"], ":", color=c, label="normal, $\\varepsilon_r$=4.4 (MoM cells)")
    ax.plot(F, w["circuit"]["worst_curve"], "-", color=GRAY, lw=0.9, label="worst case, circuit angular ratio")
    ax.plot(F, w["mom_ratio"]["worst_curve"], "--", color="k", lw=0.9, label="worst case, MoM angular ratio")
    ax.plot(F, w["mom_selfconsistent"]["worst_curve"], "-.", color=GREEN, lw=0.9, label="worst case, MoM cells throughout")
    ax.axhline(10, color=GRAY, lw=0.5, ls=(0, (2, 2)))
    ax.set_title(name.capitalize(), fontsize=8); ax.set_xlabel("Frequency (GHz)"); ax.set_xlim(7, 12)
axs[0].set_ylabel("Specular reduction (dB)")
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, ncol=3, fontsize=6.5, loc="lower center")
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(OUT + "worstcase_models.pdf"); plt.close(fig)
# ---- Fig: super-cell vs PO
fig, ax = plt.subplots(figsize=(3.4, 2.3))
mk = {2: "s", 4: "o", 6: "D", 8: "^"}
for fn in sorted(glob.glob("supercell_*_th0_TE*.json")):
    d = json.load(open(fn)); c = BLUE if d["design"] == "baseline" else ORANGE
    for r in d["rows"]:
        ax.plot(r["po_dB"], r["sc_dB"], mk[d["M"]], ms=3.5, mfc="none" if d["design"] == "baseline" else c, color=c)
lim = [-20, 0]; ax.plot(lim, lim, "-", color=GRAY, lw=0.6)
for M_, m_ in mk.items(): ax.plot([], [], m_, color="k", mfc="none", ms=3.5, label=f"{M_}$\\times${M_} super-cell")
ax.plot([], [], "s", color=BLUE, mfc="none", label="baseline"); ax.plot([], [], "s", color=ORANGE, label="optimized")
ax.set_xlabel("PO, mean of cell $\\Gamma$ (dB)"); ax.set_ylabel("Super-cell MoM $|\\Gamma_{00}|$ (dB)")
ax.set_xlim(lim); ax.set_ylim(lim); ax.legend(fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(OUT + "supercell.pdf"); plt.close(fig)
print("figs done")

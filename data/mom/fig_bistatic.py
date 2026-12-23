import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "lines.linewidth": 1.0, "pdf.fonttype": 42})
d = json.load(open("dense_bistatic.json"))["bistatic"]
th = np.array(d["theta_deg"])
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True)
sty = {"PEC": dict(color="0.55", lw=0.8, ls="--"), "baseline": dict(color="#1f5fa8", lw=0.9), "optimized": dict(color="#d0621a", lw=0.9)}
lab = {"PEC": "PEC plate", "baseline": "Baseline", "optimized": "Optimized"}
for ax, f in zip(axs, ("7.0", "9.5", "12.0")):
    for name in ("PEC", "baseline", "optimized"):
        ax.plot(th, d["cuts"][f][f"{name}_phi0"], label=lab[name], **sty[name])
    ax.set_xlim(-90, 90); ax.set_ylim(-60, 3); ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_title(f"{float(f):g} GHz", fontsize=8); ax.set_xlabel(r"$\theta_s$ (deg), $\phi_s=0$")
    ax.grid(alpha=0.25, lw=0.4)
axs[0].set_ylabel("Bistatic level (dB, re PEC peak)")
axs[0].legend(fontsize=6.5, loc="upper left", frameon=False)
fig.tight_layout(pad=0.3)
fig.savefig("figures/bistatic.pdf")
fig.savefig("bistatic.png", dpi=150)

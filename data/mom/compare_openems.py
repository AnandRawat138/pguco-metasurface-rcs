"""Normal incidence: periodic MoM (N = 128) vs openEMS database (0.05 mm), both families, all eps, R1 and f of the MoM grid."""
import json, glob, sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import rc, models, X0, XOPT
hf, lf, M = models()
rows = {}
for fn in glob.glob("oblique_db_w*.jsonl"):
    for l in open(fn):
        if not l.strip().endswith("}"): continue
        r = json.loads(l)
        if r["th"] == 0: rows[(r["fam"], r["eps"], r["r1"], r["f"])] = r["re"] + 1j * r["im"]
out = {}
for fam, x in (("baseline", X0), ("optimized", XOPT)):
    for eps in (4.2, 4.4, 4.6):
        T = hf.table(x[4], x[5], x[6], eps)  # (r1 grid, F_BAND)
        dph, dmg = [], []
        for (fa, e, r1, f), g in rows.items():
            if fa != fam or e != eps: continue
            i = int(np.argmin(np.abs(hf.r1 - r1))); j = int(np.argmin(np.abs(rc.F_BAND - f)))
            go = T[i, j]
            dph.append(np.degrees(np.angle(g / go))); dmg.append(20 * np.log10(abs(g) / abs(go)))
        dph = np.array(dph); dmg = np.array(dmg)
        out[f"{fam}_eps{eps}"] = {"n": len(dph), "phase_mean_deg": float(dph.mean()), "phase_rms_deg": float(np.sqrt((dph ** 2).mean())),
                                  "phase_absmax_deg": float(np.abs(dph).max()), "phase_median_abs_deg": float(np.median(np.abs(dph))),
                                  "mag_mean_dB": float(dmg.mean()), "mag_rms_dB": float(np.sqrt((dmg ** 2).mean()))}
json.dump(out, open("compare_openems.json", "w"), indent=1)
for k, v in out.items(): print(k, {a: round(b, 2) for a, b in v.items()})

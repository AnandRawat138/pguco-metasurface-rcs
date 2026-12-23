"""Recompute the robust worst case with full-wave (periodic MoM) oblique-incidence data, and quantify the error of the
circuit angular correction used in the submitted study.
Per-cell Gamma(theta, pol) = Gamma_openEMS(0) * [Gamma_MoM(theta, pol) / Gamma_MoM(0)], i.e. the submitted model with the
circuit ratio replaced by the full-wave ratio (same mesh in numerator and denominator). Layout, sigma_delta = 10 deg and
all other settings as submitted. Also: MoM-only variant (Gamma_MoM at every angle, layout from openEMS)."""
import json, glob, sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import rc, models, X0, XOPT
rows = [json.loads(l) for fn in glob.glob("oblique_db_w*.jsonl") for l in open(fn) if l.strip().endswith("}")]
R1S = np.round(np.arange(1.5, 4.5001, 0.25), 3); FS = np.array(sorted(set(np.round(np.arange(7.0, 12.0001, 0.4), 3)) | {12.0}))
EPS = (4.2, 4.4, 4.6); TH = (0.0, 10.0, 20.0, 30.0)
DB = {}
for r in rows:
    DB[(r["fam"], r["eps"], r["th"], r["pol"], r["r1"], r["f"])] = r["re"] + 1j * r["im"]
nflag = sum(r["flag"] != 0 for r in rows)
def tab(fam, eps, th, pol):
    """MoM Gamma on (R1S, F_BAND) by linear interpolation in f (0.2 GHz grid -> 0.1 GHz)."""
    p = "TE" if th == 0 else pol
    T = np.array([[DB[(fam, eps, th, p, float(r), float(f))] for f in FS] for r in R1S])
    return np.array([[np.interp(fb, FS, T[i].real) + 1j * np.interp(fb, FS, T[i].imag) for fb in rc.F_BAND] for i in range(len(R1S))])
hf, lf, M = models(seed=1)
out = {"n_solves": len(rows), "n_unconverged": nflag}
# 1. ratio error of the circuit model (phase and magnitude), on the MoM grid, both families
err = {}
for fam, x in (("baseline", X0), ("optimized", XOPT)):
    k2, k3, h = x[4], x[5], x[6]
    for eps in EPS:
        for th in TH[1:]:
            for pol in ("TE", "TM"):
                rm = tab(fam, eps, th, pol) / tab(fam, eps, 0.0, "TE")
                rcir = lf.gamma(rc.F_BAND, R1S, k2, k3, h, eps, th, pol) / lf.gamma(rc.F_BAND, R1S, k2, k3, h, eps, 0.0, pol)
                d = rcir / rm
                err[f"{fam}_eps{eps}_th{th:g}_{pol}"] = {"phase_rms_deg": float(np.sqrt(np.mean(np.degrees(np.angle(d)) ** 2))),
                                                       "phase_max_deg": float(np.max(np.abs(np.degrees(np.angle(d))))),
                                                       "mag_rms_dB": float(np.sqrt(np.mean((20 * np.log10(np.abs(d))) ** 2))),
                                                       "mag_max_dB": float(np.max(np.abs(20 * np.log10(np.abs(d)))))}
out["ratio_error_circuit_vs_mom"] = err
# 2. rho with each angular model
def rho_all(x, mode):
    x = np.asarray(x, float); fam = "baseline" if np.allclose(x, X0) else "optimized"
    R1 = M.layout(x); r1c = R1.ravel(); N = r1c.size
    wh = rc._weights(M.r1_grid, r1c); wm = rc._weights(R1S, r1c)
    res = np.empty((3, 4, 2, len(rc.F_BAND)))
    for ie, eps in enumerate(EPS):
        G0 = rc._apply(M.cells.table(x[4], x[5], x[6], eps), wh)
        T0 = tab(fam, eps, 0.0, "TE")
        for it, th in enumerate(TH):
            for ip, pol in enumerate(("TE", "TM")):
                if mode == "circuit":
                    G = G0 if th == 0 else G0 * rc._apply(lf.ratio(lf.r1, x[4], x[5], x[6], eps, th, pol), rc._weights(lf.r1, r1c))
                elif mode == "mom_ratio":
                    G = G0 if th == 0 else G0 * rc._apply(tab(fam, eps, th, pol) / T0, wm)
                else:  # mom_only
                    G = rc._apply(tab(fam, eps, th, pol), wm)
                coh = np.abs(G.sum(0)) ** 2; inc = (np.abs(G) ** 2).sum(0); s2 = rc.SIGMA_DELTA ** 2
                res[ie, it, ip] = -10 * np.log10((np.exp(-s2) * coh + (1 - np.exp(-s2)) * inc) / N ** 2)
    return res
for name, x in (("baseline", X0), ("optimized", XOPT)):
    out[name] = {}
    for mode in ("circuit", "mom_ratio", "mom_only"):
        r = rho_all(x, mode)
        i = np.unravel_index(r.argmin(), r.shape)
        out[name][mode] = {"rho_wc": float(r.min()), "worst": [EPS[i[0]], TH[i[1]], ("TE", "TM")[i[2]], float(rc.F_BAND[i[3]])],
                           "min_normal_nominal": float(r[1, 0, 0].min()),
                           "min_over_eps_by_angle_pol": {f"{TH[it]:g}_{p}": float(r[:, it, ip].min()) for it in range(4) for ip, p in enumerate(("TE", "TM"))},
                           "frac_band_10dB_worst": float((r.min(axis=(0, 1, 2)) >= 10).mean()), "worst_curve": r.min(axis=(0, 1, 2)).tolist(), "nominal_curve": r[1, 0, 0].tolist()}
json.dump(out, open("worstcase_mom.json", "w"), indent=1)
print("solves", len(rows), "unconverged", nflag)
for k, v in err.items():
    if "eps4.4" in k: print(k, {a: round(b, 2) for a, b in v.items()})
for name in ("baseline", "optimized"):
    for mode, v in out[name].items(): print(name, mode, round(v["rho_wc"], 2), v["worst"], "normal", round(v["min_normal_nominal"], 2), "band>=10 wc", round(v["frac_band_10dB_worst"], 2))

# 3. self-consistent MoM variant: layout synthesized from the MoM normal-incidence phase curves (Eq. 11), MoM cells at all angles
class MoMCells:
    def __init__(self, fam): self.fam = fam
    def table(self, k2, k3, h, eps): return tab(self.fam, eps, 0.0, "TE")
for name, x in (("baseline", X0), ("optimized", XOPT)):
    Mm = rc.ArrayModel(MoMCells(name), lf, seed=1, r1_grid=R1S)
    R1 = Mm.layout(x); r1c = R1.ravel(); N = r1c.size; wm = rc._weights(R1S, r1c)
    res = np.empty((3, 4, 2, len(rc.F_BAND)))
    for ie, eps in enumerate(EPS):
        for it, th in enumerate(TH):
            for ip, pol in enumerate(("TE", "TM")):
                G = rc._apply(tab(name, eps, th, pol), wm)
                coh = np.abs(G.sum(0)) ** 2; inc = (np.abs(G) ** 2).sum(0); s2 = rc.SIGMA_DELTA ** 2
                res[ie, it, ip] = -10 * np.log10((np.exp(-s2) * coh + (1 - np.exp(-s2)) * inc) / N ** 2)
    i = np.unravel_index(res.argmin(), res.shape)
    out[name]["mom_selfconsistent"] = {"rho_wc": float(res.min()), "worst": [EPS[i[0]], TH[i[1]], ("TE", "TM")[i[2]], float(rc.F_BAND[i[3]])],
                                       "min_normal_nominal": float(res[1, 0, 0].min()), "frac_band_10dB_worst": float((res.min(axis=(0, 1, 2)) >= 10).mean()),
                                       "nominal_normal_curve": res[1, 0, 0].tolist(), "worst_curve": res.min(axis=(0, 1, 2)).tolist()}
    print(name, "mom_selfconsistent", round(res.min(), 2), out[name]["mom_selfconsistent"]["worst"], "normal", round(res[1, 0, 0].min(), 2),
          "band>=10 wc", round(out[name]["mom_selfconsistent"]["frac_band_10dB_worst"], 2))
# frequency-interpolation check: 0.4 GHz grid vs the 0.2 GHz points computed in 7.0-9.2 GHz
chk = []
for (fam, eps, th, pol, r1, f), g in DB.items():
    if th == 0 or not (7.0 < f < 9.2) or round(f / 0.4 - 17.5, 6) % 1 == 0: continue
    lo, hi = round(f - 0.2, 3), round(f + 0.2, 3)
    if (fam, eps, th, pol, r1, lo) in DB and (fam, eps, th, pol, r1, hi) in DB and (fam, eps, 0.0, "TE", r1, f) in DB:
        rt = g / DB[(fam, eps, 0.0, "TE", r1, f)]
        ri = 0.5 * (DB[(fam, eps, th, pol, r1, lo)] / DB[(fam, eps, 0.0, "TE", r1, lo)] + DB[(fam, eps, th, pol, r1, hi)] / DB[(fam, eps, 0.0, "TE", r1, hi)])
        chk.append(abs(np.degrees(np.angle(ri / rt))))
out["ratio_freq_interp_err_deg"] = {"n": len(chk), "rms": float(np.sqrt(np.mean(np.square(chk)))) if chk else None, "max": float(max(chk)) if chk else None}
print("interp check", out["ratio_freq_interp_err_deg"])
json.dump(out, open("worstcase_mom.json", "w"), indent=1)

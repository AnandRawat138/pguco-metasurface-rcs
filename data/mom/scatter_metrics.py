"""R7.1, R7.3, R4.6: specular vs monostatic backscatter at oblique incidence, hemisphere peak bistatic level,
layout dependence. Physical optics with the submitted cell model; no phase-error term (sigma_delta = 0) so that the
values are deterministic field sums. Incidence in the x-z plane (phi_i = 0)."""
import json, sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import rc, models, cell_gammas, X0, XOPT, C0

n = rc.N_SIDE; P = rc.PERIOD * 1e-3
xs = (np.arange(n) - (n - 1) / 2) * P
FREQ = rc.F_BAND
# direction grid on the upper hemisphere (u = sin th cos ph, v = sin th sin ph)
U = np.linspace(-1, 1, 201)
UU, VV = np.meshgrid(U, U, indexing="ij")
IN = UU ** 2 + VV ** 2 <= 1.0
COS = np.sqrt(np.clip(1 - UU ** 2 - VV ** 2, 0, 1))

def af_grid(Gc, k, ui):
    """|AF|^2 on the (u,v) grid; Gc (n,n) cell Gammas indexed [ix, iy]; phase k*x*(u + ui) + k*y*v (Eq. 4)."""
    Ex = np.exp(1j * k * np.outer(U + ui, xs))   # (nu, n)
    Ey = np.exp(1j * k * np.outer(U, xs))        # (nv, n)
    return np.abs(Ex @ Gc @ Ey.T) ** 2

def element(k, ui):
    return (np.sinc(k * (UU + ui) * P / (2 * np.pi)) * np.sinc(k * VV * P / (2 * np.pi))) ** 2

def metrics(M, x, eps, th, pol, R1=None, shuffle=None):
    G, R1 = cell_gammas(M, x, eps, th, pol, R1)
    N = G.shape[0]
    if shuffle is not None:
        G = G[shuffle]
    ui = np.sin(np.radians(th))
    out = {k: [] for k in ("spec_red_dB", "mono_rel_plate_spec_dB", "mono_rel_plate_mono_dB", "peak_rel_plate_spec_dB",
                           "peak_dir_deg", "refl_power_frac")}
    for j, f in enumerate(FREQ):
        k = 2 * np.pi * f * 1e9 / C0
        g = G[:, j]
        out["spec_red_dB"].append(float(-20 * np.log10(abs(g.sum()) / N)))
        # monostatic: r_s = -k_i -> tangential phase 2 k x sin(th)
        mono = abs(np.sum(g.reshape(n, n) * np.exp(1j * 2 * k * ui * xs)[:, None])) ** 2
        plate_mono = abs(np.sum(-np.ones((n, n)) * np.exp(1j * 2 * k * ui * xs)[:, None])) ** 2
        out["mono_rel_plate_spec_dB"].append(float(10 * np.log10(mono / N ** 2)))
        out["mono_rel_plate_mono_dB"].append(float(10 * np.log10(mono / max(plate_mono, 1e-300))))
        A = af_grid(g.reshape(n, n), k, ui) * element(k, ui) * (COS ** 2) / max(np.cos(np.radians(th)) ** 2, 1e-12)
        A = np.where(IN, A, 0)
        i = np.unravel_index(np.argmax(A), A.shape)
        out["peak_rel_plate_spec_dB"].append(float(10 * np.log10(A[i] / N ** 2)))
        u, v = UU[i], VV[i]
        out["peak_dir_deg"].append([float(np.degrees(np.arcsin(min(1, np.hypot(u, v))))), float(np.degrees(np.arctan2(v, u)))])
        out["refl_power_frac"].append(float(np.mean(np.abs(g) ** 2)))
    return out

if __name__ == "__main__":
    hf, lf, M = models(seed=1)
    R = {"f_GHz": FREQ.tolist(), "note": __doc__}
    for name, x in (("baseline", X0), ("optimized", XOPT)):
        R[name] = {}
        for eps in (4.2, 4.4, 4.6):
            for th in (0.0, 10.0, 20.0, 30.0):
                for pol in (("TE",) if th == 0 else ("TE", "TM")):
                    R[name][f"eps{eps}_th{th:g}_{pol}"] = metrics(M, x, eps, th, pol)
        print(name, "done", flush=True)
    # layout dependence: (a) 40 seeds, (b) 20 random permutations of the seed-1 cell set (Eq. 5 invariant)
    L = {}
    rng = np.random.default_rng(123)
    for name, x in (("baseline", X0), ("optimized", XOPT)):
        L[name] = {"seeds": [], "perm": []}
        for s in range(1, 41):
            Ms = rc.ArrayModel(hf, lf, seed=s)
            m = metrics(Ms, x, 4.4, 0.0, "TE")
            m30 = metrics(Ms, x, 4.4, 30.0, "TE")
            L[name]["seeds"].append({"seed": s, "spec_min": min(m["spec_red_dB"]), "peak_max": max(m["peak_rel_plate_spec_dB"]),
                                     "peak30_max": max(m30["peak_rel_plate_spec_dB"]), "mono30_max": max(m30["mono_rel_plate_spec_dB"])})
        R1 = M.layout(x)
        for p in range(20):
            perm = rng.permutation(n * n)
            m = metrics(M, x, 4.4, 0.0, "TE", R1=R1, shuffle=perm)
            m30 = metrics(M, x, 4.4, 30.0, "TE", R1=R1, shuffle=perm)
            L[name]["perm"].append({"spec_min": min(m["spec_red_dB"]), "peak_max": max(m["peak_rel_plate_spec_dB"]),
                                    "peak30_max": max(m30["peak_rel_plate_spec_dB"]), "mono30_max": max(m30["mono_rel_plate_spec_dB"])})
        print(name, "layouts done", flush=True)
    R["layouts"] = L
    json.dump(R, open("scatter_metrics.json", "w"))

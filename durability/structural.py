"""Flight-durability check of the 300 x 300 mm metasurface board, bare and with a composite build-up.

All of it is analysis by standard closed-form/semi-analytic methods with typical datasheet properties
(MATERIALS below). It is a sizing study, not a qualification: the properties must be replaced by the supplier's
values and the result confirmed by test (coupon, panel pressure, thermal cycling, rain erosion, acoustic).

Methods
- Classical laminate theory (CLT), all layers in-plane isotropic (woven fabrics, FR4, metals, core).
- Edge-supported square panel under uniform pressure: Navier series, simply supported edges (conservative
  for fastened edges), with transverse-shear deflection of a sandwich (first-order shear theory).
- The bare board deflects many times its thickness, so it is also solved with von Karman large-deflection
  plate theory (Ritz, immovable edges).
- Supersonic panel flutter: linear piston theory, critical lambda = 2 q a^3 / (beta D).
- Acoustic fatigue: Miles' single-mode equation, the pressure fully correlated over the panel (conservative).
- Thermal: CLT thermal resultants from the stress-free (bond cure) temperature.
- Board bonded directly to the aircraft skin: skin strain compatibility and Volkersen shear lag at the bond edge.
Usage: python structural.py   ->  structural.json and a printed summary"""
import json, math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- materials (typical values; SI)
# E, nu, Xt, Xc (strength), CTE, rho, fatigue endurance (10^8 cycles, fully reversed), yield (metals)
MATERIALS = {
    "FR4":      dict(E=22e9,  nu=0.13, Xt=300e6, Xc=350e6, cte=14e-6, rho=1850, fat=75e6,  Tg=135),
    "Cu":       dict(E=117e9, nu=0.34, Xt=250e6, Xc=250e6, cte=17e-6, rho=8960, fat=60e6,  yld=150e6),
    "quartz_CE": dict(E=20e9, nu=0.12, Xt=400e6, Xc=350e6, cte=8e-6,  rho=1750, fat=100e6, Tg=230),
    "eglass_EP": dict(E=22e9, nu=0.13, Xt=350e6, Xc=350e6, cte=13e-6, rho=1900, fat=85e6,  Tg=180),
    "PU_coat":  dict(E=0.05e9, nu=0.45, Xt=30e6, Xc=30e6,  cte=150e-6, rho=1200, fat=10e6),
    "adhesive": dict(E=2.5e9, nu=0.38, Xt=40e6, Xc=80e6,  cte=55e-6, rho=1200, fat=10e6, tau=30e6, G=0.9e9),
    "CFRP_QI":  dict(E=45e9,  nu=0.30, Xt=500e6, Xc=450e6, cte=2.5e-6, rho=1550, fat=200e6, Tg=180),
    "nomex48":  dict(E=1e6,   nu=0.30, Xt=1e9,  Xc=1e9,   cte=35e-6, rho=48,  fat=1e9,
                     GL=40e6, GW=25e6, tauL=1.2e6, tauW=0.7e6, Ez=140e6, flatwise=2.0e6),
    "Al2024":   dict(E=72e9,  nu=0.33, Xt=440e6, Xc=440e6, cte=23e-6, rho=2780, fat=140e6, yld=325e6),
}
KD = 0.80        # hot/wet and scatter knockdown on non-metal strengths
FOS = 1.5        # ultimate factor
T_FREE = 177.0   # stress-free temperature, deg C (177 C-cure epoxy film adhesive; 120 C-cure fails the hot case)

# ---------------------------------------------------------------- flight environment
def isa(h):
    T = 288.15 - 0.0065 * min(h, 11000) ; p = 101325 * (T / 288.15) ** 5.2559
    if h > 11000:
        p *= math.exp(-9.80665 * (h - 11000) / (287.05 * 216.65)); T = 216.65
    return T, p / (287.05 * T)

def flight_point(M, h, dT=0.0):
    T, rho = isa(h); T += dT; a = math.sqrt(1.4 * 287.05 * T); V = M * a
    return dict(M=M, h=h, V=V, q=0.5 * rho * V * V, T_rec_C=T * (1 + 0.89 * 0.2 * M * M) - 273.15)

ENVELOPE = {  # a high-subsonic / supersonic combat-aircraft envelope
    "M0.9_SL_hotday": flight_point(0.9, 0, dT=25.0),
    "M1.0_SL":        flight_point(1.0, 0),
    "M1.2_5km":       flight_point(1.2, 5000),
    "M1.6_11km":      flight_point(1.6, 11000),
    "M2.0_11km":      flight_point(2.0, 11000),
}
Q_DESIGN = max(p["q"] for p in ENVELOPE.values())      # limit dynamic pressure
CP_MAX = 1.0                                             # |Cp| on a flat fuselage panel, conservative
P_LIMIT = CP_MAX * Q_DESIGN
N_LOAD = 9.0                                             # manoeuvre load factor on the panel's own mass
SPL_DB = 160.0                                           # acoustic overall level, flat 20-2000 Hz
SPL_BAND = (20.0, 2000.0)
ZETA = 0.02                                              # modal damping
SKIN_STRAIN_LIMIT, SKIN_STRAIN_ULT = 3000e-6, 4500e-6    # airframe skin design strains
T_COLD, T_HOT_SOAK = -55.0, 85.0
LAMBDA_CR = 343.0       # piston-theory critical lambda, 2-D simply supported panel (lowest, conservative)
FLUTTER_Q_MARGIN = 1.15 ** 2                             # 15 % speed margin
W_LIMIT = 1.0e-3        # max panel deflection at limit pressure (aerodynamic smoothness)
SPAN = 0.30             # panel span = board size, edge supported

PROFILE = __import__("os").environ.get("PROFILE", "combat")
if PROFILE == "transport":
    # Commercial transport (CS-25 / FAR 25 type): VD 390 KEAS below the VD/MD crossover, MD 0.89, cruise M0.85.
    def eas_point(keas, h):
        T, rho = isa(h); a = math.sqrt(1.4 * 287.05 * T); V = keas * 0.514444 * math.sqrt(1.225 / rho)
        return dict(M=V / a, h=h, V=V, q=0.5 * 1.225 * (keas * 0.514444) ** 2, T_rec_C=T * (1 + 0.89 * 0.2 * (V / a) ** 2) - 273.15)
    ENVELOPE = {
        "VD_390KEAS_6km": eas_point(390, 6000),
        "MD_0.89_11km": flight_point(0.89, 11000),
        "cruise_M0.85_11km": flight_point(0.85, 11000),
        "VD_390KEAS_SL_hotday": dict(eas_point(390, 0), T_rec_C=eas_point(390, 0)["T_rec_C"] + 25.0),
    }
    Q_DESIGN = max(p["q"] for p in ENVELOPE.values())
    P_LIMIT = CP_MAX * Q_DESIGN          # the panel is an external fairing: cabin pressure does not act on it
    N_LOAD = 2.5                         # CS 25.337 positive manoeuvre limit load factor
    SPL_DB = 150.0                       # fuselage near the engine plane
    T_COLD, T_HOT_SOAK = -55.0, 85.0     # cold soak at altitude, hot-day ground soak


# ---------------------------------------------------------------- laminate
def Qiso(E, nu):
    c = E / (1 - nu * nu)
    return c * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])

class Laminate:
    def __init__(self, layers):
        """layers: list of (name, material, thickness m, fill) from the outer (air) side inward; fill scales the
        stiffness of a partly metallised layer (the copper pattern)."""
        self.layers = layers
        t = np.array([l[2] for l in layers]); self.t = t.sum()
        z = np.concatenate([[0], np.cumsum(t)]) - t.sum() / 2      # z down from mid-plane, outer face at -t/2
        self.z = z
        A = np.zeros((3, 3)); B = np.zeros((3, 3)); D = np.zeros((3, 3))
        NT = np.zeros(3); MT = np.zeros(3)
        for (nm, mat, th, fill), z0, z1 in zip(layers, z[:-1], z[1:]):
            m = MATERIALS[mat]; Q = Qiso(m["E"], m["nu"]) * fill
            A += Q * (z1 - z0); B += Q * (z1 ** 2 - z0 ** 2) / 2; D += Q * (z1 ** 3 - z0 ** 3) / 3
            th_v = Q @ np.array([m["cte"], m["cte"], 0])
            NT += th_v * (z1 - z0); MT += th_v * (z1 ** 2 - z0 ** 2) / 2
        self.A, self.B, self.D, self.NT, self.MT = A, B, D, NT, MT
        self.ABD = np.block([[A, B], [B, D]]); self.abd = np.linalg.inv(self.ABD)
        self.Dstar = D - B @ np.linalg.solve(A, B)
        self.mass = sum(MATERIALS[l[1]]["rho"] * l[2] * (l[3] if l[1] == "Cu" else 1) for l in layers)

    def strains(self, N, M):
        e = self.abd @ np.concatenate([N, M]); return e[:3], e[3:]

    def layer_stresses(self, eps0, kap, dT):
        out = []
        for (nm, mat, th, fill), z0, z1 in zip(self.layers, self.z[:-1], self.z[1:]):
            m = MATERIALS[mat]; Q = Qiso(m["E"], m["nu"])
            for zz in (z0, z1):
                eps = eps0 + zz * kap - m["cte"] * dT * np.array([1, 1, 0])
                out.append((nm, mat, zz, Q @ eps, eps0 + zz * kap))
        return out


def principal(s):
    c = (s[0] + s[1]) / 2; r = math.hypot((s[0] - s[1]) / 2, s[2]); return c + r, c - r


# ---------------------------------------------------------------- plate solutions
def navier(lam, q, a, b, S=None, terms=39):
    """SS rectangular plate, isotropic-type D* (all layers in-plane isotropic), uniform pressure q.
    Returns centre deflection (bending + shear), centre moments, max edge shear force."""
    Dm = lam.Dstar; D = Dm[0, 0]; nu = Dm[0, 1] / Dm[0, 0]
    w = Mx = My = Qx = 0.0
    for m in range(1, terms + 1, 2):
        for n in range(1, terms + 1, 2):
            qmn = 16 * q / (math.pi ** 2 * m * n)
            am, bn = m * math.pi / a, n * math.pi / b; al2 = am ** 2 + bn ** 2
            s = math.sin(m * math.pi / 2) * math.sin(n * math.pi / 2)
            wmn = qmn / (D * al2 ** 2) + (qmn / (S * al2) if S else 0.0)
            w += wmn * s
            Mx += qmn / al2 ** 2 * (am ** 2 + nu * bn ** 2) * s
            My += qmn / al2 ** 2 * (bn ** 2 + nu * am ** 2) * s
            Qx += qmn / al2 * am * math.sin(n * math.pi / 2)      # at x = 0, y = b/2
    return dict(w=w, Mx=Mx, My=My, Qx=abs(Qx), D=D, nu=nu)


def vonkarman_square(lam, q, a):
    """Large deflection, SS square plate, immovable edges, equivalent single layer (A*, D*), Ritz energy method.
    w: odd (m, n) sine terms up to 3; u, v: sin(2 i pi x/a) sin(j pi y/a) terms."""
    Dm = lam.Dstar; Am = lam.A
    g, wg = np.polynomial.legendre.leggauss(28)
    x = (g + 1) * a / 2; W8 = np.outer(wg, wg) * (a / 2) ** 2
    X, Y = np.meshgrid(x, x, indexing="ij")
    wmodes = [(1, 1), (1, 3), (3, 1), (3, 3)]
    umodes = [(i, j) for i in (1, 2, 3) for j in (1, 3, 5)]
    S, C = np.sin, np.cos; p = math.pi / a
    def fields(c):
        nw, nu_ = len(wmodes), len(umodes)
        cw, cu, cv = c[:nw], c[nw:nw + nu_], c[nw + nu_:]
        wx = wy = wxx = wyy = wxy = w = 0
        for k, (m, n) in enumerate(wmodes):
            w = w + cw[k] * S(m * p * X) * S(n * p * Y)
            wx = wx + cw[k] * m * p * C(m * p * X) * S(n * p * Y)
            wy = wy + cw[k] * n * p * S(m * p * X) * C(n * p * Y)
            wxx = wxx - cw[k] * (m * p) ** 2 * S(m * p * X) * S(n * p * Y)
            wyy = wyy - cw[k] * (n * p) ** 2 * S(m * p * X) * S(n * p * Y)
            wxy = wxy + cw[k] * m * n * p * p * C(m * p * X) * C(n * p * Y)
        ux = uy = vx = vy = 0
        for k, (i, j) in enumerate(umodes):
            ux = ux + cu[k] * 2 * i * p * C(2 * i * p * X) * S(j * p * Y)
            uy = uy + cu[k] * j * p * S(2 * i * p * X) * C(j * p * Y)
            vy = vy + cv[k] * 2 * i * p * S(j * p * X) * C(2 * i * p * Y)
            vx = vx + cv[k] * j * p * C(j * p * X) * S(2 * i * p * Y)
        em = np.stack([ux + wx ** 2 / 2, vy + wy ** 2 / 2, uy + vx + wx * wy])
        kap = np.stack([-wxx, -wyy, -2 * wxy])
        return w, em, kap
    def energy(c):
        w, em, kap = fields(c)
        Um = 0.5 * np.einsum("i...,ij,j...->...", em, Am, em)
        Ub = 0.5 * np.einsum("i...,ij,j...->...", kap, Dm, kap)
        return float(np.sum((Um + Ub - q * w) * W8))
    n0 = len(wmodes) + 2 * len(umodes)
    c0 = np.zeros(n0); c0[0] = 16 * q / (math.pi ** 6 * Dm[0, 0] * 4 / a ** 4)
    sc = np.ones(n0); sc[:len(wmodes)] = max(abs(c0[0]), 1e-6); sc[len(wmodes):] = max(abs(c0[0]), 1e-6) ** 2 / a
    r = minimize(lambda y: energy(y * sc), c0 / sc, method="BFGS", options=dict(maxiter=4000, gtol=1e-10))
    c = r.x * sc
    w, em, kap = fields(c)
    # maximum principal stress in every layer over the quadrature grid
    worst = {}
    for (nm, mat, th, fill), z0, z1 in zip(lam.layers, lam.z[:-1], lam.z[1:]):
        m = MATERIALS[mat]; Q = Qiso(m["E"], m["nu"])
        for zz in (z0, z1):
            eps = em + zz * kap
            s = np.einsum("ij,j...->i...", Q, eps)
            cc = (s[0] + s[1]) / 2; rr = np.hypot((s[0] - s[1]) / 2, s[2])
            worst[nm] = max(worst.get(nm, (0, 0)), (float((cc + rr).max()), float(-(cc - rr).min())), key=lambda t: max(t))
    wc = float(sum(c[k] * math.sin(m * math.pi / 2) * math.sin(n * math.pi / 2) for k, (m, n) in enumerate(wmodes)))
    return dict(w_centre=wc, layer_max_tension_compression=worst, converged=bool(r.success) or r.nit > 50)


def natural_freq(lam, a, b, S=None):
    D = lam.Dstar[0, 0]; al2 = (math.pi / a) ** 2 + (math.pi / b) ** 2
    wb2 = D * al2 ** 2 / lam.mass; ws2 = S * al2 / lam.mass if S else math.inf
    return math.sqrt(1 / (1 / wb2 + 1 / ws2)) / (2 * math.pi)


def sandwich_S(lam, core_name="core"):
    """Transverse shear stiffness G_c d^2 / c of the sandwich, d between the membrane centroids of the two faces."""
    names = [l[0] for l in lam.layers]; i = names.index(core_name)
    zc0, zc1 = lam.z[i], lam.z[i + 1]
    def centroid(rng):
        num = den = 0
        for k in rng:
            m = MATERIALS[lam.layers[k][1]]; E = m["E"] * lam.layers[k][3] * lam.layers[k][2]
            num += E * (lam.z[k] + lam.z[k + 1]) / 2; den += E
        return num / den
    d = centroid(range(i + 1, len(names))) - centroid(range(0, i)); c = zc1 - zc0
    Gc = MATERIALS[lam.layers[i][1]]["GW"]
    return Gc * d * d / c, d, c


# ---------------------------------------------------------------- build-ups
FR4_T = float(__import__("os").environ.get("FR4_MM", "3.0")) * 1e-3   # FR4 of the covered board (env FR4_MM)
CU_FILL = 0.35   # area fraction of copper in the ring/disc pattern (stiffness smeared)

def bare_board():
    return Laminate([("Cu_pattern", "Cu", 35e-6, CU_FILL), ("FR4", "FR4", 3.0e-3, 1.0), ("Cu_ground", "Cu", 35e-6, 1.0)])

def covered_board(cover="quartz_CE", t_cover=0.5e-3, t_pu=0.25e-3, core=10e-3, t_cfrp=0.5e-3, backing="CFRP_QI"):
    L = [("PU_coat", "PU_coat", t_pu, 1.0), ("cover", cover, t_cover, 1.0), ("adh_cover", "adhesive", 0.1e-3, 1.0),
         ("Cu_pattern", "Cu", 35e-6, CU_FILL), ("FR4", "FR4", FR4_T, 1.0), ("Cu_ground", "Cu", 35e-6, 1.0),
         ("adh_back", "adhesive", 0.1e-3, 1.0)]
    if core:
        L += [("face_in", backing, t_cfrp, 1.0), ("adh_core1", "adhesive", 0.1e-3, 1.0), ("core", "nomex48", core, 1.0),
              ("adh_core2", "adhesive", 0.1e-3, 1.0), ("face_out", backing, t_cfrp, 1.0)]
    else:
        L += [("backing", backing, t_cfrp, 1.0)]
    return Laminate(L)


# ---------------------------------------------------------------- checks
def panel_checks(lam, sandwich=True):
    a = b = SPAN
    S, d, c = sandwich_S(lam) if sandwich else (None, None, None)
    p_inertia = lam.mass * 9.81 * N_LOAD
    p_lim = P_LIMIT + p_inertia; p_ult = FOS * p_lim
    res = {"areal_mass_kg_m2": lam.mass, "thickness_mm": lam.t * 1e3, "p_limit_kPa": p_lim / 1e3, "p_ult_kPa": p_ult / 1e3}
    lin_lim = navier(lam, p_lim, a, b, S); lin_ult = navier(lam, p_ult, a, b, S)
    res["w_limit_linear_mm"] = lin_lim["w"] * 1e3
    res["w_over_t"] = lin_lim["w"] / lam.t
    checks = []
    def add(name, applied, allow, note=""):
        ms = allow / applied - 1 if applied > 0 else math.inf
        checks.append(dict(check=name, applied=applied, allowable=allow, MS=ms, ok=ms >= 0, note=note))
    large = lin_lim["w"] / lam.t > 0.3
    if large:   # membrane action: von Karman solution replaces the linear one
        vk_lim = vonkarman_square(lam, p_lim, a); vk_ult = vonkarman_square(lam, p_ult, a)
        res["w_limit_vonkarman_mm"] = vk_lim["w_centre"] * 1e3; res["w_ult_vonkarman_mm"] = vk_ult["w_centre"] * 1e3
        add("deflection at limit pressure [mm]", vk_lim["w_centre"] * 1e3, W_LIMIT * 1e3, "von Karman, immovable edges")
        for nm, (tmax, cmax) in vk_ult["layer_max_tension_compression"].items():
            mat = MATERIALS[[l[1] for l in lam.layers if l[0] == nm][0]]
            if nm.startswith("Cu"):
                continue
            add(f"{nm} tension, ultimate pressure [MPa]", tmax / 1e6, KD * mat["Xt"] / 1e6, "von Karman")
            add(f"{nm} compression, ultimate pressure [MPa]", cmax / 1e6, KD * mat["Xc"] / 1e6, "von Karman")
        for nm, (tmax, cmax) in vk_lim["layer_max_tension_compression"].items():
            if nm.startswith("Cu"):
                add(f"{nm} no yield at limit pressure [MPa]", max(tmax, cmax) / 1e6, MATERIALS["Cu"]["yld"] / 1e6, "von Karman")
    else:
        add("deflection at limit pressure [mm]", lin_lim["w"] * 1e3, W_LIMIT * 1e3, "incl. core shear")
    # combined pressure (both signs) + thermal (cold, hot soak), linear stresses at the panel centre
    worst = {}; cu_states = {}
    for lvl, nav in (("ult", lin_ult), ("lim", lin_lim), ("mech", lin_lim)):
        for sgn in (+1, -1):
            for Tc in ((T_FREE,) if lvl == "mech" else (T_COLD, T_HOT_SOAK)):
                dT = Tc - T_FREE
                M = sgn * np.array([nav["Mx"], nav["My"], 0.0])
                e0, k = lam.strains(lam.NT * dT, lam.MT * dT + M)
                for j, (nm, mat, zz, s, _) in enumerate(lam.layer_stresses(e0, k, dT)):
                    s1, s2 = principal(s)
                    key = (lvl, nm)
                    old = worst.get(key, (0.0, 0.0, mat))
                    worst[key] = (max(old[0], s1), max(old[1], -s2), mat)
                    if mat == "Cu" and lvl == "lim":
                        cu_states.setdefault((nm, j), []).append(s)
    def vm(s):
        return math.sqrt(s[0] ** 2 - s[0] * s[1] + s[1] ** 2 + 3 * s[2] ** 2)
    if not large:
        for (lvl, nm), (tmax, cmax, mat) in worst.items():
            m = MATERIALS[mat]
            # bondlines are checked in shear and flatwise tension; the elastomeric coating and the core not in-plane
            if nm == "core" or mat in ("adhesive", "PU_coat"):
                continue
            if mat == "Cu":
                if lvl == "mech":
                    add(f"{nm} no yield, limit pressure alone [MPa]", max(tmax, cmax) / 1e6, m["yld"] / 1e6)
            elif lvl == "ult":
                add(f"{nm} tension, ultimate + thermal [MPa]", tmax / 1e6, KD * m["Xt"] / 1e6)
                add(f"{nm} compression, ultimate + thermal [MPa]", cmax / 1e6, KD * m["Xc"] / 1e6)
        # copper: elastic shakedown over the whole cycle (cold/hot x suction/overpressure at limit): range < 2 yield
        rng = {}
        for (nm, j), ss in cu_states.items():
            rng[nm] = max(rng.get(nm, 0.0), max(vm(s_a - s_b) for s_a in ss for s_b in ss))
        for nm, r in rng.items():
            add(f"{nm} shakedown, limit pressure + thermal cycle range [MPa]", r / 1e6, 2 * MATERIALS["Cu"]["yld"] / 1e6,
                "first-cycle yield allowed, then elastic")
    if sandwich:
        core = MATERIALS["nomex48"]
        add("core shear at edge, ultimate [MPa]", lin_ult["Qx"] / d / 1e6, KD * core["tauW"] / 1e6, "ribbon-W (weak) direction")
        add("core flatwise tension (suction), ultimate [MPa]", p_ult / 1e6, KD * core["flatwise"] / 1e6)
        Ef = MATERIALS[[l[1] for l in lam.layers if l[0] == "face_in"][0]]["E"]
        wr = 0.5 * (Ef * core["Ez"] * core["GW"]) ** (1 / 3)
        cmp_face = max(worst[("ult", "face_in")][1], worst[("ult", "face_out")][1])
        add("inner/outer CFRP face wrinkling, ultimate [MPa]", cmp_face / 1e6, KD * wr / 1e6, "0.5 (Ef Ec Gc)^(1/3)")
        add("FR4 (upper face) wrinkling, ultimate [MPa]", worst[("ult", "FR4")][1] / 1e6,
            KD * 0.5 * (MATERIALS["FR4"]["E"] * core["Ez"] * core["GW"]) ** (1 / 3) / 1e6)
    # supersonic panel flutter
    D = lam.Dstar[0, 0]
    for nmp, fp in ENVELOPE.items():
        if fp["M"] >= 1.2:
            beta = math.sqrt(fp["M"] ** 2 - 1)
            lam_fl = 2 * fp["q"] * FLUTTER_Q_MARGIN * a ** 3 / (beta * D)
            add(f"panel flutter {nmp} (lambda, 15% speed margin)", lam_fl, LAMBDA_CR, "piston theory, bending D only")
    # acoustic fatigue (Miles)
    f1 = natural_freq(lam, a, b, S); res["f1_Hz"] = f1
    prms = 20e-6 * 10 ** (SPL_DB / 20); G = prms ** 2 / (SPL_BAND[1] - SPL_BAND[0])
    amp = math.sqrt(math.pi / (4 * ZETA) * f1 * G)   # rms equivalent static pressure
    res["acoustic_equiv_rms_pressure_kPa"] = amp / 1e3
    if large:
        vk = vonkarman_square(lam, 3 * amp, a)
        for nm, (tmax, cmax) in vk["layer_max_tension_compression"].items():
            mat = MATERIALS[[l[1] for l in lam.layers if l[0] == nm][0]]
            add(f"{nm} acoustic fatigue, 3-sigma [MPa]", max(tmax, cmax) / 1e6, mat["fat"] / 1e6, "Miles, von Karman")
    else:
        nav = navier(lam, 3 * amp, a, b, S)
        e0, k = lam.strains(np.zeros(3), np.array([nav["Mx"], nav["My"], 0.0]))
        acc = {}
        for nm, mat, zz, s, _ in lam.layer_stresses(e0, k, 0.0):
            if nm == "core":
                continue
            acc[nm] = (max(acc.get(nm, (0, ""))[0], max(abs(v) for v in principal(s))), mat)
        for nm, (smax, mat) in acc.items():
            add(f"{nm} acoustic fatigue, 3-sigma [MPa]", smax / 1e6, MATERIALS[mat]["fat"] / 1e6, "Miles")
        if sandwich:
            add("core shear acoustic fatigue, 3-sigma [MPa]", nav["Qx"] / d / 1e6, 0.3 * MATERIALS["nomex48"]["tauW"] / 1e6)
    # thermal bow of the free panel (cold soak), relevant for fit-up
    e0, k = lam.strains(lam.NT * (T_COLD - T_FREE), lam.MT * (T_COLD - T_FREE))
    res["cold_bow_mm"] = abs(k[0]) * a * a / 4 * 1e3
    res["checks"] = checks
    res["pass"] = all(c["ok"] for c in checks)
    return res


def bonded_checks(skin="Al2024", t_skin=1.6e-3):
    """Bare board bonded flat to the aircraft skin with film adhesive: the board must follow the skin strain."""
    fr, cu, ad, sk = MATERIALS["FR4"], MATERIALS["Cu"], MATERIALS["adhesive"], MATERIALS[skin]
    checks = []
    def add(name, applied, allow, note=""):
        ms = allow / applied - 1
        checks.append(dict(check=name, applied=applied, allowable=allow, MS=ms, ok=ms >= 0, note=note))
    dT = T_COLD - T_FREE
    th_mis = abs((sk["cte"] - fr["cte"]) * dT)
    # copper and FR4 at limit / ultimate skin strain (equal biaxial is the worst for Cu; uniaxial for FR4 strength)
    cu_th = abs((sk["cte"] - cu["cte"]) * dT)
    s_cu_lim = cu["E"] / (1 - cu["nu"]) * (SKIN_STRAIN_LIMIT + cu_th)
    add("Cu no yield at limit skin strain + thermal [MPa]", s_cu_lim / 1e6, cu["yld"] / 1e6, "equal-biaxial strain")
    s_fr = fr["E"] / (1 - fr["nu"] ** 2) * (SKIN_STRAIN_ULT + th_mis)
    add("FR4 at ultimate skin strain + thermal [MPa]", s_fr / 1e6, KD * fr["Xt"] / 1e6)
    s_cu_fat = cu["E"] / (1 - cu["nu"]) * 0.5 * SKIN_STRAIN_LIMIT
    add("Cu fatigue, +/-50 % limit strain per flight [MPa]", s_cu_fat / 1e6, cu["fat"] / 1e6, "ground-air-ground + gusts")
    # Volkersen shear lag at the board edge (skin strain and thermal mismatch)
    EtF = fr["E"] * 3.0e-3 + cu["E"] * 70e-6 * 0.7; EtS = sk["E"] * t_skin; ta = 0.1e-3
    lam_ = math.sqrt(ad["G"] / ta * (1 / EtF + 1 / EtS))
    tau = ad["G"] / (ta * lam_) * (SKIN_STRAIN_ULT + th_mis)
    add("adhesive shear at board edge, ultimate + thermal [MPa]", tau / 1e6, KD * ad["tau"] / 1e6, "Volkersen")
    return dict(skin=skin, thermal_mismatch_strain=th_mis, checks=checks, pass_=all(c["ok"] for c in checks))


def thermal_check():
    T_max = max(max(p["T_rec_C"] for p in ENVELOPE.values()), T_HOT_SOAK)
    out = {"T_max_C": T_max, "recovery_T_C": {k: v["T_rec_C"] for k, v in ENVELOPE.items()}, "checks": []}
    # maximum operating temperature: wet Tg - 28 C (wet Tg about 20 C below dry Tg)
    for nm, Tg in (("FR4 standard (Tg 135)", 135), ("FR4 high-Tg (Tg 180)", 180), ("epoxy film adhesive, 120 C cure", 120), ("epoxy film adhesive, 177 C cure (Tg 180)", 180),
                   ("cyanate-ester quartz cover", 230), ("epoxy CFRP backing (177 C cure)", 180)):
        mol = Tg - 20 - 28
        out["checks"].append(dict(check=f"{nm}: max operating temperature [C]", applied=T_max, allowable=mol, MS=mol / T_max - 1, ok=mol >= T_max))
    return out


def sizing():
    """Thinnest core and lightest build-up that passes every panel check."""
    rows = []
    for cover, backing in (("quartz_CE", "CFRP_QI"), ("quartz_CE", "eglass_EP"), ("eglass_EP", "CFRP_QI"), ("eglass_EP", "eglass_EP")):
        for core in (3e-3, 4e-3, 5e-3, 6e-3, 8e-3, 10e-3, 12.7e-3, 15e-3, 20e-3, 25e-3):
            for tf in (0.25e-3, 0.5e-3, 0.75e-3):
                lam = covered_board(cover=cover, core=core, t_cfrp=tf, backing=backing)
                r = panel_checks(lam)
                rows.append(dict(cover=cover, backing=backing, core_mm=core * 1e3, face_mm=tf * 1e3, mass=r["areal_mass_kg_m2"], ok=r["pass"],
                                 min_MS=min(c["MS"] for c in r["checks"]),
                                 failing=[c["check"] for c in r["checks"] if not c["ok"]]))
    return rows


if __name__ == "__main__":
    out = {"assumptions": dict(envelope=ENVELOPE, q_design_kPa=Q_DESIGN / 1e3, cp_max=CP_MAX, p_limit_kPa=P_LIMIT / 1e3,
                               fos=FOS, knockdown=KD, n_load=N_LOAD, spl_dB=SPL_DB, zeta=ZETA, T_free_C=T_FREE,
                               T_cold_C=T_COLD, T_hot_soak_C=T_HOT_SOAK, w_limit_mm=W_LIMIT * 1e3, span_m=SPAN,
                               skin_strain_limit=SKIN_STRAIN_LIMIT, skin_strain_ult=SKIN_STRAIN_ULT,
                               lambda_cr=LAMBDA_CR, materials=MATERIALS)}
    # verification of the plate solvers against classical results
    iso = Laminate([("plate", "Al2024", 2e-3, 1.0)])
    D = iso.Dstar[0, 0]; q = 1e3
    nav = navier(iso, q, 1.0, 1.0)
    vk_small = vonkarman_square(iso, 1.0, 0.3)
    out["verification"] = dict(
        navier_w_coeff=nav["w"] * D / q, navier_w_coeff_classical=0.00406,
        navier_M_coeff=nav["Mx"] / q, navier_M_coeff_classical=0.0479 * (1 + 0.33) / 1.3,  # ~nu=0.33
        vonkarman_small_load_vs_navier=vk_small["w_centre"] / navier(iso, 1.0, 0.3, 0.3)["w"])
    out["bare_panel"] = panel_checks(bare_board(), sandwich=False)
    out["bare_bonded_Al"] = bonded_checks("Al2024")
    out["bare_bonded_CFRP"] = bonded_checks("CFRP_QI", 2.0e-3)
    out["thermal"] = thermal_check()
    out["sizing"] = sizing()
    best = min((r for r in out["sizing"] if r["ok"] and r["cover"] == "quartz_CE"), key=lambda r: r["mass"], default=None)
    out["selected"] = best
    if best:
        out["selected_panel"] = panel_checks(covered_board(cover="quartz_CE", core=best["core_mm"] * 1e-3, t_cfrp=best["face_mm"] * 1e-3, backing=best["backing"]))
    out["fr4_mm_covered"] = FR4_T * 1e3
    fn = ("structural" + ("" if PROFILE == "combat" else f"_{PROFILE}") + ("" if abs(FR4_T - 3.0e-3) < 1e-9 else f"_fr4_{FR4_T * 1e3:.1f}mm") + ".json")
    out["profile"] = PROFILE
    json.dump(out, open(HERE / fn, "w"), indent=1, default=float)

    def show(title, checks):
        print(f"\n== {title}")
        for c in checks:
            print(f"  {'PASS' if c['ok'] else 'FAIL'}  MS {c['MS']:+8.2f}  {c['check']}: {c['applied']:.4g} vs {c['allowable']:.4g}  {c.get('note','')}")
    print("verification:", {k: round(v, 5) for k, v in out["verification"].items()})
    print("limit pressure kPa", round(P_LIMIT / 1e3, 1), " envelope q kPa", {k: round(v["q"] / 1e3, 1) for k, v in ENVELOPE.items()})
    bp = out["bare_panel"]
    print(f"bare panel: w/t linear {bp['w_over_t']:.1f}, f1 {bp['f1_Hz']:.1f} Hz")
    show("BARE BOARD, edge-supported 300 x 300 mm panel", bp["checks"])
    show("BARE BOARD bonded to 1.6 mm Al skin", out["bare_bonded_Al"]["checks"])
    show("BARE BOARD bonded to 2 mm CFRP skin", out["bare_bonded_CFRP"]["checks"])
    show(f"THERMAL, max surface temperature {out['thermal']['T_max_C']:.1f} C", out["thermal"]["checks"])
    print("\nsizing (lightest passing build-up per cover/backing; first failures otherwise):")
    for r in out["sizing"]:
        if True:
            print(f"  {r['cover']:9s} {r['backing']:9s} core {r['core_mm']:5.1f} face {r['face_mm']:.2f}  {r['mass']:5.2f} kg/m2  {'PASS' if r['ok'] else 'fail'}  minMS {r['min_MS']:+.2f}  {r['failing'][:2]}")
    if best:
        sp = out["selected_panel"]
        print(f"\nselected: {best}  f1 {sp['f1_Hz']:.0f} Hz  w_lim {sp['w_limit_linear_mm']:.2f} mm  cold bow {sp['cold_bow_mm']:.2f} mm")
        show("SELECTED BUILD-UP", sp["checks"])

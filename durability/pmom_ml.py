"""Periodic MoM of data/mom/pmom.py extended to dielectric cover layers above the pattern.

Stack, top to bottom: air | cover layers (any number; eps_r, tan_d, thickness, optional conductivity) |
zero-thickness PEC pattern | FR4 slab (eps 4.4, tan_d 0.02, h) | ground.
Only the spectral Green's function changes: the impedance looking up from the pattern plane is the
transmission-line transform of free space through the cover, instead of free space itself. The reflection
coefficient is then referenced to the outer air surface (the co-polarised (0,0) Floquet harmonic):
    Gamma = Gamma_bg + T_up * (e . E_s),
with Gamma_bg the reflection of the covered, grounded slab without pattern, E_s the field the pattern current
radiates at the pattern plane, and T_up the voltage transfer from the pattern plane to the outer surface.
With no cover layers this is exactly pmom.solve (checked in check_ml.py)."""
import sys
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "mom"))
from pmom import C0, MU0, EPS0, _kz, Cell, ring_disc_mask  # noqa: E402,F401


def _tan_stable(z):
    """tan(z) for Im(z) <= 0 without overflow: -j (1 - e^{-2jz}) / (1 + e^{-2jz}), |e^{-2jz}| <= 1."""
    e = np.exp(-2j * z)
    return -1j * (1 - e) / (1 + e)


def eps_complex(eps_r, tan_d, sigma, f):
    return eps_r * (1 - 1j * tan_d) - 1j * sigma / (2 * np.pi * f * EPS0)


def mode_z(f, kt2, eps_c):
    """(Z_TM, Z_TE) of a homogeneous medium for transverse wavenumber^2 kt2, and kz."""
    w = 2 * np.pi * f; k0 = w / C0
    kz = _kz(eps_c * k0 ** 2, kt2)
    return kz / (w * EPS0 * eps_c), w * MU0 / kz, kz


def stack_impedances(f, kt2, eps_sub, h, cover):
    """Per mode (TM, TE): Z_down (grounded FR4 at the pattern plane), Z_up (cover + air seen from the pattern plane)."""
    ZTMd_l, ZTEd_l, kzd = mode_z(f, kt2, eps_sub)
    t = _tan_stable(kzd * h)
    Zdown = (1j * ZTMd_l * t, 1j * ZTEd_l * t)
    ZTMa, ZTEa, _ = mode_z(f, kt2, 1.0 + 0j)
    Zup = [ZTMa, ZTEa]
    for (er, td, th, sg) in reversed(cover):  # cover listed from the pattern upward; transform from air downward
        ZTMl, ZTEl, kzl = mode_z(f, kt2, eps_complex(er, td, sg, f))
        tl = _tan_stable(kzl * th)
        Zup = [Zl * (Zload + 1j * Zl * tl) / (Zl + 1j * Zload * tl) for Zl, Zload in ((ZTMl, Zup[0]), (ZTEl, Zup[1]))]
    return Zdown, tuple(Zup)


def specular_terms(f, kt2_0, eps_sub, h, cover):
    """For the (0,0) harmonic, per mode: Gamma_bg at the outer surface, V at the pattern plane per unit incident
    voltage, and T_up (outer-surface voltage per unit pattern-plane voltage radiated upward)."""
    out = {}
    ZTMd_l, ZTEd_l, kzd = mode_z(f, kt2_0, eps_sub)
    t = _tan_stable(kzd * h)
    Zd = {"TM": 1j * ZTMd_l * t, "TE": 1j * ZTEd_l * t}
    ZTMa, ZTEa, _ = mode_z(f, kt2_0, 1.0 + 0j)
    Za = {"TM": ZTMa, "TE": ZTEa}
    layers = []
    for (er, td, th, sg) in cover:
        ZTMl, ZTEl, kzl = mode_z(f, kt2_0, eps_complex(er, td, sg, f))
        layers.append(({"TM": ZTMl, "TE": ZTEl}, kzl * th))
    for p in ("TM", "TE"):
        # upward chain of input impedances looking down, starting at the pattern plane
        Zbelow = [Zd[p]]
        for Zl, bl in layers:
            Zl = Zl[p]; tl = np.tan(bl); Zb = Zbelow[-1]
            Zbelow.append(Zl * (Zb + 1j * Zl * tl) / (Zl + 1j * Zb * tl))
        Gbg = (Zbelow[-1] - Za[p]) / (Zbelow[-1] + Za[p])
        V = 1 + Gbg  # at the outer surface; walk down: V_bot = V_top / (cos + j Zl/Zbelow sin)
        for i in range(len(layers) - 1, -1, -1):
            Zl, bl = layers[i]; Zl = Zl[p]
            V = V / (np.cos(bl) + 1j * Zl / Zbelow[i] * np.sin(bl))
        # radiated upward from the pattern plane: impedance looking up at each layer top
        Zabove = [Za[p]]
        for Zl, bl in reversed(layers):
            Zl = Zl[p]; tl = np.tan(bl); Zt = Zabove[-1]
            Zabove.append(Zl * (Zt + 1j * Zl * tl) / (Zl + 1j * Zt * tl))
        T = 1.0 + 0j
        for k, (Zl, bl) in enumerate(reversed(layers)):  # Zabove[k] is the load on top of this layer
            Zl = Zl[p]
            T = T / (np.cos(bl) + 1j * Zl / Zabove[k] * np.sin(bl))
        out[p] = (complex(Gbg), complex(V), complex(T))
    return out


class KernelML:
    def __init__(self, N, a, f, theta_deg, cover=(), eps_r=4.4, tan_d=0.02, h=3e-3, phi_deg=0.0, Q=6):
        self.N, self.a, self.f = N, a, f
        d = a / N; self.d = d
        k0 = 2 * np.pi * f / C0; th, ph = np.radians(theta_deg), np.radians(phi_deg)
        kx0, ky0 = k0 * np.sin(th) * np.cos(ph), k0 * np.sin(th) * np.sin(ph)
        eps_c = eps_r * (1 - 1j * tan_d)
        cover = [tuple(c) + (0.0,) * (4 - len(c)) for c in cover]
        m = np.fft.fftfreq(N, 1.0 / N)
        K = {k: np.zeros((N, N), complex) for k in ("xx", "yy", "xy", "yx")}
        for qx in range(-Q, Q + 1):
            kx = kx0 + 2 * np.pi * (m + qx * N) / a
            for qy in range(-Q, Q + 1):
                ky = ky0 + 2 * np.pi * (m + qy * N) / a
                KX, KY = np.meshgrid(kx, ky, indexing="ij"); kt2 = KX ** 2 + KY ** 2; kt = np.sqrt(kt2)
                (ZTMd, ZTEd), (ZTMu, ZTEu) = stack_impedances(f, kt2, eps_c, h, cover)
                ZTM = ZTMu * ZTMd / (ZTMu + ZTMd); ZTE = ZTEu * ZTEd / (ZTEu + ZTEd)
                small = kt < 1e-9 * k0
                ux = np.where(small, np.cos(ph), KX / np.where(small, 1, kt)); uy = np.where(small, np.sin(ph), KY / np.where(small, 1, kt))
                vx, vy = -uy, ux
                Gxx = ZTM * ux * ux + ZTE * vx * vx; Gyy = ZTM * uy * uy + ZTE * vy * vy; Gxy = ZTM * ux * uy + ZTE * vx * vy
                sx, sy = np.sinc(KX * d / (2 * np.pi)), np.sinc(KY * d / (2 * np.pi))
                Bx = d * d * sx ** 2 * sy; By = d * d * sx * sy ** 2
                pxy = np.exp(-1j * (KX - kx0 - 2 * np.pi * m[:, None] / a) * (d / 2) + 1j * (KY - ky0 - 2 * np.pi * m[None, :] / a) * (d / 2))
                pxy0 = np.exp(-1j * (2 * np.pi * m[:, None] / a) * (d / 2) + 1j * (2 * np.pi * m[None, :] / a) * (d / 2))
                K["xx"] += Bx * Gxx * Bx; K["yy"] += By * Gyy * By
                K["xy"] += Bx * Gxy * By * pxy * pxy0; K["yx"] += By * Gxy * Bx / (pxy * pxy0)
        self.K = K
        self.sc = N * N / a ** 2
        kt2_0 = np.array(kx0 ** 2 + ky0 ** 2)
        (ZTMd, ZTEd), (ZTMu, ZTEu) = stack_impedances(f, kt2_0, eps_c, h, cover)
        self.Zt = {"TM": complex(ZTMu * ZTMd / (ZTMu + ZTMd)), "TE": complex(ZTEu * ZTEd / (ZTEu + ZTEd))}
        self.spec = specular_terms(f, kt2_0, eps_c, h, cover)
        u = np.array([np.cos(ph), np.sin(ph)]); self.u, self.v = u, np.array([-u[1], u[0]])
        self.B0 = (d * d * np.sinc(kx0 * d / (2 * np.pi)) ** 2 * np.sinc(ky0 * d / (2 * np.pi)),
                   d * d * np.sinc(kx0 * d / (2 * np.pi)) * np.sinc(ky0 * d / (2 * np.pi)) ** 2)


def solve_ml(cell, ker, pol, tol=1e-4, restart=1000, maxiter=20000):
    N, K, sc = ker.N, ker.K, ker.sc
    ix, iy, nx = cell.ix, cell.iy, cell.nx
    Gbg, Vpp, Tup = ker.spec[pol]
    nu = cell.nx + cell.ny
    if nu == 0:
        return {"gamma": Gbg, "iters": 0, "flag": 0}

    def matvec(v):
        px = np.zeros((N, N), complex); py = np.zeros((N, N), complex)
        px[ix] = v[:nx]; py[iy] = v[nx:]
        Px, Py = np.fft.ifft2(px), np.fft.ifft2(py)
        Ex = np.fft.fft2(K["xx"] * Px + K["xy"] * Py) * sc; Ey = np.fft.fft2(K["yx"] * Px + K["yy"] * Py) * sc
        return np.concatenate([Ex[ix], Ey[iy]])

    e = ker.u if pol == "TM" else ker.v
    b = np.concatenate([np.full(cell.nx, Vpp * e[0] * ker.B0[0]), np.full(cell.ny, Vpp * e[1] * ker.B0[1])])
    it = [0]
    sol, flag = gmres(LinearOperator((nu, nu), matvec=matvec, dtype=complex), b, rtol=tol, restart=min(restart, nu),
                      maxiter=maxiter, callback=lambda _: it.__setitem__(0, it[0] + 1), callback_type="pr_norm")
    J00 = np.array([ker.B0[0] / ker.a ** 2 * sol[:nx].sum(), ker.B0[1] / ker.a ** 2 * sol[nx:].sum()])
    Zt = ker.Zt[pol]
    Es_co = -Zt * (e @ J00)  # co-polar mode only: J00 projected on e radiates through the mode of pol
    return {"gamma": complex(Gbg + Tup * Es_co), "iters": it[0], "flag": flag}

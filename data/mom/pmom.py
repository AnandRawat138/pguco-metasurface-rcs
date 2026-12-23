"""Periodic spectral-domain method of moments (Galerkin, rooftop basis, FFT-accelerated) for a zero-thickness PEC
pattern on a grounded dielectric slab, or free-standing, under plane-wave incidence at any (theta, phi), TE or TM.

Time convention exp(+j w t). Unit cell a x a, N x N pixels; rooftop basis and testing on a staggered grid
(Jx between x-neighbouring metal pixels, Jy between y-neighbours). The Floquet harmonics are folded onto the FFT
grid with Q aliases per side, so the Galerkin sum over harmonics is complete up to |m| ~ (Q + 1/2) N.
Reflection coefficient: tangential-E (modal voltage) reflection of the co-polarized (0,0) harmonic at the plane of
the pattern z = h, the same definition as the openEMS cell database and the circuit model of the manuscript."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

C0 = 299792458.0; MU0 = 4e-7 * np.pi; EPS0 = 1 / (MU0 * C0 ** 2)


def _kz(k2, kt2):
    kz = np.sqrt(np.asarray(k2 - kt2, complex))
    return np.where(kz.imag > 0, -kz, kz)  # Im(kz) <= 0: outgoing/decaying for exp(+jwt)


def modal_impedances(f, kt2, eps_c, h, grounded=True):
    """(Z_air, Z_down, Z_parallel) for the TM and TE modes at transverse wavenumber squared kt2."""
    w = 2 * np.pi * f; k0 = w / C0
    kz0 = _kz(k0 ** 2, kt2)
    ZTM0, ZTE0 = kz0 / (w * EPS0), w * MU0 / kz0
    if grounded:
        kzd = _kz(eps_c * k0 ** 2, kt2)
        t = np.tan(kzd * h)
        ZTMd, ZTEd = 1j * kzd / (w * EPS0 * eps_c) * t, 1j * w * MU0 / kzd * t
    else:
        ZTMd, ZTEd = ZTM0, ZTE0
    par = lambda p, q: p * q / (p + q)
    return (ZTM0, ZTMd, par(ZTM0, ZTMd)), (ZTE0, ZTEd, par(ZTE0, ZTEd))


class Kernel:
    """Aliased spectral kernels K_ab(m, n) for one (N, a, f, theta, phi, eps, h); independent of the pattern."""

    def __init__(self, N, a, f, theta_deg, eps_r=4.4, tan_d=0.02, h=3e-3, phi_deg=0.0, grounded=True, Q=6):
        self.N, self.a, self.f, self.grounded = N, a, f, grounded
        d = a / N; self.d = d
        k0 = 2 * np.pi * f / C0; th, ph = np.radians(theta_deg), np.radians(phi_deg)
        kx0, ky0 = k0 * np.sin(th) * np.cos(ph), k0 * np.sin(th) * np.sin(ph)
        eps_c = eps_r * (1 - 1j * tan_d)
        m = np.fft.fftfreq(N, 1.0 / N)
        K = {k: np.zeros((N, N), complex) for k in ("xx", "yy", "xy", "yx")}
        for qx in range(-Q, Q + 1):
            kx = kx0 + 2 * np.pi * (m + qx * N) / a
            for qy in range(-Q, Q + 1):
                ky = ky0 + 2 * np.pi * (m + qy * N) / a
                KX, KY = np.meshgrid(kx, ky, indexing="ij"); kt2 = KX ** 2 + KY ** 2; kt = np.sqrt(kt2)
                (_, _, ZTM), (_, _, ZTE) = modal_impedances(f, kt2, eps_c, h, grounded)
                small = kt < 1e-9 * k0
                ux = np.where(small, np.cos(ph), KX / np.where(small, 1, kt)); uy = np.where(small, np.sin(ph), KY / np.where(small, 1, kt))
                vx, vy = -uy, ux
                Gxx = ZTM * ux * ux + ZTE * vx * vx; Gyy = ZTM * uy * uy + ZTE * vy * vy; Gxy = ZTM * ux * uy + ZTE * vx * vy
                sx, sy = np.sinc(KX * d / (2 * np.pi)), np.sinc(KY * d / (2 * np.pi))
                Bx = d * d * sx ** 2 * sy; By = d * d * sx * sy ** 2
                # Jx sits at offset (d, d/2), Jy at (d/2, d): phase of each alias relative to its own FFT bin
                pxy = np.exp(-1j * (KX - kx0 - 2 * np.pi * m[:, None] / a) * (d / 2) + 1j * (KY - ky0 - 2 * np.pi * m[None, :] / a) * (d / 2))
                pxy0 = np.exp(-1j * (2 * np.pi * m[:, None] / a) * (d / 2) + 1j * (2 * np.pi * m[None, :] / a) * (d / 2))
                K["xx"] += Bx * Gxx * Bx; K["yy"] += By * Gyy * By
                K["xy"] += Bx * Gxy * By * pxy * pxy0; K["yx"] += By * Gxy * Bx / (pxy * pxy0)
        self.K = K
        self.sc = N * N / a ** 2
        kt2_0 = np.array(kx0 ** 2 + ky0 ** 2)
        (ZTM0, ZTMd, ZTMt), (ZTE0, ZTEd, ZTEt) = modal_impedances(f, kt2_0, eps_c, h, grounded)
        u = np.array([np.cos(ph), np.sin(ph)])
        v = np.array([-u[1], u[0]])
        self.u, self.v = u, v
        self.Z = {"TM": (complex(ZTM0), complex(ZTMd), complex(ZTMt)), "TE": (complex(ZTE0), complex(ZTEd), complex(ZTEt))}
        self.B0 = (d * d * np.sinc(kx0 * d / (2 * np.pi)) ** 2 * np.sinc(ky0 * d / (2 * np.pi)),
                   d * d * np.sinc(kx0 * d / (2 * np.pi)) * np.sinc(ky0 * d / (2 * np.pi)) ** 2)


class Cell:
    def __init__(self, mask):
        self.mask = np.asarray(mask, bool); m = self.mask
        self.ex = m & np.roll(m, -1, axis=0)
        self.ey = m & np.roll(m, -1, axis=1)
        self.ix, self.iy = np.nonzero(self.ex), np.nonzero(self.ey)
        self.nx, self.ny = len(self.ix[0]), len(self.iy[0])


def ring_disc_mask(N, a, R1, k2, k3):
    c = (np.arange(N) + 0.5) * a / N - a / 2
    X, Y = np.meshgrid(c, c, indexing="ij"); r = np.hypot(X, Y)
    return ((r <= R1) & (r >= k2 * R1)) | (r <= k3 * R1)


def solve(cell, ker, pol, tol=1e-4, restart=1000, maxiter=20000, x0=None):
    N, K, sc = ker.N, ker.K, ker.sc
    ix, iy, nx = cell.ix, cell.iy, cell.nx

    def matvec(v):
        px = np.zeros((N, N), complex); py = np.zeros((N, N), complex)
        px[ix] = v[:nx]; py[iy] = v[nx:]
        Px, Py = np.fft.ifft2(px), np.fft.ifft2(py)
        Ex = np.fft.fft2(K["xx"] * Px + K["xy"] * Py) * sc; Ey = np.fft.fft2(K["yx"] * Px + K["yy"] * Py) * sc
        return np.concatenate([Ex[ix], Ey[iy]])

    Za, Zd, Zt = ker.Z[pol]
    e = ker.u if pol == "TM" else ker.v
    Gbg = (Zd - Za) / (Zd + Za) if ker.grounded else 0.0
    Vbg = 1 + Gbg
    nu = cell.nx + cell.ny
    if nu == 0:
        return {"gamma": complex(Gbg), "xpol": 0j, "iters": 0, "flag": 0, "x": None}
    b = np.concatenate([np.full(cell.nx, Vbg * e[0] * ker.B0[0]), np.full(cell.ny, Vbg * e[1] * ker.B0[1])])
    A = LinearOperator((nu, nu), matvec=matvec, dtype=complex)
    it = [0]
    sol, flag = gmres(A, b, x0=x0, rtol=tol, restart=min(restart, nu), maxiter=maxiter, callback=lambda _: it.__setitem__(0, it[0] + 1),
                      callback_type="pr_norm")
    J00 = np.array([ker.B0[0] / ker.a ** 2 * sol[:nx].sum(), ker.B0[1] / ker.a ** 2 * sol[nx:].sum()])
    ZTMt, ZTEt = ker.Z["TM"][2], ker.Z["TE"][2]
    Es = -(ZTMt * np.outer(ker.u, ker.u) + ZTEt * np.outer(ker.v, ker.v)) @ J00
    other = ker.v if pol == "TM" else ker.u
    return {"gamma": complex(Gbg + e @ Es), "xpol": complex(other @ Es), "iters": it[0], "flag": flag, "x": sol}

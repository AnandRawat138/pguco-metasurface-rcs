"""GPU version of supercell.py (same physics, same discretization, same output file layout).

The operator application (FFTs + spectral kernel) and a restarted GMRES run on an NVIDIA GPU through CuPy.
Everything else (kernel tables, masks, excitation, Gamma extraction) is the CPU code of pmom.py, so the
result is the same solution of the same discrete system, to the GMRES tolerance.
Without CuPy (or with PMOM_DEVICE=cpu) the identical code runs on the CPU with NumPy; this is how the GPU
path was checked against pmom.solve (see check_gpu_solver() below).

Usage (same arguments as supercell.py):
    python supercell_gpu.py DESIGN ROW COL M THETA POL FREQS [N]
    e.g.  python supercell_gpu.py optimized 0 0 30 0 TE 7.0 64
Environment: PMOM_RESTART (default 100; GPU memory ~ unknowns*restart*16 bytes), PMOM_MAXITER (default 60000).
Output: supercell_<design>_<r>_<c>_M<M>_th<theta>_<pol>_n<N>_f<freq>.json (one file per frequency)."""
import sys, os, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pmom import Cell, Kernel, ring_disc_mask, solve as cpu_solve

try:
    if os.environ.get("PMOM_DEVICE", "gpu") == "cpu":
        raise ImportError
    import cupy as xp
    DEVICE = "gpu"
except ImportError:
    xp = np
    DEVICE = "cpu"


def to_np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def gmres(matvec, b, tol=1e-4, restart=100, maxiter=60000):
    """Restarted GMRES (classical Gram-Schmidt with re-orthogonalization), device-agnostic via xp.
    Convergence: true relative residual <= tol, checked after every inner step via the Hessenberg LSQ residual
    and confirmed with the true residual at the end of the cycle. Returns x, flag (0 = converged), inner iterations."""
    n = b.shape[0]
    bnorm = float(xp.linalg.norm(b))
    x = xp.zeros_like(b)
    restart = min(restart, n)
    V = xp.empty((restart + 1, n), dtype=b.dtype)
    it = 0
    while True:
        r = b - matvec(x) if it else b.copy()
        beta = float(xp.linalg.norm(r))
        if beta <= tol * bnorm:
            return x, 0, it
        if it >= maxiter:
            return x, 1, it
        V[0] = r / beta
        H = np.zeros((restart + 1, restart), dtype=complex)
        e1 = np.zeros(restart + 1, dtype=complex); e1[0] = beta
        k_used = 0
        for j in range(restart):
            w = matvec(V[j])
            h = (w.conj() @ V[: j + 1].T).conj()   # avoids a conjugated copy of V
            w = w - V[: j + 1].T @ h
            h2 = (w.conj() @ V[: j + 1].T).conj()  # second pass (CGS2) for orthogonality
            w = w - V[: j + 1].T @ h2
            hj = to_np(h + h2)
            hn = float(xp.linalg.norm(w))
            H[: j + 1, j] = hj; H[j + 1, j] = hn
            it += 1; k_used = j + 1
            y, *_ = np.linalg.lstsq(H[: j + 2, : j + 1], e1[: j + 2], rcond=None)
            res = np.linalg.norm(e1[: j + 2] - H[: j + 2, : j + 1] @ y)
            if hn == 0 or res <= tol * bnorm or it >= maxiter:
                break
            V[j + 1] = w / hn
        x = x + V[:k_used].T @ xp.asarray(y)


def device_solve(cell, ker, pol, tol=1e-4, restart=100, maxiter=60000):
    """Same system and Gamma extraction as pmom.solve, operator and GMRES on the device."""
    N = ker.N
    K = {k: xp.asarray(v) for k, v in ker.K.items()}
    sc = ker.sc
    jx = xp.asarray(cell.ix[0] * N + cell.ix[1]); jy = xp.asarray(cell.iy[0] * N + cell.iy[1]); nx = cell.nx

    def matvec(v):
        px = xp.zeros(N * N, complex); py = xp.zeros(N * N, complex)
        px[jx] = v[:nx]; py[jy] = v[nx:]
        Px = xp.fft.ifft2(px.reshape(N, N)); Py = xp.fft.ifft2(py.reshape(N, N))
        Ex = xp.fft.fft2(K["xx"] * Px + K["xy"] * Py).ravel() * sc
        Ey = xp.fft.fft2(K["yx"] * Px + K["yy"] * Py).ravel() * sc
        return xp.concatenate([Ex[jx], Ey[jy]])

    Za, Zd, Zt = ker.Z[pol]
    e = ker.u if pol == "TM" else ker.v
    Gbg = (Zd - Za) / (Zd + Za) if ker.grounded else 0.0
    Vbg = 1 + Gbg
    nu = cell.nx + cell.ny
    if nu == 0:
        return {"gamma": complex(Gbg), "iters": 0, "flag": 0}
    b = np.concatenate([np.full(cell.nx, Vbg * e[0] * ker.B0[0]), np.full(cell.ny, Vbg * e[1] * ker.B0[1])])
    sol, flag, iters = gmres(matvec, xp.asarray(b), tol=tol, restart=restart, maxiter=maxiter)
    sol = to_np(sol)
    J00 = np.array([ker.B0[0] / ker.a ** 2 * sol[:nx].sum(), ker.B0[1] / ker.a ** 2 * sol[nx:].sum()])
    ZTMt, ZTEt = ker.Z["TM"][2], ker.Z["TE"][2]
    Es = -(ZTMt * np.outer(ker.u, ker.u) + ZTEt * np.outer(ker.v, ker.v)) @ J00
    return {"gamma": complex(Gbg + e @ Es), "iters": iters, "flag": flag}


def check_gpu_solver():
    """Compare device_solve with pmom.solve on a small 2x2 super-cell (run with PMOM_DEVICE=cpu or on GPU)."""
    from common import models, XOPT
    hf, lf, Mod = models(seed=1)
    R1 = Mod.layout(XOPT)[:2, :2]; n = 32; a = 10e-3
    big = np.zeros((2 * n, 2 * n), bool)
    for i in range(2):
        for j in range(2):
            big[i * n:(i + 1) * n, j * n:(j + 1) * n] = ring_disc_mask(n, a, R1[i, j] * 1e-3, XOPT[4], XOPT[5])
    ker = Kernel(2 * n, 2 * a, 9e9, 0.0, Q=4)
    g_ref = cpu_solve(Cell(big), ker, "TE", tol=1e-6)["gamma"]
    g_dev = device_solve(Cell(big), ker, "TE", tol=1e-6, restart=60)["gamma"]
    print(f"[{DEVICE}] reference {g_ref:.6f}  device {g_dev:.6f}  |diff| {abs(g_ref - g_dev):.2e}")
    return abs(g_ref - g_dev)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        sys.exit(0 if check_gpu_solver() < 1e-4 else 1)
    from common import models, X0, XOPT
    design, r0, c0, M, th, pol = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
    FREQS = [float(v) for v in sys.argv[7].split(",")]
    n = int(sys.argv[8]) if len(sys.argv) > 8 else 64
    RESTART = int(os.environ.get("PMOM_RESTART", 100)); MAXIT = int(os.environ.get("PMOM_MAXITER", 60000))
    x = X0 if design == "baseline" else XOPT
    hf, lf, Mod = models(seed=1)
    R1 = Mod.layout(x)[r0:r0 + M, c0:c0 + M]
    k2, k3 = x[4], x[5]; a = 10e-3
    big = np.zeros((M * n, M * n), bool)
    for i in range(M):
        for j in range(M):
            big[i * n:(i + 1) * n, j * n:(j + 1) * n] = ring_disc_mask(n, a, R1[i, j] * 1e-3, k2, k3)
    csc = Cell(big)
    print(f"device {DEVICE}; unknowns {csc.nx + csc.ny}; restart {RESTART}", flush=True)
    for f in FREQS:
        t = time.time()
        ker1 = Kernel(n, a, f * 1e9, th)
        single = [device_solve(Cell(ring_disc_mask(n, a, R1[i, j] * 1e-3, k2, k3)), ker1, pol, restart=RESTART)["gamma"]
                  for i in range(M) for j in range(M)]
        po = np.mean(single)
        print(f"{design} {f} GHz: {M * M} single-cell solves done in {time.time() - t:.0f}s", flush=True)
        kerM = Kernel(M * n, M * a, f * 1e9, th, Q=4)
        s = device_solve(csc, kerM, pol, restart=RESTART, maxiter=MAXIT)
        row = {"f": f, "po": [po.real, po.imag], "sc": [s["gamma"].real, s["gamma"].imag], "iters": s["iters"], "flag": int(s["flag"]),
               "po_dB": 20 * np.log10(abs(po)), "sc_dB": 20 * np.log10(abs(s["gamma"])), "diff_abs": abs(s["gamma"] - po),
               "t": time.time() - t, "device": DEVICE, "restart": RESTART}
        res = {"design": design, "window": [r0, c0], "M": M, "theta": th, "pol": pol, "R1_mm": R1.tolist(), "rows": [row]}
        json.dump(res, open(f"supercell_{design}_{r0}_{c0}_M{M}_th{th:g}_{pol}_n{n}_f{f:g}.json", "w"))
        print(f"{design} {f} PO {row['po_dB']:.2f} dB  super-cell {row['sc_dB']:.2f} dB  |diff| {row['diff_abs']:.3f}  "
              f"it {s['iters']} flag {s['flag']}  {row['t']:.0f}s", flush=True)

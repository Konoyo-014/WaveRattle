import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def build_2d_helmholtz_matrix(
    nx: int,
    ny: int,
    dx: float,
    k: float,
    robin_alpha: complex = 0.0 + 0.0j,
) -> sp.csr_matrix:
    """2D 5-point FD Helmholtz matrix for (-Delta - k^2) p = f with Robin d p/dn + i*k*alpha*p = 0."""
    n = nx * ny
    inv_dx2 = 1.0 / (dx * dx)
    k2 = k * k

    rows = []
    cols = []
    vals = []

    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            diag = 0.0 + 0.0j

            if i > 0:
                rows.append(idx)
                cols.append(idx - 1)
                vals.append(-inv_dx2)
                diag += inv_dx2
            else:
                diag += (1j * k * robin_alpha) / dx

            if i < nx - 1:
                rows.append(idx)
                cols.append(idx + 1)
                vals.append(-inv_dx2)
                diag += inv_dx2
            else:
                diag += (1j * k * robin_alpha) / dx

            if j > 0:
                rows.append(idx)
                cols.append(idx - nx)
                vals.append(-inv_dx2)
                diag += inv_dx2
            else:
                diag += (1j * k * robin_alpha) / dx

            if j < ny - 1:
                rows.append(idx)
                cols.append(idx + nx)
                vals.append(-inv_dx2)
                diag += inv_dx2
            else:
                diag += (1j * k * robin_alpha) / dx

            diag -= k2 + 1j * 1e-3 * max(k, 1.0)
            rows.append(idx)
            cols.append(idx)
            vals.append(diag)

    return sp.csr_matrix((np.array(vals, dtype=np.complex128), (rows, cols)), shape=(n, n))


def build_3d_helmholtz_matrix(
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    k: float,
    damping: float = 1e-3,
    robin_alpha: complex = 0.0 + 0.0j,
) -> sp.csr_matrix:
    """3D 7-point FD Helmholtz matrix for (-Delta - k^2) p = f."""
    n = nx * ny * nz
    inv_dx2 = 1.0 / (dx * dx)
    k2 = k * k

    idx = np.arange(n, dtype=np.int32)
    z = idx // (nx * ny)
    rem = idx % (nx * ny)
    y = rem // nx
    x = rem % nx

    rows = [idx]
    cols = [idx]
    diag = np.full(n, -k2 - 1j * 2.0 * damping * k * max(k, 1.0), dtype=np.complex128)

    offsets = [
        (x > 0, -1),
        (x < nx - 1, 1),
        (y > 0, -nx),
        (y < ny - 1, nx),
        (z > 0, -(nx * ny)),
        (z < nz - 1, nx * ny),
    ]
    for mask, off in offsets:
        valid = idx[mask]
        rows.append(valid)
        cols.append(valid + off)
        diag[valid] += inv_dx2
        diag[~mask] += (1j * k * robin_alpha) / dx

    all_rows = np.concatenate(rows)
    all_cols = np.concatenate(cols)
    off_vals = np.full(all_rows.size - n, -inv_dx2, dtype=np.complex128)
    all_vals = np.concatenate([diag, off_vals])

    return sp.csr_matrix((all_vals, (all_rows, all_cols)), shape=(n, n))


def solve_helmholtz_scipy_direct_3d(
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    freq: float,
    c: float,
    src_ijk: tuple[int, int, int],
    damping: float = 1e-3,
) -> tuple[float, np.ndarray]:
    k = 2.0 * np.pi * freq / c
    t0 = time.perf_counter()
    A = build_3d_helmholtz_matrix(nx, ny, nz, dx, k, damping=damping)
    b = np.zeros(nx * ny * nz, dtype=np.complex128)
    sx, sy, sz = src_ijk
    b[sz * nx * ny + sy * nx + sx] = 1.0 / (dx**3)
    x = spla.spsolve(A, b)
    elapsed = time.perf_counter() - t0
    return elapsed, x.reshape((nz, ny, nx))


def solve_helmholtz_scipy_bicgstab_3d(
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    freq: float,
    c: float,
    src_ijk: tuple[int, int, int],
    damping: float = 1e-3,
    tol: float = 1e-6,
    maxiter: int = 2000,
) -> tuple[float, np.ndarray, int]:
    k = 2.0 * np.pi * freq / c
    t0 = time.perf_counter()
    A = build_3d_helmholtz_matrix(nx, ny, nz, dx, k, damping=damping)
    b = np.zeros(nx * ny * nz, dtype=np.complex128)
    sx, sy, sz = src_ijk
    b[sz * nx * ny + sy * nx + sx] = 1.0 / (dx**3)
    inv_diag = 1.0 / A.diagonal()
    M = spla.LinearOperator(A.shape, matvec=lambda v: inv_diag * v, dtype=np.complex128)
    iters = [0]

    def _cb(_xk: np.ndarray) -> None:
        iters[0] += 1

    x, _info = spla.bicgstab(A, b, rtol=tol, maxiter=maxiter, M=M, callback=_cb)
    elapsed = time.perf_counter() - t0
    return elapsed, x.reshape((nz, ny, nx)), iters[0]

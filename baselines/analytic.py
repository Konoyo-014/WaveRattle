import numpy as np


def rectangular_cavity_helmholtz_exact(
    lx: float,
    ly: float,
    lz: float,
    freq: float,
    c: float,
    src: tuple[float, float, float],
    pts: np.ndarray,
    damping: float = 1e-3,
    max_modes: int = 12,
) -> np.ndarray:
    """Exact 3D rigid-wall rectangular cavity Helmholtz Green's function via eigenmode expansion.
    p(x) = - (1/V) * sum_{l,m,n} (eps_l eps_m eps_n / (k^2 - k_{lmn}^2 + i*2*damping*k*k_{lmn})) * phi_{lmn}(x_s) phi_{lmn}(x)
    Wait: for -Delta p - k^2 p = delta(x - x_s), eigenmodes of -Delta are k_{lmn}^2, so
    G(x, x_s) = sum_{l,m,n} phi_{lmn}(x) phi_{lmn}(x_s) / (k_{lmn}^2 - k^2 - i*2*damping*k*k_{lmn}).
    """
    vol = lx * ly * lz
    k = 2.0 * np.pi * freq / c
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]
    xs, ys, zs = src

    p = np.zeros(pts.shape[0], dtype=np.complex128)
    for l in range(max_modes + 1):
        kx = l * np.pi / lx
        eps_l = 1.0 if l == 0 else 2.0
        cx = np.cos(kx * x) * np.cos(kx * xs)
        for m in range(max_modes + 1):
            ky = m * np.pi / ly
            eps_m = 1.0 if m == 0 else 2.0
            cxy = cx * np.cos(ky * y) * np.cos(ky * ys)
            for n in range(max_modes + 1):
                kz = n * np.pi / lz
                k_mode2 = kx * kx + ky * ky + kz * kz
                k_mode = np.sqrt(k_mode2)
                eps_n = 1.0 if n == 0 else 2.0
                norm = (eps_l * eps_m * eps_n) / vol
                denom = k_mode2 - k * k - 1j * 2.0 * damping * k * max(k_mode, 1.0)
                phi_z = np.cos(kz * z) * np.cos(kz * zs)
                p += (norm / denom) * cxy * phi_z
    return p


def rect_2d_cavity_helmholtz_exact(
    lx: float,
    ly: float,
    freq: float,
    c: float,
    src: tuple[float, float],
    pts: np.ndarray,
    damping: float = 1e-3,
    max_modes: int = 24,
) -> np.ndarray:
    area = lx * ly
    k = 2.0 * np.pi * freq / c
    x = pts[:, 0]
    y = pts[:, 1]
    xs, ys = src

    p = np.zeros(pts.shape[0], dtype=np.complex128)
    for l in range(max_modes + 1):
        kx = l * np.pi / lx
        eps_l = 1.0 if l == 0 else 2.0
        cx = np.cos(kx * x) * np.cos(kx * xs)
        for m in range(max_modes + 1):
            ky = m * np.pi / ly
            k_mode2 = kx * kx + ky * ky
            k_mode = np.sqrt(k_mode2)
            eps_m = 1.0 if m == 0 else 2.0
            norm = (eps_l * eps_m) / area
            denom = k_mode2 - k * k - 1j * 2.0 * damping * k * max(k_mode, 1.0)
            p += (norm / denom) * cx * np.cos(ky * y) * np.cos(ky * ys)
    return p


def free_field_green_3d(
    src: np.ndarray,
    pts: np.ndarray,
    freq: float,
    c: float,
) -> np.ndarray:
    k = 2.0 * np.pi * freq / c
    r = np.linalg.norm(pts - src[None, :], axis=1)
    r = np.maximum(r, 1e-9)
    return np.exp(1j * k * r) / (4.0 * np.pi * r)


def fresnel_reflection_coeff(rho1: float, c1: float, rho2: float, c2: float) -> tuple[float, float]:
    z1 = rho1 * c1
    z2 = rho2 * c2
    refl = (z2 - z1) / (z2 + z1)
    trans = (2.0 * z2) / (z2 + z1)
    return refl, trans


def sabine_eyring_t60(
    lx: float,
    ly: float,
    lz: float,
    alpha: float,
    c: float = 343.0,
) -> tuple[float, float]:
    vol = lx * ly * lz
    area = 2.0 * (lx * ly + ly * lz + lz * lx)
    t60_sabine = (55.25 * vol) / (c * area * max(alpha, 1e-9))
    t60_eyring = (55.25 * vol) / (-c * area * np.log(max(1.0 - alpha, 1e-9)))
    return float(t60_sabine), float(t60_eyring)

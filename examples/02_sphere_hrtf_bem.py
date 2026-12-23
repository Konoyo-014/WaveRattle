import math
import numpy as np
from scipy.special import eval_legendre, spherical_jn, spherical_yn

from waverattle import WaveRattle


def make_icosphere(radius: float = 0.0875, subdiv: int = 3):
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ]
    tris = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    verts = [np.array(x, dtype=np.float64) / np.linalg.norm(x) for x in verts]
    for _ in range(subdiv):
        mid_cache = {}
        new_tris = []

        def midpoint(i0: int, i1: int) -> int:
            key = (min(i0, i1), max(i0, i1))
            if key in mid_cache:
                return mid_cache[key]
            m = 0.5 * (verts[i0] + verts[i1])
            m /= np.linalg.norm(m)
            idx = len(verts)
            verts.append(m)
            mid_cache[key] = idx
            return idx

        for a, b, c in tris:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_tris.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        tris = new_tris
    return (np.array(verts, dtype=np.float32) * radius).copy(), np.array(tris, dtype=np.int32).copy()


def mie_point_source_hrtf_exact(ka: float, kr: float, cos_theta: np.ndarray, n_terms: int = 32) -> np.ndarray:
    p_tot = np.zeros_like(cos_theta, dtype=np.complex128)
    for n in range(n_terms):
        dhn_a = spherical_jn(n, ka, derivative=True) + 1j * spherical_yn(n, ka, derivative=True)
        hn_r = spherical_jn(n, kr) + 1j * spherical_yn(n, kr)
        p_tot += (2 * n + 1) * (hn_r / dhn_a) * eval_legendre(n, cos_theta)
    return -(kr * np.exp(-1j * kr) / (ka ** 2)) * p_tot


def main() -> None:
    c0 = 343.0
    radius = 0.0875
    r_eval = 1.47
    verts, tris = make_icosphere(radius=radius, subdiv=3)  # 1,280 triangles
    cens = np.mean(verts[tris], axis=1)
    tri_l = int(np.argmin(np.linalg.norm(cens - np.array([0.005, radius, 0.005]), axis=1)))
    tri_r = int(np.argmin(np.linalg.norm(cens - np.array([0.005, -radius, 0.005]), axis=1)))

    thetas = np.linspace(0.0, math.pi, 37)
    eval_pts = np.stack(
        [r_eval * np.sin(thetas), r_eval * np.cos(thetas), np.zeros_like(thetas)],
        axis=1,
    ).astype(np.float32)
    freqs = np.array([500.0, 1000.0, 2000.0, 4000.0, 6000.0], dtype=np.float32)
    dir_l = cens[tri_l] / np.linalg.norm(cens[tri_l])
    cos_th_l = (eval_pts / r_eval) @ dir_l

    with WaveRattle() as eng:
        use_gpu = bool(eng.ping()["cuda_available"])
        p_eval, _, _, dt_s = eng.bem_hrtf(
            verts,
            tris,
            freqs,
            src_tri_groups=[[tri_l], [tri_r]],
            eval_pts=eval_pts,
            c=c0,
            rho=1.21,
            velocity_mode=True,
            ref_center=(0.0, 0.0, 0.0),
            normalize_hrtf=True,
            tol=1e-4,
            max_iter=200,
            use_gpu=use_gpu,
            threads=4,
        )

    print(f"Backend: {'CUDA' if use_gpu else 'CPU'} | {len(tris)} tris | {len(freqs)} freqs | {dt_s:.3f}s")
    for fi, f in enumerate(freqs):
        k = 2.0 * math.pi * float(f) / c0
        h_ref = mie_point_source_hrtf_exact(k * radius, k * r_eval, cos_th_l)
        sd_db = float(
            np.sqrt(
                np.mean(
                    (20.0 * np.log10(np.maximum(np.abs(p_eval[fi, 0]), 1e-6) / np.maximum(np.abs(h_ref), 1e-6))) ** 2
                )
            )
        )
        print(f"  f={f:6.0f} Hz | spectral distortion vs Mie = {sd_db:.3f} dB")


if __name__ == "__main__":
    main()

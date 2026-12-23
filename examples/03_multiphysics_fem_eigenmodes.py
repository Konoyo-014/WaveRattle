import math
import numpy as np

from waverattle import WaveRattle


def make_box_mesh(lx: float, ly: float, lz: float):
    verts = np.array(
        [
            [0, 0, 0], [lx, 0, 0], [lx, ly, 0], [0, ly, 0],
            [0, 0, lz], [lx, 0, lz], [lx, ly, lz], [0, ly, lz],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, tris


def main() -> None:
    lx, ly, lz = 1.0, 0.8, 0.6
    c0 = 343.0
    verts, tris = make_box_mesh(lx, ly, lz)

    analytic = sorted(
        [
            c0 / 2.0 * math.sqrt((nx / lx) ** 2 + (ny / ly) ** 2 + (nz / lz) ** 2)
            for nx in range(3)
            for ny in range(3)
            for nz in range(3)
        ]
    )[:6]

    with WaveRattle() as eng:
        nodes, tets, bfaces = eng.tet_mesh(verts, tris, h_target=0.14, threads=4)
        freqs_hz, _, dt_eig = eng.fem_eigenmodes(nodes, tets, c=c0, order=1, n_modes=6, threads=4)

        idx_a = int(np.argmin(np.linalg.norm(nodes - np.array([0.2, 0.2, 0.2]), axis=1)))
        idx_b = int(np.argmin(np.linalg.norm(nodes - np.array([0.8, 0.6, 0.4]), axis=1)))
        beta_re = np.array([0.04], dtype=np.float32)
        beta_im = np.array([0.0], dtype=np.float32)
        p_a, _, _ = eng.fem_solve(
            nodes, tets, bfaces, [250.0], order=1,
            patch_beta_re=beta_re, patch_beta_im=beta_im,
            src=tuple(nodes[idx_a]), tol=1e-6, max_iter=4000, threads=4,
        )
        p_b, _, _ = eng.fem_solve(
            nodes, tets, bfaces, [250.0], order=1,
            patch_beta_re=beta_re, patch_beta_im=beta_im,
            src=tuple(nodes[idx_b]), tol=1e-6, max_iter=4000, threads=4,
        )

    print(f"Tet mesh: {len(nodes)} nodes, {len(tets)} tets | Eigenmode solve: {dt_eig:.3f}s")
    for i in range(1, 5):
        rel = abs(float(freqs_hz[i]) - analytic[i]) / analytic[i] * 100.0
        print(f"  Mode {i}: FEM={freqs_hz[i]:7.2f} Hz | Analytic={analytic[i]:7.2f} Hz | err={rel:.2f}%")
    recip_err = abs(p_a[0, idx_b] - p_b[0, idx_a]) / max(abs(p_a[0, idx_b]), abs(p_b[0, idx_a]), 1e-12)
    print(f"P1 Helmholtz Green reciprocity error @ 250 Hz: {recip_err * 100.0:.4f}%")


if __name__ == "__main__":
    main()

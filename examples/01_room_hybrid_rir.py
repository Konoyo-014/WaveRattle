import math
import numpy as np

from waverattle import WaveRattle


def make_baffled_room(lx: float = 8.0, ly: float = 6.0, lz: float = 4.0):
    verts = np.array(
        [
            [0, 0, 0],
            [lx, 0, 0],
            [lx, ly, 0],
            [0, ly, 0],
            [0, 0, lz],
            [lx, 0, lz],
            [lx, ly, lz],
            [0, ly, lz],
            [4.0, 1.5, 0.0],
            [4.0, 4.5, 0.0],
            [4.0, 4.5, 3.0],
            [4.0, 1.5, 3.0],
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
            [8, 9, 10], [8, 10, 11],
        ],
        dtype=np.int32,
    )
    return verts, tris


def estimate_rt60(rir: np.ndarray, fs: int) -> float:
    e = np.cumsum(rir.astype(np.float64)[::-1] ** 2)[::-1]
    edc_db = 10.0 * np.log10(np.maximum(e / max(e[0], 1e-18), 1e-12))
    t = np.arange(len(edc_db), dtype=np.float64) / fs
    i5 = int(np.argmax(edc_db <= -5.0))
    i25 = int(np.argmax(edc_db <= -25.0))
    if i25 <= i5 + 5:
        return 0.0
    slope, _ = np.polyfit(t[i5:i25], edc_db[i5:i25], 1)
    return float(-60.0 / min(slope, -1e-3))


def main() -> None:
    verts, tris = make_baffled_room()
    tri_mat = np.zeros(len(tris), dtype=np.int32)
    abs_8 = np.array([[0.12, 0.16, 0.22, 0.28, 0.35, 0.42, 0.50, 0.55]], dtype=np.float32)
    scat_8 = np.full((1, 8), 0.30, dtype=np.float32)

    srcs = np.array([[2.0, 3.0, 1.5], [2.0, 3.0, 1.5]], dtype=np.float32)
    recs = np.array([[3.5, 3.0, 1.5], [6.0, 3.0, 1.5]], dtype=np.float32)
    fs = 16000

    with WaveRattle() as eng:
        caps = eng.ping()
        use_gpu = bool(caps["cuda_available"])
        rirs, timing = eng.simulate_room_rirs(
            verts,
            tris,
            srcs,
            recs,
            mat_abs_8band=abs_8,
            mat_scat_8band=scat_8,
            tri_mat_id=tri_mat,
            fs=fs,
            duration_s=0.8,
            n_rays=4096,
            max_bounces=32,
            rec_radius=0.45,
            ambisonics_order=1,
            fdtd_dx=0.25,
            crossover_hz=350.0,
            use_gpu=use_gpu,
            threads=4,
        )

    print(f"Backend: {'CUDA' if use_gpu else 'CPU'} | RIR shape: {rirs.shape} | Total: {timing['total_s']:.3f}s")
    print(f"FDTD grid: {timing['fdtd_grid']} | FDTD runs: {timing['fdtd_runs']}")
    for idx, label in enumerate(["LOS", "Non-LOS (occluded)"]):
        w = rirs[idx, 0]
        rt60 = estimate_rt60(w, fs)
        if idx == 0:
            pk = int(np.argmax(np.abs(w[:400])))
            win = slice(max(0, pk - 3), pk + 4)
            vec_est = np.array([rirs[idx, 3, win].sum(), rirs[idx, 1, win].sum(), rirs[idx, 2, win].sum()])
            vec_est /= max(np.linalg.norm(vec_est), 1e-12)
            vec_true = srcs[idx] - recs[idx]
            vec_true /= np.linalg.norm(vec_true)
            doa_err = math.degrees(math.acos(float(np.clip(np.dot(vec_est, vec_true), -1.0, 1.0))))
            print(f"  {label}: RT60={rt60:.3f}s | FOA ACN/SN3D DOA error={doa_err:.2f} deg")
        else:
            print(f"  {label}: RT60={rt60:.3f}s | peak={np.max(np.abs(w)):.4e}")


if __name__ == "__main__":
    main()

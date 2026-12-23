import time
import numpy as np
import pyroomacoustics as pra


def run_pyroomacoustics_ism(
    room_dim: list[float],
    src_pos: list[float],
    mic_pos: list[float],
    fs: int,
    absorption: float,
    max_order: int = 12,
) -> tuple[float, np.ndarray]:
    t0 = time.perf_counter()
    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=pra.Material(absorption),
        max_order=max_order,
        ray_tracing=False,
        air_absorption=False,
    )
    room.add_source(src_pos)
    room.add_microphone(mic_pos)
    room.compute_rir()
    rir = room.rir[0][0].copy()
    elapsed = time.perf_counter() - t0
    return elapsed, rir


def run_pyroomacoustics_hybrid(
    room_dim: list[float],
    src_pos: list[float],
    mic_pos: list[float],
    fs: int,
    absorption: float,
    scattering: float = 0.15,
    max_order: int = 4,
    n_rays: int = 50000,
) -> tuple[float, np.ndarray]:
    t0 = time.perf_counter()
    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=pra.Material(energy_absorption=absorption, scattering=scattering),
        max_order=max_order,
        ray_tracing=True,
        air_absorption=False,
    )
    room.set_ray_tracing(n_rays=n_rays, receiver_radius=0.5, time_thres=1.0)
    room.add_source(src_pos)
    room.add_microphone(mic_pos)
    room.compute_rir()
    rir = room.rir[0][0].copy()
    elapsed = time.perf_counter() - t0
    return elapsed, rir

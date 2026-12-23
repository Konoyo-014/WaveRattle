import time
import numpy as np
import torch
import torch.nn as nn


class PodDeepONet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, rank: int, n_pts: int):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, rank * 2),
        )
        self.register_buffer("pod_real", torch.zeros(rank, n_pts))
        self.register_buffer("pod_imag", torch.zeros(rank, n_pts))
        self.register_buffer("mean_real", torch.zeros(n_pts))
        self.register_buffer("mean_imag", torch.zeros(n_pts))

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coeff = self.branch(params)
        r = coeff.shape[-1] // 2
        cr = coeff[..., :r]
        ci = coeff[..., r:]
        pr = cr @ self.pod_real + self.mean_real
        pi = ci @ self.pod_imag + self.mean_imag
        return pr, pi


class HergNetPlaneWave(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_waves: int, dirs: torch.Tensor):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_waves * 2),
        )
        self.register_buffer("dirs", dirs)

    def forward(self, params: torch.Tensor, k: torch.Tensor, pts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coeff = self.net(params)
        m = self.dirs.shape[0]
        ar = coeff[..., :m]
        ai = coeff[..., m:]
        phase = k[:, None, None] * (self.dirs[None, :, :] @ pts.T[None, :, :])
        c = torch.cos(phase)
        s = torch.sin(phase)
        pr = torch.einsum("bm,bmp->bp", ar, c) - torch.einsum("bm,bmp->bp", ai, s)
        pi = torch.einsum("bm,bmp->bp", ar, s) + torch.einsum("bm,bmp->bp", ai, c)
        return pr, pi


def benchmark_torch_surrogate(
    model: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    iters: int = 200,
    device: str = "cpu",
) -> float:
    model = model.to(device).eval()
    dev_inputs = tuple(x.to(device) for x in inputs)
    with torch.inference_mode():
        for _ in range(20):
            _ = model(*dev_inputs)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(*dev_inputs)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        elapsed = (time.perf_counter() - t0) / iters
    return elapsed

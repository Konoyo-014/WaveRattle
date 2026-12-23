from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"


def compute_wavefield(width: int = 1280, height: int = 440) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(-3.2, 3.2, width)
    y = np.linspace(-1.1, 1.1, height)
    X, Y = np.meshgrid(x, y)

    # Multi-source acoustic interference shifted right so left wordmark has clean breathing room
    sources = [
        (1.35, 0.02, 13.5, 0.90, 0.0),
        (2.05, 0.42, 11.2, 0.65, 1.1),
        (1.92, -0.45, 15.8, 0.55, 2.3),
        (0.70, -0.25, 9.5, 0.42, 0.7),
    ]
    field = np.zeros_like(X)
    for sx, sy, k, amp, phase in sources:
        r = np.sqrt((X - sx) ** 2 + (Y - sy) ** 2) + 0.08
        atten = np.exp(-0.32 * r) / np.sqrt(r)
        field += amp * atten * np.cos(k * r - phase)

    # Soft vignette emphasizing right-side wavefield and keeping left title crystal-clear
    right_mask = 0.16 + 0.84 / (1.0 + np.exp(-2.1 * (X + 0.15)))
    field = field * right_mask
    norm = field / (np.max(np.abs(field)) + 1e-12)
    return X, Y, norm


def build_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "waverattle",
        [
            (0.00, "#0b1120"),
            (0.24, "#0f2942"),
            (0.42, "#0d9488"),
            (0.50, "#0b1120"),
            (0.62, "#1e3a5f"),
            (0.78, "#22d3ee"),
            (0.92, "#fbbf24"),
            (1.00, "#fef3c7"),
        ],
    )


def render_banner() -> None:
    w, h = 1280, 440
    dpi = 160
    X, Y, field = compute_wavefield(w, h)
    cmap = build_cmap()

    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0b1120")
    ax.imshow(field, extent=[-3.2, 3.2, -1.1, 1.1], origin="lower", cmap=cmap, vmin=-0.95, vmax=0.95, aspect="auto", alpha=0.82)

    levels = np.linspace(-0.78, 0.78, 15)
    ax.contour(X, Y, field, levels=levels, colors="#38bdf8", linewidths=0.45, alpha=0.32)

    # Subtle glowing horizontal accent bar
    ax.plot([-2.86, -2.02], [-0.46, -0.46], color="#22d3ee", lw=2.2, solid_capstyle="round")
    ax.plot([-1.95, -1.62], [-0.46, -0.46], color="#f59e0b", lw=2.2, solid_capstyle="round")

    # Wordmark & subtitle
    title = ax.text(
        -2.86, 0.14, "WaveRattle",
        fontsize=38, fontweight="bold", color="#f8fafc",
        family="DejaVu Sans", va="center", ha="left",
    )
    title.set_path_effects([pe.withStroke(linewidth=3, foreground="#0b1120", alpha=0.6)])

    ax.text(
        -2.85, -0.22, "Formally Verified Multiphysics Acoustic Engine",
        fontsize=12.5, color="#cbd5e1", family="DejaVu Sans", va="center", ha="left",
    )
    ax.text(
        -2.85, -0.66, "FDTD  ·  3D FEM/BEM  ·  DGTD  ·  Hybrid Ray/BTM  ·  CUDA/cuDSS  ·  Rattle/AnTT",
        fontsize=8.6, color="#94a3b8", family="DejaVu Sans", va="center", ha="left",
    )

    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-1.1, 1.1)
    ax.axis("off")

    out = ASSETS_DIR / "banner.png"
    fig.savefig(out, dpi=dpi, facecolor="#0b1120")
    plt.close(fig)
    print("Saved", out)


def render_social_preview() -> None:
    w, h = 1280, 640
    dpi = 160
    X, Y, field = compute_wavefield(w, h)
    cmap = build_cmap()

    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="#0b1120")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0b1120")
    ax.imshow(field, extent=[-3.2, 3.2, -1.6, 1.6], origin="lower", cmap=cmap, vmin=-0.95, vmax=0.95, aspect="auto", alpha=0.80)

    levels = np.linspace(-0.78, 0.78, 17)
    ax.contour(X, Y * 1.45, field, levels=levels, colors="#38bdf8", linewidths=0.5, alpha=0.30)

    ax.plot([-2.82, -1.80], [-0.52, -0.52], color="#22d3ee", lw=2.8, solid_capstyle="round")
    ax.plot([-1.71, -1.32], [-0.52, -0.52], color="#f59e0b", lw=2.8, solid_capstyle="round")

    title = ax.text(
        -2.82, 0.34, "WaveRattle",
        fontsize=44, fontweight="bold", color="#f8fafc",
        family="DejaVu Sans", va="center", ha="left",
    )
    title.set_path_effects([pe.withStroke(linewidth=3.5, foreground="#0b1120", alpha=0.65)])

    ax.text(
        -2.81, -0.14, "Formally Verified Multiphysics Acoustic Engine",
        fontsize=15.0, fontweight="medium", color="#e2e8f0",
        family="DejaVu Sans", va="center", ha="left",
    )
    ax.text(
        -2.81, -0.82, "FDTD  ·  3D FEM/BEM  ·  DGTD  ·  Hybrid Ray/BTM  ·  CUDA/cuDSS  ·  Rattle",
        fontsize=10.5, color="#94a3b8", family="DejaVu Sans", va="center", ha="left",
    )

    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-1.6, 1.6)
    ax.axis("off")

    out = ASSETS_DIR / "social_preview.png"
    fig.savefig(out, dpi=dpi, facecolor="#0b1120")
    plt.close(fig)
    print("Saved", out)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if "--social-only" not in sys.argv:
        render_banner()
    render_social_preview()


if __name__ == "__main__":
    main()

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
P1_DIR = os.environ.get(
    "P1_OUT_ROOT",
    str(REPO_ROOT / "benchmarks" / "results" / "hrtf"),
)
P2_DIR = os.environ.get(
    "P2_OUT_ROOT",
    str(REPO_ROOT / "benchmarks" / "results" / "spatial_rir"),
)
FIG_DIR = os.environ.get(
    "FIG_OUT_ROOT",
    str(REPO_ROOT / "benchmarks" / "results" / "figures"),
)

plt.rcParams.update({
    "figure.dpi": 180,
    "savefig.dpi": 180,
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def compute_edc_db(rir: np.ndarray) -> np.ndarray:
    e = np.cumsum((rir[::-1].astype(np.float64)) ** 2)[::-1]
    e = np.maximum(e, 1e-18)
    return 10.0 * np.log10(e / np.max(e))


def make_fig1(p1_sum: dict) -> None:
    d = np.load(os.path.join(P1_DIR, "pp1_hrtf_data.npz"))
    verts = d["verts"]
    faces = d["faces"]
    cens = np.mean(verts[faces], axis=1)
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.1))
    left_mask = cens[:, 1] > 0.04
    cx, cz = cens[left_mask, 0] * 100.0, cens[left_mask, 2] * 100.0

    sc0 = axes[0].scatter(cens[:, 0] * 100.0, cens[:, 2] * 100.0, c=cens[:, 1] * 100.0, s=1.0, cmap="coolwarm", rasterized=True)
    axes[0].scatter([d["left_xyz"][0] * 100.0], [d["left_xyz"][2] * 100.0], c="lime", s=45, edgecolor="black", label="Ear-canal source")
    axes[0].set_title(f"HUTUBS pp1 ({len(faces)} tris)\nLateral Geometry (cm)")
    axes[0].set_xlabel("X Front-Back (cm)")
    axes[0].set_ylabel("Z Up-Down (cm)")
    axes[0].set_aspect("equal")
    axes[0].legend(loc="lower left", fontsize=8)
    plt.colorbar(sc0, ax=axes[0], shrink=0.78, label="Y (cm)")

    for ax, key, title in zip(
        axes[1:],
        ["wf_db_4k", "wf_db_8k", "wf_db_12k"],
        ["Pinna Wavefield @ 4 kHz", "Pinna Wavefield @ 8 kHz", "Pinna Wavefield @ 12 kHz"],
    ):
        vals = d[key][left_mask]
        vmin, vmax = np.percentile(vals, 5), np.percentile(vals, 99)
        sc = ax.scatter(cx, cz, c=vals, s=2.6, cmap="magma", vmin=vmin, vmax=vmax, rasterized=True)
        ax.set_xlim(-6.5, 6.5)
        ax.set_ylim(-6.5, 6.5)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("X (cm)")
        ax.set_ylabel("Z (cm)")
        plt.colorbar(sc, ax=ax, shrink=0.78, label="SPL (dB rel.)")

    fig.suptitle("Personalized 3D HRTF: Human Head & Pinna Mesh and BEM Surface Wavefields (HUTUBS pp1)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_hrtf_ear_mesh_and_wavefield.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig2(p1_sum: dict) -> None:
    dc = np.load(os.path.join(P1_DIR, "pp1_solvers_compare.npz"))
    freqs = dc["freqs"] / 1000.0
    dirs = dc["dirs_sph"]
    f_fft = np.fft.rfftfreq(dc["ir_meas_l"].shape[1], d=1.0 / 44100.0) / 1000.0

    def get_db_curve(idx: int, ear: str = "l"):
        hl_cu = dc[f"h{ear}_cuda"][idx]
        hl_nc = dc[f"h{ear}_nc"][idx]
        m_ir = dc[f"ir_meas_{ear}"][idx]
        s_ir = dc[f"ir_sim_{ear}"][idx]
        m_mag = np.interp(freqs, f_fft, np.abs(np.fft.rfft(m_ir)))
        s_mag = np.interp(freqs, f_fft, np.abs(np.fft.rfft(s_ir)))
        cal = (freqs >= 0.5) & (freqs <= 4.0)
        g_cu = np.median(m_mag[cal]) / max(np.median(np.abs(hl_cu[cal])), 1e-12)
        g_nc = np.median(m_mag[cal]) / max(np.median(np.abs(hl_nc[cal])), 1e-12)
        g_s = np.median(m_mag[cal]) / max(np.median(s_mag[cal]), 1e-12)
        return (
            20 * np.log10(np.maximum(m_mag, 1e-6)),
            20 * np.log10(np.maximum(s_mag * g_s, 1e-6)),
            20 * np.log10(np.maximum(np.abs(hl_cu) * g_cu, 1e-6)),
            20 * np.log10(np.maximum(np.abs(hl_nc) * g_nc, 1e-6)),
        )

    idx_front = int(np.argmin(np.abs(dirs[:, 0] - 0.0) + np.abs(dirs[:, 1] - 0.0)))
    idx_left = int(np.argmin(np.abs(dirs[:, 0] - 90.0) + np.abs(dirs[:, 1] - 0.0)))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    for ax, idx, ttl in zip(axes[:2], [idx_front, idx_left], ["Front (Az=0 deg, El=0 deg) Left Ear", "Ipsilateral (Az=90 deg, El=0 deg) Left Ear"]):
        dm, ds, dcu, dnc = get_db_curve(idx, "l")
        ax.plot(freqs, dm, color="black", lw=2.0, label="HUTUBS Measured (Anechoic)")
        ax.plot(freqs, ds, color="#7f8c8d", lw=1.4, ls="--", label="HUTUBS Official Sim")
        ax.plot(freqs, dnc, color="#e67e22", lw=1.6, ls="-.", label="Mesh2HRTF / NumCalc (64C)")
        ax.plot(freqs, dcu, color="#1f77b4", lw=1.8, label="WaveRattle (GPU BEM)")
        ax.set_xlim(0.16, 16.0)
        ax.set_xlabel("Frequency (kHz)")
        ax.set_ylabel("Magnitude (dB rel.)")
        ax.set_title(ttl)
        ax.legend(fontsize=7.8)

    subs = list(p1_sum["subjects"].keys())
    x = np.arange(len(subs))
    w = 0.25
    sd_cu = [p1_sum["subjects"][s]["solvers"]["waverattle_cuda"]["vs_measured"]["sd_broadband_db"] for s in subs]
    sd_pinna = [p1_sum["subjects"][s]["solvers"]["waverattle_cuda"]["vs_measured"]["sd_pinna_4_14k_db"] for s in subs]
    sd_hsim = [p1_sum["subjects"][s]["hutubs_sim_vs_meas"]["sd_broadband_db"] for s in subs]

    axes[2].bar(x - w, sd_hsim, width=w, color="#95a5a6", label="HUTUBS Official Sim (BB SD)")
    axes[2].bar(x, sd_cu, width=w, color="#1f77b4", label="WaveRattle GPU (BB SD)")
    axes[2].bar(x + w, sd_pinna, width=w, color="#2ecc71", label="WaveRattle GPU (4-14 kHz)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(subs)
    axes[2].set_ylabel("Spectral Distortion vs Measured (dB)")
    axes[2].set_title("4 HUTUBS Subjects Accuracy Summary")
    axes[2].legend(fontsize=7.8)

    fig.suptitle("Personalized 3D HRTF: Frequency Response & Spectral Distortion vs. Anechoic Measurements", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_hrtf_accuracy_curves.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig3(p1_sum: dict) -> None:
    pp1 = p1_sum["subjects"]["pp1"]["solvers"]
    labels = ["WaveRattle\n(GPU)", "WaveRattle\n(CPU 64C)", "NumCalc\n(64C adapt)", "Bempp-cl\n(OpenCL GPU*)"]
    times = [
        pp1["waverattle_cuda"]["wall_s"],
        pp1["waverattle_cpu_64c"]["wall_s"],
        pp1["numcalc_64core"]["wall_s_100freq_dual_ear"],
        pp1["bempp_cl_opencl_gpu"]["projected_100freq_dual_ear_s"],
    ]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    bars = axes[0].bar(labels, times, color=colors)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Wall-Clock Time (s, log scale)")
    axes[0].set_title("pp1 (14k tris, 100 freqs x 2 ears; *10-freq proj.)")
    for b, t in zip(bars, times):
        axes[0].text(b.get_x() + b.get_width() / 2, t * 1.15, f"{t:.1f}s", ha="center", va="bottom", fontsize=8.5)

    sc = p1_sum["mesh_scaling"]
    n_f = [r["actual_faces"] / 1000.0 for r in sc]
    axes[1].plot(n_f, [r["waverattle_cuda_s_per_freq_dual"] for r in sc], "o-", color="#1f77b4", lw=2.0, label="WaveRattle (GPU)")
    axes[1].plot(n_f, [r["waverattle_cpu_64c_s_per_freq_dual"] for r in sc], "s-", color="#2ca02c", lw=2.0, label="WaveRattle (CPU 64C)")
    nc_x = [r["actual_faces"] / 1000.0 for r in sc if r.get("numcalc_64c_s_per_freq_dual") is not None]
    nc_y = [r["numcalc_64c_s_per_freq_dual"] for r in sc if r.get("numcalc_64c_s_per_freq_dual") is not None]
    if nc_x:
        axes[1].plot(nc_x, nc_y, "^--", color="#ff7f0e", lw=1.8, label="NumCalc (adapt, 3 freqs)")
    bm_x = [r["actual_faces"] / 1000.0 for r in sc if r.get("bempp_cl_opencl_gpu_s_per_freq_dual") is not None]
    bm_y = [r["bempp_cl_opencl_gpu_s_per_freq_dual"] for r in sc if r.get("bempp_cl_opencl_gpu_s_per_freq_dual") is not None]
    if bm_x:
        axes[1].plot(bm_x, bm_y, "D:", color="#9467bd", lw=1.8, label="Bempp-cl (OpenCL GPU)")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Triangle Count (thousands)")
    axes[1].set_ylabel("Seconds / Frequency (dual-ear, log)")
    axes[1].set_title("BEM Mesh-Size Scaling (2k - 20k tris)")
    axes[1].legend(fontsize=8)

    fig.suptitle("Personalized 3D HRTF: Solver Runtime Comparison & Mesh-Size Scaling (2k–20k Tris)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_hrtf_speedup_and_scaling.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig4(p2_sum: dict) -> None:
    d = np.load(os.path.join(P2_DIR, "apartments_sample_rirs.npz"))
    fs = int(d["fs"])
    verts = d["verts"]
    faces = d["faces"]
    cens = np.mean(verts[faces], axis=1)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    sc = axes[0].scatter(cens[:, 0], cens[:, 1], c=cens[:, 2], s=0.6, cmap="viridis", rasterized=True)
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("X (m)")
    axes[0].set_ylabel("Y (m)")
    axes[0].set_title(f"Apartments_idx_34 ({len(faces):,} tris)\nTop-Down Plan View")
    plt.colorbar(sc, ax=axes[0], shrink=0.8, label="Height Z (m)")

    t = np.arange(len(d["ref_rir"])) / fs * 1000.0
    axes[1].plot(t[:4000], d["ref_rir"][:4000] / (np.max(np.abs(d["ref_rir"])) + 1e-12), color="black", alpha=0.85, lw=0.9, label="Treble Hybrid-Wave Ref")
    axes[1].plot(t[:4000], d["wr_cuda_rir"][:4000] / (np.max(np.abs(d["wr_cuda_rir"])) + 1e-12), color="#1f77b4", alpha=0.75, lw=0.9, label="WaveRattle Hybrid (GPU)")
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("Normalized Pressure")
    axes[1].set_title("Early RIR Waveform Comparison")
    axes[1].legend(fontsize=8)

    for arr, lbl, col, ls in [
        (d["ref_rir"], "Treble Hybrid-Wave Ref", "black", "-"),
        (d["wr_cuda_rir"], "WaveRattle Hybrid (GPU)", "#1f77b4", "-"),
        (d["sa_rir"], "Steam Audio Embree (64C)", "#ff7f0e", "--"),
        (d["gr_rir"], "gpuRIR (Shoebox)", "#d62728", ":"),
    ]:
        edc = compute_edc_db(arr)
        tt = np.arange(len(edc)) / fs
        axes[2].plot(tt, edc, color=col, ls=ls, lw=1.7, label=lbl)
    axes[2].set_xlim(0.0, 0.9)
    axes[2].set_ylim(-55, 2)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Energy Decay Curve (dB)")
    axes[2].set_title("Schroeder EDC Comparison")
    axes[2].legend(fontsize=8)

    fig.suptitle("Furnished Multi-Room Acoustics: Apartments_idx_34 Geometry, Early RIR & Schroeder EDC", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_room_mesh_and_rir_comparison.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig5(p2_sum: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    sc_s = p2_sum["2a_tau_srir"]["sc203"]["solvers"]
    sa_s = p2_sum["2a_tau_srir"]["sa203"]["solvers"]
    order_2a = ["waverattle_gpu", "waverattle_cpu_64c", "steam_audio_embree_64c", "pygsound_32c", "pyroomacoustics", "gpurir_shoebox"]
    label_map = {
        "waverattle_gpu": "WR (GPU)",
        "waverattle_cpu_64c": "WR (CPU 64C)",
        "steam_audio_embree_64c": "Steam Audio\n(Embree 64C)",
        "pygsound_32c": "PyGSound\n(32C)",
        "pyroomacoustics": "PRA",
        "gpurir_shoebox": "gpuRIR\n(Shoebox)",
    }
    x = np.arange(len(order_2a))
    w = 0.36

    axes[0].bar(x - w / 2, [sc_s[k]["rt60_err_pct"] for k in order_2a], width=w, color="#1f77b4", label="SC203 (Measured)")
    axes[0].bar(x + w / 2, [sa_s[k]["rt60_err_pct"] for k in order_2a], width=w, color="#ff7f0e", label="SA203 Sloped (Measured)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([label_map[k] for k in order_2a], rotation=28, ha="right", fontsize=7.8)
    axes[0].set_ylabel("RT60 / T30 MAE (%)")
    axes[0].set_title("TAU-SRIR Real Rooms: RT60 Error")
    axes[0].legend(fontsize=8)

    axes[1].bar(x - w / 2, [sc_s[k]["c50_err_db"] for k in order_2a], width=w, color="#1f77b4", label="SC203 (Measured)")
    axes[1].bar(x + w / 2, [sa_s[k]["c50_err_db"] for k in order_2a], width=w, color="#ff7f0e", label="SA203 Sloped (Measured)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([label_map[k] for k in order_2a], rotation=28, ha="right", fontsize=7.8)
    axes[1].set_ylabel("C50 Clarity MAE (dB)")
    axes[1].set_title("TAU-SRIR Real Rooms: C50 Error")
    axes[1].legend(fontsize=8)

    apt_entry = p2_sum["2b_50k_rooms"]["Apartments/Apartments_idx_34"]
    apt = apt_entry["solvers"]
    s2b = ["waverattle_gpu", "waverattle_cpu_64c", "steam_audio_embree_64c", "pygsound_32c", "gpurir_shoebox"]
    n2b = [label_map[k] for k in s2b]
    x2 = np.arange(len(s2b))
    axes[2].bar(x2 - w / 2, [apt[k]["drr_err_db"] for k in s2b], width=w, color="#2ca02c", label="All Pairs DRR MAE")
    nlos_vals = [apt[k]["nlos_drr_err_db"] or 0.0 for k in s2b]
    axes[2].bar(x2 + w / 2, nlos_vals, width=w, color="#d62728", label="Non-LOS DRR MAE")
    axes[2].set_xticks(x2)
    axes[2].set_xticklabels(n2b, rotation=28, ha="right", fontsize=7.8)
    axes[2].set_ylabel("DRR MAE (dB)")
    axes[2].set_title(f"Apartments {apt_entry['faces']/1000:.1f}k tris: All vs Non-LOS")
    axes[2].legend(fontsize=8)

    fig.suptitle("Room Acoustics Accuracy (ISO 3382-1): Measured Rooms & Complex Furnished Meshes", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_room_iso3382_accuracy.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig6(p2_sum: dict) -> None:
    tp = p2_sum["2c_throughput_50k"]
    labels = [
        "WaveRattle\n(GPU Hybrid)",
        "WaveRattle\n(CPU 64C)",
        "Steam Audio\n(Embree 64C)",
        "PyGSound\n(32C batched)",
        "PRA\n(RT-only)",
        "gpuRIR\n(Shoebox*)",
    ]
    rates = [
        tp["waverattle_gpu_rirs_per_s"],
        tp["waverattle_cpu_64c_rirs_per_s"],
        tp["steam_audio_embree_64c_rirs_per_s"],
        tp["pygsound_32c_rirs_per_s"],
        tp["pyroomacoustics_rt_rirs_per_s"],
        tp["gpurir_shoebox_rirs_per_s"],
    ]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728", "#7f8c8d"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))
    bars = axes[0].bar(labels, rates, color=colors)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Throughput (Full Audio RIRs / s, log scale)")
    axes[0].set_title(f"{tp['n_tris']:,}-tri Office_idx_2 (50k E2E; *6-wall shoebox)")
    axes[0].tick_params(axis="x", labelsize=8.0)
    for b, r in zip(bars, rates):
        if r > 0:
            axes[0].text(b.get_x() + b.get_width() / 2, r * 1.15, f"{r:.1f}", ha="center", va="bottom", fontsize=8.5)

    ts = p2_sum["2c_tri_scaling"]
    nt = [r["actual_tris"] for r in ts]
    axes[1].plot(nt, [r["waverattle_gpu_rirs_per_s"] for r in ts], "o-", color="#1f77b4", lw=2.0, label="WaveRattle (GPU Hybrid)")
    axes[1].plot(nt, [r["waverattle_cpu_64c_rirs_per_s"] for r in ts], "s-", color="#2ca02c", lw=2.0, label="WaveRattle (CPU 64C)")
    axes[1].plot(nt, [r["steam_audio_embree_64c_rirs_per_s"] for r in ts], "^--", color="#ff7f0e", lw=1.8, label="Steam Audio (Embree 64C)")
    axes[1].plot(nt, [r["pygsound_32c_rirs_per_s"] for r in ts], "D:", color="#9467bd", lw=1.8, label="PyGSound (32C batched)")
    pra_x = [r["actual_tris"] for r in ts if r.get("pyroomacoustics_rt_rirs_per_s") is not None]
    pra_y = [r["pyroomacoustics_rt_rirs_per_s"] for r in ts if r.get("pyroomacoustics_rt_rirs_per_s") is not None]
    if pra_x:
        axes[1].plot(pra_x, pra_y, "x-.", color="#d62728", lw=1.8, label="pyroomacoustics (RT-only)")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Room Mesh Triangle Count (log)")
    axes[1].set_ylabel("Throughput (Full Audio RIRs / s, log)")
    axes[1].set_title(f"Mesh-Complexity Scaling ({min(nt)} -> {max(nt)/1000:.1f}k tris)")
    axes[1].legend(fontsize=7.8)

    fig.suptitle("50,000 Full-Audio Hybrid-Wave RIR Throughput & Mesh-Complexity Scaling", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_spatial50k_throughput_speedup.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(os.path.join(P1_DIR, "summary.json")) as f:
        p1_sum = json.load(f)
    with open(os.path.join(P2_DIR, "summary.json")) as f:
        p2_sum = json.load(f)
    make_fig1(p1_sum)
    make_fig2(p1_sum)
    make_fig3(p1_sum)
    make_fig4(p2_sum)
    make_fig5(p2_sum)
    make_fig6(p2_sum)
    print("ALL_6_FIGURES_GENERATED in", FIG_DIR)


if __name__ == "__main__":
    main()

<div align="center">

<img src="assets/banner.png" alt="WaveRattle — 形式化验证的多物理场声学计算引擎" width="100%" />

<h3>统一的高性能多物理场声学计算引擎 &nbsp;·&nbsp; 全波 FDTD、三维 FEM/BEM、混合射线绕射与 Rattle 形式化验证</h3>

<p>
  <a href="https://github.com/Konoyo-014/WaveRattle/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-0ea5e9.svg" alt="Release v0.1.0" /></a>
  <a href="https://github.com/Konoyo-014/WaveRattle/actions/workflows/ci.yml"><img src="https://github.com/Konoyo-014/WaveRattle/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://konoyo-014.github.io/WaveRattle/"><img src="https://img.shields.io/badge/在线试听-双耳空间音频演示-f59e0b.svg" alt="Live Demo" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-blue.svg" alt="Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg" alt="C++17" />
  <img src="https://img.shields.io/badge/CUDA-12.x%20%2B%20cuDSS-76B900.svg" alt="CUDA + cuDSS" />
  <a href="docs/VERIFICATION.md"><img src="https://img.shields.io/badge/verified-Rattle%20%2F%20AnTT-6f42c1.svg" alt="Rattle / AnTT" /></a>
</p>

<p>
  <a href="#核心亮点">核心亮点</a> ·
  <a href="#同类软件能力对比">能力对比</a> ·
  <a href="#真实数据实测">真实数据实测</a> ·
  <a href="https://konoyo-014.github.io/WaveRattle/">在线试听</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#形式化验证范围">形式化验证</a> ·
  <a href="README.md">English</a>
</p>

</div>

---

**WaveRattle** 是一个开源的多物理场声学计算引擎，结合了 **Rattle / AnTT** 形式化验证工具链、**AVX-512 / AVX2 + OpenMP** 处理器内核与 **CUDA + `cuDSS`** 显卡加速。通过统一的 Python 类 `WaveRattle`，即可完成个性化三维耳廓 HRTF 边界元建模、五万条量级带家具房间混合波动空间音频生成、十万级自由度三维 Helmholtz 有限元以及多物理场耦合仿真。

## 核心亮点

- **`13.27 s` 端到端生成 `50,000` 条完整音频混合波动 RIR（`3,766.9 RIR/s`）**：在 `54,784` 面片的真实办公室（`Office_idx_2`）中启用 350 Hz 以下三维波动 FDTD、8 频带 BVH 射线追踪（`4,096` 条射线、`48` 次反射）、凸棱边 BTM 绕射与零相位分频，比 Steam Audio Embree 64 核快 **5.4 倍**，比 PyGSound 32 核快 **74.3 倍**，比 `pyroomacoustics` 快 **5,238 倍**。
- **复杂带家具真实房间混响时间精度排名第一**：在 `129,500` 面片的多房间公寓 `Apartments_idx_34` 上，`RT60` 误差低至 **`11.06%`**（耗时 **`0.377 s`**）；在 `54,784` 面片的 `Office_idx_2` 上为 **`16.45%`**（耗时 **`0.269 s`**），全面优于 Steam Audio（`38.04%` / `43.99%`）、PyGSound（`38.42%` / `46.74%`）与 `pyroomacoustics`（`13.61%` / `16.70%`）。
- **不到 5 分钟算完一张真人三维耳廓个性化 HRTF（`295.27 s`）**：在 14,000 面片 HUTUBS 真人头模上运行全波 FP64 Burton-Miller 3D BEM（160 Hz – 16 kHz 共 100 频点、440 方向），刚性圆球解析验证频谱畸变仅 **`0.141 dB`**，比 Mesh2HRTF / NumCalc 64 核（`783.95 s`）快 **2.66 倍**，比 Bempp-cl OpenCL A800（折算 `5,243.1 s`）快 **17.8 倍**。
- **完整多物理场求解与形式化验证内核**：涵盖 `103,823` 自由度 `cuDSS` 三维有限元（`1.865 s`）、`20,480` 面片 $\mathcal{H}$-矩阵 ACA 边界元（`ka = 10`，误差低于 `1%`）、DGTD、流固耦合振动声学、三维 Navier-Stokes 热粘性有限元、非均匀对流气动声学、Westervelt 非线性声学与 `.wrnn` 神经代理模型，并经过 **AnTT** 定理证明与 **21 项物理回归测试**验证。

## 同类软件能力对比

| 软件 | 任意复杂 3D 网格 | 低频波动 FDTD | 凸棱边绕射 BTM | 3D BEM HRTF | 3D FEM 与多物理场 | GPU 加速 | 形式化验证 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WaveRattle** | 支持 | 支持 | 支持 | 支持 | 支持 | CUDA + `cuDSS` | Rattle / AnTT |
| `pyroomacoustics` | 受限（较慢） | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| Steam Audio (Embree) | 支持 | 不支持 | 不支持 | 不支持 | 不支持 | OpenCL* | 不支持 |
| PyGSound | 支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 | 不支持 |
| `gpuRIR` | 仅 6 面空鞋盒 | 不支持 | 不支持 | 不支持 | 不支持 | CUDA | 不支持 |
| Mesh2HRTF / NumCalc | 支持 | 不支持 | 不支持 | 支持 | 不支持 | 不支持 | 不支持 |
| Bempp-cl | 支持 | 不支持 | 不支持 | 支持 | 部分支持 | OpenCL | 不支持 |

<small>*在当前测试机的 NVIDIA A800 OpenCL 驱动下，Steam Audio 的 RadeonRays 后端无法初始化设备列表，因此采用其可运行的最佳后端 Embree v4.04（64 核 AVX-512）。</small>

---

## 在线双耳空间音频试听

我们将 WaveRattle 在 `54,784` 面片真实办公室中算出的 `ACN/SN3D` 一阶 Ambisonics 混合波动房间脉冲响应，投射到 WaveRattle 计算的 HUTUBS `pp1` 个性化三维 HRTF（`.sofa`）上，生成可直接佩戴耳机 A/B 对比试听的双耳演示音频：

**[打开 GitHub Pages 在线试听页面 →](https://konoyo-014.github.io/WaveRattle/)**

---

## 真实数据实测

### 真实人体头耳三维扫描与个性化 HRTF（HUTUBS）

测试硬件：Intel Xeon Platinum 8336C（64 核）+ NVIDIA A800 80GB PCIe；对比柏林工业大学 HUTUBS 无响室真人实测数据（14,000 面片、100 频点、440 方向）。

![个性化 3D HRTF：HUTUBS pp1 头部与耳廓网格及 4/8/12 kHz 表面声压波场](benchmarks/results/figures/fig1_hrtf_ear_mesh_and_wavefield.png)
![个性化 3D HRTF：频响曲线对比与四受试者频谱畸变汇总](benchmarks/results/figures/fig2_hrtf_accuracy_curves.png)

| 测试对象 | 求解器 | 耗时 (s) | 宽带 SD (dB) | 水平面 ITD 误差 (μs) | 相对基线提速 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 刚性圆球（5,120 面片，8 频点） | **WaveRattle (GPU)** | **0.643** | **0.141** | — | 相比 NumCalc **8.9×**，相比 Bempp-cl **97.5×** |
| `pp1`（14,000 面片，100 频点） | **WaveRattle (GPU)** | **295.27** | 7.20 | 29.3 | 相比 NumCalc 64C **2.66×**，相比 Bempp-cl **17.8×** |
| `pp1`（14,000 面片，100 频点） | **WaveRattle (CPU 64C)** | **379.43** | 7.20 | **26.1** | 相比 NumCalc 64C **2.07×** |
| `pp1`（14,000 面片，100 频点） | Mesh2HRTF / NumCalc（64C adapt） | 783.95 | 7.54 | 785.2 | 1.0× |
| `pp1`（14,000 面片，100 频点） | Bempp-cl（OpenCL A800，10 频点折算） | 5,243.1 | — | — | — |
| `pp16`（14,000 面片，100 频点） | **WaveRattle (GPU)** | **305.52** | **8.76** | **19.1** | HUTUBS 官方参考：9.01 dB / 22.6 μs |

### 复杂带家具房间与 50,000 条空间音频吞吐

全部房间与五万条批量任务统一使用**混合波动配置：350 Hz 以下三维 FDTD（`dx = 0.15 m`）+ 8 频带 BVH 射线追踪（`4,096` 条射线、`48` 次反射）+ 凸棱边 BTM 绕射 + 零相位分频**，输出完整 **FOA ACN/SN3D** 时域波形。

![Apartments_idx_34 平面几何、早期波形与 Schroeder 能量衰减曲线](benchmarks/results/figures/fig4_room_mesh_and_rir_comparison.png)
![50,000 条完整音频 RIR 吞吐率与三角形规模缩放曲线](benchmarks/results/figures/fig6_spatial50k_throughput_speedup.png)

| 测试任务 | WaveRattle (GPU) | WaveRattle (CPU 64C) | Steam Audio (Embree 64C) | PyGSound (32C) | `pyroomacoustics` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Apartments_idx_34`（129,500 面片）RT60 | **11.06%**（`0.377 s`） | 11.16%（`1.246 s`） | 38.04%（`0.429 s`） | 38.42%（`1.145 s`） | 13.61%（`59.19 s`，16 测点） |
| `Office_idx_2`（54,784 面片）RT60 | **16.45%**（`0.269 s`） | 16.58%（`1.090 s`） | 43.99%（`0.338 s`） | 46.74%（`1.102 s`） | 16.70%（`22.73 s`，16 测点） |
| `Office_idx_2` 50,000 条 RIR（100×500） | **3,766.9 RIR/s**（`13.27 s`） | 463.4 RIR/s（外推 `107.89 s`） | 695.5 RIR/s（外推 `71.90 s`） | 50.7 RIR/s（外推 `985.69 s`） | 0.72 RIR/s（外推 `69,521.3 s`） |

完整报告与复现方式见 [docs/BENCHMARKS_CN.md](docs/BENCHMARKS_CN.md)、[docs/SOLVER_BENCHMARKS.md](docs/SOLVER_BENCHMARKS.md) 与 [benchmarks/README.md](benchmarks/README.md)。

---

## 快速开始

依赖 C++17 编译器、CMake ≥ 3.18 与 Python ≥ 3.10。

```bash
git clone https://github.com/Konoyo-014/WaveRattle.git
cd WaveRattle

cmake -B build -DCMAKE_BUILD_TYPE=Release -DWAVERATTLE_SIMD=AVX2
cmake --build build -j
pip install -e ".[dev]"
python -m waverattle info
```

支持 AVX-512 的处理器可传入 `-DWAVERATTLE_SIMD=AVX512`；Apple Silicon 或通用平台可传入 `-DWAVERATTLE_SIMD=PORTABLE`。如需启用 NVIDIA 显卡与 `cuDSS` 加速：

```bash
bash scripts/build_cuda.sh
```

<details>
<summary><b>Rattle + Bazel 形式化验证编译（x86-64 Linux）</b></summary>

将 [anthropics/rattle](https://github.com/anthropics/rattle) 克隆至 `third_party/rattle`（或参考 `user.bazelrc.example` 配置 `user.bazelrc`），随后运行：

```bash
bazel build --define=kernel=avx512 //crates/waverattle:waverattle
bazel build --define=kernel=avx2   //crates/waverattle:waverattle
bazel test  --define=kernel=avx512 //crates/...
./bazel-bin/crates/waverattle/waverattle info
```

</details>

### 1. 混合波动房间脉冲响应与 FOA

```python
import numpy as np
from waverattle import WaveRattle, load_obj

verts, tris = load_obj("room.obj")
with WaveRattle() as eng:
    rirs, timing = eng.simulate_room_rirs(
        verts, tris,
        srcs=np.array([[2.0, 3.0, 1.5]], dtype=np.float32),
        recs=np.array([[4.5, 3.0, 1.5]], dtype=np.float32),
        mat_abs_8band=np.full((1, 8), 0.25, dtype=np.float32),
        mat_scat_8band=np.full((1, 8), 0.30, dtype=np.float32),
        fs=22050, duration_s=1.0, ambisonics_order=1,
        fdtd_dx=0.15, crossover_hz=350.0, use_gpu=eng.ping()["cuda_available"],
    )
print(rirs.shape, f"{timing['total_s']:.3f}s", timing["fdtd_grid"])
```

### 2. 互易三维 HRTF 边界元求解

```python
import numpy as np
from waverattle import WaveRattle, load_obj

verts, tris = load_obj("head.obj")
freqs = np.arange(500.0, 8001.0, 500.0, dtype=np.float32)
eval_pts = np.array([[1.47, 0.0, 0.0], [0.0, 1.47, 0.0]], dtype=np.float32)
with WaveRattle() as eng:
    hrtf, _, _, elapsed = eng.bem_hrtf(
        verts, tris, freqs, src_tri_groups=[[left_ear_tri], [right_ear_tri]],
        eval_pts=eval_pts, velocity_mode=True, normalize_hrtf=True,
        use_gpu=eng.ping()["cuda_available"],
    )
print(hrtf.shape, f"{elapsed:.3f}s")
```

三个无需下载外部数据集的独立示例脚本：
[`examples/01_room_hybrid_rir.py`](examples/01_room_hybrid_rir.py) ·
[`examples/02_sphere_hrtf_bem.py`](examples/02_sphere_hrtf_bem.py) ·
[`examples/03_multiphysics_fem_eigenmodes.py`](examples/03_multiphysics_fem_eigenmodes.py)

---

## 系统架构

```mermaid
flowchart LR
    Py["Python 接口<br/>(python/waverattle)"] --> IPC["二进制 IPC / 共享内存<br/>(waverattle serve)"]
    IPC --> RT["Rattle 验证模块<br/>(wave_spec / wave_core / wave_fdtd /<br/>wave_helmholtz / wave_geo / wave_surrogate)"]
    IPC --> CPU["C++17 处理器内核<br/>(AVX-512 / AVX2 + OpenMP)"]
    IPC --> GPU["CUDA + cuDSS 动态库<br/>(native/libwave_cuda.so)"]
    CPU --> Out["SOFA HRTF · FOA ACN/SN3D RIR ·<br/>BRIR WAV · VTK 声场"]
    GPU --> Out
```

## 形式化验证范围

WaveRattle 使用 **Rattle / AnTT** 对波动方程离散算子、CFL 能量稳定性、无源 Robin 阻抗耗散、几何反射能量界、浮点舍入误差界以及 AVX-512 掩膜汇编核函数（`crates/wave_avx512_asm`）进行机器检查证明。主二进制携带以三条外部公理（`wr_cuda_available`、`wr_cuda_cudss_available`、`wr_serve_binary_ipc`）为前提的条件判决。底层 C++17 与 CUDA/`cuDSS` 数值内核通过 `tests/` 中的 21 项物理回归测试验证。详情见 [docs/VERIFICATION.md](docs/VERIFICATION.md)。

## 文档导航

- [docs/API.md](docs/API.md) — Python 接口与物理坐标系约定
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — IPC 协议、共享内存与混合波动流水线
- [docs/VERIFICATION.md](docs/VERIFICATION.md) — Rattle / AnTT 定理、公理与验证边界
- [docs/BENCHMARKS_CN.md](docs/BENCHMARKS_CN.md) — 个性化 HRTF 与五万级空间音频实测报告
- [docs/SOLVER_BENCHMARKS.md](docs/SOLVER_BENCHMARKS.md) — 多物理场与核心算子实测报告
- [benchmarks/README.md](benchmarks/README.md) — 基准测试复现指南
- [CHANGELOG.md](CHANGELOG.md) — 版本更新记录

## 后续路线图（`v0.1.0` → `v0.2.0`）

- [ ] 内置耳廓区域自适应网格加密工具，进一步降低高频 HRTF 频谱畸变
- [ ] 支持按材质读取 `.mtl` / JSON 吸声与散射参数
- [ ] 内置标准 `SOFA` 文件导出接口
- [ ] 通过 GitHub Actions 自动构建预编译 Python 安装包（`pip install waverattle`）

## 已知边界

- 在接近 12 面长方体的规则空教室（例如 `TAU-SRIR_DB` `SC203`）上，`pyroomacoustics`（`12.53%` RT60 误差）与 Steam Audio（`0.45°` DOA 误差）表现略优；WaveRattle 的优势体现在含隔墙、家具和遮挡的复杂真实三维网格以及大规模批量生成场景。
- HUTUBS 统一简化为 14,000 面片（耳廓平均边长 `2.87 – 4.05 mm`），粗于数据集官方精细分区网格（约 `1.5 mm`）。
- 当前面向单机多核处理器与单卡 GPU 声学与振动声学仿真，暂不包含电磁场、大变形塑性力学、跨节点 MPI 集群与图形界面。

## 引用与协议

```bibtex
@software{you2026waverattle,
  title   = {WaveRattle: A Formally Verified, AVX-512 and CUDA/cuDSS-Accelerated Multiphysics Acoustic Engine},
  author  = {You, Yuhuan},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/Konoyo-014/WaveRattle}
}
```

本项目基于 [Apache License 2.0](LICENSE) 开源，第三方声明见 [NOTICE](NOTICE)。感谢 [Anthropic Rattle / AnTT](https://github.com/anthropics/rattle) 提供依赖类型形式化验证工具链与 `crates/wave_avx512_asm/` 的汇编验证范例。外部基准数据集（HUTUBS、TAU-SRIR_DB、Treble 演示场景）不随本仓库分发。

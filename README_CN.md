# WaveRattle v3.0

[English](README.md) | **简体中文**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/Konoyo-014/WaveRattle/actions/workflows/ci.yml/badge.svg)](https://github.com/Konoyo-014/WaveRattle/actions/workflows/ci.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](CMakeLists.txt)
[![CUDA](https://img.shields.io/badge/CUDA-12.x%20%2B%20cuDSS-76B900.svg)](scripts/build_cuda.sh)
[![Rattle](https://img.shields.io/badge/Verified-Rattle%20%2F%20AnTT-6f42c1.svg)](docs/VERIFICATION.md)

**WaveRattle** 是一个统一的多物理场声学计算引擎，结合了 **Rattle / AnTT** 形式化验证框架、**AVX-512 / AVX2 + OpenMP** 处理器内核以及 **CUDA + `cuDSS`** 显卡加速。它通过单一 Python 接口 `WaveRattle` 提供个性化三维 HRTF 边界元仿真、五万条量级混合波动空间音频生成、十万级自由度三维 Helmholtz 有限元、$O(N \log N)$ $\mathcal{H}$-矩阵 Burton-Miller 边界元与耦合多物理场求解能力。

```mermaid
flowchart LR
    Py["Python 接口<br/>(python/waverattle)"] --> IPC["二进制 IPC / 共享内存<br/>(waverattle serve)"]
    IPC --> RT["Rattle 验证模块<br/>(wave_spec / wave_core / wave_fdtd /<br/>wave_helmholtz / wave_geo / wave_surrogate)"]
    IPC --> CPU["C++17 处理器内核<br/>(AVX-512 / AVX2 + OpenMP)"]
    IPC --> GPU["CUDA + cuDSS 动态库<br/>(native/libwave_cuda.so)"]
    CPU --> Out["SOFA HRTF / FOA ACN-SN3D RIR /<br/>BRIR WAV / VTK 声场"]
    GPU --> Out
```

---

## 真实数据实测结果

### 项目一：真实人体头耳三维扫描 → 个性化 HRTF（HUTUBS）

WaveRattle 在柏林工业大学 **HUTUBS** 四位受试者（`pp1`、`pp3`、`pp12`、`pp16`）的 14,000 面片头模上运行全波 **FP64 Burton-Miller 3D BEM**（160 Hz – 16 kHz 共 100 个频率、440 个方向），并与无响室实测数据比较（测试硬件：Intel Xeon Platinum 8336C 64 核 + NVIDIA A800 80GB PCIe）。

![HUTUBS pp1 头部与耳廓网格及 4/8/12 kHz 表面声压波场](benchmarks/results/figures/fig1_hrtf_ear_mesh_and_wavefield.png)
![HUTUBS pp1 频响曲线对比与四受试者频谱畸变汇总](benchmarks/results/figures/fig2_hrtf_accuracy_curves.png)

| 测试对象 | 求解器 | 耗时 (s) | 宽带 SD (dB) | 水平面 ITD 误差 (μs) | 相对基线提速 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 刚性圆球（5,120 面片，8 频点） | **WaveRattle (GPU)** | **0.643** | **0.141** | — | 相比 NumCalc **8.9×**，相比 Bempp-cl **97.5×** |
| `pp1`（14,000 面片，100 频点） | **WaveRattle (GPU)** | **295.27** | 7.20 | 29.3 | 相比 NumCalc 64C **2.66×**，相比 Bempp-cl **17.8×** |
| `pp1`（14,000 面片，100 频点） | **WaveRattle (CPU 64C)** | **379.43** | 7.20 | **26.1** | 相比 NumCalc 64C **2.07×** |
| `pp1`（14,000 面片，100 频点） | Mesh2HRTF / NumCalc（64C，`-adapt_fmmlength`） | 783.95 | 7.54 | 785.2 | 1.0× |
| `pp1`（14,000 面片，100 频点） | Bempp-cl（OpenCL A800，10 频点折算） | 5,243.1 | — | — | — |
| `pp16`（14,000 面片，100 频点） | **WaveRattle (GPU)** | **305.52** | **8.76** | **19.1** | HUTUBS 官方参考：9.01 dB / 22.6 μs |

### 项目二：带家具真实房间与 50,000 条空间音频吞吐

WaveRattle 在全部房间与五万条批量任务中统一启用**混合波动配置：350 Hz 以下三维 FDTD（`dx = 0.15 m`）+ 350 Hz 以上 8 频带 BVH 射线追踪（`4,096` 条射线、`48` 次反射）+ 凸棱边 BTM 绕射 + 零相位分频滤波**，输出完整时域 **FOA ACN/SN3D** 音频波形。

![Apartments_idx_34 平面几何、早期波形与 Schroeder 能量衰减曲线](benchmarks/results/figures/fig4_room_mesh_and_rir_comparison.png)
![50,000 条完整音频 RIR 吞吐率与三角形规模缩放曲线](benchmarks/results/figures/fig6_spatial50k_throughput_speedup.png)

| 房间 / 吞吐任务 | WaveRattle (GPU) | WaveRattle (CPU 64C) | Steam Audio (Embree 64C) | PyGSound (32C) | pyroomacoustics |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Apartments_idx_34`（129,500 面片）RT60 误差 | **11.06%**（`0.377 s`） | 11.16%（`1.246 s`） | 38.04%（`0.429 s`） | 38.42%（`1.145 s`） | 13.61%（`59.19 s`，16 测点） |
| `Office_idx_2`（54,784 面片）RT60 误差 | **16.45%**（`0.269 s`） | 16.58%（`1.090 s`） | 43.99%（`0.338 s`） | 46.74%（`1.102 s`） | 16.70%（`22.73 s`，16 测点） |
| `Office_idx_2` 50,000 条完整音频 RIR | **3,766.9 RIR/s**（`13.27 s`） | 463.4 RIR/s（外推 `107.89 s`） | 695.5 RIR/s（外推 `71.90 s`） | 50.7 RIR/s（外推 `985.69 s`） | 0.72 RIR/s（外推 `69,521.3 s`） |

- 完整真实数据实测报告（含 `TAU-SRIR_DB` `SC203`/`SA203`、三角形规模缩放、`gpuRIR` 鞋盒参考与统一 BRIR 合成）：[docs/REAL_WORLD_BENCHMARK_REPORT.md](docs/REAL_WORLD_BENCHMARK_REPORT.md)
- 多物理场与核心算子测试报告（Intel Xeon Gold 6530 64 核 + NVIDIA GeForce RTX 5090 32GB）：[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)

---

## 求解能力

| 模块 | 支持算法与特性 |
| :--- | :--- |
| 时域波动（FDTD） | 7 点与 27 点 IWB 差分格式、非均匀介质、交错网格 CFS-CPML（边界反射抑制大于 `45 dB`）、Robin 阻抗、多极点 ADE、浸入式体素掩膜、显卡批量多接收点 FDTD |
| 频域有限元（FEM） | 任意 `.obj`/`.stl`/`.msh` 四面体网格剖分、P1/P2 Helmholtz 有限元、P2 各向异性 PML、三维腔体特征模态、基于显卡 `cuDSS` 的十万级自由度稀疏直接求解 |
| 边界元（BEM） | 全波 FP64 Burton-Miller 三维边界元（刚性圆球与真人耳廓 HRTF）、$O(N \log N)$ $\mathcal{H}$-矩阵 ACA 与块对角预条件 GMRES（已验证 `20,480` 面片、`ka = 10`） |
| 非结构化间断伽辽金 | 四面体 P1 节点 DGTD（5 级 LS-RK4 时间推进） |
| 几何与混合声学 | BVH8 SIMD 与 CUDA 射线追踪、虚声源法（ISM）、凸棱边 Svensson BTM 绕射、融合 350 Hz 零相位 FDTD+BVH 混合 RIR 流水线、ACN/SN3D Ambisonics |
| 多物理场耦合 | 流固耦合振动声学（FSI）、Stinson/Kirchhoff 与三维线性化 Navier-Stokes 热粘性有限元、均匀与非均匀剪切流对流气动声学、Westervelt 非线性声学 |
| 神经代理模型 | `.wrnn` 推理运行时，支持 `POD-DeepONet` 与 `HergNet`（AVX-512 与 CUDA 内核） |
| 网格与场量读写 | `.obj`、ASCII 与二进制 `.stl`、Gmsh `.msh` v2.2 与 v4.1、传统 ASCII `.vtk` 非结构化与表面声压波场 |

---

## 形式化验证范围

WaveRattle 使用 **Rattle / AnTT** 对波动方程离散算子、CFL 能量稳定性、无源 Robin 阻抗耗散、几何反射能量界、浮点舍入误差界以及 AVX-512 掩膜汇编核函数（`crates/wave_avx512_asm`）进行机器检查证明。主二进制 `//crates/waverattle:waverattle` 附带以三条外部公理（`wr_cuda_available`、`wr_cuda_cudss_available`、`wr_serve_binary_ipc`）为前提的条件判决。底层 C++17 与 CUDA/`cuDSS` 数值内核通过 `tests/` 中的 21 项物理回归测试验证。详情见 [docs/VERIFICATION.md](docs/VERIFICATION.md)。

---

## 快速开始

### 方式一：CMake 跨平台编译（CPU，可选 CUDA）

依赖 C++17 编译器、CMake ≥ 3.18 与 Python ≥ 3.10。

```bash
git clone https://github.com/Konoyo-014/WaveRattle.git
cd WaveRattle

cmake -B build -DCMAKE_BUILD_TYPE=Release -DWAVERATTLE_SIMD=AVX2
cmake --build build -j
pip install -e ".[dev]"
./build/waverattle info
```

支持 AVX-512 的服务器可指定 `-DWAVERATTLE_SIMD=AVX512`。如需开启 NVIDIA 显卡与 `cuDSS` 加速：

```bash
bash scripts/build_cuda.sh
```

### 方式二：Rattle + Bazel 形式化验证编译（x86-64 Linux）

将 [anthropics/rattle](https://github.com/anthropics/rattle) 克隆至 `third_party/rattle`（或参考 `user.bazelrc.example` 配置 `user.bazelrc`），随后运行：

```bash
bazel build --define=kernel=avx512 //crates/waverattle:waverattle
bazel build --define=kernel=avx2   //crates/waverattle:waverattle
bazel test  --define=kernel=avx512 //crates/...
./bazel-bin/crates/waverattle/waverattle info
```

---

## 可直接运行的示例

以下三个脚本无需下载外部数据集即可直接运行：

- [`examples/01_room_hybrid_rir.py`](examples/01_room_hybrid_rir.py)：带隔墙房间的混合波动（FDTD + BVH + BTM）RIR 与 FOA 方向定位
- [`examples/02_sphere_hrtf_bem.py`](examples/02_sphere_hrtf_bem.py)：刚性圆球互易 HRTF 边界元对比 Mie 级数解析解
- [`examples/03_multiphysics_fem_eigenmodes.py`](examples/03_multiphysics_fem_eigenmodes.py)：三维四面体剖分、Helmholtz 特征模态与 P1 有限元互易性验证

---

## 已知边界

- **规则空方盒房间**：在接近 12 面长方体的 `TAU-SRIR_DB` `SC203` 上，`pyroomacoustics`（`ISM3+RT`）的混响时间误差（`12.53%`）更低，`Steam Audio` 的直达声方向误差（`0.45°`）略小；WaveRattle 的主要优势体现在含隔墙、家具和遮挡的复杂真实三维网格以及大规模批量数据生成场景。
- **耳廓网格分辨率**：项目一统一采用 14,000 面片头模（耳廓平均边长 `2.87 – 4.05 mm`），粗于 HUTUBS 官方分区精细网格（约 `1.5 mm`），后续对耳廓局部加密可进一步降低宽带频谱畸变。
- **适用范围**：聚焦于声学与流固耦合振动声学计算（单机多核与单卡 GPU），暂不包含通用电磁场、大变形塑性力学、跨节点 MPI 集群与图形建模界面。

---

## 引用与开源协议

```bibtex
@software{you2026waverattle,
  title  = {WaveRattle: A Formally Verified, AVX-512 and CUDA/cuDSS-Accelerated Multiphysics Acoustic Engine},
  author = {You, Yuhuan},
  year   = {2026},
  url    = {https://github.com/Konoyo-014/WaveRattle}
}
```

本项目基于 [Apache License 2.0](LICENSE) 开源，第三方声明见 [NOTICE](NOTICE)。感谢 [Anthropic Rattle / AnTT](https://github.com/anthropics/rattle) 提供依赖类型形式化验证工具链与 `crates/wave_avx512_asm/` 的汇编验证范例。`benchmarks/` 脚本引用的外部数据集（HUTUBS、TAU-SRIR_DB、Treble 演示场景）不随本仓库分发。

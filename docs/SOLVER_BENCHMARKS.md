# WaveRattle v0.1.0 多物理场与核心算子基准报告

## 1. 系统架构与形式化验证边界

WaveRattle v0.1.0 将全部声学与多物理场求解能力整合为单一可执行二进制 `//crates/waverattle:waverattle` 与单一 Python 接口 `WaveRattle`（[python/waverattle/engine.py](../python/waverattle/engine.py)）：

- 统一二进制 `//crates/waverattle:waverattle`（[crates/waverattle/src/main.rt](../crates/waverattle/src/main.rt)）：通过 [crates/waverattle_kernels/src/lib.rt](../crates/waverattle_kernels/src/lib.rt) 接入 `//native:waverattle_cc`（AVX-512 + OpenMP + CUDA / `cuDSS` 动态加载桥接），在 Rattle 条件证明下声明 `wr_cuda_available`、`wr_cuda_cudss_available` 与 `wr_serve_binary_ipc` 三条外部公理，二进制内含 `2038` 条 `%zmm` 指令，同时支持 `--define=kernel=avx512` 与 `--define=kernel=avx2` 编译；`waverattle info` 实测输出 `waverattle v0.1.0 (AVX-512 + OpenMP + CUDA=1 + cuDSS=1)`（[VERIFICATION.md](VERIFICATION.md)）。
- 独立形式化汇编包 `//crates/wave_avx512_asm`（[crates/wave_avx512_asm/src/lib.rt](../crates/wave_avx512_asm/src/lib.rt)）保留在工作区中，通过 `bazel test --define=kernel=avx512 //crates/...` 验证全部形式化合约与定理。
- 统一网格与场量读写模块（[python/waverattle/mesh_io.py](../python/waverattle/mesh_io.py)）支持 `.obj`、ASCII 与二进制 `.stl`、Gmsh `.msh` v2.2 与 v4.1（节点、三角形、四面体）读取以及传统 ASCII `.vtk` 非结构化网格与复声压场导出。

## 2. 物理求解能力与 21 项验证测试

在配备 `cuDSS` 的 Linux 测试服务器上通过 `pytest -v tests/` 全部 21 项物理与大规模算例验证（[tests/test_physics_accuracy.py](../tests/test_physics_accuracy.py) 与 [tests/test_multiphysics.py](../tests/test_multiphysics.py)）：

1. 三维规则腔体 Helmholtz 频域模态与 FDTD（7 点、27 点 IWB）模态频率对比解析解。
2. 自由场 PML 辐射衰减，以及三维交错网格 CFS-CPML 边界反射抑制大于 `45 dB`。
3. Robin 阻抗边界 T60 混响时间与能量守恒。
4. 几何声学混合方法（Schroeder 交叉滤波）与 ACN/SN3D 一阶 Ambisonics 到达方向估计。
5. POD-DeepONet 与 HergNet 神经代理模型输出一致度对比 PyTorch。
6. 非均匀介质界面 Fresnel 反射与透射系数验证。
7. 任意三维 L 形 `.obj` 几何自动生成贴体四面体网格（含 3 轮质量受保护的内部节点 Laplacian 光滑），P1/P2 FEM 求解满足 Green 互易性（误差低于 `2%`）。
8. 任意腔体三维 P1 FEM 特征模态频率误差低于 `1.5%`。
9. Burton-Miller 三维边界元法在刚性球散射（含内共振点 `ka = 1.0, 2.0, pi`）对比 Mie 级数解析解误差低于 `3%`。
10. 非结构化四面体 P1 节点 DGTD（Carpenter-Kennedy 5 级 LS-RK4）波达时间与稳定性验证。
11. 流固耦合（Vibro-Acoustics FSI）整体矩阵通过 `cuDSS` 稀疏直接求解，满足质量定律隔声趋势。
12. Stinson/Kirchhoff 圆管与狭缝热粘性声学复波数与特征阻抗对比解析解误差低于 `1%`。
13. 四阶空间差分对流气动声学顺流 `c0 + u0` 与逆流 `c0 - u0` 波速误差低于 `2%`。
14. Westervelt 非线性声学二次谐波倍频增长与 8 路 SoA SIMD BVH8 + Svensson BTM 有限边楔形绕射脉冲响应验证。
15. 大规模三维 Helmholtz FEM（超过 `100,000` 自由度）通过 GPU `cuDSS` 直接稀疏 LU 求解，并验证 P2 各向异性 3D PML 外行波衰减。
16. 大规模三维边界元（`20,480` 三角形面片、`ka = 10.0`）通过 $O(N \log N)$ $\mathcal{H}$-矩阵 ACA 压缩与块对角预条件 GMRES 求解，对比 Mie 级数解析解相对误差低于 `1%`（压缩比 `0.1855`，即 `5.39x` 压缩）。
17. 完整三维线性化可压缩 Navier-Stokes 5 自由度耦合热粘性有限元（`wr_thermoviscous_fem_3d`）在边界层加密网格圆管上与 Stinson/Kirchhoff 衰减系数吻合（误差低于 `15%`，单管 16,416 单元实测 `7.96%`）。
18. 非均匀三维剪切流气动声学（`wr_aero_convected_nonuniform_3d`）顺流折射波前提前到达，以及 `.obj`、二进制/ASCII `.stl`、Gmsh `.msh` v2.2/v4.1、`.vtk` 往返读写正确性。
19. 刚性圆球互易 HRTF 边界元（`5,120` 面片、`500 Hz – 12 kHz`）在 CPU 与 CUDA 双后端上对比 Mie 点源解析解满足频谱畸变与左右镜像对称要求。
20. 持久化复杂房间场景（`wr_room_scene_create` / `wr_room_raytrace_batch`）满足 Eyring 混响时间、直达声到达时间、零直流残留以及 CPU 与 GPU 后端一致性。

## 3. 性能实测结果（64 核 Intel Xeon Gold 6530 + NVIDIA GeForce RTX 5090 32GB）

全部数值取热身后的中位数（CFL 数统一为 $\lambda^2 = 0.25$，GPU 计时经过同步，数据来源 [solvers_summary.json](../benchmarks/results/solvers_summary.json)）：

### 3.1 三维 FDTD（7 点与 27 点 IWB）

| 网格与格式 | C++ OpenMP 64T | WaveRattle AVX-512 | PyTorch RTX 5090 | WaveRattle RTX 5090 | CPU 加速比 | GPU 加速比 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `100x100x100 std7` (500 步) | 90.54 ms | 36.23 ms | 40.57 ms | 15.37 ms | 2.50x | 2.64x |
| `100x100x100 iwb27` (500 步) | 82.25 ms | 47.51 ms | 40.98 ms | 21.50 ms | 1.73x | 1.91x |
| `160x128x96 std7` (500 步) | 98.11 ms | 63.38 ms | 78.53 ms | 15.36 ms | 1.55x | 5.11x |
| `160x128x96 iwb27` (500 步) | 126.98 ms | 80.45 ms | 79.02 ms | 21.51 ms | 1.58x | 3.67x |
| `256x256x128 std7` (200 步) | 173.73 ms | 114.75 ms | 132.36 ms | 10.24 ms | 1.51x | 12.93x |
| `256x256x128 iwb27` (200 步) | 249.36 ms | 151.94 ms | 133.73 ms | 29.05 ms | 1.64x | 4.60x |

### 3.2 稠密单精度矩阵乘法（SGEMM）与神经代理模型

- `1024^3` SGEMM：WaveRattle AVX-512 为 `2.96 ms`（NumPy OpenBLAS 为 `2.45 ms`），RTX 5090 CUDA 为 `0.07 ms`（PyTorch GPU 为 `0.06 ms`）。
- `2048^3` SGEMM：WaveRattle AVX-512 为 `15.41 ms`（NumPy OpenBLAS 为 `11.80 ms`），RTX 5090 CUDA 为 `0.27 ms`（PyTorch GPU 为 `0.26 ms`）。
- HergNet（`batch=1`）：WaveRattle 单核 AVX-512 为 `518.2 us`（PyTorch CPU 单核为 `1031.7 us`，加速 `1.99x`），RTX 5090 CUDA 为 `116.6 us`（PyTorch GPU 为 `365.1 us`，加速 `3.13x`）。
- HergNet（`batch=64`）：WaveRattle 单核 AVX-512 为 `30.73 ms`（PyTorch CPU 单核为 `172.20 ms`，加速 `5.60x`），RTX 5090 CUDA 为 `148.1 us`（PyTorch GPU 为 `369.5 us`，加速 `2.49x`）。
- POD-DeepONet（RTX 5090 CUDA）：`batch=1` 为 `153.4 us`（PyTorch GPU `192.8 us`）；`batch=64` 为 `162.5 us`（PyTorch GPU `188.6 us`）；CPU 单核 `batch=1` 为 `114.2 us`（PyTorch `105.7 us`），`batch=64` 为 `1555.8 us`（PyTorch `690.2 us`）。

### 3.3 多物理场与大规模有限元/边界元

- 小规模非结构化 3D FEM（`1,170` 节点、`5,184` 四面体）：WaveRattle `cuDSS` 耗时 `159.97 ms`（SciPy `spsolve` 耗时 `256.71 ms`，加速 `1.60x`）。
- 大规模非结构化 3D FEM（`103,823` 自由度、`584,016` 四面体）：WaveRattle GPU `cuDSS` 耗时 `1.865 s`。
- Burton-Miller 3D BEM（`320` 面片、`3` 频点）：耗时 `10.69 ms`。
- $\mathcal{H}$-矩阵 ACA 3D BEM：`1,280` 面片耗时 `38.2 ms`（压缩比 `0.9964`）；`20,480` 面片、`ka = 10` 耗时 `1.028 s`（压缩比 `0.1855`，即 `5.39x` 压缩）。
- `16x12x8 m` 大厅几何声学（`20,000` 条射线、3 阶虚声源、BVH8 + Svensson BTM 楔形绕射）：WaveRattle 耗时 `31.01 ms`，`pyroomacoustics` 耗时 `488.90 ms`（加速 `15.77x`）。

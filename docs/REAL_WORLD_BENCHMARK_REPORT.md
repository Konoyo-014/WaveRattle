# WaveRattle 真实数据实测报告：个性化耳廓声波与五万级空间音频仿真

本报告记录 WaveRattle 在两项真实物理场景中的实测结果，并面向没有声学或编程背景的读者说明基本概念、对比方法、精度指标、计算耗时与适用边界。

本次测试遵循一条统一原则：**WaveRattle 在每个项目里只使用一套完整的物理配置（仅区分显卡 GPU 与处理器 CPU 两种计算设备）**，同时把每个对比软件都调到它在当前服务器上能够跑通的最佳配置，让各方在完全相同的三维模型、测点与音频输出要求下公平对比。

- **项目一（人体头耳三维扫描 → 声波与个性化 HRTF）**：使用柏林工业大学公开的 **HUTUBS** 真实人体三维扫描网格与无响室实测数据（`pp1`、`pp3`、`pp12`、`pp16` 四位受试者），WaveRattle 采用全波 **FP64 Burton-Miller 边界元**（显卡与 64 核处理器两套后端），对比 **Mesh2HRTF / NumCalc**（64 核并行，启用 `-adapt_fmmlength -nitermax 500`）、**Bempp-cl 0.4.2**（A800 OpenCL 显卡加速），以及 **HUTUBS 官方仿真** 和 **无响室实测**。
- **项目二（中等规模 50,000 量级空间音频仿真）**：覆盖坦佩雷大学 **TAU-SRIR_DB** 真实麦克风实测房间（教室 `SC203` 与斜顶阶梯报告厅 `SA203`）以及带家具真实户型三角网格（多房间公寓 `Apartments_idx_34` 129,500 面片与办公室 `Office_idx_2` 54,784 面片，参考 **Treble** 混合波动声学仿真）。WaveRattle 在全部房间与 50,000 条批量测试中统一采用 **混合波动引擎（350 Hz 以下三维波动 FDTD + 350 Hz 以上 8 频带 BVH 光线追踪与凸棱边 BTM 绕射 + 完整时域音频波形）**，对比 **Steam Audio v4.8.1**（Intel Embree v4.04.00 64 核，启用直达声加反射与 64 声源批处理）、**PyGSound 0.3**（显式传入吸声与散射系数，32 核批处理）、**pyroomacoustics 0.11.1**（简单房间 `ISM3+RT`，复杂网格纯射线追踪）以及 **gpuRIR**（仅支持 6 面空长方体鞋盒的显卡批量参考）。

主要产物文件：
- 项目一汇总数据：[project1_summary.json](../benchmarks/results/project1_hrtf/project1_summary.json)
- 项目二汇总数据：[project2_summary.json](../benchmarks/results/project2_spatial50k/project2_summary.json)
- 个性化 HRTF 标准文件：[pp1_waverattle_cuda.sofa](../benchmarks/results/project1_hrtf/pp1_waverattle_cuda.sofa)
- 三维耳廓声压波场文件：[pp1_pinna_wavefield.vtk](../benchmarks/results/project1_hrtf/pp1_pinna_wavefield.vtk)
- 耳机与房间联合双耳脉冲响应：[waverattle_personalized_brir.wav](../benchmarks/results/project2_spatial50k/waverattle_personalized_brir.wav)

---

## 1. 面向零基础读者的五个基本概念

1. **HRTF（头部相关传递函数）**：同一个声音从不同方向传来，经过头部、肩膀和外耳廓褶皱的遮挡与反射后，到达左右耳膜的声音会出现微小的**时间差（ITD，单位微秒 μs）**、**音量差（ILD，单位分贝 dB）**与**特定频率凹陷**。大脑依靠这些差别分辨声音方位。每个人的耳朵形状不同，因此专属 HRTF 也不同。
2. **RIR（房间脉冲响应）**：在一间屋子里清脆拍一下巴掌，麦克风先录到直线传来的直达声，随后录到墙壁、天花板、地板和家具反复反射回来的回声尾巴。这段完整波形就是 RIR。把任意干声与它做卷积，就能让声音听起来像真的在那间屋子里播放一样。
3. **五个常用房间声学指标**：
   - **RT60（混响时间）**：回声衰减 60 dB 需要几秒，决定屋子听起来空旷还是干爽。
   - **EDT（早期衰减时间）**：回声刚开头那一段衰减得多快，接近人耳主观感受到的混响大小。
   - **C50（语音清晰度）**：前 50 毫秒的清晰声能与后面回声能量的比值，越高越容易听清人声。
   - **DRR（直混比）**：直达声能量与反射声能量的比值，决定听感上声音离你是远还是近。
   - **DOA（来向角度）**：听众判断声源所在的方位角误差（单位：度）。
4. **BEM（边界元法）**：计算声波绕过人脸和耳朵褶皱时，只需在皮肤表面铺满小三角形，列出三角形之间的声学影响方程即可求解，不需要把整片空气填满。WaveRattle 采用 **Burton-Miller 联合方程**（消除封闭头模引发的虚假共振）与 **FP64 双精度**运算保障高频稳定。
5. **混合波动仿真（FDTD + BVH + BTM 绕射）**：对于 350 Hz 以下波长很长的低频声音，把房间空气划分成均匀三维小格子直接模拟气压波动（FDTD），准确再现墙壁共振与房间驻波；对于 350 Hz 以上的高频声音，使用 **BVH（层次包围盒树）** 加速 8 频带声线追踪，并叠加 **凸棱边 BTM 绕射**（精确刻画声音绕过墙角、柱子与家具边缘的弯曲传播），最后经 350 Hz 零相位分频滤波器合成为完整音频波形。

```mermaid
flowchart LR
    A["HUTUBS 真实 3D 头耳扫描"] --> B["WaveRattle FP64 Burton-Miller BEM"]
    B --> C["个性化 HRTF (.sofa) 与耳廓声场 (.vtk)"]
    D["真实房间网格与声源/麦克风位置"] --> E["WaveRattle 混合波动仿真<br/>350 Hz 以下 3D FDTD + 350 Hz 以上 BVH 光线与 BTM 绕射"]
    E --> F["一阶 Ambisonics 完整音频 RIR (ACN/SN3D)"]
    C --> G["球谐解码与双耳卷积"]
    F --> G
    G --> H["个性化双耳房间脉冲响应 (BRIR .wav)"]
```

---

## 2. 测试环境与统一配置

### 2.1 硬件环境

| 项目 | 配置 |
| :--- | :--- |
| 测试硬件 | Ubuntu 22.04，Intel Xeon Platinum 8336C（64C/128T，AVX-512），NVIDIA A800 80GB PCIe，CUDA 12.8 |
| 显卡 | NVIDIA A800 80GB PCIe（本次运行环境变量指定 `WAVERATTLE_GPU_ID=0`；`project1_summary.json` 内硬件字段保留了脚本默认文本 `GPU 1`） |
| 处理器 | Intel Xeon Platinum 8336C（64 物理核心 / 128 逻辑线程，AVX-512） |
| 回归测试 | `pytest` 21/21 通过（启用 `cuDSS`），`bazel test --define=kernel=avx512 //crates/...` 通过 |

说明：正式运行期间，同一台服务器另有他人后台任务占用 GPU 0 约 7%–13% 算力与少量显存；项目二运行于空闲的 GPU 1（`WAVERATTLE_GPU_ID=1`）。

### 2.2 各软件统一配置清单

| 项目 | 软件 | 实测配置（每个项目仅一套） |
| :--- | :--- | :--- |
| 项目一 | **WaveRattle** | 全波 3D Helmholtz Burton-Miller BEM（`tol=1e-4`，`max_iter=400`，FP64 CUDA / 64 核 CPU 层次矩阵） |
| 项目一 | **Mesh2HRTF / NumCalc** | 64 核并行，官方 `-adapt_fmmlength -nitermax 500` 参数 |
| 项目一 | **Bempp-cl 0.4.2** | A800 OpenCL 显卡加速稠密组装（奇异积分由 Numba 承担） |
| 项目二 | **WaveRattle** | 统一混合波动：`dx = 0.15 m` 吸收边界 3D FDTD（`< 350 Hz`）+ 8 频带 BVH（`n_rays = 4,096`，`48` 次反射）+ 凸棱边 BTM 绕射 + 完整音频波形输出 |
| 项目二 | **Steam Audio v4.8.1** | `IPL_SCENETYPE_EMBREE`（Embree v4.04.00 AVX-512，64 核），启用直达声 + 反射，`64` 声源批处理，`n_rays = 4,096`，`48` 次反射（`RadeonRays` 在当前 NVIDIA OpenCL 驱动下无法创建设备列表） |
| 项目二 | **PyGSound 0.3** | 显式传入 `loadobj(path, force_abs, force_scat)`，`32` 核原生批处理，`n_rays = 4,096`，`48` 次反射 |
| 项目二 | **pyroomacoustics 0.11.1** | `SC203`/`SA203` 使用 `max_order = 3` 混合射线追踪；复杂网格与三角形缩放使用 `max_order = 0` 纯射线追踪，`n_rays = 4,096` |
| 项目二 | **gpuRIR** | 官方混合镜像源 + `Tdiff = 0.15 s` 扩散尾音（仅支持 6 面正交外墙空长方体鞋盒） |

### 2.3 物理约定

- **时间谐波约定**：WaveRattle 频域 BEM 采用 $e^{-i\omega t}$、外法线 $\mathbf{n}$、格林函数 $G = e^{ikr}/(4\pi r)$ 与耦合参数 $\eta = i/k$。合成时域 HRIR 时先取复共轭再执行 `numpy.fft.irfft`（$e^{+i\omega t}$），保证双耳时间差方向正确。
- **一阶 Ambisonics（FOA）**：采用 `ACN` 排序（`0=W, 1=Y, 2=Z, 3=X`）与 `SN3D` 归一化，与 `TAU-SRIR_DB` 数据集一致。
- **声速与空气密度**：$c = 343.0\text{ m/s}$，$\rho = 1.21\text{ kg/m}^3$。
- **FDTD 边界吸收验证**：在 `8 m × 6 m × 3 m` 标准鞋盒房间内（`dx = 0.15 m`，无直流导数高斯脉冲软源激励，采用对称有限体积 Robin 阻抗边界（Bilbao 2013 / Hamilton 2016），在任意非凸体素网格上保证李雅普诺夫稳定），实测低频 `RT60` 随吸声系数单调变化且与 Sabine 理论趋势一致：$\alpha=0.2$ 时为 `0.843 s`（理论 `0.644 s`），$\alpha=0.4$ 时为 `0.430 s`（理论 `0.322 s`），$\alpha=0.6$ 时为 `0.268 s`（理论 `0.215 s`），直流残留小于 `3.3×10⁻⁵`，显卡与处理器逐点最大差值为 `8.96×10⁻⁹`。

---

## 3. 项目一实测：人体头耳扫描 → 个性化 HRTF

### 3.1 刚性球标准数学解验证（5,120 面片，8 频点：500 Hz – 12 kHz）

先在有精确解析公式（Mie 级数展开）的半径 $a = 0.0875\text{ m}$ 刚性圆球上检验各软件的基础精度与速度：

| 求解器 | 相对精确解的频谱畸变 SD (dB) | 总耗时 (s) | 相对 WaveRattle GPU |
| :--- | :---: | :---: | :---: |
| **WaveRattle (GPU)** | **0.141** | **0.643** | 1.0× |
| **WaveRattle (CPU 64C)** | **0.141** | **1.413** | 2.2× |
| Mesh2HRTF / NumCalc（8 个频点 8 核并行，`-adapt_fmmlength`） | 0.196 | 5.699 | 8.9× |
| Bempp-cl（OpenCL A800 GPU） | **0.127** | 62.67 | 97.5× |

人耳通常需要约 `1 dB` 的频响差异才能察觉变化，四个求解器的误差均在 `0.13 – 0.20 dB` 之间，全部正确复现了圆球绕射精确解。

### 3.2 四位真实 HUTUBS 受试者对比（14,000 面片，440 方向，100 频点 160 Hz – 16 kHz 双耳）

![项目一：HUTUBS pp1 头部与耳廓网格及 4/8/12 kHz 表面声压波场](../benchmarks/results/figures/fig1_hrtf_ear_mesh_and_wavefield.png)

上图展示了 `pp1` 头部网格以及 **4 kHz、8 kHz、12 kHz** 时声波在真实耳廓褶皱上的干涉与聚焦热力图。下表汇总四位受试者相对 **HUTUBS 无响室实测 SOFA** 的结果（`HUTUBS 官方仿真` 为数据集作者高精度分区网格参考）：

| 受试者 | 求解器 | 耗时 (s) | 宽带 SD (dB) | 4–14 kHz 耳廓 SD (dB) | 水平面 ITD 误差 (μs) | 全向 ITD 误差 (μs) | 宽带 ILD 误差 (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pp1` | HUTUBS 官方仿真（参考） | — | 5.02 | 4.93 | 24.6 | 25.9 | 3.93 |
| `pp1` | **WaveRattle (GPU)** | **295.27** | 7.20 | 7.85 | 29.3 | 27.2 | 6.08 |
| `pp1` | **WaveRattle (CPU 64C)** | **379.43** | 7.20 | 7.89 | **26.1** | **25.9** | 6.02 |
| `pp1` | NumCalc（64 核，`-adapt_fmmlength`） | 783.95 | 7.54 | 8.39 | 785.2 | 608.8 | 6.12 |
| `pp1` | Bempp-cl（OpenCL A800 GPU，10 频点折算） | 5,243.1（实测 10 频点 524.31 s） | — | — | — | — | — |
| `pp3` | HUTUBS 官方仿真（参考） | — | 9.44 | 9.75 | 28.7 | 39.2 | 6.73 |
| `pp3` | **WaveRattle (GPU)** | **315.10** | 9.69 | 10.44 | **28.9** | **38.6** | 7.61 |
| `pp3` | WaveRattle (CPU 64C，10 频点折算) | 369.60 | — | — | — | — | — |
| `pp12` | HUTUBS 官方仿真（参考） | — | 6.94 | 7.45 | 12.8 | 20.9 | 5.38 |
| `pp12` | **WaveRattle (GPU)** | **281.78** | 7.97 | 8.51 | 24.3 | 28.9 | 7.53 |
| `pp12` | WaveRattle (CPU 64C，10 频点折算) | 321.81 | — | — | — | — | — |
| `pp16` | HUTUBS 官方仿真（参考） | — | 9.01 | 9.70 | 22.6 | 30.9 | 6.16 |
| `pp16` | **WaveRattle (GPU)** | **305.52** | **8.76** | 9.87 | **19.1** | **29.6** | 8.03 |
| `pp16` | WaveRattle (CPU 64C，10 频点折算) | 437.74 | — | — | — | — | — |

![项目一：HUTUBS pp1 频响曲线对比与四受试者频谱畸变汇总](../benchmarks/results/figures/fig2_hrtf_accuracy_curves.png)

- **精度结论**：在 `44.1 kHz` 采样率下，单个采样点间隔为 `22.68 μs`。WaveRattle 在四位真实受试者上的水平面 ITD 误差落在 **19.1 – 29.3 μs**（约 `0.84 – 1.29` 个采样点），与 HUTUBS 官方仿真同一量级。在 `pp1` 上，`NumCalc` 开启 `-adapt_fmmlength` 后全频段顺利收敛，10–16 kHz 与 WaveRattle GPU 的频谱差为 **`2.484 dB`**，`Bempp-cl (OpenCL GPU)` 在 10 频点抽样上与 WaveRattle GPU 的频谱差为 **`2.721 dB`**。
- **速度结论**：算完 `pp1` 全套 100 频点双耳 HRTF，**WaveRattle (GPU)** 耗时 **`295.27 s`**，比 **NumCalc 64 核 `-adapt_fmmlength`**（`783.95 s`）快 **2.66 倍**，比 **Bempp-cl OpenCL A800 GPU**（折算 `5,243.1 s`）快 **17.8 倍**；**WaveRattle (CPU 64C)** 耗时 **`379.43 s`**，在同样 64 核条件下比 **NumCalc** 快 **2.07 倍**。

### 3.3 网格规模缩放（2,000 – 20,000 面片）

![项目一：pp1 总耗时对比与 2k–20k 三角面片缩放曲线](../benchmarks/results/figures/fig3_hrtf_speedup_and_scaling.png)

| 面片数 | WaveRattle (GPU) (s/频点双耳) | WaveRattle (CPU 64C) (s/频点双耳) | NumCalc (`-adapt_fmmlength`) (s/频点双耳) | Bempp-cl (OpenCL GPU) (s/频点双耳) |
| :---: | :---: | :---: | :---: | :---: |
| 2,000 | **0.190** | 0.708 | 退出码 1 | 4.792 |
| 5,000 | 0.704 | **0.422** | 12.219 | 10.350 |
| 10,000 | 1.626 | **1.382** | 20.761 | 31.893 |
| 15,000 | **2.194** | 3.373 | 44.204 | 61.052 |
| 20,000 | **3.089** | 10.479 | 异常中止（退出码 `-6`） | —（未测） |

在 5,000 – 10,000 面片时 64 核 CPU 层次矩阵略快；达到 15,000 面片以上后显卡反超，到 **20,000 面片**时 WaveRattle GPU 仅需 **`3.089 s/频点`**（比 64 核 CPU 快 **3.39 倍**），而 `NumCalc` 在 `2,000` 和 `20,000` 面片运行失败中止（日志记录退出码分别为 `1` 与 `-6`）。另外需说明：`pp16` 在简化为 14,000 面片后变为非水密网格（`watertight = false`），但仍完成全频段求解。

---

## 4. 项目二实测：50,000 量级空间音频仿真（统一混合波动配置）

### 4.1 真实麦克风实测房间（TAU-SRIR_DB：`SC203` 与斜顶报告厅 `SA203`，全部 24 个留出测点）

两间房间均为 Eigenmike EM32 球形麦克风阵列实地采集的 4 通道一阶 Ambisonics（`ACN/SN3D`）实测 RIR（24,000 Hz），按 20% 测点估算 8 频带吸声与散射参数后冻结，全部求解器在相同的 24 个留出测点上输出完整音频波形：

| 房间 | 求解器 | RT60 误差 (%) | EDT 误差 (s) | C50 清晰度误差 (dB) | DRR 直混比误差 (dB) | 声源方向 DOA 误差 (°) | 总耗时 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SC203` | **WaveRattle (GPU)** | 22.87 | 0.232 | 4.49 | 6.53 | 0.69 | 0.344 |
| `SC203` | **WaveRattle (CPU 64C)** | 23.62 | 0.239 | 4.40 | 6.50 | 0.74 | 0.711 |
| `SC203` | Steam Audio（Embree 64C） | 28.28 | 0.208 | **2.95** | **3.65** | **0.45** | 0.092 |
| `SC203` | PyGSound（32C 批处理） | 18.69 | 0.447 | 6.92 | 9.81 | — | 0.857 |
| `SC203` | pyroomacoustics（`ISM3+RT`） | **12.53** | **0.194** | 3.37 | 5.56 | — | 0.493 |
| `SC203` | gpuRIR（鞋盒） | 26.52 | 0.267 | 5.39 | 8.19 | — | **0.025** |
| `SA203` | **WaveRattle (GPU)** | 25.93 | 0.333 | **3.68** | 5.56 | **2.37** | 0.302 |
| `SA203` | **WaveRattle (CPU 64C)** | 25.05 | 0.332 | 3.83 | 5.34 | 2.39 | 2.756 |
| `SA203` | Steam Audio（Embree 64C） | 25.46 | 0.324 | 4.41 | 6.13 | 2.44 | 0.156 |
| `SA203` | PyGSound（32C 批处理） | 88.79 | 0.930 | 7.30 | 9.32 | — | 1.147 |
| `SA203` | pyroomacoustics（`ISM3+RT`） | **23.21** | 0.362 | 3.73 | **5.31** | — | 0.481 |
| `SA203` | gpuRIR（鞋盒近似斜顶） | 25.15 | **0.279** | 4.37 | 5.79 | — | **0.012** |

在两间真实麦克风录音房间上（WaveRattle 按声源位置自动合并相同声源的 FDTD 计算，实际执行 `SC203` 22 组、`SA203` 23 组三维 FDTD），WaveRattle 的声源方向定位误差在 `SC203` 为 **`0.69° – 0.74°`**（`Steam Audio` 为 **`0.45°`**）、在斜顶阶梯报告厅 `SA203` 为 **`2.37° – 2.39°`**（全部支持一阶 Ambisonics 的求解器中最准），显卡与 64 核处理器两套后端结果高度一致。在斜顶报告厅 `SA203` 上，WaveRattle 的 `C50` 清晰度误差（`3.68 dB`）为全部求解器最低。

### 4.2 带家具复杂真实房间网格（`Apartments_idx_34` 与 `Office_idx_2`，对比 Treble 混合波动参考）

![项目二：Apartments_idx_34 平面几何、早期波形与 Schroeder 能量衰减曲线](../benchmarks/results/figures/fig4_room_mesh_and_rir_comparison.png)

| 房间（面片数 / LOS / Non-LOS） | 求解器 | RT60 误差 (%) | EDT 误差 (s) | C50 误差 (dB) | 全测点 DRR (dB) | Non-LOS DRR (dB) | 直达声 TOA 误差 (ms) | 总耗时 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Apartments_idx_34` (129,500 / 22 / 26) | **WaveRattle (GPU)** | **11.06** | 0.063 | 0.94 | 3.89 | 5.69 | 8.45 | 0.377 |
| `Apartments_idx_34` (129,500 / 22 / 26) | **WaveRattle (CPU 64C)** | 11.16 | 0.075 | 0.99 | 3.69 | 5.11 | **6.98** | 1.246 |
| `Apartments_idx_34` (129,500 / 22 / 26) | Steam Audio（Embree 64C） | 38.04 | 0.109 | 1.45 | 7.73 | 8.50 | 14.93 | 0.429 |
| `Apartments_idx_34` (129,500 / 22 / 26) | PyGSound（32C 批处理） | 38.42 | 0.062 | 1.80 | **2.91** | **4.09** | 8.65 | 1.145 |
| `Apartments_idx_34` (129,500 / 22 / 26) | pyroomacoustics（纯射线，16 测点） | 13.61 | **0.048** | **0.84** | 3.33 | — | 15.42 | 59.19 |
| `Apartments_idx_34` (129,500 / 22 / 26) | gpuRIR（仅 6 面空鞋盒） | 67.53 | 0.514 | 3.26 | 3.45 | 4.46 | 8.95 | 0.022 |
| `Office_idx_2` (54,784 / 28 / 20) | **WaveRattle (GPU)** | **16.45** | 0.455 | 8.13 | 6.59 | 4.02 | 7.30 | 0.269 |
| `Office_idx_2` (54,784 / 28 / 20) | **WaveRattle (CPU 64C)** | 16.58 | 0.457 | 8.18 | 7.16 | 5.41 | 4.07 | 1.090 |
| `Office_idx_2` (54,784 / 28 / 20) | Steam Audio（Embree 64C） | 43.99 | 0.343 | **7.96** | **2.97** | **2.95** | 15.77 | 0.338 |
| `Office_idx_2` (54,784 / 28 / 20) | PyGSound（32C 批处理） | 46.74 | **0.338** | 8.88 | 8.14 | 7.32 | 3.98 | 1.102 |
| `Office_idx_2` (54,784 / 28 / 20) | pyroomacoustics（纯射线，16 测点） | 16.70 | 0.382 | 8.40 | 6.97 | — | 9.93 | 22.73 |
| `Office_idx_2` (54,784 / 28 / 20) | gpuRIR（仅 6 面空鞋盒） | 60.62 | 1.052 | 10.96 | 8.76 | 6.23 | **2.98** | 0.032 |

![项目二：全部房间 ISO 3382-1 精度指标对比](../benchmarks/results/figures/fig5_room_iso3382_accuracy.png)

在两间真实带家具复杂房间网格上，**WaveRattle (GPU) 的混响时间精度均位列全部求解器第一**：在 129,500 面片的多房间公寓 `Apartments_idx_34` 上，`RT60` 误差低至 **`11.06%`**（CPU 64C 为 **`11.16%`**），能量衰减曲线平均误差 `EDC MAE` 为 **`2.56 dB`**，直达声到达时间误差 **`6.98 – 8.45 ms`**，`0.377 s` 即完成全部 48 个测点计算（比 `pyroomacoustics` 16 测点快 **157 倍**，也快于 `Steam Audio Embree 64C` 的 `0.429 s`）；在 54,784 面片的办公室 `Office_idx_2` 上，`RT60` 误差为 **`16.45%`**（CPU 64C 为 **`16.58%`**），明显低于 `Steam Audio`（`43.99%`）与 `PyGSound`（`46.74%`），直达声到达时间误差 **`4.07 – 7.30 ms`**（低于 `Steam Audio` 的 `15.77 ms`）。

### 4.3 五万条完整音频 RIR 吞吐与三角形规模缩放（原生 54,784 面片 `Office_idx_2.obj`）

所有求解器在 **4,096 条声线、48 次反射、22,050 Hz、1.0 s 完整音频波形输出** 的统一条件下运行（100 声源 × 500 接收点 = 50,000 条 RIR）：

| 求解器 | 吞吐率 (完整音频 RIR/s) | 50,000 条总耗时 (s) | 相对 WaveRattle GPU | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| **WaveRattle (GPU 端到端)** | **3,766.9** | **13.27**（5 万条实测） | **1.0×** | 含建树 `0.090 s`、体素化 `0.069 s`、100 声源 3D FDTD `0.594 s`、5 万条 GPU 射线与 BTM 绕射 `5.444 s`、GPU 零相位分频合并 `2.287 s` 与传输写回 `2.432 s` |
| **WaveRattle (CPU 64C)** | 463.4 | 107.89（1,000 条外推） | 8.1× | 全套混合波动（3D FDTD + BVH8 + BTM + OpenMP 零相位分频） |
| **Steam Audio（Embree v4.04 64C 批处理）** | 695.5 | 71.90（500 条外推） | **5.4×** | 纯几何直达声 + 反射（不含低频 3D FDTD 与边缘绕射） |
| **PyGSound（32C 批处理）** | 50.7 | 985.69（250 条外推） | **74.3×** | 纯几何射线追踪 |
| **pyroomacoustics（纯射线）** | 0.72 | 69,521.3（10 条外推） | **5,238×** | 单核 Python 循环，耗时超过 19 小时 |
| gpuRIR（仅 6 面空鞋盒） | 10,498.2 | 4.76（5 万条批量实测） | — | 不包含隔墙、家具与衍射 |

![项目二：50,000 条完整音频 RIR 吞吐率与三角形规模缩放曲线](../benchmarks/results/figures/fig6_spatial50k_throughput_speedup.png)

**端到端速度结论**：在包含 54,784 个三角面片的真实办公室里，**WaveRattle (GPU)** 仅用 **`13.27 s`** 就端到端生成全部 **50,000 条完整音频混合波动 RIR（`3,766.9 RIR/s`）**，比纯几何的 **Steam Audio Embree 64C**（外推 `71.90 s`，`695.5 RIR/s`）快 **5.4 倍**，比 **PyGSound 32C** 快 **74.3 倍**，比 **pyroomacoustics** 快 **5,238 倍**。

三角形数量缩放测试（200 条完整音频 RIR 批次）：

| 目标面片数 | 实际面片数 | WaveRattle (GPU) (RIR/s) | WaveRattle (CPU 64C) (RIR/s) | Steam Audio Embree 64C (RIR/s) | PyGSound 32C (RIR/s) | pyroomacoustics (RIR/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 12 | 12 | **877.2** | 163.1 | 466.1 | 29.1 | 48.2 |
| 500 | 35,371 | **685.3** | 155.7 | 475.5 | 48.1 | 0.99 |
| 2,000 | 35,371 | **646.4** | 154.6 | 490.9 | 59.1 | 1.15 |
| 10,000 | 35,371 | **662.4** | 163.5 | 462.2 | 87.0 | 1.15 |
| 54,784 | 54,784 | **640.8** | 207.6 | 361.6 | 69.9 | 0.77 |

注：`pyfqmr` 在对开放边界的 `Office_idx_2.obj` 简化时最低止步于 `35,371` 面片。从 `12` 面片增长到 `54,784` 面片（增加 4,565 倍），`WaveRattle (GPU)` 在全部五个规模下均保持最高吞吐率，仅从 `877.2 RIR/s` 缓降至 `640.8 RIR/s`；`pyroomacoustics` 则从 `48.2 RIR/s` 骤降至 `0.77 RIR/s`（慢约 63 倍）。

### 4.4 统一双耳房间脉冲响应（项目一 + 项目二打通验证）

将 WaveRattle 混合波动引擎在 `Office_idx_2`（54,784 面片）仿真得到的一阶 Ambisonics（`ACN/SN3D`）空间 RIR，经最小二乘球谐解码器投射到项目一生成的个性化 [pp1_waverattle_cuda.sofa](../benchmarks/results/project1_hrtf/pp1_waverattle_cuda.sofa) 上，合成可直接试听或卷积的双耳房间脉冲响应 [waverattle_personalized_brir.wav](../benchmarks/results/project2_spatial50k/waverattle_personalized_brir.wav)（`44,100 Hz`）：左耳 `RT60_L = 0.301 s`，右耳 `RT60_R = 0.347 s`，宽带双耳声级差 `ILD = -1.07 dB`。

---

## 5. 可复现脚本与局限性说明

### 局限性说明
1. **耳廓网格分辨率**：项目一将扫描模型统一简化为 14,000 面片（耳廓平均边长 `2.87 – 4.05 mm`），略粗于 HUTUBS 官方精细分区网格（约 `1.5 mm`），后续对耳廓局部加密可进一步降低宽带 SD。
2. **统一墙面材料假设**：为保证跨软件对比公平，所有复杂房间网格均采用统一的平均吸声参数，未区分玻璃、地毯、木桌与石膏墙；此外 `PyGSound 0.3` 在斜顶报告厅 `SA203` 上出现 `88.79%` 的 `RT60` 误差，在对比中需如实参考。
3. **`Steam Audio` 反射尾部截断与 `RadeonRays` 限制**：在 129,500 面片的 `Apartments_idx_34` 上，`Steam Audio` 48 次反射卷积的反射尾部在约 `0.39 s` 后迅速衰减至零，导致其相对参考波形的 `EDC MAE` 升高至 `50.0 – 51.1 dB`；此外在测试机的 NVIDIA OpenCL 驱动下 `Steam Audio` 无法初始化 `RadeonRays` GPU 设备，因此采用其官方最优 CPU 后端 `Embree v4.04.00`（64 核 AVX-512）。
4. **非等价几何**：`gpuRIR` 仅能模拟 6 面正交外墙的空长方体，不可与包含数万三角面片的真实房间网格等价比较速度。

### 可复现代码清单
- 项目一脚本：[bench_project1_hrtf.py](../benchmarks/bench_project1_hrtf.py)
- 项目二脚本：[bench_project2_spatial50k.py](../benchmarks/bench_project2_spatial50k.py)
- 绘图脚本：[generate_figures.py](../benchmarks/generate_figures.py)
- WaveRattle 统一混合波动接口：[engine.py](../python/waverattle/engine.py)
- WaveRattle C++/CUDA 内核：[fdtd_avx512.cpp](../native/fdtd_avx512.cpp)、[bvh8_avx512.cpp](../native/bvh8_avx512.cpp)、[mesh_geom.cpp](../native/mesh_geom.cpp)、[cuda_kernels.cu](../native/cuda_kernels.cu)
- Steam Audio Embree 基准程序：[steamaudio_bench.cpp](../baselines/steamaudio_bench.cpp)

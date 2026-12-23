# Reproducing Benchmarks

All scripts in this directory read dataset locations from environment variables (defaulting to `data/` inside the repository). External datasets are not redistributed.

## Optional Dependencies

```bash
pip install -e ".[benchmarks]"
```

## 1. Personalized 3D HRTF (`bench_hrtf.py`)

Download the **HUTUBS HRTF Database** (TU Berlin, CC BY 4.0) into `data/hutubs` (or set `HUTUBS_ROOT`). Optional baselines: `Mesh2HRTF / NumCalc` (`NUMCALC_BIN`) and `bempp-cl`.

```bash
HUTUBS_ROOT=/path/to/hutubs python benchmarks/bench_hrtf.py
```

Outputs are written to `benchmarks/results/hrtf/summary.json`, `.sofa`, `.vtk`, and `.npz` archives.

## 2. Complex Rooms & 50,000-RIR Spatial Audio (`bench_spatial_rir.py`)

Download **TAU-SRIR_DB** (`TAU_ROOT`) and furnished room meshes (`TREBLE_ROOT`). Optional baselines: **Steam Audio SDK v4.8.1** (compile `baselines/steamaudio_bench.cpp` and set `STEAMAUDIO_BIN` / `STEAMAUDIO_LIB`), `PyGSound`, `pyroomacoustics`, and `gpuRIR`.

```bash
TAU_ROOT=/path/to/tau_srir TREBLE_ROOT=/path/to/treble_demo python benchmarks/bench_spatial_rir.py
```

Outputs are written to `benchmarks/results/spatial_rir/summary.json` and `waverattle_personalized_brir.wav`.

## 3. Multiphysics & Microkernel Benchmarks (`bench_solvers.py`)

No external datasets required:

```bash
python benchmarks/bench_solvers.py
```

## 4. Regenerating Publication Figures (`generate_figures.py`)

```bash
python benchmarks/generate_figures.py
```

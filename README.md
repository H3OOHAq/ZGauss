# ZGauss: Hexagonal and Octagonal Rejection Variants of the Marsaglia Polar Method

Companion code, benchmark suite, and archived data for:

> **The ZGauss Algorithm: A Hexagonal-Rejection Optimisation of the Marsaglia Polar Method**  
> Zirui Zeng, Nanjing University

## Overview

The classical Marsaglia polar method samples candidates uniformly in the square $[-1, 1]^2$ and accepts points inside the inscribed unit disk, yielding an acceptance rate of $\pi / 4 \approx 78.5\%$.

- **ZGauss** shrinks the proposal region to a circumscribed regular hexagon (tiled by three congruent rhombi), raising the acceptance rate to $\pi\sqrt{3}/6 \approx 90.7\%$.
- **ZGauss8** shrinks the proposal region further to a circumscribed regular octagon (four pairs of opposite $45^\circ$ triangular wedges), raising the acceptance rate to $\pi(\sqrt{2}+1)/8 \approx 94.8\%$.

Both variants keep the exact circular acceptance region and polar transform, and are evaluated on CPU and GPU against Marsaglia polar, Box–Muller, Wallace fastnorm, and the Marsaglia–Tsang ziggurat, including a Langevin-thermostat Lennard-Jones molecular-dynamics workload.

## Repository Contents

### Standalone Reference Implementations
- `zgauss_cpu.cpp` — Self-contained CPU reference implementation of **ZGauss** (uses `rand()`; for specification, not timing).
- `zgauss8_cpu.cpp` — Self-contained CPU reference implementation of **ZGauss8**.
- `zgauss_gpu.cu` — Self-contained CUDA reference implementation of **ZGauss** (Hybrid Tausworthe PRNG, emits pairs).
- `zgauss8_gpu.cu` — Self-contained CUDA reference implementation of **ZGauss8** (branch-free 4-way sector mapping).

### Primary Benchmark & Validation Suite
- `zg_prng.h` — Shared Hybrid Tausworthe PRNG used by both CPU and GPU primary benchmarks.
- `ziggurat.h`, `ziggurat_table.h`, `make_ziggurat_tables.py` — 256-band Marsaglia–Tsang ziggurat baseline and table generator.
- `zg.cpp` — CPU validation and round-robin interleaved microbenchmark ($N = 10^8$, 15 trials).
- `zg_gpu.cu` — Primary GPU validation, pair-statistics check, and interleaved microbenchmark ($N = 10^{10}$, full-write and checksum-only).
- `zg_gpu_double.cu` — Baseline double-precision (`do-while`) GPU comparison.
- `zg_data.cu` — Generates histogram, Q–Q, moment-convergence, autocorrelation, and GPU scaling CSVs in `data/`.
- `md_lj.cpp`, `md_lj_gpu.cu` — Serial CPU and split-kernel CUDA Langevin-thermostat Lennard-Jones MD benchmarks ($N = 216$ particles, $5 \times 10^4$ production steps).

### Optimised CUDA Implementations, cuRAND Comparison & Langevin Application
- `zg_gpu_ultimate.cu` — Branch-free, single-pass bit-packed **ZGauss8** (`zg8_branchfree`) vs. identically bit-packed **Box–Muller** (`bm_bitpack`) with `Xoshiro128++` and Hybrid Tausworthe PRNGs across `FP32` (`-use_fast_math` ON/OFF) and `FP64` (`double`).
- `bench_curand_gpu.cu` — Apples-to-apples comparison against NVIDIA **cuRAND** (`XORWOW` and `Philox4x32-10`, including same-PRNG `Philox4x32-10 + ZGauss8`) in `FP32`/`FP64` microbenchmarks and `FP64` overdamped Langevin dynamics.
- `langevin_kramers_gpu.cu` — `FP64` overdamped Langevin double-well / Kramers escape ensemble ($98{,}304$ trajectories $\times$ $50{,}000$ steps, asynchronous single-pass stepping vs. `do-while` control, exact Boltzmann moment verification).
- `md_lj_gpu_opt.cu` — Fused persistent-kernel CUDA LJ-MD engine (single launch, shared memory, 4-way thread-cooperative force loop, and in-situ register RNG).

### Data & Figure Scripts
- `data/*.csv` — Archived benchmark and validation outputs used in the paper.
- `make_charts.py`, `make_octagon_geometry.py`, `make_cpu_gpu_figure.py`, `make_md_charts.py`, `make_rng_md_breakdown.py`, `make_langevin_chart.py` — Pure `matplotlib` + `numpy` scripts (no `scipy` required) that reproduce all paper figures in `figures/`.

## Quick Start

### Reproduce Paper Figures from Archived Data
```bash
python make_charts.py
python make_octagon_geometry.py
python make_cpu_gpu_figure.py
python make_md_charts.py
python make_rng_md_breakdown.py
```

### Build Benchmarks

**CPU (GCC / Linux or MSVC / Windows):**
```bash
g++ -O3 -std=c++17 zg.cpp -o zg
g++ -O3 -std=c++17 md_lj.cpp -o md_lj
```

**GPU (CUDA / `nvcc`, adjust `-arch` for your GPU):**
```bash
# Primary microbenchmark and split-kernel MD
nvcc -O3 -use_fast_math -arch=sm_89 zg_gpu.cu -o zg_gpu
nvcc -O3 -use_fast_math -arch=sm_89 md_lj_gpu.cu -o md_lj_gpu

# Optimised branch-free FP32/FP64 ZGauss8 vs. Box-Muller
nvcc -O3 -use_fast_math -arch=sm_89 zg_gpu_ultimate.cu -o zg_ult_fm
nvcc -O3 -arch=sm_89 zg_gpu_ultimate.cu -o zg_ult_ieee

# FP64 Overdamped Langevin / Kramers escape ensemble & cuRAND comparison
nvcc -O3 -arch=sm_89 langevin_kramers_gpu.cu -o langevin_kramers_gpu
nvcc -O3 -arch=sm_89 bench_curand_gpu.cu -lcurand -o bench_curand_gpu

# Optimised fused persistent-kernel LJ-MD with in-situ RNG
nvcc -O3 -use_fast_math -arch=sm_89 md_lj_gpu_opt.cu -o md_lj_gpu_opt
```

## Summary of Empirical Findings

- **CPU (Intel i5-10200H, Hybrid Tausworthe PRNG):** Ziggurat (`4.95 ns/call`) and Wallace (`5.54 ns/call`) are roughly $2\times$ faster than all polar-method variants; ZGauss (`11.19 ns/call`) is $8\%$ slower than Marsaglia (`10.34 ns/call`), and ZGauss8 (`14.79 ns/call`) matches Box–Muller (`14.59 ns/call`).
- **GPU Full-Write (RTX 4060 Laptop, $N = 10^{10}$, 2400 MHz locked):** All five primary GPU generators fall within $4\%$ (`0.0186–0.0193 ns/sample`) because full-write kernels are store-bandwidth-bound (~215 GB/s against 256 GB/s nominal).
- **GPU Arithmetic-Bound & `cuRAND` (`zg_gpu_ultimate.cu`, `bench_curand_gpu.cu`):**
  - Eliminating the per-warp `do-while` loop via single-pass branch-free bit-packing reduces ZGauss8's arithmetic cost by $1.3$–$1.5\times$; Box–Muller (and `curand_xorwow` in `FP32`) remain faster in single precision due to hardware `__sincosf`.
  - In **double precision (`FP64`)** arithmetic, branch-free ZGauss8 is **$5.0\%$–$7.3\%$ faster** than bit-packed Box–Muller (`0.3497` vs. `0.3751 ns/sample` without `-use_fast_math`), and **$7.4\%$ faster** than NVIDIA `cuRAND`'s `curand_normal2_double` (`0.3547` vs. `0.3811 ns/sample`) when both use the identical `Philox4x32-10` PRNG (`curand4`).
- **GPU `FP64` Overdamped Langevin / Kramers Escape (`langevin_kramers_gpu.cu`, `bench_curand_gpu.cu`):**
  - With GRNG accounting for `86.2%–87.7%` of runtime ($98{,}304$ trajectories $\times$ $50{,}000$ steps), asynchronous single-pass ZGauss8 runs **$5.9\%$ faster** end-to-end than Box–Muller (`1911.0` vs. `2023.1 ms`, disjoint `[min, max]` ranges) and **$11.5\%$ faster** than Marsaglia (`2131.6 ms`), while reproducing exact Boltzmann moments ($\langle x^2 \rangle = 0.87136$, $\langle x^4 \rangle = 0.97136$) and consistent Kramers MFPTs.
  - Against `cuRAND` in the same ensemble, same-PRNG `zg8_philox_async_fp64` (`2160.4 ms`) achieves a **$12.6\%$ median speedup** over `curand_philox_fp64` (`2432.1 ms`) and `1.9%` over `curand_xorwow_fp64` (`2201.5 ms`).

## License

MIT License — see [LICENSE](LICENSE).

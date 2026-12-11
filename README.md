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

### Optimised CUDA Implementations (Best-Performing Versions)
- `zg_gpu_ultimate.cu` — Branch-free, single-pass bit-packed **ZGauss8** (`zg8_branchfree`) vs. identically bit-packed **Box–Muller** (`bm_bitpack`) with `Xoshiro128++` and Hybrid Tausworthe PRNGs across `FP32` (`-use_fast_math` ON/OFF) and `FP64` (`double`).
- `md_lj_gpu_opt.cu` — Fused persistent-kernel CUDA LJ-MD engine (single launch, shared memory, 4-way thread-cooperative force loop, and in-situ register RNG).

### Data & Figure Scripts
- `data/*.csv` — Archived benchmark and validation outputs used in the paper.
- `make_charts.py`, `make_octagon_geometry.py`, `make_cpu_gpu_figure.py`, `make_md_charts.py`, `make_rng_md_breakdown.py` — Pure `matplotlib` + `numpy` scripts (no `scipy` required) that reproduce all paper figures in `figures/`.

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

# Optimised fused persistent-kernel LJ-MD with in-situ RNG
nvcc -O3 -use_fast_math -arch=sm_89 md_lj_gpu_opt.cu -o md_lj_gpu_opt
```

## Summary of Empirical Findings

- **CPU (Intel i5-10200H, Hybrid Tausworthe PRNG):** Ziggurat (`4.95 ns/call`) and Wallace (`5.54 ns/call`) are roughly $2\times$ faster than all polar-method variants; ZGauss (`11.19 ns/call`) is $8\%$ slower than Marsaglia (`10.34 ns/call`), and ZGauss8 (`14.79 ns/call`) matches Box–Muller (`14.59 ns/call`).
- **GPU Full-Write (RTX 4060 Laptop, $N = 10^{10}$, 2400 MHz locked):** All five primary GPU generators fall within $4\%$ (`0.0186–0.0193 ns/sample`) because full-write kernels are store-bandwidth-bound (~215 GB/s against 256 GB/s nominal).
- **GPU Arithmetic-Bound / In-Situ (`zg_gpu_ultimate.cu` & `md_lj_gpu_opt.cu`):**
  - Eliminating the per-warp `do-while` loop via single-pass branch-free bit-packing reduces ZGauss8's arithmetic cost to `0.00567 ns/sample` (`FP32` `-use_fast_math` + `Xoshiro128++`) and `0.00972 ns/sample` (strict IEEE-754 `FP32`), while identically optimised Box–Muller remains faster in `FP32` (`0.00365` and `0.00865 ns/sample`).
  - In **double precision (`FP64`)** arithmetic, branch-free ZGauss8 is **$5.0\%$ faster** than Box–Muller with `-use_fast_math` (`0.3634` vs. `0.3817 ns/sample`) and **$7.3\%$ faster** without it (`0.3497` vs. `0.3751 ns/sample`).
  - In **fused persistent-kernel LJ-MD** ($N = 216$, in-situ register RNG), wall-clock time drops by $3.20$–$3.55\times$ relative to the split-kernel GPU baseline, and ZGauss8 runs **$6.2\%$ faster** end-to-end than Marsaglia (`491.9` vs. `524.5 ms`), while Box–Muller remains fastest (`456.1 ms`).

## License

MIT License — see [LICENSE](LICENSE).

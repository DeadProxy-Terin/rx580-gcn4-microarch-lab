# RX 580 (GCN 4 / `gfx803`) Micro-Architecture & Core Isolation Lab

> Empirical characterization of **Compute Unit (CU) isolation**, **clock-domain scaling (`SCLK` vs. `MCLK`)**, **Wavefront-64 execution**, **LDS bank conflicts**, **SALU/VALU co-issue**, **VGPR spill behavior**, and **OpenCL compiler divergence (`AMD PAL` vs. `Mesa Rusticl ACO`)** on an **AMD Radeon RX 580 8GB** running Arch Linux.

---

## Repository Map & File Index

```text
.
├── README.md                                          # Overview, highlights, quick start & file routing
├── REPORT.md                                          # Full technical micro-architecture report (English)
├── scripts/
│   ├── gpu_cu_bench.py                                # Scaling, Wavefront-64 divergence, occupancy & cache cliffs
│   └── gpu_arch_deep.py                               # FMA/MAD pipes, LDS banks, SALU co-issue & VGPR pressure
├── setup/
│   ├── dual-uki-4cu-notes.md                          # Guide for safe 4-CU Dual-UKI isolation on systemd-boot
│   └── 4cu-sandbox.sh                                 # Ephemeral rootless Podman + labwc GPU sandbox launcher
└── results/                                           # 15 raw timestamped outputs across 5 operating modes
    ├── gpu_bench_4cu_20261208_221810.txt              # [4 CU Auto]      Scaling & memory hierarchy (PAL)
    ├── gpu_deep_4cu_amdpal_20261208_223746.txt        # [4 CU Auto]      Deep micro-arch (AMD PAL)
    ├── gpu_deep_4cu_rusticl_20261208_223756.txt       # [4 CU Auto]      Deep micro-arch (Rusticl ACO)
    ├── gpu_bench_4cu_20261208_234057.txt              # [4 CU OC-B]      1500/2250 Highest Clocks (PAL)
    ├── gpu_deep_4cu_amdpal_20261208_234103.txt        # [4 CU OC-B]      Deep micro-arch (AMD PAL)
    ├── gpu_deep_4cu_rusticl_20261208_234122.txt       # [4 CU OC-B]      Deep micro-arch (Rusticl ACO)
    ├── gpu_bench_36cu_20261208_224537.txt             # [36 CU Auto]     Scaling & memory hierarchy (PAL)
    ├── gpu_deep_36cu_amdpal_20261208_224612.txt       # [36 CU Auto]     Deep micro-arch (AMD PAL)
    ├── gpu_deep_36cu_rusticl_20261208_224624.txt      # [36 CU Auto]     Deep micro-arch (Rusticl ACO)
    ├── gpu_bench_36cu_20261208_230243.txt             # [36 CU OC-A]     1430/2250 Highest Clocks (PAL)
    ├── gpu_deep_36cu_amdpal_20261208_230248.txt       # [36 CU OC-A]     Deep micro-arch (AMD PAL)
    ├── gpu_deep_36cu_rusticl_20261208_230254.txt      # [36 CU OC-A]     Deep micro-arch (Rusticl ACO)
    ├── gpu_bench_36cu_20261208_230559.txt             # [36 CU OC-B]     1500/2250 Highest Clocks (PAL)
    ├── gpu_deep_36cu_amdpal_20261208_230604.txt       # [36 CU OC-B]     Deep micro-arch (AMD PAL)
    └── gpu_deep_36cu_rusticl_20261208_230610.txt      # [36 CU OC-B]     Deep micro-arch (Rusticl ACO)
```

### Direct File Navigation
| File | Purpose |
| :--- | :--- |
| [`REPORT.md`](./REPORT.md) | Complete technical write-up: topology, math verification, compiler IR/ISA disassembly excerpts, Windows DX12 cross-check, and methodological limitations |
| [`scripts/gpu_cu_bench.py`](./scripts/gpu_cu_bench.py) | OpenCL benchmark for FP32 peak, GDDR5 Triad BW, PCIe H2D/D2H, branch divergence, workgroup granularity (`1–256`), occupancy (`1–1440` WGs), and cache cliffs (`8 KiB–16 MiB`) |
| [`scripts/gpu_arch_deep.py`](./scripts/gpu_arch_deep.py) | Deep GCN 4 suite (`--platform auto\|amd\|rusticl`): `v_fma_f32` vs `v_mad_f32`, 32-bank LDS conflicts (`Stride 0–32`), SALU/VALU co-issue, and VGPR spill (`4–160` live vars) |
| [`setup/dual-uki-4cu-notes.md`](./setup/dual-uki-4cu-notes.md) | Reproducible Arch Linux `systemd-boot` dual-UKI configuration for cutting 36 CUs → 4 CUs (`1 CU/SE`) safely |
| [`setup/4cu-sandbox.sh`](./setup/4cu-sandbox.sh) | Rootless Podman launcher passing `/dev/dri` + Wayland/XWayland sockets into an ephemeral Arch container |

---

## Test Environment

| Component | Details |
| :--- | :--- |
| **GPU** | AMD Radeon RX 580 8GB (`Polaris20 XTX` / `gfx803`, `4 SE × 1 SA × 9 CU = 36 CUs`, `2,304 SPs`, `2 MiB L2`, `256-bit GDDR5`) |
| **Host System** | Intel Core i7-4790, Gigabyte `GA-H81M-H` (Intel H81, PCIe `Gen2 x16` / `5.00 GT/s` cap, no PCIe Atomics for `amdkfd`/ROCm), 16 GiB DDR3-1600, DeepCool GamerStorm `PF500X` 500W, Resizable BAR disabled |
| **OS & Kernel** | Arch Linux (`7.3.7-arch1-1`, DRM `3.64.0`), `LACT` for P-state & DPM control |
| **OpenCL Runtimes** | `AMD Accelerated Parallel Processing (3380.4 PAL,HSAIL)` and `Mesa Rusticl (26.3.1-arch1.3, ACO)` |

---

## Key Empirical Highlights

### 1. Controlled Silicon Scaling (`4 CU` vs. `36 CU` at Identical `1500 / 2250 MHz`)
Locking both `4-CU` and `36-CU` modes to `1500 MHz SCLK / 2250 MHz MCLK` (`Highest Clocks`) eliminates DPM ramp-up skew and exposes true architectural scaling:

| Metric | **4 CU OC-B** (`256 SP`) | **36 CU OC-B** (`2304 SP`) | Scaling (`36 / 4`) | Bottleneck Domain |
| :--- | ---: | ---: | :---: | :--- |
| **Peak FP32 (`-cl-mad-enable`)** | `742.5 GFLOPS` | **`6,616.0 GFLOPS`** | **8.91×** | Compute (`CU × SCLK`) |
| **Peak FP32 (`Rusticl mad()`)** | `378.2 GFLOPS` | `3,354.3 GFLOPS` | **8.87×** | Compute (`CU × SCLK`) |
| **SALU-Only (`11` int ops/iter)** | `39.61 ms` | `4.52 ms` | **8.76×** | Per-CU Scalar ALU (`SCLK`) |
| **LDS Conflict-Free (`Stride 1`)** | `24.64 G ops/s` | `196.18 G ops/s` | **7.96×** | Per-CU LDS + Tail-Wave (`8.00×` cap for `256 WG`) |
| **8 KiB L1 Cache (`64 WG`)** | `11,367.9 M hops/s` | `27,306.7 M hops/s` | **2.40×** | Aggregate L1 (`64 KiB` vs `576 KiB`) |
| **VRAM Triad Bandwidth** | `177.0 GB/s` | **`233.3 GB/s`** | **1.32×** | Shared 256-bit GDDR5 (`MCLK`) |
| **16 MiB Random VRAM (`64 WG`)** | `2,094.5 M hops/s` | `2,401.9 M hops/s` | **1.15×** | Shared GDDR5 Memory Controller |
| **Occupancy `1 WG` (`64` thr)** | `153.8 M hops/s` | `152.8 M hops/s` | **0.99×** | Single Wavefront Latency |
| **PCIe Host ↔ GPU (`64 MiB`)** | `6.69 / 6.80 GB/s` | `6.77 / 6.87 GB/s` | **1.01×** | Host PCIe Gen2 x16 Bus |

### 2. Core Architectural & Compiler Discoveries
- **Core Isolation Limits (`1 CU = 64 SPs`):** Consumer GCN 4 lacks hardware partitioning (SR-IOV/MIG), and Haswell lacks PCIe Atomics for ROCm `HSA_CU_MASK`. Boot-time `amdgpu.disable_cu` keeping 1 CU/SE (`4 CUs` total) safely isolates core count without triggering the Polaris Reset Bug or empty-SE compositor hangs.
- **The `1 : 2 : 4` Arithmetic Ladder (`AMD PAL` vs. `Mesa Rusticl ACO`):** On `gfx803`, `v_fma_f32` runs at **1/4 rate** (`1,681.6 GFLOPS`), whereas `v_mad_f32` runs at **full rate** (`6,618.2 GFLOPS`, **95.75%** of `6,912 GFLOPS` peak). Captured NIR/ACO dumps prove upstream `libclc`/Rusticl flags `mad()` as `no-contract`, forcing ACO to emit split `v_mul_f32` + `v_add_f32` (**1/2 rate**, `3,354.3 GFLOPS`).
- **VGPR Pressure & Verified `ACO` Register Spill:** At `~160` live variables, `AMD PAL` keeps `0 B` scratch spill (`-15.0%` pure occupancy drop at `4 CUs`, `0.0%` at `36 CUs`), whereas `ACO` caps allocation at `v0..v127` (`128` VGPRs) and emits `buffer_store_dword` / `buffer_load_dword` (`storage:vgpr_spill`, **`160 B/thread`**), slashing throughput by **-59.0%** (`4 CUs`) and **-39.6%** (`36 CUs`).
- **DPM & Clock-Domain Separation:** Comparing `1430/2250` vs `1500/2250` (`+4.90% SCLK`) scales compute, L1, L2 (`512 KiB`), and LDS linearly by `+4.79%–+4.93%`, while `4 MiB` (`4,434.1` vs `4,434.1 M hops/s`) marks the exact transition to `MCLK`. Disabling idle DPM via `Highest Clocks` doubles PCIe throughput (`3.39 → 6.87 GB/s`, `Gen1 → Gen2 x16`) and raises `36-CU` Triad BW (`132.3 → 233.3 GB/s`).
- **SALU Co-Issue & LDS Bank Behavior:** Both compilers scalarize uniform integer math onto SALU with **`95.2%–98.8%`** parallel overlap alongside VALU. LDS `Stride 0` matches `Stride 1` (`1.00×` hardware broadcast), while `Stride 32` causes 64-lane single-bank contention (**`4.14×–4.17×`** slowdown in PAL).

---

## Raw Benchmark Logs Index

| Operating Mode | Clocks / DPM | `gpu_cu_bench.py` (PAL) | `gpu_arch_deep.py` (AMD PAL) | `gpu_arch_deep.py` (Rusticl ACO) |
| :--- | :--- | :--- | :--- | :--- |
| **4 CU Auto** | `1145–1366 / 300 MHz` (`Auto`) | [`gpu_bench_4cu_20261208_221810.txt`](./results/gpu_bench_4cu_20261208_221810.txt) | [`gpu_deep_4cu_amdpal_20261208_223746.txt`](./results/gpu_deep_4cu_amdpal_20261208_223746.txt) | [`gpu_deep_4cu_rusticl_20261208_223756.txt`](./results/gpu_deep_4cu_rusticl_20261208_223756.txt) |
| **4 CU OC-B** | `1500 / 2250 MHz` (`Highest`) | [`gpu_bench_4cu_20261208_234057.txt`](./results/gpu_bench_4cu_20261208_234057.txt) | [`gpu_deep_4cu_amdpal_20261208_234103.txt`](./results/gpu_deep_4cu_amdpal_20261208_234103.txt) | [`gpu_deep_4cu_rusticl_20261208_234122.txt`](./results/gpu_deep_4cu_rusticl_20261208_234122.txt) |
| **36 CU Auto** | `600–1366 / 300 MHz` (`Auto`) | [`gpu_bench_36cu_20261208_224537.txt`](./results/gpu_bench_36cu_20261208_224537.txt) | [`gpu_deep_36cu_amdpal_20261208_224612.txt`](./results/gpu_deep_36cu_amdpal_20261208_224612.txt) | [`gpu_deep_36cu_rusticl_20261208_224624.txt`](./results/gpu_deep_36cu_rusticl_20261208_224624.txt) |
| **36 CU OC-A** | `1430 / 2250 MHz` (`Highest`) | [`gpu_bench_36cu_20261208_230243.txt`](./results/gpu_bench_36cu_20261208_230243.txt) | [`gpu_deep_36cu_amdpal_20261208_230248.txt`](./results/gpu_deep_36cu_amdpal_20261208_230248.txt) | [`gpu_deep_36cu_rusticl_20261208_230254.txt`](./results/gpu_deep_36cu_rusticl_20261208_230254.txt) |
| **36 CU OC-B** | `1500 / 2250 MHz` (`Highest`) | [`gpu_bench_36cu_20261208_230559.txt`](./results/gpu_bench_36cu_20261208_230559.txt) | [`gpu_deep_36cu_amdpal_20261208_230604.txt`](./results/gpu_deep_36cu_amdpal_20261208_230604.txt) | [`gpu_deep_36cu_rusticl_20261208_230610.txt`](./results/gpu_deep_36cu_rusticl_20261208_230610.txt) |

---

## Quick Start (Reproducing on Arch Linux)

```bash
# 1. Install OpenCL + Python dependencies (and amdgpu_top for hardware inspection)
sudo pacman -S --needed opencl-mesa python-pyopencl python-numpy amdgpu_top

# 2. Verify active CUs
amdgpu_top -d | grep -E "Shader Engine|CU per SA|Total Compute Unit|Peak FP32"

# 3. Run scaling & cache-hierarchy benchmark
python scripts/gpu_cu_bench.py

# 4. Run deep micro-arch & compiler benchmark (default auto / explicit rusticl / amd)
python scripts/gpu_arch_deep.py
python scripts/gpu_arch_deep.py --platform rusticl
python scripts/gpu_arch_deep.py --platform amd
```

*Note: The archived raw logs in `results/` retain their original Indonesian CLI section labels from the initial test runs; `scripts/*.py` have been translated to English. Both scripts automatically write timestamped logs to `~/Documents/`. For full methodology caveats (sub-ms dispatch overhead, short-burst thermal scope, and Windows DX12 `3DMark Time Spy` cross-validation), see [`REPORT.md`](./REPORT.md#7-methodological-scope--limitations).*

# AMD Radeon RX 580 (GCN 4 / Polaris20 XTX) Micro-Architecture, Core Isolation & Overclocking Characterization

**Target GPU:** AMD Radeon RX 580 8GB (`Polaris20 XTX` / `Ellesmere`, PCI `0x1002:0x67DF`, Rev `0xE7`, ISA `gfx803`, VBIOS `015.050.002.001.000000` / `113-1E366CU-S5S`)  
**Host Platform:** Intel Core i7-4790 (Haswell), Gigabyte `GA-H81M-H` (Intel H81), 16 GiB DDR3-1600 (`GTT: 7958 MiB`), DeepCool GamerStorm `PF500X` (500W 80+ Bronze), PCIe Link capped at `Gen2 x16` (`5.00 GT/s`)  
**Operating System:** Arch Linux (Kernel `7.3.7-arch1-1`, DRM `3.64.0`, `systemd-boot` Dual-UKI)  
**OpenCL Stacks Evaluated:**
- `AMD Accelerated Parallel Processing (3380.4 PAL,HSAIL)`
- `Mesa Rusticl (26.3.1-arch1.3)` (`radeonsi` + `ACO` backend)

---

## 1. Hardware Topology & Platform Constraints

### 1.1 Internal Silicon Organization (`gfx803`)
From `amdgpu_top -d` and OpenCL device telemetry, the physical execution hierarchy of the RX 580 comprises:

- **Chip-Wide Geometry & Compute Hierarchy:**
  - **4 Shader Engines (SE 0–3)** × **1 Shader Array (SA/SH) per SE** × **9 Compute Units (CU) per SA** = **36 CUs** (**2,304 Stream Processors**)
  - **2,048 KiB L2 Cache** partitioned across **8 banks** (shared chip-wide)
  - **8 Render Backends (32 ROPs)**
  - **8,192 MiB GDDR5** over a **256-bit** memory bus (`~250–256 GB/s` at `1950–2000 MHz`; `288.0 GB/s` theoretical at `2250 MHz`)
  - **Hardware Command Queues:** `1 GFX`, `4 COMPUTE` (`GFX_MEC` / `GFX_MEC2`), `2 SDMA` (`DMA`)
- **Per-Compute-Unit (CU) Resources:**
  - **4 × SIMD-16 Vector ALUs (VALU):** 64 Stream Processors executing in **64-lane Wavefront lockstep** (4 cycles per 64-lane vector op per SIMD).
  - **256 KiB Vector GPR (VGPR) File:** `256` architectural 32-bit VGPRs per SIMD-16 (`64 KiB/SIMD`). Wavefront occupancy scales inversely with VGPR allocation, capped at **10 wavefronts/SIMD** (**40 wavefronts/CU** = 2,560 concurrent work-items/CU).
  - **1 × Scalar ALU (SALU) + Scalar GPRs (SGPRs):** Executes wavefront-uniform control flow, address math, and scalar integer instructions concurrently with VALU.
  - **64 KiB Local Data Share (LDS):** On-chip scratchpad organized into **32 banks × 4 bytes** (`bank = (byte_addr / 4) % 32`).
  - **16 KiB L1 Vector Cache** per CU.

### 1.2 Platform Constraints Identified at Baseline
1. **Motherboard/BIOS PCIe Gen2 Cap & Lack of PCIe Atomics:** While the Intel Core i7-4790 CPU integrates a PCIe 3.0 controller, the host platform negotiates a maximum of **`Gen2 x16` (`5.00 GT/s`, ~8.0 GB/s raw / ~6.87 GB/s measured payload)**—confirmed by the Gigabyte `GA-H81M-H` (Intel H81 chipset), whose x16 slot conforms to PCIe 2.0. Furthermore, the Haswell platform lacks **PCIe Atomics** required by `amdkfd` for `gfx803`, preventing ROCm/HSA compute and `HSA_CU_MASK` queue masking.
2. **Disabled Resizable BAR:** `CPU-Visible VRAM` is constrained to a **`256 MiB` BAR aperture** (`170 MiB` consumed at desktop idle, leaving `~83 MiB` directly CPU-mappable); larger host-device transfers rely on GTT staging and SDMA over PCIe Gen2.
3. **Aggressive Idle Power Management (DPM):** Under `Auto`, `MCLK` idles at `300 MHz` and `PCIe` drops to `Gen1` (`2.50 GT/s`), introducing measurable ramp-up lag on sub-5 ms micro-dispatches unless `Highest Clocks` is enforced.

---

## 2. Core Isolation Investigation & Dual-UKI Architecture

### 2.1 Granularity & Partitioning Limits
- **Minimum Addressable Unit:** Individual Stream Processors cannot be isolated; GCN 4 schedules work at a minimum granularity of **1 CU (64 SPs)**—arbitrary allocations like "10 or 100 cores" do not exist in hardware.
- **No Hardware Multi-Tenancy:** Consumer Polaris lacks `SR-IOV` (`AMD MxGPU`) and hardware partitioning (`MIG`). Graphics (`radeonsi`/`radv`) and Mesa OpenCL (`Rusticl`) share all active CUs dynamically.
- **Symmetrical 4-CU Selection (`1 CU/SE`):** `amdgpu.disable_cu` is `0444` (read-only) in sysfs, evaluated strictly during driver initialization. Disabling all CUs within any Shader Engine risks rasterizer hangs; keeping `CU 0` enabled across all 4 SEs (`0.0.0`, `1.0.0`, `2.0.0`, `3.0.0`) yields a stable, symmetrical **4-CU (`256 SP`, `686 GFLOPS` nominal)** configuration. Runtime module unloading (`modprobe -r amdgpu`) from TTY was avoided due to the **AMD Polaris Reset Bug**.

### 2.2 Non-Destructive Dual-UKI & Ephemeral Sandbox
- **Boot Isolation:** A secondary Unified Kernel Image (`/boot/EFI/Linux/arch-linux-4cu.efi`) boots into `systemd.unit=multi-user.target` with 32 CUs disabled in `/etc/kernel/cmdline-4cu`, leaving the primary `arch-linux.efi` (`36 CUs`) completely untouched.
- **Container Isolation (`~/.local/bin/4cu-sandbox`):** Pairs `labwc` + `foot` with ephemeral rootless `podman` (`--rm`, `--shm-size=1g`, `--group-add keep-groups`, `--device /dev/dri`, Wayland/XWayland socket pass-through). Mapping host UID to container `UID 0` (without `--userns=keep-id`) enables `pacman` inside the sandbox while preserving host `systemd-logind` `/dev/dri` ACLs.
- **Desktop Behavior at 4 CUs:** Full Wayland desktop compositing, blurred terminal UI, LACT telemetry, and Brave browsing remained smooth with 89% of CUs disabled, showing desktop interactivity depends primarily on ROPs, scanout, and shared GDDR5 bandwidth.

---

## 3. Master Cross-Configuration Scaling (4 CU vs. 36 CU, Auto vs. Locked OC)

All measurements below (`gpu_cu_bench.py` + `gpu_arch_deep.py`) were recorded under **`AMD PAL (3380.4)`**; crucially, adding **`4 CU OC-B` (`1500/2250`)** isolates **pure CU-count scaling** (`36 CU OC-B / 4 CU OC-B`) free of DPM and power-limit bias:

| Benchmark Metric | **4 CU Auto** | **4 CU OC-B** (`1500/2250`) | **36 CU Auto** | **36 CU OC-A** (`1430/2250`) | **36 CU OC-B** (`1500/2250`) | **Pure Silicon Scaling** (`36 OC-B / 4 OC-B`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Idle Clock (`SCLK`/`MCLK`)** | `1145/300` | `1500/2250` | `600/300` | `1430/2250` | `1500/2250` | — |
| **Idle Temp / Power** | `42.0°C / 43.2W` | `46.0°C / 60.9W` | `38.0°C / 35.0W` | `43.0°C / 60.7W` | `46.0°C / 60.7W` | — |
| **Peak FP32 (`fma()`)** | `163.6 GF` | `175.2 GF` | `1,480.0 GF` | `1,603.2 GF` | **`1,681.5 GF`** | **9.60×** *(see §3.2)* |
| **Peak FP32 (`mad()`)** | `686.2 GF` | `716.5 GF` | `6,023.6 GF` | `6,310.0 GF` | **`6,618.2 GF`** | **9.24×** |
| **Peak FP32 (`-cl-mad-enable`)** | `686.2 GF` | **`742.5 GF`** | `6,021.8 GF` | `6,308.0 GF` | **`6,616.0 GF`** | **8.91×** |
| **VRAM Triad BW (`64 MiB`×3)** | `150.7 GB/s` | `177.0 GB/s` | `132.3 GB/s` | `232.5 GB/s` | **`233.3 GB/s`** | **1.32×** |
| **PCIe H2D / D2H (`64 MiB`)** | `3.47 / 3.45` | `6.69 / 6.80` | `3.39 / 3.38` | `6.64 / 6.68` | **`6.77 / 6.87`** | **1.01×** |
| **Branch Uniform (`ms`)** | `5.42 ms` | `4.94 ms` | `0.66 ms` | `0.63 ms` | **`0.60 ms`** | **8.23×** |
| **Branch Divergent (`ms`)** | `10.83 ms` | `10.15 ms` | `1.32 ms` | `1.25 ms` | **`1.20 ms`** | **8.46×** |
| **Divergence Ratio** | **2.00×** | **2.05×** | **2.00×** | **2.00×** | **2.00×** | — |

### 3.1 Strict `SCLK` vs. `MCLK` Domain Isolation & DPM Artifacts
1. **Clock-Domain Decoupling (`36 CU OC-A 1430/2250` vs. `36 CU OC-B 1500/2250`):**
   Raising `SCLK` by **`+4.90%` (`1500/1430 = 1.0490×`)** at fixed `2250 MHz` `MCLK` increased all compute and on-chip cache metrics proportionally:
   - `v_mad_f32` (`AMD PAL`): `6,310.0 → 6,618.2 GFLOPS` (**`1.0488×`**, **95.75%** of `6,912.0 GFLOPS` peak; `OC-A` hit **95.76%** of `6,589.4 GFLOPS`).
   - `v_mul+v_add` (`Rusticl`): `3,196.8 → 3,354.3 GFLOPS` (**`1.0493×`**).
   - `v_fma_f32` (`AMD PAL`): `1,603.3 → 1,681.6 GFLOPS` (**`1.0488×`**).
   - `LDS Stride 1`: `187.16 → 196.18 G ops/s` (**`1.0482×`**).
   - `8 KiB L1` / `512 KiB L2`: `+4.79%` / `+4.84%`, proving **L1 and L2 caches run synchronously in the `SCLK` domain**.
   In contrast, `VRAM Triad BW` (`232.5` vs `233.3 GB/s`) and `16 MiB` random pointer-chase (`2,400.1` vs `2,401.9 M hops/s`) stayed unchanged, confirming **zero power/thermal throttling** during burst runs and strict isolation to `MCLK`.
2. **Resolving the `4 CU Auto` vs. `36 CU Auto` VRAM Inversion:**
   Under `Auto`, `4 CU` (`150.7 GB/s`) paradoxically outperformed `36 CU` (`132.3 GB/s`, `0.88×`) because `36 CU`'s `1.52 ms` burst finished before `MCLK` (`300 MHz` idle) ramped cleanly, combined with heavy 36-CU contention. Locking both to `1500/2250` (`Highest Clocks`) revealed the true physical ratio: `4 CUs` drive **`177.0 GB/s`** vs. `36 CUs` at **`233.3 GB/s`** (**`1.32×`**, **81.0%** of `288.0 GB/s` raw peak—confirming zero GDDR5 EDC error-retry degradation at `2250 MHz`).
3. **PCIe DPM Bottleneck (`3.39 GB/s` → `6.87 GB/s`):**
   `PP_PCIE_DPM_MASK` downclocks the idle link to `Gen1` (`2.50 GT/s`); `Highest Clocks` locks `Gen2 x16` (`5.00 GT/s`), doubling Host↔GPU throughput identically on both `4 CU` (`6.69/6.80`) and `36 CU` (`6.77/6.87`, **`1.01×`**).

### 3.2 Amortized Dispatch Overhead & Why `4 CU Auto` Matched Stock Peak
- On `36 CU OC-B`, the `5.19 ms` `v_mad_f32` run hits `95.75%` of `6,912 GFLOPS`, while `20.43 ms` `v_fma_f32` hits `97.32%` (`1,681.6 / 1,728`). This difference stems from a fixed **OpenCL dispatch/profiling overhead of `~0.14–0.15 ms`** (~2.8% of `5.19 ms`, ~0.7% of `20.43 ms`).
- On `4 CU Auto`, `gpu_arch_deep.py` `mad()` ran for `50.07 ms`, amortizing that `~0.14 ms` overhead down to `0.3%` and achieving `686.2 GFLOPS` (**98.1%** of the VBIOS `1366 MHz` boost ceiling `699.4 GFLOPS`).
- Note on `4 CU OC-B` `~200 ms` `fma()` runs (`166.5–175.2 GFLOPS` vs `186.8` ideal at `1500 MHz`): because benchmarks executed from an active Wayland desktop sharing the only 4 enabled CUs, periodic compositor redraws during `200 ms` kernels introduced slight variance (`-6%` to `-10%`), whereas shorter `46.28 ms` `-cl-mad-enable` achieved **`742.5 GFLOPS` (96.7% of `768.0 GFLOPS` peak)** (`8.91×` scaling).

---

## 4. Micro-Architectural & Memory Hierarchy Results (`gpu_cu_bench.py`)

### 4.1 Sub-Wavefront Workgroup Granularity (`wg_alu`, `65,536` Work-Items × `2,048` Iters)
| Local Size | **4 CU Auto** | **4 CU OC-B** (`1500/2250`) | **36 CU Auto** | **36 CU OC-B** (`1500/2250`) | Hardware Lane Utilization |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1** | `419.32 ms` \| `2.6` (**1.6%**) | `382.58 ms` \| `2.8` (**1.6%**) | `49.71 ms` \| `21.6` (**1.8%**) | `42.51 ms` \| `25.3` (**1.9%**) | `1 / 64` (`1.56%`) |
| **16** | `26.23 ms` \| `40.9` (**25.1%**) | `24.84 ms` \| `43.2` (**24.2%**) | `3.02 ms` \| `355.9` (**28.8%**) | `2.75 ms` \| `391.1` (**28.8%**) | `16 / 64` (`25.0%`) |
| **32** | `13.14 ms` \| `81.7` (**50.2%**) | `11.96 ms` \| `89.7` (**50.2%**) | `1.59 ms` \| `677.2` (**54.9%**) | `1.44 ms` \| `744.7` (**54.8%**) | `32 / 64` (`50.0%`) |
| **64** | `6.60 ms` \| `162.8` (**100.0%**) | `6.00 ms` \| `178.8` (**100.0%**) | `0.87 ms` \| `1,234.1` (**100.0%**) | `0.79 ms` \| `1,359.0` (**100.0%**) | `64 / 64` (`100.0%`) |
| **256** | `6.60 ms` \| `162.8` (**100.0%**) | `6.00 ms` \| `178.8` (**100.0%**) | `0.87 ms` \| `1,234.1` (**100.0%**) | `0.79 ms` \| `1,359.0` (**100.0%**) | `4 × 64` (`100.0%`) |

- Note how `~0.14 ms` fixed overhead affects sub-millisecond `36 CU OC-B` (`0.79 ms` → `1,359 GFLOPS` vs `1.0737 GFLOP / 0.64 ms = 1,681 GFLOPS`), whereas `4 CU OC-B` (`6.00 ms`) retains full efficiency (`9.04×` scaling at `WG=1`, `7.60×` apparent at `WG=64` due to that `~0.14 ms` floor).

### 4.2 Wavefront Latency Hiding (`pointer_chase` on `16 MiB` Cyclic Permutation)
| Dispatch Scale | **4 CU Auto** | **4 CU OC-B** | **36 CU Auto** | **36 CU OC-B** | Ratio (`36 OC-B / 4 OC-B`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **1 WG** (`64` thr) | `53.8 M hops/s` | `153.8 M hops/s` | `87.8 M hops/s` | `152.8 M hops/s` | **0.99×** |
| **4 WG** (`256` thr) | `325.7 M hops/s` | `609.5 M hops/s` | `323.3 M hops/s` | `599.0 M hops/s` | **0.98×** |
| **160 WG** (`10,240` thr) | `1,675.7 M hops/s` | `2,099.7 M hops/s` | `1,821.0 M hops/s` | **`2,433.5 M hops/s`** | **1.16×** |
| **1440 WG** (`92,160` thr) | `1,794.9 M hops/s` | `2,078.3 M hops/s` | `2,053.0 M hops/s` | `2,395.6 M hops/s` | **1.15×** |

- At `1 WG` (`0.99×`) and `4 WG` (`0.98×`), `4 CU` and `36 CU` perform identically when clocks match—proving single/few-wavefront dispatches cannot exploit extra CUs. At `160 WGs` (`10,240` threads = `40 waves/CU` on `4 CU`, `~4.4 waves/CU` on `36 CU`), the `2250 MHz` GDDR5 random-read pipeline saturates (`2.10` vs `2.43 G hops/s`).

### 4.3 Cache Hierarchy Cliffs (`64 WG` / `4,096` Threads × `512` Hops)
| Working Set | Cache/Memory Tier | **4 CU Auto** | **4 CU OC-B** | **36 CU Auto** | **36 CU OC-A** | **36 CU OC-B** | Ratio (`36 OC-B / 4 OC-B`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **8 KiB** | L1 (`16 KiB/CU`) | `10,336.9` | `11,367.9` | `24,824.2` | `26,058.1` | **`27,306.7`** | **2.40×** |
| **32 KiB** | L2 (spills L1) | `9,774.2` | `10,743.6` | `16,507.8` | `17,269.0` | **`18,204.4`** | **1.69×** |
| **512 KiB** | L2 (`2048 KiB` shared) | `5,178.7` | `5,688.9` | `10,639.0` | `11,212.3` | **`11,755.3`** | **2.07×** |
| **4 MiB** | L2 → GDDR5 Transition | `2,608.4` | `2,887.7` | `3,764.3` | **`4,434.1`** | **`4,434.1`** | **1.54×** |
| **16 MiB** | GDDR5 VRAM | `607.3` | `2,094.5` | `620.2` | `2,400.1` | **`2,401.9`** | **1.15×** |

*(Throughput in `M hops/s`.)* At **`4 MiB`** (2× the `2 MiB` L2), `OC-A` (`1430 MHz`) and `OC-B` (`1500 MHz`) record identical **`4,434.1 M hops/s`**, pinpointing the exact boundary where execution shifts from `SCLK` (L2) to `MCLK` (GDDR5).

---

## 5. Deep Micro-Architecture & Compiler Verification (`gpu_arch_deep.py` + NIR/ACO IR)

### 5.1 Arithmetic Pipeline Rates (`1 : 2 : 4`) & Verified IR/ISA Proof
| Kernel / Flag | `AMD PAL` 4 CU OC-B | `AMD PAL` 36 CU OC-B | `Rusticl` 4 CU OC-B | `Rusticl` 36 CU OC-B | Ratio (`PAL / Rusticl`, 36 OC-B) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `fma(a,b,c)` [`v_fma_f32`] | `166.5 GF` | `1,681.6 GF` | `173.1 GF` | `1,677.0 GF` | **1.00×** |
| `(a*b)+c` [default] | `707.7 GF` | **`6,618.2 GF`** | `370.0 GF` | `3,354.3 GF` | **1.97×** |
| `(a*b)+c` [`-cl-mad-enable`] | **`742.5 GF`** | `6,616.0 GF` | `351.8 GF` | `3,353.7 GF` | **1.97×** |
| `mad(a,b,c)` [`v_mad_f32`] | `716.5 GF` | **`6,618.2 GF`** | `378.2 GF` | `3,354.3 GF` | **1.97×** |

- **Compiler Inspection Proof (`RUSTICL_DEBUG=nir` + `ACO_DEBUG=liveinfo,perfinfo` on Mesa `26.3.1`):**
  *(Note: `AMD_DEBUG=cs` in `26.3.1` skipped OpenCL kernels; upstream Mesa commit `radeonsi: Select OpenCL kernels with AMD_DEBUG=cs` landed Dec 2, 2026 and is not yet in `26.3.1`.)*
  - **`rate_fma`:** ACO emits `v1 = v_fma_f32 v1, s15, v2` (quarter-rate on `gfx803` → `1,677 GFLOPS`).
  - **`rate_mad`:** Upstream `libclc`/Rusticl lowers `mad(a,b,c)` in NIR to non-contractable ops (`%22 = fmul %20, %5 // no-contract`; `%23 = fadd %22, %7 // no-contract`). ACO honors `no-contract` inside the loop and emits two split vector instructions (**half-rate** → `3,354.3 GFLOPS`):

```text
(no-contract)(SzInfNaNPreserve)v1 = v_mul_f32 s15, v1
(no-contract)(SzInfNaNPreserve)v1 = v_add_f32 s0, v1
```

*(Outside the loop, ACO still uses `v_mad_f32 s1, v1, 1.0` for initialization; `AMD PAL` fuses the entire loop to full-rate `v_mad_f32` → `6,618.2 GFLOPS`.)*

### 5.2 LDS Bank Conflicts & Tail-Wave Quantization (`256 WG`, `32 Banks × 4 Bytes`)
| Access Pattern | `PAL` 4 CU OC-B | `PAL` 36 CU OC-B | `Rusticl` 4 CU OC-B | `Rusticl` 36 CU OC-B | Scaling (`36 / 4` PAL OC-B) |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Stride 0** (Broadcast) | `2.72 ms` (`24.64`) **1.00×** | `0.34 ms` (`196.18`) **1.00×** | `2.76 ms` (`24.29`) **1.00×** | `0.40 ms` (`167.30`) **1.00×** | **7.96×** |
| **Stride 1** (Conflict-Free) | `2.72 ms` (`24.64`) **1.00×** | `0.34 ms` (`196.18`) **1.00×** | `2.76 ms` (`24.29`) **1.00×** | `0.40 ms` (`167.30`) **1.00×** | **7.96×** |
| **Stride 2** | `2.90 ms` (`23.15`) `1.06×` | `0.36 ms` (`184.45`) `1.06×` | `2.94 ms` (`22.84`) `1.06×` | `0.42 ms` (`160.09`) `1.05×` | **7.97×** |
| **Stride 4** | `3.07 ms` (`21.83`) `1.13×` | `0.39 ms` (`173.97`) `1.13×` | `3.12 ms` (`21.54`) `1.13×` | `0.44 ms` (`152.02`) `1.10×` | **7.97×** |
| **Stride 8** | `3.42 ms` (`19.60`) `1.26×` | `0.43 ms` (`156.15`) `1.26×` | `3.46 ms` (`19.38`) `1.25×` | `0.48 ms` (`138.38`) `1.21×` | **7.97×** |
| **Stride 16** | `5.70 ms` (`11.77`) **2.09×** | `0.71 ms` (`93.96`) **2.09×** | `5.74 ms` (`11.68`) **2.08×** | `0.77 ms` (`86.80`) **1.93×** | **7.98×** |
| **Stride 32** (Bank-0) | `11.35 ms` (`5.91`) **4.17×** | `1.41 ms` (`47.43`) **4.14×** | `11.33 ms` (`5.92`) **4.10×** | `1.47 ms` (`45.55`) **3.67×** | **8.03×** |

*(Bandwidth in `G ops/s`.)*
- **Tail-Wave Quantization (`7.96×` vs. `8.00×`):** Dispatching `256` WGs divides evenly across `4 CUs` (`64 WGs/CU`), whereas on `36 CUs` `256 / 36 = 7` remainder `4`—leaving 32 CUs idle while 4 CUs execute an **8th wave**. Thus, the theoretical hardware speedup ceiling is **`64 / 8 = 8.00×`**, matching our measured **`7.96×–8.03×`** within `<0.5%`.
- **Hardware Broadcast:** `Stride 0` matches `Stride 1` identically (`1.00×`), proving single-address LDS broadcast, while 64 distinct addresses mapped to Bank 0 (`Stride 32`) serialize by **`4.14×–4.17×`** (`PAL`) / **`3.67×–4.10×`** (`Rusticl`).

### 5.3 SALU vs. VALU Co-Issue (`262,144` Items × `4,096` Iters)
| Kernel | `PAL` 4 CU OC-B | `PAL` 36 CU OC-B | `Rusticl` 4 CU OC-B | `Rusticl` 36 CU OC-B | Scaling (`36 / 4` PAL OC-B) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **VALU-Only** (`12 mad/iter`) | `36.53 ms` | `4.21 ms` | `67.75 ms` | `7.76 ms` | **8.68×** |
| **SALU-Only** (`11 ops/iter`) | `39.61 ms` | `4.52 ms` | `42.17 ms` | `4.88 ms` | **8.76×** |
| **VALU + SALU Combined** | `40.04 ms` | `4.72 ms` | `69.77 ms` | `7.90 ms` | **8.48×** |
| **Parallel Co-Issue Overlap** | **98.8%** | **95.3%** | **95.2%** | **97.2%** | — |

Both compilers scalarize uniform integer math into SGPRs/SALU (`SALU-Only` scales **`8.76×`** across CUs), executing **`95.2%–98.8%`** of secondary unit work concurrently with the primary ALU pipe.

### 5.4 VGPR Pressure & Verified ACO Scratch Spills (`cu × 40` WGs = `40 waves/CU`)
| Live Vars | `PAL` 4 CU OC-B (`Spill`) | `PAL` 36 CU OC-B (`Spill`) | `Rusticl` 4 CU OC-B (`Spill`) | `Rusticl` 36 CU OC-B (`Spill`) |
| :--- | :--- | :--- | :--- | :--- |
| **~4** | `2,098.0` (`0 B`) | `2,418.4` (`0 B`) | `2,073.9` (`0 B`) | `2,408.5` (`0 B`) |
| **~28** | `2,041.5` (`0 B`) | `2,400.3` (`0 B`) | `2,072.0` (`0 B`) | `2,403.8` (`0 B`) |
| **~56** | `2,055.9` (`0 B`) | `2,412.4` (`0 B`) | `2,070.5` (`0 B`) | `2,402.7` (`0 B`) |
| **~88** | `2,054.5` (`0 B`) | `2,436.2` (`0 B`) | `2,069.9` (`0 B`) | `2,386.5` (`0 B`) |
| **~160** | **`1,746.0`** (`0 B`) | `2,435.5` (`0 B`) | **`848.2` (`160 B`)** | **`1,441.5` (`160 B`)** |

*(Throughput in `M hops/s`.)*
- **Pure Occupancy Drop (`4 CU PAL`):** At `~160` live vars (`1 wave/SIMD` = `16` total waves on 4 CUs, `0 B` spill), reduced latency hiding drops throughput by **-15.0%** (`2,054.5 → 1,746.0 M hops/s`), whereas `36 CUs` (`144` waves) remain saturated (`2,435.5 M hops/s`).
- **Verified ACO Spill Mechanism (`chase_vgpr_160`):** `ACO_DEBUG` output directly confirms ACO capped vector allocation at **`v0..v127` (`128` VGPRs, retaining 2 waves/SIMD)** and spilled the remaining `~40` variables (`160 B`, offsets `0..140+`) to private scratch VRAM:

```text
buffer_store_dword s[4-7], v1: undef, s31, v126 offset:136 swizzled storage:vgpr_spill semantics:private
buffer_store_dword s[4-7], v1: undef, s31, v127 offset:140 swizzled storage:vgpr_spill semantics:private
buffer_load_dword  s[4-7], v1: undef, s31, v126 offset:104 swizzled storage:vgpr_spill semantics:private
```

This per-iteration scratch VRAM traffic reduced throughput by **-59.0%** on `4 CU OC-B` (`2,069.9 → 848.2`) and **-39.6%** on `36 CU OC-B` (`2,386.5 → 1,441.5`).

---

## 6. Cross-OS Corroboration (Windows DX12 vs. Arch Linux)

A baseline Windows run (`3DMark Time Spy v1.2` + `HWMonitor`) on the identical hardware scored **`4,710` Overall (*Legendary*; Platform Best `4,796`)**, **`4,907` Graphics**, and **`3,841` CPU**, recording **`1500.0 MHz` Core / `2250.0 MHz` VRAM**, **`1.256 V` max GPU voltage**, **`213.85 W` max board power**, **`69.0 °C` max temp (`3,081 RPM`)**, and **`PCIe Link Speed: 2.50 GT/s → 5.00 GT/s`**. This independently confirms both the platform's `Gen1 → Gen2 x16` DPM behavior and why LACT's power limit must exceed the `160 W` VBIOS stock limit (`220–230 W`) to sustain `1500/2250 MHz` on 36 CUs.

---

## 7. Methodological Scope & Limitations
1. **Short-Burst Envelope:** OpenCL kernels ran for `0.34–382 ms` (idle `46 °C`). Sustained 10–15 minute thermal/VRM stability under Linux LACT undervolting at `1500/2250 MHz` was not soak-tested separately from the prior Windows Time Spy pass (`213.85 W / 69 °C`).
2. **Sub-Millisecond Dispatch Floor:** `36 CU OC-B` timings below `1 ms` (`LDS 0.34 ms`, `Branch 0.60 ms`, `WG=64 0.79 ms`, `Triad 0.86 ms`) absorb a `~0.14–0.15 ms` fixed queue/event overhead, slightly understating raw asymptotic kernel throughput.
3. **Suite Runtime Scope:** `gpu_cu_bench.py` ran exclusively on `AMD PAL`; compiler comparisons (`AMD PAL` vs. `Mesa Rusticl ACO`) were performed across all micro-architectural tests in `gpu_arch_deep.py`.
4. **Active Desktop Interference in `4 CU OC-B`:** Executing `~200 ms` `fma()` bursts from an active Wayland session sharing the 4 remaining CUs introduced minor background scheduling variance (`166.5–175.2 GFLOPS` vs. `186.8` ideal).

---

## 8. Artifact Inventory
- [`setup/dual-uki-4cu-notes.md`](./setup/dual-uki-4cu-notes.md) — Dual-UKI boot guide (`default` 36 CU & `gpu4cu` 4 CU)
- [`setup/4cu-sandbox.sh`](./setup/4cu-sandbox.sh) — Ephemeral rootless `podman` + `labwc` Wayland/XWayland sandbox launcher
- [`scripts/gpu_cu_bench.py`](./scripts/gpu_cu_bench.py) — Scaling, lockstep, occupancy, and cache-cliff benchmark suite
- [`scripts/gpu_arch_deep.py`](./scripts/gpu_arch_deep.py) — Pipeline rate, LDS bank conflict, SALU co-issue, and VGPR spill suite (`--platform amd` / `rusticl`)
- [`results/`](./results) — Raw timestamped measurement logs (`4 CU` & `36 CU`, `Auto` & `OC`, `PAL` & `Rusticl`)

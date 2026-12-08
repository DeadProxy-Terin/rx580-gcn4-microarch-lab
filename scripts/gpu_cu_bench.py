#!/usr/bin/env python3
import os
os.environ.setdefault("RUSTICL_ENABLE", "radeonsi")

import sys
import time
import glob
import statistics
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
    import pyopencl as cl
except ImportError as e:
    print(f"Missing Python/OpenCL packages: {e}")
    print("Install on Arch Linux: sudo pacman -S --needed opencl-mesa python-pyopencl python-numpy")
    sys.exit(1)

KERNEL_SRC = r"""
__kernel void fp32_peak(__global float *out, const uint iters, const float b, const float c) {
    uint gid = get_global_id(0);
    float a0 = 1.0f + (float)(gid & 255) * 0.0001f;
    float a1 = a0 + 0.1f;
    float a2 = a0 + 0.2f;
    float a3 = a0 + 0.3f;

    for (uint i = 0; i < iters; i++) {
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            a0 = fma(a0, b, c);
            a1 = fma(a1, b, c);
            a2 = fma(a2, b, c);
            a3 = fma(a3, b, c);
        }
    }
    out[gid] = a0 + a1 + a2 + a3;
}

__kernel void mem_triad(__global float4 *c, __global const float4 *a, __global const float4 *b, const float s) {
    uint gid = get_global_id(0);
    c[gid] = a[gid] + s * b[gid];
}

__kernel void branch_test(__global float *out, const uint iters, const int mode) {
    uint gid = get_global_id(0);
    float x = 0.5f + (float)(gid & 1023) * 0.001f;
    int cond = (mode == 0) ? ((gid >> 6) & 1) : (gid & 1);

    if (cond == 0) {
        for (uint i = 0; i < iters; i++) {
            x = native_sin(x * 1.0001f + 0.13f);
        }
    } else {
        for (uint i = 0; i < iters; i++) {
            x = native_cos(x * 0.9999f - 0.17f);
        }
    }
    out[gid] = x;
}

__kernel void wg_alu(__global float *out, const uint iters, const float b, const float c) {
    uint gid = get_global_id(0);
    float a0 = 1.0f + (float)(gid & 127) * 0.001f;
    float a1 = a0 + 0.25f;

    for (uint i = 0; i < iters; i++) {
        a0 = fma(a0, b, c);
        a1 = fma(a1, b, c);
        a0 = fma(a0, b, c);
        a1 = fma(a1, b, c);
    }
    out[gid] = a0 + a1;
}

__kernel void pointer_chase(__global const uint *nxt, __global uint *out, const uint n_mask, const uint hops) {
    uint gid = get_global_id(0);
    uint idx = gid & n_mask;
    for (uint i = 0; i < hops; i++) {
        idx = nxt[idx];
    }
    out[gid] = idx;
}
"""

def read_sysfs_telemetry():
    info = {"sclk": "N/A", "mclk": "N/A", "temp": "N/A", "power": "N/A"}
    for dev_path in sorted(glob.glob("/sys/class/drm/card*/device")):
        try:
            if Path(dev_path, "vendor").read_text().strip() != "0x1002":
                continue
            for clk_key, fname in [("sclk", "pp_dpm_sclk"), ("mclk", "pp_dpm_mclk")]:
                p = Path(dev_path, fname)
                if p.exists():
                    for line in p.read_text().splitlines():
                        if "*" in line:
                            info[clk_key] = line.replace("*", "").split(":", 1)[-1].strip()
                            break
            for hwmon in sorted(glob.glob(f"{dev_path}/hwmon/hwmon*")):
                tp = Path(hwmon, "temp1_input")
                if tp.exists():
                    info["temp"] = f"{int(tp.read_text().strip()) / 1000:.1f} C"
                for pf in ("power1_average", "power1_input"):
                    pp = Path(hwmon, pf)
                    if pp.exists():
                        info["power"] = f"{int(pp.read_text().strip()) / 1_000_000:.1f} W"
                        break
            break
        except Exception:
            pass
    return info

def pick_amd_gpu():
    platforms = cl.get_platforms()
    fallback = None
    for plat in platforms:
        try:
            devs = plat.get_devices(device_type=cl.device_type.GPU)
        except cl.RuntimeError:
            continue
        for dev in devs:
            if fallback is None:
                fallback = (plat, dev)
            text = f"{plat.name} {dev.name} {dev.vendor}".lower()
            if any(k in text for k in ("amd", "radeon", "rusticl", "rx 580", "polaris")):
                return plat, dev
    if fallback is not None:
        return fallback
    raise RuntimeError("No OpenCL GPU device detected. Ensure opencl-mesa or an AMD OpenCL runtime is installed.")

def run_timed(queue, launch_fn, runs=5, warmup=1):
    for _ in range(warmup):
        evt = launch_fn()
        evt.wait()
    times_s = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        evt = launch_fn()
        evt.wait()
        t1 = time.perf_counter_ns()
        dt_ns = None
        try:
            s = evt.profile.start
            e = evt.profile.end
            if e > s:
                dt_ns = e - s
        except Exception:
            dt_ns = None
        times_s.append((dt_ns if dt_ns else (t1 - t0)) / 1e9)
    return statistics.median(times_s)

def make_cycle_buffer(n_elems, seed=42):
    p = np.random.default_rng(seed).permutation(n_elems).astype(np.uint32)
    nxt = np.empty(n_elems, dtype=np.uint32)
    nxt[p] = np.roll(p, -1)
    return nxt

def main():
    lines = []
    def log(s=""):
        print(s)
        lines.append(s)

    plat, dev = pick_amd_gpu()
    ctx = cl.Context([dev])
    try:
        queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    except Exception:
        queue = cl.CommandQueue(ctx)

    prg = cl.Program(ctx, KERNEL_SRC).build()
    k_fp32 = cl.Kernel(prg, "fp32_peak")
    k_triad = cl.Kernel(prg, "mem_triad")
    k_branch = cl.Kernel(prg, "branch_test")
    k_wg = cl.Kernel(prg, "wg_alu")
    k_chase = cl.Kernel(prg, "pointer_chase")

    cu = dev.max_compute_units
    tele = read_sysfs_telemetry()

    log("=" * 66)
    log(f"GPU CORE BENCHMARK  |  {cu} CU ({cu * 64} Stream Processors)")
    log("=" * 66)
    log(f"Device      : {dev.name.strip()}")
    log(f"Platform    : {plat.name.strip()} ({dev.driver_version.strip()})")
    log(f"Active CU   : {cu} CU ({cu * 64} cores)")
    log(f"VRAM / LDS  : {dev.global_mem_size // (1024**2)} MiB / {dev.local_mem_size // 1024} KiB LDS")
    log(f"Idle Clock  : SCLK {tele['sclk']} | MCLK {tele['mclk']} | {tele['temp']} | {tele['power']}")

    mf = cl.mem_flags

    # 1. Raw Scaling: Compute vs VRAM vs PCIe
    log("\n[1] RAW SCALING: COMPUTE vs VRAM vs PCIe")
    n_fp32 = 262144
    iters_fp32 = 1024
    buf_fp32 = cl.Buffer(ctx, mf.WRITE_ONLY, size=n_fp32 * 4)
    dt_fp32 = run_timed(
        queue,
        lambda: k_fp32(queue, (n_fp32,), (64,), buf_fp32, np.uint32(iters_fp32), np.float32(0.999991), np.float32(0.000013)),
        runs=5, warmup=1
    )
    gflops = (n_fp32 * iters_fp32 * 128) / dt_fp32 / 1e9
    buf_fp32.release()

    n_vec = 4194304  # 64 MiB per float4 buffer
    h_a = np.full((n_vec, 4), 1.5, dtype=np.float32)
    h_b = np.full((n_vec, 4), 2.5, dtype=np.float32)
    d_a = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=h_a)
    d_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=h_b)
    d_c = cl.Buffer(ctx, mf.WRITE_ONLY, size=h_a.nbytes)
    dt_triad = run_timed(
        queue,
        lambda: k_triad(queue, (n_vec,), (64,), d_c, d_a, d_b, np.float32(2.0)),
        runs=11, warmup=2
    )
    vram_gbps = (n_vec * 48) / dt_triad / 1e9
    d_a.release(); d_b.release(); d_c.release()

    h_pcie = np.ones(n_vec * 4, dtype=np.float32)
    h_pcie_out = np.empty_like(h_pcie)
    d_pcie = cl.Buffer(ctx, mf.READ_WRITE, size=h_pcie.nbytes)
    cl.enqueue_copy(queue, d_pcie, h_pcie, is_blocking=True)
    cl.enqueue_copy(queue, h_pcie_out, d_pcie, is_blocking=True)
    h2d_times, d2h_times = [], []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        cl.enqueue_copy(queue, d_pcie, h_pcie, is_blocking=True)
        h2d_times.append((time.perf_counter_ns() - t0) / 1e9)
        t0 = time.perf_counter_ns()
        cl.enqueue_copy(queue, h_pcie_out, d_pcie, is_blocking=True)
        d2h_times.append((time.perf_counter_ns() - t0) / 1e9)
    h2d_gbps = h_pcie.nbytes / statistics.median(h2d_times) / 1e9
    d2h_gbps = h_pcie.nbytes / statistics.median(d2h_times) / 1e9
    d_pcie.release()

    log(f"  Peak FP32 Compute  : {gflops:8.1f} GFLOPS ({dt_fp32*1000:.2f} ms)")
    log(f"  VRAM Triad BW      : {vram_gbps:8.1f} GB/s   ({dt_triad*1000:.2f} ms)")
    log(f"  PCIe Host -> GPU   : {h2d_gbps:8.2f} GB/s   | GPU -> Host : {d2h_gbps:.2f} GB/s")

    # 2. Wavefront 64 Branch Divergence
    log("\n[2] WAVEFRONT-64 LOCKSTEP: BRANCH DIVERGENCE")
    n_branch = 131072
    iters_branch = 2048
    buf_branch = cl.Buffer(ctx, mf.WRITE_ONLY, size=n_branch * 4)
    dt_uni = run_timed(
        queue,
        lambda: k_branch(queue, (n_branch,), (64,), buf_branch, np.uint32(iters_branch), np.int32(0)),
        runs=5, warmup=1
    )
    dt_div = run_timed(
        queue,
        lambda: k_branch(queue, (n_branch,), (64,), buf_branch, np.uint32(iters_branch), np.int32(1)),
        runs=5, warmup=1
    )
    buf_branch.release()
    log(f"  Uniform Branch     : {dt_uni*1000:7.2f} ms  (1 branch per wavefront)")
    log(f"  Divergent Branch   : {dt_div*1000:7.2f} ms  (even/odd lanes split within 1 wave)")
    log(f"  Divergence Penalty : {dt_div/dt_uni:7.2f}x slower")

    # 3. Workgroup Granularity
    log("\n[3] WORKGROUP GRANULARITY EFFICIENCY (WAVEFRONT-64)")
    n_wg = 65536
    iters_wg = 2048
    buf_wg = cl.Buffer(ctx, mf.WRITE_ONLY, size=n_wg * 4)
    wg_results = []
    max_wg = dev.max_work_group_size
    for wg_size in (1, 16, 32, 64, 256):
        if wg_size > max_wg:
            continue
        dt_w = run_timed(
            queue,
            lambda s=wg_size: k_wg(queue, (n_wg,), (s,), buf_wg, np.uint32(iters_wg), np.float32(0.999987), np.float32(0.000021)),
            runs=5, warmup=1
        )
        gf = (n_wg * iters_wg * 8) / dt_w / 1e9
        wg_results.append((wg_size, dt_w, gf))
    buf_wg.release()
    ref_gf = next((gf for s, _, gf in wg_results if s == 64), wg_results[-1][2])
    for wg_size, dt_w, gf in wg_results:
        eff = (gf / ref_gf) * 100.0
        log(f"  WG = {wg_size:<3}           : {dt_w*1000:7.2f} ms | {gf:7.1f} GFLOPS ({eff:5.1f}%)")

    # 4. Latency Hiding (Occupancy) on 16 MiB GDDR5
    log("\n[4] LATENCY HIDING (WAVEFRONT OCCUPANCY ON 16 MiB VRAM)")
    n_16m = 4194304
    nxt_16m = make_cycle_buffer(n_16m)
    d_nxt16 = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=nxt_16m)
    hops_occ = 1024
    mask_16m = np.uint32(n_16m - 1)
    for wgs in (1, 4, 160, 1440):
        threads = wgs * 64
        d_out = cl.Buffer(ctx, mf.WRITE_ONLY, size=threads * 4)
        dt_o = run_timed(
            queue,
            lambda t=threads, o=d_out: k_chase(queue, (t,), (64,), d_nxt16, o, mask_16m, np.uint32(hops_occ)),
            runs=5, warmup=1
        )
        mhops = (threads * hops_occ) / dt_o / 1e6
        d_out.release()
        log(f"  {wgs:>4} WG ({threads:>5} thr) : {dt_o*1000:7.2f} ms | {mhops:8.1f} M hops/s")
    d_nxt16.release()

    # 5. Cache Hierarchy Cliff (16 KiB L1 vs 2 MiB L2 vs GDDR5)
    log("\n[5] CACHE HIERARCHY CLIFFS (16 KiB L1/CU vs 2048 KiB L2 vs GDDR5)")
    cache_threads = 4096
    hops_cache = 512
    d_out_c = cl.Buffer(ctx, mf.WRITE_ONLY, size=cache_threads * 4)
    cache_sizes = [
        ("8 KiB   (L1)",    2048),
        ("32 KiB  (L2)",    8192),
        ("512 KiB (L2)",  131072),
        ("4 MiB   (VRAM)", 1048576),
        ("16 MiB  (VRAM)", 4194304),
    ]
    for label, n_elems in cache_sizes:
        arr = make_cycle_buffer(n_elems)
        d_arr = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=arr)
        dt_c = run_timed(
            queue,
            lambda a=d_arr, m=np.uint32(n_elems - 1): k_chase(queue, (cache_threads,), (64,), a, d_out_c, m, np.uint32(hops_cache)),
            runs=5, warmup=1
        )
        mhops = (cache_threads * hops_cache) / dt_c / 1e6
        d_arr.release()
        log(f"  {label:<16}   : {dt_c*1000:7.2f} ms | {mhops:8.1f} M hops/s")
    d_out_c.release()

    docs_dir = Path.home() / "Documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = docs_dir / f"gpu_bench_{cu}cu_{ts}.txt"
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "=" * 66)
    print(f"Results saved to: {out_file}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import os
os.environ.setdefault("RUSTICL_ENABLE", "radeonsi")

import sys
import time
import argparse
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

BASE_KERNELS = r"""
// 1. v_fma_f32 vs (a*b)+c vs v_mad_f32
__kernel void rate_fma(__global float *out, const uint iters, const float b, const float c) {
    uint gid = get_global_id(0);
    float a0 = 1.0f + (float)(gid & 255) * 0.0001f;
    float a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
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

__kernel void rate_mul_add(__global float *out, const uint iters, const float b, const float c) {
    uint gid = get_global_id(0);
    float a0 = 1.0f + (float)(gid & 255) * 0.0001f;
    float a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    for (uint i = 0; i < iters; i++) {
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            a0 = (a0 * b) + c;
            a1 = (a1 * b) + c;
            a2 = (a2 * b) + c;
            a3 = (a3 * b) + c;
        }
    }
    out[gid] = a0 + a1 + a2 + a3;
}

__kernel void rate_mad(__global float *out, const uint iters, const float b, const float c) {
    uint gid = get_global_id(0);
    float a0 = 1.0f + (float)(gid & 255) * 0.0001f;
    float a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    for (uint i = 0; i < iters; i++) {
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            a0 = mad(a0, b, c);
            a1 = mad(a1, b, c);
            a2 = mad(a2, b, c);
            a3 = mad(a3, b, c);
        }
    }
    out[gid] = a0 + a1 + a2 + a3;
}

// 2. LDS Bank Conflicts (64 KiB LDS, 32 banks x 4 bytes; pointer-chase inside 16 KiB LDS)
__kernel void lds_bank_test(__global uint *out, const uint stride, const uint step, const uint hops) {
    __local uint lds_arr[4096];
    uint lid = get_local_id(0);
    for (uint i = lid; i < 4096; i += 64) {
        lds_arr[i] = (i + step) & 4095u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint cur = (lid * stride) & 4095u;
    for (uint h = 0; h < hops; h++) {
        cur = lds_arr[cur];
    }
    out[get_global_id(0)] = cur;
}

// 3. SALU vs VALU Co-issue (balanced ~12 VALU mad vs ~11 integer SALU ops)
__kernel void valu_only(__global float *out, const uint iters, const float b, const float c) {
    uint gid = get_global_id(0);
    float a0 = 1.0f + (float)(gid & 255) * 0.0001f;
    float a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    for (uint i = 0; i < iters; i++) {
        a0 = mad(a0, b, c); a1 = mad(a1, b, c);
        a2 = mad(a2, b, c); a3 = mad(a3, b, c);
        a0 = mad(a0, b, c); a1 = mad(a1, b, c);
        a2 = mad(a2, b, c); a3 = mad(a3, b, c);
        a0 = mad(a0, b, c); a1 = mad(a1, b, c);
        a2 = mad(a2, b, c); a3 = mad(a3, b, c);
    }
    out[gid] = a0 + a1 + a2 + a3;
}

__kernel void salu_only(__global float *out, const uint iters, const uint s_init) {
    uint gid = get_global_id(0);
    uint s0 = s_init, s1 = s_init ^ 0x9e3779b9u;
    uint s2 = s_init + 0x517cc1b7u, s3 = s_init ^ 0x85ebca6bu;
    for (uint i = 0; i < iters; i++) {
        s0 = s0 + s3 + i;
        s1 = s1 ^ s0;
        s2 = s2 + s1;
        s3 = s3 ^ (s2 << 3);
        s0 = s0 ^ s2;
        s1 = s1 + s3;
        s2 = s2 ^ s0;
        s3 = s3 + (s1 >> 5);
    }
    out[gid] = (float)((s0 ^ s1 ^ s2 ^ s3) & 255u) + (float)(gid & 1);
}

__kernel void valu_salu_coissue(__global float *out, const uint iters, const float b, const float c, const uint s_init) {
    uint gid = get_global_id(0);
    float a0 = 1.0f + (float)(gid & 255) * 0.0001f;
    float a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    uint s0 = s_init, s1 = s_init ^ 0x9e3779b9u;
    uint s2 = s_init + 0x517cc1b7u, s3 = s_init ^ 0x85ebca6bu;
    for (uint i = 0; i < iters; i++) {
        a0 = mad(a0, b, c); s0 = s0 + s3 + i;
        a1 = mad(a1, b, c); s1 = s1 ^ s0;
        a2 = mad(a2, b, c); s2 = s2 + s1;
        a3 = mad(a3, b, c); s3 = s3 ^ (s2 << 3);
        a0 = mad(a0, b, c); s0 = s0 ^ s2;
        a1 = mad(a1, b, c); s1 = s1 + s3;
        a2 = mad(a2, b, c); s2 = s2 ^ s0;
        a3 = mad(a3, b, c); s3 = s3 + (s1 >> 5);
        a0 = mad(a0, b, c); a1 = mad(a1, b, c);
        a2 = mad(a2, b, c); a3 = mad(a3, b, c);
    }
    out[gid] = a0 + a1 + a2 + a3 + (float)((s0 ^ s1 ^ s2 ^ s3) & 255u) * 0.0001f;
}
"""

def gen_vgpr_kernel(n_regs):
    init_lines = ["float r0 = native_sin((float)gid * 0.013f + 0.1f);"]
    for i in range(1, n_regs):
        fn = "native_cos" if (i % 2) else "native_sin"
        init_lines.append(f"float r{i} = {fn}(r{i-1} + {(i%17)*0.03 + 0.05:.3f}f);")
    if_lines = ["r0 = mad(r0, 1.0001f, (float)cur);"]
    for i in range(1, n_regs):
        if_lines.append(f"r{i} = mad(r{i}, 1.0001f, r{i-1});")
    sum_expr = " + ".join(f"r{i}" for i in range(n_regs))
    return f"""
__kernel void chase_vgpr_{n_regs}(__global const uint *nxt, __global uint *out, const uint n_mask, const uint hops, const uint sentinel) {{
    uint gid = get_global_id(0);
    uint cur = gid & n_mask;
    {' '.join(init_lines)}
    for (uint i = 0; i < hops; i++) {{
        cur = nxt[cur];
        if (cur == sentinel) {{
            {' '.join(if_lines)}
        }}
    }}
    float acc = {sum_expr};
    out[gid] = cur ^ as_uint(acc);
}}
"""

def pick_gpu(prefer="auto"):
    platforms = cl.get_platforms()
    candidates = []
    for plat in platforms:
        try:
            devs = plat.get_devices(device_type=cl.device_type.GPU)
        except cl.RuntimeError:
            continue
        for dev in devs:
            candidates.append((plat, dev))
    if not candidates:
        raise RuntimeError("No OpenCL GPU device found.")

    if prefer == "rusticl":
        for plat, dev in candidates:
            if "rusticl" in plat.name.lower():
                return plat, dev
    elif prefer == "amd":
        for plat, dev in candidates:
            if "accelerated parallel" in plat.name.lower() or "pal" in dev.driver_version.lower():
                return plat, dev

    for plat, dev in candidates:
        text = f"{plat.name} {dev.name} {dev.vendor}".lower()
        if any(k in text for k in ("amd", "radeon", "ellesmere", "rusticl", "rx 580")):
            return plat, dev
    return candidates[0]

def run_timed(launch_fn, runs=5, warmup=1):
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=["auto", "amd", "rusticl"], default="auto")
    args = parser.parse_args()

    lines = []
    def log(s=""):
        print(s)
        lines.append(s)

    plat, dev = pick_gpu(args.platform)
    ctx = cl.Context([dev])
    try:
        queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    except Exception:
        queue = cl.CommandQueue(ctx)

    vgpr_counts = [4, 28, 56, 88, 160]
    vgpr_src = "\n".join(gen_vgpr_kernel(n) for n in vgpr_counts)
    prg = cl.Program(ctx, BASE_KERNELS + "\n" + vgpr_src).build()
    prg_mad_opt = cl.Program(ctx, BASE_KERNELS).build(options=["-cl-mad-enable"])

    cu = dev.max_compute_units
    mf = cl.mem_flags

    log("=" * 68)
    log(f"GCN4 DEEP MICRO-ARCH BENCHMARK  |  {cu} CU ({cu * 64} Cores)")
    log("=" * 68)
    log(f"Device   : {dev.name.strip()}")
    log(f"Platform : {plat.name.strip()} ({dev.driver_version.strip()})")

    # [1] v_mad_f32 vs a*b+c vs v_fma_f32
    log("\n[1] ARITHMETIC PIPELINE: v_fma_f32 vs (a*b+c) vs v_mad_f32")
    n_rate = 262144
    iters_rate = 1024
    buf_rate = cl.Buffer(ctx, mf.WRITE_ONLY, size=n_rate * 4)
    k_fma = cl.Kernel(prg, "rate_fma")
    k_muladd_def = cl.Kernel(prg, "rate_mul_add")
    k_muladd_opt = cl.Kernel(prg_mad_opt, "rate_mul_add")
    k_mad = cl.Kernel(prg, "rate_mad")

    rate_tests = [
        ("fma(a,b,c) [v_fma_f32]",       k_fma),
        ("(a*b)+c    [default]",         k_muladd_def),
        ("(a*b)+c    [-cl-mad-enable]",  k_muladd_opt),
        ("mad(a,b,c) [v_mad_f32]",       k_mad),
    ]
    rate_res = []
    for label, knl in rate_tests:
        dt = run_timed(
            lambda k=knl: k(queue, (n_rate,), (64,), buf_rate, np.uint32(iters_rate), np.float32(0.999991), np.float32(0.000013)),
            runs=5, warmup=1
        )
        gf = (n_rate * iters_rate * 128) / dt / 1e9
        rate_res.append((label, dt, gf))
    buf_rate.release()
    base_gf = rate_res[0][2]
    for label, dt, gf in rate_res:
        log(f"  {label:<28} : {gf:7.1f} GFLOPS ({dt*1000:6.2f} ms | {gf/base_gf:4.2f}x)")

    # [2] LDS Bank Conflicts
    log("\n[2] LDS BANK CONFLICTS (64 KiB LDS, 32 BANK x 4 BYTE)")
    n_lds = 16384  # 256 WG x 64
    hops_lds = 4096
    buf_lds = cl.Buffer(ctx, mf.WRITE_ONLY, size=n_lds * 4)
    k_lds = cl.Kernel(prg, "lds_bank_test")
    lds_strides = [
        (0,  "Broadcast (same addr)"),
        (1,  "Conflict-Free (0-way)"),
        (2,  "Stride 2"),
        (4,  "Stride 4"),
        (8,  "Stride 8"),
        (16, "Stride 16"),
        (32, "Full Bank-0 Conflict"),
    ]
    lds_res = []
    for st, desc in lds_strides:
        dt = run_timed(
            lambda s=st: k_lds(queue, (n_lds,), (64,), buf_lds, np.uint32(s), np.uint32(1), np.uint32(hops_lds)),
            runs=5, warmup=1
        )
        lds_res.append((st, desc, dt))
    buf_lds.release()
    ref_lds = next(dt for st, _, dt in lds_res if st == 1)
    for st, desc, dt in lds_res:
        gops = (n_lds * hops_lds) / dt / 1e9
        log(f"  Stride {st:<2} ({desc:<21}) : {dt*1000:6.2f} ms | {gops:6.2f} G ops/s ({dt/ref_lds:5.2f}x)")

    # [3] SALU Co-Issue
    log("\n[3] SCALAR UNIT (SALU) vs VECTOR UNIT (VALU) CO-ISSUE")
    n_co = 262144
    iters_co = 4096
    buf_co = cl.Buffer(ctx, mf.WRITE_ONLY, size=n_co * 4)
    k_v = cl.Kernel(prg, "valu_only")
    k_s = cl.Kernel(prg, "salu_only")
    k_vs = cl.Kernel(prg, "valu_salu_coissue")

    dt_v = run_timed(lambda: k_v(queue, (n_co,), (64,), buf_co, np.uint32(iters_co), np.float32(0.999991), np.float32(0.000013)), runs=5, warmup=1)
    dt_s = run_timed(lambda: k_s(queue, (n_co,), (64,), buf_co, np.uint32(iters_co), np.uint32(1234567)), runs=5, warmup=1)
    dt_vs = run_timed(lambda: k_vs(queue, (n_co,), (64,), buf_co, np.uint32(iters_co), np.float32(0.999991), np.float32(0.000013), np.uint32(1234567)), runs=5, warmup=1)
    buf_co.release()

    serial_sum = dt_v + dt_s
    overlap_pct = ((serial_sum - dt_vs) / min(dt_v, dt_s)) * 100.0 if min(dt_v, dt_s) > 0 else 0.0
    log(f"  VALU-Only (12 mad/iter)    : {dt_v*1000:6.2f} ms")
    log(f"  SALU-Only (11 ops/iter)    : {dt_s*1000:6.2f} ms")
    log(f"  VALU + SALU Combined       : {dt_vs*1000:6.2f} ms  (vs serial {serial_sum*1000:.2f} ms)")
    log(f"  Co-Issue Overlap           : {overlap_pct:5.1f}% secondary work hidden in parallel")

    # [4] VGPR Occupancy & Latency Hiding
    occ_wgs = cu * 40
    occ_threads = occ_wgs * 64
    log(f"\n[4] VGPR PRESSURE -> OCCUPANCY & LATENCY HIDING ({occ_wgs} WG = 40 wave/CU)")
    n_16m = 4194304
    nxt_16m = make_cycle_buffer(n_16m)
    d_nxt16 = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=nxt_16m)
    hops_vgpr = 1024
    buf_vgpr = cl.Buffer(ctx, mf.WRITE_ONLY, size=occ_threads * 4)
    mask_16m = np.uint32(n_16m - 1)
    sentinel = np.uint32(0xFFFFFFFF)

    for n_regs in vgpr_counts:
        knl = cl.Kernel(prg, f"chase_vgpr_{n_regs}")
        try:
            priv_bytes = knl.get_work_group_info(cl.kernel_work_group_info.PRIVATE_MEM_SIZE, dev)
        except Exception:
            priv_bytes = -1
        dt_g = run_timed(
            lambda k=knl: k(queue, (occ_threads,), (64,), d_nxt16, buf_vgpr, mask_16m, np.uint32(hops_vgpr), sentinel),
            runs=5, warmup=1
        )
        mhops = (occ_threads * hops_vgpr) / dt_g / 1e6
        priv_str = f"{priv_bytes} B" if priv_bytes >= 0 else "N/A"
        log(f"  Live Vars ~{n_regs:<3} (Spill: {priv_str:<5}) : {dt_g*1000:6.2f} ms | {mhops:7.1f} M hops/s")

    buf_vgpr.release()
    d_nxt16.release()

    docs_dir = Path.home() / "Documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    plat_tag = "rusticl" if "rusticl" in plat.name.lower() else "amdpal"
    out_file = docs_dir / f"gpu_deep_{cu}cu_{plat_tag}_{ts}.txt"
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "=" * 68)
    print(f"Results saved to: {out_file}")

if __name__ == "__main__":
    main()

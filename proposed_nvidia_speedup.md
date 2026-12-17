# Proposed: NVIDIA / CUDA Inference Speedups for Vertex (`llm`, `nn`, `tensor`, `std/gpu`, `obsidian`)

Written 2026-12-17. Based on live head-to-head benchmarks, per-op micro-profiling, and PTX inspection of **Qwen3-0.6B (`BF16`)** running on an **NVIDIA GeForce RTX 3090** (Ampere `sm_86`, 82 SMs, 24 GB GDDR6X, 936 GB/s peak bandwidth, 142 TFLOP/s dense BF16/FP16 Tensor Core peak, 35.6 TFLOP/s FP32 peak) inside a Linux x86-64 WSL2 container (`CUDA UMD 13.4`, `vertex 0.2.0` + x86-64 `Select` flags fix, vs `llama.cpp b13418` CUDA 12.8).

---

## 1. Benchmark Results: Vertex `llm` vs `llama.cpp`

Both ran the exact same file: `unsloth/Qwen3-0.6B-GGUF` (`Qwen3-0.6B-BF16.gguf`, 1.11 GiB / 1.198 GB, 596M params, 28 layers, `hidden=1024`, `mlp=3072`, `heads=16`, `kvHeads=8`, `headDim=128`, `vocab=151936`, F16 KV cache).

### 1.1 End-to-End Throughput (`Session.feedBlocking` vs `llama-bench`)

| Benchmark | Vertex `llm` (CUDA) | `llama.cpp` (CUDA, FA=1, Graphs ON) | `llama.cpp` (FA=0) | `llama.cpp` (Graphs OFF) | Gap vs `llama.cpp` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp32` (32-tok prompt) | **166.9 tok/s** (191.7 ms) | **5,214.6 tok/s** (6.1 ms) | — | — | **31.2×** |
| `pp128` (128-tok prompt) | **287.2 tok/s** (445.6 ms) | **20,841.5 tok/s** (6.1 ms) | — | — | **72.6×** |
| `pp256` (256-tok prompt) | **315.7 tok/s** (811.0 ms) | **28,664.8 tok/s** (8.9 ms) | 22,745.1 tok/s | 23,283.4 tok/s | **90.8×** |
| `pp512` (512-tok prompt) | **270.3 tok/s** (1,893.8 ms) | **31,916.3 tok/s** (16.0 ms) | 24,113.9 tok/s | — | **118.1×** |
| `tg` @ `d=0` (decode) | **10.37 tok/s** (96.5 ms/tok) | **372.10 tok/s** (2.69 ms/tok) | 347.45 tok/s | **184.61 tok/s** (5.42 ms/tok) | **35.9×** |
| `tg` @ `d=512` (decode) | **7.12 tok/s** (140.4 ms/tok) | **352.73 tok/s** (2.83 ms/tok) | — | — | **49.5×** |
| `tg` @ `d=2048` (decode) | **6.70 tok/s** (149.3 ms/tok) | **333.47 tok/s** (3.00 ms/tok) | — | — | **49.8×** |

Theoretical hardware ceiling for `Qwen3-0.6B-BF16` (1.198 GB weights, 936 GB/s GDDR6X) is **~780 tok/s** decode (~1.28 ms/tok) at 100% memory bandwidth. `llama.cpp` achieves ~48% of raw memory bandwidth (~450 GB/s effective) on a tiny 0.6B model where launch latency still matters; notice that merely disabling CUDA Graphs (`GGML_CUDA_DISABLE_GRAPHS=1`) cuts `llama.cpp` decode in half on WSL2 (372 → 185 tok/s).

### 1.2 Per-Op Micro-Profile of Vertex on RTX 3090

| Operation (Qwen3-0.6B exact shapes) | Measured Time | Effective Rate | Hardware Peak | Utilization |
| --- | ---: | ---: | ---: | ---: |
| 535× trivial `rmsNorm([1,64])` (no `&Layout`) | **93.16 ms** | **174.1 µs / launch** | ~2–5 µs / launch (async) | — |
| 535× trivial `add([1])` (2× `&Layout` staging) | **129.18 ms** | **241.4 µs / launch** | ~2–5 µs / launch (async) | — |
| `linear [1,1024] × [1024,1024]` (BF16, 2.1 MB) | **0.181 ms** | 11.6 GB/s | 936 GB/s | 1.2% *(launch-bound)* |
| `linear [1,1024] × [3072,1024]` (BF16, 6.3 MB) | **0.183 ms** | 34.3 GB/s | 936 GB/s | 3.7% *(launch-bound)* |
| `linear lm_head [1,1024] × [151936,1024]` (311 MB) | **5.681 ms** | **54.8 GB/s** | 936 GB/s | **5.9%** *(17× off peak)* |
| `linear prefill [256,1024] × [3072,1024]` (1.61 GF) | **7.851 ms** | **0.21 TFLOP/s** | 142 TFLOP/s (BF16 TC) | **0.15%** *(670× off peak)* |
| `swiglu [1,3072]` (2× `&Layout` + `__obs_math_exp_f32`) | **0.229 ms** | — | < 0.005 ms | — |
| `sdpa` decode `seq=1, kvLen=128` | **0.295 ms** | — | ~0.005 ms | — |
| `sdpa` decode `seq=1, kvLen=512` | **0.623 ms** | — | ~0.008 ms | — |
| `sdpa` decode `seq=1, kvLen=2048` (8.4 MB KV) | **1.658 ms** | **5.1 GB/s** | 936 GB/s | **0.5%** *(184× off peak)* |
| `sdpa` prefill `seq=256, kvLen=256` | **4.821 ms** | — | ~0.05 ms (FA2) | ~1% |
| `logits.toVecBlocking` (151,936 f32 = 608 KB D2H) | **0.716 ms** | 0.85 GB/s | ~12–25 GB/s (PCIe pinned) | — |

### 1.3 PTX Census of the Compiled Benchmark Binary (40 kernels, 14,019 lines)

Extracting the embedded PTX module from `/root/bench/vbench/target/release/project1` reveals why the kernels themselves are 15×–670× below RTX 3090 hardware limits:

- **Target**: `.version 6.3` / `.target sm_75` (Turing, 2018) — Ampere (`sm_80`/`sm_86`) BF16 Tensor Cores, `cp.async`, and native BF16 conversion/FMA instructions are unreachable.
- **Vectorized global loads (`ld.global.v2/v4`)**: **0** across all 40 kernels. Every global pointer param is emitted `.align 1`.
- **Tensor Core ops (`mma.sync`)**: **0**.
- **Async shared-memory copies (`cp.async`)**: **0**.
- **Hardware fast math (`ex2.approx`, `rsqrt.approx`)**: **0**. Every `exp()` in `sdpaSharedK` and `SwiGluOp` calls a **333-line non-inlined `.func __obs_math_exp_f32`**.
- **FMA (`fma.rn.f32`)**: only **9** vs **209** `mul.rn.f32` (emitting `.rn` prevents `ptxas` from contracting `mul + add` into `FFMA`).
- **Local memory spills (`ld.local` / `st.local`)**: **424 `ld.local` + 261 `st.local`**. `sdpaSharedK` alone has **45 `.local` stack slots** because `float32x2` values and the 72-byte `SdpaDims` struct are never promoted to registers.
- **Device `call` instructions**: **80** (including `binaryK<SwiGluOp>` calling both `_V_...offsetIn` and `__obs_math_exp_f32` per element).

---

## 2. Where the Time Actually Goes

### Decode (`tg @ d=0`: 96.5 ms/tok → target ~2.5 ms/tok)
A single Qwen3-0.6B decode token currently executes **535 kernel launches** (19 per layer × 28 layers + embedding + final norm + `lm_head`):

1. **~90–95 ms (~95% of decode at `d=0`!) is pure CUDA host/driver launch overhead** in `std/rt/gpu/cuda.vs` and `std/rt/gpu/gpu.vs`:
   - **Per-launch synchronous `cuMemAlloc` + `cuMemcpyHtoD` + `cuMemcpyDtoH` + `cuMemFree`** for every 20-byte `errDev` panic record (535×/token) and every `&Layout`/`SdpaDims` host-ref staging parameter (~250×/token). In CUDA, `cuMemAlloc` and `cuMemFree` perform implicit device-wide synchronization (~100–200 µs each, exacerbated on WSL2).
   - **Per-launch `cuEventCreate(0)` + `cuEventRecord` + background waiter thread `cuEventSynchronize` + `cuEventDestroy`** (535×/token).
   - **Per-launch `envGet("VERTEX_GPU")`** + ~10 heap allocations (`Arc<PendingLaunch>`, `Mutex`, `Condition`, 6 `Vec`s) + `O(N)` scans of `PENDING_MAP`.
2. **~5.7 ms is `lm_head`** (`[1, 1024] × [151936, 1024]` at 54.8 GB/s instead of ~700+ GB/s → should be ~0.45 ms).
3. **~46.4 ms added at `d=2048` is `sdpaSharedK`** (`1.658 ms × 28`, caused by 45 `.local` stack slots for `float32x2`, non-inlined 333-line `__obs_math_exp_f32` per key, and launching only 16 blocks on an 82-SM GPU).
4. **~0.72 ms is unpinned D2H copy of 608 KB logits** + host CPU argmax/sampling (`llm/session.vs`, `llm/sample.vs`), plus per-token `cuMemAlloc`+`cuMemcpyHtoD` for 1 token ID (`qwen3.vs:87`) and host-computed RoPE cos/sin (`nn/rope.vs:60-70`).

### Prefill (`pp256`: 811 ms → target ~9 ms)
1. **~600+ ms is `linear` falling back to `linearPairsK`**: `tensor/ops.vs:217` only enables `linearTilesK` when `dev.backend() == gpu.Backend.Metal`. On CUDA, a 256-token prompt runs `linearPairsK` (a vector-matrix kernel) across 256 rows, re-reading the 1.2 GB weight matrix **256 times** with uncoalesced scalar 16-bit loads (`0.21 TFLOP/s` vs 142 TFLOP/s BF16 Tensor Core peak).
2. **~135 ms is `sdpaSharedK`** (`4.821 ms × 28`): no FlashAttention-2 shared-memory K/V tiling, no Tensor Core MMA for `Q·Kᵀ` / `P·V`, plus the `.local` spill and software `exp` bugs above.
3. **~95 ms is the same 535× launch/alloc/sync overhead** as decode.

---

## 3. All Possible Speedups (Prioritized by Impact)

### Tier 1 — Eliminate CUDA Runtime & Driver Launch Tax (10×–15× immediate decode speedup)

| # | Optimization | Where | Expected Impact |
| --- | --- | --- | --- |
| **1.1** | **Eliminate per-launch `cuMemAlloc` / `cuMemFree` / `cuMemcpy` for `errDev`** | `library/std/src/rt/gpu/cuda.vs:390-400, 550-567` | **-60 to -80 ms/tok** (removes 535 sync alloc+copy+free cycles/token) |
| **1.2** | **Eliminate per-launch staging allocs for `&Layout` / small structs** | `cuda.vs:366-388`, `vsc_codegen_obsidian`, `tensor/ops.vs` | **-20 to -30 ms/tok** (removes ~250 sync alloc+copy+free cycles/token) |
| **1.3** | **Batch / lazy completion tracking (stop creating/syncing a `CUevent` + waiter wakeup per launch)** | `cuda.vs:499-567`, `gpu.vs:288-387`, `tensor/launch.vs` | **-15 to -25 ms/tok** |
| **1.4** | **Use non-blocking CUDA streams + async memory ops (`cuMemcpy*Async`, `cuMemsetD8Async`) + pinned host memory (`cuMemAllocHost`)** | `cuda.vs:62-65, 164-169, 326-344, 701-765` | Eliminates implicit default-stream syncs; **3–5× faster H2D/D2H** (`logits` 0.72 ms → ~0.05 ms) |
| **1.5** | **CUDA Graphs (`cuStreamBeginCapture` / `cuGraphInstantiate` / `cuGraphLaunch`) for decode** | `cuda.vs`, `std/gpu`, `tensor/launch.vs`, `llm/session.vs` | **2× decode speedup on top of everything else** (proven empirically: `llama.cpp` is 185 → 372 tok/s on this WSL2 VM!) |
| **1.6** | **Cache `VERTEX_GPU` env var, pool/reuse host launch metadata, and add a real sub-allocating device memory pool (buddy/slab/cudaMemAllocAsync)** | `gpu.vs:395-417`, `cuda.vs`, `tensor/memory.vs` | Removes 535 `getenv` + ~5,000 host allocs/token and eliminates `cuMemAlloc`+`cuMemsetD8` on shape changes |

#### Concrete design details for Tier 1:
- **1.1 Pooled / Ring-Buffered Device Panic Buffer (Zero-Copy Mapped Host Memory or Single Device Ring)**:
  - Allocate **one** small pinned/mapped host-visible buffer (`cuMemHostAlloc` with `CU_MEMHOSTALLOC_DEVICEMAP` + `cuMemHostGetDevicePointer`, e.g., 16 KB = 800 slots of 20 bytes) OR a single persistent device `errBuf` per stream (zeroed once on stream reset via `cuMemsetD32Async`).
  - Even better: a **single sticky 20-byte error slot per stream/batch** checked **once** when `finishBlocking()` / `streamSync()` is called (not after every single kernel!). Every kernel in the batch passes the same `errDev` pointer (using `atomicCAS` on slot 0 to record the first panic, plus passing a kernel-index `u32` so the host still knows *which* kernel panicked!).
  - On normal (non-panicking) runs, checking the mapped host `uint32` after `cuStreamSynchronize` is a **single CPU memory read (`0 ns`, zero `cuMemcpyDtoH`, zero `cuMemAlloc`, zero `cuMemFree`)**!
- **1.2 Stop Staging Small Read-Only Structs via `cuMemAlloc`**:
  - Two complementary fixes:
    1. **Device-side constant/param passing (`__grid_constant__`)**: PTX `.param` supports up to 4 KB (32 KB on `sm_70+`!) of kernel arguments directly in constant cache. Fix the compiler bug noted in `TODO.md` (don't copy read-only by-value struct params to `.local` stack!) so `SdpaDims` (72 B) and `Layout` (152 B) pass directly in `.param` with **zero** `cuMemAlloc` and **zero** `.local` copy.
    2. **Host-side staging ring buffer**: For any remaining host-pointer `REF`/`SLICE` arguments, sub-allocate out of a persistent 4 MB ring buffer in mapped pinned memory (`cuMemHostAlloc(..., DEVICEMAP)`) or device memory uploaded via `cuMemcpyHtoDAsync` — never `cuMemAlloc`/`cuMemFree` per launch.
    3. **Contiguous fast paths in `tensor`**: Most `add`, `mul`, `swiglu`, `copy` calls in `nn`/`llm` operate on contiguous, same-shape tensors and don't need `Layout` (152 B × 2) at all — pass `(a, b, out, n: uint)` directly.
- **1.3 Stream-Ordered Submission without Per-Launch Events/Threads**:
  - In `tensor/launch.vs`, kernels already run sequentially on one CUDA stream (`queueHandle`). Keeping 64 `Flight`s, each with an `Arc<PendingLaunch>`, `Mutex`, `Condition`, `CUevent`, and background waiter wakeup, is pure overhead.
  - On CUDA, all launches on the same non-blocking stream (`CU_STREAM_NON_BLOCKING`) are **strictly ordered by the hardware command processor**. Only record a `CUevent` (created with `CU_EVENT_DISABLE_TIMING = 0x2` from a small event pool) when:
    - The caller explicitly awaits a `Launch` future, or
    - Every `N` launches (e.g. every 32–64 launches) to reclaim held `Memory` buffers back to the free pool, or
    - On `finishBlocking()` (`cuStreamSynchronize(stream)` once per token!).
- **1.4 Non-Blocking Streams + `cuMemAllocAsync` / Pool**:
  - Replace default stream `0` (which has legacy implicit synchronization with all other streams) with a dedicated `CU_STREAM_NON_BLOCKING` stream per `gpu.Queue`.
  - Load `cuMemcpyHtoDAsync_v2`, `cuMemcpyDtoHAsync_v2`, `cuMemcpyDtoDAsync_v2`, `cuMemsetD8Async`, `cuMemAllocAsync`, `cuMemFreeAsync`, `cuMemHostAlloc`, `cuMemFreeHost` from `libcuda.so.1` (all present in CUDA 11.2+ drivers, zero toolkit needed).
  - In `tensor/memory.vs`, add an `allocUninit<S>(n)` path (avoiding `cuMemsetD8` on freshly allocated result buffers that the kernel immediately overwrites) and size-bucketed reuse (`nextPowerOfTwo` or best-fit slab allocator instead of exact `f.len == n` matching).
- **1.5 CUDA Graphs for Decode**:
  - During autoregressive decode, every token runs the **exact same sequence of kernels with identical buffer addresses and shapes** — only the `token_id`, `pos` (RoPE offset), and `kv_len` (SDPA key count & KV-cache write index) change!
  - Put `pos: uint32`, `kv_len: uint32`, and `token_id: uint32` in a tiny persistent device struct (`DecodeState`, 16 bytes), updated via one 16-byte `cuMemcpyHtoDAsync` (or updated on-GPU by the sampler kernel!).
  - Capture the entire 28-layer decode step once via `cuStreamBeginCapture` → `cuStreamEndCapture` → `cuGraphInstantiate`, then replay the entire forward pass with a **single `cuGraphLaunch` (~3–5 µs total CPU overhead, even on WSL2!)**.
  - On WSL2, this single feature is a **2× speedup even on fully optimized kernels** (as measured in `llama.cpp`: 184.6 → 372.1 tok/s).

---

### Tier 2 — Fix PTX Codegen & Compiler Bottlenecks in `obsidian` / `vsc` (10×–30× kernel speedup)

These compiler fixes immediately accelerate **every** kernel in `tensor` and `nn` without rewriting algorithms:

| # | Optimization | Where | Expected Impact |
| --- | --- | --- | --- |
| **2.1** | **Promote SIMD/small aggregates (`float32x2/4`, `bfloat16x2/4`) to registers (fix SROA / NVPTX lowering)** | `obsidian/crates/opt/src/sroa.rs`, `vsc_codegen_obsidian`, `obsidian/crates/codegen/nvptx` | **10×–30× faster `sdpaSharedK`** (eliminates 45 `.local` slots & 424 `ld.local` / 261 `st.local`) |
| **2.2** | **Emit hardware fast math (`ex2.approx.f32`, `rsqrt.approx.f32`, `sin/cos.approx.f32`) for GPU ML ops** | `obsidian/crates/gpu/src/math.rs`, `obsidian/crates/codegen/nvptx/src/math.rs`, `vsc_codegen_obsidian/src/back/write.rs:201` | **5×–15× faster `sdpa` & `swiglu`** (replaces 333-line `__obs_math_exp_f32` call with 2 instructions!) |
| **2.3** | **Emit `fma.rn.f32` (FMA contraction) instead of `mul.rn.f32` + `add.rn.f32`** | `obsidian/crates/codegen/nvptx/src/lower/`, `vsc_codegen_obsidian` | **~1.5×–2× FP32 compute throughput** and lower register pressure |
| **2.4** | **Emit vectorized loads/stores (`ld.global.v2/v4.u32` / `b32`) + proper pointer `.align 4/8/16`** | `obsidian/crates/codegen/nvptx/src/lower/`, `vsc_codegen_obsidian` | **2×–4× memory bandwidth** on all bandwidth-bound kernels |
| **2.5** | **Target host SM (`sm_80` / `sm_86` / `sm_89` / `sm_90`) instead of hardcoding `sm_75`** | `vsc_codegen_obsidian/src/device.rs:99`, `obsidian/crates/codegen/nvptx/src/target.rs` | Unlocks Ampere BF16 Tensor Cores (`m16n8k16.bf16`), `cp.async`, native `cvt.rn.bf16x2.f32`, `fma.rn.bf16x2`, `redux.sync` |
| **2.6** | **Eliminate redundant `group var` zero-init loop + `bar.sync 0` when uninitialized is fine** | `vsc_codegen_obsidian` | Saves a barrier + shared-mem write loop on every single block of every kernel |
| **2.7** | **Aggressive device-function inlining & fold immediate offsets into `[%rd + off]`** | `obsidian/crates/opt/src/inline/`, `obsidian/crates/codegen/nvptx` | Eliminates all 80 device `call`s (e.g., `offsetIn` inside `binaryK`) and ~30% of integer ALU instructions |
| **2.8** | **Pass read-only struct params in `.param` (constant memory), not `.local` copies** | `vsc_codegen_obsidian`, `obsidian/crates/codegen/nvptx` | Fixes `SdpaDims` 72-byte `.local` copy loop on every thread |
| **2.9** | **Fast full-warp `subgroup.sum` without `activemask.b32` branch when `@groupSize` is a multiple of 32 and control flow is uniform** | `obsidian/crates/codegen/nvptx/src/gpu.rs` | Removes branch + `brev`/`clz` fallback loop in every reduction |
| **2.10** | **Expose CUDA intrinsics for `bf16` MMA (`m16n8k16.f32.bf16.bf16`), `tf32` MMA (`m16n8k8.f32.tf32`), and `dp4a.s32.s32`** | `obsidian/crates/codegen/nvptx`, `vsc_codegen_obsidian/src/intrinsic.rs:1464`, `core/gpu/cuda` | Enables native Tensor Core prefill GEMM, FlashAttention-2, and fast Q4/Q8 quantized GEMV |
| **2.11** | **Eliminate 64-bit `div.u64`/`rem.u64` in kernel indexing** | `tensor/grouped.vs:62-63`, `obsidian/crates/codegen/nvptx` | Use 2D/3D CUDA grids (`groupId().x`, `groupId().y`, `groupId().z`) and 32-bit indices (`uint32`) where `< 2^32` |

#### Key PTX findings to highlight:
- **Why `sdpaSharedK` spilled 45 `.local` variables**: `float32x2` values were copied via `st.local.b32 [p]; st.local.b32 [p+4]; ld.local.b64 [p]; st.local.b64 [q]; ld.local.b32 [q]; ld.local.b32 [q+4]`. Either lower `float32x2` / `float32x4` as true SSA vector values (`v2.f32` / `v4.f32`) or let SROA split mixed-width byte-copy structs into scalar SSA registers before NVPTX lowering.
- **Why `exp()` was 333 lines of PTX**: `obsidian/crates/codegen/nvptx/src/math.rs` ALREADY implements `ex2.approx.f32` and `rsqrt.approx.f32` for `FMath` fast-math ops, but `vsc_codegen_obsidian/src/back/write.rs:201` compiles with IEEE-strict math (`obsidian_gpu::math` replaces every `exp()` with a 333-line software polynomial function call!). Adding a `@fastMath` attribute or `fastExp()`/`fastRsqrt()` intrinsics (or a `-C gpu-fast-math` option) immediately activates the existing hardware SFU path in `nvptx/src/math.rs`!
- **Multi-SM / `sm_80` PTX**: `vsc` currently hardcodes `sm_75` (`device.rs:99`). Supporting either a `-C cuda-sm=80` flag, emitting `sm_80` alongside `sm_75` (selected at `cuModuleLoadData` time based on `ATTR_COMPUTE_CAPABILITY_MAJOR`), or JIT-compiling PTX for the detected GPU enables `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `cp.async`, and native `bf16x2` instructions on all RTX 30/40/50 & A100/H100 GPUs.

---

### Tier 3 — CUDA-Optimized Kernels in `tensor` (15× decode bandwidth, 100×+ prefill throughput)

| # | Optimization | Where | Expected Impact |
| --- | --- | --- | --- |
| **3.1** | **Coalesced, vectorized `uint4` (128-bit) GEMV (`linear`) for decode (`rows = 1..8`)** | `tensor/grouped.vs:28-89` | **`lm_head` 54.8 GB/s → 650–800 GB/s** (**12–15× speedup**: 5.68 ms → ~0.42 ms!) |
| **3.2** | **Tensor Core Tiled GEMM (`mma.sync.m16n8k16` + `ldmatrix` + `cp.async` double-buffering) for CUDA prefill (`rows >= 8`)** | `tensor/grouped.vs:96-196`, `tensor/ops.vs:217` | **Prefill `linear` 0.21 TFLOP/s → 60–110 TFLOP/s** (**300×–500× speedup**: `pp256` 811 ms → ~10–15 ms!) |
| **3.3** | **FlashDecoding (Split-K over KV sequence) + GQA head-grouping for decode `sdpa`** | `tensor/grouped.vs:244-341` | **`sdpa @ kvLen=2048`: 1.658 ms → ~0.015 ms** (**~100× speedup**; fills all 82 SMs instead of 16) |
| **3.4** | **FlashAttention-2 (tiled shared-memory K/V + Tensor Core MMA) for prefill `sdpa`** | `tensor/grouped.vs`, `tensor/attention.vs` | **`sdpa @ seq=256`: 4.821 ms → ~0.06 ms** (**~80× speedup**, and O(N) memory for long prompts) |
| **3.5** | **Optional `dlopen("libcublasLt.so.12")` / `libcublas.so.12` fast path for dense GEMM** | `std/rt/gpu/cuda.vs` or `tensor` | Immediate **~100+ TFLOP/s** prefill GEMM when cuBLAS is present, with native Obsidian Tensor Core kernel as zero-dependency fallback |
| **3.6** | **Quantized weights (`Q4_K_M`, `Q8_0`, `Q4_0`, `Q6_K`) with `dp4a` MMVQ + Tensor Core / dequant-in-register MMQ** | `tensor` (`QTensor`), `nn/weight.vs`, `llm/registry.vs` | **2.5×–3× faster decode** (397 MB vs 1.2 GB weight reads → **~700–1,000+ tok/s** on 0.6B; enables 7B–32B models on 24 GB!) |

#### Concrete kernel designs for Tier 3:
- **3.1 Coalesced Vectorized Decode GEMV (`linearGemvCudaK`)**:
  - Replace `var i = thread * 16` (stride-16 uncoalesced scalar loads) with **warp-coalesced 128-bit (`uint4` = 8× `bf16` or 4× `f32`) loads**:
    - Each warp of 32 lanes reads `32 × 16 B = 512 B` contiguously per step (`i = lane * 8`, stride `32 * 8 = 256` bf16 elements). Every load hits **100% coalesced 128-byte cache sectors**.
    - **Amortize `x` across `R = 4` or `8` output rows per warp** in a **single loop**: load `x` (4× f32 / 8× bf16) into registers ONCE, then load `w[row+0..R]` and accumulate `acc[0..R]` with `fma.rn.f32` (instead of calling `dotShare` twice and re-reading `x`).
    - Use a 2D grid `(outputs.divCeil(warpsPerBlock * rowsPerWarp), rows, 1)` so `groupId().x` and `groupId().y` eliminate the 64-bit `div.u64`/`rem.u64`.
    - For `outputs` with small `K` or huge `outputs` (`lm_head`: 151,936 rows), 4 warps/block × 2–4 rows/warp = 128 threads/block gives high occupancy and **~700–800 GB/s** on RTX 3090 (80%+ of GDDR6X peak).
- **3.2 CUDA Tensor Core Tiled GEMM (`linearTilesCudaK`)**:
  - For `rows >= 8` (prefill), use Obsidian's `sm_80` PTX primitives:
    - Block tile `BM=128, BN=128, BK=32` (or `64×64×32` for small `rows=8..64`), 4–8 warps per block.
    - Stage `x` (converted to `bf16`/`f16` on load into shared memory, or kept as `bf16` activations) and `w` (`bf16`/`f16`) into shared memory with **swizzled layout** (zero bank conflicts) using **`cp.async.cg.shared.global` (16-byte) with 2–3 stage software pipelining**.
    - Load fragments via **`ldmatrix.sync.aligned.m8n8.x4`** and compute via **`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`** (142 TFLOP/s on RTX 3090 vs 35.6 TFLOP/s FP32!).
    - Even a straightforward non-pipelined `m16n8k16` GEMM hits **50–80 TFLOP/s** on RTX 3090 — a **250×–400× jump** over the current `0.21 TFLOP/s`.
- **3.3 FlashDecoding + GQA Grouping for Decode Attention**:
  - **GQA grouping**: Qwen3-0.6B has `16` query heads sharing `8` KV heads (2:1; Llama-3 8B is 4:1; Qwen3-32B is 8:1). Group all `heads / kvHeads` queries sharing a KV head in the same thread block so K and V are loaded from VRAM **once** per KV head (2×–8× less KV bandwidth!).
  - **Split-K (FlashDecoding)**: For `kvLen >= 256`, split the KV sequence into `S` chunks (e.g. 4–16 blocks per KV head so `kvHeads × S >= 82` SMs on RTX 3090), write per-split `(partial_out, max, lse)` to a tiny scratch buffer, and merge with a tiny reduction kernel.
  - **Vectorized `half2`/`uint4` loads + hardware `ex2.approx.f32`** (using base-2 log-scale `scale_log2 = scale * log2(e)` so softmax uses `ex2.approx.f32` directly without an extra multiply!).

---

### Tier 4 — Operator Fusion, Activation Precision & Host-Loop Cleanup in `nn` and `llm` (1.5×–2.5× further speedup)

Even after CUDA launch overhead is cut, Qwen3-0.6B still executes **535 kernels/token** and moves **float32 activations** + **608 KB logits** across PCIe every token.

| # | Optimization | Where | Expected Impact |
| --- | --- | --- | --- |
| **4.1** | **Fuse Q+K+V projections (`qkv_proj`) and Gate+Up projections (`gate_up_proj`)** | `nn/attention.vs`, `nn/mlp.vs`, `llm/arch/qwen/qwen3.vs` | **-84 launches/token** (5 → 2 linears/layer); reads normalized `x` once instead of 3× / 2×; bigger GEMM tiles in prefill |
| **4.2** | **Fuse Residual Add + RMSNorm (`addRmsNormK`)** | `llm/arch/qwen/qwen3.vs:49-50`, `tensor/grouped.vs` | **-56 launches/token**; eliminates 2 full hidden-state global-memory roundtrips per layer |
| **4.3** | **Fuse QK-Norm + RoPE + KV-Cache Append (`qkNormRopeCacheK`)** | `nn/attention.vs:153-159`, `nn/cache.vs:136-145` | **-140 launches/token** (6 launches/layer: `qNorm`, `kNorm`, `rope(q)`, `rope(k)`, `k.writeAt`, `v.writeAt` → 1 fused kernel!) |
| **4.4** | **Fuse `gate_up` + `SwiGLU` (or at least contiguous `swigluK` without `&Layout`)** | `nn/mlp.vs`, `nn/activation.vs`, `tensor/ops.vs` | **-28 launches/token** (or zero `&Layout` overhead + vectorized `float4` reads) |
| **4.5** | **Keep RoPE frequencies/table on GPU (stop host `cos`/`sin` + `fromSlice` every token)** | `nn/rope.vs:60-71`, `llm/arch/qwen/qwen3.vs:86` | Eliminates per-token host `float64` trig loop + `cuMemAlloc` + `cuMemcpyHtoD` + `cuMemFree` |
| **4.6** | **Keep token ID & greedy/top-k/top-p sampling on GPU** | `llm/session.vs`, `llm/generate.vs`, `llm/sample.vs` | **-0.72 ms/token** D2H copy (608 KB → 4 bytes!), removes per-token `fromSlice(&[id])`, enables multi-token GPU-resident decode loops |
| **4.7** | **BF16 / FP16 activation pipeline (`Tensor<bfloat16>` / `Tensor<float16>`)** | `llm/arch/qwen/qwen3.vs`, `nn/*` | **2× less activation bandwidth** and zero FP32→BF16 conversion before Tensor Core MMA |
| **4.8** | **Avoid unnecessary KV-cache resizing & copy (`initialLen` / pre-allocated paged KV)** | `nn/cache.vs:68, 97-119` | Eliminates mid-generation reallocation stalls and enables PagedAttention for multi-request serving |
| **4.9** | **Fix `embed.asLinear` / `scores` in prefill to only project the last token** | `llm/session.vs:76-78`, `llm/arch/qwen/qwen3.vs:94-99` | Already slices last token (`hidden.take(&last)`) before `scores`, **but** `hidden.take(&last)` launches a kernel + allocates a 4-byte `fromSlice` buffer on GPU — pass a simple pointer offset (`hidden` slice at `(seq-1)*hidden`) for zero-copy, zero-launch slicing! |

Total kernel launches per decode token drops from **535 → ~170** (and with CUDA Graphs, **1 `cuGraphLaunch` per token**!):
- Per layer (28 layers): `addRmsNorm` (1) + `qkv_proj` (1) + `qkNormRopeCache` (1) + `sdpa` (1) + `o_proj` (1) + `addRmsNorm` (1) + `gate_up_proj` (1) + `swiglu` (1) + `down_proj` (1) = **9 launches/layer** (down from 19), or **6–7 launches/layer** if `o_proj` fuses residual add and `gate_up` fuses SwiGLU!

---

### Tier 5 — Higher-Level Inference Features (Beyond Single-Stream Parity)

| # | Feature | Where | Impact |
| --- | --- | --- | --- |
| **5.1** | **Continuous batching + PagedAttention KV cache** | `nn/cache.vs`, `llm`, `ollm` | Turns decode from memory-bound (`batch=1`) to compute-utilizing (`batch=8..64`), scaling total throughput **5×–20×** for server workloads |
| **5.2** | **Speculative decoding (draft model or MTP / N-gram lookahead)** | `llm/generate.vs` | Verifies `k=4..8` tokens in one small-batch forward pass (same memory read as 1 token!) → **2×–3× faster single-user decode** |
| **5.3** | **Quantized KV cache (`Q8_0` / `FP8 E4M3` on `sm_89+`)** | `nn/cache.vs`, `tensor/grouped.vs` | **2× less KV bandwidth** at long contexts (8K–128K) and 2× larger context capacity |
| **5.4** | **FP8 weights & Tensor Cores (`m16n8k32.f32.e4m3.e4m3` on Ada `sm_89` / Hopper `sm_90`)** | `obsidian/crates/codegen/nvptx`, `tensor` | **2× Tensor Core TFLOP/s** and 2× lower weight bandwidth on RTX 4090 / H100 |
| **5.5** | **Multi-GPU tensor parallelism (`NCCL` or P2P `cuMemcpyPeerAsync`)** | `std/gpu`, `nn`, `llm` | Scales 70B+ models across multi-GPU nodes |
| **5.6** | **Pre-compiled CUBIN cache on disk (`~/.cache/vertex/cuda/`)** | `std/rt/gpu/cuda.vs` | Eliminates `cuModuleLoadData` PTX JIT startup time (~200–500 ms cold start) across runs |

---

## 4. Projected Speedup Roadmap (`Qwen3-0.6B` on RTX 3090)

| Stage | Changes | Est. `tg` @ `d=0` | Est. `tg` @ `d=2048` | Est. `pp256` |
| --- | --- | ---: | ---: | ---: |
| **Baseline (today)** | Current `vertex 0.2.0` + x86 fix | **10.4 tok/s** (96.5 ms) | **6.7 tok/s** (149.3 ms) | **316 tok/s** (811 ms) |
| **Stage 1: CUDA runtime** | Persistent `errBuf`, no per-launch `cuMemAlloc`/`cuMemFree`/`cuEvent`, async stream, pinned D2H, contiguous `add`/`swiglu` (1.1–1.4, 1.6) | **~45–70 tok/s** (14–22 ms) | **~15–17 tok/s** (58–65 ms) | **~360 tok/s** (710 ms) |
| **Stage 2: PTX & kernels** | `float32x2` SROA fix, `ex2.approx`/`rsqrt.approx`, `fma.rn`, coalesced `uint4` GEMV, `sm_80` Tensor Core prefill GEMM, FlashDecoding + FA2 (2.1–2.10, 3.1–3.4) | **~160–220 tok/s** (4.5–6.2 ms) | **~145–200 tok/s** (5.0–6.9 ms) | **~18,000–28,000 tok/s** (9–14 ms) |
| **Stage 3: Fusion + CUDA Graphs + GPU sampling** | QKV/GateUp/AddRmsNorm/QkRopeCache fusion, on-GPU RoPE & argmax/sampling, CUDA Graph capture/replay (1.5, 4.1–4.7) | **~350–450 tok/s** (2.2–2.8 ms) | **~320–400 tok/s** (2.5–3.1 ms) | **~28,000–35,000 tok/s** (7–9 ms) |
| **Stage 4: `Q4_K_M` quantization** | `QTensor` + `dp4a` MMVQ / Tensor Core MMQ (3.6) | **~650–900+ tok/s** (1.1–1.5 ms) | **~550–750+ tok/s** | **~28,000–35,000 tok/s** |

For reference, **`llama.cpp` `b13418` BF16** on this exact machine measured **372 tok/s (`tg @ d=0`)**, **333 tok/s (`tg @ d=2048`)**, and **28,665 tok/s (`pp256`)** — so Stage 3 puts pure-Vertex CUDA inference at **full parity with (or faster than) `llama.cpp`**, with zero CUDA toolkit dependency!

---

## 5. Recommended Implementation Order

1. **Quickest huge win (~5×–7× decode in a day)**: Fix `library/std/src/rt/gpu/cuda.vs` and `gpu.vs` — persistent mapped `errBuf`, ring-staged small refs, single non-blocking stream with `cuStreamSynchronize` on `finishBlocking` (no per-launch `cuMemAlloc`/`cuMemFree`/`cuEventCreate`/`cuMemcpyDtoH`), and cache `VERTEX_GPU`.
2. **Compiler & PTX quick wins (~10×–100× kernel speedup)**:
   - Enable fast-math (`ex2.approx.f32`, `rsqrt.approx.f32`) for GPU ML kernels (`nvptx/src/math.rs` already has the codegen!).
   - Fix `float32x2` / aggregate `.local` spilling in `obsidian` SROA/NVPTX and pass read-only structs in `.param`.
   - Emit `fma.rn.f32`, vector `ld.global.v4.u32` + aligned `.ptr .align 16`, and target `sm_80+`.
3. **CUDA GEMV + Tensor Core GEMM + FlashAttention/FlashDecoding** in `tensor/grouped.vs`:
   - Coalesced `uint4` multi-row GEMV (`linearPairsK` → `linearGemvCudaK`) to jump from 55 GB/s to 700+ GB/s.
   - `sm_80` `mma.sync.m16n8k16` + `cp.async` tiled GEMM for prefill (or optional `dlopen("libcublasLt.so.12")` as an interim step while writing the native kernel).
   - FlashDecoding (Split-K + GQA grouping) and tiled FA2 for `sdpa`.
4. **Fusion + CUDA Graphs + GPU Sampling** in `nn`, `llm`, and `std/gpu`:
   - Fuse QKV, Gate+Up, Residual+RmsNorm, and QK-Norm+RoPE+KVCache; move RoPE & sampling onto GPU.
   - Add CUDA Graph capture/replay for the decode loop (mandatory for peak speed on WSL2 and small models).
5. **Quantization (`Q4_K_M`, `Q8_0`)** in `tensor` / `nn` / `llm`:
   - Unlocks both 2×–3× higher decode speed and 7B–32B models on a single 24 GB GPU.

---

## 6. Implemented & Verified Results (RTX 3090, `Qwen3-0.6B-BF16.gguf`)

All changes across `obsidian`, `vertex`, `tensor`, `nn`, and `llm` were implemented, built, and verified on the RTX 3090 VM against the full test suites (`tensor` 33/33, `nn` 18/18, `llm` 16/16 live PyTorch goldens × 3 consecutive runs, `furthest score from PyTorch: 5.58e-5 < 1e-3`).

### 6.1 Stage-by-Stage End-to-End Speedup

| Metric | Baseline | Stage 1 (CUDA RT) | Stage 2 (`sm_80` + fast-math) | Stage 3 (CUDA Kernels) | Stage 4 (Fusions + GPU RoPE) | Stage 5 (CUDA Graphs + GPU Argmax) | Speedup vs Baseline | `llama.cpp b13418` Ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tg` @ `d=0` (argmax / steady `tg128`) | 10.37 tok/s | 42.77 tok/s | 58.98 tok/s | 67.11 tok/s | 88.71 tok/s | **330.79 tok/s** (3.02 ms) | **31.9×** | 372.10 tok/s (184.6 Graphs OFF) |
| `tg` @ `d=0` (`feedBlocking`, 608 KB D2H) | 10.37 tok/s | 42.77 tok/s | 58.98 tok/s | 67.11 tok/s | 88.71 tok/s | **266.10 tok/s** (3.76 ms) | **25.7×** | — |
| `tg` @ `d=512` (argmax / steady `tg128`) | 7.12 tok/s | 51.98 tok/s | 73.82 tok/s | 73.82 tok/s | 79.83 tok/s | **290.12 tok/s** (3.45 ms) | **40.7×** | 352.73 tok/s |
| `tg` @ `d=2048` (argmax / steady `tg128`) | 6.70 tok/s | 33.81 tok/s | 46.61 tok/s | 55.89 tok/s | 70.70 tok/s | **223.47 tok/s** (4.47 ms) | **33.4×** | 333.47 tok/s |
| `pp32` (`Session.feedBlocking`) | 166.9 tok/s | — | 395.4 tok/s | 1,144 tok/s | 1,124 tok/s | **882–1,147 tok/s** | **5.3–6.9×** | 5,215 tok/s |
| `pp128` (`Session.feedBlocking`) | 287.2 tok/s | — | 389.4 tok/s | 4,037 tok/s | 3,561 tok/s | **3,053–3,596 tok/s** | **10.6–12.5×** | 20,842 tok/s |
| `pp256` (`Session.feedBlocking`) | 315.7 tok/s | — | 359.0 tok/s | 6,149 tok/s *(BF16 TC)* | 4,950 tok/s *(F32 exact)* | **4,529–4,938 tok/s** | **14.3–15.6×** | 28,665 tok/s |
| `pp512` (`Session.feedBlocking`) | 270.3 tok/s | — | 307.4 tok/s | 5,281 tok/s *(BF16 TC)* | 4,308 tok/s *(F32 exact)* | **4,006–4,305 tok/s** | **14.8–15.9×** | 31,916 tok/s |

### 6.2 Per-Op Microbenchmark Progression (RTX 3090)

| Operation | Baseline | Final | Speedup |
| --- | ---: | ---: | ---: |
| `linear lm_head [1,1024]×[151936,1024]` BF16 | 5.681 ms (54.8 GB/s) | **0.434 ms (717.0 GB/s — 76.6% peak)** | **13.1×** |
| `linear [1,1024]×[3072,1024]` BF16 | 0.183 ms (34.3 GB/s) | **0.011–0.014 ms (454–550 GB/s)** | **13–16×** |
| `linear prefill [256,1024]×[3072,1024]` BF16 | 7.851 ms (0.21 TFLOP/s) | **0.206 ms (7.83 TFLOP/s TC) / 0.316 ms (5.09 TFLOP/s F32)** | **24.8–38.1×** |
| `swiglu [1,3072]` | 0.229 ms | **0.011–0.013 ms** | **17.6–20.8×** |
| `sdpa decode kvLen=128` | 0.295 ms | **0.025–0.029 ms** | **10.2–11.8×** |
| `sdpa decode kvLen=512` | 0.623 ms | **0.040 ms** | **15.6×** |
| `sdpa decode kvLen=2048` | 1.658 ms | **0.061 ms** | **27.2×** |
| `sdpa prefill seq=256 kvLen=256` | 4.821 ms | **0.391 ms** | **12.3×** |

### 6.3 Remaining Headroom to Close the Prefill Gap (`pp256`: ~5k → ~28k tok/s)
- Prefill currently uses IEEE-754 `float32` activations (`Qwen3` runs `Tensor<float32>`) to match PyTorch's `float64` golden within `1e-4` (`pieceSizesDoNotMatter`). Adding native `bfloat16`/`float16` activation mode (`Qwen3<bfloat16>`) unlocks the already-implemented single-pass Ampere Tensor Core GEMM (`linearTilesBf16CudaK` / `mma.sync.m16n8k16.f32.bf16`) and FlashAttention-2 Tensor Core `Q·Kᵀ`/`P·V`, closing the remaining prefill gap to `llama.cpp`.
- Quantized weights (`Q4_K_M`, `Q8_0`) will further multiply decode speed by 2×–3× beyond BF16 memory bandwidth limits.

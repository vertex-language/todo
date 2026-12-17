# Proposed: NVIDIA / CUDA Inference Speedups for Vertex

Scope: `llm`, `nn`, `tensor`, `std/gpu` (`std/rt/gpu/cuda.vs`), `core/gpu/cuda`, `vsc_codegen_obsidian`, `obsidian`.

Last updated 2026-12-17. Sections 0–4 come from runs on the first RTX 3090 VM, with Nsight Systems kernel traces of both Vertex and `llama.cpp`. Section 0.1 comes from the instance that replaced it (`ssh -p 26065 root@195.181.163.241`, key `~/.ssh/id_ed25519`). The port changes each time the instance is recreated.

---

## 0. TL;DR

*This table is the morning baseline on the first VM. For where things stand now, see 0.2: decode is level with `llama.cpp` at every depth, and prefill is 2–4× behind, down from 6–9.5×.*

| | Vertex today | `llama.cpp b13418` | Gap | Main cause (from the profiles) |
| --- | ---: | ---: | ---: | --- |
| Decode `tg` @ d=0 | 3.07 ms (325 tok/s) | 2.69 ms (372 tok/s) | 1.14× | add+RMSNorm runs as **one 64-thread block** (0.61 ms/tok) |
| Decode `tg` @ d=512 | 3.40 ms (294 tok/s) | 2.83 ms (353 tok/s) | 1.20× | decode attention is 0.87 ms/tok vs 0.33 ms |
| Decode `tg` @ d=2048 | 4.54 ms (220 tok/s) | 3.00 ms (333 tok/s) | 1.51× | same attention kernel; it scales ~5× worse with depth |
| Prefill `pp8`–`pp128` | 34–41 ms | 3.6–6.8 ms | **6–9.5×** | `rows >= 8` GEMM launches only 8–48 blocks: **~27 GB/s** effective |
| Prefill `pp256` | 55.0 ms (4.6k tok/s) | 9.9 ms (25.9k tok/s) | 5.6× | F32 SIMT GEMM at 5.5 TFLOP/s; prefill attention 17× slower |
| Prefill `pp512` | 126.6 ms (4.0k tok/s) | 16.3 ms (31.4k tok/s) | 7.8× | as above, plus `prefillStep = 256` splits it in two |
| `newSession()` | 19 ms | — (context allocated once) | — | zero-filled 470 MB KV cache allocated per session |

**What this means:**

- **Decode is close.** Our weight GEMVs are already *faster* than `llama.cpp`'s: 1.58 vs 2.05 ms/token, thanks to the fused QKV and gate/up projections. Fixing two kernels (add+RMSNorm, decode attention) should put Vertex at roughly **2.2–2.4 ms/token (~420–450 tok/s)**, ahead of `llama.cpp` at every depth.
- **Prefill is where the gap is, and it has three separate causes**, in order of size:
  1. Small-batch GEMM occupancy. This sets a 34 ms floor for any prompt of 8 tokens or more.
  2. F32 instead of BF16 tensor-core GEMM. `llama.cpp` itself converts activations to BF16 for these matmuls.
  3. Prefill attention.

### 0.1 Update, later on 2026-12-17: D1 and the Download Fix Have Landed (committed)

The first VM was deleted, so these numbers come from a new instance: same RTX 3090 model, driver 616.86. Its host is slower: about 28 µs per non-graph launch versus 11–16 µs before, and both Vertex and `llama.cpp` lose 5–15%. "Before" and "after" are the same benchmark binary built on old and new code, run back to back twice.

| Metric (new VM) | Before | After | `llama.cpp` (same VM) |
| --- | ---: | ---: | ---: |
| `tg128` argmax @ d=0 | 298–318 tok/s | **351–366 tok/s** | 324 tok/s |
| `tg128` argmax @ d=512 | 263–270 tok/s | **312–314 tok/s** | 316 tok/s |
| `tg128` argmax @ d=2048 | 199–200 tok/s | **222–226 tok/s** | 298 tok/s |
| `tg128` with full logits @ d=0 | 202–205 tok/s | **333–340 tok/s** (+65%) | — (`llama-bench` also copies logits) |
| `tg128` with full logits @ d=2048 | 153 tok/s | **219 tok/s** | — |
| `logits.toVecBlocking` (608 KB) | 1.62 ms | **0.157 ms** | — |
| 64 MB `toVecBlocking` | 290 ms | **54–57 ms** | — |
| `pp32` / `pp256` / `pp512` | 41.0 / 63.5 / 143 ms | 39.4 / 62.4 / 142 ms | 7.3 / 11.5 / 21.3 ms |

Tests: `tensor` 33/33, `nn` 18/18, `llm` 16/16 including the live Qwen3 golden (worst score 5.89e-5 from PyTorch, unchanged).

What changed (all in `tensor`; the patch is 265 lines and applies cleanly to `~/Desktop/tensor`):

- **D1:** new `rmsNormWideCudaK` and `addRmsNormWideCudaK` in `grouped.vs`, with 256 threads per row and 64-bit loads. They are used on CUDA for **64 rows or fewer**, i.e. decode and small batches. With GPU-event timing, the old 64-thread kernel was faster at 1024 rows (30 vs 41–44 µs), so prefill keeps it (`wideNormRows` in `ops.vs`).
- **The download fix (replaces D3):** the slow download was **not pageable memory**. `toVecBlocking` rebuilt the result with `out.push(T.fromStorage(raw[i]))`, about 17 ns per element, which is 2 ms for the logits and 10× the PCIe copy. For every element type stored as its own bits (all except `bool`), it now returns the downloaded `Vec` as is. `fromSlice` likewise copies in one go instead of pushing per element.
- **Tried and dropped:** sending downloads through the existing 4 MB pinned bounce buffer (`bounceHost` in `cuda.vs`, allocated but unused). A/B: 0.51 ms through the bounce buffer versus 0.27 ms direct for 608 KB, because the extra copy and per-chunk sync cost more than pinning saves. `cuda.vs` is unchanged.

New things learned along the way:

- **Host-side codegen is slow, and it matters now.** On x86-64, a byte-indexed loop over a `Vec` runs at ~9 ns per element and `Vec.push` at ~17 ns. `copyNonoverlapping` is fine (~5 GB/s, lowered to `memcpy`). First-touch page faults on a fresh 64 MB `Vec` cost ~38 ms on this WSL2 host. Any per-element host loop on the decode path (sampling, penalties, detokenization) needs checking. See R7.
- **Nsight Systems records no GPU activity on the new instance** ("Timestamp counter supported: No", with both 2025.6 and 2026.5). The old instance worked. Until a working host turns up, time kernels with `gpu.Queue.record()` / `Event.elapsedSince` (see `/root/bench/norm`).

### 0.2 Update, evening of 2026-12-17: D2, P1/P2, R1, Short-Prompt Graphs and a First P5 (committed)

Same VM as 0.1. Every row below was measured back to back with `llama-bench` b13418 (`-fa 1`, CUDA build), Vertex in its default exact-F32 matmul mode unless marked *Fast*. Decode on this VM varies by about ±5% from run to run, so decode rows are ranges over 4–6 runs.

| Metric | Start of day (0.1) | Now | `llama.cpp` (same VM, today) |
| --- | ---: | ---: | ---: |
| `tg128` argmax @ d=0 | 351–366 tok/s | 320–360 tok/s | 332 tok/s |
| `tg128` argmax @ d=512 | 312–314 tok/s | 302–324 tok/s | 316 tok/s |
| `tg128` argmax @ d=2048 | 222–226 tok/s | **284–310 tok/s** | 295 tok/s |
| `pp2` | — | **6.3 ms** (7.7 before graphs) | 4.0 ms |
| `pp8` | ~38 ms | **11.9 ms** (*Fast* 10.9) | 3.7 ms |
| `pp32` | 39.4 ms | **12.4 ms** (*Fast* 11.0) | 6.3 ms |
| `pp128` | ~41 ms | **22.0 ms** (*Fast* 12.3) | 7.5 ms |
| `pp256` | 62.4 ms | **40.8 ms** (*Fast* 19.5) | 11.0 ms |
| `pp512` | 142 ms | **86.8 ms** | 20.1 ms |
| `newSession()` | 19 ms | **0.00 ms** (after the first) | — |

Tests: `tensor` 33/33, `nn` 18/18, `llm` 16/16 including the live Qwen3 golden (worst score 3.47e-5 from PyTorch). A randomized check (`/root/bench/fuzz`: 14 sessions mixing `feed`, `feedAll` and `feedArgmax` of 1–300 tokens) gives bit-identical scores with and without prompt graphs.

What changed:

- **D2 decode attention** (`sdpaDecodeTileK` + `sdpaCombineCudaK`, `dim == 128`, GQA share 1/2/4): one block per KV head × 16 splits, all of that head's queries sharing each K/V row, 8 K loads and 4 V rows in flight. d=2048 decode went from 222 to ~295 tok/s, level with `llama.cpp`. Greedy tokens unchanged; worst logit difference 4e-4.
- **P1/P2 small-batch GEMM**:
  - `rows ≥ 8`, exact F32: split-K across `blockIdx.y`, so a 1024-output layer at 32 rows launches up to 192 blocks instead of 8, plus a `sumPartsK` pass.
  - `rows ≥ 8`, *Fast*: BF16 tensor cores (`linearTilesBf16CudaK`) with the same split-K. *Fast* is opt-in through `tensor.setMatmulPrecision(MatmulPrecision.Fast)`, because rounding activations to BF16 breaks `pieceSizesDoNotMatter` at 1e-4 (1.96e-4 measured). An exact mode on tensor cores (3 BF16 terms per F32) was tried and gave the same error, so it was dropped.
  - `2 ≤ rows ≤ 8` (new `linearGemvRowsCudaK`): each warp multiplies its weight rows into up to 8 input rows, so the weights are read once instead of once per row. It adds in the same order as `linearGemvCudaK`, so the bits don't change. Before it, a 7-token prompt read the weights 7 times.
- **R1 sessions:** `Session` hands its `KvCache` to the model when dropped, and `newSession` reuses it (`clear()` keeps the memory). `newSession` went from 19 ms to 0.
- **R3 prompt graphs (partial):** a prompt chunk of **1–4 tokens** runs as one captured graph (`Session.chunk` in `llm/session.vs`; `LLM_NO_PROMPT_GRAPH=1` turns it off). Longer chunks stay eager: see "Launch cost on this host" below.
- **P5, first step (SIMT, not tensor cores):** `sdpaPrefillTileK` for `dim == 128`. 16 queries per block share 32-key K/V tiles. Each lane scores its own key from shared memory with no shuffles, and the online softmax updates once per tile instead of once per key. `pp256` fell from 47.9 to 40.8 ms, so attention went from ~10.8 ms to ~3.7 ms per prompt. Top tokens are unchanged; scores move by up to 1.2e-3 (summation order).
- **Runtime** (`std/rt/gpu/cuda.vs`, `gpu.vs`): a module cache keyed by PTX pointer, a thread-local "current context" (21 `cuCtxSetCurrent` calls skipped), and a cached default-queue lookup. None of these moved the launch cost measurably (see below), but they are kept as cleanups.
- **Two correctness fixes**, both needed for graphs:
  - **Frees during capture.** A buffer freed while a graph is being captured is now freed with the graph, not immediately. During capture a "launch" finishes at once, so nothing kept the kernel's inputs alive, and the allocator handed their memory to the next op in the same graph. This was the cause of wrong prompt-graph results.
  - **qwen3 tensor leak.** `qwen3.vs` now binds and drops `sum` explicitly instead of `let (_, x) = …`, because of a compiler bug (next list).

**Launch cost on this host (R2 findings):**

- On this WSL2 VM, every non-graph kernel costs **~22 µs of GPU time**, even an empty one. A bare C driver test shows ~8 µs host launch plus ~14 µs GPU drain per kernel. Vertex's own launch path measures 25–27 µs, so there is almost nothing left to gain on the host side, and R2's "3–5 µs per launch" target can't be reached here.
- A ~300-kernel forward pass therefore costs ~7.5 ms whatever its size. This is why `pp2`–`pp7` sit at ~7.5 ms eager and `pp8`–`pp64` at ~12 ms.
- `llama.cpp` avoids this with graphs **for prompts too**. With `GGML_CUDA_DISABLE_GRAPHS=1` its numbers drop to `pp8` 9.9 ms and `pp32` 17 ms, i.e. behind Vertex today.
- Capturing a graph per prompt costs Vertex ~4 ms of host time before the GPU starts: ~2.3 ms to record ~450 launches and ~1.5 ms to instantiate. That only pays off below ~5 tokens.
- `cuGraphExecUpdate` into the previous executable (what `llama.cpp` does) was tried and fails every time with `CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE` (910), so it was dropped. The likely cause is the host-to-device upload nodes in the capture.
- The real fix is the bucketed variant of R3 (below): capture once per length bucket with positions read on the device, then replay with no capture at all.

**Tried and dropped:**

- *Handing the decode graph to the next session along with the KV cache.* It saves the next chat turn ~10 ms (its first two decode tokens become 2.8 ms replays instead of a 9.4 ms warm-up plus a 6.1 ms capture). But d=2048 decode measured 285 vs 304 tok/s in two A/B pairs, for no reason found. Worth re-testing on a quieter host (`/root/bench/turn` measures the turn).
- *Exact BF16 tensor-core GEMM with 3 terms*, and `cuGraphExecUpdate`, both above.

**Compiler bugs found (Vertex `vsc`), both fixed in `vertex` and pushed:**

1. **Fields left in a partly moved tuple or struct were never dropped** (`4fe40eb`): the `_` in `let (_, b) = f()` or `(_, b) =>`, and `p.0` after `let b = p.1`. A field the body never named had no move path, so drop elaboration skipped it. In `qwen3.vs` this leaked one GPU buffer per forward pass. `gather_moves` now gives every field of a tuple or plain struct a move path once any of them has one. Three new MIR tests in `vsc_mir_transform` cover it, and `qwen3.vs` is back to `let (_, x)` (`llm` `3983e9d`).
2. **The `core.marker.Sized … parsed, not loaded from metadata` panic** (`2351fce`) was a symptom of something else. When std didn't compile (here a call to `pthread_self()` missing `unsafe` in an experiment), building its metadata failed with the errors thrown away, `vsc` fell back to parsing std from source, and `./x install` still reported success. Writing a library's metadata then panicked. Now the compile stops with std's own errors, and the encoder reports a fatal error instead of panicking.

Committed and pushed to `main` on 2026-12-17: `tensor` (+1197/−54), `nn` (+5), `llm` (+126/−21) and `vertex` (`std/rt/gpu`, +92/−41).

---

## 1. Current Measurements

### 1.1 How to Reproduce (all on the VM)

| What | Where / command |
| --- | --- |
| Access quirks | The port is answered by the provider's SSH gateway, which mangles command arguments. Send scripts on stdin (`ssh -p PORT root@HOST bash -s <<'EOF' … EOF`) and files as base64 inside such a heredoc. Keys are checked by the gateway, so a key added only to the VM's `authorized_keys` may not work until the instance is recreated. |
| Setting up a fresh instance | `git clone` the five `github.com/vertex-language/*` repos into `/root/src`; install `rustup` and `build-essential`; `cd vertex && ./x install` (vsc and vertex go into `~/.vertex/bin`, ~10 min cold). Model: `hf_hub_download('unsloth/Qwen3-0.6B-GGUF','Qwen3-0.6B-BF16.gguf')`. `llama.cpp`: the `b13418` `ubuntu-cuda-12.8-x64` release plus its `cudart` tarball. Nsight: NVIDIA apt repo, `nsight-systems-2026.5.2`. To test `nn`/`llm` against local packages, temporarily append `patch { tensor { path = "/root/src/tensor" } … }` to their `vs.mod`, and `LLM_LIVE_TESTS=1 vertex test --release`. |
| Vertex toolchain | `~/.vertex/bin/{vertex,vsc}`; sources in `/root/src/{vertex,obsidian,tensor,nn,llm}`. After editing the standard library, rerun `./x install` (2 s). |
| Main benchmark | `/root/bench/vbench` → `vertex build --release && ./target/release/project1` (prefill, decode, steady-state `tg128` with graph, per-op micro) |
| Prefill-size probe | `/root/bench/probe` → `pp2`…`pp256`, `feed` vs `argmax`, `newSession` cost |
| Correctness checks (0.2) | `/root/bench/check`: greedy 24 tokens at d = 5/700/2100. `/root/bench/fuzz`: random `feed`/`feedAll`/`feedArgmax` sequences over 14 sessions; compare a run with and without `LLM_NO_PROMPT_GRAPH=1`, which must match exactly. `PROBE_SIZES=1,2,3` picks the probe's sizes, and `FAST_MATMUL=1` turns on *Fast* in check, probe and vbench. |
| Chat-turn cost | `/root/bench/turn`: a new session, a 24-token prompt and 6 decode steps, timed per step |
| Profiling harness | `/root/bench/prof` → `./target/release/prof {decode,pp32,pp256}` |
| Profiler | Nsight Systems 2026.5.2 installed: `/opt/nvidia/nsight-systems/2026.5.2/bin/nsys profile -t cuda --cuda-graph-trace=node -o out ./prog` then `nsys stats -r cuda_gpu_kern_sum out.nsys-rep`. Saved reports: `/root/bench/prof/{v_decode,v_pp32,v_pp256,l_decode,l_pp}.nsys-rep` |
| `llama.cpp` | `/root/bench/llama/llama-b13418/llama-bench -m <Qwen3-0.6B-BF16.gguf> -fa 1` (with `LD_LIBRARY_PATH` set to that directory and the `cudart-*` directory) |
| Model | `unsloth/Qwen3-0.6B-GGUF` `Qwen3-0.6B-BF16.gguf`: 1.198 GB, 28 layers, hidden 1024, MLP 3072, 16 Q heads / 8 KV heads, head dim 128, vocab 151,936, tied embeddings, F16 KV cache |

### 1.2 Prefill by Prompt Size (best of 5, ms)

| Tokens | Vertex (`feedArgmaxBlocking`) | `llama.cpp` (`-fa 1`) | Gap |
| ---: | ---: | ---: | ---: |
| 2 | 4.78 | 3.82 | 1.3× |
| 4 | 6.26 | 3.61 | 1.7× |
| **8** | **34.24** | 3.61 | **9.5×** |
| 16 | 34.45 | 4.17 | 8.3× |
| 32 | 35.19 | 6.18 | 5.7× |
| 64 | 36.15 | 6.15 | 5.9× |
| 128 | 40.84 | 6.76 | 6.0× |
| 256 | 54.96 | 9.88 | 5.6× |
| 512 | 126.6 | 16.30 | 7.8× |

The cliff between 4 and 8 tokens is the switch from `linearGemvCudaK` (`rows < 8`) to `linearTilesF32CudaK` (`rows >= 8`) in `tensor/ops.vs:229-240`.

### 1.3 Decode Kernel Profile, per Token (d ≈ 512–712, graph replay, both traced the same way)

| Stage | Vertex kernels | Vertex µs/tok | `llama.cpp` kernels | `llama.cpp` µs/tok |
| --- | --- | ---: | --- | ---: |
| Weight GEMVs | `linearGemvCudaK` ×113 (14.0 µs avg) | **1,582** | `mul_mat_vec_f` ×169 (12.1 µs avg; gate+up+SiLU fused) | 2,054 |
| Attention | `sdpaSplitIndirectK` ×28 (27.7 µs) + `sdpaCombineCudaK` ×28 (3.4 µs) | **870** | `flash_attn_ext_f16<128,128,4,2>` ×28 (10.3 µs) + stream-K fixup ×28 (1.5 µs) | 332 |
| Norms | `addRmsNormSharedK` ×56 (**10.9 µs**) | **610** | `rms_norm_f32` ×57 (1.9 µs) | 111 |
| QK-norm + RoPE + KV write | `qkvPostRopeCacheIndirectK` ×28 (7.3 µs) | 204 | `rms_norm_mul_rope` ×56 (2.1 µs) + `k_set_rows` ×28 (1.3 µs) | 158 |
| SwiGLU | `swigluSplitK` ×28 (2.0 µs) | 56 | fused into GEMV | 0 |
| Argmax / embed | `argmaxPartK` + `argmaxMergeK` + `embedOneIndirectK` | 11 | `get_rows` | 3 |
| **Total GPU time** | ~285 kernels | **~3,330** | ~366 kernels | **~2,735** |

GPU kernel time adds up to the wall-clock time per token in both cases. That means graph replay and the host round-trip are no longer a bottleneck for decode; **only kernel time matters now**.

### 1.4 Prefill Kernel Profile (`pp256`, per prompt)

| Kernel | Count | Avg | Total | Note |
| --- | ---: | ---: | ---: | --- |
| `linearTilesF32CudaK` | 112 | 367 µs | **41.1 ms (75%)** | 225 GFLOP at **5.5 TFLOP/s** |
| `sdpaPrefillCudaK` | 28 | 386 µs | **10.8 ms (20%)** | `llama.cpp` `flash_attn_ext_f16<…,32,2>`: **22.9 µs** |
| `qkvPostRopeCacheK` | 28 | 35 µs | 1.0 ms | |
| `addRmsNormSharedK` | 56 | 11 µs | 0.6 ms | |
| `swigluSplitK`, lm_head GEMV, argmax, … | | | ~1.1 ms | |

For `pp32`, `linearTilesF32CudaK` takes 92% of the time at 290 µs per call. Each call reads about 7.9 MB of weights, which is **~27 GB/s, about 3% of the 3090's bandwidth**. The grid is `(outputs/128, rows/64)`, so a 1024-output layer at 32 rows launches 8 blocks on an 82-SM GPU.

`llama.cpp` for comparison: it converts activations F32→BF16 (`convert_unary_cont_vec4<float, bf16>`) and calls cuBLAS (`ampere_s16816gemm_bf16_64x64_sliced1x2…` at 19.5 µs and `…128x64…` at 37 µs). In other words, it **uses BF16 activations for every BF16-weight matmul of 8 rows or more**.

### 1.5 Other Numbers

| Item | Value | Comment |
| --- | ---: | --- |
| Non-graph launch cost (535× trivial `add` / `rmsNorm`) | 10.8 / 16.0 µs per launch | Was 174–241 µs. Now on par with `llama.cpp` without graphs (~9.6 µs/node), but still ~2–3× a bare `cuLaunchKernel` |
| `logits.toVecBlocking` (608 KB D2H) | 0.76 ms (**0.8 GB/s**) | This is the whole gap between `tg128` with logits (3.76 ms) and with argmax (3.07 ms). *The cause turned out to be the per-element conversion loop, not pageable memory. Fixed in 0.1.* |
| `newSession()` | 17–19 ms | Allocates and zeroes K and V at `initialLen = 4096` for 28 layers (470 MB) |
| `lm_head` GEMV | 0.461 ms (675 GB/s, 72%) | 64-bit loads; 128-bit loads + more rows per warp should reach ~800 GB/s |
| `linear [1,1024]×[3072,1024]` alone | 0.025 ms (250 GB/s) | Launch-dominated outside a graph; inside the decode graph the GEMVs average ~755 GB/s |

---

## 2. Proposed Work, Prioritized

Each item lists the files involved, the expected gain on Qwen3-0.6B / RTX 3090, and the risk. P0 items are small, local and measurable. P2/P3 are the heavy refactors and new features.

### P0 — Decode: Beat `llama.cpp` at Every Depth (est. 3.07 → ~2.3 ms/tok)

| # | Change | Where | Expected | Risk |
| --- | --- | --- | --- | --- |
| ~~D1~~ ✅ | **Done (0.1): +12–19% decode.** **Rewrite `addRmsNormSharedK` for `rows = 1`.** Today it is one 64-thread block that walks 1024 elements serially with scalar loads, writes `sum` to global memory, then reads it back. Instead: 256 threads × `float4`, keep values in registers, one warp-shuffle reduction plus one shared-memory pass. Use the same pattern for `rmsNormSharedK`. | `tensor/grouped.vs:1466`, `tensor/ops.vs:297` | 10.9 → ~2 µs, **−0.5 ms/tok** | Low |
| ~~D2~~ ✅ | **Done (0.2): d=2048 decode 222 → ~295 tok/s, level with `llama.cpp`.** Still open from the design: folding the combine into the split kernel, and choosing the number of splits on the device. **Rewrite decode attention (`sdpaSplitIndirectK` / `sdpaSplitCudaK`).** Today each warp handles one key at a time with scalar 16-bit loads and a full 5-step shuffle reduction per key, and each Q head re-reads its KV head (no GQA sharing). Proposed design: <br>• one block per *KV head* × split, holding all `heads/kvHeads` query rows, so K/V are read once (2× less traffic for Qwen3-0.6B, 4–8× for larger GQA models) <br>• 128-bit K/V loads, with lanes split into 4–8 key groups so several keys are in flight per warp and the reduction is 2–3 shuffles <br>• `exp2` with `scale·log2e` folded into Q <br>• compute the number of active splits from `state[2]` on the device (graph-safe), with roughly 256 keys per split <br>• fold `sdpaCombineCudaK` into the split kernel with a "last block finishes" atomic counter (drops 28 launches/token) | `tensor/grouped.vs:1147-1346, 1917-2062`, `tensor/attention.vs:224-236, 468-480` | 870 → ~250 µs/tok at d=512. At d=2048, `tg` 220 → **~350 tok/s** | Medium |
| ~~D3~~ ✅ | **Done differently (0.1): logits 1.62 → 0.157 ms, +65% decode with logits.** The cause was the per-element loop in `toVecBlocking`, not pageable memory. A pinned bounce buffer was measured and is *slower* (0.51 vs 0.27 ms), so it was dropped. | `tensor/tensor.vs` | — | — |
| D4 | **GPU sampling.** Temperature, top-k, top-p, min-p and repetition/presence penalties as kernels, writing one `uint32` into the graph's state buffer. `generate` then never downloads logits. | `llm/sample.vs`, `llm/generate.vs`, `llm/session.vs`, new `tensor` kernels | Same as D3 for sampled generation, and removes the CPU sort of 151k floats | Medium |
| D5 | **Fuse SwiGLU into the gate/up GEMV epilogue.** Interleave gate and up rows at load time so one warp produces `gate_i` and `up_i` and writes `silu(g)·u`. This is what `llama.cpp`'s `mul_mat_vec_f<…, has_fusion=1>` does. | `nn/mlp.vs`, `nn/weight.vs` (load-time permute), `tensor/grouped.vs` | −28 launches, −6144×4 B write+read per layer, ~−60 µs/tok | Low |
| D6 | **GEMV: 128-bit weight loads, 4 output rows per warp.** Also try the `ld.global.nc.L1::no_allocate` / `.cs` streaming hint so weights don't evict activations from L1/L2. | `tensor/grouped.vs:101` (`linearGemvCudaK`) | 755 → ~820 GB/s, ~−0.12 ms/tok | Low |
| D7 | **Fuse argmax into the `lm_head` GEMV epilogue.** Each block reduces its outputs to `(max, idx)` partials, so the 608 KB logits write and re-read disappear on the argmax path. | `tensor/grouped.vs`, `llm/session.vs` | ~−10 µs/tok, −1 launch | Low |
| D8 | **Fold the RMSNorm γ into the following projection's weights at load time** (`W' = W·diag(γ)`), and compute the per-row `rsqrt(mean(x²)+ε)` inside the GEMV (x is 4 KB and sits in L2). The norm kernel disappears entirely, leaving only the residual add, which can go in the previous GEMV's epilogue. | `nn/norm.vs`, `nn/weight.vs`, `tensor/grouped.vs` | −56 launches/tok on top of D1 | Medium (re-rounds BF16 weights, so goldens may need a tolerance of ~1e-3) |

Estimated result at d=512: GEMV ~1.45 ms + attention ~0.25 ms + norms ~0.11 ms + QKV/RoPE 0.2 ms + other ~0.05 ms ≈ **2.1–2.3 ms/tok (~435–475 tok/s)**, against `llama.cpp`'s 2.83 ms.

### P0 — Prefill: Remove the 34 ms Floor (est. `pp32` 35 → ~6 ms, `pp256` 55 → ~25 ms)

| # | Change | Where | Expected | Risk |
| --- | --- | --- | --- | --- |
| ~~P1~~ ✅ | **Done (0.2): `pp8`–`pp64` 34–41 → 12–13 ms.** Part (a) is `linearGemvRowsCudaK`. Part (b) is split-K on the existing tiles rather than smaller tiles. The remaining 8–64-token gap is launch cost (see 0.2), not the GEMM. **Small-M GEMM that fills the GPU.** Two parts: <br>(a) A **multi-column GEMV** for `rows = 2..8` that reads each weight once and multiplies it into up to 8 activation rows held in registers. Today `linearGemvCudaK` sets `grid.y = rows`, which re-reads the weights per row; this is `llama.cpp`'s `mmvf` with `ncols_dst ≤ 8`. <br>(b) For `8 < rows ≤ 128`, **small M tiles (BM = 16/32) with split-K or stream-K**, so the grid is at least 2×82 blocks and the kernel is weight-bandwidth bound: about 1.2 GB per forward pass, ~1.6 ms at 750 GB/s. | `tensor/ops.vs:229-240`, `tensor/grouped.vs` | `pp8`–`pp128` 34–41 ms → **~4–7 ms** (parity). Speculative decoding (F3) and batched decode (F4) also need this. | Medium |
| ~~P2~~ ✅ | **Done (0.2) as opt-in `MatmulPrecision.Fast`:** `pp256` 40.8 → 19.5 ms. Exact stays the default, because Fast fails `pieceSizesDoNotMatter` at 1e-4. **BF16 activations inside the GEMM.** Convert the F32 `x` to BF16 while loading A tiles into shared memory, keep the F32 accumulator and F32 output, and use the existing `linearTilesBf16CudaK` / `mma.m16n8k16.bf16` path for F32 × BF16. Add a `tensor.Precision { Fast, Exact }` (or per-model) switch: `Fast` is the default for inference, `Exact` keeps the PyTorch-golden tests at 1e-4. These are the same numerics as `llama.cpp`, which converts to BF16 before cuBLAS. | `tensor/ops.vs:229`, `tensor/grouped.vs:505` | GEMM 5.5 → 30–60 TFLOP/s (`pp256` GEMM 41 → ~5–8 ms) | Low (opt-in precision) |
| **P3** | **Make the tensor-core GEMM good.** It measured 7.8 TFLOP/s. The note in the doc said "142 TFLOP/s", but the 3090's dense BF16 peak with F32 accumulate is **71 TFLOP/s**. Needed: <br>• a 3–4 stage `cp.async` pipeline (today: one `cpAsyncCg16` + `cpAsyncWait0`, so no overlap) <br>• 128×128×32 / 128×64×32 tiles with 8 warps <br>• XOR-swizzled shared memory feeding `ldmatrix.x4` <br>• an epilogue through shared memory with 128-bit coalesced stores <br>• tile-size choice by shape (64×64 sliced-K for small N, like cuBLAS picks) | `tensor/grouped.vs:505-875` | 7.8 → 40–55 TFLOP/s (cuBLAS reaches ~60 here) | Medium–High |
| P4 | **Optional cuBLASLt fast path.** `dlopen("libcublasLt.so.12/13")` if present, otherwise use our kernel. This is exactly what `llama.cpp` runs, so it gives instant parity and acts as a reference to measure P3 against. | `std/rt/gpu/cuda.vs` + a `tensor` hook | Prefill GEMMs at cuBLAS speed on day one | Low (no dependency when absent) |
| **P5** (step 1 ✅) | **Step 1 done (0.2): SIMT tiled `sdpaPrefillTileK`, attention ~10.8 → ~3.7 ms at `pp256`.** Next steps: share K/V tiles across the GQA query heads, 64-bit shared-memory loads, then tensor cores. **Tensor-core FlashAttention-2 for prefill.** Q converted to F16 (KV is already F16), `mma.m16n8k16.f16` for Q·Kᵀ and P·V, 64-row Q tiles, `cp.async` double-buffered K/V tiles, GQA packing, causal block skipping. | `tensor/grouped.vs:1347` (`sdpaPrefillCudaK`) | 386 → ~25 µs per layer, **`pp256` −10 ms** | High |
| P6 | **Raise `prefillStep` from 256 to 512–2048** once P1–P5 land (`llama.cpp` default ubatch is 512). Bigger GEMMs are more efficient, and `pp512` stops paying for two partial passes. | `llm/session.vs:15` | `pp512` ~−15% | Low |
| P7 | **Prefill epilogue fusions:** residual add into the `o_proj`/`down_proj` GEMM epilogue, SwiGLU into the `gate_up` epilogue, RMSNorm row scale into the A-tile load (with D8). | `tensor/grouped.vs`, `nn/*` | −3 launches/layer and fewer activation round-trips; ~5–10% of prefill after P2/P3 | Medium |

### P1 — Runtime and Session Overheads

| # | Change | Where | Expected |
| --- | --- | --- | --- |
| ~~R1~~ ✅ | **Done (0.2): 19 → 0 ms.** `newSession` without the 19 ms cost. Don't zero the KV cache (nothing reads past `len`), allocate uninitialized, and keep a per-`Model` pool of KV caches so sessions reuse them. Optionally size `initialLen` from the prompt. | `nn/cache.vs:67, 258-262`, `tensor/memory.vs` (`allocUninit`), `llm/llm.vs` | 19 → <0.5 ms per session (matters for a server with a session per request) |
| R2 (measured) | **Not worth it on WSL2 (0.2):** the GPU itself takes ~22 µs per non-graph kernel there, and Vertex's launch path is already at 25–27 µs. Re-measure on bare-metal Linux before doing anything. **Cheaper non-graph launch path** (10.8–16 µs today). Once prefill GEMMs are fast, `pp32` will be **host-bound**: about 290 launches × 12 µs ≈ 3.5 ms of submission against ~3–4 ms of GPU work. Remove the per-launch `Arc`/`Mutex`/`Vec` allocations in `Use`/`mem.send`, use a thread-local arena for `PackedArg`s, and reuse event objects. | `tensor/launch.vs`, `std/rt/gpu/gpu.vs`, `cuda.vs:566-760` | Aim for 3–5 µs per launch |
| R3 (part ✅) | **Per-prompt capture done for 1–4 tokens (0.2, `pp2` 7.7 → 6.3 ms).** Capturing costs ~4 ms of host time, so longer prompts need the **bucketed** variant, which captures once and replays without capturing again. It is now the main lever for 8–64-token prompts: `llama.cpp` with graphs is at 3.7–6.3 ms there, and at 9.9–17 ms without them. **Graphs for prefill too.** Capture per bucketed length (16/32/64/…/512) with lengths read from an indirect state buffer, the same trick as `forwardDecodeIndirect`. Or capture once per exact length and LRU-cache the graph executables. | `llm/session.vs`, `qwen3.vs` | Removes R2's host cost entirely for repeated prompt sizes |
| R4 | **NVTX ranges.** `dlopen libnvToolsExt` (or the NVTX3 header-only scheme) and wrap layers and ops, so `nsys` timelines show `layer 7 / attn` instead of raw kernel names. Zero cost when nsys is absent. | `std/rt/gpu/cuda.vs`, `nn`, `llm` | Faster profiling loops |
| R5 | **A repeatable comparison script** (`bench/compare.sh` on the VM). It builds vbench, runs it and `llama-bench` at the same `pp`/`tg`/depth matrix, and prints one Markdown table, plus an optional `--nsys` kernel summary. Track results in this file. | `/root/bench` | Every change measured the same way |
| R7 | **Host codegen on x86-64 (`obsidian`).** An indexed `Vec` loop runs at ~9 ns per element and `push` at ~17 ns, roughly 10–30× what bounds-check elimination, hoisting `len`/`ptr` out of loops and loop vectorization would give. Find these loops on the hot path (sampling, repetition penalties, `argmax` on host, detokenizer, `fromSlice`) and replace them with bulk copies until codegen improves. Also reuse output `Vec`s across tokens, because first-touch page faults cost ~0.6 µs/KB on WSL2. | `obsidian/crates/codegen/x86`, `obsidian/crates/opt`, `llm/sample.vs`, `llm/generate.vs` | Host time per sampled token; faster model load (5.7–6 s today) |
| R6 | **CUBIN cache on disk** (`~/.cache/vertex/cuda/<sm>/<hash>.cubin` via `cuModuleGetLoadingMode`/`cuLinkComplete` output). Model load is 3.6 s today; check how much of that is PTX JIT versus GGUF reading. | `std/rt/gpu/cuda.vs:456` | Faster cold start |

### P2 — Heavy Refactors

| # | Refactor | Why |
| --- | --- | --- |
| H1 | **A graph and scheduler layer above `tensor`.** The model's forward pass builds an op DAG (like a ggml graph) instead of eagerly launching per op. That gives: <br>• static memory planning with liveness analysis, so one arena means zero allocations per forward pass and graph capture is trivial for any shape <br>• automatic fusion of elementwise chains (add → norm → scale) <br>• multi-stream concurrency for independent branches (Q/K/V when unfused, MoE experts) <br>• the same graph replayed for prefill buckets and decode | Most of the hand-written `*Indirect` duplication in `qwen3.vs`, `attention.vs` and `cache.vs` exists only to make graph capture possible. A real graph layer makes it general and removes the twin code paths. |
| H2 | **BF16/F16 activations end to end** (`Qwen3<bfloat16>`, `Tensor<bfloat16>` residual stream with an F32 accumulator in norms). | Halves activation traffic, removes the convert-on-load from P2, and is required for larger batch sizes. |
| H3 | **Persistent "megakernel" decode for small models.** One cooperative kernel per token (or per layer) that walks the layer sequence with grid-wide syncs or per-tile counters, prefetching the next layer's weights while the current one finishes. Hazy Research's 2025 Llama-1B megakernel showed large gains on exactly this model size. | At 0.6B there are ~285 kernel boundaries per token. Each costs a ~2–4 µs ramp-up/tail, about 0.6–1 ms/token. This is the only route clearly *past* the ~1.6 ms weight-bandwidth floor plus overheads. |
| H4 | **Kernel autotuning.** On the first run per `(GPU, shape)`, time 3–6 tile configurations for GEMM, GEMV and attention, and cache the choice next to the CUBIN cache. | Tile choices for a 3090 (82 SMs, 6 MB L2) are wrong for a 4090 (128 SMs, 72 MB L2) or an H100. |

### P3 — New Features

| # | Feature | Notes / expected |
| --- | --- | --- |
| F1 | **Quantized weights: `Q8_0`, `Q4_K`, `Q6_K`** (GGUF block formats). MMVQ GEMV with `dp4a` for decode; MMQ (`mma.m16n8k32.s8`) or dequantize-to-BF16-in-shared-memory for prefill. | Q8_0 roughly doubles decode speed and Q4_K_M roughly triples it. Needed for 7–32B models on 24 GB. Already listed in `TODO.md`. |
| F2 | **Quantized KV cache (`Q8_0` K/V)**, with dequantization fused into D2/P5 attention. | 2× less KV traffic at long context; helps `tg @ d=8k+` most. |
| F3 | **Speculative decoding**: n-gram/prompt-lookup first (no draft model), then a draft model (Qwen3-0.6B drafting for 4B/8B). | Verifying k = 4–8 tokens costs about one weight read *if* P1(a) is in place. 1.5–2.5× on chat and code. |
| F4 | **Batched decode and continuous batching with a paged KV cache.** | Server throughput ×5–20; reuses P1 kernels. |
| F5 | **Benchmark larger models** (Qwen3-4B/8B in BF16 and Q8_0) next to 0.6B. | At 0.6B, launch overhead and latency hide bandwidth problems. At 8B, the GEMV, attention and quantization work becomes visible. |
| F6 | **Multi-GPU tensor parallelism** (P2P `cuMemcpyPeerAsync`, NCCL optional). | 70B-class models. |

### Suggested Order

Done and pushed: D1, D3, D2, P1, P2 (opt-in), R1, R3 for 1–4 tokens, step 1 of P5.

1. **R3 bucketed prompt graphs:** `forward` with positions and lengths read from a device state buffer, as `forwardDecodeIndirect` already does. Capture once per length bucket (8/16/32/64) and replay, padding the prompt to the bucket. Expected `pp8`–`pp64` ~12 → ~4–6 ms. This is the biggest remaining gap on this host.
2. **P3 tensor-core GEMM quality**, then decide whether *Fast* should be the default for inference (as `llama.cpp` effectively does). *Fast* `pp256` is 19.5 ms against 11 ms.
3. **P5 steps 2–3:** GQA tile sharing and wider shared-memory loads, then tensor cores.
4. **D5–D8** decode fusions, to pull clearly ahead of `llama.cpp` at every depth. **P6** (`prefillStep` 512) once prefill is GEMM-efficient.
5. **F1 (Q8_0 first)** and **F3**.
6. **H1–H4** as the codebase grows to more architectures and models.

---

## 3. Done So Far (Stages 1–5)

All of this was verified on the 3090: `tensor` 33/33, `nn` 18/18, `llm` 16/16 live PyTorch goldens (worst score diff 5.58e-5).

| Stage | What landed | `tg` @ d=0 | `pp256` |
| --- | --- | ---: | ---: |
| Baseline | `vertex 0.2.0` + x86-64 `Select` fix | 10.4 tok/s | 316 tok/s |
| 1. CUDA runtime | One error slot instead of per-launch `cuMemAlloc`/`cuMemFree`/`cuMemcpy`; small-arg staging ring; non-blocking stream + async copies; event pool, no per-launch waiter; cached `VERTEX_GPU` | 42.8 | — |
| 2. Codegen | `sm_80`+ target; fast-math `ex2/rsqrt.approx`; FMA contraction; fixed `float32x2` `.local` spills | 59.0 | 359 |
| 3. CUDA kernels | Coalesced `linearGemvCudaK`; BF16/F16 `mma.m16n8k16` tile GEMMs; F32 register-tiled GEMM; split-K decode attention; shared-KV prefill attention | 67.1 | 6,149 (BF16 TC) |
| 4. Fusions | Fused QKV + gate/up; `addRmsNorm`; QK-norm + RoPE + KV write; RoPE table on GPU | 88.7 | 4,950 (F32 exact) |
| 5. Graph + argmax | Indirect-state decode (`forwardDecodeIndirect`) captured in one CUDA graph; on-GPU argmax | **330.8** | 4,938 |
| Today (re-measured) | — | 325.4 | 4,621 |

| Per-op (micro) | Baseline | Today |
| --- | ---: | ---: |
| `linear lm_head [1,1024]×[151936,1024]` | 5.681 ms (55 GB/s) | 0.461 ms (675 GB/s) |
| `linear prefill [256,1024]×[3072,1024]` | 7.851 ms (0.21 TFLOP/s) | 0.322 ms (5.0 TFLOP/s) |
| `swiglu [1,3072]` | 0.229 ms | 0.026 ms |
| `sdpa` decode kvLen 128 / 512 / 2048 | 0.295 / 0.623 / 1.658 ms | 0.031 / 0.056 / 0.061 ms |
| `sdpa` prefill seq 256 | 4.821 ms | 0.396 ms |
| trivial launch (`add` / `rmsNorm`) | 241 / 174 µs | 10.8 / 16.0 µs |

Items from the earlier version of this file that are now done, and so dropped from the plan: 1.1–1.6 (runtime tax, except the pinned-download part, now D3), 2.1–2.5 and 2.8 (codegen), 3.1, 3.3 and 3.4 in their first form, 4.1–4.6, and CUDA graphs. Still open from the old list:

- 2.6: redundant `group var` zero-init + `bar.sync`
- 2.7: device-call inlining / immediate offsets
- 2.9: `subgroup.sum` without `activemask`
- 2.11: 64-bit `div`/`rem` in indexing
- 3.5 (now P4), 3.6 (now F1), 4.7 (now H2), 4.8 (now R1/F4)
- 5.x (now F2–F6 and R6)

It is worth re-running the PTX census from the original audit (vector loads, `.local` slots, `call` count, `ld.global.nc`) on the current binary to confirm 2.6–2.11 still matter.

---

## 4. Corrections to the Earlier Version

- **RTX 3090 tensor-core peak:** 71 TFLOP/s dense for BF16/F16 with an F32 accumulator (142 is the F16-accumulate or 2:4-sparse figure). TF32 is 35.6 TFLOP/s. All "% of peak" figures for prefill should use 71.
- **"Stage 3 puts Vertex at full parity" did not hold for prefill.** The BF16 tensor-core path is only used when *activations* are BF16, and Qwen3 runs F32 activations. So prefill uses `linearTilesF32CudaK`, and its grid underfills the GPU below ~128 rows. See P1 and P2.
- **Decode is no longer launch- or host-bound.** GPU kernel time adds up to the wall time, so further decode wins must come from kernels (D1, D2, D5–D8) or a megakernel (H3), not from runtime work.

---

## Appendix A. Hardware (RTX 3090, `sm_86`, WSL2)

82 SMs, 24 GB GDDR6X at 936 GB/s, 6 MB L2, 128 KB L1/shared memory per SM (up to 99 KB of shared memory per block). FP32: 35.6 TFLOP/s. BF16/F16 tensor cores with F32 accumulate: 71 TFLOP/s dense. CUDA UMD 13.4, driver 615.78. `llama.cpp` b13418 is built against CUDA 12.8 (cuBLAS). Weight-bandwidth floor for Qwen3-0.6B BF16: 1.198 GB / 936 GB/s ≈ 1.28 ms/token (~780 tok/s).

## Appendix B. Original Baseline Diagnosis (2026-12-17 morning, before Stages 1–5)

Kept for history:

- 535 launches per token, each costing 174–241 µs because of per-launch `cuMemAlloc`/`cuMemFree`/`cuMemcpy` of the error record and `&Layout` arguments, plus `cuEventCreate` and a waiter thread.
- The PTX targeted `sm_75`, with no vector loads, no `mma`, no `cp.async`, and a 333-line software `exp`.
- 424 `ld.local` / 261 `st.local` spills (45 slots in `sdpaSharedK`).
- Prefill on CUDA fell back to `linearPairsK` at 0.21 TFLOP/s.
- Baseline `llama.cpp` comparison: `tg` 10.4 vs 372 tok/s (35.9×); `pp256` 316 vs 28,665 tok/s (90.8×). With CUDA graphs disabled, `llama.cpp` decodes at 184.6 tok/s on this WSL2 VM.

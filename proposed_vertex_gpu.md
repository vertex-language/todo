# Proposed: GPU support in Vertex

Written 2026-12-13. A brainstorm, not a settled design: how far `kernel func`
can go, what it is called, how `vertex run` gets it onto a GPU, and where the
line falls between the language, `core`, `std` and separate packages.

The goal: in Vertex (2026–27), the GPU works out of the box. A program with a
`kernel func` runs with `vertex run` on a Mac, on a Linux or Windows box with
an NVIDIA driver, and on a laptop with no GPU at all, with no SDK, no toolkit
and no build flags. The default is portable code. Vendor features stay one
`import` away for when they are needed.

References:

- **`vertex`**: vsc already has `@kernel`, `@vertex` and `@fragment`
  (`vsc_ty_utils/src/attrs.rs`), the `gpu_*` intrinsics
  (`vsc_codegen_obsidian/src/intrinsic.rs`) and an `air64-apple-macos*`
  target. A test compiles a `.vs` kernel to a `.metallib` and runs it on Metal
  (`compiles_and_runs_air64_gpu_kernel_on_metal`).
- **`obsidian`**: the AIR backend (milestone 1), and the NVPTX backend, now run
  on a T4 (`proposed_obsidian_nvptx64.md` §12). It covers `f16`/`bf16`,
  vectors, `f64` math, inline PTX and the warp ops.
  `proposed_obsidian_gpu.md` sets out the three levels (portable core,
  vendor intrinsics, backend-only) and sketches this frontend in its §6.
- **`darwin/metal`**: Metal bindings over `objc_msgSend`: device, queue,
  buffer, clear and present. Its header already says "the base for `gpu`".
- **`window`**: the pattern for a cross-platform package over the OS binding
  repos (`@cfg(target_os = "macos") require darwin …`).
- **`proposed_net.md`**: the std line for networking: "if the kernel
  implements a protocol, std wraps it; if user space implements it, it's a
  package". §7.2 applies the same rule to GPUs.

---

## 1. Where things stand

| Piece | Today | Gap |
| --- | --- | --- |
| Kernel syntax | `@kernel func f(...)`, raw pointers, builtins declared by hand with `@intrinsic("gpu_thread_id_x")` | No `kernel func`, no `gpu` package, no slices or safe parameters |
| Device targets in vsc | `air64` (whole package → `.metallib`) | No `nvptx64` target, though obsidian has the backend |
| Single source | None: the kernel is its own package, built for `air64` | A host program can't contain and launch a kernel |
| Host runtime | None in std. `darwin/metal` has a device, queue and buffer, but no compute pipeline | No `gpu.Device`, `Buffer` or launch |
| Types | `float32`/`float64`; no half types, no SIMD vectors | obsidian has `F16`, `Bf16`, `v32`/`v64`/`v128` |
| Obsidian GPU ops | `Opcode::Gpu` (IDs, barriers, subgroup ops), `FMath`, scoped atomics, AIR and PTX backends | AMD, SPIR-V and DXIL not built |

The base is there: obsidian's portable GPU core (level 1) is done and tested on
two vendors. Most of this proposal is the frontend and the runtime.

---

## 2. Design rules

1. **Portable by default, backend-specific by choice.** A `kernel func` that
   imports only `gpu` runs on every backend. Backend-specific hardware
   features live in `gpu/cuda`, `gpu/metal`, `gpu/hip` and `gpu/vulkan`,
   available only under the matching `@cfg`. This is obsidian's level 1 /
   level 2 split, seen from the language.
2. **The surface follows obsidian's meaning, not its spelling.** Every `core`
   GPU function maps to an obsidian `GpuOp`, `FMath` or atomic (or a short,
   fixed sequence of them, such as `globalId()`'s three), with the same
   semantics. Names are Vertex's (`camelCase`, and the converged terms in §3),
   so they can differ from the `.obs` text. One deliberate rename:
   obsidian's `gpu.thread_id` is the *global* index, while CUDA's
   `threadIdx` is the *local* one. Vertex says `globalId` and `localId` and
   never has a bare `threadId`.
3. **Safe by default, and the borrow checker earns its keep.**
   - A launch borrows its arguments until it finishes, so host code can't
     read a buffer while the GPU writes it.
   - Kernels have no undefined behavior from races, out-of-bounds indexes or
     divergent barriers (§4.3–4.6).
   - `unsafe` remains for what the hardware can do but the compiler can't check.
4. **One program, one type check.** Host and device code are type-checked
   together, and generic kernels are instantiated from host launch sites. The
   split into a host module and device modules happens after MIR, so the user
   never sees it.
5. **No toolkit to install.**
   - Obsidian writes `.metallib` without Xcode, and PTX without the CUDA
     toolkit.
   - The NVIDIA driver compiles PTX itself, and Metal ships with macOS.
   - The runtime loads drivers with `dlopen` and never links against them, so
     a binary runs on machines without a GPU.
6. **Promote, don't predict.** As in obsidian, a vendor feature moves into the
   portable `gpu` API only once two backends give it the same meaning.

---

## 3. Names: where the field has converged

The bedrock (indices, barriers, subgroup ops, atomics) has largely converged
in meaning, but in three different vocabularies:

- the CUDA family: CUDA, Mojo, Triton, cuTile;
- the graphics family: WGSL/WebGPU, Vulkan, HLSL, Metal;
- the compute standards: SYCL, OpenCL.

Vertex picks one name per concept. The tables show the main spellings, then
the pick and why.

### 3.1 The execution hierarchy

| Concept | CUDA / Mojo | Metal | WGSL / Vulkan | HLSL | SYCL | obsidian | **Vertex** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| One invocation | thread | thread | invocation | thread | work-item | thread | **thread** |
| Lanes in lockstep | warp | SIMD-group | subgroup | wave | sub-group | subgroup | **subgroup** |
| Threads sharing a barrier and memory | block (CTA) | threadgroup | workgroup | thread group | work-group | group | **group** |
| One launch | grid | grid | dispatch | dispatch | ND-range | grid | **grid** |

- **`subgroup`**: Vulkan, WGSL, SYCL and OpenCL all say subgroup. "Warp" and
  "wave" name one vendor's hardware.
- **`group`**: what obsidian already says, and the shared root of
  threadgroup and workgroup. CUDA's "block" collides with code blocks and
  Triton's block-level meaning.

### 3.2 Indices and sizes

| Value | CUDA | Metal | WGSL | Mojo | obsidian (`gpu.`) | **Vertex** (`gpu.`) |
| --- | --- | --- | --- | --- | --- | --- |
| Index in the grid | `blockIdx*blockDim+threadIdx` | `thread_position_in_grid` | `global_invocation_id` | `global_idx` | `thread_id.*` | **`globalId()`** |
| Index in the group | `threadIdx` | `thread_position_in_threadgroup` | `local_invocation_id` | `thread_idx` | `local_id.*` | **`localId()`** |
| Group's index | `blockIdx` | `threadgroup_position_in_grid` | `workgroup_id` | `block_idx` | `group_id.*` | **`groupId()`** |
| Group size | `blockDim` | `threads_per_threadgroup` | `@workgroup_size` | `block_dim` | `group_size.*` | **`groupSize()`** |
| Grid size in groups / threads | `gridDim` / — | `threadgroups_per_grid` / `threads_per_grid` | `num_workgroups` | `grid_dim` | `grid_groups.*` / `grid_size.*` | **`gridGroups()`** / **`gridSize()`** |
| Flat index in the group | — | `thread_index_in_threadgroup` | `local_invocation_index` | — | `local_index` | **`localIndex()`** |
| Lane | `%laneid` | `thread_index_in_simdgroup` | `subgroup_invocation_id` | `lane_id()` | `lane_id` | **`laneId()`** |
| Subgroup's index, count, width | — | `simdgroup_index_in_threadgroup` | `subgroup_id`, —, `subgroup_size` | — | `subgroup_id`, `subgroups`, `subgroup_size` | **`subgroupId()`**, **`subgroups()`**, **`subgroupSize()`** |

- **3D results.** The 3D values return `gpu.Dim3 { x, y, z }` of `uint`,
  because indexes are `uint` in Vertex. Each axis is also available on its
  own (`globalId().x` lowers to one op).
- **`index()`.** `gpu.index()` is shorthand for `globalId().x`, the
  one-dimensional case almost every kernel starts with. It is Mojo's
  `global_idx` and Triton's `program_id`, at thread level.

### 3.3 Memory spaces

| Space | CUDA | Metal | WGSL | HLSL | SYCL | obsidian | **Vertex** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Per launch, all threads | global | `device` | `var<storage>` | `RWStructuredBuffer` | global | `ptr(device)` | **slice and `Buffer` parameters** |
| Read-only, cached | `__constant__`, `const __restrict__` | `constant` | `var<uniform>` | `cbuffer` | constant | `ptr(const)` | **`&[T]` parameters** (the backend picks `.nc`/`constant`) |
| Per group | `__shared__` | `threadgroup` | `var<workgroup>` | `groupshared` | local | `ptr(group)` | **`group var`** |
| Per thread | local | `thread` | `var<function>` | — | private | `ptr(private)` | **ordinary `let`/`var`** |

**`group var`, not `shared`.** "Shared memory" is the phrase ML engineers know
(CUDA, Mojo), but in a Rust-based language "shared" already means `&T` and
`Arc`. `group var` also matches §3.1 and obsidian's `group`. The guide should
say "`group var` (CUDA's shared memory)" the first time it uses the term.

### 3.4 Synchronization and subgroup operations

| Operation | CUDA | Metal | WGSL | HLSL | obsidian | **Vertex** |
| --- | --- | --- | --- | --- | --- | --- |
| Group barrier | `__syncthreads()` | `threadgroup_barrier` | `workgroupBarrier()` | `GroupMemoryBarrierWithGroupSync` | `gpu.barrier` | **`gpu.barrier()`** |
| Subgroup sum | `__reduce_add_sync` | `simd_sum` | `subgroupAdd` | `WaveActiveSum` | `gpu.reduce.add` | **`subgroup.sum(x)`** |
| Min / max | `__reduce_min_sync`, `_max_` | `simd_min`, `simd_max` | `subgroupMin`, `subgroupMax` | `WaveActiveMin`, `Max` | `gpu.reduce.min`/`max` (`_s`/`_u` for integers) | **`subgroup.min(x)`, `max(x)`** |
| Prefix sums | — | `simd_prefix_inclusive_sum` | `subgroupInclusiveAdd` | `WavePrefixSum` | `gpu.scan.{incl,excl}.add` | **`subgroup.inclusiveSum(x)`, `exclusiveSum`** |
| Shuffles | `__shfl_sync`, `_xor`, `_up`, `_down` | `simd_shuffle*` | `subgroupShuffle*` | `WaveReadLaneAt` | `gpu.shuffle*` | **`subgroup.shuffle(x, lane)`, `shuffleXor`, `shuffleUp`, `shuffleDown`** |
| Broadcast | `__shfl_sync(m, x, 0)` | `simd_broadcast`, `simd_broadcast_first` | `subgroupBroadcast`, `subgroupBroadcastFirst` | `WaveReadLaneAt`, `WaveReadLaneFirst` | `gpu.broadcast`, `gpu.broadcast_first` | **`subgroup.broadcast(x, lane)`, `broadcastFirst(x)`** |
| Votes | `__ballot_sync`, `__any_sync`, `__all_sync` | `simd_ballot`, `simd_any`, `simd_all` | `subgroupBallot`, `subgroupAny`, `subgroupAll` | `WaveActiveBallot`… | `gpu.ballot`, `any`, `all` | **`subgroup.ballot(p)`, `any(p)`, `all(p)`** |
| First active lane | — | `simd_is_first` | `subgroupElect` | `WaveIsFirstLane` | `gpu.is_first` | **`subgroup.isFirst()`** |
| Atomics | `atomicAdd` | `atomic_fetch_add_explicit` | `atomicAdd` | `InterlockedAdd` | `atomic.*` + scope | **std's `AtomicUint32.fetchAdd(v, Ordering)`, plus `Scope`** |

- **`sum`, not `add`.** Graphics APIs say "add". ML and array APIs (NumPy, the
  Array API standard, PyTorch, Triton's `tl.sum`) and Rust's
  `Iterator::sum` say `sum`, and Vertex is pitched at AI.
- **Atomics reuse std.** Kernels use the same `AtomicUint32` and
  `Ordering` as CPU code, so one function works on both. A scope is an
  extra argument (`fetchAddIn(v, Ordering.Relaxed, Scope.Group)`), and the
  default is `Scope.Device`. Metal has only relaxed device atomics, so a
  stronger ordering is a capability (§6.4).
- **Quads.** Obsidian also has the quad ops (groups of four lanes, used for
  derivatives and 2×2 image work): Metal `quad_*`, WGSL `quadBroadcast` and
  `quadSwapX`, HLSL `QuadReadAcrossX`. They go in `subgroup.quad`, mirroring
  the names above (`quad.shuffleXor`, `quad.sum`…).
- **Not yet portable.** Bitwise and/or/xor reductions exist in every API but
  not in obsidian's core, so they stay out of `subgroup` until obsidian adds
  them (rule 6).

### 3.5 Types

| Type | CUDA | Metal | WGSL | PyTorch / JAX / ONNX | Mojo | obsidian | **Vertex** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Half | `__half` | `half` | `f16` | `float16` | `Float16` | `f16` | **`float16`** |
| Brain float | `__nv_bfloat16` | `bfloat` | — | `bfloat16` | `BFloat16` | `bf16` | **`bfloat16`** |
| FP8 | `__nv_fp8_e4m3`, `_e5m2` | Metal 4 FP8 | — | `float8_e4m3fn`, `float8_e5m2` | `Float8_e4m3fn` | — | **`float8e4m3`, `float8e5m2`** (later) |
| FP4 (MX/NV) | `__nv_fp4_e2m1` | — | — | `float4_e2m1fn_x2` | — | — | **`float4e2m1`** (later, packed) |
| 4-lane vector | `float4` | `float4` | `vec4<f32>` / `vec4f` | — | `SIMD[DType.float32, 4]` | `v128`, `f32x4` lanes | **`float32x4`** |

- **Half and narrow floats.** The ML dtype names (`float16`, `bfloat16`,
  `float8_e4m3fn`) already match Vertex's long-form names (`float32`,
  `int64`). They become primitive types, because obsidian has `F16`/`Bf16`
  and CPUs (AArch64 FP16, x86 AVX-512 FP16) can use them too. They are not
  GPU-only.
- **`float8e4m3`.** This is the OCP E4M3 that PyTorch calls `e4m3fn`. Vertex
  drops the `fn`, since it has only the one variant.
- **SIMD vectors.** `float32x4`, `uint32x4`, `float16x2` and the like follow
  Rust's `core::simd` aliases, Arm NEON and WASM (`f32x4`), with Vertex's
  long-form element names. They are aliases for `Simd<float32, 4>`, map onto
  obsidian's `v32`/`v64`/`v128`, and work on CPUs too.
- **3-lane vectors.** `float32x3` is aligned to 16 bytes, as in Metal and
  WGSL, so it can't be packed. A packed form, if needed, is a
  `[float32; 3]`.
- **3D math names.** A 3D package's `Vec3` is an alias for `float32x3`, so
  shader code and scene code share one type.

### 3.6 Kernel declaration, launch and host objects

| | CUDA | Metal | WGSL / WebGPU | SYCL | Mojo | Triton / cuTile | **Vertex** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Entry point | `__global__ void` | `kernel void` | `@compute fn` | lambda in `parallel_for` | plain `fn` | `@triton.jit`, `@ct.kernel` | **`kernel func`** |
| Device helper | `__device__` | any function | any `fn` | any reachable function | any `fn` | `@triton.jit` | **any reachable `func`** (no marker) |
| Group size | `<<<g, b>>>` | `dispatchThreads(…, threadsPerThreadgroup:)` | `@workgroup_size(64)` | `nd_range` | `block_dim=` | `num_warps=` | **`@groupSize(256)`, or chosen at launch** |
| Device | `CUdevice` | `MTLDevice` | `GPUDevice` | `sycl::device` | `DeviceContext` | `torch.device` | **`gpu.Device`** |
| Memory | `cudaMalloc` | `MTLBuffer` | `GPUBuffer` | `buffer`/USM | `DeviceBuffer` | tensors | **`gpu.Buffer<T>`** |
| Queue | stream | `MTLCommandQueue` | `GPUQueue` | `queue` | `DeviceContext` | stream | **`gpu.Queue`** |
| Launch | `<<<>>>`, `cuLaunchKernel` | `dispatch…` | `dispatchWorkgroups` | `parallel_for` | `enqueue_function` | `kernel[grid](…)`, `ct.launch` | **`k.launch(grid, args)`** |
| Wait | `cudaStreamSynchronize` | `waitUntilCompleted` | `onSubmittedWorkDone` | `wait()` | `synchronize()` | — | **`.await`, or `…Blocking`** |

- **`kernel`.** Metal and OpenCL use it as a keyword, and cuTile says
  `ct.kernel`. Every ML engineer calls these "kernels".
- **No device marker.** Modern systems dropped CUDA's `__device__`: SYCL,
  Mojo, WGSL and Rust-GPU compile whatever a kernel reaches.
- **`Queue` and `launch`.** Every API except CUDA's says queue; ML says
  launch, while graphics says dispatch.
- **`await` and `Blocking`.** These follow std's own pair (`readText` /
  `readTextBlocking`, `sendBlocking`).

### 3.7 ML naming, for the packages above std

| | PyTorch | JAX / NumPy | MLX | Metal 4 | Burn | **Vertex `tensor`** |
| --- | --- | --- | --- | --- | --- | --- |
| The n-d type | `Tensor` | `Array` | `array` | `MTLTensor` | `Tensor` | **`Tensor`** |
| Element type | `dtype=torch.bfloat16` | `dtype=jnp.bfloat16` | `mx.bfloat16` | data type | `DType` | **`DType.Bfloat16`**, generic `Tensor<T>` too |
| Placement | `device="cuda"` / `"mps"` | `jax.devices()` | unified memory | device | `Device` | **`gpu.Device`** (the same type std uses) |
| Ops | `matmul`, `sum(dim)`, `permute`, `cat` | `matmul`, `sum(axis)`, `permute_dims`, `concat` | `matmul`, `sum`, `concatenate` | `matmul2d` | `matmul`, `sum_dim` | **`matmul`, `sum(axis)`, `permute`, `concat`, `softmax`, `where`** |
| Compile | `torch.compile` | `jax.jit` | `mx.compile` | — | fusion | **`tensor.compile`** (later) |

Use `Tensor` (PyTorch, TensorFlow, Burn, ONNX and now Metal 4) over `Array`.
Take op names from the Python Array API standard, where it and PyTorch differ
only by habit, in `camelCase`.

### 3.8 3D naming, for the graphics packages

WebGPU is the converged modern vocabulary. Vulkan, Metal and D3D12 map onto
it, and wgpu and Dawn implement it natively: `Device`, `Queue`, `Buffer`,
`Texture`, `TextureView`, `Sampler`, `BindGroup`, `ShaderModule`,
`RenderPipeline`, `ComputePipeline`, `CommandEncoder`, `RenderPass` and
`Surface`. A `render` package should use these names. Scenes are glTF 2.0 and
OpenUSD. The shader stages are `vertex func` and `fragment func`, beside
`kernel func` (vsc already has `@vertex` and `@fragment`). Yes, that means
`vertex func` in a language called Vertex.

---

## 4. The language: `kernel func`

### 4.1 The smallest program

```vertex
package main

import "gpu"

kernel func saxpy(a: float32, x: &[float32], y: &mut [float32]) {
    let i = gpu.index()
    if i < y.len() {
        y[i] = a * x[i] + y[i]
    }
}

func main() -> gpu.Result<()> {
    let x: Vec<float32> = vec[1.0; 1_000_000]
    var y: Vec<float32> = vec[2.0; 1_000_000]
    saxpy.launchBlocking(y.len(), (2.0, &x, &mut y))?
    println("{}", y[0])                       // 4
    Ok(())
}
```

`vertex run .` runs this on the Mac's GPU, on an NVIDIA GPU, or on the CPU.
Nothing in it names a backend.

- **A qualifier, like `async`.** `kernel` is a function qualifier, as `async`
  and `unsafe` are: `kernel func`, `public kernel func` and
  `kernel func f<T: Float>`.
  - `@kernel` stays as the attribute it desugars to, so vsc's existing path
    keeps working.
  - A kernel returns `()`. Results go into its `&mut` parameters.
- **A value with `launch`.** The name `saxpy` is a value with `launch` and
  `launchBlocking` methods. It is not callable as a function from the host.
- **No device marker.** Any `func` a kernel reaches is compiled for the
  device, provided it passes §4.2.

### 4.2 What a kernel may contain

vsc builds the call graph reachable from each kernel after monomorphization,
and checks it the way it checks `const` contexts. Each error names the path,
for example "`saxpy` → `normalize` → `Vec.push` allocates on the heap".

**Allowed:**

- integers, floats, `bool`, `char`, `float16`, `bfloat16` and SIMD vectors;
- structs, enums, tuples and arrays of those, including `Option` and `Result`;
- references and slices into device, group and thread memory;
- generics, traits, `implement`, `match`, loops, and iterators over ranges and
  slices;
- function literals that capture by copy and are called inside the kernel;
- std's atomics, `float.sin()` and the other math methods, and `core`.

**Not allowed:**

- the heap: `string`, `Vec`, `Box`, `class`, `Rc` and `Arc`;
- `async`, threads, `Mutex`, channels, I/O and `thread_local`;
- `extern "C"` calls (vendor intrinsics excepted), and mutable `static`s other
  than atomics;
- unwinding: a panic ends the thread instead (§4.6).

**Allowed per target** (§6.4): `float64`, recursion, `dyn Trait`, inline
`asm` and non-relaxed atomics. PTX has them all and AIR has none, so they are
checked against each device target, not banned.

**Shared code.** Most of `core` passes as it is: `Option`, iterators,
`min`/`max`, the integer methods. One function can serve both CPU and GPU, the
property that makes a GPU numerics library cheap to write.

### 4.3 Parameters, and why the borrow checker matters here

**What a kernel parameter can be:**

- **A value** of a plain `Copy` type: scalars and structs. It is passed in the
  parameter block.
- **`&[T]`**: read-only. It lowers to `ptr(device, T, read)` plus a length.
  The length is a hidden parameter, so `x.len()` works and indexes are
  checked.
- **`&mut [T]`**: read-write, lowered the same way.
- **`&T` / `&mut T`**: a single element.
- **`group &mut [T]`**: dynamic group memory, sized at launch. This is
  obsidian's `ptr(group)` parameter, and for now there is one per kernel, as
  obsidian allows.

**On the host**, `launch` takes those types too, so the borrow checker does the
work:

- `&mut y` is exclusive until the launch finishes, so the host can't read `y`
  while the GPU writes it.
- Passing `&mut y` twice, or `&y` alongside `&mut y`, is a compile error.

No other GPU language gets this for free.

**Inside the kernel**, a `&mut [T]` is seen by every thread at once, so it
can't mean Rust's exclusive borrow. Here are three options:

| | Inside the kernel, `y: &mut [T]` is… | Safe? | Cost |
| --- | --- | --- | --- |
| A | Writable by any thread at any index. A race on one element leaves one of the written values, never undefined behavior. `T` must be **`gpu.Plain`** (any bit pattern valid, auto-derived like `Copy`) | Yes | Obsidian must not assume no aliasing between threads, which it doesn't today |
| B | Writable only at an index derived from `gpu.index()`, with other indexes `unsafe` or atomic | Yes | A dataflow check that rejects legitimate scatter |
| C | Raw, like CUDA and Mojo: races are undefined | No | None |

**Recommendation: A**, with B as a lint ("this write isn't indexed by the
thread's own ID; two threads may race"):

- GPUs already behave like A for aligned stores up to 64 bits.
- `Plain` rules out the tearing that could make an enum or a `bool` invalid.
- C belongs behind `unsafe` (raw pointers still exist).

**Ownership of data.** Slices passed to `launch` are copied in and out by the
runtime. That stays sound even if a pending launch is leaked with
`mem.forget`: the GPU writes only into staging memory the runtime owns, and
the copy back happens only when the launch completes normally. On unified
memory the copy is a plain `memcpy`, and a `gpu.Buffer<T>` avoids it
everywhere (§5.2).

### 4.4 Group memory and barriers

```vertex
import "gpu"
import "gpu/subgroup"

@groupSize(256)
kernel func groupSums(xs: &[float32], sums: &mut [float32]) {
    group var partial: [float32; 64]          // one slot per subgroup; 64 covers 4-lane subgroups
    let i = gpu.index()
    let v = if i < xs.len() { xs[i] } else { 0.0 }
    let s = subgroup.sum(v)
    if subgroup.isFirst() {
        partial[gpu.subgroupId()] = s
    }
    gpu.barrier()
    if gpu.localIndex() == 0 {
        var total: float32 = 0.0
        for k in 0..gpu.subgroups() {
            total += partial[k]
        }
        sums[gpu.groupId().x] = total
    }
}
```

- **`group var`** declares memory shared by the group. It lowers to an
  obsidian `space(group)` global, one per kernel instance. Its type must be
  `Plain` and sized at compile time. A read before any write is a compile
  error where vsc can see it; otherwise the kernel zero-fills it on entry, as
  WGSL requires.
- **Barrier uniformity.** `gpu.barrier()` and the `subgroup` operations
  require every thread to reach them. vsc runs WGSL's **uniformity analysis**:
  a barrier under control flow that depends on a thread's ID or on memory is
  a compile error. WGSL is the only mainstream language that checks this
  (Chrome 145 widened it with `subgroup_uniformity`). Elsewhere it deadlocks
  or corrupts results at run time, and Vertex shouldn't allow that.

### 4.5 Generic kernels

```vertex
kernel func scale<T: gpu.Float>(k: T, xs: &mut [T]) {
    let i = gpu.index()
    if i < xs.len() { xs[i] = xs[i] * k }
}

scale.launchBlocking(n, (2.0 as float16, &mut halves))?    // instantiates scale<float16>
```

- **Instances.** They come from host launch sites, as CUDA templates do.
- **Generic code.** `gpu.Float` covers `float16`, `bfloat16`, `float32` and
  `float64` (where available), so a numerics package can write one generic
  kernel.

### 4.6 Errors inside kernels

Obsidian's open question 4 (what `trap`, division by zero and bounds checks do
on a GPU) gets a Vertex answer:

- **Bounds checks stay on.** Indexes are checked as on the CPU, and checks are
  removed where vsc can prove them (`if i < y.len()`).
  `getUnchecked`/`getUncheckedMut` are `unsafe`.
- **A failure ends only that thread.** A failed check, a `panic(...)`, an
  `unwrap` of `None` or integer division by zero ends that thread. The first
  thread to fail claims a per-launch error record with one atomic
  compare-exchange, and writes the kernel, source location and thread ID into
  it.
- **The host sees a `Result`.** `launch` returns
  `Err(gpu.Error.Panic { kernel, location, thread, message })`. A GPU fault
  becomes a Vertex `Result` instead of a hang, a corrupt buffer or a
  process-killing driver error.
- **Printing** (`println` in a kernel) works later through a ring buffer the
  runtime drains, with the format string kept on the host. CUDA's `vprintf`
  and Metal's shader logging both work this way.

### 4.7 Dropping down to the hardware

```vertex
import "gpu"

// packed[i] = low 16 bits of a[i] | low 16 bits of b[i] << 16
kernel func pack(a: &[uint32], b: &[uint32], packed: &mut [uint32]) {
    let i = gpu.index()
    if i >= packed.len() { return }
    @cfg(gpu = "cuda")
    {
        var r: uint32 = 0
        asm("prmt.b32 {0}, {1}, {2}, 0x5410;", out(reg32) r, in(reg32) a[i], in(reg32) b[i])
        packed[i] = r
    }
    @cfg(not(gpu = "cuda"))
    {
        packed[i] = (a[i] & 0xffff) | (b[i] << 16)
    }
}
```

- **`@cfg(gpu = "cuda" | "metal" | "hip" | "vulkan" | "cpu")`** selects code
  per device backend, matching `gpu.Backend` and `VERTEX_GPU=…`.
  `@cfg(gpuArch = "sm_90")` selects a level, inside one build that
  produces several device modules (§6). So a backend-specific path and a
  portable path live in the same kernel, and each device module keeps only
  its own.
- **`gpu/cuda`, `gpu/metal`, `gpu/hip`, `gpu/vulkan`** expose obsidian's
  backend-specific intrinsics (level 2), imported under the same `@cfg`
  (`@cfg(gpu = "cuda") import cuda from "gpu/cuda"`): CUDA/PTX
  `cuda.mma<16, 8, 16>(…)`, `wgmma`, `tcgen05`, `cp.async` and TMA; Metal
  `simdgroup_matrix` and Metal 4 tensor ops; HIP/AMDGPU MFMA/WMMA and DPP;
  Vulkan cooperative matrices. This is Rust's `core::arch` pattern, named
  after backends rather than company names so cross-vendor targets like
  Vulkan fit cleanly alongside CUDA and Metal.
- **Inline assembly.** `asm(...)` and `globalAsm(...)` already work: obsidian
  prints PTX `asm` with operands replaced (NVPTX §12).
- **Promotion.** Matrix multiply-accumulate on a subgroup is the first
  candidate to move into the portable API. Vulkan calls it cooperative matrix,
  WebGPU subgroup matrix, Apple simdgroup matrix, NVIDIA `wmma`. Once two
  backends agree, it becomes `subgroup.Matrix<T, M, N>` with `mma`.

### 4.8 Lambdas, later

Mojo, SYCL, Kokkos and C++ AMP all have a one-off parallel loop. A Vertex
version:

```vertex
gpu.forEach(n, func(i) { y[i] = a * x[i] + y[i] }).await?
```

A function literal captures `a`, `&x` and `&mut y`, and the compiler makes it
an anonymous kernel. It needs everything in §4.2–4.3 first, then the closure's
captures turned into kernel parameters. It is worth having: it is how most
people will first write GPU code.

---

## 5. The host side: std's `gpu`

### 5.1 Launch

```vertex
saxpy.launchBlocking(n, (a, &x, &mut y))?                    // default device, waits
saxpy.launch(n, (a, &x, &mut y)).await?                      // async
saxpy.on(&device).launch(gpu.Grid.groups((w / 16, h / 16), (16, 16)), args).await?
```

- **The grid.** It is anything that converts to `gpu.Grid`:
  - A `uint` is a one-dimensional thread count. The group size comes from
    `@groupSize`, or from the runtime's choice for the device (256 on NVIDIA,
    the pipeline's `threadExecutionWidth` multiple on Metal). The last group
    is partial, which is why kernels test `i < len`.
  - `(w, h)` and `(w, h, d)` are 2D and 3D thread counts.
  - `Grid.groups(count, size)` is exact, CUDA-style.
- **The arguments.** They are a tuple whose types must match the kernel's
  parameters, checked at compile time. A parameter typed `&[T]` accepts a
  `&[T]`, a `&Vec<T>` or a `&gpu.Buffer<T>`: the kernel says how it uses the
  memory, and the host says where the memory lives.
- **The order of work.** Launches on one `Queue` run in order. `launch`
  enqueues and returns a future, and `.await` resolves when the GPU finishes.
  Submission happens on the first poll, so a launch that is never awaited
  never runs; the future is `@mustUse`, so forgetting `.await` is a warning.
  A dropped launch that was submitted waits in `drop`, as a scoped thread
  does.

### 5.2 Devices, buffers and queues

```vertex
let device = gpu.Device.default()?                 // or gpu.devices(), filtered by backend
println("{} ({:?})", device.name(), device.backend())  // "Tesla T4 (Cuda)", "Apple M1 (Metal)"
let x = device.upload(&host)?                      // gpu.Buffer<float32>
var y = device.zeros<float32>(n)?
saxpy.on(&device).launch(n, (2.0, &x, &mut y)).await?
let out: Vec<float32> = y.download().await?
```

- **`gpu.Device`.** It has `name()`, `backend()` (`Metal`, `Cuda`, `Hip`,
  `Vulkan`, `Cpu`), `memory()`, `limits()` (max group size, group memory,
  subgroup size) and `supports(gpu.Feature.Float64)`.
- **`gpu.Buffer<T>`.** It is owned, typed device memory, with `upload`,
  `download`, `copyFrom`, `slice(range)` and `len`. On unified memory (Apple,
  and NVIDIA's Grace and integrated parts) `asSlice()`/`asMutSlice()` map it
  with no copy. The runtime tracks the GPU work pending on each buffer, and
  `download`, `asSlice`, `asMutSlice` and `drop` wait for it. Host access
  can't race the GPU even if a launch future is leaked.
- **`gpu.Queue`.** Ordered work (CUDA's stream). `device.queue()` makes
  another, and `gpu.Event` orders work between queues and times it.
- **`gpu.Error`.** Its variants are `NoDevice`, `OutOfMemory`,
  `Unsupported(feature)`, `Panic { … }` (§4.6) and `Driver(code, message)`.
  `gpu.Result<T>` is the usual alias.

### 5.3 What std's `gpu` contains, and what it doesn't

It contains devices, memory, queues, events, launch, timing, the kernel
registry, the backends' loaders and the CPU fallback. It has no math library,
no tensors and no graphics: those are §8's packages. A kernel doesn't need a
math library for scalars: std's float methods work in kernels (`exp`, `ln`,
`powf`, `sin`, `tanh`, `cbrt`, `hypot`, ...). On a GPU, vsc turns their C
math calls into the GPU's own math (`vsc_codegen_obsidian::gpu_libm`). The
exceptions are `mulAdd`, `asin`, `acos`, `atan` and `atan2`, which the device
check rejects because obsidian has no scalar fused multiply-add or inverse
trigonometry yet. Its size goal is that of
`net`: a thin, stable wrapper over what drivers do.

---

## 6. How `vertex run` gets a kernel onto a GPU

### 6.1 The pipeline

```
vertex run .
  └─ vsc (host target, e.g. aarch64-macos)
       ├─ parse, resolve, type check, borrow check   (host and device together)
       ├─ MIR, monomorphize
       ├─ collect kernels: kernel funcs launched by host code, with their instances
       ├─ device check (4.2) and uniformity (4.4), per device target's capabilities
       ├─ host module   → obsidian → aarch64 code ─────────────┐
       └─ per device target, one obsidian module:              │
            air64     → .metallib        (Apple)               │ embedded as read-only
            nvptx64   → PTX text         (NVIDIA)              │ data, with each kernel's
            amdgpu    → code objects     (AMD, later)          │ reflection (param kinds,
            spirv     → SPIR-V           (Vulkan, later)       │ sizes, access)
            host CPU  → native code      (CPU fallback) ───────┤
                                                               └→ one executable
```

- **Host code.** `saxpy.launch(...)` lowers to a call into std's runtime with
  a static descriptor: the kernel's name, its per-backend blobs and its
  `KernelReflection` (obsidian already produces it). The arguments are packed
  by the reflection's layout.
- **Caching.** Device modules are built in parallel with the host module, and
  cached by content hash in the build directory. A host-only edit doesn't
  rebuild them; a kernel edit rebuilds only that device's module.
- **`vertex build`** produces the same single executable. There are no side
  files to ship.

### 6.2 What runs it, per platform

| Platform | API | Loaded at run time | Comes with | Toolkit or SDK needed? |
| --- | --- | --- | --- | --- |
| macOS, iOS | Metal | `Metal.framework`, through `objc_msgSend` | The OS | No: obsidian writes the `.metallib`, so no Xcode |
| Linux + NVIDIA | CUDA driver API | `libcuda.so.1` | The NVIDIA driver | **No CUDA toolkit**: the driver JIT-compiles PTX (`cuModuleLoadData`) |
| Windows + NVIDIA | CUDA driver API | `nvcuda.dll` | The NVIDIA driver | No |
| Linux + AMD | HIP / HSA | `libamdhip64.so` (or `libhsa-runtime64.so`) | ROCm (more than the driver) | The ROCm runtime; Vulkan is the alternative |
| Windows / Linux, AMD, Intel or other | Vulkan compute | `vulkan-1.dll` / `libvulkan.so.1` | The driver | No (needs obsidian's SPIR-V backend) |
| Android | Vulkan | `libvulkan.so` | The OS | No |
| Browser (wasm) | WebGPU | JS bindings | The browser | Later; needs a WGSL writer |
| Anywhere | CPU fallback | Nothing | Vertex | No |

- **`dlopen`, not linking.** Every GPU library is loaded with
  `dlopen`/`LoadLibrary` and never linked. A binary built with CUDA support
  starts fine on a machine without NVIDIA and uses another backend.
  `run_cuda.py` already drives `libcuda` this way through ctypes, and that is
  how obsidian's PTX ran on the T4.
- **Choosing a backend.**
  - On the first launch, the runtime tries Metal on Apple, then CUDA, HIP,
    Vulkan, and finally the CPU.
  - `VERTEX_GPU=cuda|metal|hip|vulkan|cpu` forces one, and `gpu.devices()`
    lists every device the backends found.
  - A kernel that one backend can't run (for example `float64` on Metal) runs
    on the next device that can, with a one-time warning. A build option
    makes that an error instead (§11, question 3).
- **Caching compiled code.** The NVIDIA driver caches its PTX compilation
  (`~/.nv/ComputeCache`), and Metal caches pipelines. The runtime keeps
  pipeline objects per device for the life of the process, and can use Metal
  binary archives later.

### 6.3 What gets built by default

| Host OS | Device targets built by default |
| --- | --- |
| macOS / iOS | `air64` (Metal) + CPU |
| Linux, Windows | `nvptx64` (baseline `sm_75`, plus later `sm_90a`/`sm_100a` modules for kernels that use their arch-specific features) + CPU; `amdgpu` and `spirv` once obsidian has them |
| Android | `spirv` + CPU |

- **Choosing explicitly.** `vertex build --gpu=metal,cuda,cpu`, or a `gpu`
  line in `vs.mod`.
- **PTX versions.** Plain PTX is forward compatible: `sm_75` PTX runs on every
  newer NVIDIA GPU through the driver's JIT. Arch-specific features (`wgmma`
  needs `sm_90a`, `tcgen05` needs `sm_100a`) are not, so kernels that use them
  get one extra module per such target. The runtime picks by the device's
  compute capability.
- **Obsidian picks the PTX version.** It declares the lowest PTX version the
  features need.
- **Why `sm_75`.** CUDA 13 dropped Maxwell, Pascal and Volta (`sm_50`–`sm_72`),
  and the R580 driver branch is the last to support them. Turing (`sm_75`,
  the T4) is also the cheapest cloud GPU.

### 6.4 Capabilities per target

From the capability table in `proposed_obsidian_gpu.md` §3.7, and what the
NVPTX backend actually does. Obsidian plans this as `Target::caps()` in its
verifier, but it isn't built yet; vsc can read the same data. A kernel is
checked against each device target it is built for:

| | `air64` | `nvptx64` | CPU fallback |
| --- | --- | --- | --- |
| `float64` | ✗ | ✓ | ✓ |
| `float16`, `bfloat16` | ✓ (`bfloat16` from MSL 3.1) | ✓ | ✓ (converted in software where the CPU lacks them) |
| Recursion | ✗ | ✓ (uses the `.local` stack) | ✓ |
| `dyn Trait`, function values | ✗ | ✓ (`.callprototype`) | ✓ |
| Atomics stronger than `Relaxed` | ✗ | ✓ | ✓ |
| 64-bit atomics | partial (min/max only, Apple8+) | ✓ | ✓ |
| Inline `asm` | ✗ | ✓ (PTX) | ✓ (host asm) |

A kernel that fails a check for one target is left out of that target's
module, and that backend runs it on the CPU or another device (§6.2). Each
such kernel gets a warning naming the target, the line and the reason, so
it's visible.

### 6.5 The CPU fallback

The same kernel compiles for the host CPU. The runtime runs each group as a
task on a thread pool. Within a group:

- **No barrier, no subgroup operation:** a plain loop over the group's
  threads, which obsidian can vectorize.
- **Barriers:** the kernel is split at each barrier into regions, and each
  region loops over the threads. This is POCL's "work-item loops". Values live
  across a barrier become per-thread arrays, and `group var` is an ordinary
  array.
- **Subgroup operations:** a subgroup size of 1 at first (a valid answer to
  `subgroupSize()`), and SIMD-width subgroups later.

The fallback makes "runs everywhere" true. It is also where debugging is easy:

- breakpoints and `println` work;
- `vertex test` runs GPU tests in CI without a GPU;
- `vertex run --gpu-check` runs kernels on the CPU with race detection
  (shadow memory per element) and the uniformity checks done again at run
  time.

---

## 7. What goes where

### 7.1 The layers

| Layer | What lives there | Why there |
| --- | --- | --- |
| **The language (vsc)** | `kernel func`, `group var`, `@groupSize`, `@cfg(gpu = …)`; `float16`, `bfloat16`, then `float8*`; SIMD vector types; the device check, uniformity analysis, host/device split, embedding and launch lowering | The type system has to know about it, or it can't be checked |
| **`core` → `gpu` (device side)** | `gpu.index`, `globalId`… (§3.2), `barrier`, `subgroup.*`, `Scope`, fences, `gpu.Plain`, `gpu.Float`, `Dim3`; backend intrinsics in `gpu/cuda`, `gpu/metal`, `gpu/hip`, `gpu/vulkan` behind `@cfg` | No allocation and no OS: usable inside kernels. Compiler intrinsics with no dependencies, like Rust's `core::arch` |
| **`std` → `gpu` (host side)** | `Device`, `Buffer`, `Queue`, `Event`, `Grid`, `launch`, `Error`; the Metal, CUDA, HIP and Vulkan loaders; the CPU fallback; the pipeline cache | What drivers implement. `vertex run` needs it for `kernel func` to work, and a language feature that only runs after installing a package is broken |
| **Official packages** (bare names, own repos) | §8 | User-space work: algorithms, formats and opinions that change faster than std should |
| **Community** (`@scope/name`) | Model zoos, game engines, domain libraries | Everything else |

**One `gpu` across `core` and `std`.** `import "gpu"` gives the device side in
a kernel and both sides in host code: the `core` half is re-exported, as std
re-exports `core` today. Users write `import "gpu"` and never name `core`'s
half.

### 7.2 The rule

Networking's rule, adapted: **if the driver does it, std wraps it. If user
space builds it, it's a package.** Two more tests:

1. **Does the language need it to run?** `kernel func` needs a runtime, so
   std has one. Tensors, matmul and graphics aren't needed to launch a kernel,
   so they don't go in std.
2. **Will its API still be right in five years?** Devices, buffers, queues
   and launches have been stable for fifteen years across CUDA, OpenCL,
   Metal and WebGPU. Tensor APIs, model formats and graphics engines change
   every year, so they stay packages. A package can move into std later, the
   way Go moved `slices` and `maps` in from `x/exp`.

### 7.3 Cases on the line

| Thing | Where | Reasoning |
| --- | --- | --- |
| Memory copy and fill on the device | std | The driver does it (`cuMemcpy`, blit encoders) |
| Device-side counter RNG (Philox) | Package (`random/gpu` or `tensor`) | Small and stable, but an algorithm with choices; std's `random` stays the OS entropy source |
| Matrix multiply | Package (`linalg`) | Tuned per vendor, and changes with every hardware generation |
| Texture and sampler handles in kernels | `core`'s `gpu` (types), and `render` (the API) | The kernel side needs language types once obsidian has a `handle` type. Creating textures and pipelines is graphics, a package |
| Multi-GPU peer copies, device lists | std | Driver features |
| Collectives (all-reduce) | Package (`collective`) | NCCL/RCCL bindings or our own; a distributed-systems design |
| Profiling timestamps | std (`gpu.Event`, `--gpu-profile`) | Driver queries; the trace format is a small extra |
| Full Metal API | `darwin/metal` | Already the binding repo; std carries a private minimum |
| Full CUDA driver, runtime and libraries (cuBLAS, cuDNN) | Package (`cuda`) | For people who want NVIDIA's libraries; std needs only about 15 driver calls |
| Vulkan, D3D12 | Packages (`vulkan`; `windows/d3d12`) | Bindings, as `darwin` and `windows` already are |

---

## 8. The package map, long term

Official modules, each its own repo, as `http`, `tls`, `url` and `window` are:

| Package | Contents | Depends on |
| --- | --- | --- |
| `tensor` | `Tensor<T>` and dynamic `Tensor` (shape, strides, `DType`, device), views, broadcasting, element-wise kernels, reductions, DLPack interop; a lazy graph with fusion (`tensor.compile`) later. **The shared vocabulary** for everything below | std `gpu` |
| `linalg` | GEMM, batched GEMM, attention, convolution. Portable kernels plus backend paths (`gpu/cuda` tensor cores, `gpu/metal` `simdgroup_matrix`/Metal 4 tensor ops, `gpu/hip` MFMA); `cuda` libraries as an optional backend | `tensor` |
| `autodiff` | Reverse-mode gradients over `tensor` graphs first; compiler-level differentiation of kernels later (§9) | `tensor` |
| `nn` | Layers, activations, normalization, optimizers, initialization, `safetensors` loading | `tensor`, `linalg`, `autodiff` |
| `llm` | Tokenizers (BPE, SentencePiece), GGUF and safetensors loaders, quantized matmul (`float8`, int4, `float4e2m1`), KV cache, paged attention, sampling, an OpenAI-compatible server over `http` | `nn`, `linalg`, `http` |
| `image` | Decoding and encoding (PNG, JPEG, WebP, AVIF), GPU resize and convert kernels | std `gpu` |
| `render` | The WebGPU-shaped graphics API (§3.8) over Metal, Vulkan and D3D12; `vertex func` / `fragment func` shaders in Vertex | `window`, std `gpu`, `darwin`/`windows`/`vulkan` |
| `scene`, `gltf`, `usd` | Meshes, materials, cameras, transforms; glTF 2.0 and OpenUSD loading | `render` |
| `collective` | All-reduce, all-gather and broadcast across devices and hosts | std `gpu`, `net` |
| `cuda`, `vulkan` | Full bindings, beside `darwin/metal` | — |

`tensor` is the one to get right first. If every package brings its own
array type (Rust's ndarray, nalgebra, candle and burn are the cautionary
tale), the ecosystem splits. One official `Tensor` that others extend, with
DLPack for the outside world, avoids that.

---

## 9. How far it can go

Ordered from nearest to furthest:

1. **GPU tests as ordinary tests.** `@test` functions launch kernels;
   `vertex test` runs them on every available backend and compares the
   results, with the CPU fallback as the reference.
2. **`--gpu-check` and `--gpu-profile`.**
   - Races, bounds and uniformity are checked on the CPU (§6.5).
   - Per-launch timings go to a Chrome trace JSON.
   - The kernel's obsidian IR, PTX and AIR can be dumped beside the binary.
3. **Hot reload of kernels.** Device modules are separate blobs, so
   `vertex run --watch` can rebuild one kernel and swap it into the running
   process.
4. **Tile programming.** NVIDIA's cuTile (CUDA 13.1+, with Tile IR as the
   "PTX of tiles"), Triton, Mojo's `LayoutTensor` and Apple's Metal 4 tensor
   ops all move kernels from threads to tiles: a block loads tiles, does
   tile matmul, and the compiler picks tensor cores and memory movement.
   Vertex should start this as a `tile` package over `gpu/cuda` and
   `gpu/metal`, then promote what proves itself into the language. A
   `tile` type with compile-time power-of-two shapes fits Vertex's const
   generics.
5. **Differentiable kernels.** `@differentiable kernel func` generates the
   adjoint kernel at compile time. Slang does this for shaders, and Enzyme for
   LLVM. With it, `nn` can train with custom kernels and no hand-written
   backward pass.
6. **A JIT in the runtime.** Obsidian is a dependency-free Rust library and
   compiles fast. std's `gpu` could embed it to specialize kernels at run time
   on shapes and constants, and to autotune group sizes, as Triton and JAX do.
   It costs binary size, so it would be opt-in (`gpu/jit`).
7. **Unified memory as the default** on Apple and on NVIDIA's Grace parts:
   `&mut Vec<T>` passed with no copy when the runtime can prove the
   allocation is GPU-visible.
8. **Neural engines.** The Apple Neural Engine (through Core ML) and NPUs on
   Windows and Android are not GPUs. They belong in `nn` backends, not in
   `gpu`.
9. **The browser.** wasm + WebGPU, once obsidian can write WGSL. The same
   `kernel func` would run in a web page.

---

## 10. Order of work

| Phase | Work | Done when |
| --- | --- | --- |
| 0. Foundations | `float16`/`bfloat16` types; SIMD vector types; `kernel func` (desugaring to `@kernel`); `core` `gpu` replacing hand-written `@intrinsic` declarations; an `nvptx64` target in `vsc_target`; the device check (4.2) | The existing Metal test passes with `kernel func`, and the same source builds to PTX |
| 1. Single source on Metal | The host/device split after MIR; embedded `.metallib` and reflection; std `gpu` with the Metal backend (a compute pipeline in std's private objc layer, or `darwin/metal` grown); slice copy-in and copy-out; `launchBlocking` | §4.1's program runs with `vertex run` on an M1 |
| 2. NVIDIA | The CUDA backend over `dlopen("libcuda.so.1")`/`nvcuda.dll`; the CI box: a T4 VM running `vertex test` (as `cloud.sh` does for obsidian) | The same program runs unchanged on the T4 |
| 3. The full model | `Buffer`, `Queue`, `Event`, async `launch`; `group var`, `@groupSize`; uniformity analysis; generic kernels; kernel errors as `Result`; `gpu.Plain` | §4.4 and §4.5 run on both GPUs, and a panic in a kernel returns `Err` |
| 4. The CPU fallback | Region splitting at barriers, the thread pool, `--gpu-check` | `vertex test` passes on a machine with no GPU |
| 5. Dropping down | `gpu/cuda` (`mma`, `cp.async`), `gpu/metal` (`simdgroup_matrix`); `@cfg(gpu = "cuda" | "metal" | …)` | A tensor-core GEMM beats the portable one on the T4 |
| 6. Packages | `tensor`, then `linalg`, then `nn` and `llm`; `render` (which needs graphics stages in obsidian) | A small LLM runs from GGUF on Metal and CUDA |
| 7. More backends | AMD (obsidian `amdgpu`), Vulkan (obsidian SPIR-V and a structurizer), WebGPU | — |

Phases 0–2 are the "it just works" promise, and should come before anything
in §9.

---

## 11. Open questions

Already answered in the text, unless review disagrees: `group var` over
`shared var` (§3.3), defined racy writes for `Plain` types (§4.3), panics
ending the thread and returning `Err` (§4.6), and `sm_75` as the NVIDIA floor
(§6.3).

| # | Question | Recommendation |
| --- | --- | --- |
| 1 | Launch syntax: `k.launch(grid, (args))`, Triton's `k[grid](args)`, or CUDA's `<<<…>>>`? | `k.launch(grid, (args))`: no new syntax, and the tuple is type-checked against the kernel. Revisit when Vertex gets variadic generics |
| 2 | Should slices passed to `launch` be zero-copy on unified memory? | Copy by default, which stays sound under `mem.forget`; `Buffer` is the zero-copy path. Revisit once the launch API is settled |
| 3 | `float64` in a kernel built for Metal | Leave the kernel out of the Metal module and run it elsewhere, with a warning. `@requires(float64)` or a `vs.mod` setting makes it a build error. Don't emulate `float64` |
| 4 | Do tensors go in std? | No: `tensor` is a package (§7.2). Reconsider once its API has been stable for a year |
| 5 | NVIDIA's libraries (cuBLAS, cuDNN) or pure Vertex? | Both. `linalg` defaults to Vertex kernels, so every backend works; vendor libraries are an optional backend through the `cuda` package |
| 6 | Does std carry its own objc layer for Metal, or depend on `darwin`? | Its own private minimum (about 20 selectors), so std has no dependencies; `darwin/metal` stays the complete public binding |
| 7 | How big may a binary get with every device module embedded? | Measure in phase 2. PTX is text and compresses well; compress device blobs if they matter |
| 8 | `gpu.index()` returns `uint`, but obsidian's indexes are 32-bit (`i32`) | Zero-extend at the boundary (nearly free). A launch with more than 2^32 threads on one axis is an error |
| 9 | Bitwise subgroup reductions (and/or/xor) | Add `gpu.reduce.and`/`or`/`xor` to obsidian's core first; every backend has them (§3.4) |

---

## 12. As built: phase 0, first slice

2026-12-13. Phase 0's "done when" holds: one `kernel func` source, using only
`import "gpu"`, builds to a `.metallib` and to PTX, and both run with the
same results on an M1 and on a T4. vsc pins obsidian 95d15ba (the NVPTX
work).

**Done:**

- **`kernel func`** (`vsc_parse`): `kernel` is a keyword only right before
  `func`, so `func kernel(kernel: uint32)` still works. The parser adds
  `@kernel`, so everything after parsing is unchanged. A receiver, or a
  `kernel func` inside `implement`/`trait`, is an error (UI test
  `tests/ui/parser/kernel-func.vs`). The grammar reference and usage guide
  document it.
- **`nvptx64-nvidia-cuda`** (`vsc_target`, `vsc_session`, codegen):
  `Arch::NvPtx64`, `BinaryFormat::Ptx`, written as `NAME.ptx`. The suffixes
  `-smNN` and `-ptxX.Y` pick the GPU and PTX version; the default is `sm_75`.
  `--emit asm` writes the same PTX.
- **`core`'s `gpu` and `gpu/subgroup`** (`library/core/src/gpu`): §3.2's
  names (`index`, `globalId`, `localId`, `groupId`, `groupSize`,
  `gridGroups`, `gridSize` as `Dim3`; `localIndex`, `laneId`, `subgroupId`,
  `subgroupSize`, `subgroups`, `barrier`) and §3.4's (`sum`, `min`, `max`,
  `inclusiveSum`, `exclusiveSum`, `shuffle*`, `broadcast`, `broadcastFirst`,
  `ballot`, `any`, `all`, `isFirst`, `barrier`). The subgroup operations take
  a sealed `Lane`: `int32`, `uint32`, `float32`, the types obsidian's AIR and
  PTX backends both accept. The reductions, scans, shuffles, votes and
  `is_first` are new vsc intrinsics.
- **A GPU target implies `@noStd`** (`vsc_expand`), so `vsc --target
  nvptx64-nvidia-cuda kernels.vs` works on a plain file. Before, the command
  line pulled in `std`, which doesn't build for a GPU (and panicked for
  `air64`).
- **`@cfg(gpu = "apple" | "nvidia")`**, from the target's vendor (§4.7).
- **Tests** (`vsc_codegen_obsidian/src/tests/gpu.rs`): four kernels (saxpy
  over slices, subgroup sums, prefix sum and butterfly shuffle, a
  `@cfg(gpu)` choice) built for both targets. On Metal they run, and the
  results are checked. For PTX: every entry is present, subgroup operations
  are `shfl.sync`, and `-sm80` sets `.target sm_80`. obsidian's
  `run_metal.swift` gained `val:i64` for slice lengths.

**On the T4** (vertex 3b60b7e's `vsc`, the test's four kernels as
`gpu_demo.ptx`, `sm_75`, PTX 6.3):

- `ptxas` 12.9 and 13.5 both assemble it with no warnings.
- Loaded with `cuModuleLoadData` (the driver compiles the PTX) and run with
  `run_cuda.py`, every check passes: saxpy (one block, and 1024 threads in 4
  blocks with n = 1000, so the tail is bounds-checked), `subgroup.sum` (64
  threads, and 256 in 4 blocks), `exclusiveSum`, `shuffleXor`, and
  `@cfg(gpu = "nvidia")`.
- An out-of-bounds index traps: `CUDA_ERROR_LAUNCH_FAILED`, and the CUDA
  context is lost. AIR turns the same trap into a quiet `ret`. §4.6 (a
  per-launch error record, `Err` from the launch) should replace both before
  the runtime ships.

## 13. As built: phase 0, second slice

2026-12-14. Half floats and the device check. Checked on this Mac (CPU and
Metal); the T4 wasn't started for this slice, so the half-float PTX is built
and inspected but not yet run.

**Done:**

- **The device check (§4.2)** (`vsc_monomorphize/src/device_check.rs`),
  before codegen: it follows every call from each `kernel func`, and each
  error names the path, `` `k` → `scaled` → `half` ``. Metal rejects
  `float64`, recursion, `dyn` and `func`-value calls, and inline `asm`;
  every GPU rejects C functions and thread-locals. Per-target caps come from
  the target, so NVIDIA accepts what it has (`float64`, recursion, indirect
  calls).
- **`float16` and `bfloat16`** as primitive types, on every target (§3.5):
  - **vsc:** the types, the literal suffixes `f16`/`bf16`, layout, kernel
    arguments, constants, every `as` cast (`float16 ↔ bfloat16` through
    `float32`, which holds both, since Metal can't convert between them
    directly), and `%` (through `fmodf`, exact). The metadata codec and the
    parser's type-name list know them.
  - **Const eval:** a half value that rounds once after each operation
    (exact: `f64` has more than twice the bits) and keeps NaN payloads the
    way hardware conversions do. A test compares 19 operations at compile
    time and run time over 18,275 operand pairs, bit for bit, and the
    run-time results against an exact (rational) reference.
  - **`core`:** `Clone`, `Default`, `Display`/`Debug`/`LowerExp`/`UpperExp`
    (the shortest digits that read back, as Rust's `f16`: `0.1f16` prints
    `0.1`; all 65,536 patterns of each format match an exact reference),
    lossless `From` into `float32`/`float64` and from `bool`/`int8`/`uint8`,
    and `num/half_impl.vs`: constants (`MAX`, `EPSILON`, …) and bit-level
    methods (`toBits`, `isNan`, `classify`, `abs`, `copysign`, `min`, `max`,
    `clamp`, `totalCmp`, …). Math (`sqrt`, `sin`, …) is left for later:
    convert to `float32`.
  - **`subgroup.Lane`** adds `float16` and `bfloat16`.
  - **obsidian:** a new `opt::soft_half` pass does half math in software on
    CPU targets (widen to `f32`, compute, round to nearest-even), and the
    verifier accepts halves on CPUs. Its `f32 → f16` now keeps NaN payloads,
    as F16C and AArch64 `fcvt` do. A JIT test checks every bit pattern of
    both formats.
- **Float → int casts no longer go through `float64`.** They clamp in
  `float32` unless the source is `float64`, so `x as int32` in a kernel
  builds for Metal (before, it failed: "Apple GPUs have no f64").
- **Tests:** `half_floats_and_casts_run_on_the_gpu` runs `float16` math,
  `float16`/`bfloat16` subgroup sums and saturating casts on Metal and
  checks the results; for PTX it checks that `float16` is native (`.f16`),
  that nothing uses `f64`, and that `-sm80` converts with `cvt.rn.bf16.f32`
  (`sm_75` has no `bf16` instructions, so obsidian rounds with integer
  code there). The UI test `tests/ui/core/half-floats.vs` covers printing,
  constants, `%`, casts and the methods in the interpreter, and its output
  matches the compiled program's.

**Not done yet in phase 0:** see §14, which did the SIMD vectors.

- **On the T4:** run the half-float kernels (done; see §14).
- **Known limits:** a `float16`/`bfloat16` literal is parsed to `f64` and
  then rounded, which can round twice for a literal with many digits that
  lands exactly on a halfway point; `i128 → float16` goes through `f64`
  the same way.
- `@groupSize`, `group var`, and the uniformity analysis are phase 3, as
  planned.

## 14. As built: phase 0, third slice

SIMD vectors (§3.5). Checked on this Mac (CPU and Metal) and on the T4.

**The plan, and why:** correct on every target first, fast where obsidian
has the shape. §13 was wrong that `@repr(simd)` was already lowered to
obsidian vectors: it was only a flag. A vector now stays in memory, laid
out as its array with the vector's size and alignment, and its operations
are intrinsics with a Vertex body as the fallback. That sidesteps the CPU
question from §13 (`v64`/`v32` and half-float lanes): no shape ever needs a
register type a backend lacks.

**Done:**

- **`core/simd`:** `Simd<T, const N: uint>` over `[T; N]`, for the sealed
  `SimdElement` (every integer, `float16`, `bfloat16`, `float32`,
  `float64`). `splat`, `fromArray`, `toArray`, `asArray`, `v[i]`, `LEN`;
  `+ - * / %`, unary `-`, `& | ^ !` and the compound assignments, lane by
  lane; `min`, `max`, `clamp`; `reduceSum`, `reduceProduct`, `reduceMin`,
  `reduceMax`; `Copy`, `Clone`, `Default`, `PartialEq`, `Debug` (prints the
  lanes). Integer lanes wrap, as Rust's do; integer `/` and `%` run the
  Vertex body, so a zero lane panics as a scalar would. Float `min`/`max`
  are IEEE `minNum`/`maxNum` (a NaN lane takes the other side).
- **The names:** 60 aliases in the `core` and `std` preludes, `float32x4`
  for `Simd<float32, 4>` and so on (2 to 64 lanes, and `x3` for 16- and
  32-bit lanes). The parser treats a `<number type>x<lanes>` name as a type
  in an expression's generic arguments, so `sizeOf<float32x3>()` parses.
- **Layout** (`vsc_ty_utils`): lanes rounded up to a power of two, aligned
  to the size, so `float32x3` is 16 bytes, aligned 16, as in Metal and WGSL.
  Up to 64 lanes.
- **Codegen** (`vsc_codegen_obsidian/src/simd.rs`): `+ - *` on a 16-byte
  vector whose shape every obsidian backend has (`f32x4`, `i32x4`, `i16x8`,
  `f64x2`, and `i64x2`/`i8x16` for `+ -`) are a `v128` load, one `v128`
  operation and a store; everything else is unrolled lane by lane with the
  scalar operations, so half lanes go through `soft_half` on CPUs like any
  other half math. In PTX a `float32x4` load is one `ld.global.v4.b32`.
- **Const eval:** the same intrinsics, lane by lane on the struct's array,
  and `{:?}` prints the lanes.
- **Tests:** the UI test `tests/ui/core/simd.vs` covers layout, every
  operator on every element type (wrapping at each integer width, NaN
  lanes, `-int32.MIN`), the reductions, indexing, compound assignment and a
  `const`; the interpreter, an optimized build and a debug build print the
  same thing. `simd_vectors_run_on_the_gpu` runs `float32x4`, `float16x8`,
  `uint32x4` and `float32x3` kernels on Metal and checks the values, and
  checks that the PTX build uses `v128` operations and a vector load.

**On the T4** (vertex e9b46d6's `vsc`, `sm_75`, PTX 6.3; the half-float
kernels from §13 and the vector kernels from this slice):

- `ptxas` 13 assembles both modules for `sm_75`.
- Loaded with `cuModuleLoadData` and run with `run_cuda.py`, every value
  matches Metal's: `float16` math and `float16`/`bfloat16` subgroup sums
  (`halves`, 64 threads), the saturating casts (`toInts`: `-2501` direct,
  `-2502` through `float16`, infinity saturating to `int32.MAX`),
  `float32x4` multiply-add and `reduceSum` (`axpy4`), and `float16x8`,
  `uint32x4` and `float32x3` lanes (`mixed`; the `float32x3` buffer has a
  16-byte stride). The `-sm80` `bfloat16` conversions can't run on a T4.

**Not done yet in phase 0:**

- **SIMD:** masks and lane-wise comparisons (`simdEq`, `select`),
  swizzles and shuffles, `float32x4` loads straight from a `&[float32]`,
  lane-wise math (`sqrt`, `abs`, `fma`), and casts between vector types.
  More native shapes as obsidian gets them (`v128` `fma`, `min`/`max`,
  bit ops; `v64` on CPUs).
- **Known limits** from §13 stand.
- `@groupSize`, `group var`, and the uniformity analysis are phase 3, as
  planned.

## 15. As built: phase 1, single source on Metal

Phase 1's "done when" holds: §4.1's program, unchanged, runs with `vertex
run .` on an Apple M1 (macOS 26) and prints `4`, after a launch of a
million threads.

**How it fits together:**

- **The split after MIR (§6.1)** (`vsc_codegen_obsidian/src/device.rs`). A
  program built for a CPU leaves its kernels out of the host module: they
  are never roots, and a kernel named in host code isn't collected there.
  Codegen then lowers the same MIR a second time, from the crate's kernels,
  into an `air64` module (`CodegenCx::new_for_target`), runs the device
  check against Metal's capabilities, and compiles a `.metallib`. The
  host's layouts and Rust ABI serve both: on AArch64 and x86-64 the Rust
  ABI has no arch-specific rules, and the GPU targets lay out everything a
  kernel may use the same way.
- **Panics on the device.** Device code stops at `core`'s panic entry points
  (`TyCtxt::is_panic_entry`: the panic lang items and `core/panicking`):
  the collector doesn't follow them, codegen makes the call a trap, and the
  device check skips them. A host program has std's panic handler in the
  crate, and its formatting would otherwise reach the GPU. A GPU-target
  build now does the same, which fixed a bug from phase 0: a kernel calling
  `unwrap` failed to load on Metal ("Failed to materializeAll") without
  `-O`, because the panic's formatting code was compiled in, and the
  `@trackCaller` location passed to `unwrap` is a constant holding a
  pointer, which Metal can't link. Locations are now null on a GPU.
- **`gpu.Kernel` (`core/gpu/launch.vs`).** A trait the compiler implements
  for each `kernel func` item and nothing else (lang item `gpuKernel`), with
  `type Args` the kernel's parameters as a tuple. So
  `saxpy.launchBlocking(n, (2.0, &x, &mut y))` is an ordinary method call,
  the tuple is checked against the parameters with the usual coercions
  (`&Vec<float32>` to `&[float32]`), and a wrong tuple's error names the
  parameter types. Its default `launchBlocking` builds a `KernelInfo` from
  three intrinsics: `gpu_kernel_name<K>` (the entry point),
  `gpu_kernel_params<K>` (for each parameter: how it's passed, its offset
  in the host's argument tuple, its size) and `gpu_kernel_module_metal`
  (the embedded `.metallib`). It then calls std through
  `__vertex_gpu_launch`, the way `core` reaches the panic handler.
- **The runtime (`std/rt/gpu`).** It loads `libobjc` and `Metal.framework`
  with `dlopen` on the first launch and sends about twenty messages through
  `objc_msgSend`, cast to each one's signature (§11, question 6: std's own
  minimum, no dependency on `darwin`). It keeps the device, queue, library
  and each kernel's pipeline for the life of the process. A launch copies
  each slice and `&T` into a shared buffer, passes values with `setBytes`
  (a slice takes two argument slots: its buffer, then its length), runs
  `dispatchThreads` in groups of up to 256, waits, checks the command
  buffer's status, and copies `&mut` parameters back.
- **Errors:** `gpu.Error` is `NoDevice`, `Unsupported(why)`,
  `Driver(step)` or `Failed`, and `gpu.Result<T>` its alias, so
  `func main() -> gpu.Result<()>` works with `?`. Calling a kernel from
  host code is a compile error that says to launch it.

**Tests:**

- `tests/gpu/launch.vs` (at first `tests/link-macos/gpu-launch.vs`; built
  and run by the CLI tests): §4.1 with a million threads; a struct parameter by value and 1,000
  threads (a partial last group); a second launch using the cached
  pipeline; `&T` and `&mut T`; a kernel calling `unwrap`; empty slices with
  zero and four threads; `float32x4` and `float16` buffers. Output checked.
- `kernels_in_host_programs_are_checked` (CLI): calling a kernel from host
  code, a `float64` kernel in a Mac program, and a launch with the wrong
  arguments are compile errors, with the expected messages.
- `./x test` passes.

**Not done yet, or different from the design:**

- **One device module per crate, with every non-generic kernel**, not only
  the launched ones. Generic kernels (instantiated from launch sites) are
  phase 3. So a kernel Metal can't run (`float64`) is an error in a Mac
  build even if it is never launched, not §11 question 3's "leave it out
  with a warning".
- **`@cfg(gpu = …)`** is evaluated once, for the host, so kernels in a host
  program can't pick vendor code yet.
- **Only a 1D `uint` thread count.** No `Grid`, no `on(&device)`, no
  `Buffer`, no async `launch`: phase 3.
- **A failed bounds check on Metal is a quiet return** (as §12 found), so a
  launch still returns `Ok`. `Failed` only reports a command buffer error.
  §4.6's per-launch error record is still needed.
- **Driver messages** are the step that failed, not Metal's `NSError` text.
- **No caching of device modules** by content hash (§6.1): the `.metallib`
  is rebuilt with the program. It is small (3.4 KB for `saxpy`).
- Launches from several threads take turns (one lock around the runtime).
- `-Z run-mir` (the interpreter) can't launch kernels.

## 16. As built: phase 2, NVIDIA

Phase 2's "done when" holds. §4.1's program, unchanged (the same folder
used on the M1), runs with `vertex run .` on the T4 and prints `4`. The
T4 is Ubuntu 24.04 with only the NVIDIA driver installed, no CUDA toolkit.
`tests/gpu/launch.vs` prints the same on the T4 as on the M1, at `-O0`
with 4 codegen units and at `-O`.

**How it fits together:**

- **PTX beside the program.** On a Linux host, `device.rs` builds the
  crate's kernels for `nvptx64` (`sm_75`, PTX 6.3; the driver JIT-compiles
  it for newer GPUs) after the device check for `nvptx64`. It embeds the
  result NUL-terminated (`gpu_kernel_module_cuda`, `KernelInfo.cuda`).
- **One copy of each module.** Each device module is one weak, hidden,
  read-only symbol, `__vertex_gpu_module_metal` or
  `__vertex_gpu_module_cuda`, defined in every codegen unit that names it,
  and the linker keeps one. Phase 1 gave each `launchBlocking` instance its
  own copy. That made the runtime, which knows a module by its address,
  reload the module whenever a different kernel launched.
- **The runtime (`std/rt/gpu/cuda.vs`).** It loads `libcuda.so.1` with
  `dlopen` and uses 14 driver calls: `cuInit`, `cuDeviceGet`,
  `cuDevicePrimaryCtxRetain`, `cuCtxSetCurrent` (on each launch, since
  launches may come from any thread), `cuModuleLoadData`,
  `cuModuleGetFunction`, `cuFuncGetAttribute`, `cuMemAlloc`/`Free`,
  `cuMemcpyHtoD`/`DtoH`, `cuLaunchKernel` and `cuCtxSynchronize`. Blocks
  are up to 256 threads. Each parameter is passed as a pointer to its value:
  - scalars point into the argument tuple;
  - buffers and slices point to a device address;
  - a slice's length comes next.
- **Structs the Rust ABI passes by reference** are a new parameter kind,
  `Indirect` (6). The kernel takes a pointer to a read-only copy of them:
  `setBytes` on Metal (as before), device memory on CUDA.
- **A failed kernel returns `Err(Failed)` on CUDA**, unlike Metal (§15):
  - an out-of-bounds index traps, `cuCtxSynchronize` reports it, and the
    launch returns the error;
  - CUDA's kernel errors are "sticky", so the process can't use the GPU
    again. Resetting the primary context doesn't clear it (tried on the
    T4).
  - Later launches return
    `Driver("an earlier kernel failed, and CUDA can't use the GPU again in this process")`.
- **Linux backend choice** is CUDA or `NoDevice`. Windows (`nvcuda.dll`)
  has no backend yet and returns `NoDevice`.

**Fixed along the way:**

- **Obsidian's PTX backend:** device functions could return only one value,
  so any kernel calling a function that returns a pair (`Option<int32>`,
  a slice) failed to build, at every optimization level. Several results now
  come back in one byte-array `.param`, as LLVM returns a struct. Each value
  sits at its `.param` size's alignment (`ret_layout`), for direct, indirect
  and tail calls. The lowering test checks the layouts, and
  `gpu_two_results` runs on the T4.

**Tests and the T4 run** (vertex with these changes, obsidian with the
two-result fix, built from source on the VM):

- Obsidian's NVPTX tests pass with ptxas 12.9 and 13.5, with ptxas and the
  GPU required (30 tests).
- New CLI test `gpu_programs`: it builds and runs `tests/gpu` on the
  machine's GPU. Without a GPU it skips, unless `VERTEX_REQUIRE_GPU` is set.
- `kernels_in_host_programs_are_checked` now also runs on Linux; its
  `float64` case is macOS-only.
- Both pass on the T4 with `VERTEX_REQUIRE_GPU=1`, and so does the whole
  `./x test` (every suite) on the T4 and on the M1.
- `-Z dump-device-modules` writes the device modules (obsidian IR, and
  the `.metallib` or PTX) to the current folder.

**Binary size (§11 question 7):**

| Program | `.metallib` | PTX (gzipped) |
| --- | --- | --- |
| `saxpy` | 3.1 KB | 1.3 KB (0.5 KB) |
| `tests/gpu/launch.vs`, five kernels | 17 KB | 13 KB (2.5 KB) |

That's small next to a 150–210 KB executable, so modules aren't
compressed for now.

**Not done yet:**

- **Windows** (`nvcuda.dll`) and choosing among several backends
  (`VERTEX_GPU`, `gpu.devices()`). Both wait for a second backend on one OS.
- **`sm_90a`/`sm_100a` modules** for arch-specific features (phase 5).
- **The T4 as a CI box.** It runs `./x test` by hand, after the sources are
  synced and vsc is built there. Nothing runs it automatically yet.

## 17. As built: phase 3, the full model

Phase 3's "done when" holds on both the Apple M1 (Metal) and the NVIDIA T4
(CUDA). §4.4's `groupSums` kernel, §4.5's generic `scale<T: gpu.Float>`,
§4.6's kernel panics as `Err(gpu.Error.Panic { … })`, and §5's `Device`,
`Buffer`, `Queue`, `Event`, `Grid`, and async `launch` all build and pass on
both GPUs. The full `./x test` passes on both machines with
`VERTEX_REQUIRE_GPU=1`.

**Done:**

- **Generic kernels and `gpu.Float` (§4.5).**
  - `library/core/src/gpu/float.vs`: `gpu.Float` (`fromFloat32`,
    `toFloat32`, arithmetic and comparison traits), implemented for
    `float16`, `bfloat16`, `float32` and `float64`.
  - `vsc_codegen_obsidian/src/device.rs` discovers monomorphized generic
    kernel instances from host CGU items whose generic arguments name a
    `GPU_KERNEL` `FnDef`, mangles each instance with its type args and an
    8-hex hash (`scale__float16__h…`), and runs `device_check` per instance.
  - `tests/gpu/generic.vs` runs `scale<float16>`, `scale<bfloat16>`,
    `scale<float32>` and `mix<float16, float32>`.
- **`group var` and `@groupSize(N)` (§4.4).**
  - `group var name: T` parses as an uninitialized `&mut T` local and lowers
    to `gpuGroupZero(gpuGroupAlloc())` (`library/core/src/gpu/group.vs`).
    Each declaration in each kernel instance gets its own `space(group)`
    global, zero-filled across the group and synchronized with a barrier on
    entry.
  - `@groupSize(N)` (power of two up to 1024) sets the kernel's
    `max_threads` and passes through `KernelInfo.groupSize` to both
    backends.
  - `core/ptr` pointer arithmetic (`add`, `sub`, `offset`) now lowers via
    `ptr_add_bytes` (`ptr.add`) instead of round-tripping through `uint`,
    preserving Metal address spaces on group pointers.
  - Obsidian AIR gained 64-bit `mul.ovf` and `mul.wide` lowering so debug
    (`-O0`) overflow-checked `uint` math runs on Metal.
  - `tests/gpu/group.vs` runs §4.4's `groupSums` and a two-`group var`
    reversal kernel twice to verify zero-initialization across launches.
- **Kernel errors as `Result` (§4.6).**
  - Obsidian gained `TrapReason::ThreadExit`, which lowers to `exit;` (no
    `trap;`) on NVPTX and `ret` on AIR so a failing thread exits cleanly
    without poisoning CUDA's context or letting LLVM treat the panic block
    as UB.
  - In host+device builds (`device.rs`), every device function takes a
    trailing device-memory pointer to a 20-byte per-launch error record
    `[claimed, site, thread_x, thread_y, thread_z]`. Bounds checks, integer
    division/remainder by zero, overflow, `Option.unwrap()`, `panic(...)`,
    and `assert(...)` claim slot 0 with an atomic exchange, write the
    1-based panic site ID and `globalId()`, and execute `trap thread_exit`.
    Small helpers are inlined into kernels on `air64` so helper panics exit
    the kernel even at `-O0`.
  - The host binary embeds the packed `(location, message)` table in a
    weak hidden symbol (`__vertex_gpu_panics`); both Metal and CUDA decode
    it into `Err(gpu.Error.Panic { kernel, location, thread, message })`,
    skipping `&mut` slice copy-back and leaving the GPU usable for
    subsequent launches.
  - `tests/gpu/panic.vs` verifies all five panic kinds, no copy-back on
    failure, and normal launches succeeding afterward on both GPUs.
- **Barrier and subgroup uniformity analysis (§4.4).**
  - `vsc_monomorphize/src/uniformity.rs` computes post-dominators on MIR
    CFGs and runs an interprocedural fixpoint over
    `GroupUniform < SubgroupUniform < NonUniform`.
  - Rejects `gpu.barrier()` under non-group-uniform control flow (thread-ID
    branches, early returns, memory-dependent branches, subgroup-only
    branches, tainted locals, or via helpers) and `subgroup.*` ops under
    non-subgroup-uniform control flow, while accepting reconverged branches,
    uniform loops (`for k in 0..n`), and subgroup-uniform subgroup ops.
- **`gpu.Plain` (§4.3, §4.4).**
  - `library/core/src/gpu/plain.vs` (`@lang("gpuPlain")`, supertrait `Copy`;
    `gpu.Float` implies `Plain`) with built-in structural selection in
    `vsc_trait_selection` for integers, floats, SIMD vectors, tuples,
    arrays, and `Copy` structs of them (excluding `bool`, `char`, enums,
    references, pointers, `NonZero*`, `Class`, `UnsafeCell`, and heap
    types).
  - Enforced on `group var`, `&mut` kernel buffer parameters, and
    `gpu.Buffer<T>`.
- **Host API: `Device`, `Buffer`, `Queue`, `Event`, `Grid`, async `launch`
  (§5).**
  - `core/gpu/grid.vs`: `Grid`, `IntoDim3`, `IntoGrid` (`uint`, `(w, h)`,
    `(w, h, d)`, `Dim3`, `Grid.groups(count, size)`).
  - `core/gpu/launch.vs`: `PackedArg`, `KernelArg<P>`, `LaunchArgs<Ps>`
    (0..=8 parameters), `LaunchTarget`, `k.on(&device)` / `k.on(&queue)`,
    and `@mustUse` `Launch` future (submits on first poll, waits in `drop`
    if cancelled).
  - `std/gpu/` (merged with `core/gpu` under `import "gpu"`): `Backend`,
    `Feature`, `Limits`, `Device`, `gpu.devices()`, `Queue`, `Event`
    (cross-queue `record`/`wait` and `elapsedSince`), `Buffer<T: Plain>`,
    `BufferSlice`/`BufferSliceMut`, async `Download<T>`, and unified-memory
    `asSlice()`/`asMutSlice()`.
  - `std/rt/gpu/`: Metal and CUDA backends for devices, queues/streams,
    events, zero-copy `Buffer` arguments, 1D/2D/3D grids, background
    completion waiter waking async `Waker`s, and per-buffer pending-launch
    tracking (sound even under `mem.forget`).
  - `tests/gpu/device_async.vs` tests the complete §5 API on both GPUs.

**Known gaps / left for later:**

- A `float64` error on a generic kernel instance built for Metal still
  spans the kernel definition rather than the host launch site.
- Dynamic `group &mut [T]` kernel parameters (runtime-sized group memory)
  and `LaunchArgs` beyond 8 parameters aren't added yet.
- `device.upload` / `download` on discrete GPUs currently copy
  synchronously when polled; async DMA transfer queues can be added later.
- `Device` uses the default GPU on Metal (`MTLCreateSystemDefaultDevice`);
  multi-GPU Metal enumeration (`MTLCopyAllDevices`) waits for multi-GPU
  testing.

---

## 18. As built: phase 4, the CPU fallback

2026-12-14. Phase 4's "done when" holds: every GPU program and `vertex test`
with GPU kernels runs and passes on the CPU fallback without a GPU, and
`vertex run --gpu-check` / `vertex test --gpu-check` catch device-buffer and
`group var` data races with zero false positives across the test suite.
Verified with full `VERTEX_REQUIRE_GPU=1 ./x test` on both an Apple M1
(Metal + CPU fallback + `--gpu-check`, all 6 `tests/gpu/*.vs`, tidy, 121 UI
tests, 73 coretests) and an NVIDIA T4 Linux x86_64 VM (CUDA + CPU fallback +
`--gpu-check`, all 6 `tests/gpu/*.vs`, tidy, 121 UI tests, 73 coretests).

**Done:**

- **Host CPU kernel codegen (`vsc_codegen_obsidian/src/cpu_kernel.rs`).**
  - Every host binary containing `kernel func`s also builds a host-target
    `*.gpu_cpu` obsidian module linked into the same executable, exporting
    `__vertex_gpu_cpu_<sym>(frame: *mut u8, args: *const *const u8, resume_bb: i32) -> i32`
    with non-kernel helpers emitted at internal linkage so they never
    collide with host CGUs.
  - `KernelInfo` (`library/core/src/gpu/launch.vs`) carries `cpuEntry`,
    `cpuFrameSize`, and `cpuGroupBytes` via three new intrinsics
    (`gpu_kernel_cpu_entry`, `gpu_kernel_cpu_frame_size`,
    `gpu_kernel_cpu_group_bytes`).
  - **Fast path (`cpuFrameSize == 0`):** kernels without `gpu.barrier()` or
    `gpu/subgroup` operations run in a direct per-thread loop.
  - **Region splitting / work-item loops (`cpuFrameSize > 0`):** kernels with
    barriers or subgroup collectives place all MIR locals at aligned offsets
    inside a per-thread frame (`frames[t * frameSize..]`, preserving local
    pointers across yields), dispatch on `resume_bb` at entry, and yield at
    every `gpu.barrier()` and `gpu/subgroup` call returning the next basic
    block index (`-1` on return).
  - `group var` allocations lower to `__vertex_gpu_cpu_group_mem(offset)`
    backed by per-workgroup zeroed memory; `LangItem::GpuGroupZero` is a
    pass-through on CPU; GPU queries lower to `__vertex_gpu_cpu_query(id)`;
    `gpu_is_first` lowers to `lane_id == 0`; panics share the same packed
    `__vertex_gpu_panics` site table and call `__vertex_gpu_cpu_panic(site)`.
- **CPU runtime, thread pool, and multi-backend routing
  (`library/std/src/rt/gpu/{cpu.vs,gpu.vs}`).**
  - Persistent worker thread pool (`CPU_POOL`, 2–8 workers based on
    `availableParallelism()`) runs workgroups in parallel with the calling
    thread helping drain work.
  - 32-lane subgroup collective evaluator (`CPU_SUBGROUP_SIZE = 32`,
    matching Apple M1 and NVIDIA T4 and keeping `groupSums`'s
    `partial: [float32; 64]` valid at `@groupSize(256)`) implements all 15
    `gpu/subgroup` ops (`sum`, `min`, `max`, `inclusiveSum`, `exclusiveSum`,
    `shuffle`, `shuffleXor`, `shuffleUp`, `shuffleDown`, `broadcast`,
    `broadcastFirst`, `ballot`, `any`, `all`, `barrier`) across `int32`,
    `uint32`, `float32`, `float16`, `bfloat16`, and `bool`. Mixed
    subgroup-only branches followed by a workgroup `gpu.barrier()` hold
    waiting threads at the workgroup barrier while active subgroups resolve.
  - Kernel panics unwind only the failing GPU thread via `_setjmp`/`_longjmp`
    (POSIX) without aborting the host process, claim the shared 20-byte
    error record atomically, skip `&mut` staging copy-back, and return the
    same `Err(gpu.Error.Panic { ... })` as Metal and CUDA.
  - Multi-backend routing in `gpu.vs`:
    - `VERTEX_GPU=cpu|metal|cuda|hip|vulkan` forces a backend.
    - When unset, `Device.default()` and default launches pick the hardware
      GPU (Metal on macOS/iOS, CUDA on Linux) and automatically fall back to
      `Backend.Cpu` when no hardware GPU is present (or when a kernel has no
      hardware blob).
    - `gpu.devices()` includes `Backend.Cpu` alongside hardware devices;
      CPU buffers, queues, events (`Instant`-based `elapsedSince`), and
      unified-memory `asSlice()`/`asMutSlice()` all work via tagged handles.
- **`--gpu-check` (`-Z gpu-check`, `vertex run --gpu-check`,
  `vertex test --gpu-check`, `vertex build --gpu-check`).**
  - Under `-Z gpu-check`, `cpu_kernel.rs` instruments every dereferenced
    load and store (device buffers and `group var`s) with
    `__vertex_gpu_check_read` / `__vertex_gpu_check_write`.
  - `cpu.vs` maintains per-byte shadow memory (lock-free per-workgroup for
    `group var`, mutex-guarded per-region for device buffers, tracking
    writer/reader thread, workgroup, and barrier epoch) catching RAW, WAR,
    and WAW data races both within a workgroup without `gpu.barrier()` and
    across workgroups, plus runtime barrier and subgroup uniformity checks.
  - `vertex` CLI builds `--gpu-check` artifacts in separate
    `target/{debug,release}-gpu-check` directories and runs binaries with
    `VERTEX_GPU=cpu` and `VERTEX_GPU_CHECK=1`.
- **Tests.**
  - `tests/gpu/cpu_fallback.vs` exercises all 14 value-producing subgroup
    collectives, mixed subgroup-branch + workgroup barrier control flow,
    16-workgroup parallel reduction, and explicit `Backend.Cpu` `Buffer` /
    `Queue` / `Event` / async `launch` execution.
  - `src/tools/vertex/tests/cli.rs`: `gpu_programs` (forces hardware GPU
    when `VERTEX_REQUIRE_GPU=1`), `gpu_programs_on_cpu_fallback` (runs all
    6 `tests/gpu/*.vs` with `VERTEX_GPU=cpu`), and `gpu_check_cli_and_tests`
    (runs all 6 `tests/gpu/*.vs` under `-Z gpu-check`, verifies
    `vertex run --gpu-check` catches device-buffer and `group var` races
    while accepting synchronized kernels, and runs `vertex test` and
    `vertex test --gpu-check` on a GPU module).

**Known gaps / left for later:**

- On Windows, `cpuSetjmp`/`cpuLongjmp` are currently stubs (`_setjmp` on
  MSVC x86_64 takes a hidden frame pointer argument via `_setjmpex`); full
  Windows kernel-panic recovery on CPU fallback can use SEH or `_setjmpex`
  when Windows GPU testing is added.
- Shadow-memory race checking currently instruments loads/stores inside the
  kernel body itself (helpers reached by kernels are not yet instrumented)
  and caps per-buffer shadow allocation at 32 MiB.
- Async `launch` on CPU executes synchronously on first `poll` rather than
  offloading to a separate host thread; `Launch` semantics (lazy start on
  first poll, `Result` on completion) are preserved.

---

## 19. As built: phase 5, dropping down

2026-12-14. Phase 5's "done when" holds on both the NVIDIA T4 (CUDA tensor
cores) and the Apple M1 (Metal `simdgroup_matrix_8x8`). One single-source
Vertex program (`tests/gpu/gemm.vs`) dispatches via `@cfg(gpu = ...)` across
CUDA tensor cores, Metal `simdgroup_matrix`, and the CPU fallback, matching
the portable GEMM bit-for-bit (`maxDiff = 0`) while beating it by 3.76–5.88×
on the T4 and 6.85–7.64× on the M1. Full `VERTEX_REQUIRE_GPU=1 ./x test`
passes on both machines (all 7 `tests/gpu/*.vs` on hardware GPU, CPU
fallback, and `--gpu-check`, tidy, 121 UI tests, 73 coretests, plus 117
obsidian unit/integration tests including live Metal and T4 CUDA checks).

**Done:**

- **Obsidian backend matrix & async-copy intrinsics (`obsidian` `bf635b3`).**
  - `nvptx.*` target intrinsics (`crates/ir/src/intrinsics/nvptx.rs`, IDs
    `256..=270`): `mma.m16n8k8.f32.f16`, `mma.m16n8k8.f16.f16`,
    `mma.m16n8k16.f32.f16`, `ldmatrix.x1`/`x2`/`x4` (with `trans` variants),
    `cp.async.ca.16`, `cp.async.cg.16`, `cp.async.commit`,
    `cp.async.wait_all`, `cp.async.wait0`, and `cp.async.wait1`.
  - NVPTX lowering (`crates/codegen/nvptx`): new PTX feature gates
    (`Feature::Mma` → PTX 6.5, `Feature::MmaSm80` / `Feature::CpAsync` →
    PTX 7.0), SM checks (`sm_75` / `sm_80`), vector-register formatting
    (`Rc::V2`/`Rc::V4` → `{%r0, %r1}` / `{%r0, %r1, %r2, %r3}`), automatic
    generic-to-shared/global address-space conversion for `ldmatrix` and
    `cp.async`, and PTX version bumping for inline `asm`.
  - AIR lowering (`crates/codegen/air`, `crates/opt/src/mem2reg.rs`): added
    `air.simdgroup_matrix_8x8.mma.f16.f32` (ID 18) and `Type::Handle`
    support across `StackSlot`, `Load`, `Store`, `MemCopy`, and `mem2reg`
    so `Matrix8x8F32`/`Matrix8x8F16` stay in AIR registers across loops.
- **`@cfg(gpu = "cuda" | "metal" | "hip" | "vulkan" | "cpu")` and
  `@cfg(gpuArch = ...)` (§4.7).**
  - Backend-named `gpu` config (replacing the earlier company-name strings)
    in both standalone GPU builds (`vsc_session/src/config.rs`, emitting
    `gpu = "metal"|"cuda"` and `gpuArch = "apple7"|"sm_NN"`) and
    single-source host+device builds.
  - In single-source builds (`vsc_expand/src/config.rs`,
    `vsc_ast_lowering/src/block.rs`), `@cfg(gpu = ...)` / `@cfg(gpuArch = ...)`
    is evaluated against both the host's hardware GPU target and `cpu`:
    statements false on both are stripped, statements true on both stay
    unconditional, and hardware-only / CPU-only statements lower to
    `if !gpuIsCpuBackend()` / `if gpuIsCpuBackend()`.
  - `vsc_monomorphize` (`device_check.rs`, `collector.rs`, `uniformity.rs`)
    and `vsc_codegen_obsidian` (`base.rs`, `cpu_kernel.rs`) fold those
    backend branches per backend so hardware-only intrinsics never enter
    CPU codegen, CPU-only code never enters GPU device checks or modules,
    and `cuda.mma`, `cuda.ldmatrix`, and `metal.simdgroupMatrix` require
    `SubgroupUniform` control flow.
- **`core` drop-down packages.**
  - `library/core/src/gpu/cuda/cuda.vs` (`import "gpu/cuda"`):
    `packF16x2`, `mmaM16n8k8F32F16`, `mmaM16n8k8F16F16`,
    `mmaM16n8k16F32F16`, `ldmatrixX1`/`X2`/`X4` (+ `Trans`), `cpAsyncCa16`,
    `cpAsyncCg16`, `cpAsyncCommit`, `cpAsyncWaitAll`, `cpAsyncWait0`,
    `cpAsyncWait1`.
  - `library/core/src/gpu/metal/metal.vs` (`import "gpu/metal"`):
    `Matrix8x8F32`, `Matrix8x8F16`, `zero8x8F32`/`F16`, `load8x8F32`/`F16`,
    `mma8x8F32`/`F16`/`F16F32`, `store8x8F32`/`F16`.
- **Codegen fixes along the way.**
  - `vsc_codegen_obsidian/src/back/write.rs`: disabled whole-program LTO
    internalization when a build contains multiple modules (such as
    `*.gpu_cpu`), fixing `-O` builds pruning `__vertex_gpu_cpu_*` symbols.
  - `vsc_codegen_obsidian/src/device.rs`: enabled `inline_small_functions` on
    `NvPtx64` (matching `Air64`) and `OptLevel::Default` for `-O1+` GPU
    modules, eliminating `.local` stack spills inside PTX inner loops.
- **GEMM benchmark & tests (`tests/gpu/gemm.vs`, `cli.rs`).**
  - `tests/gpu/gemm.vs` verifies `@cfg(gpu = ...)` dispatch (`whichBackend`),
    compares `gemmFast` (`64×64` tiled using CUDA `ldmatrix` +
    `mmaM16n8k8F32F16`, Metal `simdgroup_matrix_8x8` `f16×f16→f32`, or CPU
    `4×4`/thread fallback) against `gemmPortable` (`16×16` tiled) and a CPU
    reference, and includes an optional `VERTEX_GPU_BENCH=1` timing harness
    using `gpu.Event.elapsedSince`.
  - `src/tools/vertex/tests/cli.rs` adds `backend-mma-nonuniform` checking
    that non-subgroup-uniform calls to `cuda.mma*` / `metal.mma8x8*` are
    rejected before codegen.

**GEMM benchmark numbers (exact match against portable, `maxDiff = 0`):**

| Device / backend | Size (`M×N×K`) | Portable (`16×16` tiled) | Drop-down (`64×64` matrix ops) | Speedup |
| --- | --- | --- | --- | --- |
| NVIDIA T4 (`sm_75`, CUDA `ldmatrix` + `mma.m16n8k8`, `-C opt-level=1`) | `1024×1024×1024` | `6.83 ms` (`314.5 GFLOPS`) | `1.81 ms` (`1183.9 GFLOPS`) | **3.76×** |
| NVIDIA T4 (`sm_75`, CUDA `ldmatrix` + `mma.m16n8k8`, `-C opt-level=1`) | `2048×2048×2048` | `46.14 ms` (`372.3 GFLOPS`) | `7.84 ms` (`2190.1 GFLOPS`) | **5.88×** |
| Apple M1 (Metal `simdgroup_matrix_8x8`, `-O`) | `1024×1024×1024` | `13.32 ms` (`161.3 GFLOPS`) | `1.94 ms` (`1104.3 GFLOPS`) | **6.85×** |
| Apple M1 (Metal `simdgroup_matrix_8x8`, `-O`) | `2048×2048×2048` | `103.05 ms` (`166.7 GFLOPS`) | `13.48 ms` (`1274.5 GFLOPS`) | **7.64×** |

**Known gaps / left for later:**

- `cp.async` and `mma.m16n8k16` require `sm_80+` (Ampere or newer); their PTX
  emission and `ptxas` assembly are verified in obsidian's NVPTX tests, while
  live execution waits for an `sm_80+` GPU (T4 is `sm_75`). Multi-arch fat
  PTX embedding (`sm_75` + `sm_80`/`sm_90a` per host binary) is not yet built.
- Pre-existing Linux x86_64 host `-O2` codegen bug (outside Phase 5): compiling
  host binaries with `vsc -O` (`-O2`) on Linux x86_64 causes
  `Buffer.downloadBlocking()` (returning `Result<Vec<T>, gpu.Error>`) to exit
  early on both `tests/gpu/device_async.vs` and `tests/gpu/gemm.vs`. `-O0`
  and `-C opt-level=1` on Linux x86_64 and `-O` on macOS arm64 work normally.

---

## Sources

- NVIDIA CUDA Tile and cuTile Python: [developer.nvidia.com/cuda/tile](https://developer.nvidia.com/cuda/tile),
  [Simplify GPU programming with CUDA Tile in Python](https://developer.nvidia.com/blog/simplify-gpu-programming-with-nvidia-cuda-tile-in-python),
  [cuTile Python docs](https://docs.nvidia.com/cuda/cutile-python/),
  [cuTile data model](https://docs.nvidia.com/cuda/cutile-python/data.html),
  [Writing tile kernels (CUDA programming guide 13.4.1)](https://docs.nvidia.com/cuda/archive/13.4.1/cuda-programming-guide/02-basics/writing-tile-kernels.html)
- Mojo GPU: [GPU fundamentals](https://docs.modular.com/gpu/fundamentals/),
  [`DeviceContext`](https://docs.modular.com/mojo/std/gpu/host/device_context/DeviceContext),
  [the `gpu` package](https://docs.modular.com/mojo/std/gpu)
- WGSL subgroup uniformity: [New in WebGPU 145](https://developer.chrome.com/blog/new-in-webgpu-145)
- Metal 4 tensors and FP8: [WWDC25 session 262](https://developer.apple.com/videos/play/wwdc2025/262/),
  [WWDC26 session 330](https://developer.apple.com/videos/play/wwdc2026/330/)

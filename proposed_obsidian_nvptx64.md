# Proposed: the NVIDIA backend (`nvptx64`) for Obsidian

Written 2026-12-08. This is the second GPU backend, after Apple AIR. It follows
`proposed_obsidian_gpu.md`: one IR, a portable GPU core, and vendor namespaces
only for what a single vendor has. That proposal called PTX "the cheap second
backend, and the real test of level 1". This document plans that test.

References:

- `proposed_obsidian_gpu.md`, sections 1 (design rules), 3.7 (capabilities) and
  9 (what the AIR backend actually built).
- `obsidian/crates/codegen/air`: the first GPU backend. Its kernels and GPU tests
  are reused here.
- `llvm-project/llvm/lib/Target/NVPTX` (sparse checkout) and Homebrew LLVM 23's
  `llc`, which includes the `nvptx64` target. `llc` is the spelling reference:
  wherever LLVM has an equivalent operation, the PTX below was checked against
  its output.
- NVIDIA's *PTX ISA* reference and the math-accuracy appendix of the *CUDA C
  Programming Guide*. Neither is in the workspace. Facts taken from them are
  marked *(confirm)* until they have been checked.

Three facts shape the plan:

1. **PTX is text.** It is a virtual ISA with unlimited typed registers, and the
   CUDA driver compiles it to machine code when a module loads
   (`cuModuleLoadData` accepts PTX text). There is no bitcode, no container and
   no register allocation. What took `llvm-bc` and `metallib` on AIR is a text
   printer here.
2. **Structurally, PTX asks less of us than AIR:**
   - Generic pointers exist, so space inference is an optimization, not a
     requirement.
   - Special registers can be read from any function, so thread IDs are not
     passed down into device functions.
   - Scalar parameters are passed by value.
   - Unstructured control flow, recursion, function pointers, `f64`, 64-bit
     atomics and every memory order are available.
3. **PTX has no precise math.** It has `ex2.approx`, `lg2.approx`,
   `sin.approx` and the like. CUDA's precise `expf` and `sinf` are software in
   libdevice, which clang links in as bitcode. LLVM's NVPTX backend has nothing
   of its own: `llc` rejects `llvm.exp.f32` with "no libcall available for
   fexp". Obsidian needs its own GPU math library (section 6), and AMD will need
   the same.

---

## 1. What changes in the IR

Very little. That is the point of this backend: if level 1 is right, PTX needs
target plumbing, not new operations.

### 1.1 Target

```
target arch=nvptx64, os=cuda, abi=none, gpu=sm_75, ptx=7.8
target nvptx64-nvidia-cuda                  ; shorthand: sm_75, no PTX ceiling
```

| Item | Change | Notes |
| --- | --- | --- |
| `Arch::NvPtx64` | exists | already counted by `is_gpu()` |
| `Os::Cuda` | new | |
| `ObjFormat::Ptx` | new | text output |
| `Target.gpu: u16` | new | the GPU model, e.g. `75` for `sm_75`; AMD later uses it for `gfx1100` |
| `Target.os_version` | reused | the **PTX ISA ceiling**, which is the deployment limit, as the macOS version is for AIR; written `ptx=` in text |
| `Target::nvptx64_cuda(sm, ptx)` | new | |
| `.obsbc` | version 3 | adds `gpu` |

The backend writes the **lowest** `.version` the module needs: the higher of
the SM's minimum and the minimums of the features used. Lower versions load on
more drivers. If the result exceeds the `ptx=` ceiling, compilation fails with
an error naming the feature responsible.

### 1.2 Capabilities

| | air64 (built) | nvptx64 |
| --- | --- | --- |
| `f64` | ✗ | ✓ native (slow on consumer GPUs) |
| `i64` atomics | ✗ | ✓ |
| atomic orders | relaxed only | relaxed, acquire, release, acq_rel; seq_cst via `fence.sc` |
| generic pointers | ✗: inferred, conflict is an error | ✓: inferred where possible, generic otherwise |
| device-function calls | ✓, no recursion | ✓, including recursion |
| `call.indirect`, function pointers | ✗ | ✓ (`.callprototype`) |
| `mem.fence` | macOS 15+ | ✓ |
| `trap` | becomes `ret` | native `trap;` (open question 3) |
| `stack.alloc_dyn` | ✗ | ✓ `alloca`, PTX 7.3 and `sm_52` *(confirm)* |
| `asm` | ✗ | ✓ later: PTX text drops straight in |
| `i128` | ✗ | as register pairs (`add.cc` / `addc`, `mul.hi`) |
| `v128` | ✗ | ✗ in v1: there is no 128-bit vector ALU; scalarize later if needed |
| `call.unwind`, TLS, `va_*` | ✗ | ✗ |
| `ptr(group)` kernel parameters | any number | **one** in v1 (section 3.3) |

### 1.3 No new portable ops

Every `GpuOp` and `MathOp` the AIR backend accepts lowers on PTX (section 4).
Wherever the meaning would differ between the two, it is an open question
(section 10), not something the backend hides.

---

## 2. Versions

| SM | Generation | Minimum PTX *(confirm)* | What it adds for us |
| --- | --- | --- | --- |
| `sm_75` | Turing | 6.3 | **default baseline**: the oldest SM CUDA 13 still compiles for *(confirm)* |
| `sm_80` | Ampere | 7.0 | `redux.sync` (integer warp reductions), `min.NaN` / `max.NaN` |
| `sm_86`, `sm_89` | Ampere, Ada | 7.1, 7.8 | — |
| `sm_90` | Hopper | 7.8 | clusters (level 2); `elect.sync` from PTX 8.0 |
| `sm_100`, `sm_120` | Blackwell | 8.6, 8.7 | `redux.sync.{min,max}.f32` (`sm_100a`) |

Everything else we use is older than the baseline: `shfl.sync`, `vote.sync`,
`activemask`, the scoped memory model (`.relaxed`, `.gpu`, `fence`) and
`brx.idx`. The table lives in `codegen/nvptx/src/target.rs`, like AIR's, with
each row checked against the PTX ISA release notes.

---

## 3. Kernels and memory

### 3.1 Kernel parameters

PTX kernels take their parameters by value in `.param` space, filled by
`cuLaunchKernel` from a `void**` array. There are no binding indices and no
metadata.

| `.obs` parameter | PTX declaration | Access |
| --- | --- | --- |
| `%n: i32` | `.param .u32 k_param_3` | `ld.param.b32` |
| `ptr(device, f32[, read])` | `.param .u64 .ptr .global .align 4 k_param_0` | `ld.global` / `st.global` on the value directly, as `llc` does |
| `ptr(const, f32)` | the same | `ld.global.nc` (the read-only cache) |
| `ptr(group, f32)` | none: it is the module's `.extern .shared .align 16 .b8 dyn_smem[]` | sized by the launch's `sharedMemBytes` |

- `.align` is the element type's alignment.
- **`read` does not allow `.nc`.** `read` says this kernel never writes through
  this parameter. Another parameter may still alias it and write, and `.nc`
  loads would then return stale data. CUDA demands `const __restrict__` for the
  same reason. `ptr(const)` does allow it, because constant memory may not be
  written by anyone during the dispatch, which is Metal's rule too.
- `ptr(const)` cannot use PTX's `.const` space: in CUDA that is module-level
  `__constant__` memory, and a kernel cannot be handed a pointer into it.
- `max_threads(N)` becomes `.maxntid N, 1, 1`.

### 3.2 Address spaces

| `MemSpace` | PTX space | LLVM addrspace | Address form |
| --- | --- | --- | --- |
| `Device` | `.global` | 1 | the generic address, in practice |
| `Group` | `.shared` | 3 | window offset: `mov.u64 %rd, tile` |
| `Const` (module globals) | `.const`, or `.global` beyond 64 KiB in total | 4 | window offset |
| `Private` (stack slots) | `.local` | 5 | window offset |
| unknown, or two spaces | generic | 0 | `cvta.<space>.u64` from the known space |

The AIR backend's `spaces.rs` moves into `obsidian-gpu` (section 7) and gains a
**conflict policy**: on AIR a conflict is an error, on PTX the pointer becomes
generic. Each pointer stays in its space's own form, and the lowering inserts
`cvta` only where values from two spaces meet, or where a pointer is passed to a
device function whose parameter is generic.

### 3.3 Group memory

- `space(group)` globals become `.shared .align A .b8 name[N]`. When only one
  kernel uses a global, `llc` declares it inside that kernel. We do the same,
  so each kernel's static shared memory is only what it uses.
- `ptr(group)` kernel parameters are Metal's
  `setThreadgroupMemoryLength(n, index:)`. CUDA gives each launch a single
  dynamic shared buffer, so v1 accepts one such parameter (open question 4).

### 3.4 Thread and group IDs

These are special registers, read where they are used. Nothing is threaded
through device functions, as it is on AIR.

| `gpu.*` | PTX |
| --- | --- |
| `thread_id.{x,y,z}` | `mad.lo.u32 %r, %ctaid.c, %ntid.c, %tid.c` for component `c`; equal to AIR's `thread_position_in_grid` |
| `local_id.{x,y,z}` | `%tid.{x,y,z}` |
| `group_id.{x,y,z}` | `%ctaid.{x,y,z}` |
| `group_size.{x,y,z}` | `%ntid.{x,y,z}` |
| `grid_groups.{x,y,z}` | `%nctaid.{x,y,z}` |
| `local_index` | `tid.x + ntid.x * (tid.y + ntid.y * tid.z)` |
| `lane_id` | `%laneid` |
| `subgroup_id` | `local_index >> 5`. **Not `%warpid`**: that is the physical warp slot, and it can change while the thread runs. |
| `subgroup_size` | `32` |
| `subgroups` | `(ntid.x * ntid.y * ntid.z + 31) >> 5` |

---

## 4. Lowering

### 4.1 Registers and control flow

| IR type | PTX register |
| --- | --- |
| `i1` | `.pred` |
| `i8`, `i16` | `.b16` (PTX has no 8-bit registers) |
| `i32`, `f32` | `.b32` |
| `i64`, `f64`, `ptr` | `.b64` |

- Every SSA value gets its own virtual register, declared at the top of the
  function (`.reg .b32 %r<N>;`). `ptxas` allocates them.
- **Block parameters are registers.** A branch with arguments becomes a
  parallel copy (`mov`s, through temporaries when values swap) followed by
  `bra`. When both targets of a `br_if` take arguments, the copies go in
  landing blocks. This is simpler than AIR's `phi` construction: Obsidian's
  block-parameter form is already the out-of-SSA form PTX wants.
- `br` → `bra`; `br_if` → `@%p bra` then `bra`; `br_table` → `brx.idx` with
  `.branchtargets`, or a compare chain when the table is small.
- No structurizer is needed. `ptxas` handles reconvergence, and from `sm_70`
  threads are scheduled independently.

### 4.2 Arithmetic and memory

| Obsidian | PTX |
| --- | --- |
| `add`, `sub`, `mul`, `neg` | `add.s32`, `sub.s64`, `mul.lo.s32`, `neg.s32` |
| `mul_wide_s`, `mul_wide_u` | `mul.lo` + `mul.hi` (`.s32` / `.u32`) |
| `div`, `rem` | `div.s32`, `rem.u64`; `ptxas` expands them |
| `shl`, `shr_u`, `shr_s` | `shl.b32`, `shr.u32`, `shr.s32`. PTX clamps amounts of the width or more instead of taking them modulo, so the amount is masked first, as on AIR. |
| `rotl`, `rotr`, `fshl`, `fshr` | `shf.l.wrap.b32` / `shf.r.wrap.b32` for 32 bits; 64 bits are expanded |
| `clz`, `popcnt`, `bitreverse`, `byteswap` | `clz.b32`, `popc.b32`, `brev.b32`, `prmt.b32` |
| `ctz` | `brev` + `clz` |
| `min_s`, `max_u`, `abs` | `min.s32`, `max.u32`, `abs.s32` |
| `add_sat_s` | `add.sat.s32`; the other saturating ops are expanded |
| `icmp`, `fcmp`, `select` | `setp.lt.u32`, `setp.neu.f32` (unordered `ne`), `selp` |
| `ext_u`, `ext_s`, `trunc`, int ↔ float | `cvt.u64.u32`, `cvt.s64.s32`, `cvt.u32.u64`, `cvt.rn.f32.s32`, `cvt.rzi.s32.f32` |
| `from_float_sat_*` | `cvt.rzi.s32.f32`, which saturates natively and maps NaN to 0 |
| `f32.add`, `mul`, `fma`, `div`, `sqrt` | `add.rn.f32`, `mul.rn.f32`, `fma.rn.f32`, `div.rn.f32` (IEEE), `sqrt.rn.f32` |
| `f32.neg`, `abs`, `copysign` | `neg.f32`, `abs.f32`, `copysign.f32` |
| `floor`, `ceil`, `trunc`, `nearest` | `cvt.rmi`, `cvt.rpi`, `cvt.rzi`, `cvt.rni` |
| `f32.min`, `max` | `min.f32` / `max.f32`, or the `.NaN` forms on `sm_80`+; the IR does not define NaN behaviour yet (open question 7) |
| `load` / `store` with an offset | `ld.global.f32 %f, [%rd+16]`: the offset folds into the address |
| `load.ext_*` | `ld.global.u8` / `.s16` into a wider register |
| volatile `load` / `store` | `ld.volatile` / `st.volatile` |
| `mem.copy`, `mem.fill` | unrolled when small, otherwise a loop, as `NVPTXLowerAggrCopies` does |
| `stack.slot` | `.local .align A .b8 __slot_N[size]` |
| `call` | `.func` with `.param` arguments: `call (retval), f, (a, b)` |
| `ret` | `st.param`, then `ret` |
| `trap` | `trap;` |

### 4.3 Atomics

The IR has memory orders but no scope, so v1 takes the scope from the pointer's
space: `.gpu` for device memory and `.cta` for group memory. `.sys`, for memory
shared with the host, is a vendor intrinsic for now (open question 5).

| Obsidian | PTX |
| --- | --- |
| `i32.atomic.rmw.add.acq_rel %p, %v` | `atom.acq_rel.gpu.global.add.u32 %r, [%rd], %v` |
| `rmw.and`, `or`, `xor`, `xchg`, `min_s`, `max_u` | `atom.<order>.<scope>.<space>.{and,or,xor,exch,min,max}` |
| `rmw.sub` | `add` with the negated value |
| `rmw.nand` | a `cas` loop |
| `atomic.cas` | `atom.<order>.gpu.global.cas.b32 %old, [%rd], %cmp, %new`, and `ok = old == cmp` |
| `atomic.load`, `atomic.store` | `ld.{relaxed,acquire}.gpu`, `st.{relaxed,release}.gpu` |
| any `seq_cst` operation | `fence.sc.<scope>`, then the `acquire` / `release` / `acq_rel` form |
| `f32` `rmw.add` | `atom.<order>.gpu.global.add.f32` |
| `mem.fence` | `fence.acq_rel.gpu`, or `fence.sc.gpu` for `seq_cst` |

### 4.4 Barriers and warp operations

`gpu.barrier`, with either flag, becomes `bar.sync 0`. It orders every state
space among the block's threads, which covers both AIR flags, `mem_device` and
`mem_group`. As on AIR, every thread must reach it (`bar.sync` is the
`.aligned` form).

AIR set the portable meaning: warp operations act on the **threads that are
currently active together**. PTX's `.sync` forms take a mask of the
participating threads, and passing `0xffffffff` while some lanes are inactive
(after divergence, or in a partial last warp) is undefined and can hang. So
each warp operation reads `activemask.b32` where it runs:

| `gpu.*` | PTX |
| --- | --- |
| `shuffle`, `shuffle.xor`, `shuffle.up`, `shuffle.down` | `shfl.sync.{idx,bfly,up,down}.b32 %r, %v, %lane, %c, %mask`, with `%c` = 31, or 0 for `up` |
| `broadcast` | `shfl.sync.idx` |
| `broadcast_first`, `is_first` | the first active lane, `ctz(%mask)` |
| `ballot` | `vote.sync.ballot.b32`, zero-extended to `i64` (warps are 32 wide) |
| `any`, `all` | `vote.sync.any.pred`, `vote.sync.all.pred` |
| `reduce.add`, `min_s`, `max_u`, … on `i32` | `redux.sync.{add,min,max}.{s32,u32}` on `sm_80`+, a shuffle tree before that |
| `reduce.add`, `min`, `max` on `f32` | a shuffle tree; `redux.sync` has float `min` / `max` only from `sm_100a`, and no float `add` |
| `scan.incl.add`, `scan.excl.add` | a ladder of `shfl.sync.up` |

`elect.sync` (`sm_90`) could replace the `ctz` once it is confirmed to pick
the lowest active lane *(confirm)*. `is_first` promises exactly that lane.

**Partial warps.** A butterfly tree reads from every lane, and reading an
inactive lane is undefined. Reductions and scans therefore have two paths:

- **Full warp**, `mask == 0xffffffff` (the common case): a 5-step tree.
- **Otherwise:** a loop over the mask's set bits that broadcasts from active
  lanes only.

All participating lanes see the same mask, so choosing between the paths
doesn't diverge. As on Metal, "active together" is whatever the hardware has
converged at that point; independent scheduling can leave it smaller than the
threads that took the same branch. That is the meaning AIR already has, not a
new one.

### 4.5 Example

`vector_add` from the AIR tests, unchanged. Below is the PTX the backend should
write. It is `llc`'s output for the same kernel with three differences:

- the block names are kept as labels;
- `.align` is the element's alignment (`llc` writes 1);
- `.version` is the minimum the module needs (section 1.1). `llc` writes what
  it is asked for.

```
.version 6.3
.target sm_75
.address_size 64

.visible .entry vector_add(
	.param .u64 .ptr .global .align 4 vector_add_param_0,
	.param .u64 .ptr .global .align 4 vector_add_param_1,
	.param .u64 .ptr .global .align 4 vector_add_param_2,
	.param .u32 vector_add_param_3
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<9>;
	.reg .b64 	%rd<8>;

entry:
	mov.u32 	%r1, %tid.x;
	mov.u32 	%r2, %ntid.x;
	mov.u32 	%r3, %ctaid.x;
	mad.lo.s32 	%r4, %r3, %r2, %r1;
	ld.param.b32 	%r5, [vector_add_param_3];
	setp.ge.u32 	%p1, %r4, %r5;
	@%p1 bra 	done;
body:
	ld.param.b64 	%rd1, [vector_add_param_0];
	mul.wide.u32 	%rd2, %r4, 4;
	add.s64 	%rd3, %rd1, %rd2;
	ld.global.b32 	%r6, [%rd3];
	...
	st.global.b32 	[%rd7], %r8;
done:
	ret;
}
```

---

## 5. Output

- **`.ptx` text** is the only format Obsidian writes. `cuModuleLoadData` takes
  it as a NUL-terminated string. The driver compiles it on first load and
  caches the machine code.
- **`.cubin` and fatbin** need `ptxas` and `fatbinary`, which are closed tools
  shipped only in the CUDA toolkit. Obsidian does not reimplement them. A later
  `--emit=cubin` could run `ptxas` when it is installed, the way the CLI runs
  `codesign` after linking on macOS.
- **Host side:** a host program (Vertex) embeds the PTX and calls
  `cuModuleLoadData`, `cuModuleGetFunction` and `cuLaunchKernel`.
  `KernelReflection` (section 7) gives it each kernel's parameter order, sizes,
  and dynamic shared memory parameter.

API and CLI, mirroring AIR:

```rust
pub fn compile_module_to_ptx(module: &ir::Module, options: &codegen_nvptx::PtxOptions)
    -> Result<String, codegen_nvptx::PtxError>;
```

```
obsidian compile k.obs --target=nvptx64-sm75 [-O2] [--fast-math] [--emit=ptx] -o k.ptx
```

---

## 6. GPU math library

PTX has no precise `exp`, `log`, `sin`, `cos`, `tan` or `pow`. AMD has a few
more hardware forms, but its precise math is software too (ROCm's ocml).

- **The `.fast` forms are one or two instructions each.** This is roughly what
  CUDA's `__expf` and `--use_fast_math` give:
  - `exp` → `ex2.approx.f32(x · log2 e)`
  - `exp2` → `ex2.approx.f32`
  - `log` → `lg2.approx.f32(x) · ln 2`
  - `log2` → `lg2.approx.f32`
  - `sin`, `cos` → `sin.approx.f32`, `cos.approx.f32`
  - `rsqrt` → `rsqrt.approx.f32`
  - `pow` → `ex2.approx(y · lg2.approx(x))`
  - `tan` → `sin.approx / cos.approx` with `div.approx`
- **The precise forms** are expanded before instruction selection: range
  reduction with `fma`, then a polynomial, calling the approximate instructions
  only where they are accurate enough. The target is CUDA's documented ULP bound
  for each function (Programming Guide, math appendix).
- **Where it lives.** Rule 1.2 says lowering is written per backend first. So
  the library starts in `codegen/nvptx/src/math/`, written against a small set
  of primitives (approximate `exp2` and `log2`, `fma`, reinterpreting bits).
  When AMD arrives, it moves to `obsidian-gpu` with an AMD set of primitives.
- **Source.** Write the algorithms from the literature with our own
  coefficients, or port LLVM libc's math functions. LLVM libc is Apache-2.0
  with the LLVM exception, which is compatible with Obsidian's
  `Apache-2.0 OR MIT`, and it already builds for `nvptx` and `amdgpu`.
  **Do not use libdevice:** it is under NVIDIA's license.
- **Testing.** Every one of the 2³² `f32` inputs, for each unary function, run
  on the GPU and compared on the host against a correctly rounded reference.
- **AIR keeps `air.exp.f32` and the rest.** Apple has precise forms, so AIR
  needs no expansion. Accuracy then differs between vendors within each one's
  documented bound, which is open question 7 of the GPU proposal.

---

## 7. Crate layout and what gets shared

```
crates/
├── gpu/                obsidian-gpu, new; analyses only for now
│   ├── spaces.rs       moved from codegen/air, plus a conflict policy (AIR: error, PTX: generic)
│   └── reflect.rs      KernelReflection: parameter order, kinds and sizes, group memory
├── codegen/air/        unchanged, except that it uses obsidian-gpu::spaces
└── codegen/nvptx/      new
    ├── target.rs       SM and PTX version tables, minimum-version computation
    ├── ptx.rs          a small PTX model (functions, typed registers, instructions) and its printer
    ├── lower.rs        Obsidian IR → PTX model
    ├── math/           precise f32 math (section 6), later f64
    ├── tests.rs
    └── tests_data/     .ptx goldens
```

| Shared now | Per backend |
| --- | --- |
| space inference: an analysis both need | thread IDs: kernel arguments on AIR, special registers on PTX |
| kernel reflection: an analysis | parameter passing: buffers and `constant&` on AIR, `.param` by value on PTX |
| the `.obs` test kernels and their expected results | warp-op spelling and the partial-warp paths |
| | precise math, until AMD (section 6) |
| | output format |

`codegen/nvptx` needs no `obj/` crate, because PTX is text, and it doesn't use
`llvm-bc`.

---

## 8. Testing

This Mac has no NVIDIA GPU, and CUDA has had no macOS toolkit since 10.2. Two
of the four levels run here, and the third runs in a Linux VM.

| Level | What | Where |
| --- | --- | --- |
| 1 | `.ptx` text goldens for the test kernels | here |
| 2 | spelling reference: `llc -mtriple=nvptx64-nvidia-cuda -mcpu=sm_75` on equivalent LLVM IR, compared for instruction forms and declarations, not byte for byte | here |
| 3 | **`ptxas -arch=sm_XX k.ptx`**: NVIDIA's own assembler accepts the output. It needs no GPU. | Linux on x86-64 or aarch64: CI, or a VM on this Mac. The `nvidia-cuda-nvcc-cu12` pip wheel contains `ptxas` *(confirm the package for CUDA 13)*. |
| 4 | the kernels run: a small harness on the driver API (`dlopen("libcuda.so")`, `cuModuleLoadData`, `cuLaunchKernel`), like AIR's Swift harness | Linux with an NVIDIA GPU |

LLVM can't stand in for level 3: its NVPTX target has no assembler parser
(`lib/Target/NVPTX` has no `AsmParser`).

**The shared test suite is the real deliverable.** The kernels and expected
results of `codegen/air`'s GPU tests run unchanged on PTX:

- vector add
- loops with device calls and stack slots
- group memory with a barrier and a SIMD sum
- atomics, including `cas`

The same results from two vendors are the evidence that level 1 means the same
thing on both. Every kernel later added for either backend joins the suite.

---

## 9. Order of work

1. **`obsidian-gpu`**: move `spaces.rs` out of `codegen/air` and add the
   conflict policy. AIR's tests must pass unchanged.
2. **IR target**:
   - `Os::Cuda`, `ObjFormat::Ptx`, `Target.gpu`;
   - `gpu=` / `ptx=` in text, `.obsbc` v3;
   - the `nvptx64` capability column in the verifier.
3. **`codegen-nvptx` core**: the PTX model and printer, registers, arithmetic,
   loads and stores, control flow with parallel copies, and kernel parameters.
   Done when `vector_add` matches section 4.5.
4. **GPU semantics**: IDs, barriers, warp operations with `activemask` and
   both reduction paths, atomics with scopes, group memory, stack slots, calls.
5. **Math**: the `.fast` forms, then the precise forms with the exhaustive
   sweep.
6. **Wiring**: `compile_module_to_ptx`, and the CLI's
   `--target=nvptx64-sm75 --emit=ptx`.
7. **Level 3**: `ptxas` in Linux CI over every test kernel, at `sm_75`,
   `sm_80` and `sm_90`.
8. **Level 4**: the driver-API harness running the shared suite on an NVIDIA
   machine.
9. **`ir/intrinsics/nvptx.rs`** (level 2):
   - `mma.sync` and `ldmatrix`;
   - `cp.async`;
   - clusters and TMA on `sm_90`.

---

## 10. Open questions

1. **Math source and contract.** Do we write the precise math or port it from
   LLVM libc? Either way, each function needs a stated maximum ULP error that
   every backend meets. That would settle the GPU proposal's question 7 for PTX
   and AMD.
2. **Denormals.** The AIR backend writes `air.compile.denorms_disable` (as
   xcrun does), so Apple flushes `f32` denormals to zero. CUDA keeps them unless
   `--use_fast_math` is given. For `f32.mul` to mean the same on both, the IR
   needs a module-level denormal mode (`ieee` or `ftz`) that both backends
   honour: `.ftz` on each PTX instruction, the compile option on AIR.
3. **`trap`.** It is native on PTX, but it leaves the CUDA context in a sticky
   error state, and every later call on that context fails until it is
   recreated. On AIR, `trap` is `ret`. One opcode, two meanings. Either keep
   the native trap and document the difference, or define `trap` on GPUs as
   "end this thread and set a flag" everywhere. Vertex decides this, as in the
   GPU proposal's question 4.
4. **More than one `ptr(group)` parameter.** CUDA has one dynamic shared
   buffer. Either split it with hidden offset parameters that the host fills in
   from `KernelReflection`, or allow only one on every target.
5. **Atomic scope in the IR.** Taking the scope from the space covers kernels,
   but memory shared with the host needs `.sys`. Do we add a scope field to
   atomics (AIR has device and threadgroup scope; PTX has `cta`, `gpu` and
   `sys`), or keep `.sys` a vendor intrinsic?
6. **Order of `f32` reductions.** A shuffle tree adds in a different order from
   Apple's `simd_sum`, so results can differ in the last bits between vendors,
   and between full and partial warps. Do we document `reduce.add` on floats as
   "order unspecified", or fix a tree that every backend follows?
7. **`f32.min` / `f32.max` and NaN.** `docs/instruct_table.md` says only
   "floating-point minimum". PTX offers both behaviours (`min.f32` returns the
   number, `min.NaN.f32` returns the NaN), and AIR's `air.fmin` follows MSL. Pick
   one in the instruction table before the second backend picks one by accident.
8. **Baseline SM.** `sm_75` follows CUDA 13's support window. Pascal and Volta
   cost nothing extra in PTX, but CUDA 13's `ptxas` can't check them, so
   level 3 would need CUDA 12 as well.
9. **Test hardware.** Levels 1 to 3 need no GPU. Level 4 needs an NVIDIA
   machine: a local Linux box, a cloud instance, or a CI runner with a GPU.

## 11. As built: milestone 1

The backend is in `crates/codegen/nvptx` (`obsidian-codegen-nvptx`). Space
inference, reachability and reflection moved into `crates/gpu`
(`obsidian-gpu`), which the AIR backend now uses too: AIR runs it with the
`Error` policy for conflicting spaces, PTX with the `Generic` policy.

**Entry points.**

- `obsidian::compile_module_to_ptx(&module, &PtxOptions)` returns the PTX text.
- `codegen_nvptx::lower_module` also returns the SM, the `.version` it wrote,
  and the kernel reflection.
- CLI:

  ```bash
  obsidian compile k.obs --target=nvptx64-sm86 [-O2] [--fast-math] -o k.ptx
  ```

**What it lowers.**

- The integer and float ops in `docs/instruct_table.md` §2–7. `i8` lives in
  16-bit registers whose upper byte is cleaned only where an operation reads it.
- Loads and stores in the inferred space, with `cvta` only where a pointer is
  created.
- Stack slots in `.local`, and `alloca` for dynamic slots (PTX 7.3).
- Device calls through the `.param` ABI, including indirect calls with a
  `.callprototype`.
- Atomics with scopes on `i32`, `i64`, `f32` and `ptr`. `seq_cst` is `fence.sc`
  followed by an `acq_rel` operation. `nand` is a CAS loop.
- Every `gpu.*` op:
  - Warp operations use `activemask`.
  - Integer reductions use `redux.sync` from `sm_80`.
  - Everything else is a butterfly when the warp is full, or a walk over the
    mask when it is partial.
  - Scans are a `shfl.up` ladder (full warp) or the mask walk (partial).
- All nine `f32` math ops, fast and precise (§6, as changed below).

**Where it differs from the plan.**

- **Precise math** is done in `f64` with fdlibm's algorithms (`e_exp`, `e_log`,
  `k_sinf`/`k_cosf`/`k_tanf`), not an `f32` range-reduction library. Huge
  `sin`/`cos`/`tan` arguments use a 256-bit 2/π table and a 2.62 fixed-point
  reduction. A Python model of the exact instruction sequence was checked
  against the host libm over the whole `f32` range:
  - within 0.5 ulp for `exp`, `exp2`, `log`, `log2`, `sin`, `cos` and `pow`;
  - 0.8 ulp for `tan`.

  The cost is `f64` throughput, low on consumer GPUs; `.fast` avoids it.
  `f64.*` math is an error for now.
- **Oldest SM is `sm_70`.** The default stays `sm_75`; `sm_70` and `sm_72`
  are accepted (`activemask` raises them to PTX 6.2).
- **`ptx=` is a ceiling.** The output declares the lowest version the SM and
  features need. A module that needs more than `ptx=` is an error.
- **Constant data** lives in `.global` and is read with `ld.global.nc`, so
  `ptr(const)` parameters and constant globals share one address form.
- **Device kernel pointers** go through `cvta.to.global` once at entry.
- **Stack slots passed to callees** stay `.local` pointers. This is valid if
  the local window is per-thread across frames. The `sum` GPU test checks it.

**Not done yet** (as of milestone 1; §12 has the current list).

- ~~`i8`/`i16` atomics.~~ Done in §12.
- `.sys` scope.
- ~~`f64` math.~~ Done in §12.
- `.ftz`.
- More than one `ptr(group)` parameter.
- ~~`br_table` is a compare chain, not `brx.idx`.~~ Dense tables use `brx.idx` (§12).
- ~~`mem.copy` and `mem.fill` move single bytes.~~ 8 bytes at a time when aligned (§12).

**Found on the way.**

- **Untyped call results.** The text parser types `call @f(...)` results
  without an explicit return type as `i64`. The backend takes the callee's
  declared type instead.
- **`stack.slot 4, 4`.** It parses as the 8/8 defaults: the syntax is
  `size=, align=`. AIR's `tests_data/sum.obs` has this; the NVPTX copy is
  fixed.
- **No text spelling for funnel shifts.** `fshl`/`fshr` exist in the IR
  builder but not in the parser, so their lowering is not GPU-tested.

**Testing** (`crates/codegen/nvptx/src/tests.rs`, 17 tests).

- **Level 1 (text):** every test checks the PTX text for the expected
  instructions.
- **Level 1b (`-O3`):** every kernel is also lowered after `-O3`.
- **Level 3 (`ptxas`):** every module, unoptimized and `-O3`, goes through
  `ptxas` when it is on `PATH` or in `$PTXAS`. There is no `ptxas` for macOS,
  so this level has not run yet.
- **Level 4 (GPU):** `tests_data/run_cuda.py` uses Python's ctypes over
  `libcuda` and mirrors the Metal harness's command line. It covers:
  - vector add;
  - loops, device calls and stack slots;
  - group memory and barriers;
  - full and partial warp reductions;
  - atomics, including `i64` and `f32` adds;
  - every warp op at `sm_75` and at the device's SM (`redux`), with 32, 20
    and 1 active lanes;
  - dynamic shared memory;
  - generic pointers across spaces;
  - 32 integer ops × 20 edge-case pairs, against Rust;
  - the math library over 235 inputs, against `f64` libm (≤ 1 ulp precise;
    loose bounds for fast).

**Running it in the cloud.** You need Linux with an NVIDIA driver, Rust, and
Python 3 with `venv`. Then:

```bash
crates/codegen/nvptx/tests_data/cloud.sh
```

The script installs `ptxas` from the `nvidia-cuda-nvcc-cu12` wheel if none is
found, prints the device's SM, and runs the tests with
`OBSIDIAN_REQUIRE_PTXAS=1 OBSIDIAN_REQUIRE_CUDA=1`, so nothing skips silently.
`NVPTX_DUMP=dir` writes every module the tests produce.

## 12. As built: milestone 2, run on a GPU

Levels 3 and 4 have now run, on a GCP `n1-standard-2` with one **Tesla T4**
(`sm_75`), Ubuntu 24.04, driver 595.112.07 (CUDA 13.2). Every test passes
with **both** `ptxas` 12.9 and 13.5, with `OBSIDIAN_REQUIRE_PTXAS=1
OBSIDIAN_REQUIRE_CUDA=1`: 28 tests, nothing skipped except as noted below.

**Added.**

- **`f16` and `bf16`.** They live in 16-bit registers and the `.param` ABI widens
  them to `b32`.
  - `neg`, `abs` and `copysign` are bit operations.
  - `f16` `add`/`sub`/`mul`/`fma` are native `.rn.f16`.
  - `bf16` `fma` goes through `f64`.
  - Everything else is computed in `f32` and rounded once.
  - `bf16` conversions are `cvt.rn.bf16.f32` from `sm_80`. Older SMs use an
    integer round-to-nearest-even, and round-to-odd for `f64` → `bf16`, so the
    double rounding is exact.
  - Warp shuffles and broadcasts of halves widen the bits. Half reductions
    and scans run in `f32`.
- **Vectors (`v32`, `v64`, `v128`).** They are one, two or four `.b32` words
  (`%rq`).
  - Loads and stores use `ld.v4`/`v2`, words, halves or bytes, as the
    alignment allows.
  - `v64`/`v128` parameters and returns are `.align 8/16 .b8 x[8/16]`.
  - Lane arithmetic, `f16x2` lanes, `bitselect` (`lop3`), `bitmask`, the
    reductions, and `shuffle`/`swizzle` (`prmt`) are all covered.
- **Inline PTX.**
  - `asm`: every operand is a register of its type. `out` and `inout` define
    the results in order. `const`, `sym` and `label` are substituted as text.
    Explicit registers are errors, since PTX has none.
  - `global_asm`: printed before the functions.
- **`f64` math**, all nine ops, always precise (`.fast` changes nothing):
  - `sin`/`cos`/`tan`: musl's kernels, and its three-step Cody–Waite reduction
    below 2^20·π/2. Above that, Payne–Hanek: the significand times a 192-bit
    window of a 1216-bit 2/π table, quadrant in bits 190–191 of the product.
  - `exp`, `exp2`: fdlibm on a double-double argument, scaled by 2^k in two
    steps so subnormal results round once.
  - `log`, `log2`, and `pow`'s logarithm: 2·atanh(s) with s and s³ in
    double-double.
  - `pow`: exp(y·ln|x|) with the product in double-double, then C99's special
    cases.
  - On the T4, over 1610 inputs, the worst errors are 1 ulp for `exp`, `exp2`,
    `sin`, `cos`, `tan` and `pow`, and 0 ulp for `log`, `log2` and `rsqrt`.
- **`i8`/`i16` atomics.**
  - `and`/`or`/`xor` are one 32-bit atomic on the containing word, with the
    other bytes masked.
  - The other operations, and `cas`, are a `cas` loop on that word. `cas`
    fails without writing when the value differs.
  - Plain atomic loads and stores of `i8`/`i16` are direct.
- **`br_table`** with four or more cases spanning at most 4× their number (and
  at most 1024) is `brx.idx` over `.branchtargets`. Others stay a compare
  chain.
- **`clmul`** is a shift-and-xor loop. **`cpu.spin_hint`** is
  `nanosleep.u32 32` (PTX 6.3).
- **Data holding addresses** (`reloc(...)`): tables of function pointers, and
  pointers to other data.
  - Emitted as `.u64` initializers, `name` or `generic(name)+addend`, after
    what they point to.
  - Functions reached only through such a table are now kept, and marked
    address-taken (`obsidian-gpu`'s reachability follows relocations).
- **`mem.copy`/`mem.fill`/`mem.move` loops** move 8 bytes at a time when both
  addresses are 8-byte aligned, then finish by bytes. Backward `mem.move` is
  still bytewise.

**Found and fixed on the way.**

- **`stack.alloc_dyn` alignment.** It was read from `aux16`, which is always 0,
  so dynamic stack slots were 8-aligned whatever the IR asked for. It now uses
  the instruction's alignment (at least 8). The test checks `align=64`.
- **`run_cuda.py` crashed packing `3.4028235e38`** (`struct.pack('<f')`
  overflows on the rounded value). It now packs through `ctypes.c_float`. It
  also gained `i8`/`u8`/`i16`/`u16`/`f16`/`f64` buffers, `f16`/`f64` scalars,
  and 2D/3D launches (`NxM`, `NxMxK`).
- **CUDA 13's `ptxas` rejects `sm_70` and `sm_72`.** Level 3 skips those SMs
  with a note when the `ptxas` in use does not know them. `cloud.sh` runs
  everything twice:
  - with `nvidia-cuda-nvcc-cu12` (12.9);
  - with `nvidia-cuda-nvcc>=13` (13.5; `ptxas` is at `nvidia/cu13/bin/ptxas`
    in the wheel).
- **AIR's `08_transpose_tiled.obs` is not a transpose.** It writes
  `out[gx*w + gy] = in[(y0 + lx)*w + x0 + ly]`, transposing the tile twice. The
  shared-suite test checks what it computes. The Metal expectations should be
  looked at.
- **glibc is 8 and 14 ulp off** for `cos`/`tan` of 6381956970095103·2^797
  (the double closest to a multiple of π/2). Obsidian's results match a
  2400-bit reference, and the test pins that input to it.

**Testing** (`crates/codegen/nvptx/src/tests/`, 28 tests). New since §11:

- `gpu_air_golden_kernels`: AIR's ten golden kernels, unchanged, through
  `ptxas` at `sm_75`/`80`/`90` and run on the GPU with the Metal results.
- `gpu_halves` and `gpu_warp_halves`: every `f16`/`bf16` op against a host
  RNE model; warp ops with 32 and 20 lanes.
- `gpu_vectors`: 32 vector slots and a `v128` device call, against a
  byte-exact model.
- `gpu_extras`:
  - inline PTX, including a call into `global_asm`;
  - `clmul` at 8/32/64 bits;
  - `brx.idx`;
  - function-pointer tables and data pointers;
  - `alloc_dyn` alignment;
  - `i8`/`i16` atomics from 64 threads.
- `gpu_math64`: 1610 inputs against glibc, with special and hard cases.
- `gpu_bulk_memory`: aligned and unaligned copy and fill, and overlapping
  moves both ways.

**Still not done.** These are decisions rather than missing code:

- **`.sys` scope.** It needs a memory-model answer for host-coherent memory.
- **`.ftz`.** It needs a flag or attribute.
- **More than one `ptr(group)` parameter.** It needs a layout rule for
  splitting dynamic shared memory.
- **Trap semantics.**

These are errors today:

- calls with two results;
- `f16`/`bf16` and vector atomics;
- thread-local data;
- data holding the address of group memory.


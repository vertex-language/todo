# Proposed: GPU backends for Obsidian, starting with Apple AIR

Written 2026-12-08. Apple GPUs first (`air64`), then NVIDIA (`nvptx64`), then
AMD (`amdgpu`). One IR, with a portable GPU core in it; vendor namespaces only
for what a single vendor has.

References, all in `workspace1/`:

- `air/`: the Go package built earlier ([vertex-language/air](https://github.com/vertex-language/air)).
  Its AIR model, bitcode writer, `.metallib` writer and version tables were
  checked against xcrun and run on an M1. **It is the specification for this
  backend**, and section 5 is mostly a plan to port it.
- `llvm-project/` (sparse checkout): the NVPTX, AMDGPU, SPIRV and DirectX targets,
  `Intrinsics*.td`, and clang's `gpuintrin.h` and `CGHLSLRuntime.h`.
- `obsidian/`: `crates/ir/src/{target,types,opcode,node,meta}.rs`, `src/lib.rs`.

Two facts shape the rest:

1. **Upstream LLVM has no AIR target.** There is no `air` in `Triple.h` and no
   `lib/Target/AIR`. Apple's Metal compiler is a closed fork, so "what LLVM
   does" for Apple means "what Apple's fork emits". `air/` has already pinned that down.
2. **Of LLVM's GPU targets, only AMDGPU emits final machine code.** AIR, PTX,
   SPIR-V and DXIL are formats a driver finishes compiling. LLVM's closest
   relative to an AIR backend is DirectX, which is mostly a bitcode writer
   (DXIL is LLVM 3.7-era bitcode in a container, about 4.6k lines in `DXILWriter/`).

**Status:** milestone 1 (steps 1–5 of section 7, AIR only) is built. Section 9
records where the implementation departs from this plan and why.

---

## 1. Design rules

### 1.1 Three levels

Every GPU quirk lands at one of three levels, and most land at the first.

| Level | What goes there | Who sees it | LLVM equivalent |
| --- | --- | --- | --- |
| **1. Portable GPU core** (`obsidian-ir`) | What at least two vendors have **with the same meaning**: kernels, memory spaces, thread and group IDs, barriers, scoped atomics, subgroup ops, math | Every frontend and every GPU backend | clang's `gpuintrin.h`; HLSL's `thread_id`, which clang maps to `llvm.dx.*` or `llvm.spv.*` |
| **2. Vendor intrinsics** (`air.*`, `nvptx.*`, `amdgpu.*`) | What only one vendor has, or what differs in ways that matter: matrix tiles, async copies, Apple textures, AMD DPP | Code that opts in, in a module for that target | `Intrinsics{NVVM,AMDGPU,SPIRV,DirectX}.td`, one `TargetPrefix` each |
| **3. Inside the backend** | How level 1 is spelled on the hardware. Thread IDs, for example, are tagged kernel arguments on Apple, special registers on NVIDIA, and preloaded VGPRs on AMD. | Nobody else | `NVPTXISelLowering`, `AMDGPULowerKernelArguments` |

Across all three sits **capabilities** (3.7). Missing features are a separate
question from meaning. Apple GPUs have no `f64`, AIR has no inline asm or
recursion, and no GPU has unwinding or TLS. The verifier rejects these with a
named error ("`f64` is not available on air64") before any backend runs.

### 1.2 What gets shared, and when

- **Share by meaning, not by shape.** An op joins level 1 only if it means
  exactly the same thing on every backend that accepts it. If its definition
  needs a "depends on the backend" clause, it is not shared yet. A shared op
  that behaves differently per target is worse than two honest vendor ops,
  because frontends end up writing code that is right on one GPU and wrong on another.
- **Promote, don't predict.** A vendor intrinsic moves to level 1 once a second
  backend can implement it with the same meaning. LLVM shows the cost of
  skipping this: `int_dx_thread_id` and `int_spv_thread_id` are one concept
  spelled twice, and clang keeps a per-target switch
  (`GENERATE_HLSL_INTRINSIC_FUNCTION`) to choose between them. In Obsidian that
  switch belongs in the backend, once, not in every frontend.
- **Level 2 is what keeps level 1 small.** Because vendor intrinsics always
  exist, the portable core never has to cover everything, and it never becomes
  a lowest common denominator that hides a fast vendor feature.
- **Share analyses early, lowering late.** Code that analyses IR (space
  inference, divergence, kernel reflection) has no target in it and can be
  shared from day one. Code that lowers IR is written per backend first, and
  moved into `obsidian-gpu` only once a second backend shows the duplication
  is real. A helper extracted from one backend carries that backend's assumptions.
- **Never share spelling.** Address-space numbers, kernel-argument passing,
  builtin delivery and file formats stay in each backend. If shared code starts
  to `match arch`, that code belongs in the backend.

### 1.3 Where the three vendors land

| Concept | Apple (AIR) | NVIDIA (PTX) | AMD (GCN/RDNA) | Level |
| --- | --- | --- | --- | --- |
| Thread / group IDs and sizes | kernel args tagged `air.thread_position_in_grid` etc. | `%tid`, `%ctaid`, `%ntid` | `workitem.id`, `workgroup.id`, preloaded VGPR/SGPR | 1 |
| Group barrier | `air.wg.barrier(flags, scope)` | `barrier.cta.sync` | `s_barrier` + `s_waitcnt` | 1 |
| Shared memory | `threadgroup`, addrspace 3, module globals | `shared`, addrspace 3 | LDS, addrspace 3 | 1 |
| Constant memory | addrspace 2, also how scalar args arrive | addrspace 4 | addrspace 4 | 1 |
| Generic pointers | **none**: every pointer has a space | addrspace 0 | flat, addrspace 0 | 1; AIR infers the space (3.2) |
| SIMD width | 32 | 32 | 32 or 64 | 1, as `gpu.subgroup_size` |
| Shuffle, ballot, reduce, elect | `air.simd_*` | `shfl.sync`, `vote`, `redux`, `elect` | `ds_bpermute`, `ballot`, DPP | 1 |
| Atomics | relaxed only, on device memory; `float` add | all orders and scopes | all orders and scopes | 1, plus a capability on order |
| Math (`exp`, `sin`, `rsqrt`…) | `air.*` precise and `air.fast_*` forms | `ex2.approx` etc., libdevice | hardware ops, ocml | 1, with a `fast` flag |
| Matrix multiply | `simdgroup_matrix` 8×8 | `mma.sync`, `wgmma` | WMMA, MFMA | 2: shapes and lane ownership differ |
| Async / bulk copy | none | `cp.async`, TMA | LDS DMA | 2 |
| Textures, samplers | opaque struct pointers, `air.read_texture_*` | `tex.*` | image descriptors | 2 now, 1 later as a `handle` type |
| `f64` | **none** | yes | yes | capability |
| Inline asm | none | PTX | GCN asm | capability |
| Recursion, indirect calls | no | yes (needs stack) | yes | capability |

A later NVIDIA or AMD backend therefore means three things: the level-1
lowering, a capability column, and an intrinsic catalog. The core IR does not
change per vendor.

---

## 2. What kind of backend each GPU is

Obsidian's CPU backends all run one pipeline: regalloc → `isa-*` encoders →
`obj::Artifact` → ELF, Mach-O or COFF. GPU targets don't all fit it:

| Target | Obsidian emits | Finished by | Regalloc | Structured CFG | Container | Reuses |
| --- | --- | --- | --- | --- | --- | --- |
| `air64` | LLVM bitcode, Apple dialect, typed pointers | Metal driver, at `newLibraryWithData:` | no | no | `.metallib` | new `llvm-bc` |
| `nvptx64` | PTX text, virtual registers | CUDA driver JIT (`cuModuleLoadData` takes PTX) | no | no | `.ptx` (fatbin later) | nothing new |
| `amdgpu` | GCN/RDNA machine code | nothing | **yes**: SGPR/VGPR | in effect (EXEC masks) | ELF code object + HSA notes | `obsidian-elf`, extended `regalloc` |
| `spirv` (later) | SPIR-V binary | Vulkan / OpenCL driver | no | **yes** for Vulkan | `.spv` | a structurizer |
| `dxil` (later) | LLVM 3.7 bitcode | D3D driver | no | no | DXContainer | `llvm-bc` |

- **The driver entry needs a second output kind.** `compile_module_to_artifact`
  returns an `obj::Artifact` (sections, symbols, relocations), and a
  `.metallib` or `.ptx` is not one:

  ```rust
  pub enum Output {
      Object(obj::Artifact),                                    // CPU targets, amdgpu
      Device { bytes: Vec<u8>, reflection: KernelReflection },  // air64, nvptx64, spirv, dxil
  }
  ```

  `src/lib.rs` keeps its `match module.target.arch`. LLVM's `TargetMachine`
  registry isn't needed: the match is explicit and `no_std`-friendly.
- **AMD is the expensive one.** It's the only GPU where Obsidian also does the
  driver's job: wave-level register allocation, `s_waitcnt` insertion,
  EXEC-mask control flow and per-`gfx` encodings. AIR and PTX skip regalloc,
  ABI and `isa-*` entirely.

---

## 3. IR changes (`obsidian-ir`)

All of these are additive. CPU targets gain `F16` and the math ops, and
nothing else changes for them.

### 3.1 Target

- `Arch::Air64`, with `.obs` name `air64`. (`AmdGpu`, `NvPtx64`, `SpirV` and
  `DirectX` already exist.) Target strings: `air64-macos13`, and later `air64-ios`.
- `ObjFormat::MetalLib` and `ObjFormat::Ptx`, later `SpirV` and `DxContainer`.
- `Target::os_version: (u8, u8)`. For AIR the deployment OS picks the AIR
  version, the triple (`air64_v25-apple-macosx13.0.0`) and the metallib file
  version (`air/target.go`). CPU Mach-O wants it too, for `LC_BUILD_VERSION`.
- `Target::model: u16`: the GPU generation, read per arch. Apple uses `apple7`
  (M1), `apple8` (M2) and `apple9` (M3/M4), NVIDIA `sm_80`…, AMD `gfx1100`….
  `features: u64` keeps the per-arch bits: the MSL version on AIR, the PTX ISA
  version on NVIDIA, `wave64` on AMD. As in `air`, **the language version
  gates what code can say, and the GPU family gates what the hardware can do.**

### 3.2 Memory spaces

`Type` is a 1-byte enum inside the 16-byte `InstNode`, so space-qualified
pointers become extra `Type` values and the node layout doesn't change:

| `.obs` | `Type` | AIR | PTX | AMDGPU |
| --- | --- | --- | --- | --- |
| `ptr` | `Ptr` (generic) | inferred, or an error | 0 | 0 (flat) |
| `ptr(device)` | `PtrDevice` | 1 | 1 | 1 |
| `ptr(const)` | `PtrConst` | 2 | 4 | 4 |
| `ptr(group)` | `PtrGroup` | 3 | 3 | 3 |
| `ptr(private)` | `PtrPrivate` | 0 | 5 | 5 |

The IR names spaces and each backend numbers them. Raw LLVM `addrspace(N)`
would be wrong here: the same number means different things on different GPUs
(constant is 2 on Apple and 4 elsewhere, and 0 is private on Apple but generic
elsewhere).

On CPU targets every space is plain `ptr`. The analysis `infer_spaces` pushes
spaces forward from kernel parameters, group globals and stack slots, through
`ptr.add`, `select` and block parameters. AIR has no generic space, so a `ptr`
the analysis can't resolve is a verifier error naming the value.

### 3.3 Kernels

- `kernel fn @name(...)`, a new `FnKind::Kernel` on `Function`. Parameters are
  scalars or space-qualified pointers. How they are passed is level 3:
  - AIR: each pointer becomes `[[buffer(i)]]`, and each scalar becomes a
    `constant T&` buffer reference (`air.buffer_size`), as `air`'s `ConstantRef` does.
  - PTX: the `.param` space.
  - AMD: the kernarg segment.
- Pointer parameters carry `access(read|read_write)` and `elem(<ty>, size, align)`.
  AIR's descriptors require them (`air.read`, `air.arg_type_size`,
  `air.arg_type_name`), and the other backends can use them for `noalias` and `readonly`.
- `threads(max=N)` becomes `air.max_work_group_size` on AIR, `.maxntid` on PTX
  and `amdgpu-flat-work-group-size` on AMD. Vendor-only attributes take a
  namespaced key: `attr(amdgpu.waves_per_eu = "2,4")`.
- Group memory is a module global in `ptr(group)`, for example
  `global @partial: [128 x i8] space(group), align=4` (exact syntax to be
  settled). On AIR it becomes an internal `addrspace(3)` global with an `undef`
  initializer, as xcrun writes it.

### 3.4 Portable GPU opcodes

About 20 new `Opcode` values (the `u8` space holds about 150 today):

| `.obs` | Meaning |
| --- | --- |
| `gpu.thread_id.{x,y,z}`, `gpu.group_id.*`, `gpu.group_size.*`, `gpu.grid_groups.*` | Indices and sizes, as `i32` |
| `gpu.local_index`, `gpu.lane_id`, `gpu.subgroup_id`, `gpu.subgroup_size`, `gpu.subgroups` | Flattened index and SIMD-group values |
| `gpu.barrier mem(device\|group)` | Group barrier with memory flags |
| `gpu.shuffle{,.xor,.up,.down}`, `gpu.broadcast`, `gpu.ballot`, `gpu.any`, `gpu.all`, `gpu.is_first` | Subgroup data movement and votes |
| `gpu.reduce.{add,min,max,…}`, `gpu.scan.{incl,excl}.add` | Subgroup reductions and scans |
| `atomic.*` + `scope(subgroup\|group\|device\|system)` | Scoped atomics, using the existing opcodes with a new subop |
| `f32.exp`, `f32.exp2`, `f32.log`, `f32.log2`, `f32.sin`, `f32.cos`, `f32.tan`, `f32.pow`, `f32.rsqrt` (and `f16.*`, `f64.*`), with `.fast` (`f32.exp.fast`) | Transcendentals. These are typed float ops, next to `f32.sqrt` and `f32.floor`, not `gpu.` ops: CPU targets get them too, as calls to libm. On GPU they use the vendor's precise form, or the fast form with `.fast`. |

The `gpu.` prefix follows `cpu.spin_hint`: a domain prefix for untyped ops,
like `mem.` and `atomic.`. Math stays typed because it isn't GPU-specific.

Every row is something `air` already emits, either as a builtin (`kernel.go`)
or as an intrinsic (`intrinsic.go`), and every row has a direct PTX and AMDGPU
equivalent. That puts all of them at level 1. `gpu.is_first` is the case that
proves the rule. It looks Apple-specific (`air.simd_is_first`), but clang's
`gpuintrin.h` already offers it on every GPU (`__gpu_is_first_in_lane`).
The integer ops `air` has (`clz`, `ctz`, `popcount`, `reverse_bits`,
`mul_hi`, `add_sat`, `min`, `max`) map onto existing opcodes.

On AIR the index ops are not instructions at all. The backend turns each use
into a hidden kernel argument with the matching builtin descriptor. If a device
function uses one, the backend passes the value down as an extra parameter,
because Metal allows builtin attributes only on kernel parameters.

A new `convergent` flag (a spare bit in `InstFlags`) marks the barrier and
subgroup ops. It stops `opt` from moving or duplicating them across divergent
control flow: `licm`, `cse` across branches, inlining and outlining all respect
it. LLVM's `convergent` attribute does the same job, and `air` writes it on
these intrinsics' declarations.

### 3.5 Types

- **Add `F16`.** Apple and AMD use it heavily, and AArch64 has FP16 too. Add
  `bf16` later; on AIR it is gated at MSL 3.1.
- **No new vector types for now.** All three vendors run scalar code per lane,
  so vectors matter only for wide memory accesses, which `load`/`store` with
  `align` already express. `v128` covers `float4`, and AIR's `<N x T>` can be
  produced during lowering.
- **Textures and samplers** need an opaque `handle` type eventually. Until then
  they are `air.*` intrinsics on `ptr(device)` / `ptr(const)`, which is how AIR
  itself passes them (`%struct._texture_2d_t addrspace(1)*`).

### 3.6 Vendor intrinsics

All vendor intrinsics share one opcode, `Opcode::TargetIntrinsic`. A separate
opcode per intrinsic won't scale: `IntrinsicsNVVM.td` alone is 4.4k lines.

- `aux16` holds the intrinsic id, and the arguments go in `value_lists`, as
  `Call`'s do. A module has exactly one target, so the namespace isn't stored.
  It appears only in text (`%v = air.simdgroup_matrix_load ...`), and the
  parser and verifier check it against `module.target.arch`.
- The catalogs live in `obsidian-ir`, one file per namespace
  (`crates/ir/src/intrinsics/{air,nvptx,amdgpu}.rs`). Each is a static table of
  name, signature, attributes (`convergent`, `readnone`…) and requirement
  (language version or GPU family). LLVM keeps every `Intrinsics*.td` under
  `llvm/IR` for the same reason: the verifier can check a call without the backend.
- Nothing goes in a catalog that 3.4 already covers. `air.*` starts with
  `simdgroup_matrix` and `texture2d` read, write and sample, and adds ray
  tracing later.

### 3.7 Capabilities

`Target::caps() -> Caps` is a table per arch and model. The verifier always
checks it for GPU targets, not only under `STRICT`:

| | air64 | nvptx64 | amdgpu |
| --- | --- | --- | --- |
| `f64` | ✗ | ✓ | ✓ |
| `i128` | lowered as pairs | lowered as pairs | lowered as pairs |
| `inline_asm` | ✗ | ✓ (PTX) | ✓ (GCN) |
| recursion | ✗ | ✓ (needs stack) | ✓ |
| `call_indirect` | ✗ (v1) | ✓ | ✓ |
| `call_unwind`, `tls`, `va_*`, `stack_alloc_dyn` | ✗ | ✗ | ✗ |
| non-`relaxed` device atomics | ✗ | ✓ | ✓ |
| generic `ptr` after inference | ✗ | ✓ | ✓ |

`air/verify.go` already checks the AIR column: no `double`, no recursion, and
the whole call graph present. Port those checks as `Caps` data, not as AIR-only code.

---

## 4. Crate layout

```
crates/
├── ir/src/intrinsics/{air,nvptx,amdgpu}.rs   vendor catalogs (3.6)
├── gpu/             obsidian-gpu. From day one it holds analyses only:
│                    infer_spaces, KernelReflection, divergence. Lowering
│                    helpers move in at PTX time, if they're really shared (1.2).
├── obj/llvm-bc/     no_std LLVM bitstream + bitcode writer (typed pointers),
│                    plus a reader for tests. Reused by DXIL.
├── obj/metallib/    .metallib build, read and write
├── codegen/air/     Obsidian IR → AIR model → llvm-bc → metallib
├── codegen/nvptx/   later: Obsidian IR → PTX text
└── codegen/amdgpu/, isa/amdgpu/   later: the real-ISA path
```

There is no `isa/air`. Apple doesn't publish the AGX instruction set, and Metal
won't load it. The README's "How it works" diagram gains a second lane:
`ir → opt → codegen-air → llvm-bc → metallib`.

---

## 5. The AIR backend: porting `air`

`air` is about 7.3k lines of Go, with no cgo:

| `air/` (Go) | Obsidian (Rust) | Notes |
| --- | --- | --- |
| `bitcode/bitstream.go`, `encode.go` | `obj/llvm-bc` | Port as-is: only the two required abbreviations, deterministic output, 16-byte padding, Apple's wrapper (`0x0B17C0DE`, CPU type `-1`) |
| `bitcode/read.go` | `llvm-bc::read`, test only | For diffing against xcrun output |
| `metallib/` | `obj/metallib` | 88-byte `MTLB` header; tag records `NAME TYPE HASH MDSZ OFFT VERS ENDT`; one bitcode module per kernel; SHA-256 per function, written in-crate (no deps). The `crypto` package's SHA-256 can serve as the model. |
| `air.go`, `types.go`, `func.go`, `inst.go`, `metadata.go`, `space.go`, `kernel.go` | `codegen/air/model` | The in-memory AIR module: a lowering target, not public API |
| `intrinsic.go` (77 intrinsics, pinned to xcrun) | `codegen/air/lower` for those behind level-1 ops; `ir/intrinsics/air.rs` for the rest | Copy names, signatures and attributes exactly |
| `target.go` | `codegen/air/target.rs` | macOS 13 → AIR 2.5, 14 → 2.6, 15 → 2.7, 26 → 2.8; metallib file version 2.7, 2.7, 2.8, 2.9 |
| `extract.go` | `codegen/air/extract.rs` | One module per kernel, with what it reaches |
| `verify.go` | `Caps` in `ir`, plus checks in `codegen/air` | |
| `text/` | `codegen/air/text.rs` (`--emit=air-ll`) | For debugging and golden tests |
| `check/` + Swift helper | `tests/e2e_macos/gpu_*.rs` | Dev only: `xcrun metal -x ir`, `air-opt -S`, `air-validate`, GPU runs |
| `internal/kernels`, `testdata/kernels` (10 kernels) | `tests/air/` | The same kernels as `.obs`, with the same dispatches and expected results |

### What lowering has to bridge

All of this is handled inside `codegen-air`:

1. **Opaque vs typed pointers.** Obsidian has one `ptr` with byte offsets;
   AIR wants `float addrspace(1)*` and typed GEPs. The plan:
   - Declare each kernel pointer parameter with its `elem` type, since the descriptor needs it anyway.
   - Cast it to `i8 addrspace(N)*` once, at entry.
   - Emit every `ptr.add` as an `i8` GEP.
   - `bitcast` to the accessed type at each `load` and `store`.

   The result is valid typed-pointer IR and a direct match for Obsidian's model,
   and Apple's backend optimizes it again at load time. It is **not** the shape
   xcrun writes, which affects testing (below).
2. **No aggregates in SSA.** AIR compute doesn't need them, and group arrays are `[N x i8]` globals.
3. **Block parameters → `phi`.** Mechanical.
4. **Builtins.** The index ops become tagged kernel arguments, threaded into device functions (3.4).
5. **Scalars become buffer references** (3.3).
6. **Multi-result ops** (`div_rem`, `*.ovf_*`, `mul_wide`, `i128`) expand to
   plain arithmetic. This is written in `codegen-air` first. PTX will want the
   same expansion, and that is when it moves to `obsidian-gpu`.
7. **Traps.** GPU division by zero doesn't trap. The last `air` commit message
   mentions a zero-divisor guard, but the guard isn't in the repo; it probably
   lived in VIR's lowering. What Obsidian does here is open question 4.

### Testing

Four levels, following `air`. Each level skips where its tools are missing.

1. **Unit and golden** (always). Obsidian's own `.ll` output is checked into
   `tests/air/golden/` and compared byte for byte. Bitcode output is
   deterministic. A written `.metallib` reads back as it was built.
2. **Writer differential against `air`** (always, with Go). The same AIR model,
   written by the Go encoder and by `obj/llvm-bc`, gives identical bytes. Same
   for `.metallib`. This holds the Rust writers to the Go ones, which are
   already proven against xcrun. It compares writers, not lowering: because of
   bridge item 1, `.obs`-lowered kernels won't match `air`'s xcrun-shaped goldens.
3. **Apple's tools** (Metal toolchain). `xcrun metal -x ir` accepts our `.ll`,
   `air-opt -S` on our bitcode equals our text, and `air-validate` passes.
4. **The GPU** (a Mac with Metal). `newLibraryWithData:` loads each library, and
   each of the 10 kernels computes the same results `air`'s version does, with
   validation layers on.

This machine has Xcode 26.5 but not the Metal toolchain yet:
`xcodebuild -downloadComponent MetalToolchain`.

---

## 6. Frontend side (Vertex), briefly

From the language, the same three levels:

- `std/gpu`: the portable core (`#[kernel]`, IDs, barriers, subgroup ops,
  scoped atomics, math, `Group<T>` memory). It lowers to 3.4, and it's what
  most kernels should need.
- `std/gpu/apple`, `std/gpu/nvidia`, `std/gpu/amd`: thin wrappers over the
  vendor intrinsics, available only under the matching `cfg(target_arch)`.
  Clang does the same: `gpuintrin.h` includes `nvptxintrin.h` or
  `amdgpuintrin.h` by target.
- For single-source programs, the frontend splits the program into a host module
  (`aarch64-macos`) and a device module (`air64-macos13`). Obsidian stays at
  one module, one target. `KernelReflection` (argument index, kind, size,
  access) is what the host runtime binds buffers with.
- The host runtime (Metal through `objc_msgSend`, no deps) is a Vertex std
  package, not part of Obsidian.

---

## 7. Order of work

1. **IR foundations.**
   - `Arch::Air64`, `os_version`, `model`.
   - Space-qualified `ptr`, `F16`.
   - `kernel fn` with its parameter attributes, and `space(group)` globals.
   - The 3.4 opcodes and the `convergent` flag, with `opt` respecting it.
   - `Caps` in the verifier.

   Each change gets text, bitcode and parser round trips.
2. **`obj/llvm-bc`**, ported from `air/bitcode`. Done when it matches the Go
   writer byte for byte on all 10 of `air`'s kernels (testing level 2).
3. **`obj/metallib`** + in-crate SHA-256. Done when `.metallib` files from xcrun
   read and write back byte for byte, and its output matches `air`'s.
4. **`codegen-air`**: model, lowering, extraction, text, and the `obsidian-gpu`
   analyses it needs (`infer_spaces`, `KernelReflection`). Done when the 10
   kernels, written as `.obs`, pass testing levels 3 and 4, and their `.ll`
   is checked in as goldens.
5. **CLI and e2e**: `obsidian build k.obs --target=air64-macos13 -o k.metallib`,
   and GPU tests in `tests/e2e_macos/`.
6. **`ir/intrinsics/air.rs`**: `simdgroup_matrix`, and `texture2d` read, write and sample.
7. **PTX.** The cheap second backend, and the real test of level 1. Whatever
   has to change in levels 1 and 3 changes here, before AMD. Lowering helpers
   that turn out identical move into `obsidian-gpu` now.
8. **AMDGPU.** Real ISA: `isa/amdgpu` encoders, wave-aware regalloc,
   `s_waitcnt`, EXEC-mask CFG, and an HSA code object on `obsidian-elf`.
9. **SPIR-V** (needs a structurizer) and **DXIL** (reuses `llvm-bc`), when wanted.

---

## 8. Open questions

1. **What happens to the Go `air` repo.** Either port it into Obsidian and
   freeze the Go repo as the writer oracle (what this proposal assumes), or keep
   it as its own product for vcx's CUDA path.
2. **Element types on kernel parameters.** Does Metal accept an
   `i8 addrspace(1)*` parameter whose descriptor says `float`? If it does,
   lowering gets simpler. Test it with `air`'s `check.Run` before step 4; until
   then, declare parameters typed and cast them at entry.
3. **Graphics stages** (vertex and fragment shaders, stage I/O, render
   targets) are out of scope for v1. `air` doesn't build them yet either.
4. **Traps on the GPU.** What should `trap`, division by zero and bounds checks
   do: guard and produce a defined value, or set a flag in an error buffer the
   host checks? This is a Vertex language decision as much as an Obsidian one.
5. **iOS.** `air` keeps iOS unexported until its version rows are measured. Same here.
6. **`f64` on Apple:** a hard error for now; soft-float emulation only if a real user needs it.
7. **Math precision.** The `f32.exp`-style math ops promise the vendor's precise form, and
   those forms differ in ULP between vendors. Is that close enough to "the same
   meaning" (1.2), or does each op need a documented minimum precision?
8. **One kernel per metallib module.** xcrun does this and `air` copies it. Keep
   it, since that is the layout the oracle checks.

---

## 9. As built: milestone 1

Steps 1–5 of section 7 are implemented for AIR. Kernels written in `.obs` compile to
`.metallib` files that Metal loads and runs on an M1. The design changed in these places:

| Plan | Built | Why |
|---|---|---|
| Space-qualified pointer types (`ptr(device)` and so on) | One `ptr`. Spaces are declared at the roots: kernel parameters `ptr(device, f32, read)`, `space(group)` globals, constants, stack slots. `codegen-air` infers the rest (`spaces.rs`), and a pointer that could come from two spaces is an error. | No IR type churn, and the CPU backends are untouched. Inference stays exact while there are no pointers in memory. |
| A `convergent` bit in `InstFlags` | No new flag. `Opcode::Gpu` counts as having side effects, so `opt` neither moves nor drops it. The index queries are covered too, conservatively. | `InstFlags` has no spare bit: its high nibble holds `align_log2`. |
| One opcode per GPU operation | One `Opcode::Gpu` with a `GpuOp` subop, and `Opcode::FMath` with a `MathOp` subop (bit `0x80` = `.fast`). | Two opcodes cover the whole set and keep `Opcode` small. Every pass handles them in one arm. |
| `codegen/air/model` | The generic typed-pointer LLVM model lives in `crates/obj/llvm-bc` (model, bitstream writer, `.ll` text). `codegen-air` holds only the AIR-specific parts. | DXIL reuses it as it is. |
| `obsidian-gpu` analyses (`infer_spaces`, `KernelReflection`) | Kept inside `codegen-air` for now. | Wait for PTX before choosing what to share (rule 1.2). |
| Builtins as declared kernel parameters | `gpu.thread_id.x` and the other queries become builtin arguments automatically, passed into the device functions that use them as extra parameters. A builtin is `uint3` wherever any function reads its `.y` or `.z`, and `uint` otherwise. | Frontends never write `[[thread_position_in_grid]]`. |
| Testing levels 3–4 through `air`'s Go `check` | LLVM 23 checks every module and every per-kernel extract (`llvm-bcanalyzer`, `opt -passes=verify`, `llvm-dis`). A Swift harness (`codegen/air/tests_data/run_metal.swift`) loads each `.metallib`, builds the pipelines (Apple's backend runs over the AIR) and dispatches with expected results. | Go and xcrun's `metal` are not installed. The Metal runtime is part of macOS. |

What the lowering does (`crates/codegen/air/src/lower.rs`):

- **Pointers.** Every pointer is `i8 addrspace(N)*`. `ptr.add` is an `i8` GEP, and each load and store bitcasts to the accessed type.
- **Kernel parameters.** Buffers are declared with their element type and cast once at entry; open question 2 was left untested. Scalars are `constant T&` with `air.buffer_size` and are loaded at entry.
- **Block parameters** become `phi`s. A second edge from one block to the same target gets its own block.
- **Stack slots** become `alloca`s at the top of the entry block.
- **`trap`** is `ret void` in a kernel and `unreachable` in a device function (open question 4 stays open).
- **Shifts** take their amount modulo the width, as on the CPU targets.
- **Atomics** are relaxed `air.atomic.{global,local}.*`, with scope 2 on device memory and 1 on group memory. `cas` is `cmpxchg.weak`.
- **`mem.fence`** needs macOS 15 (`air.atomic.fence`).

Functions that no kernel reaches are left out. Not supported yet, each a clear `AirError`:

- types: `f64`, `i128`, `v128`
- results: multi-result ops other than `cas`, and functions that return more than one value
- pointers: pointers loaded from or stored to memory, `ptr.from_int`, pointer bitcasts
- calls: calls to `extern` functions, function pointers
- data: mutable non-group globals, constants that hold addresses

Still to do from section 7:

- step 1 leftovers: `F16`, `Caps`, `model`
- porting `air`'s 10 kernels as `.obs` goldens
- `tests/e2e_macos/`
- step 6 (texture and `simdgroup_matrix` intrinsics) and everything after it

CLI:

```
obsidian compile k.obs --target=air64-macos13 [-O2] [--fast-math] [--emit=metallib|air|air-ll] -o k.metallib
```

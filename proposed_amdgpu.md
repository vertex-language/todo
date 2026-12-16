# Proposed: the AMD GPU backend (`amdgpu`) for Obsidian

Written 2026-12-15. This is the third GPU backend, after Apple AIR and NVIDIA
PTX, both tested on hardware (the M1, the T4). It keeps their rule: one IR, a
portable GPU core, and vendor namespaces only for what one vendor has. The
retired `proposed_obsidian_gpu.md` called AMD "the expensive one"; this
document plans it.

References:

- `obsidian/crates/codegen/nvptx` and `codegen/air`: the two GPU backends.
  Their shared test kernels and expected results are reused here unchanged.
- `obsidian/crates/gpu`: the shared analyses (space inference, reachability,
  kernel reflection).
- `llvm-project/llvm/lib/Target/AMDGPU` (sparse checkout on the Desktop),
  `llvm/docs/AMDGPUUsage.md` (18k lines: code objects, kernel descriptor,
  initial register state, memory model per family), `llvm/test/MC/AMDGPU`
  (encoding tests).
- Homebrew LLVM 23 on this Mac (`/opt/homebrew/opt/llvm/bin`): `llc`,
  `llvm-mc`, `llvm-objdump` and `llvm-readobj` all include the `amdgpu`
  target. Every LLVM output quoted below was made with them on 2026-12-15.
- The retired `proposed_obsidian_nvptx64.md`, whose structure this follows.
- AMD's per-generation ISA guides (RDNA3, CDNA3, RDNA4) are not in the
  workspace. Facts taken from them, or from memory, are marked *(confirm)*.

Four facts shape the plan:

1. **AMD has no JIT.** AIR and PTX are formats a driver finishes compiling.
   The HIP runtime's `hipModuleLoadData` takes only a finished **code
   object**: machine code in an ELF shared object. (That is also why AMDGPU
   is the only LLVM GPU target that emits final machine code.) So Obsidian
   does everything a driver did for the other two:
   - register allocation over two register files (SGPRs and VGPRs);
   - control flow as EXEC masks;
   - `s_waitcnt` insertion;
   - hazard avoidance;
   - the per-generation instruction encodings;
   - the ELF container.
2. **No forward compatibility.** PTX for `sm_75` runs on every later NVIDIA
   GPU. AMD code runs only on the processor it was built for, or on the
   members of a **generic target** (`gfx11-generic` covers gfx1100–gfx1103
   and gfx1150–gfx1154). A program has to carry one code object per family
   it supports.
3. **Two register files, and uniformity decides between them.** A value that
   is the same in every lane of a wave lives in an SGPR and is computed by
   the scalar ALU. A value that differs per lane lives in a VGPR. A
   divergence analysis decides which, and Obsidian has none yet.
4. **The hardware does not interlock memory.** A load's result can't be read
   until an `s_waitcnt` says it has arrived. Some instruction pairs need
   `s_nop`s between them. Get this wrong and the kernel gives wrong answers
   now and then, with no fault. The testing plan (8) is built around this
   risk.

---

## 1. What changes in the IR

As with PTX: target plumbing and a capability column, no new portable ops.

### 1.1 Target

```
target arch=amdgpu, os=amdhsa, abi=none, gpu=gfx1100, wave=32, co=5
target amdgpu-gfx1100                 ; shorthand: wave32 on RDNA, wave64 on GCN/CDNA, co=5
target amdgpu-gfx11-generic           ; generic target, needs co=6
```

| Item | Change | Notes |
| --- | --- | --- |
| `Arch::AmdGpu` | exists | already counted by `is_gpu()`, already in `.obsbc` tags |
| `Os::AmdHsa` | new | |
| `ObjFormat::Hsaco` | new | an ELF code object |
| `Target.gpu` | reused | holds the `EF_AMDGPU_MACH_*` value: `0x41` gfx1100, `0x4c` gfx942, `0x48` gfx1200, `0x54` gfx11-generic… This one number covers `gfx90a`'s letter and the generic targets, and it goes straight into `e_flags`. The name table comes from `llvm/include/llvm/BinaryFormat/ELF.h`. |
| `Target.features` | reused | `AmdGpuFeatures`: wave64, `xnack` and `sramecc` (each `any`/`on`/`off`), `cumode`. Written `wave=64` and `features="+xnack,+cumode"` in text. *(Built this way instead of a new `gpu_flags` field: `features` is already in `.obsbc`.)* |
| `Target.os_version` | reused | the **code object version ceiling** (5 or 6): the deployment limit, as the PTX ISA version is for `nvptx64`. Written `co=` in text. |
| `Target::amdgpu(gfx, flags, co)` | new | |
| `.obsbc` | unchanged | new `Os` and `ObjFormat` tags only |

- **Code object version.** v5 by default, for the widest runtime support; v6
  only where needed, which is the generic targets (open question 2). LLVM 23
  writes v6 by default (`.amdhsa_code_object_version 6`, ELF ABI version 4).
  Which ROCm release first loads v6 and generic targets is *(confirm)*.
- **Wave size.** RDNA (gfx10+) runs wave32 or wave64. The default is wave32,
  so `gpu.subgroup_size` is 32 as on Metal and CUDA, and the shared test
  suite's expected results carry over. CDNA and GCN (gfx9) are wave64 only.

### 1.2 Capabilities

| | air64 | nvptx64 | amdgpu v1 |
| --- | --- | --- | --- |
| `f64` | ✗ | ✓ | ✓ (slow on RDNA *(confirm rate)*) |
| `i64` atomics | ✗ | ✓ | ✓ |
| atomic orders | relaxed | all | all, per the memory model tables (4.3) |
| generic pointers | ✗ | ✓ | ✓ flat addressing |
| device-function calls | ✓, no recursion | ✓ | ✓ **by inlining only** (open question 4) |
| recursion, `call.indirect` | ✗ | ✓ | ✗ in v1 |
| `mem.fence` | macOS 15+ | ✓ | ✓ |
| `trap` | `ret` | `trap;` | `s_trap 2` (open question 6); `ThreadExit` ends the lane (4.1) |
| `stack.alloc_dyn` | ✗ | ✓ | ✗ in v1 |
| `asm` | ✗ | ✓ | ✗ in v1: it needs an assembler, which comes after the encoders |
| `i128` | ✗ | pairs | pairs (4 VGPRs) |
| `v128` and smaller vectors | ✗ | ✓ | ✓ scalarized into 32-bit registers; `f16x2` uses packed `v_pk_*` |
| `ptr(group)` kernel parameters | any | one | one (3.3) |
| `call.unwind`, TLS, `va_*` | ✗ | ✗ | ✗ |

---

## 2. Processors

Encodings change at each family, so each family is its own table in
`isa/amdgpu`. The first family is the one we can get test hardware for
(open question 1).

| Family | Processors | Wave | Generic target | Why it matters |
| --- | --- | --- | --- | --- |
| **GFX11 (RDNA3, 3.5)** | gfx1100 (RX 7900), gfx1101, gfx1102, gfx1150/1151 (APUs) | 32 (64 allowed) | `gfx11-generic` | **proposed first.** Consumer cards ROCm supports on Linux *(confirm list)*. wave32 matches the other two backends. |
| GFX9.4 (CDNA3) | gfx942 (MI300), gfx950 (MI350) | 64 | `gfx9-4-generic` | Datacenter GPUs and what cloud providers rent. GFX9 encodings, its own memory model (`sc0`/`sc1`/`nt` bits). |
| GFX12 (RDNA4) | gfx1200, gfx1201 (RX 9070) | 32 (64 allowed) | `gfx12-generic` | New encodings again (`VGLOBAL`…). The wait counters split into `s_wait_loadcnt`, `s_wait_storecnt`, `s_wait_kmcnt`, `s_wait_dscnt`… Workgroup IDs move to `ttmp9`/`ttmp7`. |
| GFX10.3 (RDNA2) | gfx1030… | 32 (64 allowed) | `gfx10-3-generic` | Later, if wanted. |
| GFX9.0a (CDNA2) | gfx90a (MI200) | 64 | — | Later. |

For the same `vector_add`, with LLVM's default kernel inputs (no
`amdgpu-no-*` attributes), `llc` shows how much moves between families:

| Processor | Kernarg pointer | Workgroup ID X | Work-item IDs |
| --- | --- | --- | --- |
| gfx900 | `s[8:9]` (after a 4-SGPR private segment buffer) | `s14` | one VGPR each |
| gfx942 | `s[4:5]` (architected flat scratch, no buffer) | `s8` | packed in `v0`, 10 bits each |
| gfx1100 | `s[4:5]` | `s13` (padded, see 3.4) | packed in `v0` |
| gfx1200 | `s[4:5]` | `ttmp9` | packed in `v0` |

**Members of one family differ too.** A generic target is what every member
can run, and `AMDGPUUsage.md` lists what that costs for `gfx11-generic`:

- gfx1100 and gfx1102 have a bug that needs at least 16 SGPRs set up at
  wave start, so the generic target assumes it too (3.4);
- gfx1100, gfx1101 and gfx1151 have more VGPRs than the other members, so a
  generic object can't use them all *(confirm: occupancy granularity only,
  or also the per-wave limit)*;
- some hazard workarounds apply to only some members, and the generic target
  takes all of them.

So the GFX11 tables carry per-processor flags, and a generic target is the
union of its members' restrictions.

---

## 3. Kernels and memory

### 3.1 The code object

Checked against `llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 -filetype=obj`,
read back with `llvm-readobj`:

- **ELF header.** ELF64 little-endian, `e_machine = EM_AMDGPU (0xE0)`,
  `EI_OSABI = ELFOSABI_AMDGPU_HSA (0x40)`, `EI_ABIVERSION` = 3 for v5 or 4
  for v6. `e_flags` is the mach value, plus the xnack and sramecc fields
  (`0x300`, `0xc00`), plus the generic version in bits 24–31 (v6 only).
- **Per kernel, two symbols.** `vector_add` is `STT_FUNC` in `.text`, its
  entry aligned to 256 bytes. `vector_add.kd` is `STT_OBJECT` in `.rodata`:
  the 64-byte **kernel descriptor**, aligned to 64.
- **The kernel descriptor** (`AMDHSAKernelDescriptor.h`):
  - `group_segment_fixed_size`, `private_segment_fixed_size`, `kernarg_size`;
  - `kernel_code_entry_byte_offset`, the signed distance from the
    descriptor to the entry;
  - `compute_pgm_rsrc1`, `rsrc2` and `rsrc3`, which hold:
    - VGPR and SGPR block counts;
    - float modes, IEEE mode and DX10 clamp;
    - which system SGPRs and VGPRs to set up;
    - WGP mode;
  - `kernel_code_properties`, which says which user SGPRs to set up and
    the wave size.

  `llvm-objdump -d -j .rodata` decodes a descriptor back into `.amdhsa_*`
  directives, so ours can be read and compared field by field.
- **Metadata.** One `NT_AMDGPU_METADATA` note, owner `AMDGPU`, in
  MessagePack. It has:
  - `amdhsa.version` `[1, 2]` and `amdhsa.target`
    (`amdgcn-amd-amdhsa-unknown-gfx1100`, as `llc` 23 writes it);
  - per kernel: `.args` (name, offset, size, `value_kind`, address space),
    `.kernarg_segment_size` and alignment, `.group_segment_fixed_size`,
    `.private_segment_fixed_size`, `.sgpr_count`, `.vgpr_count`,
    `.wavefront_size`, `.max_flat_workgroup_size`, `.symbol` (`name.kd`).

  A no_std MessagePack writer (maps, arrays, strings, ints, bools) is about
  200 lines.
- **Shared object, not `.o`.** `llc` writes a relocatable object, and
  `ld.lld -shared` turns it into the loadable code object. Obsidian writes
  the `ET_DYN` file directly. *(As built: `obsidian-hsaco` has its own small
  writer rather than extending `emit_shared_elf`, as `obsidian-metallib` does
  for Metal. A code object has no imports, PLT or GOT, which is most of what
  `emit_shared_elf` handles.)* It needs:
  - `PT_LOAD` segments;
  - `.dynsym`, `.dynstr`, a hash table and `.dynamic`;
  - `PT_NOTE`.

  `.text` uses PC-relative `s_getpc_b64` addressing to globals, which is
  resolved when the file is written. So a module needs no dynamic
  relocations, except for data initialized with pointers
  (`R_AMDGPU_RELATIVE64`).

  The section and segment set comes from reading `lld`'s source
  (`Writer.cpp`, `SyntheticSections.cpp`, `Driver.cpp`):
  - sections `.note`, `.dynsym`, `.gnu.hash`, `.hash` (`lld` writes both
    hash tables unless told otherwise), `.dynstr`, `.rodata`, then `.text`,
    then `.dynamic` and `.relro_padding`;
  - program headers `PHDR`, three `LOAD`s (R, R+X, R+W), `DYNAMIC`,
    `GNU_RELRO`, `GNU_STACK`, `NOTE`;
  - each segment starts on a new page at the same offset within the page.

  *(Checked against `ld.lld` 23.1.7 for `vector_add`, code object v5 and v6:
  the ELF header, all eight program headers, every loaded section's header,
  and every byte up to the end of `.dynamic` are identical. `lld` also keeps
  an empty `.AMDGPU.gpr_maximums` and a `.comment`, which nothing loads.)*

  `llc` 23 defaults to code object **v6**, not v5. We keep v5 as the default
  (1.1), because older ROCm runtimes don't load v6; whether to follow LLVM is
  open question 10.

### 3.2 Kernel parameters: the kernarg segment

`hipModuleLaunchKernel` copies the arguments into one buffer, the kernarg
segment, at the offsets the metadata gives. The kernel reads them with
scalar loads (`s_load_b32 s3, s[0:1], 0x18`) from the kernarg pointer that
the hardware puts in user SGPRs.

| `.obs` parameter | Kernarg slot | `value_kind` | Access |
| --- | --- | --- | --- |
| `%n: i32` | 4 bytes at its natural alignment | `by_value` | `s_load_b32`: uniform, in an SGPR |
| `ptr(device, f32[, read])` | 8 bytes | `global_buffer`, `.address_space: global` | `global_load_b32` on the address |
| `ptr(const, f32)` | 8 bytes | `global_buffer`, `.is_const: true` *(confirm field)* | `s_load` when the address is uniform, otherwise `global_load` |
| `ptr(group, f32)` | none | — | dynamic LDS: it starts at the static group size, rounded up (3.3) |

- **Hidden arguments** follow the explicit ones at 8-byte alignment, in code
  object v5's fixed layout. Relative to their start:
  - `hidden_block_count_x/y/z` at +0, +4, +8;
  - `hidden_group_size_x/y/z` (16-bit) at +12;
  - `hidden_remainder_x/y/z` at +18.

  We use LLVM's layout byte for byte, because it is the one the HIP runtime
  is tested against. Whether a kernel may declare only the hidden arguments
  it reads, and a `kernarg_size` smaller than LLVM's 288, is *(confirm)*.
  Until then, write what LLVM writes.
- **`max_threads(N)`** becomes `.max_flat_workgroup_size`. When it is absent
  the default is 1024, which also sets how many VGPRs a kernel may use.

### 3.3 Address spaces and group memory

| `MemSpace` | AMDGPU space (LLVM addrspace) | Instructions |
| --- | --- | --- |
| `Device` | global (1) | `global_load_*` / `global_store_*` / `global_atomic_*`, with an SGPR base where uniform |
| `Group` | LDS (3), 32-bit offsets | `ds_load_*` / `ds_store_*` / `ds_add_rtn_*` |
| `Const` | constant (4) | `s_load_*` when uniform, otherwise `global_load_*` |
| `Private` | private (5) | `scratch_load_*` / `scratch_store_*`, architected flat scratch on gfx942 and gfx11+ |
| generic, or two spaces | flat (0) | `flat_*`. Turning an LDS or private address into a flat one takes the aperture: `src_shared_base` / `src_private_base` as the high half, and null stays null. |

- `obsidian-gpu`'s space inference with `Conflict::Generic`, as on PTX.
- **`space(group)` globals** get fixed LDS offsets per kernel, counting only
  the globals that kernel reaches. They are summed into
  `group_segment_fixed_size`.
- **One `ptr(group)` parameter**, as on CUDA: HIP gives a launch one dynamic
  LDS size. Its address is the static size rounded up to 16, a constant at
  compile time.

### 3.4 Thread and group IDs

Unlike PTX, these are not special registers that can be read anywhere. The
hardware puts them in SGPRs and VGPRs when the wave starts, and only the ones
the kernel's descriptor asks for. Device functions are inlined in v1, so
they never need passing down.

| `gpu.*` | AMDGPU |
| --- | --- |
| `local_id.{x,y,z}` | `v0` bits 0–9, 10–19 and 20–29 on gfx11, gfx12 and gfx90a+ ("packed work-item IDs"). Older parts get one VGPR each. Enable only the dimensions used. |
| `group_id.{x,y,z}` | system SGPRs after the user SGPRs; `ttmp9` / `ttmp7` on gfx12 |
| `group_size.{x,y,z}` | `hidden_group_size_*` (u16) from the kernarg segment. For a partial last group, `hidden_remainder_*`, unless the module promises whole groups (a uniform-work-group-size flag) |
| `grid_groups.{x,y,z}` | `hidden_block_count_*` |
| `thread_id.{x,y,z}` | `group_id * group_size + local_id`: one `v_mad_u64_u32`, as in 4.7 (`v_mad_u32_u24` only when both factors are known to fit in 24 bits) |
| `local_index` | `x + size_x * (y + size_y * z)` |
| `lane_id` | `v_mbcnt_lo_u32_b32 v, -1, 0`, plus `v_mbcnt_hi_u32_b32` in wave64 |
| `subgroup_size` | 32 or 64, a constant per module |
| `subgroup_id` | `local_index >> 5`, or `>> 6` in wave64 |
| `subgroups` | `(group size + wave − 1) / wave` |

**The SGPR layout is dense** (`AMDGPUUsage.md`, "Initial Kernel Execution
State"). The enabled user SGPRs come first, in a fixed order, then the system
SGPRs. With only the kernarg pointer enabled, the pointer is in `s[0:1]` and
workgroup ID X in `s2`. `llc` confirms this on gfx1101, gfx1103 and gfx1150
(`.amdhsa_user_sgpr_count 2`).

**One exception: the init16 bug.** On gfx1100, gfx1102 and `gfx11-generic`
in wave32, the hardware needs at least 16 user and system SGPRs enabled
(`FeatureUserSGPRInit16Bug` in `GCNFeatures.td`: "Bug requiring at least 16
user+system SGPRs to be enabled"). `SITargetLowering::allocateSystemSGPRs`
pads the user SGPRs with unused ones until the total reaches 16. That is why
`llc` reports `.amdhsa_user_sgpr_count 13` on gfx1100 and reads the group ID
from `s13`: 2 kernarg SGPRs, 11 padding, then workgroup IDs X, Y and Z. Our
kernel setup applies the same rule from a per-processor flag.

---

## 4. Lowering

### 4.1 Divergence and control flow

This is the part with no PTX equivalent.

- **Divergence analysis** (new in `obsidian-gpu`, shared). A value is
  **divergent** in any of these cases:
  - it depends on `local_id`, `thread_id`, `lane_id` or `local_index`;
  - it is loaded through a divergent address;
  - it is the result of an atomic, or of an unknown call;
  - it is a block parameter where a divergent branch rejoins (sync
    dependence);
  - it is live out of a loop whose exit is divergent (temporal divergence).

  Everything else is **uniform**: kernel arguments, group IDs and sizes,
  constants, and arithmetic on those. These are the rules of LLVM's
  `GenericUniformityAnalysis`.
- **Uniform branches** stay branches: `s_cmp_*` sets SCC, then
  `s_cbranch_scc0/1`.
- **Divergent branches become EXEC masks.**
  - if/else: `v_cmp` into a lane mask, `s_and_saveexec_b32`, and
    `s_cbranch_execz` past the region when no lane takes it. At the join,
    `s_or_b32 exec_lo, exec_lo, saved`.
  - loops: a break mask built with `s_andn2_b32`, and `s_cbranch_execnz`
    back while any lane is still looping.

  This needs the divergent part of the CFG to be **structured**. Obsidian IR
  is arbitrary SSA with `br_table`, so a **structurizer** joins
  `obsidian-gpu`: LLVM's `StructurizeCFG` approach, applied only to
  divergent regions. Vertex's MIR is nearly structured already. Early
  returns, `break` and `?` are what it has to fix. Irreducible CFGs are an
  error in v1. The SPIR-V backend will need the same structurizer.
- **`ThreadExit`** (the reason added in `0fa26b0`) becomes a branch to one
  unified exit block. That clears the lane from EXEC on the way, as LLVM's
  `AMDGPUUnifyDivergentExitNodes` does.

### 4.2 Registers

- **Instruction selection writes machine instructions on virtual registers**
  of two classes, SGPR and VGPR, by divergence. Then the EXEC lowering
  linearizes the CFG.
- **Registers are allocated on the linearized CFG, not the IR's.** Both sides
  of a divergent if/else run, one after the other. A VGPR used only in the
  `else` side is therefore live through the `then` side. Linear scan over the
  linearized blocks gets this right for free. `obsidian-regalloc` is built
  around CPU ABIs, so this is a new, smaller allocator in `codegen/amdgpu`.
  Liveness code may be shared.
- **Tuples.** 64-bit values are register pairs: SGPR pairs even-aligned,
  VGPR pairs even-aligned on gfx90a+. `s_load_b128` and `v_mad_u64_u32` want
  aligned tuples.
- **The constant bus.** A VALU instruction may read at most one SGPR or
  literal on gfx9, and two on gfx10+. The selector copies the extras into
  VGPRs.
- **Occupancy.** The VGPR count sets how many waves fit on a SIMD, so the
  allocator minimizes the highest register used, not just spills. The
  counts go into `rsrc1` and the metadata.
- **No spilling in v1.** Running out is an error naming the kernel. 256
  VGPRs and 106 SGPRs per wave are far more than the test kernels need.
  Spilling comes later (open question 7): VGPRs to scratch, SGPRs into VGPR
  lanes (`v_writelane_b32`).

### 4.3 Arithmetic, memory and atomics

| Obsidian | AMDGPU |
| --- | --- |
| uniform `i32` `add`, `and`, `shl`, `icmp`… | SALU: `s_add_u32`, `s_and_b32`, `s_lshl_b32`, `s_cmp_lt_u32` |
| divergent `i32` | VALU: `v_add_nc_u32`, `v_and_b32`, `v_lshlrev_b32` (operands reversed), `v_cmp_gt_u32` |
| `i64` add | `v_add_co_u32` + `v_add_co_ci_u32`; `s_add_u32` + `s_addc_u32` |
| `mul`, `mul_wide` | `v_mul_lo_u32`, `v_mul_hi_u32`, `v_mad_u64_u32` |
| `i32` `div`, `rem` | no hardware divide: the `f32`-reciprocal sequence from `AMDGPUCodeGenPrepare::expandDivRem32` |
| `i64` `div`, `rem` | inline long division in v1 |
| `f32` `add`, `mul`, `fma` | `v_add_f32`, `v_mul_f32`, `v_fma_f32` |
| `f32.div` | IEEE: `v_div_scale_f32` ×2, `v_rcp_f32`, `fma` refinement, `v_div_fmas_f32`, `v_div_fixup_f32`, with denormals enabled around it. `.fast`: `v_rcp_f32` and a multiply. |
| `f32.sqrt` | `v_sqrt_f32` plus LLVM's correction to correct rounding; `.fast` just `v_sqrt_f32` *(confirm ulp)* |
| `f64` arithmetic, `div`, `sqrt` | `v_add_f64`, `v_fma_f64`, `v_div_scale_f64`…, `v_rsq_f64` with Newton steps |
| `f16` | in `f32`, rounded once (`v_cvt_f32_f16` / `v_cvt_f16_f32`) in v1. Native 16-bit and packed ops later (gfx11 "true16" is its own register model). |
| `bf16` | in `f32`, as on PTX `sm_75` |
| `floor`, `ceil`, `trunc`, `nearest` | `v_floor_f32`, `v_ceil_f32`, `v_trunc_f32`, `v_rndne_f32` |
| `min`, `max` | `v_min_f32` / `v_max_f32`: NaN behaviour depends on the descriptor's IEEE mode bit (open question 5) |
| `load` / `store` | `global_load_b32 v, v[a:b], off` or with an SGPR base and VGPR offset; immediate offsets fold in |
| `mem.copy`, `mem.fill` | unrolled when small, otherwise a loop |
| `stack.slot` | scratch, offset from the wave's private segment; size into `private_segment_fixed_size` |
| atomics | `global_atomic_add_u32` with the return bit; `ds_add_rtn_u32` for LDS; `f32` add native on gfx11, gfx90a and gfx942, a CAS loop elsewhere *(confirm per family)*; `nand` as a CAS loop |
| `atomic.cas` | `global_atomic_cmpswap_b32` with `{new, cmp}` in a VGPR pair (`llc` confirms the order); `ds_cmpstore_rtn_b32 addr, new, cmp` for LDS |

**The memory model is copied from tables, not invented.**
`AMDGPUUsage.md` has a section per family ("Memory Model GFX10–GFX11",
"GFX942", "GFX12"). Each lists, for every atomic order and scope, the exact
`s_waitcnt` and cache invalidates (`buffer_gl0_inv`, `buffer_gl1_inv`,
`buffer_inv sc1`, `global_inv`) to put before and after. The scope comes
from the pointer's space, as on PTX: `agent` for device memory, `workgroup`
for LDS. The code to port is `SIMemoryLegalizer.cpp` (2.6k lines),
restricted to the instructions we emit.

**One trap:** in WGP mode (the gfx10+ default), a workgroup's waves may run
on two CUs with separate L0 caches. So a *workgroup*-scope acquire on
**global** memory needs `buffer_gl0_inv`. The tables cover it. CU mode
(`cumode`) avoids it at some cost in occupancy.

### 4.4 Waits and hazards

- **`s_waitcnt` insertion** runs after register allocation, over the final
  code.
  - It keeps a scoreboard per counter: `vmcnt`, `vscnt` (stores, gfx10+),
    `lgkmcnt` (LDS, scalar loads, messages) and `expcnt`. On gfx12 the
    counters are `loadcnt`, `storecnt`, `kmcnt`, `dscnt` and the rest.
  - Before an instruction reads a register with a load outstanding, it
    waits until that load has completed.
  - Scalar loads can return out of order, so any outstanding SMEM forces
    `lgkmcnt(0)`.
  - Loop headers are iterated to a fixed point.

  `SIInsertWaitcnts.cpp` is 3.9k lines. Ours handles our instruction subset
  and the families we support.
- **Hazards.** `GCNHazardRecognizer.cpp` is 4.7k lines, mostly cases for
  instructions or parts we don't use. v1 has a table per family of the
  hazards our instruction subset can hit. Each entry names the hazard in
  `GCNHazardRecognizer` it comes from, and the fix is `s_nop N` or
  `v_nop`s.
- **What `llc` does that v1 skips** (performance only):
  - `s_delay_alu` (the pass's own header: "to avoid stalls on GFX11+");
  - `s_clause`;
  - scheduling, `SIFoldOperands`, occupancy tuning;
  - kernarg preloading into SGPRs.

### 4.5 Barriers and wave operations

- **`gpu.barrier`**:
  1. the release half of a workgroup fence for the memory flags;
  2. `s_barrier`, or `s_barrier_signal -1` then `s_barrier_wait -1` on
     gfx12;
  3. the acquire half.

  `mem_group` needs the LDS wait (`lgkmcnt(0)`, `dscnt(0)`). `mem_device`
  needs the global waits, plus the L0 invalidate in WGP mode.
- **Active lanes are EXEC.** Obsidian's subgroup ops are defined over the
  lanes active together. On AMD that is exactly the EXEC mask at that point,
  so no `activemask` read is needed.

| `gpu.*` | AMDGPU |
| --- | --- |
| `shuffle`, `.xor`, `.up`, `.down` | `ds_bpermute_b32` (address = source lane × 4; no LDS allocated, waits on `lgkmcnt`). What it returns for an inactive source lane is *(confirm)*; the IR's rule for reading an inactive lane applies. |
| `broadcast` (uniform lane) | `v_readlane_b32 s, v, lane` |
| `broadcast_first`, `is_first` | `s_ff1_i32_b32` on EXEC, then `v_readlane_b32` / compare with `lane_id` |
| `ballot` | `v_cmp_ne_u32` into an SGPR mask; zero-extended to `i64` in wave32, whole in wave64 |
| `any`, `all` | the ballot compared with 0, or with EXEC |
| `reduce.*`, `scan.*` | **one path for full and partial waves**: enable every lane (`s_or_saveexec_b32 s, -1`, "whole wave mode"), set the inactive lanes to the identity with `v_cndmask_b32`, then run a fixed tree: `ds_bpermute` in v1, DPP `row_shr` / `v_permlanex16` later. Then restore EXEC. |
| `quad.*` | DPP `quad_perm` for constant patterns; `ds_bpermute` within the quad otherwise |
| `subgroup_barrier` | nothing on wave-synchronous hardware beyond the memory waits *(confirm)* |

**The trap in whole-wave mode.** Writing a VGPR with every lane enabled
overwrites the inactive lanes' values. Those values may be live in an
enclosing divergent region. So whole-wave temporaries must not share a
register with anything live across the reduction. LLVM tracks "WWM
registers" for this. The allocator gives them registers that interfere with
everything live at that point.

The fixed tree adds in the same order for a given active mask, so `f32`
reductions are deterministic on AMD. The order still differs from Apple's and
NVIDIA's (open question 6 of the retired PTX proposal, still open).

### 4.6 Math

- **More primitives than PTX:**
  - `v_exp_f32` (2ˣ), `v_log_f32` (log₂);
  - `v_sin_f32` / `v_cos_f32`, which take revolutions (x / 2π);
  - `v_rsq_f32`, `v_rcp_f32`;
  - `v_ldexp_f32/f64`, `v_frexp_mant`, `v_frexp_exp`, `v_fract`.
- **`.fast`** maps onto those directly, as PTX's `.approx` forms do.
  `v_exp_f32` and `v_log_f32` don't take denormal inputs, so LLVM scales
  around them *(confirm)*.
- **Precise math reuses PTX's library.** `codegen/nvptx/src/math.rs` and
  `math64.rs` hold fdlibm's algorithms in `f64`, written as PTX strings. The
  retired PTX proposal said: when AMD arrives, move the library to
  `obsidian-gpu`. Do that as an **IR-to-IR expansion**: replace a `MathOp`
  by plain IR (fma, bit casts, integer ops, `f64`) before instruction
  selection. Both backends then consume it. The NVPTX tests must give the
  same results before and after the move. The `f64` cost is the same story
  as on the T4: slow on consumer GPUs, so use `.fast` where speed matters.

### 4.7 Example

`vector_add` from the shared suite, as `llc` 23 writes it for gfx1100. Only
the inputs it uses are enabled, and the `s_delay_alu` / `s_clause` hints are
removed. Ours should match this instruction for instruction, apart from
register numbers:

```
vector_add:
	s_load_b32 s2, s[0:1], 0x2c          ; hidden_group_size_x (u16)
	s_load_b32 s3, s[0:1], 0x18          ; n
	s_waitcnt lgkmcnt(0)
	s_and_b32 s2, s2, 0xffff
	v_mad_u64_u32 v[1:2], null, s13, s2, v[0:1]   ; group_id.x (s13, see 3.4) * size + local_id.x
	s_mov_b32 s2, exec_lo
	v_cmpx_gt_u32_e32 s3, v1             ; divergent if: EXEC = lanes with i < n
	s_cbranch_execz .LBB0_2
	s_load_b128 s[4:7], s[0:1], 0x0      ; a, b
	v_mov_b32_e32 v2, 0
	s_load_b64 s[0:1], s[0:1], 0x10      ; c
	v_lshlrev_b64 v[0:1], 2, v[1:2]
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v2, vcc_lo, s4, v0
	v_add_co_ci_u32_e64 v3, null, s5, v1, vcc_lo
	v_add_co_u32 v4, vcc_lo, s6, v0
	v_add_co_ci_u32_e64 v5, null, s7, v1, vcc_lo
	global_load_b32 v2, v[2:3], off
	global_load_b32 v3, v[4:5], off
	v_add_co_u32 v0, vcc_lo, s0, v0
	v_add_co_ci_u32_e64 v1, null, s1, v1, vcc_lo
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v2, v2, v3
	global_store_b32 v[0:1], v2, off
.LBB0_2:
	s_endpgm
```

Note the scalar loads of uniform kernel arguments into SGPRs, the divergent
`if` as `v_cmpx` and `s_cbranch_execz`, and the two waits. The descriptor
says 6 VGPRs and wave32.

---

## 5. Output and API

```rust
pub fn compile_module_to_hsaco(module: &ir::Module, options: &codegen_amdgpu::AmdgpuOptions)
    -> Result<codegen_amdgpu::CodeObject, codegen_amdgpu::AmdgpuError>;
// CodeObject { bytes: Vec<u8>, gfx: u8, kernels: Vec<KernelReflection> }
```

```
obsidian compile k.obs --target=amdgpu-gfx1100 [-O2] [--fast-math] [--emit=hsaco|asm] -o k.hsaco
```

- **`--emit=asm`** prints LLVM syntax, the syntax `llvm-mc` assembles and
  `llvm-objdump` prints. The tests compare in both directions (8).
- **Several processors in one file.** HIP also loads a clang offload bundle:
  a header, then one code object per target ID *(confirm that
  `hipModuleLoadData` takes it)*. The format is a small table of offsets and
  sizes. Later, and optional: Vertex can just embed one code object per
  family and choose at run time.

---

## 6. The Vertex side, briefly

The obsidian backend comes first. This is what follows in `vertex`, in the
shape of phase 2 (CUDA, `proposed_vertex_gpu.md` §16):

- **`std/rt/gpu/hip.vs`** `dlopen`s `libamdhip64.so` (Linux) or the HIP SDK's
  `amdhip64_*.dll` (Windows, RDNA only *(confirm)*). It calls:
  - `hipInit`, `hipGetDeviceProperties` (for `gcnArchName`, e.g.
    `gfx1100:sramecc-:xnack-`);
  - `hipModuleLoadData`, `hipModuleGetFunction`;
  - `hipMalloc` / `hipFree`, `hipMemcpyHtoD` / `DtoH`;
  - `hipModuleLaunchKernel`, with the kernarg buffer passed through
    `HIP_LAUNCH_PARAM_BUFFER_POINTER`;
  - `hipDeviceSynchronize`.
- **Choosing a code object.** An exact `gfx` match first, then the family's
  generic target. If neither fits, go to the next backend: there is no JIT
  to fall back on.
- **The default set to embed:** `gfx11-generic`, `gfx12-generic` and
  `gfx9-4-generic` once those families exist. That is three code objects,
  each a few KB like the PTX.
- **ROCm, not just the driver.** `libamdhip64` comes with ROCm, not with the
  kernel driver. `proposed_vertex_gpu.md` §6.2 already says so, and Vulkan
  stays the alternative.

---

## 7. Crate layout

```
crates/
├── gpu/                     obsidian-gpu, gains three passes, shared:
│   ├── divergence.rs        uniform / divergent per value (4.1); SPIR-V and PTX can use it later
│   ├── structurize.rs       structured regions for divergent control flow (4.1); SPIR-V needs it too
│   └── math/                precise math as IR → IR expansion, moved from codegen/nvptx (4.6)
├── isa/amdgpu/              obsidian-isa-amdgpu, new
│   ├── regs.rs              SGPR, VGPR, special registers (exec, vcc, m0, scc), inline constants
│   ├── enc/                 one module per encoding: sop1, sop2, sopk, sopc, sopp, smem, vop1,
│   │                        vop2, vop3, vopc, vop3p, ds, flat (global, scratch)
│   ├── gfx11.rs, gfx942.rs, gfx12.rs   opcode tables per family
│   ├── print.rs             LLVM-syntax printer
│   └── tests_data/          encoding goldens extracted from llvm/test/MC/AMDGPU (8)
├── obj/hsaco/               obsidian-hsaco, new: kernel descriptor, MessagePack metadata,
│                            the AMDGPU flavour of obsidian-elf's shared-object writer
└── codegen/amdgpu/          obsidian-codegen-amdgpu, new
    ├── target.rs            processors, families, features, code object versions
    ├── isel/                IR → machine instructions on virtual SGPR/VGPR
    ├── cfg.rs               EXEC lowering of structured divergent regions
    ├── regalloc.rs          linear scan on the linearized CFG, tuples, WWM registers
    ├── waitcnt.rs, hazards.rs, memmodel.rs
    ├── kernel.rs            prologue from the initial register state, kernarg layout, descriptor fields
    ├── tests/
    └── tests_data/          run_hip.py, cloud.sh, simulator (8)
```

| Shared | Per backend |
| --- | --- |
| space inference, reachability, reflection (exist) | thread IDs: kernel args (AIR), special registers (PTX), initial SGPR/VGPR state (AMD) |
| divergence, structurizer, math expansion (new) | registers: none (AIR, PTX), two files and an allocator (AMD) |
| the `.obs` test kernels and expected results | encodings, waits, hazards, memory model tables |

Size, for planning: AIR is about 7k lines and PTX about 8.5k. This is likely
two to three times PTX, because of the encoders, the allocator and the
waits. That is an estimate, not a measurement.

---

## 8. Testing without an AMD GPU

This Mac has no AMD GPU, and ROCm doesn't run on macOS. LLVM has no checker
for finished AMD machine code. `llvm-mc` and `llvm-objdump` check that bytes
are valid instructions. `llc -verify-machineinstrs` checks LLVM's own
internal form while `llc` runs, not an object file someone else wrote.
Nothing in LLVM looks at an object file and says "this register is read
before its load arrives".

So the plan is six levels. Five run here with no GPU. The last one needs
hardware, as the T4 did for PTX.

| Level | What | Where | Catches |
| --- | --- | --- | --- |
| 1 | **Encoding goldens.** `llvm/test/MC/AMDGPU/gfx11_asm_*.s` pair each instruction with its bytes (`// W32: v_add_co_ci_u32_e32 v5, vcc_lo, v1, v2, vcc_lo ; encoding: [0x01,0x05,0x0a,0x40]`). `gfx11_asm_vop2.s` alone has 856 of them; there are 123 `gfx11_asm_*` files, and 798 files in the directory across all families. A script extracts the pairs for every instruction we encode into a Rust table. | here, no tools at test time | wrong bit layouts and opcodes |
| 2 | **Disassembly round trip.** Every test kernel's `.text` through `llvm-objdump -d --mcpu=gfxNNNN`: no `<unknown>`, and text equal to our printer's. Then the other way: our `--emit=asm` through `llvm-mc -filetype=obj` gives the same bytes. | here (Homebrew LLVM 23, checked today) | encodings the goldens miss; printer and encoder out of step |
| 3 | **Container check.** `llvm-readobj --notes --dyn-syms -l -h` parses the file. `llvm-objdump -d -j .rodata` decodes each `.kd` into `.amdhsa_*` fields. Both are compared with what `llc` + `ld.lld` write for the same kernel from equivalent LLVM IR (the spelling reference, as `llc` was for PTX). | here (`brew install lld` for the reference) | a bad descriptor, metadata, ELF layout, kernarg offsets |
| 4 | **Static checker.** A test-only pass over our final instructions that re-checks the rules nothing else checks: <ul><li>every load result is waited on before it is read (written apart from the inserter, so the two don't share a bug);</li><li>the constant-bus limit;</li><li>registers within the descriptor's counts;</li><li>tuple alignment;</li><li>EXEC restored at every join;</li><li>hazard distances.</li></ul> | here | missing waits, hazards, bookkeeping drift |
| 5 | **Wave simulator.** A test-only model of one workgroup: <ul><li>waves of 32 or 64 lanes, with EXEC, VCC, SCC and both register files;</li><li>LDS, global memory, and the kernarg segment;</li><li>the initial registers built from **our** descriptor.</li></ul> Memory results arrive after a random delay. Reading a register whose load hasn't been waited on gives poison, so a missing `s_waitcnt` shows up as a wrong answer. It reads **LLVM's disassembly text**, not our encoder tables, so the simulator and the encoder are less likely to share a misunderstanding. The whole shared GPU suite runs in it with the same expected results as on Metal and CUDA. | here | wrong EXEC handling, register allocation, kernarg layout, waits, subgroup logic |
| 6 | **Real hardware.** `run_hip.py`, like `run_cuda.py`: standard-library Python, ctypes on `libamdhip64.so`, same arguments and output format. `cloud.sh` runs the crate's tests with `OBSIDIAN_REQUIRE_HIP=1`, so they fail rather than skip. | Linux + an AMD GPU (open question 1) | whatever the hardware disagrees with: the ISA guide read wrong, hazards we didn't know about, runtime quirks |

- **What the simulator can't prove.** It shows the code does what *we think*
  the ISA means. It can't show the hardware agrees. Levels 1–5 make the
  first hardware run short, but the backend is not "done" until level 6
  passes. That is the same rule PTX followed: ptxas was not enough, the T4
  run was.
- **An optional middle step:** gem5's GPU model runs ROCm programs in
  full-system mode for some gfx9-family GPUs *(confirm which: gfx942 is
  believed to be among them)*. It takes hours per run on a Linux x86 host.
  It is only worth setting up if hardware stays out of reach for long, and
  it doesn't cover RDNA.
- **The shared suite is still the real deliverable.** The kernels are:
  - vector add;
  - loops with device calls and stack slots;
  - group memory with a barrier and a subgroup sum;
  - atomics including `cas`;
  - subgroup ops;
  - `f16`/`bf16`, vectors and `f64` math;
  - two results.

  The same answers from three vendors are the evidence that the IR's
  portable GPU core means one thing.

---

## 9. Order of work

Each step ends with a "done when", as the PTX plan did.

1. **Shared passes in `obsidian-gpu`.**
   - Move the precise math out of `codegen/nvptx` as an IR → IR expansion.
     Done when the NVPTX lowering tests pass unchanged, and `cloud.sh` on the
     T4 still passes, the next time it is up.
   - Add the divergence analysis, with unit tests built from the rules in 4.1.
   - Add the structurizer, tested on IR: the output is structured and the
     interpreter or JIT gives the same results before and after.

   *As built:* the math is in `obsidian_gpu::math`, and both backends use it.
   - **NVPTX.** One expectation in its lowering tests changed: a load is now
     spelled `ld.global.nc.b32`, not `.u32` (the same operation). Old and new
     code gave the same bits for 73,485 results in a PTX interpreter.
     `cloud.sh` has not run on the T4 since.
   - **The structurizer** was not needed for AMD (step 6).
2. **IR target.** `Os::AmdHsa`, `ObjFormat::Hsaco`, `gpu=gfxNNNN` with the
   mach table, `wave=`, `co=`, `.obsbc` version, and the capability column in
   the verifier. Done when the `ir` GPU tests cover parse, print and bitcode
   round trips for the new targets.
3. **`isa/amdgpu`, GFX11.** Registers, the encodings listed in 7, the
   printer, the goldens script. Done when level 1 passes for every
   instruction the backend will emit.
4. **`obj/hsaco`.** Descriptor, MessagePack, `ET_DYN`. Needs `ld.lld` for
   the reference files (`brew install lld`). Done when a kernel built by
   hand with the Rust API (`s_endpgm`, then a hand-written `vector_add`)
   passes levels 2 and 3, field for field against `llc` + `ld.lld`.
5. **`codegen/amdgpu` core.**
   - instruction selection with SGPR/VGPR classes, uniform branches, EXEC
     lowering;
   - the allocator, wait insertion, the hazard table;
   - the kernel prologue and kernarg loads.

   Done when `vector_add` matches 4.7 and passes levels 2–5. The simulator
   (level 5) and the static checker (level 4) are built in this step,
   before the backend gets bigger.

   *As built:* done for GFX11 wave32.
   - **vector_add.** Written as `tests_data/vector_add.ll` writes it, it gives
     `llc`'s instructions apart from register numbers and one `v_mov` that
     `llc`'s scheduler moves between two loads. The descriptor and register
     counts are byte for byte `llc`'s. (`llc` matches only when given
     `amdgpu-no-cluster-id-*`, which enables only work-group ID X.)
   - **More kernels.** Eight more cover:
     - divergent and nested `if`/`else`;
     - uniform branches and loops;
     - selects, `i64`, narrow memory and conversions;
     - 2D IDs and boolean phis.

     All of them pass levels 2–5.
   - **Divergent control flow.** There is no structurizer yet. Divergent
     control flow must already be nested `if`/`else`, and anything else is an
     error. So is a loop with a divergent exit.
   - **Hazards.** None of LLVM's GFX11 hazard fixes apply to wave32 code
     without transcendental, VOPD or permlane instructions, so the hazard
     table is empty. The checker asserts that none of those instructions
     appear.
   - **`v_mad_u64_u32`.** LLVM's `MADIntraFwdBug` applies to gfx11: the
     destination must not overlap the sources, and the allocator keeps them
     apart.
6. **GPU semantics.** IDs and hidden arguments, group memory, barriers and
   the GFX11 memory model table, atomics, wave ops (bpermute, whole-wave
   reductions, DPP quads), `trap` and `ThreadExit`, calls by inlining. Done
   when the whole shared suite passes in the simulator.

   *As built:* done for GFX11 wave32, in the simulator. The shared kernels that
   need step 7 (division, `exp`, `half` vectors, `f64` math) are left to it.
   - **No structurizer.** Any reducible control flow works without changing
     the IR's blocks. A divergent branch that is not a nested `if`/`else`
     adds its lanes to an *entry mask* per target block. The wave visits the
     blocks in topological order and each takes its lanes from its mask. This
     covers loops left on different trips, `break`, `continue`, early returns
     and `ThreadExit`. It replaces 4.1's structurizer and unified exit block.
     SPIR-V still needs a structurizer of its own.
   - **Fuzzing.** Random reducible kernels are compared with an interpreter
     that runs one thread at a time: 200,000 pass. It found two bugs in
     this lowering, both fixed.
   - **Memory model.** `tests_data/orders.s` holds what `llc` writes for every
     atomic order in device, group and generic memory, every fence and a
     barrier (68 kernels). Ours are the same sequences. `llc` also waits for
     outstanding loads before each cache invalidate, so we do too.
   - **Shuffles and reductions** all use `ds_bpermute_b32`, the quad ones
     included. There is no DPP in the encoder yet.
   - **Traps** are LLVM's sequence for a queue with no trap handler:
     `s_trap 2`, then a message to the queue's doorbell, then a halt.
   - **A shared bug.** The inliner re-ran the calling block's code when a
     callee's entry block was a branch target. Fixed for every backend.
7. **The rest of the arithmetic.** Integer division, IEEE `f32`/`f64`
   division and sqrt, fast math, the precise math from step 1, `f16`/`bf16`,
   vectors, `i128`.

   *As built:* done for GFX11 wave32, in the simulator.
   - **Tests.** Every operation runs on every type and vector shape against
     Rust, bit for bit, and the 16-bit floats on all 65,536 values. The GPU
     kernels for math, halves and vectors moved to `gpu/tests_data`, so NVPTX
     and AMD share them. Random chains of these operations are compared too:
     1.5 million kernels pass, after fixes for the four bugs they found.
   - **Division** is AMD's `div_scale`/`div_fmas`/`div_fixup` sequence, with one
     more step for `f64` than LLVM writes. In the simulator, LLVM's sequence
     rounds some subnormal quotients that are exact ties wrongly.
   - **Constant tables** sit in `.rodata` behind the descriptors, and code
     reaches them relative to the program counter.
   - **Shared bugs.** Constant folding in the IR builder and the optimizer used
     64 or 32 bits whatever the type, so some narrow shifts and `i128`
     constants came out wrong on every backend. Fixed, with tests.
   - **A step 6 bug.** The offset in `ptr.sym @group_var, offset=n` was ignored.
     Fixed, with a test.
   - **Left alone.** NVPTX rounds a `bf16` `fma` twice, which is wrong for some
     ties. x86 takes run-time `i8`/`i16` shift amounts modulo 32, not modulo
     the width.
   - **For step 9** (checked since, all three hold). Assumptions of the simulator:
     `v_rcp` for a divisor whose fraction is all ones, `v_div_scale` when the
     quotient and the reciprocal are both subnormal, and that `v_div_fmas`
     rounds a subnormal quotient once.
8. **Wiring.** `compile_module_to_hsaco`, the CLI's
   `--target=amdgpu-gfx1100 --emit=hsaco|asm`, `tests/gpu.rs`.
   *As built:* done, with `compile_module_to_hsaco_opt` too. `tests/gpu.rs`
   compiles for gfx1100, gfx1201 and both generic targets, and LLVM reads the
   result. The generic code objects have not been loaded on a card yet.
   `obsidian build` now refuses every GPU target with an error, where it
   used to panic.
9. **Level 6.** `run_hip.py` and `cloud.sh` on rented GFX11 hardware. Fix
   what it finds, and record it in an "As built" section here.
   *As built:* done on two rented machines with ROCm 7.2.1 under WSL2: first
   GFX12 on an RX 9070 XT (`gfx1201`), then GFX11 on an RX 7900 XTX (`gfx1100`).
   - The tests write their kernels to a file, `run_hip.py` runs them on the
     card, and the tests then judge the card's buffers. There is no Rust on
     the card's side, and no `cloud.sh` step yet.
   - All test kernels pass: the shared suite, the arithmetic tables and 12,000
     random kernels on each card.
   - **One compiler bug, on GFX11.** `min` and `max` of a signaling NaN and a
     number gave NaN. In IEEE mode, LLVM's default, `v_min` and `v_max` do
     that. Kernels now run with that mode off, the simulator insists on it,
     and the tables try signaling NaNs.
   - Tests that changed:
     group sizes over 1024, and two checks that missing synchronization
     *must* go wrong, which a real GPU doesn't promise.
   - A one-off stress run compared 50 to 60 billion results per card with the
     x86 host and found none wrong: `f32` `sqrt`, division by five constants and
     conversion to `f16`, `bf16` and `i64` on every `f32` value, and 0.3 to 1
     billion random or near-tie inputs each for `f32` and `f64` division,
     `f64` `sqrt`, the other conversions, and `i32` and `i64` division.
   - A trap is not reported. On GFX12 the launch, the wait and the next launch
     all succeed, and stores the wave had not made are missing. On GFX11 the
     wait never returns, and the same goes for LLVM's own `llvm.trap`. Killing
     the process frees the card. WSL2 installs no trap handler, which is the
     likely cause. To check on a plain Linux machine, since a failed bounds
     check must be neither silent nor a hang.
   - The three division assumptions hold, and the two cards agree bit for bit
     on 161,152 probes. `v_div_scale` judges by exponents
     alone, and the simulator now has the card's limits. LLVM's `f64` sequence
     gave a wrong result on the card for 1,302 of 30,000 subnormal quotients
     at or next to a tie.
10. **Second family:** gfx942 (wave64, GFX9 encodings, the CDNA3 memory
    model), then GFX12, then the generic targets. Each adds an opcode table, a
    hazard table and a memory model table. The lowering stays the same.
    *As built:* GFX12 came first, for the card of step 9. Instruction selection
    keeps GFX11's names, and `emit` renames them. Waits, cache invalidates,
    barriers, work-group IDs and the one hazard (a vector instruction reading
    an SGPR that was rewritten) are GFX12's own, and the order of every atomic,
    fence and barrier matches `llc`. gfx942 and the generic targets are open.
11. **Vertex** (6), once one family runs on hardware.
12. **`ir/intrinsics/amdgpu.rs`** (the IR's vendor level): WMMA (gfx11,
    gfx12), MFMA (gfx9.4), DPP and `permlane` directly, LDS DMA. These are
    what `gpu/hip` and the tensor package's MFMA path need.

---

## 10. Open questions

1. **Which family first, and on what hardware?** The encoder tables are
   written per family, so this decides step 3. There are two choices:
   - **gfx1100**: a rented RX 7900 instance, or a used RDNA3 card. It is
     wave32 like the other two backends, consumer hardware, and on ROCm's
     Linux support list. It also has the init16 bug (3.4), so the padded
     SGPR layout gets tested on hardware from the start.
   - **gfx942**: MI300X on AMD's developer cloud or another provider
     *(confirm availability and price)*. It is wave64, which tests
     `subgroup_size = 64` against the shared suite early.

   The proposal says gfx1100. Either way, levels 1–5 come first, and the
   hardware is needed only from step 9.
2. **Code object v5 or v6 by default.** v5 loads on more ROCm releases, and
   v6 is needed for generic targets. Proposed: v5 for exact processors, v6
   only for `-generic`.
3. **wave32 or wave64 on RDNA.** wave32 is proposed. But kernels that assume
   32 lanes break on CDNA, so Vertex must never treat `subgroup_size` as a
   constant across targets.
4. **Calls.** v1 inlines every device function and rejects recursion and
   indirect calls. That matches AIR and covers Vertex today. The AMDGPU call
   ABI comes later, when something needs it: arguments in `v0`–`v31`,
   `s_swappc_b64`, callee-saved VGPRs, a stack pointer in an SGPR.
5. **Denormals, IEEE mode and `min`/`max`.** `llc` writes `float_denorm_mode
   3` (keep `f32` denormals), `ieee_mode 1` and `dx10_clamp 1` for gfx1100.
   IEEE mode changes how `v_min_f32` treats NaNs. This is open question 7 of
   the retired PTX proposal again. Decide it once in
   `docs/instruct_table.md`, and every backend sets its bits to match.
6. **`trap`.** `s_trap 2` is what LLVM uses. It aborts the queue, and HIP
   reports an error. Whether the process can use the GPU afterwards (unlike
   CUDA's sticky error) is *(confirm on hardware)*. `ThreadExit` avoids the
   trap entirely (4.1).
7. **Spilling.** An error in v1. Big kernels from the tensor package may
   need it soon after, so it is the first thing after step 9.
8. **Shared structurizer.** *(AMD turned out not to need one: step 6.)*
   Rule 1.2 of the retired
   `proposed_obsidian_gpu.md` says lowering is written per backend first. A
   structurizer is a CFG transform, not a spelling, and SPIR-V needs the same
   one. Proposed: shared from the start.
9. **Not taking the shortcut.** We could write AMDGPU-flavoured LLVM bitcode
   with the existing `llvm-bc` crate. `libamd_comgr`, which ships with the
   HIP runtime, would then compile it at run time. That would get kernels
   running sooner. But it makes LLVM a runtime dependency, puts codegen
   quality in comgr's hands, and doesn't build the backend `TODO.md` lists
   (`obsidian-isa-amdgpu`). Proposed: no. This is recorded so the choice is
   deliberate.
10. **Default code object version.** `llc` 23 writes v6 unless told
    otherwise; we default to v5. v6 changes only `EI_ABIVERSION` (4) for a
    named processor like gfx1100, and is required for generic targets.
    The question is which ROCm releases still in use reject v6 *(confirm)*.
    Proposed: keep v5 as the default until then, `co=6` on request.

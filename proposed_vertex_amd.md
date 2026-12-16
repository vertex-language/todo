# Proposed: AMD GPUs in Vertex

Written 2026-12-15 against vertex `6ee3832` (0.1.2), updated 2026-12-16 after
Obsidian gained block copy on AMD and the MI300 family (obsidian `2eb738b`). A
brainstorm with a recommendation for each choice, not a settled design. It
picks up where `proposed_amdgpu.md` §6 ("The Vertex side, briefly") stops.

Obsidian now compiles kernels for three AMD families, and its tests pass on a
card of each: RDNA3 (RX 7900 XTX), RDNA4 (RX 9070 XT) and CDNA3 (Instinct
MI325X). This is how Vertex gets there.

The goal: this program doesn't change, and neither does the command.

```vertex
package main
import "gpu"

kernel func double(xs: &mut [float32]) {
    let i = gpu.index()
    if i < xs.len() { xs[i] = xs[i] * 2.0 }
}

func main() -> gpu.Result<()> {
    println("on {}", gpu.Device.default()?.name())
    var xs = vec[1.0f32, 2.0, 3.0]
    double.launchBlocking(xs.len(), (&mut xs,))?
    println("{:?}", xs)
    Ok(())
}
```

```
$ vertex run .
on Apple M1                 # a Mac, today
on Tesla T4                 # Linux with NVIDIA, today
on AMD Radeon RX 9070 XT    # Linux with AMD, this proposal
on AMD Instinct MI325X      # an AMD data-center GPU, this proposal
on CPU fallback             # no GPU, today
```

**In short**

- A Linux build carries the kernels in several forms: PTX for NVIDIA, machine
  code for three AMD families, and x86-64 for the CPU. The same executable
  works on any of those machines. The choice is made when it runs.
- Building never looks at the GPU in the machine. Running does.
- Most of it already works. All 31 kernels in `tests/gpu` compile for every AMD
  family in `-O` builds. Debug builds are short by one kernel on RDNA and two
  on MI300, for want of register spilling (§2). The work is in the runtime and
  in three places where vsc assumes one GPU kind per operating system (§4).

Marks used below: **measured** means tried for this document; *(confirm)*
means believed but not checked.

---

## 1. What `vertex run` does

### 1.1 Building

```
vertex run .                     (on x86-64 Linux)
  └─ vsc
       ├─ parse, type check, borrow check          once
       ├─ MIR, find the kernels                    once
       ├─ host code            → obsidian → x86-64 ────────┐
       └─ the kernels, lowered again for each:             │
            nvptx64            → PTX text                  │ embedded,
            amdgpu gfx11       → .hsaco machine code  NEW  │ read-only
            amdgpu gfx12       → .hsaco machine code  NEW  │
            amdgpu gfx9-4      → .hsaco machine code  NEW  │
            host CPU           → x86-64 functions          │
                                                           └→ one executable
```

This is the pipeline of `proposed_vertex_gpu.md` §6.1 with three more modules.
There are no new flags, and no ROCm, HIP SDK or LLVM is needed to build.

**Why AMD needs a module per family and NVIDIA one.** PTX is an assembly
language the NVIDIA driver compiles for the card it finds. AMD's driver has no
such step: a `.hsaco` is finished machine code, and each family encodes
instructions differently. Within a family, a *generic* target runs on every
chip:

| Module | Runs on | Lanes per subgroup |
| --- | --- | --- |
| `gfx11-generic` | RX 7600–7900 XTX; Radeon 780M and Strix Halo laptops | 32 |
| `gfx12-generic` | RX 9060 XT, 9070, 9070 XT | 32 |
| `gfx9-4-generic` | Instinct MI300A, MI300X, MI325X; MI350 and MI355X *(confirm: tried on an MI325X only)* | 64 |

Older cards (RX 6000 and before, MI200 and before) get the CPU until Obsidian
has their families.

### 1.2 Running

Nothing GPU-related happens until the program first touches `gpu`. Then, once
per process:

```
VERTEX_GPU set? ── yes → only that one; if it can't be used, an error
      │ no
      ▼
Linux:  1. CUDA   dlopen libcuda.so.1       → cuInit  → at least one device?
        2. HIP    dlopen libamdhip64.so     → hipInit → a device whose chip
                                                        we have code for?
        3. CPU    always works
macOS:  1. Metal  2. CPU                    (as today)
```

Then the first launch on AMD:

1. Read the chip name (`gfx1201`), and pick the module: `gfx11xx` →
   `gfx11-generic`, `gfx12xx` → `gfx12-generic`, `gfx942` and `gfx950` →
   `gfx9-4-generic`.
2. `hipModuleLoadData` with the embedded bytes. No files, no compiling.
3. `hipModuleGetFunction` with the kernel's name.
4. Copy slices in, launch, wait, read the error record, copy slices out: the
   same steps as CUDA, one for one (§5.1).

**The order.** CUDA first, so that every Linux machine that works today keeps
doing exactly what it does. A machine with both kinds of card sets
`VERTEX_GPU=hip` to use the AMD one.

### 1.3 Where `name()` comes from

| Call | Metal | CUDA | HIP | CPU |
| --- | --- | --- | --- | --- |
| `name()` | `MTLDevice.name` | `cuDeviceGetName` | `hipDeviceGetName` | `"CPU fallback"` |
| `backend()` | `Metal` | `Cuda` | `Hip` (already in the enum) | `Cpu` |
| `limits().maxGroupSize` | 1024 | from the driver | 1024 | 1024 |
| `limits().subgroupSize` | 32 | 32 | 32 on RDNA, 64 on MI300 | 32 |

`hipDeviceGetName` returned `AMD Radeon RX 7900 XTX`, `AMD Radeon RX 9070 XT`
and `AMD Instinct MI325X` on the three test cards (measured). On this Mac the
example prints `on Apple M1` today, and `on CPU fallback` with `VERTEX_GPU=cpu`
(measured).

On HIP, `subgroupSize` is the size we compile for, not the card's `warpSize`:
RDNA can also run 64 lanes, but Obsidian builds its RDNA modules for 32.

Without `VERTEX_GPU`, `Device.default()?` doesn't fail on a machine without a
GPU: it returns the CPU device. That stays.

`Device.default()` must not depend on the program having kernels: the example
would name the card even if `double` were deleted. So a device counts as usable
if *Vertex knows its family*, not if this program embeds a module for it.

---

## 2. What already works (measured)

A throwaway copy of vsc, linked to the local Obsidian, lowered the kernels of
every `tests/gpu/*.vs` once more for each AMD family. Nothing ran on a card:
this shows that they compile. The sizes are of `-O` builds, in KB of 1,000
bytes.

| Test | Kernels | PTX | gfx11 | gfx12 | gfx9-4 |
| --- | --- | --- | --- | --- | --- |
| `assoc` | 2 | 8.6 | 8.0 | 8.1 | 8.5 |
| `generic` | 4 | 11.4 | 11.5 | 11.6 | 12.2 |
| `device_async` | 5 | 14.2 | 13.8 | 13.9 | 14.4 |
| `panic` | 6 | 16.3 | 15.6 | 16.2 | 16.7 |
| `group` | 2 | 20.7 | 9.8 | 10.5 | 10.6 |
| `cpu_fallback` | 3 | 32.7 | 14.3 | 15.3 | 15.7 |
| `math` | 1 | 41.8 | 24.8 | 25.1 | 26.7 |
| `launch` | 5 | 24.0 | 15.4 | 15.9 | 16.1 |
| `gemm` | 3 | 41.8 | 16.7 | 18.6 | 18.1 |

- **Compiling.** All 31 kernels compile for all three families in `-O`
  builds. In debug builds, `gemmFast` (3,561 lines of IR) runs out of scalar
  registers on every family, and on MI300 so does `gemmPortable`. MI300 has
  fewer scalar registers (102 against 106), and its 64-lane masks take two
  each. The AMD back end can't spill yet. `vertex run` builds debug by
  default, so those kernels would run on the CPU there until spilling lands
  (§4.3). Block copies (`total`, `vecs`, `gemmFast`) compile since Obsidian
  gained them on AMD.
- **On cards.** Obsidian's own AMD tests pass on an RX 7900 XTX and an
  RX 9070 XT (ROCm 7.2.1, WSL2) and on an Instinct MI325X (ROCm 7, native
  Linux). Every family was tried from its generic module and from the chip's
  own, with the same results. On the MI325X, 40,000 random kernels also gave
  the simulator's results exactly. No kernel built by vsc has run on a card
  yet.
- **Build time:** about 0.3 to 9 ms per module (`gemm` is the slowest). It
  won't be noticed.
- **Size:** the three AMD modules together come to 1.3 to 3 times the PTX in
  these tests. A code object has a fixed cost of a few KB, so a tiny program
  pays more: the example above adds 13.5 KB for AMD against 2.5 KB of PTX.
  They compress about three to seven times if size ever matters.
- **Panic sites** get the same numbers in the AMD and PTX modules, so one
  table serves both.

---

## 3. Panics and bounds checks

This looked like the biggest risk, because AMD traps behave badly. Under WSL2
neither Radeon reports one: the RX 9070 XT reports success with stores
missing, and on the RX 7900 XTX the program waits forever. On native Linux
(the MI325X) a trap is reported, but harshly: the runtime aborts the queue
with `HSA_STATUS_ERROR_EXCEPTION`, and the process ends (measured).

It turns out Vertex doesn't use traps for this. A failed check writes
`[claimed, site, x, y, z]` to a small buffer with an atomic exchange and ends
its thread; the host reads the buffer after the launch. In the AMD code this
becomes ordinary stores and a branch (measured: no trap instruction in any
compiled `panic.vs` kernel). `Err(gpu.Error.Panic { … })` should therefore
work on AMD as it does on Metal and CUDA. **It has not run on a card yet, and
`tests/gpu/panic.vs` is the first test to run there.**

One trap does survive, on paths the compiler believes can't be reached
(`trap unreachable`, left in one compiled test, `group.vs`). If one were ever
taken, a GFX11 card under WSL2 would hang and a native Linux machine would end
the program. Ending the thread there instead costs nothing.

An endless loop in a kernel is a different matter: nothing stops it, on any
backend. Out of scope here.

---

## 4. What changes in vsc

vsc assumes one GPU kind per operating system in three places. Linux will now
have two.

### 4.1 Building the modules (`vsc_codegen_obsidian/src/device.rs`)

`build` has an `if os == "linux"` that makes PTX. Beside it, for each AMD
family: `lower(tcx, &kernels, target)`, then
`obsidian::codegen_amdgpu::compile`. `DeviceModules` gains
`hip: Vec<(family, bytes)>`. The throwaway copy of §2 is this loop, and took
about 25 lines.

How std sees them: one intrinsic, `gpu_kernel_module_hip()`, returning one
blob with a small header (count, then family, offset and size for each). A new
family then changes no signatures. `KernelInfo` gains `hip: &static [uint8]`
beside `metal` and `cuda`.

*Alternative:* AMD's own "offload bundle" format, where HIP picks the module
itself. It saves choosing, but we need the chip's name anyway for messages, and
HIP's error for "no match" is a bare code.

### 4.2 `@cfg(gpu = "cuda")` would pick the wrong code: must fix

On Linux, vsc keeps `@cfg(gpu = "cuda")` and `@cfg(gpu = "cpu")` statements and
turns them into `if !gpuIsCpuBackend()` / `if gpuIsCpuBackend()`. That is a
yes/no question, and AMD is a third answer. Left alone, an AMD module contains
the **CUDA** branch (measured, with a kernel like `whichBackend` from
`gemm.vs`: it compiles without a word and would answer "cuda"). Kernels that
use CUDA's matrix instructions would carry those too.

- Replace the yes/no intrinsic with `gpuTarget() -> uint`, folded to a constant
  when each module is lowered.
- `host_gpu_cfgs` (`vsc_expand/src/config.rs`) returns a list of targets
  instead of one hardware target. A statement true for all of them stays
  unconditional; one true for none is stripped; anything else becomes a test
  on `gpuTarget()`.
- The folding in `device_check.rs`, `collector.rs`, `uniformity.rs`, `base.rs`
  and `cpu_kernel.rs` compares against the tag.
- AMD's `gpuArch` is `"gfx11"`, `"gfx12"` or `"gfx9-4"`. These are modules of
  one backend, so the tag has to cover the pair (backend, arch).
- **To decide while building it:** `@cfg` on *imports and items*
  (`@cfg(gpu = "cuda") import cuda from "gpu/cuda"`) is checked once, before
  any module exists, so it must keep an item if *any* target wants it.

Related: `gemmFast` has a branch for CUDA, Metal and the CPU, and no `else`. On
AMD it would compile to a kernel that computes nothing. The test needs a
portable branch (`@cfg(not(any(gpu = "cuda", gpu = "metal", gpu = "cpu")))`),
and so does any package written the same way (`tensor`, to check). A warning
when a kernel has `@cfg(gpu = …)` branches and none applies to a module being
built would catch it.

This is the fiddliest change, and it has to come first: without it, AMD can be
wrong without saying so.

### 4.3 A kernel one GPU can't run must not stop the build

Today a kernel that fails the check for the machine's GPU is an error. NVIDIA
allows recursion, calls through function values and inline PTX; AMD allows none
of them. If that stayed an error, programs that build today would stop building
because of a card their author doesn't have.

| Kernel | What happens |
| --- | --- |
| Fails for AMD, works for NVIDIA | A warning naming the line and the reason; left out of the AMD modules; on an AMD machine it runs on the CPU |
| Fails for NVIDIA | An error, as today |
| Obsidian can't compile it for one family (too many registers: no spilling yet) | Left out of that family's module only, with a warning. Today's `fatal` is too strong |

`proposed_vertex_gpu.md` §6.4 already decided this ("a kernel that fails a check
for one target is left out of that target's module"); with one GPU kind per OS
it never mattered.

It needs a **per-kernel, per-family** answer to "is it in there?". Today
`hwHasKernelBlob` asks whether the *program* has a module. An empty entry for
that family in the kernel's `KernelInfo` does it.

`device_check.rs` gains a row: `amdgpu` has `float64`; no recursion, no
indirect calls, no inline `asm`.

### 4.4 Subgroups of 64 lanes

MI300 runs 64 lanes per subgroup; every other target runs 32. Vertex's API is
ready for it: `subgroup.ballot` returns a `uint64`, and `gpu.subgroupSize()`
is asked when the kernel runs. Code that assumes 32 is not:

- `tests/gpu/cpu_fallback.vs` `mixedSubgroupBarrier` expects a group of 64
  threads to hold two subgroups. On MI300 it holds one, `slot[1]` is never
  written, and the expected output would be wrong. The test should launch 128
  threads, or test `gpu.subgroups() > 1`.
- Other code that sizes arrays or loops by 32 (in `tensor` and the docs, to
  check).

### 4.5 Small ones

- `common.rs`, `vsc_target`, `vsc_session`: the `amdgpu-…` triples, so that
  `vsc --target amdgpu-gfx12-generic --crate-type cdylib kernels.vs` writes a
  `.hsaco`, as `nvptx64` writes a `.ptx`. Obsidian's own CLI already takes
  `amdgpu-gfx1100`, `-gfx1201`, `-gfx942` and the three generic names.
- `-Z dump-device-modules` writes the `.hsaco` and its assembly too. (Its `.obs`
  files repeat label names such as `assert_fail`, so they can't be read back
  in. Worth numbering them.)
- The extra inlining PTX gets isn't needed: the AMD back end inlines all calls.

---

## 5. What changes in std

### 5.1 `std/rt/gpu/hip.vs`

HIP's driver API was made to look like CUDA's, so this is mostly `cuda.vs`
with other names. Obsidian's test runner already drives the same calls on all
three cards.

| CUDA | HIP | Difference |
| --- | --- | --- |
| `cuInit`, `cuDeviceGetCount`, `cuDeviceGetName` | `hipInit`, `hipGetDeviceCount`, `hipDeviceGetName` | |
| `cuDeviceGetAttribute` | `hipGetDevicePropertiesR0600` | See below |
| `cuDevicePrimaryCtxRetain`, `cuCtxSetCurrent` | `hipSetDevice` | No contexts; the device is set per thread |
| `cuModuleLoadData`, `cuModuleGetFunction` | the same | Takes machine code |
| `cuFuncGetAttribute` (largest group) | `hipFuncGetAttribute` | |
| `cuMemAlloc_v2`, `cuMemcpyHtoD_v2`, … | `hipMalloc`, `hipMemcpyHtoD`, … | No `_v2` names |
| `cuLaunchKernel` | `hipModuleLaunchKernel` | Same argument list, so the argument packing is shared |
| `cuStream*`, `cuEvent*` | `hipStream*`, `hipEvent*` | |

- **Arguments.** `proposed_amdgpu.md` §6 planned to build AMD's argument buffer
  by hand. There's no need: passing an array of pointers, as for CUDA, works
  with Obsidian's metadata (it is how every test ran on all three cards).
- **Finding the library.** Try `libamdhip64.so.7`, `libamdhip64.so.6`,
  `libamdhip64.so`, then the same names in `/opt/rocm/lib`. ROCm often isn't
  on the loader's path. It wasn't on any of our test machines, and on the
  MI325X (PyTorch's ROCm image) there was no `/opt/rocm` at all: ROCm came as
  a Python package, under `site-packages/_rocm_sdk_core/lib`. Honouring
  `ROCM_PATH`, and saying in `vertex gpu` where we looked, covers such setups
  without searching every Python install.
- **The chip's name** is only in a struct of 1,472 bytes, at byte 1,160
  (`gcnArchName`), with `integrated` at 396. Both offsets are identical in AMD's
  headers for ROCm 6.4 and 7.1, and the `R0600` in the function's name marks
  that layout. Allocate more than it needs, and treat anything not starting with
  `gfx` as "unknown chip". The name can carry suffixes
  (`gfx942:sramecc+:xnack-`): cut at the `:`.
- **Launch limits.** HIP wants groups × group size below 2³² on each axis, and
  groups of at most 1,024 threads. The CUDA limit of 65,535 groups in `y` and
  `z` doesn't apply.
- **Waiting.** Create events with `hipEventBlockingSync`, so that the waiting
  thread sleeps instead of spinning *(confirm it keeps the timing
  `elapsedSince` needs)*.

### 5.2 Two backends on one OS (`gpu.vs`)

`gpu.vs` picks its backend with `@cfg(target_os = …)`: on Linux every `hw…`
function *is* the CUDA one. That becomes a choice at run time.

**Recommended: one hardware backend per process.** The first use picks CUDA or
HIP and remembers it; `hw…` functions branch on that. `gpu.devices()` lists that
backend's cards and the CPU.

*Alternative: both at once*, so that one program can use an NVIDIA and an AMD
card together. Queue and event handles would need a backend tag (the CPU
already uses the top bit), and handle `0`, "the default queue", would have to
stop meaning CUDA. This is a rare machine. The first option doesn't block it.

Remembering the choice also fixes something small: every launch on the default
queue now builds a whole `DeviceDesc`, name string included, only to see whether
a GPU exists.

### 5.3 Choosing the card

With several AMD devices, the default is the first one that:

1. has a family we have code for;
2. is not integrated, if there's a choice (many Ryzen desktops have a small
   Radeon beside the real card, and HIP may list it first);
3. has the most memory.

If the only supported GPU is integrated, use it. `HIP_VISIBLE_DEVICES` works
as it does for every HIP program. Data-center machines often have eight
identical MI300s; the first is the default, and `gpu.devices()` lists them all.

CUDA today always uses device 0, and an allocation on `gpu.devices()[1]` goes to
device 0 without a word. HIP should do it properly from the start: set the
device before each call, and one default queue per card.

### 5.4 A CPU launch must refuse GPU buffers

When a kernel isn't in the GPU's module, the runtime runs it on the CPU. If one
of its arguments is a `gpu.Buffer` on the card, the CPU code reads the GPU
address as a pointer to one of its own objects: a crash at best. Nobody hits it
today, since a program has either all its kernels on the GPU or none. §4.3 makes
it reachable, so `launch` must return
`Error.Unsupported("`k` isn't built for this GPU, and its buffer is on the GPU")`.
Copying the buffer over and back can come later.

---

## 6. When the GPU isn't used, say why

Falling back to the CPU quietly is right for a program and bad for its author:
"why is this slow?" On AMD there are more reasons than on NVIDIA, because the
kernel driver comes with Linux but the HIP library doesn't. Two things:

**`vertex gpu`**, a command that tries every backend and explains:

```
$ vertex gpu
CUDA    not found      libcuda.so.1 isn't installed (no NVIDIA driver)
HIP     ready          AMD Radeon RX 9070 XT, gfx1201, 16 GB, ROCm 7.2
        skipped        AMD Radeon Graphics, gfx1036: RDNA2 isn't supported
CPU     ready          16 threads

Programs will use: AMD Radeon RX 9070 XT (HIP)
```

| What it finds | What it says |
| --- | --- |
| An AMD card, but no `libamdhip64` | Which package to install on this distribution, and where it looked |
| `/dev/kfd` exists but can't be opened | Add yourself to the `render` and `video` groups, then log in again |
| WSL2: `/dev/dxg` and no `/dev/kfd` | Needs ROCm's WSL library, and `HSA_ENABLE_DXG_DETECTION=1` |
| A chip without code | Its family, and that the CPU will be used |

It is a small Vertex program using std's own detection, so it can't disagree
with what programs do.

**`VERTEX_GPU=hip` explains itself.** Forcing a backend that isn't there gives
`Error: NoDevice` today. It should carry the same reason.

---

## 7. What people need on their machine

This answers the note "make sure end users know what should be on the machine".
It belongs in the README and on the website, and `vertex gpu` checks it.

| GPU | To run Vertex programs | To build them |
| --- | --- | --- |
| Apple | Nothing: Metal is in macOS | Nothing more (no Xcode for the kernels) |
| NVIDIA, Turing (RTX 20, GTX 16, T4) or newer | The NVIDIA driver. No CUDA toolkit | Nothing more |
| AMD RX 7000, RX 9000 | The HIP runtime from ROCm. No HIP SDK or compiler | Nothing more |
| AMD Instinct MI300, MI325X | The HIP runtime, which these machines nearly always have already | Nothing more |
| None, or anything else | Nothing: the CPU runs the kernels | Nothing more |

For AMD on Linux:

- **Ubuntu 26.04:** ROCm 7.1 is in Ubuntu's own archive: `sudo apt install rocm`,
  or only the HIP runtime *(confirm the small package's name)*.
- **Ubuntu 24.04:** add AMD's repository (`repo.radeon.com/rocm/apt`), then
  `sudo apt install hip-runtime-amd`. It was all the Radeon test machines
  needed. The distribution's own package is too old for these cards
  *(confirm)*.
- **Minimum ROCm version:** ROCm 7 loads all three generic modules: 7.2.1 on
  both Radeons, and the ROCm 7 of PyTorch's ROCm image on the MI325X
  (measured). Whether ROCm 6 loads them is untried *(confirm before promising
  it)*.

**Windows** comes after Linux, for both vendors: `cuda.vs` is Linux-only, and
vsc builds no GPU module for Windows. The HIP library there is `amdhip64_6.dll`
or similar, named by version; whether the normal Radeon driver installs it is
to be confirmed.

---

## 8. Order of work

| Step | What | Done when |
| --- | --- | --- |
| 0 | Obsidian: block copy on AMD; generic modules on cards; MI300; pushed | **Done** (obsidian `999a38c`, `3079eea`, `2eb738b`) |
| 1 | vsc: `gpuTarget()` in place of the yes/no test (§4.2) | No change in behaviour; all of today's tests pass |
| 2 | vsc: build and embed the three AMD modules; leave out what can't compile (§4.1, §4.3); fix 32-lane assumptions in the tests (§4.4) | Linux programs carry them; nothing uses them yet |
| 3 | std: `hip.vs` and choosing at run time (§5) | `tests/gpu/*.vs` print their `.stdout` on an RX 9070 XT, an RX 7900 XTX and an MI300-family card, `panic.vs` first |
| 4 | `vertex gpu`, reasons for falling back, the install page (§6, §7) | A fresh machine gets from "not found" to "ready" by following it |
| 5 | Register spilling in Obsidian, so debug builds keep every kernel on the GPU | `gemmFast` and `gemmPortable` compile in debug builds |
| 6 | `gpu/hip` package (matrix instructions on RDNA and MI300), Windows | Separate proposals |

Steps 1 and 2 can be tested without a card. Step 3 needs the cards for a day or
two; the test programs and their expected output exist already. A VM needs only
the HIP runtime, Rust and the source, which is quicker to set up there than to
upload builds to.

**In the way:** x86-64 Linux programs built with `--release` crash in
`Buffer.downloadBlocking` (`TODO.md`). It is host code, so it will hit AMD
exactly as it hit the T4. Fix it before step 3, or only debug builds can be
tested.

---

## 9. Decisions

| # | Question | Recommendation |
| --- | --- | --- |
| 1 | Put AMD code in every Linux program by default? | Yes. A few KB and a few ms, and "works on any machine" is the point. An opt-out (`vertex build --gpu=cuda,cpu`) can wait until someone asks |
| 2 | Include MI300 (`gfx9-4-generic`) in that by default? | Yes. It costs about 5 KB more, and the machines that have these cards are where GPU programs run longest |
| 3 | A machine with NVIDIA and AMD: which is the default? | NVIDIA, so nothing that works today changes. `VERTEX_GPU=hip` for the other |
| 4 | Both vendors in one process? | Not at first (§5.2) |
| 5 | A kernel AMD can't run: error or warning? | Warning, and it runs on the CPU there (§4.3) |
| 6 | Use an integrated Radeon by default when it's the only one? | Yes. It shares the system's memory, so check that it beats the CPU on something real before promising it |
| 7 | Is the command `vertex gpu`? | Yes; `vertex doctor` if it should grow beyond GPUs |

---

## Sources

- The code: `library/std/src/rt/gpu/{gpu,cuda,cpu}.vs`,
  `library/core/src/gpu/{gpu,launch}.vs`, `library/core/src/gpu/subgroup/subgroup.vs`,
  `compiler/vsc_codegen_obsidian/src/device.rs`,
  `compiler/vsc_expand/src/config.rs`,
  `compiler/vsc_monomorphize/src/device_check.rs`.
- Obsidian's AMD back end and its results on cards:
  `crates/codegen/amdgpu/README.md`.
- AMD's `hip_runtime_api.h`, tags `rocm-6.4.0` and `rocm-7.1.0`
  ([ROCm/hip](https://github.com/ROCm/hip)): struct layout and launch limits.
- Generic targets:
  [AMD's page on code portability](https://rocm.docs.amd.com/projects/llvm-project/en/docs-7.2.1/conceptual/code-portability.html);
  the chips `gfx9-4-generic` covers, from LLVM's `GCNProcessors.td`.
- ROCm in Ubuntu 26.04:
  [Canonical's announcement](https://canonical.com/blog/2026/06/03/amd-rocm-on-ubuntu).
- The DLL's name on Windows:
  [AMD's HIP SDK page](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-6.4.2/).

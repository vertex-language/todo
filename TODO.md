# TODO

Notes from 2026-12-17, after `llm` first ran Qwen3-0.6B and `tensor` was sped up on
Metal, followed by two older entries. Measured on an Apple M1 with vertex 0.2.0. The
designs are in `proposed_nn.md` and `proposed_llm.md`.

**Where it stands.** Qwen3-0.6B in BF16 writes 26 tokens per second on Metal and reads
prompts at about 420. Its scores are within 7e-5 of PyTorch's. Nothing has run on CUDA
or AMD since these changes.

**What I'd do next, in order:**

1. Fix the two compiler bugs below. They're silent, and probably small.
2. Quantized weights: the 4-bit file is 397 MB instead of 1.2 GB, and larger models
   don't fit without them.
3. Many launches per command buffer, for speed.
4. Tiled attention, for long prompts.

## Vertex compiler: two bugs that give wrong results

Neither gives an error, and both happen in ordinary programs, not only in kernels.

**Functions that differ only in a constant get mixed up** when they're passed as values:

```vertex
func n<const R: uint>() -> uint { R }
func call<F: Fn() -> uint>(f: F) -> uint { f() }
func main() { println("{} {}", call(n<2>), call(n<4>)) }   // prints "4 4"
```

So do kernels: launching `rows<2>` and then `rows<4>` runs `rows<2>` twice.

- [ ] `compiler/vsc_symbol_mangling/src/lib.rs`, `hash_ty`: the `FnDef | Closure` arm
  hashes type arguments and skips `GenericArg::Const`, so both get one symbol. Hash the
  constants with `hash_const`, and check the other arms.

**`&dyn Fn` with three arguments gets garbage.** Two arguments work; with references it
crashes:

```vertex
func call3(f: &dyn Fn(int, int, int) -> int) -> int { f(1, 20, 300) }
func main() {
    let k = 4000
    println("{}", call3(&func(a: int, b: int, c: int) -> int { a + b + c + k }))
    // 18513676032, not 4321
}
```

- [ ] Find the cause. A guess: how the argument tuple is passed once it's larger than two
  words (`compiler/vsc_codegen_obsidian/src/callee.rs`, `abi.rs`).
- [ ] Test 0 to 6 arguments through `dyn Fn`, `FnMut` and `FnOnce`.

## `tensor`: quantized weights

- [ ] `QTensor`: ggml blocks and a shape. Q8_0, Q4_0, Q4_K and Q6_K first; a Q4_K_M
  file mixes the last two (`proposed_nn.md` §3, row 5).
- [ ] `linear` over them, with the same two shapes as now: pairs of outputs for one
  token, tiles for prompts. `grouped.vs` is the place to start, and llama.cpp's
  `mul_mv.metal` and `mul_mm.metal` show the block formats.
- [ ] Check against PyTorch or llama.cpp with the pinned `Qwen3-0.6B` GGUF.

## std: many launches per command buffer

Each launch makes its own command buffer, encoder and error buffer. 535 launches of a
trivial kernel take 20 ms even when sent together, and a token takes about 535 launches
and 38 ms. llama.cpp puts about 256 operations in one command buffer.

- [ ] `library/std/src/rt/gpu/metal.vs`, `encodeAndCommit`: keep a buffer open, and
  commit it after N launches, or when the host reads or waits. Commit early, so that the
  GPU isn't idle while the CPU encodes.
- [ ] One error record per launch, from a pool, so that a panic still names its kernel.
- [ ] Alternatively or as well, fewer launches per layer, by fusing more in `nn`.

## `tensor`: smaller things

- [ ] **Tiled `sdpa`.** It takes 7.4 ms of the roughly 21 ms per layer for 256 tokens,
  and grows with the number of keys. Each query reads every key again.
- [ ] **Run the tests on CUDA and AMD.** They now use the grouped kernels, which have
  only run on Metal. Their prompts have no tiled path yet.
- [ ] **Faster CPU fallback.** About 5 tokens per second. Reading through pointers made
  `linear` about 10% faster in a test, and isn't in.
- [ ] **`float16` tiles** would be 25% faster, but round `x`. Perhaps as an option.

## Obsidian and the GPU compiler

All of these have workarounds in `tensor`.

- [ ] **Struct parameters are copied into every thread.** A kernel that takes a 152-byte
  struct by value gets it in constant memory, then copies it to its stack, which took
  longer than the kernel's work (about 2.6 ms for 786,432 values and two structs). Read it in
  place when nothing writes to it or takes its address elsewhere. `tensor` passes
  `&Layout` instead.
- [ ] **A function can't take pointers to two kinds of memory.** If one kernel calls
  `offsetOf` on a copy and another on device memory, the Metal build fails with "this
  target has no generic pointers". Make one copy of the function per kind.
- [ ] **`gpu.barrier()` in a helper function** that a kernel calls fails at link time,
  with an undefined symbol. Support it, or report it in the compiler.
- [ ] **Lane-by-lane vector conversion**, such as `bfloat16x4` to `float32x4`. Today each
  lane is converted by hand.

## `vertex`: relative paths in `patch`

`patch { tensor { path = "../tensor" } }` in `llm/vs.mod` fails, because the path is
also looked up from inside the downloaded copy of `nn`. An absolute path works.

- [ ] Resolve patch paths from the module that has the `patch`.

## `llm`

- [ ] Llama, Gemma and Phi, each in its own folder under `arch/`.
- [ ] Models split over several GGUF files, and safetensors.

## x86-64 Linux: optimized programs crash in `Buffer.downloadBlocking`

Found on 2026-12-14 while testing the `tensor` package on the T4 VM
(vertex 02a03a0, obsidian bf635b3). The VM has since been deleted.

**What happens.** A program built for x86-64 Linux at `-O2` (what
`--release` uses) dies with `SIGILL` (exit 132) when it calls
`gpu.Buffer.downloadBlocking`. It dies on the CPU fallback
(`VERTEX_GPU=cpu`) and on CUDA alike, so it's host code, not the GPU.

**Smallest repro** (as a module, `vertex run . --release`, or
`vsc -C opt-level=2 main.vs`):

```vertex
package main
import "gpu"
func main() {
    let dev = gpu.Device.default().unwrap()
    let b = dev.zeros<float32>(6).unwrap()
    println("start")
    println("ok {}", b.downloadBlocking().unwrap().len())   // never prints
}
```

**What's known.**

| Build | Result |
| --- | --- |
| x86-64 Linux, `-C opt-level=0` or `1` | works |
| x86-64 Linux, `opt-level=2`, `3`, `s`, `z` | `SIGILL` |
| arm64 macOS, `-O` | works (whole vertex suite and `tensor --release`) |
| x86-64 macOS, Windows | untested (no Rosetta on the M1) |

- The kernel logs `trap invalid opcode` at an address *inside* an instruction
  of an unrelated function (`core.fmt.f2d`, `mov 0xc0(%rsp),%eax`), and no
  branch in the binary targets it. Something returned or jumped through a
  corrupted address: stack corruption, not a bad opcode.
- `downloadBlocking` (`std/src/gpu/buffer.vs`) makes a `Vec<T>` with
  capacity, calls `rtDownloadBuffer(...)?` to copy into its pointer, then
  `setLen`, and returns `Result<Vec<T>, gpu.Error>`. Suspects: the frame or
  return slot of that `Result` (a large enum: `gpu.Error` has `String`
  payloads), or a pass that moves the `Vec`'s stores across the call that
  writes through its pointer.
- `-O1` runs obsidian's `Basic` pipeline; `-O2` adds the full one (two
  inlining rounds at `Default`/`Aggressive`, then SROA, LICM, memopt and the
  rest). One of those passes, or the x86 backend on what they produce, is
  the bug.

**Steps.**

- [ ] Get an x86-64 Linux machine: a CPU-only VM is enough (no GPU needed,
  `VERTEX_GPU=cpu` reproduces it), or a container.
- [ ] Add a way to skip single passes in `opt::optimize_module` (an env
  var such as `OBSIDIAN_SKIP_PASSES=sroa,licm`) and find the pass whose
  absence makes the repro pass.
- [ ] Compare that pass's output for `downloadBlocking` against `-O1`'s and
  find the miscompiled frame or memory op; fix it in obsidian.
- [ ] Add the repro as a test that builds at `-O` and runs on x86-64 (the
  obsidian x86 backend tests, and `tests/gpu` under `--release` on Linux).
- [ ] Re-run `tensor`'s tests with `--release` on Linux (they crash today on
  the first test, `creation`, which reads a tensor back).

## `vertex run FILE.vs --release` doesn't optimize

`vertex run main.vs --release` calls vsc without `-O` (logged:
`--module-name main --module-type bin -o /tmp/vertex-run/<pid>/main main.vs`),
while `vertex run . --release` passes `-O`. A single-file "release" run is a
debug build, which hid the crash above at first.

- [ ] Pass `-O` for single files too (`src/tools/vertex/src`, the
  single-file run path), and add a CLI test that checks the flag.

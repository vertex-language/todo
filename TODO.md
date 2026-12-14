# TODO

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

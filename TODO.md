# TODO

Ordered from easiest to hardest. Compiler speed figures are in
`compiler_speed.md`.

## Obsidian's linker (`proposed_obsidian_ld.md`)

Phases 0 and 1 are on `main` and pushed: obsidian 4463e06, vertex 4055d6f,
which pins it. What's left, in order:

- [x] **Merge the branches.** Fast-forwarded and pushed; the branches are
  deleted.
- [x] **Make it the macOS default**, with `-C link-self-contained=no` as the
  way back. Vertex 21a6634: per-target `self_contained_linker` in
  `vsc_target/src/spec/mod.rs`.
- [x] **Note the fallback.** Same commit: a static library, `-C linker` or
  `-C link-arg` sends the link to `ld` with a note. `=no` gives no note.
  The CLI test checks both.
- [x] **`__unwind_info` (arm64).** obsidian 4463e06. The in-process link has the backend's unwind records in memory,
  so it didn't need to wait for compact unwind in objects. It uses FRAME
  and FRAMELESS encodings, and DWARF FDEs in `__eh_frame` for frames that
  save x19–x28. `_Unwind_Backtrace` walked 0 frames before; now it walks
  all of them to `main`. vertex 4055d6f pins it and adds
  `tests/link-macos/backtrace.vs`.
- [ ] **`__unwind_info` on x86_64.** Its unwind record can't tell rbp
  pushed as a callee-saved register from an rbp frame (only dynamic
  allocas set one). The record needs a flag for that first.
- [ ] **Unwind info through `ld`** (`=no`, static libraries). The object
  writer drops the unwind records, so Apple `ld`'s output has none. Write
  `__compact_unwind` (or `__eh_frame`) into objects.
- [x] **Linking speed at scale.** obsidian 74b9cd4: `merge_artifacts`
  looks names up in maps. scale_400 link step at 40 units: 255 ms -> 23 ms.
  The output is byte-identical.
  `link_with_archives` still rescans for unresolved symbols after each
  member it pulls; that is quadratic in archive size, but vsc doesn't use it.
- [x] **`-O` with more than one codegen unit doesn't link.** Vertex
  38a6a15. Each unit ran whole-program LTO and
  hid everything but `main`; now only a single unit does. A CLI test
  covers 1, 2 and 4 units.
- [ ] **Phase 2: Linux glibc.**
  - Generated `_start`.
  - `libc.so.6`/`libm.so.6` imports, from checked-in symbol lists.
  - `PT_TLS`, `.eh_frame` and `PT_GNU_STACK`.
  - Linux CI.
- [ ] **Phase 3: Windows.**
  - Generated `mainCRTStartup`.
  - Imports from checked-in lists and the SDK's import libraries.
  - The TLS directory and `.pdata`/`.xdata`.
  - Windows CI.
- [ ] **Phase 4: foreign objects.** Read C objects completely: COMDAT
  groups, init arrays, and arbitrary sections. This unlocks C static
  libraries, compiler-rt and musl's `libc.a`. It is the largest change to
  obsidian's core.
- [ ] **Phase 5: debug info.** macOS debug map or dSYM, DWARF in Linux
  executables, and Windows PDB.
- [ ] **Standalone `obsidian-ld` binary** (after phase 4). A front end in
  `crates/cli`, named `ld64.obsidian`, `ld.obsidian` or
  `obsidian-link.exe`.

## Hard: backend or compiler-wide work

- [ ] **Parallel code generation (vsc's side).** Obsidian's part is in
  (vertex c56ad9c: obsidian 40388b2 with `parallel`). Tried on vsc's side,
  kept on the local branch `wip/parallel-lowering` (not pushed): `TyCtxt` is
  `Sync` (sharded query caches and interners behind a spin lock), a large
  crate is split into one codegen unit per core, lowered on threads and
  merged back into one Obsidian module. scale_400, best of 20: 616 ms
  before, 652 ms with the locks alone, 617 ms split and merged, 576 ms split
  without merging (no inlining across units). Two threads lower only 1.3x
  faster than one, with no duplicated work: contention on shared tables and
  malloc, and half the cores are efficiency cores. To make it pay: per-thread
  front caches for queries and interning, no locking while single-threaded
  (rustc switches its locks on only in parallel mode), and a merge that moves
  functions instead of cloning them (55 ms now).
- [ ] **Incremental compilation.** Reuse the previous compile's work after a
  small edit, as rustc does. Not needed to match rustc yet: vsc's full
  rebuild of scale_400 (0.62s) beats rustc's incremental one (0.77–0.92s).
  It matters for much larger programs. Design: `incremental.md`, in the workspace (not in this repo).
  - Step 1 done on vertex's local branch `incremental` (e588618, not
    pushed): `vsc -C incremental=DIR` keeps each codegen unit's object and
    links it again while the unit's code is unchanged. Units are split by
    source position, and keyed by the crate's interface (source with
    ordinary bodies cut out) plus each item's body text and position.
    scale_400, best of 8: full 620 ms. Incremental: empty cache 635,
    unchanged 451, body edited in place 456, line inserted mid-file 488,
    struct changed 635. `./x test` passes, including a new CLI test that
    edits across units and compares with full builds.
  - Next: `vertex build` passes `-C incremental`. Then front-end reuse
    (cached MIR per body, keyed by def path), which is about 240 ms more
    of a body edit. Then an interface fingerprint that ignores comments
    and blank lines between functions.

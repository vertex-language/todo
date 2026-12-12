# Compiler speed: vsc against rustc

Measured 2026-12-09 on this Mac (8 cores, 8 GB, otherwise idle), with rustc
1.100.1 and vsc from `workspace1/vertex`. Build speed only; how fast the
output runs is a separate question. The samples, benchmark script and
profiler live in `~/Desktop/compile_speed/` (see its README).

## Why vsc should match rustc

Vertex is Rust with fourteen spelling exceptions. Ownership, borrowing,
traits, generics and monomorphization all mean what they mean in Rust, and
vsc's pipeline is rustc's: parse, expand, resolve, lower to HIR, type check,
build THIR and MIR, borrow check, monomorphize, generate code, link. A Rust
crate is a Vertex package, the unit compiled at once. The language asks
nothing extra of the compiler, so per line of code vsc should cost what rustc
costs, and a small program should build in tenths of a second.

This morning vsc was 7× to 40× slower than rustc, and the debug toolchain
that `./x build` made was another 14× slower on top: hello world took 42
seconds. None of it came from the language. Four implementation problems
caused it, and all four are now fixed. A fifth change, crate metadata
(`.vmeta`, below), removed the last fixed cost: vsc now builds every sample
faster than rustc.

## Results

Each sample is the same program written twice, in `rust/*.rs` and in
`vertex/*/main.vs`. Times are best of 3, cold (no incremental cache).
"check" stops before code generation (`--emit=metadata`), "build" makes an
unoptimized executable, and "-O" an optimized one. The outputs of the two
versions are identical.

| Sample | Lines | rustc check | rustc build | rustc -O | vsc check | vsc build | vsc -O | vsc build ÷ rustc build |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hello | 5 | 0.02s | 0.07s | 0.07s | 0.01s | 0.05s | 0.07s | **0.8×** |
| realistic | 295 | 0.04s | 0.12s | 0.23s | 0.02s | 0.06s | 0.10s | **0.6×** |
| scale_10 | 620 | 0.05s | 0.12s | 0.23s | 0.02s | 0.07s | 0.10s | **0.6×** |
| scale_100 | 6,110 | 0.24s | 0.42s | 1.05s | 0.11s | 0.20s | 0.34s | **0.5×** |
| scale_400 | 24,410 | 0.89s | 1.44s | 5.67s | 0.41s | 0.64s | 1.21s | **0.4×** |

Against this morning:

| Sample | Debug toolchain (before) | Release vsc (before) | Without metadata | Now | Faster than before |
| --- | ---: | ---: | ---: | ---: | ---: |
| hello | 42.2s | 2.92s | 0.16s | 0.05s | 840× (58× vs release) |
| realistic | 43.5s | 2.98s | 0.17s | 0.06s | 725× (50×) |
| scale_100 | 64.7s | 4.39s | 0.30s | 0.20s | 325× (22×) |
| scale_400 | — | 10.26s | 0.76s | 0.64s | (16×) |
| `crypto`: `vertex test` (2,024 lines, 3 compiles) | 109s | 8.4s | 1.7s | 1.28s | 85× (6.6×) |

How to read these numbers:

- **Per line, vsc is now cheaper than rustc.** From scale_10 to scale_400,
  vsc's build time grows by 0.024 ms per line against rustc's 0.054 ms, and
  the per-line cost no longer rises with program size, so the quadratic cost
  is gone. This flatters vsc somewhat: rustc runs many more lints, and its
  code generator does more work per function (see the `-O` note below).
- **The fixed cost is gone.** hello used to take 0.16s against rustc's
  0.07s, because vsc read core, alloc and std (about 57,000 lines) from
  source on every compile. It now loads their metadata (see section 5) and
  takes 0.05s, of which 0.046s is the system linker.
- vsc's `-O` still costs little extra (0.55s on scale_400, against 4.2s for
  rustc): the Obsidian optimizer does little at `-O` today. That belongs to
  the runtime-speed question, not this one.

## Where vsc spends its time now

`vsc -Z time-passes` prints each phase's wall time (new; see "Tools").

| Phase | hello | scale_400 |
| --- | ---: | ---: |
| Parse and expand; load core, alloc and std's metadata | 0.006s | 0.029s |
| Resolve and lower to HIR | 0.003s | 0.024s |
| Analysis: type check, THIR, MIR, borrow check | 0.003s | 0.234s |
| Code generation: monomorphize, lower to Obsidian IR | 0.009s | 0.213s |
| Write objects and link (system linker) | 0.046s | 0.122s |
| **Total** | **0.07s** | **0.62s** |

(Wall times from `-Z time-passes`, a little above the benchmark's best of 3.)
On hello almost all the time is now the linker. On scale_400 the time is
spread across the user's code in proportion to its size, as in rustc.

## What was wrong, and what changed

### 1. Impl and trait lookups scanned the whole program on every call (fixed)

`SelectionCtxt::trait_impls`, `negative_trait_impls`,
`FnCtxt::inherent_impls` and `FnCtxt::traits_with_item` each walked every
definition in the crate, std included, on every trait obligation and method
call. Together they took 60 to 70% of all time, growing with the square of
the program.

Now, as in rustc's `trait_impls_of` and `inherent_impls`, the crate's impls
are indexed once: grouped by trait, then by simplified self type
(`SimplifiedType`, as rustc's `fast_reject`), and an index from associated
item name to traits. A lookup only tries the impls whose self type could
unify with the type in question. See
`compiler/vsc_middle/src/ty/impls.rs` (`TyCtxt::impl_index`). `adt_destructor`
uses the `Drop` impls from it instead of scanning too.

### 2. core, alloc, std and every dependency were re-checked on every compile (mostly fixed)

vsc merges core, alloc, std and every `--extern` dependency into the crate
it compiles, from source, and used to type check, borrow check and build MIR
for all of it every time: the fixed 2.9 seconds.

Now, as rustc does with a dependency's rlib, vsc trusts code that has
already been checked. Bodies of functions in dependencies are no longer type
checked, borrow checked or built into MIR unless something monomorphizes them
(`TyCtxt::should_check_body`), and a library's exported roots no longer
include its dependencies' functions. They are checked once instead:

- `./x build` and `./x test` check core, alloc and std in full, with
  `vsc -Z check-dependency-bodies`.
- `vertex build` and `vertex test` check each dependency once on its own, and
  record a stamp of its sources and of vsc in `target/<profile>/checked-deps/`
  so later builds skip it.

Parsing, resolving and lowering std still happened on every compile (about
0.09s); section 5 removed that.

### 3. The toolchain was a debug build (fixed)

`./x build` used to run plain `cargo build`, so `vertex` and `vsc` were
unoptimized and 13 to 15× slower. It now builds `--release` by default, into
`target/release`; `./x build --debug` and `./x test --debug` still make a
debug build for compiler work.

### 4. Copy checks in the borrow checker weren't cached (fixed)

The move-path builder ran full trait selection for `Copy` every time it met a
type. As with rustc's `is_copy_raw` query, answers are now cached per type in
the param env (`compiler/vsc_mir_dataflow/src/move_paths.rs`).

### 5. Dependencies were read from source on every compile (fixed: `.vmeta`)

rustc reads a dependency's `.rmeta`; vsc parsed, expanded, resolved and
lowered every dependency's source each time. Every library now has
metadata, a `.vmeta` file (compiled libraries are `.vlib`, renamed from
rlib), written by `vsc --crate-type lib --emit=metadata` (new crate
`compiler/vsc_metadata`). It holds:

- the crate's definitions, packages and names, for name resolution;
- each definition's types, signatures, predicates, impls, ADTs, attributes
  that matter downstream (codegen attributes, `@mustUse`, intrinsics,
  closure kinds), constants and lang items, read lazily one entry at a time
  when a query asks (`vsc_middle::cstore::CrateStore`);
- the optimized MIR of every body, so generic and inline code is generated
  in the crate that uses it, and constants evaluate across crates;
- its source files, so errors and panics still point into std.

Each file records the build of vsc that wrote it and a fingerprint of each
dependency it was built against (rustc's SVH), so a mismatched set is
refused rather than miscompiled.

- **core, alloc and std** are built once into a cache next to vsc
  (`target/release/lib/vertex/std-<hash>/`), one folder per configuration
  that changes them (target, `--cfg`, panic strategy, debug assertions,
  overflow checks). The first compile builds them (about 1s); a changed std
  source file or a rebuilt vsc rebuilds them. `./x build` warms the cache.
- **Package dependencies**: `vertex build`/`test` builds each into
  `target/<profile>/deps/<name>.vmeta` once, in dependency order, and passes
  `--extern name=<path>.vmeta`. This replaces `checked-deps`.
- `-Z std-from-source` parses std as before; `-Z check-dependency-bodies`
  implies it.

Building std as its own crate needed one resolver fix: alloc and std failed
with a false E0255 when compiled as the root crate, because their imports
were resolved after std's layers were merged into them. A miscompile found
along the way is also fixed: loaded closures had lost their `FnOnce` kind,
which made a by-value closure's environment drop twice.

### Also

- Obsidian's `Module::find_symbol` was a linear search by name, so lowering a
  program to IR was quadratic in its number of functions. It now uses a
  lazily built name index (`obsidian/crates/ir/src/module.rs`).

## What's left

In order of what it would gain:

1. **Parallel code generation.** vsc makes one codegen unit by default
   (`-C codegen-units`), so monomorphization, IR lowering and object writing
   (0.30s on scale_400) run on one thread. rustc splits them across 16
   units on as many threads.
2. **Link time** (0.046s of hello's 0.05s, 0.12s on scale_400) is the
   system linker, much as for rustc.
3. **Precompiled std code.** Metadata carries std's MIR, so every program
   still generates machine code for the std functions it uses. rustc links
   std's precompiled `.rlib` instead; a `.vlib` per library would do the
   same for non-generic code. On these samples that's a small part of
   codegen.
4. **Smaller metadata loads.** A compile still decodes every std impl
   header to build the impl index; an index stored in the `.vmeta` would
   skip that. Today it's a few milliseconds.
5. Then incremental compilation, as rustc has.

## Tools

- `vsc -Z time-passes` prints the wall time of each phase, nested, to stderr.
- `vsc -Z check-dependency-bodies` checks the bodies of core, alloc, std and
  every dependency, as vsc used to on every compile.
- `vsc -Z std-from-source` parses core, alloc and std instead of loading
  their `.vmeta`.
- `vsc --crate-type lib --emit=metadata -o foo.vmeta` writes a library's
  metadata; `--extern foo=foo.vmeta` uses it.
- `./x build --debug`, `./x test --debug` build an unoptimized toolchain.

## Reproducing

```bash
cd ~/Desktop/compile_speed
python3 gen.py                       # regenerate the scale_N samples
python3 bench.py                     # release vsc against rustc
./profile.sh scale_400               # sample one compile and break it down
```

`bench.py` needs `target/release/vsc`, which `./x build` in
`workspace1/vertex` makes.

## rustc's incremental rebuilds (measured 2026-12-10)

scale_400 with `rustc -C incremental=DIR` (rustc 1.100.1), against vsc's
full rebuild. The edit changes one integer literal inside one function body.
Single runs, on a machine with a load average around 3.

| Build | rustc | vsc |
| --- | ---: | ---: |
| Clean build, incremental cache on | 1.88s | — |
| Clean build, no cache | 1.42s | 0.64s |
| Rebuild, nothing changed | 0.40s | 0.64s |
| Rebuild after a one-line edit | 0.77–0.92s | 0.64s |

vsc's full rebuild is already faster than rustc's incremental rebuild after
an edit; only an unchanged rebuild is faster with rustc's cache. So
incremental compilation isn't needed to match rustc today. It becomes worth
doing for programs several times larger than scale_400, where vsc's full
rebuild grows with the program and rustc's incremental one grows with the
edit.

# Proposal: vsc links with Obsidian's own linker

Goal: vsc links its programs in-process with obsidian's linker on macOS,
Linux and Windows. The system linker (Apple `ld`, `cc`, `link.exe`) stays as
a fallback.

## Status (2026-12-11): phases 0 and 1 done behind a flag

Pushed, not merged: obsidian c1324a7 and vertex 2f190d5 (plus b8cbfba, which
pins vertex's Cargo.lock to that obsidian), each on a branch named
`self-contained-link`.

- **What landed.** `-C link-self-contained` links macOS executables
  in-process. The work went into:
  - `obsidian-macho`:
    - `emit_macho_image`, a new image writer: chained fixups, stubs,
      GOT/TLVP slots, Mach-O TLS, `__DATA_CONST`, an ad-hoc signature;
    - `parse_tbd`.
  - `obsidian-ld`: `link_macho_executable`.
  - `crates/obj/sysroot` (`obsidian-sysroot`, new): finds SDK stubs and
    loads exports, cached and filtered to the link's imports.
  - vertex: `vsc_codegen_obsidian/src/back/link.rs`.
- **Results.**
  - Output matches Apple `ld`'s on the compile_speed samples.
  - hello: 42 ms -> 19 ms wall.
  - window's test binary, five frameworks: link step 126 ms -> 20 ms.
  - A cold stub cache costs ~60 ms once.
  - `./x test` and the tls, http, crypto, objc and window tests pass with
    it on.
- **Found on the way.** dyld maps from the file every page that a
  segment's chained-starts table lists. Listing zero-fill pages put
  `__LINKEDIT` bytes over `.bss`, and objc's tests hung on a "running"
  `OnceLock`. Only file-backed pages are listed now; a unit test checks
  it.
- **Since then.** It is the macOS default (`=no` is the way back), and the
  fallback to `ld` gives a note. arm64 images get `__unwind_info` and
  `__eh_frame` from the artifacts' unwind records.
- **Not done in phase 1.**
  - `__unwind_info` on x86_64, and in objects linked by `ld`.
  - Static libraries and `-C link-arg` still go to `ld`.

## 1. Where things stand

### vsc today

Code generation is pure Obsidian; linking is not. vsc builds each codegen
unit into an Obsidian `Artifact` in memory, writes it to a `.o`
(`obsidian::compile_module_to_object`), and then runs a system linker over
the files (`vsc_codegen_ssa::back::link`):

| target  | linker                                                                        |
|---------|-------------------------------------------------------------------------------|
| macOS   | Apple `ld`, run directly (found once via `xcrun`, then cached); `-lSystem` and `libclang_rt.osx.a` |
| Linux   | `cc`, which brings crt1/crti, libc, libgcc and `-lm`                          |
| Windows | `link.exe`                                                                    |

### obsidian already has a linker

`crates/obj/ld` (`obsidian-ld`, `no_std`, about 1,300 lines plus tests)
already exists; vsc just doesn't use it.

What it has:
- **Merging.** It merges `Artifact`s and resolves symbols, reporting
  duplicate and undefined ones. It also rebases relocations, garbage-collects
  unused symbols, strips, and pulls members from static archives
  (`link_with_archives`, using `obsidian-ar`).
- **Final images.** The format crates (`obsidian-elf`, `obsidian-macho`,
  `obsidian-coff`) write:
  - static, dynamic and PIE executables, and shared libraries;
  - rpaths, and imports from named shared libraries (`DynamicLib`);
  - for Mach-O, chained fixups and an ad-hoc code signature.
- **Tests that run.** e2e tests on macOS link with obsidian-ld and *run*
  Mach-O programs that call `puts` from libSystem, use a self-signed
  `@rpath` dylib, or link archives. Only Mach-O outputs can run on this Mac.
  I haven't checked whether the ELF and PE outputs were ever run on Linux
  or Windows.
- **A CLI.** The `obsidian` CLI (`crates/cli`) has a link mode.

What it lacks for vsc's programs:
- **Thread-local storage in executables.** The writers put `tdata` into the
  ordinary data segment. There is no Mach-O `__thread_vars`/TLV descriptor
  set-up, no ELF `PT_TLS`, and no PE TLS directory. The existing TLS e2e
  test links with `cc`, not obsidian-ld. vsc programs use TLS (hello
  imports `__tlv_bootstrap`), so this is the first blocker.
- **Unwind data in executables.** Obsidian already produces per-function
  unwind data in `Artifact`s: `unwind_records`, `eh_frame`, and
  `pdata`/`xdata`. The executable writers don't carry it into the image.
  - On macOS and Linux this only affects backtraces and debuggers.
  - On Windows x64/arm64 the image must have it.
- **System library interfaces.** It has no reader for macOS `.tbd` stubs,
  ELF `.so` export tables, or Windows import libraries. A `DynamicLib` must
  be given its library name and symbols by the caller.
- **Foreign objects.** The `Artifact` model holds Obsidian's six core
  sections plus fixed fields for unwind and debug data and a list of custom
  sections. It doesn't model what C objects use: COMDAT groups,
  `.init_array`/`__mod_init_func`, and many arbitrary sections.

### What a vsc program needs from a linker

`hello`'s linked binary has 19 undefined symbols from its own code, all in
libSystem, plus `dyld_stub_binder`, which `ld` adds:
- `malloc`, `calloc`, `realloc`, `posix_memalign`, `free`;
- `write`, `exit`, `abort`, `signal`, `strerror_r`, `___error`;
- `pthread_*`, `sched_yield`;
- `__tlv_bootstrap`.

Nothing references the system unwinder (`_Unwind_*`). Apart from libraries
named with `@link(...)`, all of a program's code comes from Obsidian:
- objc uses `@link(name = "objc", kind = "dylib")`;
- window uses frameworks.

So replacing `ld` for vsc does **not** need a general-purpose C linker
first. It needs to:
1. link Obsidian `Artifact`s;
2. import from each OS's system libraries;
3. write a correct native executable, with TLS and unwind data.

## 2. Why

- **Speed.**
  - Apple `ld` is about 23 ms of hello's 42 ms build.
  - An in-process link skips:
    - writing the objects;
    - starting a process;
    - parsing the objects again;
    - reading the SDK's stubs on every link.
  - To be measured in phase 0.
- **No toolchain needed.** vsc would no longer need:
  - the Xcode Command Line Tools on macOS, there only for `ld` and the SDK;
  - Visual Studio on Windows;
  - a C compiler on Linux.
- **Cross-linking.** Linking for Linux or Windows from a Mac becomes a
  different writer, not a different toolchain.
- **One behaviour everywhere.** The same symbol rules, errors and GC on
  every OS, with messages vsc controls.
- **Incremental builds.** In-process linking works directly from the units
  cached by `-C incremental`. Later it could relink only the units that
  changed.

## 3. Where it goes in the repos

The split:
- **obsidian** owns *how* to link; it knows the formats.
- **vertex** owns *what* to link: the crate, its native libraries, its
  options.
- `vsc_codegen_ssa` keeps the system-linker path as the fallback.

### obsidian

```
crates/obj/
  obj/       Artifact model (unchanged until phase 4)
  ld/        format-neutral linking core, stays no_std (exists; reorganised)
    src/
      lib.rs
      job.rs       NEW  LinkJob: inputs, output kind, entry, libraries, rpaths, options
      input/       NEW  what can be linked
        artifact.rs     Obsidian Artifacts (today's only input)
        archive.rs      .a / .lib members (moved out of merge.rs)
        dylib.rs        a shared library's interface: its name and exported symbols
      resolve.rs   symbol table, strong/weak, undefined/duplicate errors (out of merge.rs)
      layout.rs    section and segment placement (out of emit.rs)
      relocate.rs  applying relocations
      gc_strip.rs  (exists)
      startup.rs   NEW  generated entry code where the OS needs it (Linux _start, Windows mainCRTStartup)
  macho/     + TLV descriptors and __unwind_info in images; read .tbd stubs and dylib export tries
  elf/       + PT_TLS and .eh_frame/PT_GNU_EH_FRAME in images; read .so exports and versions;
               read the GNU linker script libc.so is
  coff/      + TLS directory and .pdata/.xdata in images; read short import members
  ar/        + COFF import libraries (kernel32.lib and the like), which are archives of import members
  sysroot/   NEW crate obsidian-sysroot (needs std): finds each OS's system libraries
    src/
      darwin.rs    SDK path and version (xcrun once, cached), libSystem.tbd, frameworks
      linux.rs     libc.so.6, the ld-linux interpreter path, multiarch directories
      windows.rs   Windows SDK and UCRT library directories
      builtin/     checked-in import lists for the few system libraries vsc's std uses
crates/cli/  `obsidian link`; ld-style front ends later (section 6)
```

Why this split:
- **`obsidian-ld` stays `no_std`.** It takes `Artifact`s and bytes, and
  returns bytes. Anything that touches the filesystem, `xcrun` or the
  registry goes in `obsidian-sysroot`. The JIT and the tests keep working
  without a host toolchain.
- **Image writers stay in the format crates**, as
  `emit_executable_macho`, `emit_shared_elf_with_rpaths` and `emit_dll_pe`
  already are. `obsidian-ld` decides what goes where; `obsidian-macho`
  decides how a load command is spelled. The readers for a format's
  shared-library interfaces (`.tbd`, `.so`, import members) belong with
  that format for the same reason.
- **`sysroot` is a crate, not a feature flag.** vsc and the CLI need it;
  the JIT and the codegen crates don't.
- **The reorganisation comes first.** `merge.rs` and `emit.rs` each do
  several jobs today. Splitting them into resolve/layout/relocate before
  adding three OSes' worth of rules keeps each OS's differences in a few
  places: `startup.rs`, `DynamicLib` sources, and the format writers.

### vertex

```
compiler/
  vsc_target/src/spec/mod.rs        + per-target `self_contained_linker` default (off until that OS's phase lands)
  vsc_session/src/config.rs         CodegenOptions.link_self_contained exists but nothing sets or reads it
  vsc_driver_impl/src/args.rs       + parse `-C link-self-contained=yes|no` into it
  vsc_codegen_obsidian/src/
    back/link.rs                    NEW  overrides CodegenBackend::link
    lib.rs                          join_codegen keeps Artifacts in memory when linking in-process
  vsc_codegen_ssa/src/back/link.rs  unchanged: the system linker, used when self-contained is off,
                                    when `-C linker=…` is given, or when a crate needs a foreign object
```

- **No new trait.** `CodegenBackend::link` is already a trait method whose
  default calls `link_binary`. The Obsidian backend overrides it.
- **`vsc_codegen_obsidian::back::link`:**
  1. Builds a `LinkJob` from:
     - the `Artifact`s compiled in this run;
     - the cached objects of units `-C incremental` reused, read back with
       `obsidian::ld::read_relocatable_object`;
     - `crate_info`'s native libraries (`@link(name, kind)`) and search
       paths;
     - the crate type;
     - the strip and rpath options.
  2. Asks `obsidian-sysroot` for the target's system libraries.
  3. Calls `obsidian::ld`, writes the output and marks it executable.
  4. Reports a link error as a vsc diagnostic. An undefined symbol names the
     Vertex function that uses it, via the demangled symbol.
- **Staticlibs** already go through `create_static_library` and need no
  linker.
- **The `vertex` tool** needs no change: vsc picks the linker from the
  target and options.

## 4. What each OS needs

Each OS needs two things:
1. **Where each import comes from.** The executable names the library each
   symbol is imported from.
2. **What the OS expects of an executable:** entry point, TLS, unwind data
   and signing.

### macOS (arm64, x86_64)

- **Imports.** The two-level namespace means each import names its dylib.
  - libSystem re-exports libc and libpthread, so std's imports bind to
    `/usr/lib/libSystem.B.dylib`.
  - `@link` dylibs and frameworks (objc; AppKit, Metal and QuartzCore for
    window) need their export lists from the SDK's `.tbd` files, a small
    YAML subset.
  - With no SDK, a checked-in list of the libSystem symbols std imports is
    enough for programs that don't link frameworks.
- **Entry.** `LC_MAIN` pointing at `main`; dyld does the rest. Already in
  obsidian.
- **TLS.** `__thread_vars` descriptors bound to `__tlv_bootstrap`, plus
  `__thread_data`/`__thread_bss`. Missing in the writer, and needed by
  hello.
- **Signing.** arm64 refuses unsigned code. The ad-hoc signature exists and
  is e2e-tested. Notarization needs a real identity; `codesign` can
  re-sign afterwards.
- **`LC_BUILD_VERSION`.** Minimum OS and SDK version. vsc already works
  these out for `ld -platform_version`.
- **Unwind and debug info.** Not needed to run. `__unwind_info` from the
  `Artifact`s' unwind records gives lldb and crash reports full backtraces.
  DWARF comes later (phase 5).
- **compiler-rt.** `libclang_rt.osx.a` is linked today, but hello uses
  nothing from it. Check whether Obsidian ever calls compiler-rt builtins
  (128-bit division and the like). If so, Obsidian must generate them, or
  they must be linked from the archive (phase 4).

### Linux (x86_64, aarch64; glibc first)

- **Imports.**
  - Dynamic against `libc.so.6` and `libm.so.6` (the target spec adds
    `-lm`), with the interpreter `/lib64/ld-linux-x86-64.so.2` or
    `/lib/ld-linux-aarch64.so.1`.
  - `/usr/lib/…/libc.so` is a GNU linker *script*, not ELF. Either read
    its `GROUP(...)` line, or import from `libc.so.6` by name.
  - Symbol versions (`memcpy@GLIBC_2.14`): import unversioned at first,
    which binds the default version. Add `.gnu.version_r` once a symbol
    needs it.
- **Entry.** `crt1.o`'s `_start` normally calls `__libc_start_main(main,
  …)`. obsidian-ld can generate that `_start` as Obsidian IR
  (`startup.rs`), so no crt files are needed; Go and Zig link this way.
  Without `.init`/`.fini`, `crti`/`crtn` aren't needed either.
- **TLS.** A `PT_TLS` segment, with local-exec or initial-exec in the
  executable and `__tls_get_addr` in shared objects. Missing in the writer.
- **Unwind.** `.eh_frame` and `PT_GNU_EH_FRAME`, for backtraces and
  debuggers. `PT_GNU_STACK` marks the stack non-executable.
- **musl.** A fully static musl link needs `libc.a`, which means foreign
  objects (phase 4).
- **Testing.** A Linux CI runner or a container, since this Mac can't run
  ELF.

### Windows (x64, arm64)

- **Imports.** Each import names its DLL: `kernel32.dll`/`ntdll.dll` and
  `ucrtbase.dll` (or the `api-ms-win-crt-*` sets). Which DLL exports a
  symbol comes from one of:
  - the Windows SDK's import libraries, such as `kernel32.lib`, read
    through `obsidian-ar` and `obsidian-coff`;
  - a checked-in list for the DLLs std uses, so no Visual Studio is needed;
  - `@link(name = "user32")` in a Vertex library, which names the DLL
    directly.
- **Entry.** Without the MSVC CRT's startup code, obsidian-ld generates
  `mainCRTStartup`: it calls `main`, then `ExitProcess`, and std reads
  argv through `GetCommandLineW`. This needs a check that std's Windows
  code doesn't depend on CRT initialisation (stdio buffers, `atexit`).
- **TLS.** An `IMAGE_TLS_DIRECTORY` and `_tls_index`. Missing in the
  writer.
- **Unwind.** `.pdata`/`.xdata` are *required* on x64 and arm64 for SEH,
  crash dumps and debuggers. Obsidian already produces them per `Artifact`;
  the PE writer must merge them into the image.
- **Defaults.** `DYNAMICBASE`, `NXCOMPAT` and high-entropy ASLR are on.
  No PDB at first (phase 5).
- **Testing.** A Windows CI runner.

## 5. Phases

0. **Measure.** In `vsc_codegen_obsidian`, link hello, realistic and
   scale_400 with `obsidian::ld::link_dynamic_executable` against
   libSystem, and time it against Apple `ld`. Mach-O TLS is needed even for
   this, so it is part of the prototype.
1. **macOS.** Mach-O TLS, `.tbd` imports for `@link` dylibs and frameworks,
   ad-hoc signing, and `__unwind_info`.
   - Gate: `./x test` and every downstream repo's tests pass with
     `-C link-self-contained=yes`: tls, http, crypto, objc, and window
     (which uses frameworks).
   - Then it becomes the macOS default, with `=no` as the way back.
2. **Linux glibc.** Generated `_start`, `libc.so.6`/`libm.so.6` imports,
   `PT_TLS`, `.eh_frame`, and `PT_GNU_STACK`. Linux CI.
3. **Windows.** Generated `mainCRTStartup`, imports from the checked-in
   list and the SDK's import libraries, the TLS directory, and
   `.pdata`/`.xdata`. Windows CI.
4. **Foreign objects.** Read C objects completely: COMDAT groups, init
   arrays, and every section they use, mapped onto custom sections or a
   generalised section list. This unlocks:
   - C static libraries in Vertex packages;
   - compiler-rt;
   - musl's `libc.a`;
   - the standalone binary.

   It is the largest change to obsidian's core.
5. **Debug info.** macOS debug map or dSYM, DWARF in Linux executables, and
   Windows PDB.

## 6. Standalone `obsidian-ld` binary (after phase 4)

A thin argument front end in `crates/cli`, for linking things that aren't
vsc's output (C objects, `cc -fuse-ld=…`). The flavour is picked by the
name it is run as:
- `ld64.obsidian` for macOS;
- `ld.obsidian` for GNU-style;
- `obsidian-link.exe` for MSVC-style.

Each builds the same `LinkJob`. Before phase 4 it would reject most real C
objects, so it waits.

## 7. Risks and open questions

- **Apple changes the rules.** New macOS releases have made chained fixups
  and `LC_BUILD_VERSION` necessary. Keep the system-linker fallback, and
  run the e2e tests on each new macOS.
- **Redistributing system stubs.** Apple's `.tbd` files and Microsoft's
  import libraries can't be copied into the repo. The checked-in lists must
  be the symbol names std uses, written from public documentation.
  Anything beyond std is read from the user's SDK.
- **compiler-rt builtins.** See macOS. If any are needed before phase 4,
  Obsidian generates them as IR.
- **Linking speed at scale.** `-C incremental` gives scale_400 about 40
  units. Check that symbol resolution stays linear and doesn't rescan the
  symbol list for each relocation.
- **`@link` to a C static library.** Until phase 4, vsc falls back to the
  system linker for that crate automatically, with a note, rather than
  failing.

## 8. Summary

| phase | where | size |
|-------|-------|------|
| 0 measure (with Mach-O TLS) | vsc_codegen_obsidian prototype; obsidian macho | small |
| 1 macOS | obsidian ld (reorganised), macho, sysroot; vsc_codegen_obsidian `back/link.rs`, vsc_target, args | medium |
| 2 Linux | obsidian ld `startup.rs`, elf, sysroot/linux | medium |
| 3 Windows | obsidian ld `startup.rs`, coff, ar, sysroot/windows | medium–large |
| 4 foreign objects | obsidian obj, every format reader, ld | large |
| 5 debug info | obsidian dwarf, macho, coff (PDB) | large |

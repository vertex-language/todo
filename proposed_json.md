# Proposed: procedural macros, and the rest of JSON (`serial` and `json`)

Vertex takes Rust's answer to JSON whole: serde's design, with plain names and
no `!` on macro calls. Where Vertex differs from Rust, Rust's answer wins.

**Built:**
- Compiler & tool: `macro` items, **procedural macros** (`type macro`, `@macro`,
  `@attributeMacro`, `@deriveMacro`, `macros` package in `std` with
  `line_break_before` on tokens and `ToTokens`, proc-macro bridge and loader,
  `public import` / `internal import` re-exports including macro re-exports),
  **features in `vs.mod`** (`feature`, `require … optional features nodefault`,
  `--features`, `--all-features`, `--no-default-features`, `cfg(pred)`),
  match-guard ref-within-guard semantics, higher-ranked `Fn` lifetime elision,
  unsized DST struct tails (`Box<RawValue>`, `Box<Str>`, `Box<[T]>`), and `r#`
  raw identifiers (`#name` is `#` + `Ident`).
- Packages: [`quote`](https://github.com/vertex-language/quote),
  [`syntax`](https://github.com/vertex-language/syntax) (`derive` + `full`),
  [`indexmap`](https://github.com/vertex-language/indexmap),
  [`serial`](https://github.com/vertex-language/serial) 1.0 (all std types,
  `rc` feature, `serial_derive` with all `@serial(…)` attributes and all four
  enum tagging forms, re-exported via `public import` behind `feature derive`),
  and [`json`](https://github.com/vertex-language/json) 1.0 (all optional
  features: `preserveOrder`, `rawValue`, `arbitraryPrecision`, `unboundedDepth`,
  `floatRoundtrip`).

**Left:**
- External test suites and benchmarks (JSONTestSuite, json-benchmark against
  Rust, and CI comparison workflow).
- Moving `hf`, `ollm` and `tensor` over to derived types (repos not yet cloned
  on Desktop).

## 1. Order of work

1. **Procedural macros** (§2, #1), with a toy derive end to end to prove the
   bridge.
2. **Features in `vs.mod`** (#3). Can run alongside 1.
3. **`syntax` and `quote`** (#2).
4. **`serial`'s derive**, with every attribute (§3).
5. **`json` 1.0**: the optional features (§4), CI and benchmarks (§5).
6. **Move users over**: `hf` and `ollm` to derived types, with
   `@serial(renameAll = "snake_case")` for OpenAI-style APIs, and `tensor` off
   its private parser.

## 2. The compiler work

Each piece ports the design of the rustc module named beside it.

| # | Piece | Change | Follows |
| --- | --- | --- | --- |
| 1 | **Procedural macros** | `type macro` modules, built for the host as dylibs, loaded by `vsc` and run through the client/server bridge. New `library/macros`: `TokenStream`, `TokenTree`, `Group`, `Ident`, `Punct`, `Literal`, `Span`, `Diagnostic`. The tool builds these modules first, and caches them. `CrateType::ProcMacro` already links | `library/proc_macro`, `rustc_expand::proc_macro{,_server}`, `rustc_metadata::creader` |
| 2 | **`syntax` and `quote`** | `syntax` parses all of Vertex's grammar into the shapes of Rust's `syn` (`ItemFn`, `ItemImpl`, `DeriveInput`). `quote` turns templates into tokens | `dtolnay/syn`, `dtolnay/quote` |
| 3 | **Features** | Optional parts of a module, tested with `@cfg(feature = "derive")` (below) | Cargo features |

Procedural macros run in the expansion loop `macro` items already use
(`compiler/vsc_expand/src/expand.rs`), and their output gets the same hygiene
marks. `vscode-vertex` then colors macro calls, shows expansions, and goes to
definitions through macro output.

**Names:**

| Rust | Vertex |
| --- | --- |
| `proc_macro` | `macros`, shipped with the toolchain. It works outside a running macro too, so there's no `proc-macro2` |
| `syn`, `quote`, `serde_derive` | `syntax`, `quote`, `serial_derive` (in `serial`'s repo) |
| `#[proc_macro]`, `#[proc_macro_attribute]` | `@macro`, `@attributeMacro` |
| `#[proc_macro_derive(Serialize, attributes(serde))]` | `@deriveMacro(Serialize, attributes(serial))` |

**Line breaks.** Vertex ends statements, fields, variants and arms at line
breaks, and Rust's token streams carry none. So `macros` keeps each token's
`line_break_before`: `Span` gets `startsLine()`, and `TokenTree` constructors
take it. `quote` keeps its template's line breaks, and `syntax`'s printer adds
them where the grammar needs them. Tokens built one by one can use `;`.

**`vs.mod`.** Features are unified across the dependency graph, as in Cargo.

```text
module serial
version 1.0.0
vertex 0.2

feature std default                   // `default` puts it in the default set
feature derive = serial_derive
feature rc

require serial_derive git https://github.com/vertex-language/serial dir derive optional
```

```text
module serial_derive
version 1.0.0
vertex 0.2
type macro                            // Cargo's `proc-macro = true`

require syntax git https://github.com/vertex-language/syntax features full
```

A user writes
`require serial git https://github.com/vertex-language/serial features derive`.

## 3. The rest of `serial`

**Types.** `Rc`, `Arc` and their `Weak`s, behind the `rc` feature, and then
`class` values, which serialize as `Rc<RefCell<T>>` does: by value, so shared
objects are duplicated and cycles overflow the stack. Also, waiting on nothing:
`CStr` and `CString`, the atomics, and reading `Box<Str>` and `Box<[T]>`.

**The derive.**

```vertex
import { Serialize, Deserialize } from "serial"

@derive(Serialize, Deserialize, Debug)
@serial(renameAll = "snake_case")
struct ModelInfo {
    id: string
    @serial(rename = "sha")
    commit: string
    @serial(default)
    gated: bool
    @serial(skipSerializingIf = "Option.isNone")
    pipelineTag: Option<string>                // "pipeline_tag" in JSON
}
```

It generates what serde's does: a field enum, a visitor with `visitMap` and
`visitSeq`, and a `serializeStruct` call. `tests/types.vs` in `serial` has the
same code written by hand.

Attributes are serde's, camelCased. Their string values are data and stay as
written (`"snake_case"`), and paths in them are Vertex paths (`"Option.isNone"`).

| On | Attributes |
| --- | --- |
| A struct or enum | `rename`, `renameAll`, `renameAllFields`, `denyUnknownFields`, `tag`, `content`, `untagged`, `bound`, `default`, `remote`, `transparent`, `from`, `tryFrom`, `into`, `crate`, `expecting`, `variantIdentifier`, `fieldIdentifier` |
| A variant | `rename`, `alias`, `renameAll`, `skip`, `skipSerializing`, `skipDeserializing`, `serializeWith`, `deserializeWith`, `with`, `bound`, `borrow`, `other`, `untagged` |
| A field | `rename`, `alias`, `default`, `flatten`, `skip`, `skipSerializing`, `skipDeserializing`, `skipSerializingIf`, `serializeWith`, `deserializeWith`, `with`, `borrow`, `bound`, `getter` |

Enums have serde's four forms:

| Attribute | `Message.Request { id: "1" }` |
| --- | --- |
| (none) | `{"Request": {"id": "1"}}` |
| `@serial(tag = "type")` | `{"type": "Request", "id": "1"}` |
| `@serial(tag = "t", content = "c")` | `{"t": "Request", "c": {"id": "1"}}` |
| `@serial(untagged)` | `{"id": "1"}` |

## 4. The rest of `json`

- **`preserveOrder`**: `Map` keeps the input's order, on a new `indexmap`
  module (Rust's `indexmap`).
- **`rawValue`**: `&a RawValue` and `Box<RawValue>` keep a piece of the input
  unparsed. `toRawValue` makes one.
- **`arbitraryPrecision`**: `Number` keeps its text exactly.
- **`unboundedDepth`**: `Deserializer.disableRecursionLimit()`.
- **`floatRoundtrip`**: accepted, and changes nothing. Floats are always read
  exactly.

## 5. Testing

- **Procedural macros**: rustc's `ui/proc-macro` tests, beside the
  `tests/ui/macros` ones `macro` items have.
- **The derive**: serde's `test_suite`, and its `ui` tests, where a misused
  attribute must give a clear error at the right span.
- **`json`**: [JSONTestSuite](https://github.com/nst/JSONTestSuite), and the
  comparison with Rust's serde_json (values, text, errors and positions) in CI.
  It has only been run by hand so far.
- **Benchmarks**: [json-benchmark](https://github.com/serde-rs/json-benchmark)'s
  `canada.json`, `citm_catalog.json` and `twitter.json`, typed and as `Value`,
  against Rust on the same machine.

## 6. Open questions

1. **How does `serial` export its derive?** Resolved (Rust's answer): `public import { Serialize, Deserialize } from "serial_derive"` re-exports macros alongside traits of the same name via crate metadata.
2. **Should the built-in names stay reserved?** As prelude macros, `println` and
   the rest could be shadowed, as in Rust. Today they can't be redefined, and
they run after the expansion loop rather than in it.
3. **An async `fromReader`?** Rust has none. An adapter over an async
   `io.Reader` would help with `http` bodies too big for memory.

# Proposed: macros, and the rest of JSON (`serial` and `json`)

Vertex takes Rust's answer to JSON whole: serde's design, with plain names and
no `!` on macro calls. Where Vertex differs from Rust, Rust's answer wins.

**Built:** [`serial`](https://github.com/vertex-language/serial) (the traits and
the standard library's types) and
[`json`](https://github.com/vertex-language/json) (everything that needs no
macros or features). `hf`, `tensor` and `ollm` can use both now, with
`json.Value` and hand-written impls.

**Left:** `@derive(Serialize, Deserialize)`, `json.value({…})` and the optional
features. They need user-defined macros and features, which Vertex doesn't
have. So most of what's left is compiler work.

## 1. Order of work

1. **Token streams and tentative macro calls** (§2, #1–#2). No behavior change:
   the built-ins and the nine derives run through the new representation.
2. **Hygiene and the expansion loop** (#3–#4). The built-ins and the built-in
   derives become macros in the prelude.
3. **`macro` items** (#5). Then `json.value` lands.
4. **Procedural macros** (#6), with a toy derive end to end to prove the bridge.
5. **Features in `vs.mod`** (#8). Can run alongside 1–4.
6. **`syntax` and `quote`** (#7).
7. **`serial`'s derive**, with every attribute (§5).
8. **`json` 1.0**: the optional features (§6), CI and benchmarks (§7).
9. **Move users over**: `hf` and `ollm` to derived types, with
   `@serial(renameAll = "snake_case")` for OpenAI-style APIs, and `tensor` off
   its private parser.

## 2. The compiler work

Each piece ports the design of the rustc module named beside it.

| # | Piece | Change | Follows |
| --- | --- | --- | --- |
| 1 | **Token trees** | A real `TokenStream`/`TokenTree` in `vsc_ast` (today a 34-line stub): delimited groups, spacing, spans, line breaks. Lex into it, and parse from a token cursor, so source and macro output go through one parser. Attribute arguments stay tokens | `rustc_ast::tokenstream`, `rustc_parse` |
| 2 | **Macro calls** | A `MacCall` form for expressions, statements, items, types and patterns, holding the tokens and the tentative parse (§3) | `rustc_ast::MacCall` |
| 3 | **Hygiene** | `SyntaxContext`, `ExpnId` and `ExpnData` in `vsc_span`, with the transparencies `callSite`, `mixedSite` and `defSite`. Diagnostics say "in this macro call" | `rustc_span::hygiene` |
| 4 | **The expansion loop** | In `vsc_expand`, replacing the `expand_builtins` pass: collect calls, resolve, expand, repeat, interleaved with name resolution. `cfg` and `@cfgAttr` run inside it. `vsc_resolve` gets macro paths, derive helper attributes and the macro prelude | `rustc_expand::expand`, `rustc_resolve::macros` |
| 5 | **`macro` items** | Matchers, fragment specifiers, repetitions, transcription (§4). Exported in `.vlib` metadata | `rustc_expand::mbe` |
| 6 | **Procedural macros** | `type macro` modules, built for the host as dylibs, loaded by `vsc` and run through the client/server bridge. New `library/macros`: `TokenStream`, `TokenTree`, `Group`, `Ident`, `Punct`, `Literal`, `Span`, `Diagnostic`. The tool builds these modules first, and caches them. `CrateType::ProcMacro` already links | `library/proc_macro`, `rustc_expand::proc_macro{,_server}`, `rustc_metadata::creader` |
| 7 | **`syntax` and `quote`** | `syntax` parses all of Vertex's grammar into the shapes of Rust's `syn` (`ItemFn`, `ItemImpl`, `DeriveInput`). `quote` turns templates into tokens | `dtolnay/syn`, `dtolnay/quote` |
| 8 | **Features** | Optional parts of a module, tested with `@cfg(feature = "derive")` (below) | Cargo features |

`vscode-vertex` then colors macro calls, shows expansions, and goes to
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

## 3. Macro calls without `!`

A macro's arguments are tokens, not code, and the parser can't know that
`name` is a macro until name resolution runs. So:

1. **The parser keeps tokens.** For every `name(…)`, `name[…]` and `name {…}` it
   keeps the token tree beside its usual parse. If that parse fails, the error
   is held back.
2. **Resolution decides.** If `name` is a macro, the tokens are expanded and the
   parse is dropped. If it's anything else, the parse is used, and a held-back
   error is reported with today's message.
3. **In item position** these forms aren't otherwise valid, so they are always
   macro calls.

Macros therefore share the value namespace: a nearer function or local of the
same name shadows them. Exception 12 in `usage.md` becomes "macros are called
like functions".

## 4. `macro` items

Rust's planned `macro` item, not `macro_rules!`:

```vertex
public macro hashMap {
    ($($key:expr => $value:expr),* $(,)?) => {{
        var map = HashMap.new()
        $( map.insert($key, $value); )*
        map
    }}
}

let ports = hashMap("http" => 80, "https" => 443)
```

- It's `public` or `internal`, and imported, like any item.
- Names it defines are private to its expansion (`defSite`).
- Matchers and repetitions are `macro_rules!`'s. Line breaks separate arms.

## 5. The rest of `serial`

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

## 6. The rest of `json`

- **`json.value`**, serde_json's `json!`. Commas separate its entries, because
  they are JSON tokens, not Vertex fields:

  ```vertex
  let request = json.value({
      "model": model,
      "messages": [{ "role": "user", "content": prompt }],
      "stream": false,
  })
  ```
- **`preserveOrder`**: `Map` keeps the input's order, on a new `indexmap`
  module (Rust's `indexmap`).
- **`rawValue`**: `&a RawValue` and `Box<RawValue>` keep a piece of the input
  unparsed. `toRawValue` makes one.
- **`arbitraryPrecision`**: `Number` keeps its text exactly.
- **`unboundedDepth`**: `Deserializer.disableRecursionLimit()`.
- **`floatRoundtrip`**: accepted, and changes nothing. Floats are always read
  exactly.

## 7. Testing

- **Macros**: rustc's `ui/macros` tests for `macro` items, and tests that every
  tentative call settles as Rust's `!` would have.
- **The derive**: serde's `test_suite`, and its `ui` tests, where a misused
  attribute must give a clear error at the right span.
- **`json`**: [JSONTestSuite](https://github.com/nst/JSONTestSuite), and the
  comparison with Rust's serde_json (values, text, errors and positions) in CI.
  It has only been run by hand so far.
- **Benchmarks**: [json-benchmark](https://github.com/serde-rs/json-benchmark)'s
  `canada.json`, `citm_catalog.json` and `twitter.json`, typed and as `Value`,
  against Rust on the same machine.

## 8. Open questions

1. **How does `serial` export its derive?** In Rust, `serde` re-exports
   `serde_derive`'s macros, so one import brings the trait and the derive.
   Vertex has no re-exports. `json` gets by with type aliases, but a macro
   can't have one. Rust's answer is `pub use`.
2. **Should the built-in names stay reserved?** As prelude macros, `println` and
   the rest could be shadowed, as in Rust. Today they can't be redefined.
3. **An async `fromReader`?** Rust has none. An adapter over an async
   `io.Reader` would help with `http` bodies too big for memory.

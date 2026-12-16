# Proposed: JSON for Vertex (`serial` and `json`, serde's design)

Written 2026-12-16. A brainstorm, not a settled design, but with one decision
already made: **Vertex takes Rust's answer to JSON whole.** That answer is
serde: a data model and its traits, `@derive(Serialize, Deserialize)` as a
procedural macro, and `serde_json` on top. Vertex keeps the design, the traits,
the attributes and the behavior. It changes three things on the surface:

- **Plain names.** serde's crates become `serial` (serde), `json` (serde_json),
  `macros` (proc_macro) and `syntax` (syn). "serde" is a contraction that means
  nothing to a newcomer, and the names in code should say what they are.
- **Tidier packages.** Helper crates that are separate in Rust only for
  historical reasons fold in: `serde_bytes` and `serde_test` become
  `serial/bytes` and `serial/test`, and `proc-macro2` isn't needed. §3.1 has
  the full table.
- **No `!` on macro calls.** Exception 12 already drops it from the built-ins
  (`println`, `format`, `vec`). This proposal drops it from every macro, so
  serde_json's `json!({…})` is `json.value({…})` (§3.3).

Everything else is Rust's, translated through the fourteen exceptions every
Vertex program already makes (`usage.md`, "The fourteen exceptions"). Two
details follow from those exceptions: declarative macros use Rust's planned
`macro` item rather than `macro_rules!` (§3.4), and token streams carry line
breaks (§9.2).

Rust delivers serde through **user-defined procedural macros**, and today Vertex
has no user-defined macros at all ("There are no user-defined macros",
`usage.md`). So most of this proposal is compiler work: token streams, hygiene,
an expansion loop, declarative `macro` items, procedural macros, and the
`macros`, `syntax` and `quote` packages. That work comes first (§0). JSON
itself is the smaller part.

JSON is used everywhere. The Hugging Face client (`proposed_huggingface.md`),
`ollm`'s OpenAI-style API, `tensor`'s safetensors headers, config files, every
web service. That is why it gets the full treatment rather than a quick parser.

References:

- **Rust**: [serde.rs](https://serde.rs) (data model, attributes, enum
  representations), [`serde`](https://docs.rs/serde/latest/serde/),
  [`serde_json`](https://docs.rs/serde_json/latest/serde_json/),
  [`proc_macro`](https://doc.rust-lang.org/proc_macro/),
  [`proc-macro2`](https://docs.rs/proc-macro2), [`syn`](https://docs.rs/syn),
  [`quote`](https://docs.rs/quote),
  [declarative macros 2.0](https://github.com/rust-lang/rust/issues/39412)
  (the `macro` item), and the rustc dev guide's chapters on
  [macro expansion](https://rustc-dev-guide.rust-lang.org/macro-expansion.html)
  and [hygiene](https://rustc-dev-guide.rust-lang.org/macro-expansion.html#hygiene-and-hierarchies).
- **vsc today**, read 2026-12-16:
  - `vsc_builtin_macros` expands the built-ins by name (exception 12) and
    generates `@derive` impls as source text for a fixed list of nine traits.
  - `vsc_ast/src/tokenstream.rs` is a 34-line stub.
  - `vsc_span` has no hygiene ("a `Span` is just a byte range").
  - `vsc_expand` holds only `cfg`, module loading and the test harness.
  - `CrateType::ProcMacro` and proc-macro dylib linking survive in
    `vsc_session` and `vsc_codegen_ssa`.
  - `macro` is already a reserved keyword (`vsc_span/src/symbol.rs`).
  - Tokens carry `line_break_before` (exception 10).
- **Vertex std**: core already has `int128`/`uint128`, `where` clauses,
  higher-ranked bounds (`for<a>`), `FromStr`, `fmt.Display`, `error.Error`,
  correct float parsing (`num/dec2flt.vs`) and shortest float printing (Ryū,
  `fmt/float.vs`). alloc has `SortedMap` (Rust's `BTreeMap`); std has
  `HashMap`, `HashSet`, `io.BlockingReader` and `io.BlockingWriter`.

---

## 0. What has to come first

In the order they depend on each other. Each row names the rustc crate or
module being followed. "Follow rustc" means port its design. It doesn't mean
reinvent it.

| # | Piece | What it is | Today in vsc | Follows |
| --- | --- | --- | --- | --- |
| 1 | **Token trees** | A real `TokenStream`/`TokenTree` (delimited groups, spacing, spans, line breaks) in `vsc_ast`. Attribute arguments and macro arguments kept as token streams, and a parser that can parse from one | A 34-line stub. Attributes are parsed straight into fixed shapes | `rustc_ast::tokenstream`, `rustc_parse::parser` (parsing from a `TokenCursor`) |
| 2 | **Macro calls in the syntax** | `name(…)`, `name[…]` and `name {…}` kept as tokens until name resolution says whether `name` is a macro (§3.3), in expression, statement, item, type and pattern position | None. Built-ins are ordinary calls recognized by their reserved names (exception 12) | `rustc_ast::MacCall`, `rustc_parse`, with the `!` replaced by resolution |
| 3 | **Hygiene** | `Span` gains a `SyntaxContext`, plus `ExpnId`/`ExpnData` recording which expansion made each token, with the transparencies `callSite`, `mixedSite` and `defSite`. Diagnostics say "in this macro call" | None | `rustc_span::hygiene` |
| 4 | **The expansion loop** | Collect calls, resolve each macro's path, expand, and repeat until nothing is left, interleaved with name resolution (macros are imported like anything else). Derive helper attributes. The built-ins and the nine built-in derives become macros in the prelude, as in Rust | A single pass, `expand_builtins`, over a fixed list of names | `rustc_expand::expand`, `rustc_resolve::macros`, `rustc_builtin_macros` |
| 5 | **`macro` items** | Declarative macros: matchers, fragment specifiers (`expr`, `ident`, `ty`, `tt`, …), repetitions, transcription. Written with Rust's macros 2.0 syntax, `public macro name { … }`, rather than `macro_rules!` (§3.4) | None, though `macro` is reserved | `rustc_expand::mbe` (shared by `macro_rules!` and `macro`) |
| 6 | **Procedural macros** | A `macro` module type, built for the host, loaded by `vsc` as a dynamic library, and run through rustc's client/server bridge. Function-like (`@macro`), derive (`@deriveMacro(Name, attributes(helper))`) and attribute (`@attributeMacro`) macros | The crate type exists, and so does dylib linking. No bridge, no loader, no `macros` package | `library/proc_macro` (the bridge), `rustc_expand::proc_macro{,_server}`, `rustc_metadata::creader` (loading) |
| 7 | **`syntax` and `quote`** | The packages proc macros are written with, Rust's `syn` and `quote`: `syntax` parses Vertex syntax into a typed tree, and `quote` turns code templates back into tokens. Rust's third, `proc-macro2`, isn't needed: `macros` works outside a macro too (§3.1) | None | `dtolnay/syn`, `dtolnay/quote` |
| 8 | **Features** | Cargo's `[features]`: named optional parts of a module, enabled by whoever requires it, tested with `@cfg(feature = "derive")`. `serial`'s `derive`, `std`, `alloc` and `rc`, and `json`'s `preserveOrder`, `arbitraryPrecision`, `rawValue`, `floatRoundtrip` and `unboundedDepth` all use them | `vs.mod` has `require`, `link` and `@cfg` on the target only | Cargo features, written in `vs.mod`'s Go-like syntax (§9.4) |

Then the JSON modules themselves:

| # | Module | Rust original |
| --- | --- | --- |
| 9 | `serial`: the data model, `Serialize`/`Deserialize` and their machinery, impls for every std type | `serde-rs/serde` (`serde/`) |
| 10 | `serial`'s derive: `@derive(Serialize, Deserialize)` with every `@serial(…)` attribute | `serde-rs/serde` (`serde_derive/`, `serde_derive_internals/`) |
| 11 | `json` | `serde-rs/json` |
| 12 | `indexmap`, for `json`'s `preserveOrder` | `indexmap-rs/indexmap` |

**JSON doesn't have to wait for all of it.** In Rust, `serde` without its
`derive` feature, and `serde_json`'s `Value`, need no macros: `Value`'s
`Serialize` and `Deserialize` are written by hand. So `serial` (traits only)
and `json` (everything except the `json.value` macro) can ship now: every
language feature they use already exists. That's exactly how a Rust user with
`default-features = false` uses them, so it isn't a deviation. The Hugging Face
client and `tensor` can use `json.Value` and hand-written impls from day one,
and `@derive` arrives with step 8 (§13).

---

## 1. Where things stand

| Piece | Today | Needed |
| --- | --- | --- |
| JSON | None. std's `encoding` has `base64` and `hex`. `tensor` plans a private parser for safetensors headers | `serial` + `json` |
| Derives | Nine built-in traits, generated as text inside the compiler: `Debug`, `Clone`, `Copy`, `PartialEq`, `Eq`, `PartialOrd`, `Ord`, `Hash`, `Default`. Anything else is "unknown derive trait" | Derive macros from any module (§0 #4, #6) |
| User macros | None | `macro` items and procedural macros (§0 #5, #6) |
| Numbers | `int8`–`int128`, `uint8`–`uint128`, `float32`, `float64` (plus `float16`, `bfloat16`); correct parsing and shortest printing in core | Enough: `json` uses them instead of the `ryu` and `lexical` crates |
| Maps | `SortedMap` (alloc), `HashMap` (std) | `indexmap` for `preserveOrder` |
| I/O | `io.BlockingReader`/`BlockingWriter` (Rust's `Read`/`Write`) and async `io.Reader`/`Writer` | Enough. `json` is synchronous, as serde_json is (§7.8) |

---

## 2. The decision, and what it costs

serde is the most-used crate in Rust, and its design has held up since 1.0 in
2017, across dozens of formats. Vertex already follows Rust everywhere outside
the fourteen exceptions, so following it here keeps one mental model: anyone
who knows serde knows Vertex's JSON, every serde guide and Stack Overflow
answer applies after the mechanical translation, and porting a format crate
(TOML, YAML, MessagePack, CBOR, bincode) is a transliteration, with the names
of §3.

What comes with it, accepted knowingly:

- **Procedural macros are a large feature** (§0 #1–#7), and they run arbitrary
  code at build time, as in Rust.
- **Build time.** `syntax`, like Rust's `syn`, is heavy. Rust has the same
  problem, and the same mitigations apply: its features, and caching macro
  builds.
- **The orphan rule** decides who can implement `Serialize` for a type. As in
  Rust, a library adds an optional feature (`serial`) for its impls, and
  types from elsewhere use `@serial(remote = "…")` or a newtype.
- **serde's decoding machinery** (`Visitor`, `MapAccess`, `DeserializeSeed`)
  is complex for anyone writing a format by hand. Almost nobody else sees it.

---

## 3. Names

### 3.1 The modules

serde's names are its authors' branding: `serde` is
"**ser**ialize/**de**serialize" squeezed into one word, `syn` is short for syntax, and `proc_macro2` exists
only to work around a Rust limitation. Vertex keeps the design and gives each
piece a plain name:

| Rust crate | Vertex | Import | Why this name |
| --- | --- | --- | --- |
| `serde` | **`serial`**, repo `vertex-language/serial` | `import { Serialize, Deserialize } from "serial"` | Says "serialization" in plain English, and reads well on a field: `@serial(rename = "sha")`. Kotlin uses the same root (`kotlinx.serialization`, `@SerialName`) |
| `serde_bytes` | **`serial/bytes`**, a package in `serial` | `import { Bytes, ByteBuf } from "serial/bytes"` | A separate crate in Rust only because serde 1.0 can't add to its own API. Folded in |
| `serde_derive` | **`serial_derive`**, a `type macro` module in the same repo (§9.4) | (never: `serial` re-exports it behind its `derive` feature) | Users never write it. A procedural macro has to be its own module, because it's built for the host |
| `serde_json` | **`json`**, repo `vertex-language/json` | `import "json"` | What it is. The format crate needs no prefix once the traits are in `serial` |
| `proc_macro` | **`macros`**, shipped with the toolchain in `library/macros`, beside `core`, `alloc` and `std` | `import "macros"` | What it's for. `macro` itself is a keyword |
| `proc-macro2` | (none) | | Rust needs it because `proc_macro` works only inside a running macro. Vertex's `macros` works anywhere (tests, tools), so `syntax` and `quote` use it directly |
| `syn` | **`syntax`**, repo `vertex-language/syntax` | `import "syntax"` | The word `syn` abbreviates |
| `quote` | **`quote`**, repo `vertex-language/quote` | `import { quote } from "quote"` | Already a plain word |
| `indexmap` | **`indexmap`**, repo `vertex-language/indexmap` | `import { IndexMap } from "indexmap"` | Already says what it is |
| `serde_test` | **`serial/test`**, a package in `serial` | `import "serial/test"` | |

Bare import names belong to the Vertex project (`usage.md`, imports), so these
are official modules, like `http` and `tls`.

Other names considered for `serial`:

- `codec`: most people think of audio and video codecs.
- `serialize`: stutters (`import { Serialize } from "serialize"`), and it's
  long on every renamed field.
- `encoding`: std already has it (`encoding/base64`, `encoding/hex`), and an
  official module can't share a bare name with std.
- `serde`: opaque to anyone who hasn't used Rust.

The clash with serial ports is avoided the way Rust avoids it: a hardware
package would be `serialport`.

### 3.2 Translating serde's API

The exceptions apply, and so do the new names. Everything else is written as
in Rust.

| Rule | Rust | Vertex |
| --- | --- | --- |
| 1 imports | `use serde::{Serialize, Deserialize};` | `import { Serialize, Deserialize } from "serial"` |
| 2 types | `&str`, `String`, `u64`, `usize`, `Vec<u8>` | `&string`, `string`, `uint64`, `uint`, `Vec<uint8>` |
| 7 paths | `serde_json::from_str`, `S::Ok`, `de::Error` | `json.fromStr`, `S.Ok`, `de.Error` |
| 9 attributes | `#[derive(Serialize)]`, `#[serde(rename_all = "camelCase")]` | `@derive(Serialize)`, `@serial(renameAll = "camelCase")` |
| 11 case | `serialize_struct`, `visit_map`, `skip_serializing_if` | `serializeStruct`, `visitMap`, `skipSerializingIf` |
| 12 macro calls | `json!({…})`, `quote! {…}` | `json.value({…})`, `quote {…}` (§3.3) |
| 13 lifetimes | `Deserialize<'de>`, `&'de str` | `Deserialize<de>`, `&de string` |
| 14 closures | `\|v\| v.is_empty()` | `func(v) { v.isEmpty() }` |
| names | `#[proc_macro_derive(Serialize, attributes(serde))]`, `#[proc_macro]`, `#[proc_macro_attribute]`, `proc-macro = true` | `@deriveMacro(Serialize, attributes(serial))`, `@macro`, `@attributeMacro`, `type macro` |

Three rules for the details:

- **Method names keep Rust's type abbreviations**, camelCased, as std already
  does (`Duration.fromSecsF64`, `char.fromU32`). So: `serializeI64`,
  `visitU8`, `Value.asF64`. Not `serializeInt64`. `fromStr` stays too: Vertex
  kept Rust's `FromStr` trait.
- **Attribute keys and feature names are camelCased like every other
  identifier** (`renameAll`, `denyUnknownFields`, `preserveOrder`). **String
  values are data, so they stay as written**: `renameAll = "snake_case"` still
  means `snake_case`. Vertex fields are already camelCase, so with no attribute
  they serialize as camelCase. Talking to a `snake_case` API (OpenAI, most
  Python services) is `@serial(renameAll = "snake_case")`.
- **serde_json's `json!` becomes the `value` macro in `json`**, called as
  `json.value({…})`. Without the `!`, a macro named `json` inside the package
  `json` would be called `json.json(…)`. `value` says what it builds, a
  `json.Value`.

### 3.3 Macro calls without `!`

Rust needs the `!` for a reason: a macro's arguments are tokens, not code (the
`{"model": model}` inside `json!(…)` isn't a valid expression), so the parser
has to know it's looking at a macro before it parses them. And a macro is
found by name resolution, which runs after parsing. Vertex gets the same
information a different way:

1. **The parser keeps tokens.** For every `name(…)`, `name[…]` and
   `name {…}`, the parser keeps the token tree between the delimiters,
   alongside its usual parse. If the usual parse fails, the error is held back
   rather than reported.
2. **Resolution decides.** When the expansion loop resolves `name` (a path:
   `json.value`, `quote`, `vec`) and finds a macro, the tokens are expanded and
   the parse is thrown away. When it finds anything else (a function, a struct
   for `Point { x: 1 }`, a variable for `a[i]`), the parse is used, and a
   held-back error is reported then, with the same message as today.
3. **In item position**, `name {…}` and `name(…)` are otherwise not valid
   syntax, so they are always macro calls there. In statement position they
   are settled by resolution, like any expression.

What this costs, compared with Rust:

- **Macros share the value namespace.** Rust keeps macros in a namespace of
  their own, so `json!` and a function `json` can coexist. In Vertex a macro is
  named like a function. A local or a function with the same name in a nearer
  scope shadows it, as with any name.
- **The parser holds onto tokens for every call.** Tokens are already produced
  by the lexer, so this is memory for the duration of expansion, not new work.
  Calls whose tokens turn out not to belong to a macro are dropped once
  resolved.
- **Readers lose the `!` cue.** Macros are named like functions on purpose,
  and the editor colors macro calls differently (`vscode-vertex`'s semantic
  tokens), as Swift does for its macros.

The built-ins fit the same rule: `println`, `format` and `vec` become ordinary
macros in the prelude. Exception 12's row becomes "`println!`, `vec!`,
`json!` → `println`, `vec`, `json.value`: macros are called like functions".

### 3.4 `macro` instead of `macro_rules!`

Rust has two syntaxes for declarative macros: `macro_rules!`, and its planned
successor, the `macro` item from "declarative macros 2.0". Vertex takes the
successor, which also needs no `!`:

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

- **Visibility is `public`/`internal`**, like any item, instead of
  `#[macro_export]`, and a macro is imported like any item:
  `import { hashMap } from "./util"`.
- **Hygiene is the 2.0 kind**: names a macro defines are private to its
  expansion (`defSite`), so a macro's `map` can't collide with a caller's
  `map`.
- **The matcher and transcriber are Rust's**, shared with `macro_rules!` in
  rustc (`mbe`), so the fragment specifiers and repetition rules are the same.
  Arms are separated by line breaks (exception 10).

---

## 4. The data model

serde's 29 types, which every format maps to and from. Vertex types per
exception 2:

| serde type | Vertex values | JSON |
| --- | --- | --- |
| `bool` | `bool` | `true` / `false` |
| `i8` `i16` `i32` `i64` `i128` | `int8` … `int128`, `int` | number |
| `u8` `u16` `u32` `u64` `u128` | `uint8` … `uint128`, `uint` | number |
| `f32` `f64` | `float32`, `float64` (`float16`, `bfloat16` widen to `f32`) | number; NaN and ±∞ become `null` |
| `char` | `char` | one-character string |
| `string` | `string`, `&string` | string |
| `byte array` | `&[uint8]` through `serial/bytes` (Rust's `serde_bytes`) | array of numbers |
| `option` | `Option<T>` | `null` or the value |
| `unit` | `()` | `null` |
| `unit_struct` | `struct Unit` | `null` |
| `unit_variant` | `E.A` | `"A"` |
| `newtype_struct` | `struct Meters(float64)` | the inner value |
| `newtype_variant` | `E.N(1)` | `{"N": 1}` |
| `seq` | `Vec<T>`, `[T]`, `HashSet<T>`, `Deque<T>` | array |
| `tuple` | `(A, B)`, `[T; N]` | array |
| `tuple_struct` | `struct Rgb(uint8, uint8, uint8)` | array |
| `tuple_variant` | `E.T(1, 2)` | `{"T": [1, 2]}` |
| `map` | `HashMap<K, V>`, `SortedMap<K, V>` | object |
| `struct` | `struct S { a: int32 }` | object |
| `struct_variant` | `E.S { a: 1 }` | `{"S": {"a": 1}}` |

`serial` implements `Serialize` and `Deserialize` for all of these std
types, and also for `Box`, `Rc`/`Arc` (behind the `rc` feature, as in Rust),
`Cow`, `Result`, `Duration`, `SystemTime`, `path.Path`/`PathBuf`, the `net` address
types, the `num.NonZero` types, `Wrapping`, `Reverse`, `PhantomData`, `Range`
and `Bound`.

A **`class`** (exception 3, Rust's `Rc<RefCell<T>>`) serializes as
`Rc<RefCell<T>>` does with the `rc` feature: by value, each reference
separately. Shared objects are duplicated and cycles overflow the stack. The
same rule as Rust, and the same warning in the docs.

---

## 5. `serial`, the traits

As in Rust, with only the exceptions applied. Abridged; each `…` row is the
whole family (`I8` through `I128`, `U8` through `U128`, `F32`, `F64`).

### 5.1 Serializing

```vertex
public trait Serialize {
    func serialize<S: Serializer>(&self, serializer: S) -> Result<S.Ok, S.Error>
}

public trait Serializer: Sized {
    type Ok
    type Error: ser.Error
    type SerializeSeq: SerializeSeq<Ok = Self.Ok, Error = Self.Error>
    type SerializeTuple: SerializeTuple<Ok = Self.Ok, Error = Self.Error>
    type SerializeTupleStruct: SerializeTupleStruct<Ok = Self.Ok, Error = Self.Error>
    type SerializeTupleVariant: SerializeTupleVariant<Ok = Self.Ok, Error = Self.Error>
    type SerializeMap: SerializeMap<Ok = Self.Ok, Error = Self.Error>
    type SerializeStruct: SerializeStruct<Ok = Self.Ok, Error = Self.Error>
    type SerializeStructVariant: SerializeStructVariant<Ok = Self.Ok, Error = Self.Error>

    func serializeBool(self, v: bool) -> Result<Self.Ok, Self.Error>
    func serializeI64(self, v: int64) -> Result<Self.Ok, Self.Error>       // … I8 to I128, U8 to U128
    func serializeF64(self, v: float64) -> Result<Self.Ok, Self.Error>     // … F32
    func serializeChar(self, v: char) -> Result<Self.Ok, Self.Error>
    func serializeStr(self, v: &string) -> Result<Self.Ok, Self.Error>
    func serializeBytes(self, v: &[uint8]) -> Result<Self.Ok, Self.Error>
    func serializeNone(self) -> Result<Self.Ok, Self.Error>
    func serializeSome<T: ?Sized + Serialize>(self, value: &T) -> Result<Self.Ok, Self.Error>
    func serializeUnit(self) -> Result<Self.Ok, Self.Error>
    func serializeUnitStruct(self, name: &static string) -> Result<Self.Ok, Self.Error>
    func serializeUnitVariant(self, name: &static string, variantIndex: uint32, variant: &static string) -> Result<Self.Ok, Self.Error>
    func serializeNewtypeStruct<T: ?Sized + Serialize>(self, name: &static string, value: &T) -> Result<Self.Ok, Self.Error>
    func serializeNewtypeVariant<T: ?Sized + Serialize>(self, name: &static string, variantIndex: uint32, variant: &static string, value: &T) -> Result<Self.Ok, Self.Error>
    func serializeSeq(self, len: Option<uint>) -> Result<Self.SerializeSeq, Self.Error>
    func serializeTuple(self, len: uint) -> Result<Self.SerializeTuple, Self.Error>
    func serializeTupleStruct(self, name: &static string, len: uint) -> Result<Self.SerializeTupleStruct, Self.Error>
    func serializeTupleVariant(self, name: &static string, variantIndex: uint32, variant: &static string, len: uint) -> Result<Self.SerializeTupleVariant, Self.Error>
    func serializeMap(self, len: Option<uint>) -> Result<Self.SerializeMap, Self.Error>
    func serializeStruct(self, name: &static string, len: uint) -> Result<Self.SerializeStruct, Self.Error>
    func serializeStructVariant(self, name: &static string, variantIndex: uint32, variant: &static string, len: uint) -> Result<Self.SerializeStructVariant, Self.Error>

    // Provided:
    func collectSeq<I: IntoIterator>(self, iter: I) -> Result<Self.Ok, Self.Error> where I.Item: Serialize
    func collectMap<K: Serialize, V: Serialize, I: IntoIterator<Item = (K, V)>>(self, iter: I) -> Result<Self.Ok, Self.Error>
    func collectStr<T: ?Sized + fmt.Display>(self, value: &T) -> Result<Self.Ok, Self.Error>
    func isHumanReadable(&self) -> bool
}

public trait SerializeStruct {
    type Ok
    type Error: ser.Error
    func serializeField<T: ?Sized + Serialize>(&mut self, key: &static string, value: &T) -> Result<(), Self.Error>
    func skipField(&mut self, key: &static string) -> Result<(), Self.Error>
    func end(self) -> Result<Self.Ok, Self.Error>
}
// SerializeSeq, SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
// SerializeMap (serializeKey, serializeValue, serializeEntry) and
// SerializeStructVariant follow the same shape.
```

### 5.2 Deserializing

```vertex
public trait Deserialize<de>: Sized {
    func deserialize<D: Deserializer<de>>(deserializer: D) -> Result<Self, D.Error>
}

/// A type that borrows nothing from the input: `for<de> Deserialize<de>`.
public trait DeserializeOwned: for<de> Deserialize<de> {}

public trait Deserializer<de>: Sized {
    type Error: de.Error

    func deserializeAny<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeBool<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeI64<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>   // … and the other numbers
    func deserializeChar<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeStr<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeString<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeBytes<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeByteBuf<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeOption<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeUnit<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeUnitStruct<V: Visitor<de>>(self, name: &static string, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeNewtypeStruct<V: Visitor<de>>(self, name: &static string, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeSeq<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeTuple<V: Visitor<de>>(self, len: uint, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeTupleStruct<V: Visitor<de>>(self, name: &static string, len: uint, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeMap<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeStruct<V: Visitor<de>>(self, name: &static string, fields: &static [&static string], visitor: V) -> Result<V.Value, Self.Error>
    func deserializeEnum<V: Visitor<de>>(self, name: &static string, variants: &static [&static string], visitor: V) -> Result<V.Value, Self.Error>
    func deserializeIdentifier<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func deserializeIgnoredAny<V: Visitor<de>>(self, visitor: V) -> Result<V.Value, Self.Error>
    func isHumanReadable(&self) -> bool
}

public trait Visitor<de>: Sized {
    type Value
    func expecting(&self, formatter: &mut fmt.Formatter) -> fmt.Result

    // Each has a default that fails with `invalidType`:
    func visitBool<E: de.Error>(self, v: bool) -> Result<Self.Value, E>
    func visitI64<E: de.Error>(self, v: int64) -> Result<Self.Value, E>              // … and the other numbers
    func visitStr<E: de.Error>(self, v: &string) -> Result<Self.Value, E>
    func visitBorrowedStr<E: de.Error>(self, v: &de string) -> Result<Self.Value, E> // zero-copy
    func visitString<E: de.Error>(self, v: string) -> Result<Self.Value, E>
    func visitBytes<E: de.Error>(self, v: &[uint8]) -> Result<Self.Value, E>
    func visitBorrowedBytes<E: de.Error>(self, v: &de [uint8]) -> Result<Self.Value, E>
    func visitByteBuf<E: de.Error>(self, v: Vec<uint8>) -> Result<Self.Value, E>
    func visitNone<E: de.Error>(self) -> Result<Self.Value, E>
    func visitSome<D: Deserializer<de>>(self, deserializer: D) -> Result<Self.Value, D.Error>
    func visitUnit<E: de.Error>(self) -> Result<Self.Value, E>
    func visitNewtypeStruct<D: Deserializer<de>>(self, deserializer: D) -> Result<Self.Value, D.Error>
    func visitSeq<A: SeqAccess<de>>(self, seq: A) -> Result<Self.Value, A.Error>
    func visitMap<A: MapAccess<de>>(self, map: A) -> Result<Self.Value, A.Error>
    func visitEnum<A: EnumAccess<de>>(self, data: A) -> Result<Self.Value, A.Error>
}
```

`SeqAccess` (`nextElement`, `nextElementSeed`, `sizeHint`), `MapAccess`
(`nextKey`, `nextValue`, `nextEntry` and their `Seed` forms), `EnumAccess`,
`VariantAccess` and `DeserializeSeed` are as in Rust. So are the error traits:
`ser.Error.custom`, and `de.Error.custom`, `invalidType`, `invalidValue`,
`invalidLength`, `unknownVariant`, `unknownField`, `missingField` and
`duplicateField`, with `de.Unexpected` and `de.Expected`. So are the helpers
`de.IgnoredAny`, `de.IntoDeserializer` and the `de.value` deserializers.

### 5.3 Package layout

Rust's modules become Vertex packages (a folder is a package):

| Package | Rust | Holds |
| --- | --- | --- |
| `serial` | `serde` | `Serialize`, `Serializer`, `Deserialize`, `Deserializer`, `DeserializeOwned`, and the derive macros behind the `derive` feature |
| `serial/ser` | `serde::ser` | `SerializeSeq` and the other compound traits, `ser.Error`, `Impossible` |
| `serial/de` | `serde::de` | `Visitor`, `SeqAccess`, `MapAccess`, `EnumAccess`, `VariantAccess`, `DeserializeSeed`, `de.Error`, `Unexpected`, `Expected`, `IgnoredAny`, `IntoDeserializer` |
| `serial/de/value` | `serde::de::value` | Deserializers over plain values (`StrDeserializer`, `MapDeserializer`, …) |
| `serial/bytes` | the `serde_bytes` crate | `Bytes`, `ByteBuf`, and `with = "serial.bytes"` for `Vec<uint8>` fields |
| `serial/test` | the `serde_test` crate | `Token`, `assertTokens`, `assertSerTokens`, `assertDeTokens` |

---

## 6. The derive

### 6.1 Use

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
    siblings: Vec<Sibling>
}

@derive(Serialize, Deserialize, Debug)
struct Sibling {
    rfilename: string
}
```

`@derive(Serialize)` resolves `Serialize` by name, as in Rust. The `serial`
package exports both the trait and the derive macro of that name, behind its
`derive` feature. `@derive(Debug)` resolves to the built-in derive macro in the
prelude, as before. Only the mechanism moves (§0 #4).

### 6.2 Every attribute

These are serde's attributes, camelCased (§3.2). Paths in strings (`with`,
`serializeWith`, `default = "…"`, `skipSerializingIf`, `bound`) use Vertex
paths: `"Option.isNone"`, `"crate.util.hexBytes"`.

**On a struct or enum:**

| Vertex | Rust | Does |
| --- | --- | --- |
| `rename = "n"` | `rename` | Name used by the format (also `rename(serialize = …, deserialize = …)`) |
| `renameAll = "…"` | `rename_all` | `lowercase`, `UPPERCASE`, `PascalCase`, `camelCase`, `snake_case`, `SCREAMING_SNAKE_CASE`, `kebab-case`, `SCREAMING-KEBAB-CASE` |
| `renameAllFields = "…"` | `rename_all_fields` | The same, for every struct variant's fields |
| `denyUnknownFields` | `deny_unknown_fields` | Error on unknown keys instead of ignoring them |
| `tag = "t"` | `tag` | Internally tagged enum (§6.3) |
| `tag = "t", content = "c"` | `tag`, `content` | Adjacently tagged enum |
| `untagged` | `untagged` | Untagged enum |
| `bound = "T: X"` | `bound` | Replace the inferred `where` clause |
| `default`, `default = "path"` | `default` | Missing fields come from `Default` or the function |
| `remote = "Type"` | `remote` | Derive for a type from another module (orphan rule) |
| `transparent` | `transparent` | A one-field struct is (de)serialized as its field |
| `from = "T"`, `tryFrom = "T"`, `into = "T"` | `from`, `try_from`, `into` | Go through another type |
| `crate = "path"` | `crate` | Where `serial` is, for re-exporting modules |
| `expecting = "…"` | `expecting` | The "expected …" text in errors |
| `variantIdentifier`, `fieldIdentifier` | `variant_identifier`, `field_identifier` | Identifier enums |

**On an enum variant:** `rename`, `alias`, `renameAll`, `skip`,
`skipSerializing`, `skipDeserializing`, `serializeWith`, `deserializeWith`,
`with`, `bound`, `borrow`, `other` and `untagged`.

**On a field:** `rename`, `alias`, `default`, `default = "path"`, `flatten`,
`skip`, `skipSerializing`, `skipDeserializing`, `skipSerializingIf = "path"`,
`serializeWith`, `deserializeWith`, `with = "module"`, `borrow`,
`borrow = "a + b"`, `bound` and `getter`.

### 6.3 Enum representations

serde's four, with the same defaults:

```vertex
@derive(Serialize, Deserialize)
enum Message {
    Request {
        id: string
        method: string
    }
    Ping
}
```

| Attribute | `Message.Request { id: "1", method: "info" }` |
| --- | --- |
| (none: external) | `{"Request": {"id": "1", "method": "info"}}` |
| `@serial(tag = "type")` | `{"type": "Request", "id": "1", "method": "info"}` |
| `@serial(tag = "t", content = "c")` | `{"t": "Request", "c": {"id": "1", "method": "info"}}` |
| `@serial(untagged)` | `{"id": "1", "method": "info"}` |

### 6.4 What it generates

The output is the same as Rust's, in Vertex syntax. For `struct Sibling {
rfilename: string }`, abridged:

```vertex
implement Serialize for Sibling {
    func serialize<S: Serializer>(&self, serializer: S) -> Result<S.Ok, S.Error> {
        var state = serializer.serializeStruct("Sibling", 1)?
        state.serializeField("rfilename", &self.rfilename)?
        state.end()
    }
}

implement<de> Deserialize<de> for Sibling {
    func deserialize<D: Deserializer<de>>(deserializer: D) -> Result<Self, D.Error> {
        enum Field {
            Rfilename
            Ignore
        }
        // implement Deserialize for Field: "rfilename" is Rfilename, anything else Ignore

        struct SiblingVisitor
        implement<de> Visitor<de> for SiblingVisitor {
            type Value = Sibling
            func expecting(&self, f: &mut fmt.Formatter) -> fmt.Result {
                f.writeStr("struct Sibling")
            }
            func visitMap<A: MapAccess<de>>(self, map: A) -> Result<Sibling, A.Error> {
                var map = map
                var rfilename: Option<string> = None
                while let Some(key) = map.nextKey<Field>()? {
                    match key {
                        Field.Rfilename => {
                            if rfilename.isSome() { return Err(de.Error.duplicateField("rfilename")) }
                            rfilename = Some(map.nextValue()?)
                        }
                        Field.Ignore => { map.nextValue<de.IgnoredAny>()? }
                    }
                }
                let rfilename = rfilename.okOr(de.Error.missingField("rfilename"))?
                Ok(Sibling { rfilename })
            }
            // visitSeq, for formats that write structs as sequences
        }
        deserializer.deserializeStruct("Sibling", &["rfilename"], SiblingVisitor)
    }
}
```

The generated code uses line breaks the way hand-written Vertex does. Tokens
from `quote` keep the line breaks written in its template (§9.2).

---

## 7. `json`

### 7.1 Functions

| Vertex | Rust | |
| --- | --- | --- |
| `fromStr<a, T: Deserialize<a>>(s: &a string) -> Result<T>` | `from_str` | Borrows from `s` where the type allows |
| `fromSlice<a, T: Deserialize<a>>(v: &a [uint8]) -> Result<T>` | `from_slice` | |
| `fromReader<R: io.BlockingReader, T: DeserializeOwned>(r: R) -> Result<T>` | `from_reader` | Wrap the reader in `io.BufReader`, as in Rust |
| `fromValue<T: DeserializeOwned>(v: Value) -> Result<T>` | `from_value` | |
| `toString`, `toStringPretty` | `to_string`, `to_string_pretty` | `-> Result<string>` |
| `toVec`, `toVecPretty` | `to_vec`, `to_vec_pretty` | `-> Result<Vec<uint8>>` |
| `toWriter`, `toWriterPretty` | `to_writer`, `to_writer_pretty` | `W: io.BlockingWriter` |
| `toValue<T: Serialize>(v: T) -> Result<Value>` | `to_value` | |
| `value(…)`, a macro | `json!` | §7.4 |

`json.Result<T>` is `Result<T, json.Error>`.

### 7.2 `Value`, `Map`, `Number`

```vertex
public enum Value {
    Null
    Bool(bool)
    Number(Number)
    String(string)
    Array(Vec<Value>)
    Object(Map<string, Value>)
}
```

- **Access:** `v["key"]` and `v[0]` give `Value.Null` when the key or index is
  missing, through `Index`, as in Rust. `get`/`getMut` return an `Option`.
  `pointer("/siblings/0/rfilename")` and `pointerMut` follow RFC 6901.
- **Tests and conversions:** `isNull`, `isBoolean`, `isNumber`, `isI64`,
  `isU64`, `isF64`, `isString`, `isArray`, `isObject`; `asBool`, `asI64`,
  `asU64`, `asF64`, `asStr`, `asArray`, `asArrayMut`, `asObject`,
  `asObjectMut`, `asNull`; `take`.
- **`From`** impls for every number type, `bool`, `string`, `&string`, `Vec`,
  `Map`, `Option` and `()`. `Value` itself implements `Serialize`,
  `Deserialize` and `Display`: `{}` is compact and `{:#}` pretty, as in Rust.
- **`Map<string, Value>`** wraps `SortedMap` (sorted keys) by default, or
  `indexmap.IndexMap` (input order) with the `preserveOrder` feature. Its
  methods are the same as Rust's.
- **`Number`** holds a `uint64`, an `int64` or a `float64`. It has `isI64`,
  `isU64`, `isF64`, `asI64`, `asU64`, `asF64`, and `fromF64` (`None` for NaN
  and ±∞). With `arbitraryPrecision` it keeps the number's text exactly.

### 7.3 Errors

`json.Error` has `line()`, `column()` and `classify() -> Category`
(`Io`, `Syntax`, `Data`, `Eof`). It also has `isIo`, `isSyntax`, `isData`,
`isEof` and `ioErrorKind()`. Its `Display` matches Rust's:
`expected value at line 1 column 1`, `missing field "id" at line 3 column 1`.

### 7.4 `json.value`

serde_json's `json!`, a declarative macro (§0 #5) with the same rules,
renamed for the reason in §3.2:

```vertex
import "json"

let request = json.value({
    "model": model,
    "messages": [{ "role": "user", "content": prompt }],
    "stream": false,
})
```

Commas separate the entries here, because these are JSON tokens inside a
macro call, not Vertex fields. Exception 10 doesn't reach into macro
arguments.

### 7.5 Streams, raw values, formatting

- **`Deserializer.fromStr(s).intoIter<T>()`** is a `StreamDeserializer`, for
  concatenated or newline-delimited JSON (NDJSON, streamed chat responses).
  Its `byteOffset()` tells where it stopped.
- **`RawValue`** (`rawValue` feature): `&a RawValue` and `Box<RawValue>` keep
  a piece of the input unparsed. `toRawValue` makes one.
- **Formatting:** `json/ser`'s `Formatter`, `CompactFormatter` and
  `PrettyFormatter.withIndent(b"    ")`, with
  `Serializer.withFormatter(writer, formatter)`.
- **Recursion limit:** 128 levels, as in Rust.
  `Deserializer.disableRecursionLimit()` removes it, with the
  `unboundedDepth` feature.

### 7.6 Numbers, exactly

- **Printing** uses core's Ryū (`fmt/float.vs`) and its integer formatting
  instead of the `ryu` and `itoa` crates. The output is the same: shortest
  round-trip digits, so `0.1` prints as `0.1`.
- **Parsing.** Rust's serde_json parses floats with a fast path that can be one
  ULP off unless `float_roundtrip` is enabled. Vertex's core parser
  (`num/dec2flt.vs`) is already correctly rounded, so it is used for both, and
  `floatRoundtrip` is accepted and changes nothing. This is the one place
  results differ from Rust's default, and only by being right.
- **Integers:** a number with no fraction or exponent that fits `uint64` or
  `int64` stays an integer. Anything else is a `float64`, as in Rust.

### 7.7 Packages

serde_json's modules, as packages. The root re-exports what most programs
use, as serde_json's does, so `json.fromStr`, `json.Value` and `json.Error`
need only `import "json"`.

| Package | Rust | Holds |
| --- | --- | --- |
| `json` | `serde_json` | `fromStr`, `fromSlice`, `fromReader`, `toString`, `toVec`, `toWriter` and their `Pretty` forms, `toValue`, `fromValue`, the `value` macro, and re-exports of `Value`, `Map`, `Number`, `Error`, `Result`, `Serializer`, `Deserializer`, `StreamDeserializer` |
| `json/de` | `serde_json::de` | `Deserializer`, `StreamDeserializer`, and the input sources `StrRead`, `SliceRead`, `IoRead` |
| `json/ser` | `serde_json::ser` | `Serializer`, `Formatter`, `CompactFormatter`, `PrettyFormatter`, `CharEscape` |
| `json/value` | `serde_json::value` | `Value`, `Number`, `Index`, `RawValue` (`rawValue` feature), `toRawValue` |
| `json/map` | `serde_json::map` | `Map` and its `Entry`, iterators and views |
| `json/error` | `serde_json::error` | `Error`, `Category` |

### 7.8 Async

serde_json is synchronous in Rust, and `json` is too. With async I/O, read
the body first (`resp.body()`, or `fs.readBytes(path).await`) and call
`fromSlice`, as Rust users do with tokio. For bodies too big for memory,
`StreamDeserializer` over a `BufReader` works on a blocking reader. An async
reader adapter is an open question (§14).

---

## 8. Examples

### 8.1 Typed

```vertex
package main

import "json"
import { Serialize, Deserialize } from "serial"

@derive(Serialize, Deserialize, Debug)
struct Config {
    name: string
    @serial(default)
    port: uint16
    @serial(skipSerializingIf = "Vec.isEmpty", default)
    tags: Vec<string>
}

func main() -> Result<(), json.Error> {
    let text = "{\"name\": \"api\", \"port\": 8080}"
    let config = json.fromStr<Config>(text)?
    println("{config:?}")
    println("{}", json.toStringPretty(&config)?)
    Ok(())
}
```

### 8.2 Untyped

```vertex
let v: json.Value = json.fromStr(&body)?
if v["gated"].asBool() == Some(true) {
    println("gated: accept the terms on the website first")
}
if let Some(files) = v["siblings"].asArray() {
    for file in files {
        println("{}", file["rfilename"])
    }
}
```

### 8.3 By hand, without the derive

Available from the first release, before macros exist:

```vertex
implement Serialize for Sibling {
    func serialize<S: Serializer>(&self, s: S) -> Result<S.Ok, S.Error> {
        var st = s.serializeStruct("Sibling", 1)?
        st.serializeField("rfilename", &self.rfilename)?
        st.end()
    }
}
```

Or, for reading, through `Value`:
`Sibling { rfilename: v["rfilename"].asStr().unwrapOr("").toString() }`.

---

## 9. The compiler work in detail

This is the heavy refactor. It touches the front end from lexing to name
resolution, and each step mirrors the rustc crate whose name it shares
(`vsc_*` is `rustc_*`).

### 9.1 Crate by crate

| vsc crate | Change |
| --- | --- |
| `vsc_ast` | Full `tokenstream` (`TokenStream`, `TokenTree`, `Delimiter`, `Spacing`, plus `lineBreakBefore` on each token). A `MacCall` form in `ExprKind`, `StmtKind`, `ItemKind`, `TyKind`, `PatKind`, holding both the tokens and the tentative parse (§3.3). `AttrArgs` as delimited token streams. `MacroDef` items |
| `vsc_lexer`, `vsc_parse` | Lex into token trees and parse from a token cursor, so the parser runs on source and on macro output alike. Keep tokens for every `name(…)`, `name[…]` and `name {…}`, and hold back parse errors inside them until resolution. Parse `macro` items. Nonterminals: `$e:expr` pasted as an invisible-delimited group, as in rustc |
| `vsc_span` | `hygiene`: `SyntaxContext`, `ExpnId`, `ExpnData`, `ExpnKind`, `MacroKind`, `Transparency`, and `Span.ctxt`. `SourceMap` learns about expansions for diagnostics |
| `vsc_expand` | `base` (`SyntaxExtension`, `ExtCtxt`), `expand` (`InvocationCollector`, the fixpoint loop, and settling each tentative call as a macro or as the parse), `mbe` (`macro` items), `proc_macro` and `proc_macro_server` (the bridge server). `cfg` and `@cfgAttr` run inside the loop |
| `vsc_resolve` | `macros`: resolve macro paths in the value namespace (§3.3) and derive paths, register derive helper attributes (`serial`), the macro prelude (the built-ins, the built-in derives, `@test`), and importing macros like any item (`import { hashMap } from "./util"`) |
| `vsc_builtin_macros` | The built-ins become `SyntaxExtension`s in the prelude, keeping their checks. The nine derives become built-in derive macros, keeping their current generated code |
| `vsc_metadata` | Export `macro` items and procedural macro declarations in `.vlib` metadata. Load macro dylibs (`__vsc_proc_macro_decls`) |
| `vsc_session`, `vsc_codegen_ssa` | `CrateType::ProcMacro` exists and links. Add the `macros` dependency and the host-target build |
| `vsc_interface` | Expansion becomes the loop before AST lowering, replacing the `expand_builtins` pass |
| `vertex` (the tool) | Build `macro` modules for the host first and pass them with `--extern`. Features (§9.4). Cache macro builds |
| `library/macros` | New, beside `core`, `alloc` and `std`: `TokenStream`, `TokenTree`, `Group`, `Ident`, `Punct`, `Literal`, `Span`, `Delimiter`, `Spacing`, `Diagnostic`, and the bridge client. Usable outside a running macro, so `syntax` and `quote` can be tested and used by tools |
| `vscode-vertex` | Color macro calls, show expansions, and go to definition through macro output |

### 9.2 Line breaks in token streams (exception 10)

Vertex ends statements, fields, variants and arms at line breaks, and Rust's
token streams carry none, so this is one place Vertex's `macros` adds to Rust's
`proc_macro`:

- Every token already has `line_break_before` in vsc. `macros` keeps it.
  `Span` gets `startsLine()`, and `TokenTree` constructors take it.
- `quote` preserves the line breaks in its template, so generated code is
  written exactly like hand-written Vertex (§6.4).
- Tokens built one by one without line breaks can use `;`, which Vertex
  already accepts anywhere a line break ends something (exception 10).
- `syntax`'s printer (`ToTokens`) emits line breaks where Vertex's grammar
  needs them.

### 9.3 Running procedural macros

Rust's design, unchanged: a `macro` module compiles to a dynamic library for
the *host*, `vsc` loads it, and the two talk through the bridge. That's a
handle-based client/server over `extern "C"`, with token streams kept in the
compiler and referred to by handle, so the macro and the compiler needn't
share data layouts. Both sides are ported from Rust's
`library/proc_macro/src/bridge`. Obsidian already builds dylibs on every host
target.

### 9.4 `vs.mod` additions

```text
module serial_derive
version 1.0.0
vertex 0.2
type macro                            // Cargo's `proc-macro = true`; vsc's --module-type=proc-macro

require syntax git https://github.com/vertex-language/syntax features full
```

```text
module serial
version 1.0.0
vertex 0.2

feature std default                   // Cargo's [features]; `default` puts it in the default set
feature derive = serial_derive
feature rc

require serial_derive git https://github.com/vertex-language/serial dir derive optional
```

A module that uses them writes
`require serial git https://github.com/vertex-language/serial features derive`.
Code tests features with `@cfg(feature = "derive")`. The packager resolves
features by unifying them across the dependency graph, as Cargo does.

---

## 10. Testing

- **serde's own test suite**, ported: `serde_test`'s token assertions
  (`assertTokens`, `assertDeTokens`, `assertSerTokens`, now in `serial/test`)
  and `test_suite` (every attribute, every enum representation, every std
  impl).
- **Derive compile tests**: the `ui` tests, where a misused attribute
  must give a clear error at the right span. This also tests hygiene and the
  bridge's spans.
- **serde_json's tests**, ported, plus
  [JSONTestSuite](https://github.com/nst/JSONTestSuite): every `y_` file
  parses, every `n_` file is rejected, and `i_` outcomes are written down.
- **Differential**: CI runs the same inputs through Rust's serde_json (with
  `float_roundtrip`, §7.6) and Vertex's, and compares outputs and error
  positions byte for byte. That is the test of "to a tee".
- **Benchmarks**: [json-benchmark](https://github.com/serde-rs/json-benchmark)'s
  `canada.json`, `citm_catalog.json` and `twitter.json`, typed and `Value`,
  against Rust's numbers on the same machine.
- **Macros alone**: declarative macro tests ported from rustc's `ui/macros`,
  tests that every tentative call settles as Rust's `!` would have (§3.3), and
  a toy derive before `serial`'s, to prove the bridge.

---

## 11. Repositories

```text
vertex/library/macros/          the token types and the bridge (with the toolchain)
vertex-language/syntax/         Vertex's grammar, not Rust's
vertex-language/quote/
vertex-language/serial/
├── vs.mod                      module serial
├── serial.vs                   the root package
├── ser/  de/  de/value/  bytes/  test/
├── derive/                     module serial_derive (type macro)
└── tests/                      Rust's test_suite, ported
vertex-language/json/
├── vs.mod                      module json
├── json.vs                     the root package
├── de/  ser/  value/  map/  error/
└── tests/
vertex-language/indexmap/
```

`syntax` is the biggest of these. It parses all of Vertex's grammar, including
the exceptions (`func`, `implement`, `class`, `@` attributes, line breaks,
`func(x) { … }` closures), into the same shapes as Rust's `syn` (`ItemFn`,
`ItemImpl`, `DeriveInput`), so every guide to writing a Rust proc macro still
applies.

---

## 12. What changes for other proposals

- **`proposed_huggingface.md`** names a `json` package. That is this one, used
  through `json.Value` and hand-written impls until the derive lands.
- **`proposed_tensor.md` §9.1** plans a private JSON parser for safetensors
  headers. It can use `json.fromSlice<json.Value>` instead, from the first
  release.
- **`ollm`**'s OpenAI-compatible API would use typed requests and responses with
  `@serial(renameAll = "snake_case")`, and `StreamDeserializer` for streamed
  responses.

---

## 13. Order of work

1. **`serial` traits and std impls, and `json` without the `value` macro.** No
   compiler work, and it unblocks `hf`, `tensor` and `ollm` with `json.Value`
   and hand-written impls. This is Rust's `default-features = false` usage.
2. **Token streams and tentative macro calls** (§0 #1–#2), with no behavior
   change: the built-ins and the nine derives run through the new
   representation.
3. **Hygiene and the expansion loop** (§0 #3–#4). The built-ins and the
   built-in derives become macros in the prelude.
4. **`macro` items** (§0 #5). Then `json.value` lands.
5. **Procedural macros** (§0 #6): `library/macros`, the bridge, the loader,
   `type macro`, and a toy derive end to end.
6. **Features in `vs.mod`** (§0 #8). This can run alongside 2–5.
7. **`syntax` and `quote`** (§0 #7).
8. **`serial`'s derive** with every attribute, and its `derive` feature. Port
   serde's `test_suite` and `ui` tests.
9. **`json` 1.0**: `preserveOrder` with `indexmap`, `rawValue`,
   `arbitraryPrecision`. Differential tests and benchmarks against Rust.
10. **Move users over**: `hf` and `ollm` to derived types, and `tensor` off its
    parser.

---

## 14. Open questions

1. **Should the built-in names stay reserved?** Today `println` can't be
   redefined. As prelude macros they could be shadowed like any name. Keeping
   them reserved avoids surprises.
2. **Should the nine built-in derives move to `library/macros`-based
   macros?** They can stay built in: Rust's are.
3. **JIT instead of dylibs.** Obsidian has a JIT. Running macros in process
   would skip the host dylib build. Rust's answer is the dylib, so that comes
   first, and JIT is an optimization to measure.
4. **Async `fromReader`.** Rust has none. An adapter that drives a
   `StreamDeserializer` from an async `io.Reader` would help `http` bodies.
   It could live in `json` behind an `async` feature, or in `http`.
5. **Sandboxing procedural macros.** Rust doesn't, and they run arbitrary code
   at build time. Vertex could start the same way and revisit it.

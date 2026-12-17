# Proposed: `regex`, a linear-time regular expression engine for Vertex

Written 2026-12-16. A design proposal for `vertex-language/regex`: a
separate, zero-dependency, Unicode-aware, guaranteed linear-time regular
expression package for Vertex.

Like `http`, `json`, `crypto`, and `url`, `regex` lives in its own repository
(`vertex-language/regex`) rather than in `core` or `std`, so programs that do
not use regular expressions pay nothing in binary size or compile time and the
engine can evolve independently of the compiler.

Its immediate consumer is `tokenizer` (see `proposed_llm.md` §2), whose BPE
pre-tokenizers split UTF-8 text with Unicode property patterns such as
`r"\p{L}+"` and `r"\p{N}{1,3}"`. Beyond ML, `regex` is a core package for HTTP
routing, CLI tools, log processing, linters, and parsers across Vertex.

---

## 1. Where Vertex stands today

Everything `regex` needs already exists in Vertex `core` and `std` — **no
external packages are required**:

| Need | Available today | Notes |
| --- | --- | --- |
| Raw string literals | `r"..."`, `r#"..."#`, `b"..."`, `br"..."` | Supported end-to-end by Vertex's lexer and compiler, so patterns never need double-escaped backslashes |
| UTF-8 strings & chars | `core/str`, `core/char`, `borrow.Cow` | Full UTF-8 iteration, byte slicing, zero-copy `Cow<a, Str>` returns for `replace`/`replaceAll` when nothing matches |
| Base Unicode tables | `core/unicode` (Unicode 18.0.0) | Has `Alphabetic`, `Lowercase`, `Uppercase`, `White_Space`, `Numeric`. `regex` adds compact generated tables for General Categories (`\p{L}`, `\p{N}`, `\p{P}`, `\p{S}`, `\p{M}`, `\p{Z}`, `\p{C}`), common scripts, and Unicode case folding (gated behind a default `unicode` feature in `vs.mod`) |
| Concurrency & reuse | `std/sync` (`OnceLock`, `Mutex`, `Arc`) | Compile once into a `static OnceLock<Regex>`, share `&Regex` across tasks/threads |
| Indexing & iterators | `core/ops.Index`, `core/iter.Iterator`, const generics | Enables `caps[0]`, `caps["year"]`, `caps.extract<3>()`, and lazy `findIter` / `capturesIter` / `split` |
| Fast byte search | `memchr` (libc) / 64-bit SWAR | Literal prefix acceleration before entering the automaton |

---

## 2. Design rules and guarantees

1. **Guaranteed linear-time execution (O(mn) worst case).** Every search runs
   in time proportional to `patternSize × inputLen`, never exponential. Servers,
   CLIs, and tokenizers can run untrusted input with zero ReDoS risk.
2. **UTF-8 native, byte-oriented automata.** Unicode scalar ranges compile
   directly into UTF-8 byte-sequence transitions so the inner loop scans raw
   bytes without decoding code points per step, while guaranteeing matches
   always start and end on valid UTF-8 character boundaries.
3. **Leftmost-first semantics.** Alternation `a|ab` prefers the left branch
   (matching Perl/PCRE and LLM `tokenizer.json` patterns), not POSIX
   leftmost-longest.
4. **LLM tokenizer compatibility without breaking linear time.** Modern BPE
   pre-tokenizers (Llama 3, Qwen 2.5/3, DeepSeek, GPT-4 `cl100k_base` /
   `o200k_base`) all share one lookahead clause: `\s+(?!\S)`. Because `(?!\S)`
   only inspects the single next character class, `regex` supports
   **single-class lookahead assertions** (`(?=C)` / `(?!C)`) as O(1)
   zero-width assertions — keeping the strict O(mn) guarantee while running
   real `tokenizer.json` patterns unmodified.
5. **Immutable and `Send + Sync`.** A compiled `Regex` is immutable and safe to
   share across threads (`OnceLock`, `Arc`); mutable scratch state (PikeVM
   thread sets and lazy DFA cache) lives in a lightweight internal pool.
6. **Zero external dependencies.** Depends only on `std`.

---

## 3. Supported syntax

### 3.1 Core syntax

| Feature | Syntax | Notes |
| --- | --- | --- |
| Literals & escapes | `abc`, `\.`, `\n`, `\r`, `\t`, `\x7F`, `\u{1F600}` | Standard escapes; write patterns in `r"..."` or `r#"..."#` |
| Wildcard | `.` | Any character except `\n` (or any character with `(?s)`) |
| Character classes | `[a-z0-9_]`, `[^abc]`, `[a-z&&[^aeiou]]` | Ranges, negation, intersection, POSIX `[[:alpha:]]` |
| Shorthand classes | `\d`, `\D`, `\w`, `\W`, `\s`, `\S` | Unicode-aware by default; ASCII-only with `(?-u)` |
| Unicode properties | `\p{L}`, `\p{Lu}`, `\p{N}`, `\p{Nd}`, `\p{P}`, `\p{S}`, `\p{M}`, `\p{Z}`, `\p{C}`, `\P{...}` | General Categories + `White_Space`, `Alphabetic`, and common scripts (`Greek`, `Cyrillic`, `Han`, `Hiragana`, `Katakana`, `Arabic`, `Hangul`, `Latin`) |
| Quantifiers | `*`, `+`, `?`, `{n}`, `{n,}`, `{n,m}` | Greedy by default; lazy with `*?`, `+?`, `??`, `{n,m}?` |
| Groups & alternation | `(...)`, `(?:...)`, `(?<name>...)`, `(?P<name>...)`, `a\|b` | Capturing, non-capturing, named captures |
| Anchors & boundaries | `^`, `$`, `\A`, `\z`, `\b`, `\B` | `\b` is Unicode word boundary by default (`(?-u)` for ASCII) |
| Inline flags | `(?i)`, `(?m)`, `(?s)`, `(?x)`, `(?u)`, `(?-i)`, `(?i:...)` | Case-insensitive, multiline `^`/`$`, dot-all, ignore whitespace/comments, Unicode |
| Single-class lookahead | `(?=C)`, `(?!C)` where `C` is a single char, shorthand, or `[...]` class | Zero-width O(1) assertion; runs `\s+(?!\S)` in linear time |

### 3.2 Intentionally excluded from default `Regex`

- **Backreferences** (`\1`, `\k<name>`) — NP-complete in general; breaks linear
  time.
- **Arbitrary multi-token lookaround** (`(?<=foo.*bar)`, `(?!foo+bar)`) —
  rejected at compile time with `ErrorKind.UnsupportedFeature`.

If arbitrary backreferences or multi-token lookaround are ever needed later,
they belong in a separate opt-in subpackage (`regex/fancy`) with a bounded
backtracking limit so default `regex.Regex` never risks exponential blowup.

---

## 4. Layered engine architecture

Inside the single `vertex-language/regex` repository, the engine is split into
three clean layers:

1. **Syntax layer (`syntax.vs`, `hir.vs`, `unicode_tables.vs`):** Parses raw
   pattern text into an AST, then translates it to an HIR — resolving scoped
   flags, expanding Unicode classes and case folding into sorted `char` ranges,
   desugaring `{m,n}`, and extracting literal prefixes/suffixes.
2. **Automata layer (`utf8.vs`, `nfa.vs`, `prefilter.vs`, `dfa.vs`, `pikevm.vs`):**
   - **UTF-8 range compiler (`utf8.vs`):** Compiles sorted Unicode scalar ranges
     into a minimal DAG of 1- to 4-byte UTF-8 transitions.
   - **Literal prefilter (`prefilter.vs`):** Uses `memchr` / SWAR to skip ahead
     on literal prefixes or starting byte sets before invoking the automaton.
   - **Hybrid Lazy DFA (`dfa.vs`):** Determinizes NFA states on demand inside a
     bounded cache (default 2 MiB) using byte equivalence classes (shrinking
     transition tables 4–10×). Drives `isMatch` and `find` at ~1 byte/cycle;
     falls back cleanly to PikeVM if the cache thrashes.
   - **PikeVM (`pikevm.vs`):** Sparse-set Thompson NFA simulator tracking
     leftmost-first capture slots, Unicode word boundaries, and single-class
     lookaheads in guaranteed O(mn) time.
3. **High-level API (`regex.vs`, `set.vs`, `bytes/bytes.vs`):** Ergonomic UTF-8
   `Regex`, multi-pattern `RegexSet`, `RegexBuilder`, and raw-byte
   `regex/bytes.Regex`.

`RegexBuilder.withSizeLimit` (default 10 MiB) prevents pathological patterns
such as `r"a{10000000}"` from exhausting memory at compile time.

---

## 5. The API by example

### 5.1 Basic matching and iterating

```vertex
import "regex"
import { Regex } from "regex"

func main() -> regex.Result<()> {
    let re = Regex.new(r"\b\d{4}-\d{2}-\d{2}\b")?
    assert(re.isMatch("released on 2026-12-16"))

    if let Some(m) = re.find("released on 2026-12-16") {
        println("found `{}` at {}..{}", m.asStr(), m.start(), m.end())
    }

    for m in re.findIter("from 2026-01-01 to 2026-12-16") {
        println("date: {}", m.asStr())
    }
    Ok(())
}
```

### 5.2 Captures: indexed, named, and `extract`

```vertex
import "regex"
import { Regex } from "regex"

func main() -> regex.Result<()> {
    let re = Regex.new(r"(?<year>\d{4})-(?<month>\d{2})-(?<day>\d{2})")?

    // Named and numbered indexing (`&caps["year"]`, `&caps[0]`), plus safe `.name()` / `.get()`.
    if let Some(caps) = re.captures("date: 2026-12-16") {
        println("{}/{}/{}", &caps["year"], &caps["month"], &caps["day"])
    }

    // Fixed-arity extraction with const generics: returns `(&string, [&string; N])`.
    for caps in re.capturesIter("2026-01-01 and 2026-12-16") {
        let (_, [year, month, day]) = caps.extract<3>()
        println("{year}/{month}/{day}")
    }
    Ok(())
}
```

### 5.3 Replacing and splitting

`replace` and `replaceAll` return `Cow<a, Str>` so non-matching inputs borrow
with zero allocation. Use `$1` / `$name` / `${name}` in template replacements,
`NoExpand(...)` for literal `$`, or `replaceWith` / `replaceAllWith` for
closure replacements:

```vertex
import "regex"
import { Regex, Captures, NoExpand } from "regex"

func main() -> regex.Result<()> {
    let re = Regex.new(r"(?<last>[^,\s]+),\s+(?<first>\S+)")?
    let flipped = re.replaceAll("Lovelace, Ada", "$first $last")
    assertEq(&*flipped, "Ada Lovelace")

    // Literal replacement without `$` expansion.
    let price = Regex.new(r"PRICE")?
    assertEq(&*price.replace("cost: PRICE", NoExpand("$100")), "cost: $100")

    // Dynamic replacement with a closure.
    let nums = Regex.new(r"\d+")?
    let doubled = nums.replaceAllWith("a=3 b=12", func(caps: &Captures) -> string {
        let n = (&caps[0]).parse<int64>().unwrap()
        format("{}", n * 2)
    })
    assertEq(&*doubled, "a=6 b=24")

    // Splitting.
    let sep = Regex.new(r"[,;]\s*")?
    let parts: Vec<&string> = sep.split("a, b;  c").collect()
    assertEq(parts.len(), 3)
    Ok(())
}
```

### 5.4 Compile once and reuse (`OnceLock`) + LLM pre-tokenization

Because `Regex.new` compiles the automaton, compile recurring patterns once and
reuse `&Regex` across calls and threads:

```vertex
import { OnceLock } from "sync"
import { Regex } from "regex"

func llama3SplitRegex() -> &static Regex {
    static RE: OnceLock<Regex> = OnceLock.new()
    RE.getOrInit(func() -> Regex {
        // Exact Llama 3 / Qwen / cl100k_base pre-tokenizer pattern, written in
        // a raw string literal with Unicode \p{L}/\p{N} and single-class (?!\S).
        Regex.new(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+").unwrap()
    })
}

func pretokenize<a>(text: &a string) -> Vec<&a string> {
    var pieces: Vec<&a string> = Vec.new()
    for m in llama3SplitRegex().findIter(text) {
        pieces.push(m.asStr())
    }
    pieces
}
```

### 5.5 Multi-pattern matching (`RegexSet`), builder, and raw bytes (`regex/bytes`)

```vertex
import "regex"
import { RegexBuilder, RegexSet } from "regex"
import { Regex as BytesRegex } from "regex/bytes"

func main() -> regex.Result<()> {
    let ci = RegexBuilder.new(r"^error:")
        .withCaseInsensitive(true)
        .withMultiLine(true)
        .build()?
    assert(ci.isMatch("ok\nERROR: disk full"))

    let set = RegexSet.new(&[r"\.safetensors$", r"\.gguf$", r"config\.json$"])?
    let hits = set.matches("model-00001.safetensors")
    assert(hits.matched(0))
    assert(!hits.matched(1))

    // Raw byte matching on arbitrary `&[uint8]` without requiring UTF-8.
    let bre = BytesRegex.new(r"(?-u)GGUF\x03\x00\x00\x00")?
    assert(bre.isMatch(b"GGUF\x03\x00\x00\x00\xff\xfe"))
    Ok(())
}
```

---

## 6. Core types

| Type | Key methods |
| --- | --- |
| `Regex` | `new(pattern)`, `asStr()`, `isMatch(text)`, `isMatchAt(text, start)`, `find(text)`, `findAt(text, start)`, `findIter(text)`, `captures(text)`, `capturesAt(text, start)`, `capturesIter(text)`, `capturesLen()`, `captureNames()`, `replace(text, rep)`, `replaceAll(text, rep)`, `replaceN(text, limit, rep)`, `replaceWith(text, fn)`, `replaceAllWith(text, fn)`, `split(text)`, `splitN(text, limit)` |
| `RegexBuilder` | `new(pattern)`, `withCaseInsensitive(bool)`, `withMultiLine(bool)`, `withDotMatchesNewLine(bool)`, `withIgnoreWhitespace(bool)`, `withUnicode(bool)`, `withSizeLimit(uint)`, `withDfaSizeLimit(uint)`, `build()` |
| `Match<a>` | `start()`, `end()`, `range()`, `len()`, `isEmpty()`, `asStr()` |
| `Captures<a>` | `get(index)`, `name(name)`, `len()`, `extract<const N: uint>() -> (&a string, [&a string; N])`, `Index<uint>`, `Index<&string>` |
| `Replacer`, `NoExpand` | Trait for replacement strings (`&string`, `NoExpand`) |
| `RegexSet`, `SetMatches` | `RegexSet.new(patterns)`, `isMatch(text)`, `matches(text)`, `len()`, `isEmpty()`; `SetMatches.matched(i)`, `matchedAny()`, `iter()` |
| `regex/bytes.Regex` | Same matching, capture, replace, and split API over `&[uint8]` (`Regex`, `RegexBuilder`, `RegexSet`, `Match`, `Captures`) |
| `Error`, `ErrorKind` | `Syntax`, `CompiledTooBig`, `UnsupportedFeature`; `kind()`, `message()`, `span()` (byte range in pattern) |
| Free function | `escape(text: &string) -> string` (escapes all regex metacharacters) |

---

## 7. Repository layout

```text
regex/
├── LICENSE                   MIT
├── .gitattributes            linguist-detectable=false for *.vs and vs.mod
├── README.md                 Overview, syntax summary, and Vertex examples
├── vs.mod                    module regex (feature unicode default; zero external deps)
├── regex.vs                  Regex, RegexBuilder, Match, Captures, replace/split, escape
├── set.vs                    RegexSet, SetMatches
├── error.vs                  Error, ErrorKind, Result
├── syntax.vs                 Pattern parser -> AST
├── hir.vs                    AST -> HIR (flags, case folding, Unicode classes, literal extraction)
├── utf8.vs                   Unicode scalar range -> UTF-8 byte automaton compiler
├── nfa.vs                    Thompson NFA compiler + byte equivalence classes
├── pikevm.vs                 Linear-time PikeVM (full captures + single-class lookahead)
├── dfa.vs                    Hybrid lazy DFA with bounded cache
├── prefilter.vs              Literal prefix / memchr / SWAR prefilter
├── unicode_tables.vs         Generated Unicode General Categories, scripts, and case-fold tables
├── bytes/
│   └── bytes.vs              Regex, RegexBuilder, RegexSet, Match, Captures (`regex/bytes`)
├── etc/
│   └── gen_unicode.py        Generates `unicode_tables.vs` from Unicode UCD
├── examples/
│   └── grep/main.vs          Minimal line-matching CLI example
└── tests/
    ├── syntax_tests.vs       Parser, flags, error spans, escapes, Unicode properties
    ├── match_tests.vs        Leftmost-first, captures, extract, lazy quantifiers, anchors, replace/split
    ├── tokenizer_tests.vs    Real Llama 3 / Qwen / GPT-2 / o200k_base pre-tokenizer regex vectors
    ├── bytes_tests.vs        `regex/bytes` binary & non-UTF-8 inputs
    └── redos_tests.vs        Pathological patterns `(a+)+b`, `a?^n a^n` verified linear-time
```

---

## 8. Order of work

1. **Unicode table generator (`etc/gen_unicode.py` → `unicode_tables.vs`):** General Categories (`L`, `Lu`, `Ll`, `Lt`, `Lm`, `Lo`, `M`, `N`, `Nd`, `Nl`, `No`, `P`, `S`, `Z`, `C`), `White_Space`, `Alphabetic`, common scripts, and simple Unicode case folding.
2. **Parser & HIR (`syntax.vs`, `hir.vs`, `error.vs`):** Full syntax including Unicode properties, inline flags, named groups, and single-class lookahead (`(?=C)` / `(?!C)`).
3. **UTF-8 compiler + NFA + PikeVM (`utf8.vs`, `nfa.vs`, `pikevm.vs`):** Complete linear-time engine supporting `Regex`, `Match`, `Captures` (`Index` + `extract<N>`), `Cow` `replace`/`replaceAll`/`NoExpand`/`replaceAllWith`, `split`, `RegexSet`, and `regex/bytes`. Verify against real Llama 3 / Qwen / GPT-2 pre-tokenizer test vectors and ReDoS inputs.
4. **Performance tier (`prefilter.vs`, `dfa.vs`):** Literal `memchr`/SWAR prefilter + hybrid lazy DFA with byte equivalence classes so `isMatch` and `find` run at native byte-scanning speed.

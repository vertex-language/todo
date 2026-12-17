# Proposed: `safetensors`, a safe, zero-copy tensor file format package for Vertex

Written 2026-12-16. A design proposal for `vertex-language/safetensors`: a
standalone, pure-specification `.safetensors` reader, writer, and sharded
checkpoint loader for Vertex.

`safetensors` (like `gguf`, `json`, and `http`) is a **format specification
repo**: it faithfully implements the Safetensors binary/JSON specification with
**zero GPU or `tensor` dependency**. Higher-level packages (`nn.WeightLoader`,
`llm`, or optional bridges in `tensor`) abstract over `safetensors` and `gguf`
later behind a unified model-loading API. Keeping the format package standalone
lets CLI inspectors, validators, format converters (`safetensors` ↔ `gguf`), and
training/inference pipelines share one small, strictly validated parser without
pulling in GPU backends or creating circular dependencies.

---

## 1. Where Vertex stands today

| Need | Status today | Notes |
| --- | --- | --- |
| **JSON parsing & serialization** | **Shipped** (`vertex-language/json` 1.0, `serial` 1.0) | Parses the UTF-8 JSON header and `model.safetensors.index.json`; serializes deterministic headers |
| **File & buffered I/O** | **Shipped** (`std/fs`, `std/io`) | `File.openBlocking`, `File.createBlocking`, `File.seekBlocking`, `File.metadataBlocking`, `BufWriter`, `BlockingReader`, `BlockingWriter` |
| **Checked integer & slice math** | **Shipped** (`core`) | `checkedMul`, `checkedAdd`, `uint64.fromLeBytes` / `toLeBytes`, `borrow.Cow` |
| **Read-only memory-mapped files (`std/fs.Mmap`)** | **Small prerequisite in `vertex`** (`proposed_llm.md` §2 #1) | ~120 lines in `std/fs` (`mmap`/`munmap` on POSIX, `CreateFileMappingW`/`MapViewOfFile` on Windows). Needed for zero-copy multi-GB `MmapFile` and `Checkpoint`; buffer parsing (`SafeTensors`), streaming file reads (`LazyFile`), and all writers work without it |

`safetensors` depends only on `std` and `json` (`vertex-language/json`).

---

## 2. Binary format & strict safety invariants

A `.safetensors` file has three contiguous regions:

```text
┌──────────────────────────┬───────────────────────────────────┬───────────────────────────────┐
│ N: uint64 (8 bytes, LE)  │ UTF-8 JSON header (N bytes)       │ Raw tensor byte buffer        │
│                          │ {                                 │ (little-endian, dense,        │
│                          │   "__metadata__": { ... },        │  row-major / C-contiguous,    │
│                          │   "weight": {                     │  tightly packed from offset 0 │
│                          │     "dtype": "BF16",              │  with no gaps or overlaps)    │
│                          │     "shape": [4096, 4096],        │                               │
│                          │     "data_offsets": [0, 33554432] │                               │
│                          │   }                               │                               │
│                          │ }                                 │                               │
└──────────────────────────┴───────────────────────────────────┴───────────────────────────────┘
```

Every `deserialize` / `open` validates all canonical Safetensors security and
structural invariants before exposing any tensor slice:

1. **Header size bounds:** Reject files smaller than 8 bytes, headers with
   `N > MAX_HEADER_SIZE` (default **100 MB** = `100_000_000` bytes, matching
   the canonical spec and preventing OOM DoS on crafted files), and headers
   where `8 + N > totalLen` (checked overflow).
2. **Strict UTF-8 JSON object header:**
   - Header must be valid UTF-8 and deserialize as a top-level JSON object
     (`{ ... }`).
   - Parsed via a custom `serial.Visitor` / `MapAccess` (not a lossy map) so
     duplicate tensor keys and duplicate `"__metadata__"` keys are rejected
     explicitly (`ErrorKind.DuplicateTensorName`).
   - Optional `"__metadata__"` must be a flat JSON object mapping string keys to
     string values (non-string values fail with
     `ErrorKind.InvalidHeaderDeserialization`).
   - Every other entry must contain `"dtype"` (known `DType`), `"shape"` (array
     of non-negative integers), and `"data_offsets"` (2-element array
     `[begin, end]`).
3. **Overflow-proof element and byte-length math:**
   - Element count and bit length are computed with checked arithmetic
     (`checkedMul`), preventing integer wraparound on crafted shapes such as
     `[1 << 40, 1 << 40]`.
   - Sub-byte dtypes (`F4`, `F6_E2M3`, `F6_E3M2`) verify `(nelems * bitSize) % 8 == 0`.
   - Each tensor's `end - begin` must **exactly equal** its computed byte size.
4. **Exhaustive, gap-free, non-overlapping buffer coverage:**
   - Every `[begin, end]` must satisfy `begin <= end <= dataBufferLen`.
   - Sorted by `(begin, end)`:
     - Ranges must not overlap (`curr.begin < prev.end` → `ErrorKind.OverlappingOffsets`).
     - No unreferenced gaps or trailing garbage bytes are allowed
       (`curr.begin != prev.end` or `last.end != dataBufferLen` →
       `ErrorKind.IncompleteMetadata`).
     - Zero-element tensors (e.g., shape `[0, 4]` with `[k, k]`) are valid at
       `k == prev.end`.
5. **Path-traversal protection in sharded indexes:**
   - In `model.safetensors.index.json`, every shard filename in `weight_map` is
     validated to be a relative filename inside the checkpoint directory
     (rejecting absolute paths, `..` segments, and NUL bytes with
     `ErrorKind.UnsafeShardPath`).
6. **Little-endian & alignment safety:**
   - Tensor bytes are always stored little-endian.
   - `TensorView.data()` exposes zero-copy raw `&[uint8]` with zero alignment
     assumptions (safe even when an odd-sized `U8` or `BOOL` tensor shifts
     subsequent offsets). Typed extraction helpers (`toVecF32`, `toVecU16`,
     `toVecI64`, etc.) decode little-endian bytes safely regardless of
     alignment, and `F16`/`BF16` raw 16-bit bit patterns can be read directly
     via `data()` or `toVecU16()` without requiring half-float math in this
     package.
   - On write, the JSON header is padded with trailing ASCII spaces (`0x20`) so
     `8 + headerLen` is 8-byte aligned, and tensors are ordered by descending
     element bit size then name — keeping standard checkpoints naturally
     aligned and byte-for-byte compatible with PyTorch, MLX, and Hugging Face
     tooling.

---

## 3. Supported `DType`s

All canonical Safetensors data types are represented in `DType`:

| Variant | JSON string | Bit size | Byte size | Notes |
| --- | --- | --- | --- | --- |
| `DType.Bool` | `"BOOL"` | 8 | 1 | 1 byte per element (`0` / `1`) |
| `DType.U8` | `"U8"` | 8 | 1 | Unsigned 8-bit integer |
| `DType.I8` | `"I8"` | 8 | 1 | Signed 8-bit integer |
| `DType.F8E5M2` | `"F8_E5M2"` | 8 | 1 | IEEE-like FP8 (5-bit exponent, 2-bit mantissa) |
| `DType.F8E4M3` | `"F8_E4M3"` | 8 | 1 | FP8 weights (4-bit exponent, 3-bit mantissa) |
| `DType.F4` | `"F4"` | 4 | — | Packed 4-bit float (2 values/byte; sub-byte) |
| `DType.F6E2M3` | `"F6_E2M3"` | 6 | — | Packed 6-bit float (sub-byte) |
| `DType.F6E3M2` | `"F6_E3M2"` | 6 | — | Packed 6-bit float (sub-byte) |
| `DType.I16` | `"I16"` | 16 | 2 | Signed 16-bit integer |
| `DType.U16` | `"U16"` | 16 | 2 | Unsigned 16-bit integer |
| `DType.F16` | `"F16"` | 16 | 2 | IEEE 754 binary16 |
| `DType.BF16` | `"BF16"` | 16 | 2 | Brain floating point (primary LLM weight format) |
| `DType.I32` | `"I32"` | 32 | 4 | Signed 32-bit integer |
| `DType.U32` | `"U32"` | 32 | 4 | Unsigned 32-bit integer |
| `DType.F32` | `"F32"` | 32 | 4 | IEEE 754 binary32 |
| `DType.I64` | `"I64"` | 64 | 8 | Signed 64-bit integer |
| `DType.U64` | `"U64"` | 64 | 8 | Unsigned 64-bit integer |
| `DType.F64` | `"F64"` | 64 | 8 | IEEE 754 binary64 |
| `DType.C64` | `"C64"` | 64 | 8 | Complex64 (`[re: f32, im: f32]`) |

`DType` exposes:
- `dtype.asStr() -> &static string`
- `DType.fromStr(s: &string) -> Result<DType>`
- `dtype.bitSize() -> uint`
- `dtype.byteSize() -> Option<uint>` (`None` for sub-byte types `F4`/`F6_*`)
- `dtype.checkedByteLen(shape: &[uint]) -> Result<uint>`

---

## 4. Three reading modes + sharded checkpoints

Different callers have different memory and I/O constraints, so `safetensors`
provides three clean reading layers built on the same validated `Metadata` core:

1. **Zero-copy slice (`SafeTensors<a>` over `&a [uint8]`):**
   - Parses any borrowed byte buffer (in-memory `Vec<uint8>`, embedded bytes, or
     an `fs.Mmap` slice) with zero tensor copies.
   - `st.tensor("model.embed_tokens.weight")?` returns a borrowed
     `TensorView<a>` pointing directly into the backing slice.
2. **Memory-mapped file (`MmapFile`, default `mmap` feature):**
   - Wraps an `fs.Mmap` + parsed `Metadata` so multi-gigabyte weight files map
     into virtual memory in microseconds and demand-page only accessed tensors.
   - On Apple Silicon unified memory, mapped bytes can be copied or uploaded
     directly to `gpu.Buffer` without ever doubling host heap RAM.
3. **Header-only / streaming file reader (`LazyFile`):**
   - Reads only the 8-byte header length + JSON header and validates offsets
     against `file.metadataBlocking()?.len()` — inspecting a 10 GB shard takes
     < 1 ms and a few kilobytes of RAM.
   - `lazy.readTensorBlocking(name)` reads a single tensor into a fresh
     `OwnedTensor`; `lazy.readTensorIntoBlocking(name, &mut stagingBuf)` streams
     tensor bytes straight into a caller-provided buffer (ideal for GPU staging
     buffers or systems where `mmap` is undesirable).
4. **Unified sharded checkpoints (`Checkpoint` & `ShardedIndex`):**
   - `Checkpoint.openBlocking(path)` accepts **any** of:
     - a single `.safetensors` file,
     - a `model.safetensors.index.json` file, or
     - a directory containing either `model.safetensors.index.json` or
       `model.safetensors`.
   - Exposes the exact same lookup API (`names()`, `contains()`, `len()`,
     `isEmpty()`, `info()`, `tensor()`, `shardCount()`) regardless of whether a
     model has 1 file or 16 shards.

---

## 5. The API by example

### 5.1 Zero-copy buffer parsing & inspection

```vertex
import "safetensors"
import { SafeTensors } from "safetensors"

func inspectBuffer(bytes: &[uint8]) -> safetensors.Result<()> {
    let st = SafeTensors.deserialize(bytes)?

    if let Some(meta) = st.metadata() {
        if let Some(fmt) = meta.get("format") {
            println("format: {fmt}")
        }
    }

    for name in st.names() {
        let view = st.tensor(name)?
        println("{name}: {} {:?} ({} bytes)", view.dtype().asStr(), view.shape(), view.nbytes())
    }
    Ok(())
}
```

### 5.2 Opening a single or sharded Hugging Face model (`hf` + `safetensors`)

```vertex
import "hf"
import "safetensors"
import { Checkpoint } from "safetensors"

async func inspectModel() -> safetensors.Result<()> {
    // Download or reuse cached checkpoint from $HF_HUB_CACHE via `hf`
    let hub = hf.Client.new()
    let repo = hub.model("Qwen/Qwen3-0.6B").unwrap()
    let snap = repo.downloadSnapshot(&hf.SnapshotOptions.new()
        .withInclude(&["*.safetensors", "*.safetensors.index.json"])
    ).await.unwrap()

    // Works seamlessly for both single `model.safetensors` and sharded
    // `model.safetensors.index.json` directories (mmap-backed, zero-copy).
    let ckpt = Checkpoint.openBlocking(snap.dir().asStr())?
    println("loaded {} tensors across {} shard(s)", ckpt.len(), ckpt.shardCount())

    let emb = ckpt.tensor("model.embed_tokens.weight")?
    println("embed_tokens: {} {:?} ({} bytes)", emb.dtype().asStr(), emb.shape(), emb.nbytes())

    // Raw little-endian bytes ready to upload to a GPU buffer or tensor runtime:
    let rawBytes: &[uint8] = emb.data()
    let _ = rawBytes
    Ok(())
}
```

### 5.3 Streaming reads without `mmap` (`LazyFile`)

```vertex
import "safetensors"
import { LazyFile } from "safetensors"

func readOneTensor(path: &string) -> safetensors.Result<()> {
    // Reads only the JSON header (<1 ms even on multi-GB files).
    var file = LazyFile.openBlocking(path)?
    let info = file.info("model.norm.weight").unwrap()
    println("norm shape: {:?}, dtype: {}", info.shape, info.dtype.asStr())

    // Stream directly into a preallocated buffer (e.g. a GPU staging slice).
    var buf = vec[0 as uint8; info.nbytes()]
    file.readTensorIntoBlocking("model.norm.weight", &mut buf)?
    Ok(())
}
```

### 5.4 Writing checkpoints (in-memory, single file, and sharded)

```vertex
import { HashMap } from "collections"
import "safetensors"
import { DType, TensorView, ShardOptions } from "safetensors"

func saveCheckpoint(weights: &[uint8], bias: &[uint8]) -> safetensors.Result<()> {
    let w = TensorView.new(DType.BF16, &[4096, 4096], weights)?
    let b = TensorView.new(DType.F32, &[4096], bias)?

    var meta: HashMap<string, string> = HashMap.new()
    meta.insert(String.from("format"), String.from("vertex"))

    // 1. Stream directly to a single `.safetensors` file (atomic temp-file + rename).
    safetensors.serializeToFileBlocking(
        "model.safetensors",
        &[("linear.weight", &w), ("linear.bias", &b)],
        Some(&meta),
    )?

    // 2. Or split automatically into shards + `model.safetensors.index.json`.
    let opts = ShardOptions.new()
        .withMaxShardSize(5 * 1024 * 1024 * 1024) // 5 GiB
        .withPrefix("model")
    let _index = safetensors.serializeShardedToDirBlocking(
        "./out-checkpoint",
        &[("linear.weight", &w), ("linear.bias", &b)],
        Some(&meta),
        &opts,
    )?
    Ok(())
}
```

### 5.5 Higher-level abstraction in `nn` / `tensor` (one-way dependency)

Because `safetensors` is a pure specification package exporting `TensorView<a>`
and the `View` trait, higher layers (`nn.WeightLoader`, `llm`, or optional
bridges in `tensor`) abstract over both `safetensors` and `gguf` without
`safetensors` ever knowing `tensor` or `std/gpu` exist:

```vertex
// Inside `nn` (NOT inside `safetensors`):
import "safetensors"
import "gpu"

// Upload a zero-copy TensorView directly onto a GPU Device:
func uploadView(view: &safetensors.TensorView, dev: &gpu.Device) -> Result<Tensor> {
    // Match view.dtype(), allocate GPU buffer of view.nbytes(), upload view.data()
}
```

---

## 6. Complete public API surface

### Core types (`dtype.vs`, `tensor.vs`, `metadata.vs`)

```vertex
public enum DType {
    Bool
    U8
    I8
    F8E5M2
    F8E4M3
    F4
    F6E2M3
    F6E3M2
    I16
    U16
    F16
    BF16
    I32
    U32
    F32
    I64
    U64
    F64
    C64
}

public struct TensorInfo {
    public dtype: DType
    public shape: Vec<uint>
    public dataOffsets: (uint, uint)
}
implement TensorInfo {
    public func nbytes(&self) -> uint
    public func nelems(&self) -> uint
}

public struct Metadata { ... }
implement Metadata {
    public func metadata(&self) -> Option<&HashMap<string, string>>
    public func tensors(&self) -> &HashMap<string, TensorInfo>
    public func info(&self, name: &string) -> Option<&TensorInfo>
    public func names(&self) -> Vec<&string>
    public func contains(&self, name: &string) -> bool
    public func len(&self) -> uint
    public func isEmpty(&self) -> bool
    public func dataLen(&self) -> uint
}

public trait View {
    func dtype(&self) -> DType
    func shape(&self) -> &[uint]
    func data<a>(&a self) -> Cow<a, [uint8]>
    func dataLen(&self) -> uint
}

public struct TensorView<a> { ... } // implements View, Clone, Debug
implement<a> TensorView<a> {
    public func new(dtype: DType, shape: &[uint], data: &a [uint8]) -> Result<TensorView<a>>
    public func dtype(&self) -> DType
    public func shape(&self) -> &[uint]
    public func data(&self) -> &a [uint8]
    public func nbytes(&self) -> uint
    public func nelems(&self) -> uint
    // Safe little-endian typed extraction helpers (alignment-independent):
    public func toVecBool(&self) -> Result<Vec<bool>>
    public func toVecU8(&self) -> Result<Vec<uint8>>
    public func toVecI8(&self) -> Result<Vec<int8>>
    public func toVecI16(&self) -> Result<Vec<int16>>
    public func toVecU16(&self) -> Result<Vec<uint16>>
    public func toVecI32(&self) -> Result<Vec<int32>>
    public func toVecU32(&self) -> Result<Vec<uint32>>
    public func toVecI64(&self) -> Result<Vec<int64>>
    public func toVecU64(&self) -> Result<Vec<uint64>>
    public func toVecF32(&self) -> Result<Vec<float32>>
    public func toVecF64(&self) -> Result<Vec<float64>>
}

public struct OwnedTensor { ... } // implements View, Clone, Debug
implement OwnedTensor {
    public func new(dtype: DType, shape: Vec<uint>, data: Vec<uint8>) -> Result<OwnedTensor>
    public func asView<a>(&a self) -> TensorView<a>
    public func dtype(&self) -> DType
    public func shape(&self) -> &[uint]
    public func data(&self) -> &[uint8]
    public func intoData(self) -> Vec<uint8>
}
```

### Readers (`reader.vs`, `mmap.vs`, `lazy.vs`, `sharded.vs`)

```vertex
public const MAX_HEADER_SIZE: uint = 100_000_000

public func readMetadata(bytes: &[uint8]) -> Result<(uint, Metadata)>
public func readFileMetadataBlocking(path: &string) -> Result<Metadata>

public struct SafeTensors<a> { ... }
implement<a> SafeTensors<a> {
    public func deserialize(bytes: &a [uint8]) -> Result<SafeTensors<a>>
    public func metadata(&self) -> Option<&HashMap<string, string>>
    public func info(&self, name: &string) -> Option<&TensorInfo>
    public func names(&self) -> Vec<&string>
    public func contains(&self, name: &string) -> bool
    public func len(&self) -> uint
    public func isEmpty(&self) -> bool
    public func tensor(&self, name: &string) -> Result<TensorView<a>>
    public func tensors(&self) -> Vec<(&string, TensorView<a>)>
}

@cfg(feature = "mmap")
public struct MmapFile { ... } // Send + Sync; owns fs.Mmap + Metadata
implement MmapFile {
    public func openBlocking(path: &string) -> Result<MmapFile>
    public func metadata(&self) -> Option<&HashMap<string, string>>
    public func info(&self, name: &string) -> Option<&TensorInfo>
    public func names(&self) -> Vec<&string>
    public func contains(&self, name: &string) -> bool
    public func len(&self) -> uint
    public func isEmpty(&self) -> bool
    public func tensor<a>(&a self, name: &string) -> Result<TensorView<a>>
    public func tensors<a>(&a self) -> Vec<(&a string, TensorView<a>)>
}

public struct LazyFile { ... } // Header-only open + on-demand seek/read
implement LazyFile {
    public func openBlocking(path: &string) -> Result<LazyFile>
    public func metadata(&self) -> Option<&HashMap<string, string>>
    public func info(&self, name: &string) -> Option<&TensorInfo>
    public func names(&self) -> Vec<&string>
    public func contains(&self, name: &string) -> bool
    public func len(&self) -> uint
    public func isEmpty(&self) -> bool
    public func readTensorBlocking(&mut self, name: &string) -> Result<OwnedTensor>
    public func readTensorIntoBlocking(&mut self, name: &string, dst: &mut [uint8]) -> Result<()>
}

public struct ShardedIndex { ... }
implement ShardedIndex {
    public func fromStr(s: &string) -> Result<ShardedIndex>
    public func fromFileBlocking(path: &string) -> Result<ShardedIndex>
    public func totalSize(&self) -> Option<uint64>
    public func weightMap(&self) -> &HashMap<string, string>
    public func shardFor(&self, name: &string) -> Option<&string>
    public func shardFiles(&self) -> Vec<&string>
}

@cfg(feature = "mmap")
public struct Checkpoint { ... } // Unified single-file or sharded mmap checkpoint
implement Checkpoint {
    public func openBlocking(path: &string) -> Result<Checkpoint>
    public func openShardsBlocking(paths: &[string]) -> Result<Checkpoint>
    public func shardCount(&self) -> uint
    public func len(&self) -> uint
    public func isEmpty(&self) -> bool
    public func names(&self) -> Vec<&string>
    public func contains(&self, name: &string) -> bool
    public func info(&self, name: &string) -> Option<&TensorInfo>
    public func tensor<a>(&a self, name: &string) -> Result<TensorView<a>>
}
```

### Writers (`writer.vs`, `sharded.vs`)

```vertex
public func serialize<V: View>(
    tensors: &[(&string, &V)],
    metadata: Option<&HashMap<string, string>>,
) -> Result<Vec<uint8>>

public func serializeToWriterBlocking<V: View, W: BlockingWriter>(
    writer: &mut W,
    tensors: &[(&string, &V)],
    metadata: Option<&HashMap<string, string>>,
) -> Result<uint64>

public func serializeToFileBlocking<V: View>(
    path: &string,
    tensors: &[(&string, &V)],
    metadata: Option<&HashMap<string, string>>,
) -> Result<()>

public struct ShardOptions { ... }
implement ShardOptions {
    public func new() -> ShardOptions
    public func withMaxShardSize(var self, bytes: uint64) -> ShardOptions // default 5 GiB
    public func withPrefix(var self, prefix: &string) -> ShardOptions     // default "model"
}

public func serializeShardedToDirBlocking<V: View>(
    dir: &string,
    tensors: &[(&string, &V)],
    metadata: Option<&HashMap<string, string>>,
    opts: &ShardOptions,
) -> Result<ShardedIndex>
```

### Errors (`error.vs`)

```vertex
public enum ErrorKind {
    HeaderTooSmall
    HeaderTooLarge
    InvalidHeaderUtf8
    InvalidHeaderJson
    InvalidHeaderDeserialization
    InvalidDType
    InvalidOffset
    ShapeOverflow
    TensorInvalidInfo
    IncompleteMetadata
    OverlappingOffsets
    TensorNotFound
    DuplicateTensorName
    InvalidIndex
    UnsafeShardPath
    Io
}

public struct Error { ... } // implements Display, Debug, core.error.Error
public type Result<T> = core.result.Result<T, Error>
```

---

## 7. Small prerequisite in `vertex` (`std/fs`: `Mmap`)

To enable zero-copy `MmapFile` and `Checkpoint` without duplicating OS FFI in
`safetensors` and `gguf`, add read-only `Mmap` to `std/fs`:

```vertex
// In std/fs:
public struct Mmap { ... } // Send + Sync; Drop unmaps via munmap / UnmapViewOfFile

implement Mmap {
    /// Maps the entire `file` read-only (`PROT_READ | MAP_PRIVATE`).
    /// For empty files (0 bytes), returns an empty mapping without invoking `mmap`.
    /// Callers must ensure the underlying file is not truncated or modified in place
    /// while the mapping is live.
    public func openBlocking(file: &File) -> io.Result<Mmap>
    public func openPathBlocking(path: &string) -> io.Result<Mmap>
    public func asBytes(&self) -> &[uint8]
    public func len(&self) -> uint
    public func isEmpty(&self) -> bool
}
```

Both `safetensors` and `gguf` share `fs.Mmap` immediately, and `safetensors`
gates `MmapFile` / `Checkpoint` behind `feature mmap default` in `vs.mod` so
minimal or embedded targets can disable it with `--no-default-features`.

---

## 8. Package layout (`vertex-language/safetensors`)

```text
safetensors/
├── vs.mod                 # module safetensors; require json; feature mmap default
├── .gitattributes
├── .gitignore
├── LICENSE                # MIT
├── README.md
├── error.vs               # Error, ErrorKind, Result<T>
├── dtype.vs               # DType enum, bit/byte size math, string parsing
├── metadata.vs            # TensorInfo, Metadata, strict header parser & offset validator
├── tensor.vs              # View trait, TensorView<a>, OwnedTensor, LE typed helpers
├── reader.vs              # SafeTensors<a> zero-copy buffer reader & readMetadata
├── lazy.vs                # LazyFile (header-only open + seek/read streaming)
├── mmap.vs                # MmapFile (@cfg(feature = "mmap"))
├── writer.vs              # serialize, serializeToWriterBlocking, serializeToFileBlocking
├── sharded.vs             # ShardedIndex, Checkpoint, ShardOptions, serializeShardedToDirBlocking
├── examples/
│   └── inspect/
│       └── main.vs        # CLI inspector for single & sharded .safetensors checkpoints
└── tests/
    ├── format_tests.vs    # All DTypes, round-trip serialize/deserialize, alignment padding
    ├── validation_tests.vs# Security & fuzz vectors: OOB, overlaps, gaps, overflow, >100 MB header
    ├── file_tests.vs      # LazyFile, MmapFile, atomic file writes, empty tensors
    └── sharded_tests.vs   # ShardedIndex, Checkpoint single & multi-shard, path-traversal rejection
```

---

## 9. Verification plan

1. **Format & interop round-trip:**
   - Serialize and deserialize every `DType` (including `BF16`, `F16`, `F8_E4M3`,
     `F8_E5M2`, `F4`, `BOOL`, `C64`, and 0-element tensors) and verify header
     8-byte alignment padding and byte-for-byte binary layout against a
     reference fixture generated by standard Safetensors writers.
2. **Security & malformed input suite:**
   - Truncated `< 8` byte files, `headerLen > 100_000_000`, invalid UTF-8
     header, non-object JSON header, non-string `__metadata__` value, duplicate
     tensor keys, unknown `dtype`, shape multiplication overflow (`uint.MAX`),
     offset out-of-bounds, overlapping offsets, gaps/trailing bytes in data
     buffer, mismatched `end - begin` vs shape byte size, and `../` path
     traversal in `model.safetensors.index.json`.
3. **All three reading modes & sharded checkpoints:**
   - Verify identical tensor bytes across `SafeTensors.deserialize`, `LazyFile`,
     `MmapFile`, and `Checkpoint` (both single-file and multi-shard directory
     with `model.safetensors.index.json`), plus `--no-default-features` build
     without `mmap`.
4. **Live smoke test:**
   - Download a small real Hugging Face model (e.g. `Qwen/Qwen3-0.6B` or a small
     embedding model) via `hf` and inspect every tensor with `examples/inspect`.

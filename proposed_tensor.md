# Proposed: `tensor`, the n-dimensional array package

Written 2026-12-14. A brainstorm, not a settled design: what `Tensor` is in
Vertex, how it owns memory, what its operations are called, how they become
kernels, and what std and vsc still need to provide.

GPU §8 (`proposed_vertex_gpu.md`) names `tensor` as "the one to get right first":
the shared vocabulary that `linalg`, `autodiff`, `nn`, `llm` and `image` build
on. This document is that package's design.

The goal: one official `Tensor` type that runs on every backend std's `gpu`
has (Metal, CUDA and the CPU fallback today), with no build flags, written in
plain Vertex `kernel func`s, and safe by default. If every package brings its
own array type (Rust's ndarray, nalgebra, candle and burn), the ecosystem
splits. One `Tensor` that others extend, with DLPack for the outside world,
avoids that.

References:

- **`todo/proposed_vertex_gpu.md`**: the language and runtime this sits on.
  This document cites it as "GPU §N": GPU §3.7 (ML naming), §7 (what goes
  where), §8 (the package map), and §12–§18 (what is built).
- **`vertex/library/core/src/gpu`**: `Plain`, `Float`, `Grid`, `Kernel`,
  `KernelArg`, `LaunchArgs` (up to 8 parameters), `group var`, `subgroup`.
- **`vertex/library/std/src/gpu`**: `Device`, `Buffer<T: Plain>`,
  `BufferSlice`, `Queue`, `Event`, `Backend`, `Feature`, `Limits`.
- **`vertex/library/core/src/simd`**: `Simd<T, N>` and the `float32x4`
  aliases, used for vectorized loads in contiguous kernels.
- **`obsidian/crates/ir/src/intrinsics/air.rs`**: the 8×8 `simdgroup_matrix`
  load, store and multiply-accumulate (`f32`, `f16`, `f16`→`f32`), the first
  hardware matrix path a `linalg` provider can use on Metal.
- **`window`**, **`http`**: the shape of an official package (own repo,
  `vs.mod`, `@cfg` requires, a README that leads with a whole program).
- **`todo/proposed_ollm.md`**: the end user. `ollm` needs `llm`, which needs
  `nn` and `linalg`, which need `tensor`.

---

## 1. Where things stand

| Piece | Today | Gap for `tensor` |
| --- | --- | --- |
| Element types | `float16`, `bfloat16`, `float32`, `float64`, every integer, SIMD vectors; `gpu.Plain` (no `bool`, `char` or enums) | No `float8*`/`float4*` yet; `bool` isn't `Plain`, so a mask needs a stored type |
| Generic kernels | `kernel func f<T: gpu.Float>` instantiated from host launch sites (GPU §17) | A `float64` instance in a Mac build is a **compile error**, not "left out of the Metal module" (GPU §15, §17 known gaps) |
| Device memory | `Buffer<T>`, `slice`/`sliceMut`, `upload`, `download`, `copyFrom`, unified-memory `asSlice` | No reinterpreting a `Buffer<uint8>` as `Buffer<T>`, no owned sub-buffers: a caching allocator or a single-upload weight file needs one of them |
| Launch | `launchBlocking`, and `launch` returning a `@mustUse` future that submits on first poll and waits in `drop` | No way to **enqueue and return**: every tensor op would wait for the GPU, or force `async` through every expression |
| Parameters | Up to 8, values, slices, `&T`, `Buffer`s; structs by value (`Indirect`) | Fine: shape and strides go in one struct |
| Group memory | `group var` with compile-time sizes | No `group &mut [T]` sized at launch; const-generic kernels (`<const TILE: uint>`) untested |
| Subgroup ops | `Lane` = `int32`, `uint32`, `float32`, `float16`, `bfloat16` | `int64`/`float64` reductions need group-memory trees instead |
| Files | `fs.readBytesBlocking`, `File` with seek | No memory mapping; no JSON (the safetensors header is JSON) |
| Matrix hardware | AIR `simdgroup_matrix` 8×8 in obsidian; PTX `mma.sync` only through inline `asm` | No `gpu/metal`/`gpu/cuda` modules yet (GPU phase 5) |

The base is good: a portable kernel already runs on Metal, CUDA and the CPU
fallback with the same results, panics come back as `Err`, and the borrow
checker already protects host memory during launches. Most of this proposal is
library design, plus a short list of asks for std and vsc (§11.2).

---

## 2. Design rules

1. **One `Tensor`, every backend.** A tensor lives on a `gpu.Device`, the same
   type std uses, and that includes `Backend.Cpu`. There is no separate CPU
   array type and no backend type parameter: the CPU fallback *is* the CPU
   backend, so every op is written once, as a `kernel func`.
2. **Typed by default, dynamic where data decides.** `Tensor<T>` has a
   compile-time element type, so `a + b` with mismatched types is a type
   error and every kernel is monomorphized. `AnyTensor` carries a runtime
   `DType` for the places where a file decides the type (loading weights),
   and converts to `Tensor<T>` before compute.
3. **Ownership tells the truth.** A `Tensor<T>` owns its memory. Views borrow
   it. There is no hidden shared storage and no reference count deciding
   whether an op may write in place: moving a tensor into an op is what lets
   the op reuse its memory. The borrow checker keeps a view from outliving its
   tensor and from aliasing a mutable view.
4. **Eager, ordered, and asynchronous.** An op enqueues its kernel and returns
   at once. Work on one queue runs in order, so results are always right.
   The host waits only when it reads a value (`toVec`, `item`, `Display`).
   This is PyTorch's CUDA model, which users already understand.
5. **Converged names.** Take op names from the Python Array API standard
   where it and PyTorch differ only by habit, in `camelCase` (GPU §3.7).
   Where Vertex's keywords get in the way (`var`, `where`), say so and pick
   once (§3.3).
6. **Correct first, fast by layering.** `tensor` ships portable kernels that
   are correct on every backend and decently fast. `linalg` and the backend
   modules (`gpu/cuda`, `gpu/metal`) make specific ops fast through a narrow
   provider hook (§7.6), never by forking the type.
7. **The CPU fallback is the reference.** Every op is tested on every
   available backend against the CPU fallback and against NumPy goldens.
   `--gpu-check` runs the whole test suite for races.

---

## 3. Prior art, and the names

### 3.1 What the others chose

| | Element type | Rank | Storage and views | Execution | Lesson for Vertex |
| --- | --- | --- | --- | --- | --- |
| **NumPy** | runtime `dtype` | runtime | shared base array; slices are views; strides | eager, CPU | Broadcasting and strides are the model everyone knows |
| **PyTorch** | runtime `dtype` | runtime | shared `Storage`, views alias it; version counters catch misuse | eager, async per CUDA stream; caching allocator | Async enqueue with sync on read; the caching allocator is not optional |
| **JAX** | runtime `dtype` | runtime | immutable arrays; `x.at[i].set(v)` | traced, `jit`-compiled through XLA | Immutability makes compilation easy and in-place updates awkward |
| **MLX** | runtime `dtype` | runtime | unified memory, no device copies | lazy; `mx.eval` forces | Lazy graphs fuse well, but errors and costs appear far from their cause |
| **Burn** (Rust) | `Tensor<B, const D, K>`: backend and rank are type parameters | compile time | ops consume `self`; clone is cheap (shared); reused in place when unique | eager or fused, per backend | Consuming ops make in-place reuse natural; backend-as-type-parameter spreads generics everywhere |
| **candle** (Rust) | runtime `DType` | runtime | `Arc`-shared storage | eager; `Device` enum (Cpu, Cuda, Metal) | Close to PyTorch, and simple; a dynamic dtype means every op matches on it |
| **ndarray** (Rust) | `ArrayBase<S, D>`: generic element and storage | static or dynamic | `Array` owns, `ArrayView`/`ArrayViewMut` borrow; `s![..]` slicing | eager, CPU | Owner + borrowed views is the Rust-native model; slicing needs a good syntax |
| **tinygrad** | runtime | runtime | lazy buffers | lazy, everything fused from a few primitive ops | A small primitive set is enough to build everything on top |
| **Mojo** | `LayoutTensor[dtype, layout]` | compile-time layout | non-owning view over memory | kernels written against layouts | Compile-time layouts make tile code fast; they belong in kernels, not user code |
| **Metal 4** | `MTLTensor` data type | runtime | a resource like a buffer or texture | used inside shaders and ML passes | Even graphics APIs now say `Tensor` |

Vertex's choice, in one line: **ndarray's ownership, PyTorch's execution
model, the Array API's names, and a `gpu.Device` for placement.**

### 3.2 Types and concepts

| Concept | PyTorch | Array API / NumPy | MLX | Burn | candle | **Vertex** |
| --- | --- | --- | --- | --- | --- | --- |
| The n-d type | `Tensor` | `ndarray`, `Array` | `array` | `Tensor` | `Tensor` | **`Tensor<T>`** |
| Borrowed view | (a `Tensor` that aliases) | (a view `ndarray`) | — | — | (a `Tensor` that aliases) | **`TensorView<a, T>`, `TensorViewMut<a, T>`** |
| Runtime element type | `torch.dtype` | `dtype` | `Dtype` | `DType` | `DType` | **`DType`**, and **`AnyTensor`** |
| Element type, static | — | — | — | `Element` | `WithDType` | **`tensor.Element`** |
| Shape | `torch.Size` | `tuple` | `list` | `Shape` | `Shape` | **`Shape`** |
| Strides and offset | `stride()`, `storage_offset()` | `strides` | — | (internal) | `Layout` | **`Layout`** |
| Placement | `torch.device` | `device` | (unified) | `Device` | `Device` | **`gpu.Device`** |
| Axis argument | `dim` | `axis` | `axis` | `dim` | `dim` | **`axis`** (an `int`, negative counts from the end) |

- **`axis`, not `dim`.** The Array API, NumPy, JAX and MLX say `axis`; only
  PyTorch and its Rust followers say `dim`. "Dim" also reads as "dimension
  size" next to `Dim3` in `gpu`. GPU §3.7 already wrote `sum(axis)`.
- **`Shape`, not `Size`.** `Size` is a byte count everywhere else in std.

### 3.3 Operations

| Group | PyTorch | Array API | **Vertex** | Note |
| --- | --- | --- | --- | --- |
| Creation | `zeros`, `ones`, `full`, `arange`, `linspace`, `eye`, `empty` | same | **`zeros`, `ones`, `full`, `arange`, `linspace`, `eye`, `uninit`** | `empty` reads as "has no elements"; Vertex says `uninit` (and it's `unsafe` to read before writing) |
| Copy from host | `torch.tensor(data)` | `asarray` | **`fromSlice(data, shape)`, `from(nestedArray)`** | |
| To host | `.tolist()`, `.numpy()`, `.item()` | — | **`toVec()`, `item()`**, both async with `…Blocking` forms | std's `download` / `downloadBlocking` pair |
| Element type | `.to(dtype)` | `astype` | **`cast<U>()`** | Reads like Vertex's `as`; `astype` is a NumPy-ism |
| Device | `.to(device)` | `to_device` | **`to(&device)`** | |
| Reshape | `reshape`, `view` | `reshape` | **`reshape`** | Copies only when the layout requires it (§4.4) |
| Axes | `permute`, `transpose`, `.T`, `.mT` | `permute_dims`, `matrix_transpose`, `.mT` | **`permute`, `transpose(a, b)`, `mT()`** | GPU §3.7 already chose `permute` |
| Insert / drop axes | `unsqueeze`, `squeeze` | `expand_dims`, `squeeze` | **`expandDims`, `squeeze`** | `unsqueeze` is defined by what it isn't |
| Broadcast | `expand`, `broadcast_to` | `broadcast_to` | **`broadcastTo`** | `expand` is ambiguous |
| Join / split | `cat`, `stack`, `split`, `chunk` | `concat`, `stack`, — | **`concat`, `stack`, `split`, `chunk`** | GPU §3.7 already chose `concat` |
| Select | `torch.where` | `where` | **`select(mask, a, b)`** | `where` is a Vertex keyword (as in Rust); `select` is also the SIMD mask name planned in GPU §14. This amends GPU §3.7 |
| Gather | `index_select`, `gather`, `scatter_add` | `take`, `take_along_axis` | **`take`, `takeAlongAxis`, `scatterAdd`** | |
| Compare | `lt`, `le`, `gt`, `ge`, `eq`, `ne` | `less`, `less_equal`, … | **`lt`, `le`, `gt`, `ge`, `eq`, `ne`** | The names Rust's `PartialOrd` and `PartialEq` already use |
| Reduce | `sum`, `mean`, `prod`, `min`, `max`, `amax`, `argmax`, `any`, `all`, `var`, `std` | `sum`, `mean`, `prod`, `min`, `max`, `argmax`, `any`, `all`, `var`, `std` | **`sum`, `mean`, `prod`, `min`, `max`, `argmin`, `argmax`, `any`, `all`, `variance`, `stdDev`** | `var` is a Vertex keyword, and `x.std()` reads as the package. Spelled out instead |
| Scan | `cumsum`, `cumprod` | `cumulative_sum` | **`cumulativeSum`, `cumulativeProd`** | |
| Linear algebra | `matmul`, `@` | `matmul`, `@`, `tensordot`, `vecdot` | **`matmul`, `vecdot`** | No `@` operator in Vertex |
| Normalizing reductions | `softmax`, `log_softmax`, `logsumexp` | — | **`softmax`, `logSoftmax`, `logSumExp`** | Numerically delicate, so they live in `tensor`, not `nn` |
| Element-wise math | `exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `sigmoid`, `abs`, `clamp`, `pow`, `maximum` | `exp`, `log`, `sqrt`, `tanh`, `abs`, `clip`, `pow`, `maximum` | **`exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `sigmoid`, `abs`, `clamp`, `pow`, `maximum`, `minimum`** | `clamp` as on Vertex's scalars; `maximum` is element-wise, `max` reduces |

**Activations** (`gelu`, `silu`, `relu`), normalization layers, losses and
attention are `nn`'s (GPU §8). `tensor` stops at what a NumPy user
would expect to find in NumPy.

---

## 4. The types

### 4.1 Elements and `DType`

```vertex
/// A type a tensor can hold. Sealed: implemented for the types below.
public trait Element: Copy + Send + Sync {
    /// How the value is stored in device memory.
    type Storage: gpu.Plain
    /// The runtime tag for this type.
    const DTYPE: DType
}

public enum DType {
    Bool
    Int8; Int16; Int32; Int64
    Uint8; Uint16; Uint32; Uint64
    Float16; Bfloat16; Float32; Float64
    // later, once the language has them (GPU §3.5):
    // Float8e4m3; Float8e5m2; Float4e2m1
}
```

- **Numbers store as themselves** (`Storage = Self`). `bool` stores as
  `uint8` (0 or 1), because `bool` isn't `gpu.Plain`: a racy write could make
  an invalid `bool` (GPU §4.3). A comparison returns a `Tensor<bool>`, and its
  kernels read and write `uint8`.
- **Trait families for ops.** `Numeric: Element` (arithmetic, `sum`, `prod`),
  `Float: Numeric + gpu.Float` (`exp`, `softmax`, `mean`), `Integer: Numeric`
  (bitwise ops, `%`). The bounds say which ops a type has, at compile time.
- **The DType names** follow Vertex's long-form type names in `PascalCase`, as
  GPU §3.7 wrote `DType.Bfloat16`. `dtype.name()` returns the PyTorch
  spelling (`"bfloat16"`), which is also what safetensors and DLPack readers
  expect.

### 4.2 `Tensor<T>` and its views

```vertex
public struct Tensor<T: Element> {
    buffer: gpu.Buffer<T.Storage>   // owned
    layout: Layout                  // shape, strides, offset
}

public struct TensorView<a, T: Element> {
    buffer: &a gpu.Buffer<T.Storage>
    layout: Layout
}

public struct TensorViewMut<a, T: Element> {
    buffer: &a mut gpu.Buffer<T.Storage>
    layout: Layout
}
```

- **`Tensor` owns.** Dropping it returns its memory to the device's pool
  (§6.4). `clone()` copies on the device.
- **Views borrow.** `x.view()` and `x.viewMut()` make views; every layout op
  (§4.4) works on all three types. Many `TensorView`s can coexist; a
  `TensorViewMut` is exclusive. The borrow checker enforces it, at no cost.
- **Everything reads through `AsView<T>`.** Ops are generic over
  `X: AsView<T>`, so a tensor, a view and a mutable view mix freely as
  inputs.
- **`Send + Sync`**, since `Buffer` is. Tensors can move between threads and
  be read from several at once.

Why not shared storage, as PyTorch and candle have it:

| | Model | For | Against |
| --- | --- | --- | --- |
| A | **Owner + borrowed views** (ndarray) | Aliasing is visible in types; in-place reuse is decided at compile time, by moves; no reference counting; fits the launch borrow rules already built | A view can't outlive its tensor, so a struct holding views needs a lifetime |
| B | Shared storage, consuming ops, reuse when the count is 1 (Burn) | No lifetimes in user structs; cheap `clone` | Whether an op writes in place depends on a run-time count; aliasing is invisible; `Arc` traffic on every op |
| C | `class Tensor` (Vertex's `Rc<RefCell<…>>`) | Feels like Python | Not `Send`; borrow failures become run-time panics |

**Recommendation: A.** It is the model that makes Vertex's borrow checker
useful for tensors rather than something to work around. A program that
really needs shared ownership writes `Arc<Tensor<T>>`, and `autodiff` (whose
graph needs shared nodes) wraps tensors in its own type. The one place A
hurts, weights held as views into one big file buffer, is avoided by giving
each weight its own buffer (§9.1).

### 4.3 `Shape` and `Layout`

```vertex
public const maxRank: uint = 8

public struct Shape { rank: uint8; dims: [uint; maxRank] }

public struct Layout {
    shape: Shape
    strides: [int; maxRank]   // in elements; 0 for a broadcast axis; negative for a flip
    offset: uint              // in elements, into the buffer
}
```

- **Rank is dynamic, up to 8.** Loaded models decide shapes at run time, and
  every framework in §3.1 except Burn uses dynamic rank. Eight covers every
  model in use (PyTorch allows more, but nothing common needs it). A fixed
  array keeps `Layout` `Plain`, so it goes to a kernel by value in one
  parameter.
- **Static rank, later, as a wrapper.** Burn's `Tensor<B, 3>` catches rank
  mistakes at compile time, but a reduction must return rank `D - 1`, which
  needs const-generic arithmetic. A `Tensor3<T>`-style wrapper over `Tensor<T>`
  can come later without changing the core type.
- **Shapes are `&[uint]`**: `tensor.zeros<float32>(&[2, 3])`. A generic
  `IntoShape` parameter would make it `zeros<float32, _>([2, 3])`, since
  Vertex wants every generic argument once one is written (found in phase
  T0). `shape.dims()` passes a `Shape`.
- **Negative axes** count from the end (`-1` is the last), as in every
  framework. Axis arguments are `int` for that reason.

### 4.4 Layout ops: consuming, and free

Layout ops change only the `Layout`. They take `self`, so they apply to an
owned tensor (keeping ownership), a view (keeping the borrow) or a mutable
view, and never copy:

```vertex
let x = tensor.arange<float32>(0.0, 24.0, 1.0).reshape(&[2, 3, 4])
let t = x.view().permute([2, 0, 1])          // borrows x; shape [4, 2, 3]
let row = x.view().slice((1, .., 0..2))      // shape [3, 2]
let y = x.transpose(-2, -1)                  // consumes x; shape [2, 4, 3], strided
let z = y.contiguous()                       // copies into row-major order
```

- **The free ones:** `permute`, `transpose`, `mT`, `slice`, `expandDims`,
  `squeeze`, `broadcastTo`, `flip`.
- **`reshape`** is free when the strides allow it and copies otherwise, as
  PyTorch's `reshape` does. On a view, a copy can't be returned as a view, so
  `TensorView.reshape` returns a `CowTensor<a, T>` (borrowed or owned);
  `view.reshapeView(shape)` panics instead of copying, for code that must not
  allocate.
- **`contiguous()`** on an owned tensor returns it unchanged when it already
  is contiguous, and otherwise runs one copy kernel. On a view it returns a
  `CowTensor`, as `reshape` does.

### 4.5 Slicing without a macro

ndarray needs `s![1, .., 0..2]`. Vertex has no user macros, and `Index`
returns a reference, so `x[…]` can't make a view. Slicing is a method taking a
tuple of index specs:

```vertex
x.view().slice((1, .., 0..2))                // int drops the axis; ranges keep it
x.view().slice((.., tensor.newAxis, 3..))    // newAxis inserts an axis of 1
x.view().slice((tensor.step(.., -1),))       // every element, reversed
```

`IntoSliceSpec` is implemented for `int`, every range type, `RangeFull`,
`newAxis` and `Step`, and `IntoSliceSpecs` for tuples of them up to rank 8, so
the tuple is checked at compile time. Reading one element is a device
round trip, so it's spelled as one: `x.view().slice((1, 2)).itemBlocking()?`.

### 4.6 `AnyTensor`

```vertex
public enum AnyTensor {
    Bool(Tensor<bool>)
    Int8(Tensor<int8>)
    // … one variant per DType …
    Float16(Tensor<float16>)
    Bfloat16(Tensor<bfloat16>)
    Float32(Tensor<float32>)
    Float64(Tensor<float64>)
}
```

- **What it is for:** loading and saving (§9), DLPack, and printing. A file
  decides the type, and code converts once: `w.downcast<float16>()?` (an
  `Err` if it holds another type) or `w.cast<float32>()` (converting).
- **What it isn't for:** compute. `AnyTensor` has no arithmetic. Every op on
  it would instantiate every op's kernel for every dtype, which costs build
  time and binary size, and (today) breaks Mac builds on `float64` (§11.2, ask 1).
  candle's experience is that a dynamic dtype on the compute path turns every
  op into a `match`.

---

## 5. The API by example

### 5.1 A whole program

```vertex
package main

import "tensor"
import { Tensor } from "tensor"

func main() -> tensor.Result<()> {
    let x: Tensor<float32> = tensor.from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])   // [2, 3]
    let w = tensor.ones<float32>(&[3, 2])
    let b = tensor.from([0.5, -0.5])

    let y = x.matmul(&w) + &b                                       // [2, 2], broadcasting b
    let p = y.softmax(-1)

    println("{p}")
    // tensor([[0.7311, 0.2689],
    //         [0.7311, 0.2689]], dtype=float32, device=Apple M1 (Metal))
    println("{:?}", p)                                              // Tensor<float32>[2, 2] on Apple M1 (Metal)
    let total = p.sum(..).itemBlocking()?
    println("{total}")                                              // 2
    Ok(())
}
```

`vertex run .` runs this on the Mac's GPU, on an NVIDIA GPU, or on the CPU.
Nothing names a backend, and there are no `.await`s: ops enqueue, and only
`println("{p}")` and `itemBlocking` wait. (It uses `softmax`, so it runs from
phase T1 on; §13.)

### 5.2 Devices

```vertex
let a = tensor.zeros<float32>(&[1024, 1024])                   // the default device
let dev = gpu.devices().intoIter().find(func(d) { d.backend() == gpu.Backend.Cuda }).expect("no CUDA device")
let b = tensor.on(&dev).randn<float16>(&[1024, 1024], 7)       // shape, seed
let c = a.to(&dev)                                              // copy across devices
```

- **The default device** is `gpu.Device.default()`, so `VERTEX_GPU=cpu` moves
  a whole program to the CPU with no code change.
- **`tensor.on(&dev)`** mirrors a kernel's `saxpy.on(&dev)` in std.
- **Mixing devices** in one op panics with both device names. Copies are
  always explicit (`to`).
- **No named or default arguments in Vertex.** Where PyTorch uses keyword
  defaults (`keepdim=False`, `dtype=None`), Vertex uses a separate method or a
  wrapper type (§5.4).

### 5.3 Arithmetic and broadcasting

Each line stands alone:

```vertex
let c = &a + &b              // new tensor; a and b are borrowed
let c = a + &b               // reuses a's memory when it's contiguous and the result's shape
let c = &a * 2.0             // scalar on the right
let c = 2.0 * &a             // and on the left, for each Numeric type
a += &b                      // in place; a must be owned or a TensorViewMut
let m = a.gt(&b)             // Tensor<bool>
let c = tensor.select(&m, &a, &b)
```

- **NumPy's broadcasting rules**, done in the `Layout` (stride 0), never by
  materializing.
- **Operators take `&` operands**, as ndarray's do. A moved left operand is
  the in-place path: in `x = x * 0.5 + &bias` both ops write into `x`'s
  memory, so nothing is allocated. That is Burn's optimization, decided by
  the type system instead of a reference count.
- **Mixed element types are a type error.** `&a_f16 + &b_f32` doesn't
  compile; write `a_f16.cast<float32>()`. PyTorch's promotion rules are
  convenient and a known source of silent `float64` upcasts.
- **Shape mismatches panic**, with both shapes in the message, as an
  out-of-range slice index does. They are bugs in the program, not
  conditions to handle. `tryBroadcast`, `tryMatmul` and `tryReshape` return
  `Result` for code whose shapes come from data.

### 5.4 Reductions

```vertex
x.sum(..)                          // every axis → rank 0
x.sum(-1)                          // the last axis
x.sum([0, 2])                      // several axes
x.sum(tensor.keep(-1))             // keep the reduced axis as size 1
x.argmax(-1)                       // Tensor<int64>
x.mean(..).itemBlocking()?
```

- **`IntoAxes`** is implemented for `int`, `[int; N]`, `RangeFull` (all axes)
  and `Keep<…>`. `keep(...)` is the `keepdims=True` of the Array API, as a
  wrapper because Vertex has no keyword arguments.
- **Accumulation type.** `float16` and `bfloat16` sums accumulate in
  `float32` and round once at the end, as PyTorch does on CUDA. Integer sums
  keep their type and wrap on overflow (checking every partial sum on a GPU
  costs too much). `sumAs<U>()` chooses the accumulator explicitly, for
  example `sumAs<int64>()`.
- **Order.** A reduction's order is fixed for a given backend and shape, so
  results repeat run to run. Across backends they can differ in the last bits
  (§10.1).

### 5.5 Reading results

| Call | Waits? | Returns |
| --- | --- | --- |
| `x.toVec().await` / `x.toVecBlocking()` | yes | `Result<Vec<T>>`, row-major |
| `x.item().await` / `x.itemBlocking()` | yes | `Result<T>`; panics unless one element |
| `x.view().asSlice()` | yes | `Option<&[T]>`: zero-copy on unified memory, when contiguous |
| `x.sync()` / `x.syncBlocking()` | yes | `Result<()>`: surfaces deferred errors (§6.3) |
| `println("{x}")` | yes | NumPy-style values, summarized past 1,000 elements |
| `println("{x:?}")` | **no** | type, shape and device only |

`Debug` never waits, so `{:?}` in a log line never stalls the GPU.

---

## 6. The execution model

### 6.1 Eager, ordered, asynchronous

Each op validates shapes on the host, allocates its output from the pool,
enqueues one kernel (or a few) on the tensor's device queue, and returns. The
host runs ahead of the GPU until it reads a value. This is what makes eager
mode fast in PyTorch: the Python is overlapped with the kernels. Vertex is
faster than Python at issuing launches, so the queue stays full more easily.

**This needs one thing std doesn't have** (§11.2, ask 2): an enqueue that
returns without a future. Today `launch` returns a future that submits on its
first poll and waits in `drop`. Tensor kernels take only `Buffer`s and values,
never host slices, and std already tracks pending launches per buffer (and
makes host access wait), so enqueue-and-forget is sound for them:

```vertex
// proposed std addition, for arguments that are all device memory or values:
k.on(&queue).submit(grid, args)?     // enqueued; returns at once
```

Until it exists, `tensor` uses `launchBlocking`: correct, but every op waits.
That is acceptable for phases T0 and T1 (§13), and it is the baseline the
benchmarks measure the change against.

### 6.2 Queues

- Each device has one tensor queue (its default queue), so ops on one device
  run in the order the program issued them.
- `tensor.withQueue(&q, func() { … })` runs a block on another queue, for
  overlapping independent work. Tensors remember the queue that last wrote
  them; using a tensor on another queue inserts a `gpu.Event` wait, so the
  order stays right without the user thinking about it.

### 6.3 Errors

Three kinds, handled three ways:

| Kind | Examples | When it's reported | How |
| --- | --- | --- | --- |
| Program bugs | shape mismatch, axis out of range, mixed devices | immediately, on the host | panic (`try…` variants return `Err`) |
| Device failures | out of memory, driver error, a kernel panic | at the next sync point | the queue records the first error and skips every later op on it; `toVec`, `item`, `sync` return `Err(tensor.Error.Device(gpu.Error))` |
| Bad input data | a corrupt file, an unknown dtype | when loading | `Err(tensor.Error.Format(…))` |

- **Deferred device errors** are how CUDA already behaves (an asynchronous
  failure surfaces at the next synchronize), and how PyTorch reports them.
  Doing it explicitly means `a + &b` can stay an infallible operator.
- **Out of memory** at allocation: the op returns a tensor marked failed,
  with no memory, and sets the queue's error, so later ops are skipped as
  above. The first sync point returns `Err(OutOfMemory)`. Open question 2 is
  whether to panic instead.
- **`tensor.Result<T>`** is `Result<T, tensor.Error>`, and `tensor.Error`
  converts from `gpu.Error`, so `?` works across both packages.

### 6.4 Memory: the caching allocator

Every op allocates an output. A driver allocation per op (`cuMemAlloc`,
`newBufferWithLength`) costs tens of microseconds; PyTorch's caching
allocator exists because of it.

- **Pools per device and queue**, bucketed by size (round up to 512 bytes
  under 1 MiB, to 2 MiB above).
- **Stream-ordered reuse.** A dropped tensor's memory goes back to its queue's
  pool *without waiting* for the GPU. The next op on the same queue may reuse
  it, because the queue runs in order: the old readers finish before the new
  writer starts. A different queue reuses it only after an event. This is how
  PyTorch avoids stalls on free.
- **It needs a std change** (§11.2, ask 3): the pool keeps `Buffer<uint8>`s and
  hands them out as `Buffer<T>`. std needs `Buffer.reinterpret<U: Plain>()`
  (checked size and alignment), or the pool keeps one pool per element type
  until then.
- **`tensor.memory()`** reports allocated and cached bytes per device;
  `tensor.emptyCache()` releases cached blocks to the driver.

### 6.5 The CPU

The CPU is a `gpu.Device` with `Backend.Cpu`, and tensor ops on it run the
same kernels through the CPU fallback (GPU §18): a thread pool over groups,
with work-item loops at barriers. That gives three things for free:

- every op works on a machine with no GPU, including CI;
- the CPU is the reference in tests (§10);
- `--gpu-check` checks every tensor kernel for races.

The fallback isn't tuned like a BLAS. A CPU-tuned `linalg` provider (§7.6)
can make `matmul` fast on CPUs later, without a second tensor type.

---

## 7. Kernels inside `tensor`

### 7.1 How an op becomes a kernel

Each op is one generic `kernel func`, instantiated for the element types a
program actually uses, from the op's launch site (GPU §17). A program that
only uses `float32` tensors builds only `float32` kernels.

```vertex
/// out = Op(a, b), element-wise, with broadcasting done in the layouts.
@groupSize(256)
kernel func binary<T: Element, Op: BinaryOp<T>>(
    a: &[T.Storage], la: Layout,
    b: &[T.Storage], lb: Layout,
    out: &mut [Op.Out], n: uint,        // Op.Out is a storage type: uint8 for comparisons
) {
    let i = gpu.index()
    if i >= n { return }
    let ia = la.offsetOf(i)             // contiguous: la.offset + i
    let ib = lb.offsetOf(i)
    out[i] = Op.apply(a[ia], b[ib])
}
```

- **The op is a type, not a value** (`AddOp`, `MulOp`, …), with a static
  `apply`. It costs nothing at run time and instantiates one kernel per
  (op, type) pair.
- **Strided and contiguous in one kernel.** `Layout.offsetOf` branches on a
  contiguity flag in the layout, a uniform branch, which costs nothing on a
  GPU. Separate instances would double the kernel count; measure before
  splitting them.
- **Vectorized loads.** On contiguous inputs whose length and offset allow
  it, the op reads `float32x4` / `float16x8` (GPU §14) and processes four or
  eight elements per thread. This is the main lever on memory bandwidth.
- **32-bit indexing.** A tensor under 2³¹ elements uses 32-bit index math
  (strided offsets need a division per axis, much cheaper in 32 bits), chosen
  by a second uniform flag. Larger tensors use 64-bit math.
- **Bounds checks** stay on (GPU §4.6). Kernels whose offsets the host has
  already validated use `getUnchecked` in `unsafe` blocks, each with a comment
  naming the host check that justifies it, and `--gpu-check` covers them in
  tests.

### 7.2 Parameter budget

`LaunchArgs` takes at most 8 parameters. A binary op uses 6. A layout is one
`Indirect` struct parameter, not a list of shapes and strides, so no op needs
more than 8. Ops with many inputs (`concat` of 20 tensors) launch once per
input, or pass a device array of buffer offsets.

### 7.3 Reductions

- **One group per output row.** The reduced axes are permuted to the inner
  end in the layout (free), and each group reduces one row: per-thread
  partial sums, `subgroup.sum`, then a `group var` across subgroups (GPU
  §4.4's `groupSums`).
- **Full reductions** of large tensors are two launches: per-group partials,
  then one group over the partials. No atomics, so the result is
  deterministic.
- **`int64` and `float64`** aren't `subgroup.Lane` types, so their reductions
  use the `group var` tree only. Slower, and correct on every backend.
- **`argmax` / `argmin`** reduce `(value, index)` pairs, with ties going to
  the lowest index, as NumPy does.
- **`softmax`** is one kernel per row: max, then sum of `exp(x - max)`, then
  divide, with the row in registers or `group var` when it fits (up to 8,192
  elements at 256 threads) and a three-pass fallback when it doesn't.

### 7.4 Matrix multiply

`tensor.matmul` has a portable kernel that's correct for every `Numeric` type
and decently fast for floats:

- a 64×64 output tile per group, 16×16 threads each computing 4×4, with
  `group var` tiles of A and B, double-buffered;
- batched over leading axes with broadcasting, as `numpy.matmul`;
- `float16`/`bfloat16` inputs accumulate in `float32`.

Tile sizes are compile-time constants inside `tensor`. Tuning them per device
needs const-generic kernels (§11.2, ask 4) or a few fixed instances.

The target is about half of the vendor library's `float32` speed on the M1
and the T4 (§10.2). Tensor cores and `simdgroup_matrix` are `linalg`'s job.

### 7.5 Random numbers

- **Philox 4×32-10**, counter-based: the value at element `i` depends only on
  `(seed, i)`. Every thread computes its own, with no state between threads.
- **The same numbers on every backend**, including the CPU fallback, for the
  same seed and shape. JAX promises this (with Threefry); PyTorch's CPU and
  CUDA generators give different streams. It makes tests and debugging across
  devices much easier.
- `tensor.rand<T>(shape, seed)` (uniform in [0, 1)), `randn` (Box–Muller),
  `randint`, `bernoulli`. A `tensor.Rng` value carries a seed and an offset
  for code that draws repeatedly.
- std's `random` stays the OS entropy source; `tensor.Rng.fromEntropy()` seeds
  from it (GPU §7.3).

### 7.6 The provider hook (how `linalg` makes `tensor` fast)

```vertex
public trait Provider: Send + Sync {
    func name(&self) -> &static string
    /// Some(result) if this provider handled it; None to fall through.
    func matmul(&self, req: &MatmulRequest) -> Option<Result<()>>
}

tensor.registerProvider(Box.new(linalg.provider()))
```

- **Narrow on purpose:** `matmul` (and batched `matmul`) first, then perhaps
  `conv` and `scaledDotProductAttention` if `nn` wants them in `tensor`.
  Each request carries the device, the dtypes, the layouts and the output
  buffer.
- **Providers are tried in registration order**, then the portable kernel.
  `TENSOR_PROVIDERS=portable` disables them, for debugging and benchmarks.
- **`linalg` registers itself** when a program calls `linalg.install()`. The
  dependency points from `linalg` to `tensor`, never back.

---

## 8. Fusion

Eager mode launches one kernel per op, and `x * 0.5 + &b` reads and writes
memory twice. Element-wise chains dominate many models' memory traffic. Three
ways to fuse, in the order they can be built:

| | How | Needs | When |
| --- | --- | --- | --- |
| A | **Explicit element-wise closures:** `tensor.map(&x, func(v) { v * 0.5 })`, `tensor.zip(&x, &b, func(v, w) { v * 0.5 + w })`; the closure is a type parameter of one generic kernel, so each call site compiles to one fused kernel | Closures (capturing `Copy` values) as kernel parameters (§11.2, ask 5) | T3 |
| B | **Expression types:** `&x * 0.5` returns a lazy `Expr<…>` that becomes a kernel when assigned, as C++ expression templates (Eigen) do | A, plus making operator results lazy, which changes error locations and types users see | after A, if A proves too explicit |
| C | **A traced graph with a JIT:** `tensor.compile(func(x) { … })` records ops, fuses them and builds kernels at run time with obsidian | `gpu/jit` (GPU §9.6), obsidian linked into the runtime | much later |

**Recommendation: A first.** It's fully static (the compiler sees the whole
kernel, so the device check and uniformity analysis apply), it costs nothing
when unused, and it covers the cases that matter most (activations, scaling,
bias, residual adds). `nn` can use it for `gelu` and friends:

```vertex
public func gelu<X: AsView<float32>>(x: &X) -> Tensor<float32> {
    tensor.map(x, func(v) {
        0.5 * v * (1.0 + (0.7978846 * (v + 0.044715 * v * v * v)).tanh())
    })
}
```

---

## 9. Files and interop

### 9.1 safetensors and `.npy` in `tensor`

GPU §8 put safetensors in `nn`. It belongs in `tensor`: the format is only
named tensors (a JSON header, then raw little-endian data), and `nn`, `llm`,
tests and users all need it. NumPy's `.npy` / `.npz` comes along for test
goldens.

```vertex
var weights = tensor.safetensors.loadBlocking("model.safetensors", &device)?   // name → AnyTensor
let wq = weights.take("layers.0.attn.q.weight")?.downcast<float16>()?         // Err if missing or not float16
tensor.safetensors.saveBlocking("out.safetensors", &[("logits", AnyTensor.from(logits))])?
```

- **One buffer per weight.** Each tensor is uploaded into its own buffer, so
  every weight is an owned `Tensor` with no lifetime tied to the file (§4.2).
- **Loading is streamed:** read a weight, upload it, reuse the host staging
  buffer, so peak host memory is the largest tensor, not the file.
- **Memory mapping** would make loading zero-copy on unified memory (map the
  file, wrap pages as a Metal buffer). std has no `mmap` yet (§11.2, ask 9),
  and copying is fine until a 10 GB model makes it matter.
- **JSON.** std has no JSON. The safetensors header is a flat object of
  `{dtype, shape, data_offsets}` entries plus an optional `__metadata__` of
  strings, so `tensor` carries a small private parser, replaced by a `json`
  package when one exists.
- **GGUF stays in `llm`.** Its point is quantized block formats (Q4_K, Q8_0),
  which aren't element types and need `llm`'s dequantizing matmul.

### 9.2 DLPack

DLPack is the C struct that PyTorch, JAX, CuPy, TensorFlow and others
exchange tensors through without copying. `tensor/dlpack` exports a
`DLManagedTensorVersioned` from a `Tensor` (which stays alive until the
consumer's deleter runs) and imports one as a `Tensor` that owns it. It makes
Vertex usable inside a Python ML pipeline: a Vertex extension module receives
a `torch.Tensor`'s memory and returns its own.

Importing needs std to wrap a foreign device pointer as a `gpu.Buffer` (a
CUDA device pointer, an `MTLBuffer`), which is an `unsafe` constructor std
doesn't have yet. It's the last phase (§13) because nothing in-tree needs it
first.

---

## 10. Testing and performance

### 10.1 Tests

- **Every op on every backend.** `vertex test` runs each op's tests on each
  available device and compares with the CPU fallback. CI with no GPU still
  runs everything on the CPU.
- **Goldens from NumPy.** A script (kept in the repo, run by hand) generates
  inputs and outputs as `.npy` files, which the tests read with `tensor`'s own
  `.npy` reader. Every op has a golden for contiguous, strided, broadcast,
  empty (a zero-size axis) and rank-0 inputs.
- **Tolerances per dtype:** exact for integers and layout ops; for floats, a
  relative tolerance scaled by the reduction length. `tensor.testing.assertClose`
  prints the worst element, its index and both values.
- **`--gpu-check`** runs the whole suite, so every kernel is race-checked.
- **Property tests** for broadcasting and layout ops: any sequence of layout
  ops followed by `contiguous()` must equal the same ops in NumPy.

### 10.2 Benchmarks and targets

`tensor/bench` runs on the M1 and the T4 and writes JSON, so changes can be
compared over time.

| Op | Measure | Target (portable kernels) |
| --- | --- | --- |
| Element-wise, contiguous, ≥ 16 MB | memory bandwidth | ≥ 80 % of the device's measured copy bandwidth |
| Reductions over the last axis | memory bandwidth | ≥ 70 % |
| `softmax`, rows of 4,096 | memory bandwidth | ≥ 60 % |
| `matmul` `float32`, 4096² | throughput | ≥ 50 % of MPS (M1) / cuBLAS (T4) |
| Small ops (1,000 elements) | ops issued per second | ≥ 100,000 with `submit` (§6.1) |

The last row is what the enqueue change is for: with `launchBlocking`, small
ops are bound by round trips to the GPU.

---

## 11. What goes where, and what std and vsc need

### 11.1 The line

| Thing | Where | Why |
| --- | --- | --- |
| `Tensor`, views, layouts, `DType`, `AnyTensor` | `tensor` | The shared vocabulary (GPU §8) |
| Element-wise, reductions, scans, layout ops, gather, comparisons | `tensor` | What a NumPy user expects |
| Portable `matmul`, `softmax`, `logSumExp` | `tensor` | Too basic to leave out; numerically delicate |
| Philox random numbers | `tensor` | Algorithms with choices; not std (GPU §7.3) |
| safetensors, `.npy`, DLPack | `tensor` | Formats of tensors, needed by everyone above |
| Tuned GEMM, tensor cores, attention, convolution | `linalg` (through the provider hook) | Changes with every hardware generation |
| Activations, layers, losses, optimizers | `nn` | Opinions that change yearly |
| Gradients | `autodiff` | Wraps tensors in its own shared node type |
| GGUF, quantized formats, KV cache | `llm` | Block formats, not element types |
| Devices, buffers, queues, launch | std `gpu` | Unchanged |

### 11.2 Asks of std and vsc

Found while designing against what's built. Each names the `tensor` phase
(§13) that needs it.

| # | Ask | Where | Why | Needed by |
| --- | --- | --- | --- | --- |
| 1 | A generic kernel instance a backend can't run (`float64` on Metal) is left out of that module and runs on the next device, with a warning (GPU §11 q. 3), instead of failing the build | vsc `device.rs` | Otherwise `Tensor<float64>` anywhere in a program breaks every Mac build | T1 |
| 2 | `k.on(&queue).submit(grid, args)`: enqueue and return, for arguments that are all device memory or values (a marker trait on `LaunchArgs`) | std `gpu` | Eager ops without waiting (§6.1) | T2 |
| 3 | `Buffer.reinterpret<U: Plain>()` with size and alignment checks; owned sub-buffers would also do | std `gpu` | The caching allocator (§6.4) | T2 |
| 4 | Const-generic kernels (`kernel func k<const TILE: uint>`), tested | vsc | Tile sizes for `matmul` and reductions | T2 |
| 5 | Function literals capturing `Copy` values as kernel parameters, inferred into a generic kernel's type | vsc device check, `LaunchArgs` | Fusion via `map` / `zip` (§8) | T3 |
| 6 | Asynchronous `upload` / `download` (copy engines on CUDA, blit on Metal) | std `rt/gpu` | Loading weights while computing | T3 |
| 7 | `group &mut [T]` sized at launch (GPU §17 gap) | vsc, std | Softmax rows and tiles sized per device | later |
| 8 | `subgroup.Lane` for `int64` and `float64` (PTX shuffles them as two 32-bit halves; Metal has no `float64`) | `core` `gpu` | Faster 64-bit reductions | later |
| 9 | Memory-mapped files | std `fs` | Zero-copy weight loading on unified memory | later |
| 10 | An `unsafe` `Buffer` constructor from a foreign device pointer | std `gpu` | DLPack import | T4 |

None of these change the language surface. Asks 1 and 2 are the ones that
decide whether `tensor` feels finished.

---

## 12. The repository

```
tensor/
  vs.mod                  module tensor; no requires (only std)
  README.md
  tensor.vs               Tensor, TensorView, TensorViewMut, AsView
  element.vs              Element, Numeric, Float, Integer, DType
  shape.vs, layout.vs     Shape, Layout, IntoAxes, slicing specs
  any.vs                  AnyTensor
  create.vs               zeros, ones, full, arange, linspace, eye, from, fromSlice
  ops/                    arith.vs, math.vs, compare.vs, reduce.vs, scan.vs,
                          layout.vs, gather.vs, matmul.vs, softmax.vs, map.vs
  kernels/                the kernel funcs, one file per family
  alloc.vs                the caching allocator
  queue.vs                per-device queues, deferred errors
  provider.vs             Provider, registerProvider
  random/                 Philox, Rng
  safetensors/, npy/, dlpack/
  testing/                assertClose, goldens
  bench/
  tests/, examples/
```

`import "tensor"` gives the types and functions; `import "tensor/safetensors"`
and friends are opt-in, so a program that never loads files doesn't build the
JSON parser.

---

## 13. Order of work

| Phase | Work | Done when |
| --- | --- | --- |
| T0. The type | `Tensor`, `Shape`, `Layout` (contiguous, plus the zero strides broadcasting needs), `Element`/`DType` for `float32`, `float16`, `bfloat16`, `int32`, `uint32`; creation; `fromSlice`, `from`, `toVec`, `item`; element-wise arithmetic and math with broadcasting; `sum`/`max` over all axes and the last axis; a naive `matmul`; `Display`/`Debug`; ops through `launchBlocking` | A two-layer MLP forward pass matches NumPy goldens on Metal, CUDA and the CPU |
| T1. Layouts | Strided layouts and views; every layout op; `slice` specs; `contiguous`; `reshape`; `take`, `concat`, `stack`, `select`, comparisons and `bool`; every reduction with `IntoAxes`; scans; `softmax`; `int64`, `float64` (needs ask 1), the remaining integers; `.npy` | The whole §3.3 table except `matmul` speed passes goldens on three backends and under `--gpu-check` |
| T2. Speed | `submit` (ask 2) and the caching allocator (ask 3); vectorized and 32-bit-index kernels; tiled portable `matmul`; the provider hook; Philox; safetensors; `AnyTensor`; `tensor/bench` | §10.2's targets on the M1 and the T4, and GPT-2 small's forward pass, written with `tensor` ops directly from safetensors, matches PyTorch's logits (`float32` to 1e-3, `float16` to 1e-2) on Metal, CUDA and the CPU |
| T3. Fusion | `map` / `zip` (ask 5); in-place `…Mut` variants; async loading (ask 6) | GPT-2's element-wise ops fuse, and its forward pass is measurably faster than T2 |
| T4. Outward | DLPack (ask 10); `float8` types when the language has them; a static-rank wrapper if users want it; `tensor.compile` once `gpu/jit` exists | A `torch.Tensor` round-trips through Vertex without a copy |

T0 is built (`vertex-language/tensor`; its tests pass on Metal and the
CPU fallback, under `--gpu-check`, and its kernels build to PTX). It needed
three vsc fixes, now in vsc: float math in kernels, associated types in the
`gpu.Plain` check (`out: &mut [Op.Out]`), and operator impls with a primitive
on the left (`2.0 * &x`). Still open from T0's row: `from(nestedArray)`,
the async `toVec` / `item` (the `…Blocking` forms are built), and running
the goldens on a CUDA GPU (the PTX builds; the T4 VM wasn't started). GPU §10's phase 6
("a small LLM runs from GGUF on Metal and CUDA") follows from T2 plus `linalg`,
`nn` and `llm`.

---

## 14. Open questions

| # | Question | Recommendation |
| --- | --- | --- |
| 1 | Ownership: owner + borrowed views (A), shared storage with run-time reuse (B), or a `class` (C)? | A (§4.2). Revisit only if `nn` code drowns in lifetimes; then add an `Arc`-backed `SharedTensor`, not a change to `Tensor` |
| 2 | Out of memory: deferred to the next sync point, or a panic? | Deferred, as other device errors are (§6.3). PyTorch raises at the op; Vertex can't from an operator without panicking, and a panic loses the chance to free memory and retry |
| 3 | Type promotion (`float16 + float32`)? | None: a type error, `cast` explicitly. Reconsider a narrow rule (scalars adopt the tensor's type, which already holds) only if real code shows the cost |
| 4 | Dynamic or static rank? | Dynamic, up to 8 (§4.3). A static-rank wrapper is additive |
| 5 | `select` instead of `where`, and `variance`/`stdDev` instead of `var`/`std`? | Yes; the keywords leave no choice. This amends GPU §3.7 |
| 6 | Should operators be lazy (fusion option B)? | Not now. Explicit `map`/`zip` first (§8); laziness changes where errors appear |
| 7 | Does `matmul` belong in `tensor` at all, or only in `linalg`? | In `tensor`, portable, with `linalg` as a provider (§7.6). A tensor type without `matmul` sends every user to a second package for the most common op |
| 8 | Cross-backend bit-exactness? | Not promised for floating-point reductions. Promised for layout ops, integer ops and random numbers |
| 9 | Does `tensor` move into std one day? | Not before its API has been stable for a year (GPU §11 q. 4); `submit`, `reinterpret` and the other asks go into std now instead |
| 10 | Max rank 8: enough? | Yes for current models. It's one constant; raising it costs layout size in every launch |

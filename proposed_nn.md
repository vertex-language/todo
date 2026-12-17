# Proposed: `nn`, neural network layers for Vertex

Written 2026-12-17. A design proposal for `vertex-language/nn`: the layers, weight
loading and KV cache that `llm` builds model architectures from, and that vision,
audio and embedding models can share.

`nn` sits between `tensor` (arrays and every GPU kernel) and `llm` (model
families, sampling, chat).

**The short version:**

- **Qwen3-0.6B runs, and matches PyTorch.** Phases N0 and N1 are written (§8).
  On an M1 it writes 26 tokens per second on Metal. Quantized weights come next.
- **`nn` contains no `kernel func`s.** Kernels live in `tensor`, as
  `proposed_llm.md` §9 recommends. `nn` is structs, shapes, loading and caches.
- **One `Linear`, not `Linear` and `QLinear`.** A weight keeps the encoding its
  file has, so one model definition runs BF16 safetensors and Q4_K_M GGUF (§4.2).
- **Launch cost decides decode speed.** Waiting for each launch held the 0.6B model
  to 1.7 tokens/s. `tensor` no longer waits, and what's left is the cost of one
  command buffer per launch (§2.2).

Statements marked *measured* were run on 2026-12-17 on an Apple M1 with vertex
0.2.0. Nothing here was run on CUDA or HIP.

`proposed_tensor.md` and `proposed_vertex_gpu.md` (the "GPU proposal") are cited
below. They are no longer in this folder's working tree; read them from git with
`git show f00eacd:proposed_tensor.md`.

---

## 1. Where Vertex stands today

| Dependency | Status | What `nn` uses |
| --- | --- | --- |
| `safetensors` | **Done** | `Checkpoint` (single, sharded or directory), `TensorView` (`dtype`, `shape`, `data`) |
| `gguf` | **Done** | `Checkpoint` (single or split), `TensorView` (`ggmlType`, row-major `shape()`, `data`), `Header.archU32`/`archF32` |
| `regex`, `tokenizer`, `jinja`, `hf` | **Done** | Nothing. `llm` uses them directly |
| `std/fs.Mmap` | **Done** | Through the two `Checkpoint` types |
| `std/gpu` | **Done**: Metal, CUDA, HIP, CPU fallback | `Device`, `limits()`, `supports()` |
| **`tensor`** | **Phase T0, plus rows 1–4 of §3 and dense 6–8** | See below |

`tensor` today has contiguous tensors of five element types, broadcasting
arithmetic, math, reductions over one axis or all, and a `matmul` that runs one
thread per output element. It also has `cast`, `take`,
`writeAt`, fallible allocation, buffer access, ops defined in other packages, and
the kernels a dense transformer needs: `linear`, `rmsNorm`, `rope` and `sdpa`. Its 33
tests pass on Metal, on the CPU fallback and under `--gpu-check` (*measured*). It
does not have:

- views, `transpose`, `slice` or `concat`;
- `softmax`, or a tiled `sdpa` for long prompts;
- quantized tensors.

---

## 2. What the GPU layer means for `nn`

### 2.1 What already works

| Need | Result |
| --- | --- |
| Quantized blocks as kernel input | A `@derive(Copy, Clone)` struct of a `float16` scale and `[uint8; 16]` is `gpu.Plain`. A Q4_0 matrix–vector kernel over `&[BlockQ40]` matched the host exactly on Metal, on the CPU fallback and under `--gpu-check` (*measured*) |
| Const-generic kernels | `kernel func addN<const K: uint>` runs on Metal (*measured*). `proposed_tensor.md` §11.2 listed them as untested |
| `bfloat16` kernels | Run on Metal (*measured*). See §2.4 for the others |
| Ops defined outside `tensor` | `tensor.unary` is now public, and a `SiluOp` type in another package compiles into one fused kernel (*measured*). Activations don't need closures as kernel arguments (`proposed_tensor.md` ask 5) |
| Fast matrix multiply | `tests/gpu/gemm.vs` has tensor-core and `simdgroup_matrix` paths 3.8–7.6× faster than portable code (GPU proposal §19), not yet used by `tensor` |

### 2.2 Launch cost is the first bottleneck

*Measured* on the M1 with a trivial 4,096-element kernel:

| How it's launched | Cost per launch |
| --- | --- |
| `launchBlocking` (what `tensor` did at first) | 220–250 µs |
| 500 `launch` futures, all submitted, then waited for (`tensor` now, at most 64 at a time) | 55 µs, of which 51 µs is host time |

A Qwen3-style layer takes 19 launches when every step is already fused: norms 2,
linears 7, QK-norms 2, RoPE 2, cache appends 2, attention 1, SwiGLU 1, residual
adds 2. Launch overhead per token is then:

| Model | Launches | Blocking | Submitted |
| --- | --- | --- | --- |
| 28 layers (Qwen3-0.6B) | 535 | 118–134 ms | 27 ms |
| 36 layers (Qwen3-8B) | 687 | 151–172 ms | 35 ms |

For comparison, an 8B model in Q4_K_M (about 4.9 GB) needs about 72 ms per token
just to read its weights at the M1's 68 GB/s.

- **With blocking launches, overhead is about twice the 8B model's compute**, and far
  more than the 0.6B model's.
- **With `submit`, an 8B model is fine**, because 35 ms of host work overlaps 72 ms
  of GPU work. **A 0.6B model isn't**: launching would cap it near 35 tokens/s.
- **The remaining 51 µs is mostly fixable.** `rt/gpu/metal.vs` creates a command
  buffer, an encoder and a new 20-byte error buffer for every launch. Encoding
  many dispatches into one command buffer, with pooled error records, is a std
  change that no package can make for itself.

Fusing matters for the same reason. `RmsNorm` written with today's `tensor`
operators is 6 launches instead of 1.

### 2.3 Memory

- **Uploads copy.** `device.upload` copies into a new buffer on every backend, and
  std can't wrap mapped pages as a GPU buffer. `mmap` avoids a second
  heap copy, and mapped pages are clean, so the OS can drop them under pressure. The
  upload costs load time more than memory, and isn't a blocker.
- **Group memory is 32 KB on the M1** (48 KB is the runtime's CUDA default, 64 KB on
  the CPU fallback). Attention tiles must fit 32 KB.
- **Running out of memory panics.** `tensor` panics on a failed allocation or
  upload. A model that doesn't fit must be an `Err` (`llm` promises
  `ErrorKind.OutOfMemory`), so loading needs a fallible path (§3, row 2).

### 2.4 Backend differences to design for

| | Metal | CUDA | HIP | CPU |
| --- | --- | --- | --- | --- |
| Subgroup size | 32 | 32 | 32 (RDNA), 64 (MI300) | 32 |
| Reports `Feature.Bfloat16` | yes | Ampere and newer; not the T4 | **no** | yes |
| Matrix instructions in std | `gpu/metal` | `gpu/cuda` | none | none |

- Kernels must ask `gpu.subgroupSize()` and `gpu.subgroups()`, never assume 32.
- The HIP runtime reports no `bfloat16` support, so BF16 weights may need widening to
  `float32` by hand there. Large-memory MI300 cards are where BF16 models are most
  useful, so test this early.

---

## 3. What `nn` needs from `tensor` and std

This is the shortest list that runs a transformer. `nn` and `llm` 0.1 don't need
`int64`, `argsort`, scans or general strided views. The trick is the memory
layout: with activations as `[batch, seq, heads, headDim]`, splitting heads is a
free `reshape`, so attention needs no `transpose` (§4.4).

| # | Ask | Where | For |
| --- | --- | --- | --- |
| 1 | **Written.** Public `unary` and `binary` | `tensor` | Activations defined in `nn` |
| 2 | **Written.** `Tensor.fromBuffer(buffer, shape)`, `tensor.buffer()`, and fallible `tryUpload`/`tryZeros` | `tensor` | Loading, caches, out-of-memory as `Err` (on the CPU fallback it still ends the program) |
| 3 | **Written.** `cast<U>()`, `take(&ids)` over rows | `tensor` T1 | Loading, `Embedding` |
| 4 | **Written.** `writeAt(&mut self, axis, start, &src)`: copy into part of a tensor | `tensor` T1 | `KvCache` |
| 5 | `QTensor`: ggml blocks plus a row-major shape. Q8_0, Q4_0, Q4_K, Q6_K first (Q4_K_M files mix Q4_K and Q6_K), then Q5_K | `tensor` T3 | GGUF weights |
| 6 | **Dense version written**: a group per pair of outputs for one token, and 32 by 64 tiles with Metal's matrix instructions for prompts. CUDA and AMD have no tiles yet. `linear(x, &weight)` = `x @ Wᵀ`, with `W` stored `[out, in]`, dense or quantized; a matrix–vector path for one token and a tiled path for prefill | `tensor` T2, T3 | Every `Linear` |
| 7 | **`rmsNorm` and `rope` written.** `layerNorm` still takes several launches | `tensor` T3 | 1 launch instead of 6 or more |
| 8 | **Written.** `sdpa(q, k, v, opts)`: softmax inside, grouped heads, mask computed rather than stored | `tensor` T3 | `Attention` |
| 9 | **Written.** Ops that enqueue and return, with device errors reported at the next read | `tensor` T2, on std's `launch` futures | Decode speed (§2.2) |
| 10 | Many dispatches per command buffer, pooled error records | std `rt/gpu` | Small models |
| 11 | A buffer over mapped memory (`newBufferWithBytesNoCopy`) | std `gpu` | Load time on Apple Silicon; later |

Rows 1–8 are needed for correct output, rows 9–10 for speed, and row 11 can wait.

---

## 4. Design

### 4.1 Modules are plain structs

```vertex
/// A layer with one input and one output.
public trait Module<T: Float> {
    func forward(&self, x: &Tensor<T>) -> Tensor<T>
}
```

- **No registration, no base class.** A model is a struct whose fields are layers;
  `load` builds it and `forward` runs it.
- **Attention isn't a `Module`.** It takes a cache and positions, so it has its own
  `forward`. Forcing one signature on everything leads to untyped arguments.
- **`forward` returns a `Tensor`, not a `Result`.** Shape mistakes are bugs and
  panic, as in `tensor`. Device errors surface when a value is read (§3, row 9).
- **`Parameters`**, a second small trait, visits each weight by name, for counting
  parameters, reporting memory and, later, saving and training. Written by hand at
  first; `@derive(Parameters)` can follow, since 0.2 has procedural derives.

### 4.2 Three separate type choices

| Choice | Set by | Options |
| --- | --- | --- |
| **Weight encoding** | The file | `F32`, `F16`, `BF16`, or a ggml block format |
| **Compute type `T`** | The caller, at compile time | `float32`, `float16`, `bfloat16` |
| **Cache type** | `CacheOptions`, from `llm`'s `withKvDType` | `float16` (default), `bfloat16`, `float32` |

```vertex
/// A weight, in the encoding its file has.
public enum Weight {
    F32(Tensor<float32>)
    F16(Tensor<float16>)
    BF16(Tensor<bfloat16>)
    Quantized(QTensor)
}

public struct Linear<T: Float> {
    weight: Weight            // [out, in], as Hugging Face stores it
    bias: Option<Tensor<T>>
}
```

There is no separate `QLinear`. With two types, each architecture in `llm/arch/`
would need two versions, or a trait object per layer. One GGUF file also mixes
encodings: Q4_K_M uses Q6_K for some layers and F32 for norms.

**`llm` 0.1 should compute in `float32` only.** For one token, activations are tiny
beside the weights, so half precision saves little memory traffic. It also avoids
`float16` overflow, a known problem with Gemma, and the `bfloat16` gaps in §2.4.
Layers stay generic over `T`, so vision models and training can choose otherwise.

### 4.3 `WeightLoader`

```vertex
public trait WeightSource {
    func contains(&self, name: &string) -> bool
    func get<a>(&a self, name: &string) -> Result<RawWeight<a>>   // encoding, shape, bytes
}
```

`nn` implements it for `safetensors.Checkpoint` and `gguf.Checkpoint`. Both
implementations compile against the real packages, and the safetensors one was run
(*measured*). `WeightLoader` is a cursor holding a source, a device and a dotted
prefix:

```vertex
let load = WeightLoader.new(&ckpt, &device)
let layer = load.scope("model.layers").at(0)                 // "model.layers.0"
let norm = RmsNorm.load(&layer.scope("input_layernorm"), 4096, 1e-6)?
```

| Method | Purpose |
| --- | --- |
| `scope(name)`, `at(i)` | Descend by name or layer index |
| `has(name)` | Optional weights: biases, an untied `lm_head` |
| `weight(name, shape)` | A `Weight`, encoding kept |
| `dense<T>(name, shape)` | A `Tensor<T>`, converted (norms, biases) |
| `weightRows(name, range, shape)` | Part of a fused weight, such as Phi's `qkv_proj`. Rows are whole blocks, so this works on quantized weights too |
| `withNames(map)` | Translate names for GGUF |
| `unused()` | Names never read; `llm` treats leftovers as a wrong architecture |

**Every load checks the shape**, and an error names the full weight, what was
expected and what was found. A missing weight reports, for example,
`MissingWeight("model.layers.1.norm.weight")`.

**GGUF differs from safetensors in more than names:**

| Difference | Handled by |
| --- | --- |
| Names: `blk.0.attn_q.weight`, not `model.layers.0.self_attn.q_proj.weight` | `NameMap`; each family's table lives in its package, such as `llm/arch/gemma/names.vs` |
| Dimensions stored innermost first | `gguf`'s `shape()`, already row-major |
| `llama` files have Q and K rows permuted for a different RoPE pairing | `RopePairing.Interleaved` instead of `.Halves` (§4.5) |
| Gemma norm weights are stored with 1 already added | `llm`'s Gemma loader adds 1 only for safetensors |

The last two come from llama.cpp's converter and fail silently: the model loads,
then writes nonsense. Each needs a test that loads one model from both formats and
compares logits. Neither has been checked against a real file yet.

### 4.4 Attention and the KV cache

```vertex
let config = AttentionConfig.new(hidden, heads)
    .withKvHeads(8)             // fewer than `heads`: grouped; 1: multi-query
    .withHeadDim(128)           // not always hidden / heads (Qwen3, Gemma)
    .withQkNorm(1e-6)           // Qwen3, Gemma 3
    .withScale(s)               // Gemma's 1 / sqrt(query_pre_attn_scalar)
    .withLogitCap(50.0)         // Gemma 2 only
    .withMask(Mask.Causal)      // or None, or SlidingWindow(n)
```

Biases are loaded when the checkpoint has them. `Attention.new` takes the parts
separately, for files that fuse Q, K and V.

1. Project to Q, K and V: `[batch, seq, heads * headDim]`.
2. `reshape` to `[batch, seq, heads, headDim]`, which is free.
3. Apply QK-norm if set, then RoPE.
4. Append K and V to the cache.
5. Run `sdpa` over the cached K and V, then the output projection.

The mask is a rule evaluated in the kernel, never a `[seq, seq]` tensor, which at
32K context would hold a billion entries.

**`KvCache`** holds one `[batch, capacity, kvHeads, headDim]` pair per layer.

| Method | Behaviour |
| --- | --- |
| `KvCache.new(&opts, &device)?` | Returns `Err` if it doesn't fit |
| `reserve(n)?` | Grows before a step: the only part of a step that can fail |
| `append(layer, &k, &v)` | Writes in place, converting to the cache's type in the same launch |
| `len()`, `capacity()`, `nbytes()` | For context limits and `ollm ps` |
| `truncate(n)` | Keeps a shared prefix: how `Chat` reuses earlier turns |
| `clear()` | Keeps the memory |

- **It grows in steps.** A full cache is as large as the model: Qwen3-8B at 32K
  context in `float16` is 2 × 36 layers × 8 heads × 128 × 32,768 × 2 bytes = 4.8 GB,
  next to 4.9 GB of weights. Start at 4,096 tokens and double up to the limit.
- **Sliding-window layers keep everything for now**, and mask what's outside the
  window. Results are right, but long Gemma contexts take more memory than they
  need. A ring would fix that; `truncate` then fails once the window has wrapped.
- **Paged caches come later**, with `llm` 0.2's continuous batching.

### 4.5 Rotary embeddings

`RotaryEmbedding.at(start, len)` works out each angle's cosine and sine on the host
in `float64`, once per step, and every layer shares the result. Far positions stay
accurate on every device, scaling variants differ only in their frequencies, and
`tensor.rope` stays a single kernel.

`RopePairing` says which values turn together: `Halves` (`i` and `i + dim/2`, as
Hugging Face stores them) or `Interleaved` (`2i` and `2i + 1`, as GGUF's `llama` files
do).

| `RopeScaling` | Used by |
| --- | --- |
| `None`, `Linear(factor)` | Qwen3, Mistral; Gemma 3 global layers |
| `Llama3 { factor, low, high, originalContext }` | Llama 3.1 and 3.2 |
| `LongRope { short, long, … }` | Phi; not written yet |
| `Yarn { … }`, `Ntk { … }` | Long-context variants; after 0.1 |

Gemma 3 uses a different base frequency for local and global layers, so a model
holds two `RotaryEmbedding`s.

### 4.6 The other layers

| Layer | Notes |
| --- | --- |
| `Embedding<T>` | `forward(ids: &Tensor<uint32>)`, and `asLinear(x)` for models whose output layer shares the embedding. Sharing through a method avoids an `Arc` around the weight. GGUF embeddings are quantized, so `take` has to decode rows |
| `RmsNorm<T>`, `LayerNorm<T>` | Accumulate in `float32` |
| `silu`, `gelu`, `geluTanh`, `relu` | Types implementing `tensor.UnaryOp`. Gemma uses `geluTanh`. Exact `gelu` needs `erf`, which std doesn't have, so `nn` carries an approximation |
| `swiglu`, `geglu` | Two-input types implementing `tensor.BinaryOp`: gate and product in one launch |
| `GatedMlp<T>` | `down(activation(gate(x)) * up(x))`, shared by every model in `proposed_llm.md` §3.4 |

### 4.7 Errors

`nn.Error` has `MissingWeight`, `ShapeMismatch { name, expected, found }`,
`UnsupportedEncoding { name, encoding }`, `OutOfMemory { needed, available }`,
`Source` (from `safetensors` or `gguf`) and `Tensor`.

---

## 5. By example: a Qwen3 block

What `llm/arch/qwen/qwen3.vs` would look like. The same code runs safetensors and GGUF.

```vertex
struct Block<T: Float> {
    attnNorm: RmsNorm<T>
    attn: Attention<T>
    mlpNorm: RmsNorm<T>
    mlp: GatedMlp<T>
}

implement<T: Float> Block<T> {
    func load(w: &WeightLoader, c: &Config) -> nn.Result<Block<T>> {
        Ok(Block {
            attnNorm: RmsNorm.load(&w.scope("input_layernorm"), c.hidden, c.normEps)?,
            attn: Attention.load(&w.scope("self_attn"), &c.attention())?,
            mlpNorm: RmsNorm.load(&w.scope("post_attention_layernorm"), c.hidden, c.normEps)?,
            mlp: GatedMlp.load(&w.scope("mlp"), c.hidden, c.intermediate, Activation.Silu)?,
        })
    }

    func forward(&self, x: &Tensor<T>, rope: &RotaryEmbedding, cache: &mut KvCache, layer: uint) -> Tensor<T> {
        let h = x + &self.attn.forward(&self.attnNorm.forward(x), rope, cache, layer)
        &h + &self.mlp.forward(&self.mlpNorm.forward(&h))
    }
}
```

`nn/examples/tiny_transformer` is a whole model of this shape. Its logits match
PyTorch on Metal and the CPU (*measured*). The code there passes a `Rotation` from
`rope.at(...)` to each layer instead of the `RotaryEmbedding` itself.

---

## 6. Repository

```text
nn/
├── LICENSE, README.md, .gitattributes
├── vs.mod                  deps: tensor, safetensors (optional), gguf (optional)
├── nn.vs                   Module; Parameters later
├── weight.vs               Weight, Encoding, RawWeight
├── loader.vs               WeightSource, WeightLoader
├── names.vs                NameMap
├── source_safetensors.vs   feature "loadSafetensors" (default)
├── source_gguf.vs          feature "loadGguf" (default)
├── linear.vs, embedding.vs, norm.vs, activation.vs, mlp.vs
├── rope.vs, attention.vs, cache.vs
├── error.vs
├── etc/gen_goldens.py      PyTorch reference values; run by hand, output committed
├── examples/               mlp, tiny_transformer
└── tests/
```

`nn` doesn't depend on `hf`, `tokenizer` or `jinja`: it never sees text or the network.

**Left out for now:** optimizers, losses and initialization, which the GPU proposal
(§8) also gives to `nn`. They wait for an `autodiff` package. Convolution waits for
the first vision model.

---

## 7. Tests

- **Goldens from PyTorch** for each layer, with tiny shapes: every RoPE variant,
  grouped heads, both masks, QK-norm, tied embeddings.
- **The cache matches recomputing.** Running *n* tokens at once must equal running
  them one at a time through `KvCache`, including after `truncate` and after a
  window wraps. This one test catches most position and mask bugs.
- **Both formats agree.** The same weights as safetensors and as F32 GGUF must give
  equal logits; quantized ones must fall within a tolerance per format.
- **Every backend**: Metal, CUDA, HIP and `VERTEX_GPU=cpu`, plus one MI300 run for
  64-lane subgroups.
- **`--gpu-check`** in a separate job with small shapes. It took a trivial launch
  from 0.09 ms to 6.9 ms (*measured*).
- **Loader errors**: missing, misshapen and unsupported weights.

---

## 8. Order of work

| Phase | `nn` | Needs (§3) | Done when |
| --- | --- | --- | --- |
| **N0: loading** (written) | `WeightSource`, `WeightLoader`, `Weight` (dense), `RmsNorm`, `LayerNorm`, activations, `Linear` through a slow path | 1–3 | An MLP loaded from safetensors matches PyTorch on Metal and the CPU. *Done, against PyTorch 2.8.0* |
| **N1: a transformer** (written) | `Embedding`, `RotaryEmbedding`, `Attention`, `KvCache`, `GatedMlp` | 4, 6–8 (dense) | Qwen3-0.6B from BF16 safetensors matches PyTorch's logits, and cached equals uncached. *Done, through `llm`: the furthest of the scores compared was 3e-5 from PyTorch's, and 24 greedy tokens were the same* |
| **N2: quantized** | `Weight.Quantized`, GGUF names | 5, 6–7 (quantized) | Qwen3-0.6B from Q8_0 and Q4_K_M GGUF gives sensible text and logits within tolerance |
| **N3: speed** | Fewer launches per layer, benchmarks | 9, 10 | Launch overhead is under 20% of decode time for an 8B model on the M1 |

`llm` can write its first architecture after N1, without waiting for N2 or N3.

**Speed today** (*measured* on battery, with the real Qwen3-0.6B in BF16 through `llm`,
on an M1's Metal). Each row adds to the one before:

| `tensor` change | Writing, tokens/s | Reading 256 tokens, tokens/s |
| --- | --- | --- |
| At first | 1.7 | 6.5 (15 tokens) |
| Launches that don't wait | 10.5 | 40 |
| `linear` and `rmsNorm` shared by a group; `linear` in tiles for 4 rows or more | 21 | 110 |
| Layouts passed by reference, result memory reused, `sdpa` shared by a group | 26 | 351 |
| `sdpa` without arrays, 32-bit arithmetic in `rope` | 26 | 420–437 |

The CPU fallback writes 4.5–5.9 and hasn't changed. The scores are at most 7e-5 from
PyTorch's, and 24 greedy tokens are still the same.

An earlier version of this section said that waiting for launches wasn't the main cost.
It was: an empty launch takes 0.2 ms, but removing the waits alone made writing 6 times
faster.

The kernel shapes, and sending work without waiting, follow llama.cpp's Metal backend.
What it does that `tensor` doesn't yet, with the most to gain first:

- **Many dispatches per command buffer** (row 10). 535 launches of a trivial kernel still
  take 20 ms when sent together, about half of the 38 ms a token takes. This needs std.
- **Tiled `sdpa`.** It takes 7.4 of the roughly 21 ms per layer for 256 tokens, and grows
  with the number of keys, so long prompts will need it.
- **Half-precision tiles.** 25% faster, but they round `x`.

---

## 9. Open questions

| # | Question | Recommendation |
| --- | --- | --- |
| 1 | Do fused kernels (`sdpa`, `rope`, `rmsNorm`) go in `tensor`, or in `linalg` as `proposed_tensor.md` §11.1 says? | `tensor`, as `proposed_llm.md` §9 recommends. A `linalg` provider can speed them up later |
| 2 | Should layers be generic over `T`, or `float32` only? | Generic, with `llm` 0.1 using only `float32`. It costs nothing until a second type is used |
| 3 | Are `safetensors` and `gguf` required dependencies? | Optional, and on by default |

---

## 10. Issues outside `nn`

- **vsc doesn't enforce private fields across modules** (*measured*). One module can
  read another's private struct field, plain or generic, with no error, though
  `usage.md` says such fields are visible to "this package only". Private functions
  are rejected correctly. `nn` mustn't read `x.buffer` just because it compiles.
- **x86-64 Linux programs built at `-O2` crashed in `Buffer.downloadBlocking`**, by
  the last committed `TODO.md` (`git show f00eacd:TODO.md`). No later commit clearly
  fixes it, and it wasn't retested. If it's still there, `--release` inference on
  CUDA and AMD fails at the first value read.

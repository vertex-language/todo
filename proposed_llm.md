# Proposed: `llm`, a native LLM inference package for Vertex

Written 2026-12-16, revised 2026-12-17. A design proposal for the Vertex `llm`
package: what has to exist before it can be built, how its high-level and engine
APIs should look, how it handles model families and quantized weights, and how a
curated index resolves short names like `gemma:1b` through `hf`.

`llm` sits between `nn`/`tensor` (GPU arrays and neural layers) and `ollm`
(`proposed_ollm.md`, the inference CLI and OpenAI/Anthropic server). Any Vertex
program that wants local text generation, chat, tool calling, structured output,
or embeddings imports `llm` directly; `ollm` is a thin CLI and HTTP server on
top of it.

---

## 1. Where Vertex stands today

| Layer | Status | Notes |
| --- | --- | --- |
| **GPU compiler and runtime (`std/gpu`)** | **Done** | Metal on macOS, CUDA and HIP on Linux, CPU fallback everywhere (`VERTEX_GPU=cpu`) |
| **Memory-mapped files (`std/fs.Mmap`)** | **Done** | Read-only, on macOS, Linux and Windows |
| **`safetensors`, `gguf`** | **Done** | Zero-copy readers, sharded and split checkpoints, writers |
| **`regex`, `tokenizer`, `jinja`** | **Done** | BPE, Unigram and WordPiece from `tokenizer.json` or GGUF, streaming detokenization, `chat_template` rendering |
| **`hf`, `http`, `json`, `serial`** | **Done** | Resumable, verified downloads into the shared `$HF_HUB_CACHE` |
| **`tensor`** | **Phase T0, plus loading** | Contiguous tensors, broadcasting arithmetic, reductions, a basic `matmul`; also `cast`, `take`, `writeAt`, fallible allocation, `linear`, `rmsNorm`, `rope` and `sdpa`. Ops don't wait for the GPU |
| **`nn`** | **Phases N0 and N1 written** (`proposed_nn.md`) | Loading, layers, attention and the KV cache, checked on a small model. Quantized weights wait on `tensor` |
| **`llm`** | **First version written** | Runs Qwen3-0.6B from `BF16` GGUF, matching PyTorch: pinned names, `hf` downloads, chat templates, sampling, streaming, cache reuse. What differs from this design is in §6.1 |
| **`ollm`** | **Proposed** (`proposed_ollm.md`) | Waits on `llm` |

Text comes out, at 26 tokens per second on an M1 (`proposed_nn.md` §8). What's
missing is size: `tensor`'s quantized kernels, and more model families.

---

## 2. What must come before `llm`

```text
std/fs (mmap)  +  std/gpu (Metal, CUDA, HIP, CPU)      done
  │
  ├── regex, jinja, safetensors, gguf                  done
  ├── tokenizer        on regex, gguf                  done
  │
  └── tensor           T0, attention and async launches done; quantized kernels to do
        │
        └── nn         layers, weight loading, KV cache (proposed_nn.md)
              │
              └── llm  model families, index, sampling, chat, streaming
                    │
                    └── ollm   CLI + OpenAI/Anthropic HTTP server
```

### What's left

| # | Package | What `llm` needs from it | Why it isn't inside `llm` |
| --- | --- | --- | --- |
| 1 | **`tensor`** | The kernels and changes in `proposed_nn.md` §3: embedding lookup, quantized and dense `linear`, fused `rmsNorm` and `rope`, `sdpa`, in-place writes, and ops that don't wait for the GPU | Every GPU `kernel func` stays in one place, where Metal, CUDA, HIP and CPU tests already run together |
| 2 | **`std/gpu`** | Many dispatches per command buffer | A token takes 500–700 launches, and each still costs about 40 µs on an M1 (`proposed_nn.md` §2.2) |
| 3 | **`nn`** | `WeightLoader`, `Linear` (dense or quantized), `Embedding`, `RmsNorm`, `RotaryEmbedding`, `Attention`, `GatedMlp`, `KvCache` | Vision, audio and embedding models share them |
| 4 | **`grammar`** *(for `llm` 0.2)* | JSON Schema or GBNF → token masks, and `@derive(JsonSchema)`, for `generateObject<T>` and `ollm run --schema` | Compiling a grammar has nothing to do with the inference loop |

`llm` 0.1 doesn't need general strided views, `int64`, `argsort` or scans from
`tensor`. Attention needs no transposes with the layout `nn` uses, and sampling
runs on the host.

### What stays inside `llm`

- **Sampling** (`temperature`, `topP`, `topK`, `minP`, `repeatPenalty`,
  `presencePenalty`, `seed`), in `llm/sample.vs`. It reads the last token's logits
  back and samples on the host: about 600 KB for a 150,000-word vocabulary.
- **Model architectures**, with their settings and GGUF name tables, in a package per
  family under `llm/arch/` (§8).
- **The curated model index**, compiled into `llm/registry.vs`. There is no
  registry server.

---

## 3. Curated model families and short names (`gemma:1b`)

### 3.1 Model families only (no finetune catalog)

Hubs hold tens of thousands of near-duplicate finetunes, and curating them never
ends. `llm` ships a **small index of official upstream model families only**:

- Only canonical instruct, reasoning, and embedding releases from primary labs
  (Google **Gemma**, Alibaba **Qwen**, Meta **Llama**, **Mistral**, Microsoft
  **Phi**, **DeepSeek**, OpenAI **gpt-oss**).
- Every entry hardcodes its **official Hugging Face repository ID** (and, when
  available, an official or vetted GGUF repository + filename table) and fetches
  automatically via `hf` into the shared `$HF_HUB_CACHE`.
- **Few architectures:** about 6 transformer variants cover most flagship open
  models (§3.4).
- **Finetunes and private models still work:** pass `hf://org/repo` or a local path
  (`./model.gguf`, `./model-dir/`).

### 3.2 Naming pattern: container-style tags with floating family aliases

Local LLM tools have converged on a `family:tag` grammar modeled on container tags:

```text
<family>[:<tag>][@<quant>]
```

A tag is usually a size (`8b`), or a named variant and a size (`r1-8b`).

| Short name | Resolves to | Why |
| --- | --- | --- |
| `gemma:1b` | Latest Gemma generation, 1B instruct (`gemma3:1b` → `google/gemma-3-1b-it` / GGUF) | Floating family alias: tracks the latest generation without memorizing version numbers |
| `gemma` | Default size of latest Gemma (`gemma3:4b`) | Shortest name. Gemma is gated, so the first download needs a token (§9, question 6) |
| `gemma3:1b` | Pinned generation (`google/gemma-3-1b-it`) | Reproducible: scripts won't jump silently when Gemma 4 releases |
| `gemma:1b@q4` | `gemma3:1b`, 4-bit GGUF | Explicit 4-bit quantization |
| `gemma:1b@bf16` | `gemma3:1b`, canonical BF16 `.safetensors` | Full-precision weights from the official repo |
| `qwen:8b` | Latest Qwen generation, 8B (`qwen3:8b` → `Qwen/Qwen3-8B`) | Floating family alias |
| `qwen3:0.6b` | `Qwen/Qwen3-0.6B` | Tiny model ideal for CI, smoke tests, and laptops |
| `llama:8b` | Latest Llama 8B (`llama3.1:8b` → `meta-llama/Llama-3.1-8B-Instruct`) | Gated repo — `hf` returns a clear license/token error |
| `deepseek:r1-8b` | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | Named variant within a family; runs on the Llama architecture |
| `hf://org/my-finetune` | Any Hugging Face repo (via `hf.Uri`) | Escape hatch for finetunes and private repos |
| `./weights/model.gguf` | Local GGUF file or safetensors directory | Offline / custom weights, zero network |

### 3.3 Resolution rules

1. **Local path or `hf://` URI wins first:**
   - Starts with `./`, `../`, `/`, `~`, or ends with `.gguf` → local file or directory.
   - Starts with `hf://` or `hf:` → `hf.Uri.parse` → fetch from the Hub, detecting the architecture from `config.json` (`architectures[0]`) or GGUF `general.architecture`. If a GGUF repo contains multiple `.gguf` files and no filename is in the URI, pick the file matching `LoadOptions.quant` (default `Q4_K_M`) via `repo.listFiles()`.
   - In an `hf://` URI, `@` is a **revision** (`hf://org/repo@main`), as `hf.Uri` defines it, not a quantization. Choose the quantization with `LoadOptions` or a file path in the URI.
2. **Curated family index:**
   - Split optional `@quant` suffix (default `Quant.Auto`).
   - Split `family:tag` (with no tag, use the family's default).
   - Resolve floating family alias (`gemma` → `gemma3`, `qwen` → `qwen3`, `phi` → `phi4`, `mistral` → `mistral3`, `llama` → `llama3.1`/`llama3.2`).
   - Look up `(generation, tag)` in the compiled-in table.
3. **Quantization selection:**
   - Explicit `@bf16` / `@fp16` / `.withQuant(Quant.BF16)` → fetch `.safetensors` (+ `config.json`, `tokenizer.json`, `tokenizer_config.json`) from `safetensorsRepo`.
   - Explicit `@q4` / `@q4_k_m` / `@q8` / `.withQuant(Quant.Q4KM)` → fetch the matching `.gguf` file from `ggufRepo`.
   - `Quant.Auto` *(default)* → prefer the entry's default 4-bit GGUF (`Q4_K_M`, or `Q4_0` for QAT releases) when listed so models fit 8–24 GB consumer GPUs and read about a third of the bytes per token, falling back to `safetensorsRepo` if no GGUF is listed. `Quant.PreferFull` picks unquantized `BF16`/`FP16` when it fits `device.memory()`.
4. **Compiled-in index entry (`llm/registry.vs`):**

```vertex
public struct QuantFile {
    public quant: Quant
    public filename: &static string
}

public struct ModelSpec {
    public name: &static string              // "qwen3:8b"
    public family: &static string            // "qwen"
    public arch: Architecture                // Architecture.Qwen3
    public safetensorsRepo: &static string   // "Qwen/Qwen3-8B"
    public ggufRepo: Option<&static string>  // Some("Qwen/Qwen3-8B-GGUF")
    public ggufFiles: &static [QuantFile]    // Q4KM → "Qwen3-8B-Q4_K_M.gguf", ...
    public revision: &static string          // "main" or a pinned commit SHA
    public defaultContext: uint32            // 32768
    public gated: bool                       // true for Gemma/Llama, false for Qwen/Phi
}
```

`hf` handles downloading and caching. `llm.Registry.list()` exposes every built-in
family and tag for discovery and for `ollm`.

The repository names, default sizes and "latest" generations above are examples.
Check each one against the Hub before 0.1 ships.

### 3.4 Target architectures

| Architecture | Models covered | Details | Release |
| --- | --- | --- | --- |
| **Llama** | Llama 3, 3.1 and 3.2, Mistral v1–v3, SmolLM, DeepSeek-R1-Distill-Llama | RMSNorm, GQA, SwiGLU, Llama 3 RoPE scaling, optional sliding window | 0.1 |
| **Qwen2, Qwen3** | Qwen2.5, Qwen3 (dense), Qwen3-Embedding, DeepSeek-R1-Distill-Qwen | QKV biases (Qwen2), QK-norm (Qwen3), `<think>` reasoning | 0.1 |
| **Gemma 2, Gemma 3** | Gemma 2; Gemma 3 1B, 4B, 12B and 27B (text) | GeGLU, norms before and after each block, alternating sliding-window and global attention. Gemma 2 caps attention and final logits; Gemma 3 drops that and adds QK-norm | 0.1 |
| **Phi3, Phi4** | Phi-3.5, Phi-4, Phi-4-mini | Fused QKV and gate-up projections, LongRoPE | 0.1 |
| **Mixture of experts** | Qwen3-30B-A3B, gpt-oss | Expert routing; gpt-oss also needs MXFP4 weights | 0.2 |
| **DeepSeek V2, V3** | DeepSeek-V3, DeepSeek-R1 | Multi-head latent attention, fine-grained experts | 0.2 |

---

## 4. Converging modern API conventions

Inference SDKs and engines (Vercel AI SDK, OpenAI Responses, Anthropic SDK,
MLX-LM, Ollama, llama.cpp, vLLM, Swift FoundationModels) have converged on these
conventions:

1. **One-line model open with auto-fetch:** `llm.open("gemma:1b").await?`
   downloads once into `$HF_HUB_CACHE`, uploads weights to `gpu.Device.default()`,
   and loads the tokenizer + chat template automatically.
2. **Role-based message constructors:** `Message.system(...)`,
   `Message.user(...)`, `Message.assistant(...)`, `Message.tool(...)`.
3. **Typed streaming events, not bare strings:** Modern reasoning and tool-using
   models emit distinct streams (`Event.Thinking`, `Event.Text`,
   `Event.ToolCall`, `Event.Done`). Separating thinking tokens at the event
   level means callers never regex-parse `<think>` tags by hand.
4. **Two abstraction levels:**
   - **High-level (`Model`, `Chat`):** `generate`/`generateWith`,
     `generateStream`/`generateStreamWith`, `chat`/`chatWith`, `newChat()`
     (stateful KV-cache reuse across turns), and `generateObject<T>` (typed
     `@derive(Deserialize)` output).
   - **Low-level (`Engine`, `Session`, `Sampler`):** explicit `prefill`,
     `decodeStep`, `logits`, and `KvCache` control so `ollm serve` implements
     continuous batching without duplicating model code.
5. **Idiomatic Vertex builders and blocking pairs:** `LoadOptions.new()`,
   `GenerateOptions.new()` with `withX(...)` builders, default-option methods
   paired with `…With(..., &opts)` (since Vertex has no default arguments), and
   `…Blocking` counterparts (`llm.openBlocking`, `model.generateBlocking`).
6. **Hardware-agnostic by default:** Runs on Metal, CUDA, HIP, or CPU via
   `std/gpu` with zero backend-specific code in user programs; `withDevice` or
   `VERTEX_GPU` overrides selection.

---

## 5. The API by example

### 5.1 One-shot generation (auto-fetches `gemma:1b` via `hf`)

```vertex
package main

import "llm"

async func main() -> llm.Result<()> {
    // Resolves "gemma:1b" -> latest Gemma 1B, downloads via `hf` if not cached,
    // and loads onto the default GPU (Metal, CUDA, HIP, or CPU fallback).
    let model = llm.open("gemma:1b").await?

    let reply = model.generate("Explain rotary position embeddings in two sentences.").await?
    println("{}", reply.text())
    eprintln("({} tokens, {:.1} tok/s)", reply.usage().outputTokens, reply.usage().tokensPerSec())
    Ok(())
}
```

### 5.2 Streaming chat with reasoning tokens and stateful KV cache

```vertex
package main

import "llm"
import { Event, GenerateOptions, ThinkingMode } from "llm"

async func main() -> llm.Result<()> {
    let model = llm.open("qwen:8b").await?
    var chat = model.newChat().withSystem("You are a concise systems programmer.")

    let opts = GenerateOptions.new()
        .withTemperature(0.6)
        .withMinP(0.05)
        .withMaxTokens(512)
        .withThinking(ThinkingMode.Auto)

    var stream = chat.sendStreamWith("Why is batch-1 LLM decode memory-bandwidth bound?", &opts).await?
    while let Some(ev) = stream.next().await? {
        match ev {
            Event.Thinking(t) => eprint("{t}")
            Event.Text(t) => print("{t}")
            Event.ToolCall(call) => eprintln("\n[tool: {}]", call.name())
            Event.Done(usage, _) => eprintln("\n--- {:.1} tok/s ---", usage.tokensPerSec())
        }
    }

    // Second turn reuses the KV cache from turn 1 automatically.
    let followUp = chat.sendWith("How does Q4_K_M quantization help?", &opts).await?
    println("\n{}", followUp.text())
    Ok(())
}
```

### 5.3 Custom load options, local GGUF, or arbitrary Hugging Face repo

```vertex
import "llm"
import { LoadOptions, Quant, KvDType } from "llm"
import "gpu"
import "hf"

async func loadCustom() -> llm.Result<llm.Model> {
    let hub = hf.Client.new().withProgress(func(p: &hf.Progress) {
        if let Some(total) = p.total() {
            eprintln("{} {}/{} bytes", p.path(), p.done(), total)
        }
    })

    let opts = LoadOptions.new()
        .withHub(hub)
        .withQuant(Quant.Q4KM)
        .withContextLen(16384)
        .withKvDType(KvDType.Float16)
        .withDevice(gpu.Device.default()?)

    // Works identically for curated names, HF URIs, or local GGUF/safetensors paths:
    //   llm.openWith("gemma:4b@q4", &opts)
    //   llm.openWith("hf://Qwen/Qwen3-4B-GGUF", &opts)
    //   llm.openWith("./models/custom.gguf", &opts)
    llm.openWith("gemma:4b", &opts).await
}
```

### 5.4 Structured JSON output (0.2, with `grammar`)

```vertex
import "llm"
import { Deserialize } from "serial"
import { JsonSchema } from "grammar"

@derive(Deserialize, JsonSchema, Debug)
struct CommitSummary {
    scope: string
    breaking: bool
    summary: string
}

async func summarize(model: &llm.Model, diff: &string) -> llm.Result<CommitSummary> {
    let prompt = format("Summarize this diff as JSON:\n{diff}")
    model.generateObject<CommitSummary>(prompt.asStr()).await
}
```

### 5.5 Blocking form (no async runtime needed)

```vertex
import "llm"

func main() -> llm.Result<()> {
    let model = llm.openBlocking("qwen3:0.6b")?
    let out = model.generateBlocking("Hello from Vertex!")?
    println("{}", out.text())
    Ok(())
}
```

---

## 6. Core types

| Type | Responsibility |
| --- | --- |
| `Model` | Loaded weights on a `gpu.Device`, `Tokenizer`, chat template, and architecture metadata. `open`/`openWith`, `generate`/`generateWith`, `generateStream`/`generateStreamWith`, `chat`/`chatWith`, `chatStream`/`chatStreamWith`, `newChat`, `embed`, `info`, plus `…Blocking` forms |
| `Chat` | Stateful multi-turn conversation holding `Vec<Message>` and a reusable `KvCache` (`withSystem`, `withTools`, `send`/`sendWith`, `sendStream`/`sendStreamWith`, `clear`, `messages`) |
| `Message`, `Role` | `Role.{System, User, Assistant, Tool}`; constructors `Message.system`, `.user`, `.assistant`, `.tool` |
| `Event` | Typed streaming output: `Text(string)`, `Thinking(string)`, `ToolCall(ToolCall)`, `Done(Usage, StopReason)` |
| `Response`, `Usage`, `StopReason` | Collected result (`text`, `thinking`, `toolCalls`, `usage`, `stopReason`); `StopReason.{Eos, MaxTokens, StopSequence, ToolCall}`; `Usage` tracks `promptTokens`, `outputTokens`, `prefillMs`, `decodeMs`, `tokensPerSec()` |
| `LoadOptions`, `Quant`, `KvDType` | Device, `hf.Client`, `Quant.{Auto, PreferFull, Q40, Q4KM, Q5KM, Q6K, Q80, FP16, BF16}`, `contextLen`, `kvDType` (`nn`'s cache type), `offline` |
| `GenerateOptions`, `ThinkingMode` | `temperature`, `topP`, `topK`, `minP`, `repeatPenalty`, `presencePenalty`, `maxTokens`, `stop`, `seed`, `thinking` (`Auto`/`Enabled`/`Disabled`); `tools` and `schema` in 0.2 |
| `Registry`, `ModelSpec`, `QuantFile`, `ModelRef` | Curated family table (`Registry.resolve("gemma:1b")`, `Registry.list()`, `Registry.families()`), parsing `family:tag@quant`, `hf://...`, and local paths |
| `Engine`, `Sampler`, `Session` | Low-level prefill/decode/KV-cache API for `ollm serve` continuous batching |
| `Error`, `ErrorKind` | `ModelNotFound`, `UnsupportedArchitecture`, `UnsupportedQuant`, `OutOfMemory`, `ContextLengthExceeded`, `InvalidTemplate`, `InvalidModel`, `Hub`, `Tensor`, `Gpu`, `Io` |

### 6.1 What the first version does differently

| Design | Built | Why |
| --- | --- | --- |
| `Registry.resolve`, `Registry.list` | `llm.resolve`, `llm.models()` | There's only one index, so a type adds nothing |
| A bare family such as `qwen` picks a default size | The size is required; `qwen:0.6b` works | With one size listed, the default would change under people as more arrive |
| `Quant`, with 4-bit files first | `@bf16`, the only format listed | `nn` can't run quantized weights yet, and the index lists only what runs |
| `BF16` comes from safetensors | It comes from GGUF | One file holds the weights, settings, tokenizer and template. Safetensors folders come later |
| `revision` may be `"main"` | Always a commit | A name means the same bytes every time |
| Official repositories only | `unsloth/Qwen3-0.6B-GGUF` | Qwen's own GGUF repository has only `Q8_0` |
| `generate(...).await` | `generateBlocking`; only `open` is also `async` | Each token's scores are read with a blocking read, so an `async` form would block its thread anyway. Add it with step 5 |
| `Engine` | `Session`: `feedBlocking`, `feedAllBlocking`, `replaceBlocking`, `truncate` | One type covers prefill, decoding and cache reuse |
| `StopReason.Eos` | `EndOfTurn`, plus `ContextFull` | A full context needs its own answer |

Text in a message that spells a control token, such as `<|im_end|>`, counts as that
token. Before `ollm` serves other people's text, message text should be encoded
separately from the template's.

---

## 7. Hardware and GPU backends

`llm` contains no backend-specific code, so every model runs on all of these:

| Platform | Backend | Weight formats | Optimization priorities |
| --- | --- | --- | --- |
| **Apple silicon (macOS)** | `Metal` | GGUF `Q4_K_M`, `Q8_0`; `BF16`, `FP16` | SIMD-group GEMV, `simdgroup_matrix` prefill, many dispatches per command buffer |
| **NVIDIA (Linux)** | `Cuda` | GGUF `Q4_K_M`; `BF16`, `FP16` | Warp-level GEMV, tensor-core prefill, launches that don't wait |
| **AMD RDNA 3/4, MI300 (Linux)** | `Hip` | GGUF `Q4_K_M`; `BF16` on large-memory MI300 cards | Subgroups of 32 (RDNA) or 64 (MI300) |
| **No GPU, Windows, CI** | `Cpu` | Tiny models (`qwen3:0.6b`) | Reference results for `vertex test` |

- **Compute in `float32`.** Weights keep their own encoding and the KV cache defaults
  to `float16`. This avoids `float16` overflow in Gemma, and `bfloat16` arithmetic
  where it isn't native: the T4, and AMD as `std/gpu` reports it today
  (`proposed_nn.md` §4.2).
- **Subgroup size varies**, so kernels read it instead of assuming 32.
- **Loading copies weights into GPU buffers on every platform**, including Apple
  silicon. `mmap` avoids a second heap copy, but wrapping mapped pages as a GPU
  buffer needs a std change, and can come later (`proposed_nn.md` §2.3).

---

## 8. Repository layout

```text
llm/
├── LICENSE                 MIT
├── .gitattributes          linguist-detectable=false for *.vs and vs.mod
├── README.md               Quick-start examples (gemma:1b, streaming chat)
├── vs.mod                  deps: tensor, nn, safetensors, gguf, tokenizer, jinja, hf, json, serial
├── llm.vs                  open, openWith, openBlocking, Model, ModelInfo
├── registry.vs             Model index, and what a name, link or path means
├── chat.vs                 Message, Role, Chat (KV-cache reuse), Tool, ToolCall
├── generate.vs             GenerateOptions, Event, Response, Usage, StopReason, ResponseStream
├── sample.vs               Temperature, top-k, top-p, min-p, repeat penalty, seeded RNG
├── session.vs              Tokens in, scores out, with the cache
├── error.vs                Error, ErrorKind
├── arch/
│   ├── arch.vs             CausalLm trait; picks a family from config.json or GGUF metadata
│   ├── llama/              Llama 3.x, Mistral, SmolLM
│   │   ├── config.vs       Settings, from config.json or GGUF metadata
│   │   ├── names.vs        GGUF → Hugging Face weight names, Q/K row order
│   │   └── llama.vs        Block, model, CausalLm
│   ├── qwen/
│   │   ├── config.vs, names.vs
│   │   ├── output.vs       <think> tags; tool calls in 0.2
│   │   ├── qwen2.vs        QKV biases
│   │   ├── qwen3.vs        QK-norm
│   │   └── qwen3_moe.vs    0.2
│   ├── gemma/
│   │   ├── config.vs, names.vs
│   │   ├── norm.vs         The "1 + weight" norm difference between formats
│   │   ├── gemma2.vs       Logit capping
│   │   ├── gemma3.vs       QK-norm, local and global RoPE
│   │   └── vision.vs       Image encoder, when images arrive
│   └── phi/
│       ├── config.vs, names.vs
│       └── phi3.vs         Phi-3.5, Phi-4, Phi-4-mini; splits fused weights
├── examples/
│   ├── chat/main.vs        Interactive streaming chat (`vertex run ./examples/chat -- gemma:1b`)
│   ├── generate/main.vs    One-shot generation
│   └── models/main.vs      Print curated model families and sizes
└── tests/
    ├── registry_tests.vs   Short-name parsing, family aliases, quant selection, hf:// & local paths
    ├── sampler_tests.vs    Deterministic seeded sampling, top-k/top-p/min-p, repeat penalty
    ├── tiny_model_tests.vs End-to-end forward + KV-cache + streaming on synthetic tiny weights (CPU & GPU)
    └── live_tests.vs       Real `qwen3:0.6b` / `gemma3:1b` generation gated behind `LLM_LIVE_TESTS=1`
```

**Each family is a folder, and so its own package** (`llm/arch/gemma`):

- **One file per architecture, not per release.** A new file is needed when
  `config.json` names a new architecture, such as `Gemma3ForCausalLM`. A release that
  only changes sizes is a new row in `registry.vs`.
- **Generations don't share a model struct.** Gemma 2 and Gemma 3 each have their own
  block, even where the code repeats. One struct with a flag per generation gets
  harder to read with every release.
- **Shared code moves up only when two families need it**: to `nn` if it's a layer, or
  to `arch/` if it's specific to language models.
- **Only `arch/` and the family's own package see its details.** Everything else in
  `llm` uses the `CausalLm` trait.

`arch` imports each family to dispatch to it, and each family imports `CausalLm` from
`arch`. Vertex allows that cycle between packages of one module (tested with vertex
0.2.0).

---

## 9. Decisions and open questions

| # | Question | Answer |
| --- | --- | --- |
| 1 | Where do `safetensors` and `gguf` live? | **Decided and built:** standalone packages with no GPU dependency |
| 2 | Where do quantized and attention kernels live? | **Recommended:** `tensor`, beside every other `kernel func`. `nn` and `llm` contain none |
| 3 | Compiled-in index, or one fetched online? | **Recommended:** compiled in and updated with each release. It works offline, and newer models still load through `hf://org/repo` |
| 4 | How do `ollm` and `llm` share names? | **Recommended:** `ollm` calls `llm.Registry.resolve(...)`, so `gemma:1b` means the same in both. `proposed_ollm.md` §2 also accepts `hf:org/repo:Q4_K_M`, which `hf.Uri` doesn't parse; either `Registry` strips the suffix or `ollm` drops that form |
| 5 | Images and audio later? | **Recommended:** make `Message` content extensible now (`ContentPart.Text`), so `ContentPart.Image` can be added without breaking the API |
| 6 | Should the first example be a gated model? | **Open.** `gemma:1b` needs a Hugging Face token and an accepted license. `qwen3:0.6b` needs neither, so it's the safer first line in the README unless an ungated Gemma GGUF is chosen |

---

## 10. Order of work

Done: `std/fs` `mmap`, `safetensors`, `gguf`, `regex`, `tokenizer`, `jinja`, `hf`.

| Step | Work | Unblocks |
| --- | --- | --- |
| 1 | **Written.** `tensor`: public op hooks, buffer access, fallible allocation, `cast`, `take`, in-place writes | `nn` N0 (loading) |
| 2 | **Written.** `tensor`: dense `linear`, `rmsNorm`, `rope`, `sdpa` | `nn` N1 (a transformer) |
| 3 | **Written.** `llm`: the model index, chats, sampling and the Qwen3 architecture, on `BF16` GGUF | The first generated text |
| 4 | `tensor`: `QTensor` and quantized `linear` for `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, then `Q5_K` | `nn` N2, GGUF models |
| 5 | **`tensor`'s part written:** launches that don't wait. Left: batched dispatches, in std | `nn` N3, usable speed |
| 6 | **`llm` 0.1**: `Model`, `Chat`, streaming `Event`s (`Text`, `Thinking`), Llama, Qwen, Gemma and Phi, auto-fetch through `hf` | `ollm` |
| 7 | **`ollm` 0.1**: `pull`, `run`, `ls`, `show`, `gpu`, `serve` | |
| 8 | **`llm` 0.2**: tool calling, `grammar` and `generateObject<T>`, paged KV cache and continuous batching, mixture-of-experts models, DeepSeek, images | |

Steps 4 and 5 can run side by side: one is in `tensor`, the other in std.

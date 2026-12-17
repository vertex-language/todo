# Proposed: `llm`, a native LLM inference package for Vertex

Written 2026-12-16. A design proposal for the Vertex `llm` package: what
packages and runtime upgrades must exist before `llm` can be built, how `llm`'s
high-level and engine APIs should look, how model families and quantized weights
are handled, and how a curated family index resolves short names like `gemma:1b`
through `hf`.

`llm` sits between `nn`/`tensor` (GPU arrays and neural layers) and `ollm`
(`proposed_ollm.md`, the inference CLI and OpenAI/Anthropic server). Any Vertex
program that wants local text generation, chat, tool calling, structured output,
or embeddings imports `llm` directly; `ollm` is a thin CLI and HTTP server on
top of it.

---

## 1. Where Vertex stands today

| Layer | Status today | Notes |
| --- | --- | --- |
| **GPU compiler & runtime (`std/gpu`)** | **Shipped** — 3 native GPU backends (**Metal**, **CUDA**, **HIP** for AMD RDNA/CDNA) plus **CPU fallback** (`VERTEX_GPU=cpu`) | `kernel func`, `group var`, `Device`, `Buffer<T>`, `Queue`, `Feature.{Float16, Bfloat16, Subgroups, UnifiedMemory}`, `limits().subgroupSize` |
| **Tensors (`vertex-language/tensor`)** | **Phase T0 shipped** | `Tensor<T>` (`float32`, `float16`, `bfloat16`, `int32`, `uint32`), creation, broadcasting arithmetic, math, reductions, basic `matmul`. Needs views/indexing (T1), async queues & fast GEMM/GEMV (T2), and quantized/attention kernels (T3) |
| **Serialization & JSON (`serial` 1.0, `json` 1.0)** | **Shipped** | `@derive(Serialize, Deserialize)`, `json.Value`, `json.value(...)`, `preserveOrder`, `rawValue` |
| **Networking & Hub (`http`, `tls`, `url`, `crypto`, `hf`)** | **Shipped** | Streaming/resumable/verified downloads, `$HF_HUB_CACHE` shared layout, `hf://` URIs, tokens, offline mode, file locking |
| **Inference CLI (`ollm`)** | **Proposed** (`proposed_ollm.md`) | Waits on `llm` |

The missing middle is everything that turns downloaded weight files and text
prompts into fast token generation on Metal, CUDA, and HIP.

---

## 2. Packages and upgrades that must come before `llm`

Every layer below is independently useful outside `llm` (vision, audio,
embeddings, training, build tools, web servers) and keeps `llm` small and
focused:

```text
std/fs (mmap)  +  std/gpu (Metal, CUDA, HIP, CPU)
  │
  ├── regex             Unicode regex engine (pre-tokenizers & general use)
  ├── safetensors       Zero-copy .safetensors & sharded index reader/writer
  ├── gguf              GGUF v2/v3 metadata + quantized tensor reader (llama.cpp format)
  ├── jinja             Compact Jinja2 evaluator for model chat_template strings
  │
  ├── tokenizer         BPE + Unigram (SentencePiece) from tokenizer.json & GGUF
  │
  └── tensor (T1–T3)    Views/indexing, async queues, fast GEMM/GEMV, SDPA, quant kernels
        │
        └── nn          Reusable layers: Linear, QLinear, Embedding, RmsNorm, RoPE, KvCache, WeightLoader
              │
              └── llm   Model families, curated index, sampling, chat, streaming, structured output
                    │
                    └── ollm   CLI + OpenAI/Anthropic HTTP server
```

### Prerequisite checklist

| # | Package / Repo | What `llm` needs from it | Why it belongs here (not inside `llm`) |
| --- | --- | --- | --- |
| 1 | **`vertex` (`std/fs`: `mmap`)** | Read-only memory-mapped files (`fs.Mmap.openBlocking(file)`) | Multi-gigabyte `.gguf` and `.safetensors` files should map directly without doubling host RAM; huge win on Apple Silicon unified memory and cold-start latency |
| 2 | **`tensor` (Phase T1: views, indexing, dtypes)** | Strided `TensorView`, `slice`, `narrow`, `transpose`, `permute`, `cat`, `split`, `squeeze`/`unsqueeze`; `int64`, `uint8`, `bool`, comparisons, `where`, `maskedFill` (causal mask), `gather`/`indexSelect` (embeddings), `cast`/`toDType`, `argmax`/`topk`/`argsort` (sampling) | Core N-dimensional array operations shared by every ML workload |
| 3 | **`tensor` (Phase T2: async queues + fast GPU kernels)** | Non-blocking command queue execution (a single token runs 300–600 kernels; sync-per-op kills throughput), tiled GEMM for prefill, subgroup-accelerated GEMV for batch-1 decode, workgroup-per-row `softmax` and reductions | Core GPU throughput across Metal, CUDA, and HIP |
| 4 | **`safetensors`** (`vertex-language/safetensors`) | Parse 8-byte header length + `json` metadata + aligned tensor byte slices; load sharded models via `model.safetensors.index.json`; write checkpoints | Standard weight format across official Hugging Face repos; pure format package (`json` + `std/fs`), zero GPU dependency |
| 5 | **`gguf`** (`vertex-language/gguf`) | Parse **GGUF** (`llama.cpp`'s single-file format): magic/version v2–v3, typed KV metadata (architecture, RoPE params, chat template, embedded tokenizer vocab/merges), tensor directory, and block descriptors for `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16` | Essential for 8–24 GB consumer GPUs (an 8B model is ~16 GB in BF16 vs ~4.9 GB in `Q4_K_M`, and decode is 3–4× faster because it is memory-bandwidth-bound). Format parser stays pure; quantized kernels live in `tensor` |
| 6 | **`tensor` (Phase T3: quantized & fused attention kernels)** | Quantized `QTensor` + fused dequant-GEMV / dequant-GEMM kernels (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, plus `FP8` later), fused `rmsNorm`, fused `rope`, and memory-efficient scaled dot-product attention (`sdpa` / FlashAttention) supporting GQA/MQA and sliding windows | Keeps `llm` free of raw GPU kernel code while running at native memory bandwidth across Metal, CUDA, and HIP |
| 7 | **`regex`** (`vertex-language/regex`) | Linear-time NFA/DFA regex matching with Unicode categories (`\p{L}`, `\p{N}`) and standard pre-tokenizer patterns | Needed by `tokenizer` for modern BPE pre-tokenization (Llama 3, Qwen, GPT-style splits) and broadly useful across Vertex |
| 8 | **`tokenizer`** (`vertex-language/tokenizer`) | Fast encode/decode for Byte-Level BPE and Unigram (SentencePiece); loads both Hugging Face `tokenizer.json` + `tokenizer_config.json` and GGUF's embedded `tokenizer.ggml.*` metadata; handles special/added tokens and streaming UTF-8 detokenization | Shared by `llm`, embedding models, fine-tuning, and dataset pipelines |
| 9 | **`jinja`** (`vertex-language/jinja`) | Compact Jinja2 subset (`{{ }}`, `{% if/for/set %}`, filters, string methods, `loop`, `namespace`) to render each model's `chat_template` from `tokenizer_config.json` or GGUF metadata | Modern models encode system prompts, tool calls, and `<think>` tags inside `chat_template`; evaluating it directly avoids brittle hand-coded templates that break across model updates |
| 10 | **`nn`** (`vertex-language/nn`) | `Module` trait, `WeightLoader` (maps dotted weight names from `safetensors` or `gguf` onto a `gpu.Device`), `Linear` & `QLinear`, `Embedding`, `RmsNorm`, `LayerNorm`, `RotaryEmbedding` (standard, linear, NTK, YaRN, Llama-3 scaling), `Attention` (GQA/MQA, sliding window, logit soft-capping), `KvCache` (contiguous + paged block table), `silu`/`gelu`/`swiglu`/`geglu` | Clean layer boundary: vision, audio, embeddings, and future training share `nn`; `llm` only builds language model architectures and generation on top |
| 11 | **`grammar`** *(phase 2, optional for `llm` 0.1)* | JSON Schema / GBNF → token-mask logit processor (plus `@derive(JsonSchema)`) for guaranteed structured output (`ollm run --schema` and `model.generateObject<T>`) | Decouples grammar compilation from the inference loop; `llm` 0.1 can ship generation, chat, and tool calling first |

### What stays inside `llm`

- **Sampling** (`temperature`, `topP`, `topK`, `minP`, `repeatPenalty`, `presencePenalty`, `seed`): small (~200 lines) and LLM-specific (`llm/sample.vs`).
- **Model architectures** (Llama, Qwen, Gemma, Mistral, Phi, DeepSeek): live in `llm/arch/`.
- **Curated model index**: compiled directly into `llm/registry.vs` — zero external registry server required.

---

## 3. Curated model families and short names (`gemma:1b`)

### 3.1 Model families only (no finetune catalog)

Community model hubs accumulate tens of thousands of near-duplicate finetunes
that are usually marginally different or worse than upstream instruct releases.
Curating finetunes is an endless treadmill.

Instead, `llm` ships a **small, high-signal index of official upstream model
families only**:

- Only canonical instruct, reasoning, and embedding releases from primary labs
  (Google **Gemma**, Alibaba **Qwen**, Meta **Llama**, **Mistral**, Microsoft
  **Phi**, **DeepSeek**, OpenAI **gpt-oss**).
- Every entry hardcodes its **official Hugging Face repository ID** (and, when
  available, an official or vetted GGUF repository + filename table) and fetches
  automatically via `hf` into the shared `$HF_HUB_CACHE`.
- **Small architecture surface:** ~6–8 transformer variants (RoPE + RMSNorm +
  GQA + SwiGLU/GeGLU, plus optional QK-norm, sliding window, logit soft-capping,
  and MoE) cover nearly every flagship open model.
- **Zero lock-in for finetunes or private models:** Any user who wants a
  community finetune or private checkpoint passes `hf://org/repo` or a local
  path (`./model.gguf` / `./model-dir/`) directly.

### 3.2 Naming pattern: container-style tags with floating family aliases

Modern local LLM tools have converged on a concise `family:tag` grammar modeled
on container tags:

```text
<family>[:<size>][-<variant>][@<quant>]
```

| Short name | Resolves to | Why |
| --- | --- | --- |
| `gemma:1b` | Latest Gemma generation, 1B instruct (`gemma3:1b` → `google/gemma-3-1b-it` / GGUF) | Floating family alias: tracks the latest generation without memorizing version numbers |
| `gemma` | Default size of latest Gemma (`gemma3:4b`) | Zero-friction quick start |
| `gemma3:1b` | Pinned generation (`google/gemma-3-1b-it`) | Reproducible: scripts won't jump silently when Gemma 4 releases |
| `gemma:1b@q4` | `gemma3:1b`, 4-bit GGUF | Explicit 4-bit quantization |
| `gemma:1b@bf16` | `gemma3:1b`, canonical BF16 `.safetensors` | Full-precision weights from the official repo |
| `qwen:8b` | Latest Qwen generation, 8B (`qwen3:8b` → `Qwen/Qwen3-8B`) | Floating family alias |
| `qwen3:0.6b` | `Qwen/Qwen3-0.6B` | Tiny model ideal for CI, smoke tests, and laptops |
| `llama:8b` | Latest Llama 8B (`llama3.1:8b` → `meta-llama/Llama-3.1-8B-Instruct`) | Gated repo — `hf` returns a clear license/token error |
| `deepseek:r1-8b` | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | Named variant within a family |
| `hf://org/my-finetune` | Any Hugging Face repo (via `hf.Uri`) | Escape hatch for finetunes and private repos |
| `./weights/model.gguf` | Local GGUF file or safetensors directory | Offline / custom weights, zero network |

### 3.3 Resolution rules

1. **Local path or `hf://` URI wins first:**
   - Starts with `./`, `../`, `/`, `~`, or ends with `.gguf` → local file or directory.
   - Starts with `hf://` or `hf:` → `hf.Uri.parse` → fetch directly from Hugging Face Hub, auto-detecting architecture from `config.json` (`architectures[0]`) or GGUF `general.architecture`. If a GGUF repo contains multiple `.gguf` files and no filename is in the URI, pick the file matching `LoadOptions.quant` (default `Q4_K_M`) via `repo.listFiles()`.
2. **Curated family index:**
   - Split optional `@quant` suffix (default `Quant.Auto`).
   - Split `name:size` (if `:size` is omitted, use the family's default size).
   - Resolve floating family alias (`gemma` → `gemma3`, `qwen` → `qwen3`, `phi` → `phi4`, `mistral` → `mistral3`, `llama` → `llama3.1`/`llama3.2`).
   - Look up `(generation, size)` in the compiled-in index table.
3. **Quantization selection:**
   - Explicit `@bf16` / `@fp16` / `.withQuant(Quant.BF16)` → fetch `.safetensors` (+ `config.json`, `tokenizer.json`, `tokenizer_config.json`) from `safetensorsRepo`.
   - Explicit `@q4` / `@q4_k_m` / `@q8` / `.withQuant(Quant.Q4KM)` → fetch the matching `.gguf` file from `ggufRepo`.
   - `Quant.Auto` *(default)* → prefer the entry's default 4-bit GGUF (`Q4_K_M`, or `Q4_0` for QAT releases) when listed so models fit 8–24 GB consumer GPUs and decode 3–4× faster, falling back to `safetensorsRepo` if no GGUF is listed. Callers with large VRAM can select `Quant.PreferFull` to prefer unquantized `BF16`/`FP16` when it fits `device.memory()`.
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
    public ggufFiles: &static [QuantFile]    // &[(Quant.Q4KM, "Qwen3-8B-Q4_K_M.gguf"), ...]
    public revision: &static string          // "main" or a pinned commit SHA
    public defaultContext: uint32            // 32768
    public gated: bool                       // true for Gemma/Llama, false for Qwen/Phi
}
```

Because `hf` already implements `$HF_HUB_CACHE` deduplication, resumable
downloads, SHA-256 verification, offline mode, and `GatedRepo` diagnostics,
`llm` delegates all downloading and caching to `hf`. `llm.Registry.list()`
exposes every built-in family and size for discovery and `ollm`.

### 3.4 Initial target architectures (covers ~95% of open models)

| Architecture | Models covered | Key architectural details |
| --- | --- | --- |
| **Llama** | Llama 3 / 3.1 / 3.2, Mistral v1–v3, SmolLM | RMSNorm, GQA, SwiGLU, Llama-3 RoPE frequency scaling, optional sliding window |
| **Qwen2 / Qwen3** | Qwen2.5, Qwen3 (dense & MoE), DeepSeek-R1-Distill-Qwen | Attention QKV biases (Qwen2), QK-RMSNorm (Qwen3), `<think>...</think>` reasoning stream, MoE routing (Qwen3-30B-A3B) |
| **Gemma2 / Gemma3** | Gemma 2, Gemma 3 (1B / 4B / 12B / 27B text backbone) | GeGLU, pre+post RMSNorm, attention & final logit soft-capping, alternating local sliding-window + global attention, QK-norm |
| **Phi3 / Phi4** | Phi-3.5, Phi-4, Phi-4-mini | Fused QKV & gate-up projections, LongRoPE scaling |
| **DeepSeek V2/V3** *(phase 2)* | DeepSeek-V3, DeepSeek-R1 | Multi-head Latent Attention (MLA) + fine-grained MoE |

---

## 4. Converging modern API conventions

Across modern inference SDKs and engines (Vercel AI SDK, OpenAI Responses,
Anthropic SDK, MLX-LM, Ollama, llama.cpp, vLLM, Swift FoundationModels),
developer-facing LLM APIs have converged on six conventions:

1. **One-line model open with auto-fetch:** `llm.open("gemma:1b").await?`
   downloads once into `$HF_HUB_CACHE`, maps weights onto `gpu.Device.default()`,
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

### 5.4 Structured JSON output (phase 2, with `grammar`)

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
| `LoadOptions`, `Quant`, `KvDType` | Device, `hf.Client`, `Quant.{Auto, PreferFull, Q40, Q4KM, Q5KM, Q6K, Q80, FP16, BF16}`, `contextLen`, `kvDType`, `mmap`, `offline` |
| `GenerateOptions`, `ThinkingMode` | `temperature`, `topP`, `topK`, `minP`, `repeatPenalty`, `presencePenalty`, `maxTokens`, `stop`, `seed`, `thinking` (`Auto`/`Enabled`/`Disabled`), `tools`, `schema` |
| `Registry`, `ModelSpec`, `QuantFile`, `ModelRef` | Curated family table (`Registry.resolve("gemma:1b")`, `Registry.list()`, `Registry.families()`), parsing `family:size@quant`, `hf://...`, and local paths |
| `Engine`, `Sampler`, `Session` | Low-level prefill/decode/KV-cache API for `ollm serve` continuous batching |
| `Error`, `ErrorKind` | `ModelNotFound`, `UnsupportedArchitecture`, `UnsupportedQuant`, `OutOfMemory`, `ContextLengthExceeded`, `InvalidTemplate`, `InvalidModel`, `Hub`, `Tensor`, `Gpu`, `Io` |

---

## 7. Hardware & GPU backend considerations

Because `llm` builds on `nn` → `tensor` → `std/gpu`, every model runs unchanged
across all three Vertex GPU backends plus CPU:

| Platform | Backend | Primary weight format | Key optimization priorities |
| --- | --- | --- | --- |
| **Apple Silicon (macOS)** | `Metal` | GGUF `Q4_K_M` / `Q8_0` or `BF16`/`FP16` | `mmap` zero-copy into unified memory (`Feature.UnifiedMemory`), SIMD-group GEMV, FlashAttention in `group var` memory |
| **NVIDIA (Linux/Windows)** | `Cuda` | GGUF `Q4_K_M` / `BF16` / `FP8` | Warp-level GEMV/GEMM, async CUDA streams, tensor-core MMA later |
| **AMD RDNA 3/4 & MI300 (Linux)** | `Hip` | GGUF `Q4_K_M` (16–24 GB RX 7800/7900/9070) and `BF16` (256 GB MI325X) | Wavefront-32 (RDNA) / Wavefront-64 (CDNA) aware subgroup reductions via `device.limits().subgroupSize` |
| **No GPU / CI** | `Cpu` | Tiny models (`qwen3:0.6b`, `gemma3:1b`) | Deterministic CPU reference path for `vertex test` and golden verification |

`device.limits().subgroupSize` (32 on Metal/CUDA/RDNA, 64 on CDNA) is already
exposed by `std/gpu`, so `tensor`'s reduction, softmax, RMSNorm, and GEMV
kernels should parameterize on it from day one rather than hardcoding 32.

---

## 8. Repository layout

```text
llm/
├── LICENSE                 MIT
├── .gitattributes          linguist-detectable=false for *.vs and vs.mod
├── README.md               Quick-start examples (gemma:1b, streaming chat)
├── vs.mod                  require tensor, nn, safetensors, gguf, tokenizer, jinja, hf, json, serial
├── llm.vs                  open, openWith, openBlocking, Model, ModelInfo
├── registry.vs             Curated model-family index + alias/quant resolver (gemma:1b, qwen:8b, ...)
├── chat.vs                 Message, Role, Chat (KV-cache reuse), Tool, ToolCall
├── generate.vs             GenerateOptions, Event, Response, Usage, StopReason, ResponseStream
├── sample.vs               Temperature, top-k, top-p, min-p, repeat penalty, seeded RNG
├── engine.vs               Low-level Session / prefill / decodeStep for ollm serve
├── error.vs                Error, ErrorKind
├── arch/
│   ├── arch.vs             CausalLm trait + config/GGUF dispatch
│   ├── llama.vs            Llama 3.x / Mistral
│   ├── qwen.vs             Qwen2.5 / Qwen3 (dense + MoE)
│   ├── gemma.vs            Gemma 2 / Gemma 3
│   └── phi.vs              Phi-3 / Phi-4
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

---

## 9. Open questions

1. **Where do `safetensors` and `gguf` live?**
   - **Recommended:** Standalone tiny packages (`vertex-language/safetensors` and
     `vertex-language/gguf`) with zero GPU dependency, so inspection tools,
     converters, `ollm show`, and `tensor` can all use them without pulling in
     `nn` or `llm`.
2. **Where do quantized tensor kernels live?**
   - **Recommended:** In `tensor` (e.g. `tensor/quant` or `QTensor`), keeping
     every GPU `kernel func` in one place where Metal, CUDA, HIP, and CPU
     tests already run together.
3. **Static compiled-in index vs online index JSON?**
   - **Recommended:** Static compiled-in index (`registry.vs`), updated with
     each `llm` release. Zero extra network dependency, zero surprise breakage,
     offline-friendly, and trivial to audit. New releases not yet in the index
     still work immediately via `hf://org/repo`.
4. **How should `ollm` and `llm` share model aliases?**
   - `ollm` (`proposed_ollm.md` §2) should delegate short-name and `hf:` /
     `hf://` resolution directly to `llm.Registry.resolve(...)` so `gemma:1b`
     means the exact same thing in `llm.open("gemma:1b")` and `ollm run gemma:1b`.
5. **Multimodal (vision/audio) inputs later?**
   - Keep `Message` content extensible (`ContentPart.Text(string)` now,
     `ContentPart.Image(...)` later) so Gemma 3 4B/12B/27B and Qwen-VL vision
     towers slot in without breaking the `Message` API.

---

## 10. Order of work

1. **`std/fs` `mmap`** in `vertex` (read-only file mapping on macOS, Linux, Windows).
2. **`tensor` Phase T1 & T2**: views/slicing/indexing/dtypes, async command queues, tiled GEMM, subgroup GEMV, row-parallel reductions/softmax.
3. **`safetensors`** and **`gguf`** format packages (with `mmap` support and unit tests on real header fixtures).
4. **`tensor` Phase T3**: quantized `Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` GEMV/GEMM kernels, fused `rmsNorm`, `rope`, and `sdpa` (FlashAttention) verified across Metal, CUDA, HIP, and CPU.
5. **`regex`** + **`tokenizer`** (BPE + Unigram reading `tokenizer.json` and GGUF metadata) + **`jinja`** (`chat_template` renderer).
6. **`nn`**: `WeightLoader`, `Linear`, `QLinear`, `Embedding`, `RmsNorm`, `RotaryEmbedding`, `Attention`, `KvCache`.
7. **`llm` 0.1**: `Model`, `Chat`, `Registry` (`gemma:1b`, `qwen:8b`, `llama:8b`, `mistral`, `phi`), Llama + Qwen + Gemma architectures, streaming `Event`s (`Text` + `Thinking`), sampling, and `hf` auto-fetch.
8. **`ollm` 0.1**: `pull`, `run`, `ls`, `show`, `gpu`, `serve` (OpenAI + Anthropic endpoints) built directly on `llm` + `hf` + `http` + `json`.
9. **`llm` 0.2**: `grammar` constrained JSON decoding (`generateObject<T>`), tool calling, paged KV cache + continuous batching in `Engine`, MoE & DeepSeek MLA, and vision inputs.

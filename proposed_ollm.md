# Proposed: Orbit LLM (`ollm`), a GPU inference CLI in Vertex

## 1. Where Modern Inference CLIs Have Converged

Across the major engines—**vLLM**, **Ollama**, **llama.cpp**, **SGLang**, and **mistral.rs**—CLI design has converged around six clear conventions. Designing `ollm` around these from day one lets you skip the legacy baggage older tools are still migrating off of:

| Pattern | How the Ecosystem Converged | Lesson for Orbit LLM (`ollm`) |
| --- | --- | --- |
| **Single binary, subcommand-first** | SGLang moved off `python -m sglang.launch_server` to `sglang serve`; vLLM unified under `vllm {serve, chat, complete, bench}`; `mistral.rs` uses `mistralrs {serve, run, quantize, tune}`. | One `ollm` binary with clean subcommands instead of multi-binary sprawl (`ollm-cli`, `ollm-server`, `ollm-bench`). |
| **Docker-style model lifecycle** | Ollama made `pull`, `ls` (`list`), `ps`, `show`, `rm`, `run`, and `serve` muscle memory for developers. | Adopt the exact same verbs for local model management—zero relearning curve. |
| **Nested subtrees for tooling** | Both vLLM and SGLang group benchmarks under a subtree (`bench latency`, `bench throughput`, `bench serve`) so top-level `--help` stays uncluttered. | Keep `ollm --help` under 10 commands; nest sub-tools like `ollm bench`, `ollm gpu`, or `ollm cache`. |
| **Consolidated enum flags** | `llama.cpp` hit 200+ flags and had to replace `--mmap`, `--no-mmap`, `--mlock`, and `-dio` with a single `--load-mode` enum. | Avoid boolean flag pairs (`--enable-x` / `--disable-x`). Use enums (`--load-mode`, `--quant`, `--format`, `--device`) and unit suffixes (`8k`, `16G`). |
| **Dual API & production probes** | `llama-server` and `mistralrs serve` now ship **both** OpenAI (`/v1/*`) and Anthropic (`/v1/messages`) endpoints, plus `/health` (returning `503` while loading) and Prometheus `/metrics`. | Ship OpenAI + Anthropic wire compatibility out of the box so coding agents and SDKs plug straight into `ollm serve` with zero adapters. |
| **Unix & security hygiene (`clig.dev`)** | Strict `stdout` (model output / JSON) vs `stderr` (logs, stats, progress), `NO_COLOR` + TTY detection, layered config precedence, loopback binding (`127.0.0.1`), and `--api-key-file` so secrets never leak in `ps`. | Treat `ollm` as a true Unix filter when piped, and a hardened daemon when serving. |

**Orbit's structural edge:** Python engines like vLLM and SGLang had to engineer custom lazy-import layers just to keep `--help` responsive. Because `ollm` compiles natively from Vertex, subcommands like `ollm --help`, `ollm inspect`, and `ollm gpu` can execute in under 20 ms—lean into that snappy, zero-runtime feel everywhere.

---

## 2. Draft `PROPOSED_CLI.md`

Below is a clean spec you can drop straight into the repo as `PROPOSED_CLI.md` and iterate on as Vertex's GPU backend matures.

````markdown
# Orbit LLM (`ollm`) — Proposed CLI Specification

`ollm` is a headless, single-binary GPU inference engine and CLI written in Vertex.
Design goals: Unix pipe composability, predictable flag naming, instant cold start,
and production-ready serving with zero Python dependencies.

---

## 1. Command Surface

```text
ollm <command> [subcommand] [flags] [args]
```

### Inference & Serving (Core)

| Command | Purpose |
| --- | --- |
| `ollm serve MODEL` | Start the headless HTTP/gRPC inference server (OpenAI + Anthropic APIs). |
| `ollm run MODEL [PROMPT]` | Run one-shot inference (argument or stdin pipe) or interactive TTY session. |
| `ollm batch MODEL --in FILE` | High-throughput offline batch inference over JSONL inputs. |

### Model & Cache Management (Docker/Ollama-style)

| Command | Purpose |
| --- | --- |
| `ollm pull MODEL` | Download weights/tokenizer to the local cache without loading into VRAM. |
| `ollm ls` (`list`) | List locally cached models with size, quant, and format. |
| `ollm show MODEL` | Print architecture metadata, tensor dtypes, context limit, and chat template. |
| `ollm rm MODEL` | Remove a cached model and reclaim disk space. |
| `ollm ps` | Query a running `ollm serve` instance for loaded models, VRAM usage, and active slots. |

### Diagnostics & Tuning (Nested Subtrees)

| Command | Purpose |
| --- | --- |
| `ollm bench {latency,throughput,serve} MODEL` | Measure TTFT, decode tok/s, and concurrent serving throughput. |
| `ollm gpu` (`info`) | Probe detected GPUs, VRAM, driver/backend status, and Vertex kernel support. |
| `ollm doctor` | Dump structured environment diagnostics for bug reports (like `vllm collect-env`). |
| `ollm quantize INPUT --out OUTPUT --type Q` | Quantize weights offline into supported formats. |
| `ollm completions SHELL` | Emit shell autocompletion scripts (`bash`, `zsh`, `fish`, `nushell`). |

---

## 2. Unified Model Target Resolution

Every command taking `MODEL` accepts one of three unambiguous forms:

1. **Local file or directory:** `./models/llama3-8b.gguf` or `/mnt/models/qwen3-14b/`
2. **Hugging Face repo (explicit prefix):** `hf:Qwen/Qwen3-8B` or `hf:org/repo:Q4_K_M`
3. **Cached alias / short name:** `qwen3:8b` (resolved from `$OLLM_HOME/models`)

---

## 3. Flag Conventions & Core Options

* Every flag has a canonical `--kebab-case` long form; single-letter short flags are
reserved strictly for high-frequency options (`-m`, `-p`, `-c`, `-f`, `-q`, `-v`).
* Numeric memory/token flags accept SI and binary suffixes (`8k`, `32K`, `16G`).
* No boolean flag sprawl—use enums (`--load-mode`, `--format`, `--device`, `--kv-dtype`).

### Global Flags

* `-c, --config PATH` — Load settings from TOML/YAML file (CLI flags override file values).
* `-f, --format MODE` — Output format: `text` (default in TTY), `json`, `jsonl`, `raw`.
* `-q, --quiet` — Suppress non-error `stderr` output.
* `-v, --verbose` — Print timing telemetry (TTFT, prefill/decode tok/s, VRAM peak) to `stderr`.
* `--no-color` — Disable ANSI styling (also honors `NO_COLOR` and non-TTY detection).

### Hardware & Engine Flags (shared by `serve`, `run`, `batch`, `bench`)

* `--device SPEC` — Target backend/devices: `auto`, `cuda:0`, `cuda:0,1`, `vulkan:0`, `metal`, `cpu`.
* `--tp N` — Tensor parallelism degree across GPUs.
* `--ctx N` — Context window length (`0` = model native default).
* `--max-batch N` — Max concurrent sequences in continuous batching.
* `--vram-fraction F` — Fraction of GPU VRAM reserved for KV cache pool (default `0.85`).
* `--kv-dtype TYPE` — KV cache precision: `auto`, `fp16`, `bf16`, `fp8`, `q8_0`.
* `--load-mode MODE` — Weight loading strategy: `auto`, `mmap`, `mlock`, `direct`.
* `--seed N` — Deterministic sampling seed.

### Serving Flags (`ollm serve`)

* `--host ADDR` — Bind address (default `127.0.0.1` for safety; pass `0.0.0.0` for LAN/container).
* `--port PORT` — Listen port (default `11435` or `8080`).
* `--api-key-file PATH` — Read bearer token from file (never accept raw secrets via flags).
* `--cors-origins LIST` — Allowed CORS origins (off by default).
* `--metrics` — Expose Prometheus metrics at `/metrics`.
* `--idle-unload DUR` — Unload weights from VRAM after inactivity (e.g., `10m`, `0` = never).
* `--max-queue N` — Backpressure cap; returns HTTP `429` when exceeded.

### Generation Flags (`ollm run`, `ollm batch`)

* `-s, --system TEXT` — System prompt (accepts `@file.txt` to read from file).
* `--temp F`, `--top-p F`, `--top-k N`, `--max-tokens N` — Sampling parameters.
* `--schema FILE` — Enforce constrained JSON output matching a JSON Schema file.
* `--think MODE` — Reasoning token visibility: `show`, `hide`, `separate`.
* `--no-stream` — Buffer full response before writing to `stdout`.

---

## 4. Stream Contract, Config Precedence & Exit Codes

### `stdout` vs `stderr`

* **`stdout`**: Exclusively primary output (generated tokens, JSON/JSONL records, or machine-readable tables).
* **`stderr`**: Startup logs, weight-loading progress bars (TTY only), token/sec telemetry, warnings, and errors.

### Configuration Precedence (lowest to highest)

1. Built-in defaults
2. User/system config file (`$XDG_CONFIG_HOME/ollm/config.toml` or `/etc/ollm/config.toml`)
3. Explicit `--config PATH`
4. Environment variables (`OLLM_HOST`, `OLLM_PORT`, `OLLM_DEVICE`, `OLLM_HOME`, `OLLM_API_KEY`)
5. Command-line flags

### Stable Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Runtime / inference error |
| `2` | Invalid CLI usage, bad flag, or malformed config |
| `3` | Model not found or checksum/format mismatch |
| `4` | GPU / hardware error (driver missing, VRAM OOM) |
| `5` | Network / API unreachable |
| `130` | Interrupted (`SIGINT` / Ctrl-C) |
````

---

## 3. End-Usage Flows

A strong headless CLI should feel effortless across three distinct user personas:

### Local Dev & Unix Piping (Zero-Friction Filter)

```bash
# Pipe a git diff straight into ollm; stderr stays clean, stdout is pure text
git diff --staged | ollm run qwen3:8b -s "Write a terse conventional commit message"

# Structured extraction into jq using constrained JSON schema
cat invoice.txt | ollm run ./model.gguf --schema invoice.schema.json --format json | jq '.total'

# Quick hardware benchmark with telemetry on stderr
ollm bench throughput hf:Qwen/Qwen3-8B --ctx 8k --max-batch 16 --format json > bench.json
```

### Headless Server & Agent Backend

```bash
# Start server from a version-controlled config, overriding port and TP on the fly
ollm serve hf:Qwen/Qwen3-32B \
  --config /etc/ollm/prod.toml \
  --tp 2 \
  --host 0.0.0.0 \
  --api-key-file /run/secrets/ollm_key \
  --metrics

# Point OpenAI SDKs, Claude Code, or curl straight at it
curl http://127.0.0.1:8080/health          # 503 while loading, 200 {"status":"ok"} when ready
curl http://127.0.0.1:8080/v1/chat/completions ...
curl http://127.0.0.1:8080/v1/messages ... # Anthropic-compatible endpoint
```

### Offline Batch Processing

```bash
# Process 50k prompts using continuous batching without spinning up an HTTP daemon
ollm batch ./llama3-8b.gguf --in prompts.jsonl --out results.jsonl --max-batch 64
```

---

## 4. Distribution & Deployment Strategy for a Native Vertex Binary

Because `ollm` has **no Python runtime**, your distribution and deployment story is a major competitive advantage over vLLM and SGLang (whose containers regularly exceed 10–15 GB).

### Release Artifact Matrix (Solve the GPU Backend Split Early)

Native compiled engines typically ship **backend-targeted archives** per release tag so users never compile from source or wrestle with mismatched libraries:

* `ollm-v0.1.0-linux-x86_64-cuda12.tar.gz` (dynamically links `libcudart` / driver API so it runs on any compatible NVIDIA driver)
* `ollm-v0.1.0-linux-x86_64-vulkan.tar.gz` (portable cross-vendor GPU fallback)
* `ollm-v0.1.0-darwin-arm64-metal.tar.gz` (Apple Silicon)
* Ship a `SHA256SUMS` file and Sigstore/cosign attestations alongside every GitHub Release.

### Installation Channels (Standard 2026 Tier List)

1. **One-liner installers** (what `mistral.rs` and `uv` popularized):
   * Linux/macOS: `curl -fsSL https://.../install.sh | sh` (auto-detects OS, arch, and NVIDIA GPU via `nvidia-smi` to pull the right tarball).
   * Windows: `irm https://.../install.ps1 | iex`.
2. **Package managers**: Homebrew tap (`brew install orbit-llm/tap/ollm`), Arch AUR (`ollm-bin`), and a `flake.nix` for NixOS GPU boxes.

### Production Headless Deployment

* **Ultra-slim Docker image:** Multi-stage build into `gcr.io/distroless/cc` or `debian:bookworm-slim` containing only the `ollm` binary + CA certs. Pair with `--gpus all` and a mounted model volume (`/models`). A sub-100 MB GPU inference container is an instant headline feature.
* **Bare-metal Linux (`systemd`):** Ship a ready-to-use `contrib/ollm.service` unit file with `Type=notify` (or `/health` readiness), `EnvironmentFile=/etc/ollm/env`, `Restart=on-failure`, and `LimitMEMLOCK=infinity` (needed if users enable `--load-mode mlock`).
* **Kubernetes / GPU clusters:** Map `readinessProbe` to `GET /health` (returns `503` while weights load into VRAM so traffic only routes once warm), `livenessProbe` to `GET /livez`, scrape `/metrics` with Prometheus, and handle `SIGTERM` cleanly by draining in-flight token streams before exiting.

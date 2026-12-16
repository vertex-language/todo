# Proposed: `hf`, a Hugging Face Hub client for Vertex

Written 2026-12-16. A brainstorm, not a settled design. It covers a package
that finds, downloads and caches models and datasets from the Hugging Face
Hub (and later uploads to it): what it is called, what its API looks like,
and what has to exist before it can be written.

The Hub is where models live. `ollm` (`proposed_ollm.md`) resolves `hf:` model
names, and `tensor` (`proposed_tensor.md` §9.1) reads the `.safetensors`
files. Between them, something has to turn `Qwen/Qwen3-8B` into files on
disk, and that is this package. It is useful on its own too, to any Vertex
program that wants a tokenizer, a config or a dataset shard.

References:

- **Hub behavior** in §4.1–4.3 was checked against the live Hub on 2026-12-16
  with `curl` (public repos, no token): headers, redirects, error codes,
  pagination and ranges. §4.4–4.5 come from the official docs.
- **Official clients**: Python [`huggingface_hub`](https://huggingface.co/docs/huggingface_hub/en/guides/download)
  and its `hf` CLI, JS [`@huggingface/hub`](https://huggingface.co/docs/huggingface.js/hub/README),
  Rust [`hf-hub`](https://docs.rs/crate/hf-hub/latest) 1.0, and the
  [Xet protocol](https://huggingface.co/docs/xet/download-protocol).
- **`http`**, **`tls`**, **`url`**, **`crypto`**: what this package is built
  on. Their gaps are §0.
- **`tensor`**: the shape of an official package (its own repo, `vs.mod`, a
  README that leads with a whole program), and the first consumer.
- **`vertex/library/std`**: `fs`, `env`, `path`, `task`, `io`, `encoding`.

---

## 0. What has to come first

The Hub's API and every model's `config.json` are JSON, and model files are
gigabytes. Today Vertex has no JSON at all, and the HTTP client holds a whole
response in memory. These come first, in this order:

| # | Package | What `hf` needs | Today | The ask |
| --- | --- | --- | --- | --- |
| 1 | **`json`** (new, `proposed_json.md`) | Parse API responses (repo info, file trees, errors) and model configs; write commit payloads later. `json.Value` first, then `@derive(Deserialize)` into structs | std has `encoding/base64` and `encoding/hex` only. `tensor` carries a private parser for the safetensors header | A new package, and the biggest item here. `tensor` and `ollm` (OpenAI-style APIs) need it too |
| 2 | **`http`**: streaming bodies | Write a 5 GB file to disk as it arrives, with constant memory | `Response` holds the body as one `Bytes`, capped at 16 MiB by default (`DEFAULT_MAX_BODY_BYTES`) | `Client.sendStreaming(req)` returning a response whose body is an `io.Reader` (and a blocking form) |
| 3 | **`http`**: a "don't follow" redirect policy | Read the Hub's headers on the first response (`x-repo-commit`, `x-linked-etag`, `x-linked-size`), then fetch the CDN URL yourself | `withMaxRedirects(0)` makes a redirect an error (`TooManyRedirects`) instead of returning the `302` | `Client.withRedirects(Redirects.None)`, or have `withMaxRedirects(0)` return the 3xx response, as `reqwest`'s `Policy::none()` does |
| 4 | **`http`**: ranges | Resume a partial download (`Range: bytes=N-`), read a safetensors header without the weights, and later fetch parts in parallel | A `Range` header can be set by hand, and the CDN answers `206`, but there's no helper and nothing checks `Content-Range` | `Request.withRange(start, end)`, `Response.contentRange()` |
| 5 | **`fs`**: file locks | Two processes (or Python and Vertex) downloading the same file into the shared cache | No `flock`/`LockFileEx` | `File.lock()`, `tryLock()`, `unlock()`, blocking and async |
| 6 | **glob matching** | Include and exclude patterns such as `*.safetensors` and `original/*` | Nothing | `fnmatch`-style matching, about 100 lines: in std's `path` if others want it (§13), else private to `hf` |

Already there, so no work:

- **TLS** with the OS's trusted roots (`tls`), and `http` drops `Authorization`
  on cross-origin redirects, so the token never reaches the CDN.
- **URLs**: `url.Url` builds API URLs, percent-encodes repo IDs and revisions
  (`refs/pr/1` → `refs%2Fpr%2F1`), and resolves the relative `Location` the
  Hub sends for small files.
- **Hashes**: `crypto.Sha256` (streaming `update`) checks big files, and
  `crypto/insecure.Sha1` checks small ones (their ID is a git blob SHA-1).
- **Files**: `fs.rename` (atomic replace), `fs.symlink`, `fs.createDirAll`,
  `env.homeDir`, `env.get`, and `crypto.SecretString` for the token.

Not needed, and why:

- **`git`.** The Hub's HTTP API covers everything a client does: list files at
  a commit, download any file, and (later) commit through `/api/.../commit`.
  The official Python, JS and Rust clients never run git. A `git` package
  would only add a literal `git clone` with full history, which nobody wants
  for a 16 GB model. Keep it for later, for its own reasons.
- **Xet** (Hugging Face's chunked storage). It isn't needed to *download*:
  the Hub serves every Xet file as one ordinary HTTP download through a
  bridge (§4.2). It is needed for fast deduplicated *uploads* and for
  chunk-level resume. That would be its own package (`xet`), later (§11).
- **A command-line flag parser.** Only a CLI would need one, and §12 suggests
  not shipping one.

---

## 1. Where things stand

| Piece | Today | For `hf` |
| --- | --- | --- |
| HTTP client | `http.Client`: HTTP/1.1, keep-alive, TLS, timeouts, redirects, async and blocking | Streaming bodies, a "don't follow" policy and ranges (§0) |
| JSON | none | §0 #1 |
| Hashing | SHA-256, SHA-1 (in `crypto/insecure`), BLAKE3 | Enough |
| Files | `fs` with async and blocking forms; rename, symlink, metadata, `readDir` | Locks (§0 #5). No `mmap`, but nothing here needs it |
| Concurrency | `task.spawn`, channels, `task.timeout` | Enough for parallel downloads |
| Consumers | `tensor` (safetensors loading planned), `ollm` (planned) | `hf` hands them paths; it never parses weights |

---

## 2. The name

`hf`, since nothing more important needs it. The candidates:

| Name | For | Against | Verdict |
| --- | --- | --- | --- |
| **`hf`** | What Hugging Face itself converged on: the CLI is `hf` (renamed from `huggingface-cli` in 2025), URIs are `hf://`, the Rust crate is `hf-hub`, every env var is `HF_*`. Two letters that read well as a qualifier: `hf.Client`, `hf.RepoId` | Opaque if you don't know Hugging Face. Nothing else wants it: "half float" is `float16`, a type in Vertex rather than a package, and nobody writes a "high frequency" package | **Recommended** |
| `huggingface` | Unambiguous, and searchable | Long as a qualifier (`huggingface.Client`); no other client uses it as a module name | Use it for the **repo description and topics**, not the import name |
| `hub` | Short | Too generic: Docker Hub, GitHub, and above all **Vertex's own package registry**, which will want `hub` (or `registry`) for itself. Reserve it | No |
| `hfhub` / `hf_hub` | Mirrors Python's `huggingface_hub` and Rust's `hf-hub` | Vertex package names are one plain word (`http`, `tls`, `tensor`, `websocket`). Underscores and hyphens don't fit | No |
| `models`, `weights`, `pull` | Describe the use | Too generic, and they hide which service it talks to | No |

**Repo:** `vertex-language/hf`, matching the package name like every other
official package (`http` lives in `vertex-language/http`). Description:
"Hugging Face Hub client for Vertex: download and cache models and datasets."
Topics: `huggingface`, `hugging-face`, `models`, `datasets`, `llm`,
`machine-learning`, `vertex`.

**Affiliation.** "Hugging Face" is a trademark, and `hf` is not an official
Hugging Face library. The README says so in its first lines ("a community
client for the Hugging Face Hub, not affiliated with Hugging Face"), and the
package never calls itself official. If Hugging Face later wants to own a
Vertex client, the repo can move to them.

---

## 3. Prior art, and the names

### 3.1 The official clients

| | Python `huggingface_hub` | JS `@huggingface/hub` | Rust `hf-hub` 1.0 | CLI `hf` |
| --- | --- | --- | --- | --- |
| Entry point | `HfApi()`, plus free functions | free functions taking `{repo, ...}` | `HFClient`, then `client.model(owner, name)` gives a repo handle | `hf <group> <verb>` |
| One file | `hf_hub_download(repo_id, filename, revision=...)` → path | `downloadFile({repo, path})` | `repo.download_file().filename(..).send()` → path | `hf download REPO FILE` |
| Whole repo | `snapshot_download(repo_id, allow_patterns=..., ignore_patterns=...)` → dir | `snapshotDownload(...)` → dir | — | `hf download REPO --include --exclude` |
| List files | `list_repo_files`, `list_repo_tree` | `listFiles` (async iterator) | a tree listing | `hf models ls --tree` |
| Repo info | `model_info`, `dataset_info` | `modelInfo` | `repo.info()` → `RepoInfo::Model(..)` | `hf models info` |
| Exists | `file_exists`, `repo_exists` | `fileExists` | `repo.file_exists()` | — |
| Identity | `whoami()` | `whoAmI` | (users module) | `hf auth whoami` |
| Cache | `scan_cache_dir()`, `try_to_load_from_cache` | `scanCacheDir` | `cache` module | `hf cache ls / rm / prune / verify` |
| Sync/async | sync | async | async default, `HFClientSync` behind `blocking` | — |
| Local dir | `local_dir=` (plain files, metadata in `.cache/huggingface/`) | — | `.local_dir(..)` | `--local-dir` |
| Dry run | `dry_run=True` | — | — | `--dry-run` |
| URI | `hf://` in `HfFileSystem` | — | — | `hf://[TYPE/]ID[@REV][/PATH]` |

They agree on **a client that holds the token and endpoint, a repo handle
with a revision, and four verbs**: download one file, download a filtered
snapshot, list files, and get info. They also share one cache layout, so a
model pulled by one is found by the others.

### 3.2 Vertex names

Vertex is camelCase, puts the verb first (std's `readBytes`, `createDirAll`),
spells options as `withX` builders (`http.Client.new().withTimeout(..)`), and
pairs each async function with a `…Blocking` one.

| Concept | Python | JS | Rust 1.0 | **Vertex `hf`** |
| --- | --- | --- | --- | --- |
| Client | `HfApi` | — | `HFClient` | **`hf.Client`** |
| Repo handle | — | `{type, name}` | repo handle | **`hf.Repo`**, from `client.model(id)`, `.dataset(id)`, `.space(id)` |
| Repo ID | `repo_id: str` | `string` | `owner, name` | **`hf.RepoId`** (`"org/name"`, parsed once) |
| Kind | `repo_type="model"` | `type` | — | **`hf.RepoType.Model / Dataset / Space`** |
| Revision | `revision=` | `revision` | — | **`repo.withRevision("v1.0")`**; default `main` |
| One file | `hf_hub_download` | `downloadFile` | `download_file` | **`repo.downloadFile(path)`** → `Path` |
| Whole repo | `snapshot_download` | `snapshotDownload` | — | **`repo.downloadSnapshot(&options)`** → `Snapshot`. Verb first, as std names things |
| Filters | `allow_patterns`, `ignore_patterns` | — | — | **`include`, `exclude`**: the CLI's words, which won out over Python's |
| List | `list_repo_tree` | `listFiles` | — | **`repo.listFiles()`** |
| Info | `model_info` | `modelInfo` | `info()` | **`repo.info()`** |
| Exists | `file_exists` | `fileExists` | `file_exists` | **`repo.fileExists(path)`** |
| Identity | `whoami` | `whoAmI` | — | **`client.whoami()`** |
| Cache | `scan_cache_dir` | `scanCacheDir` | `cache` | **`hf.Cache`**: `scan`, `find`, `removeRevision`, `prune`, `verify` |
| URI | `hf://` | — | — | **`hf.Uri.parse("hf://...")`**, the CLI's exact grammar, and `client.download(&uri)` |
| Offline | `HF_HUB_OFFLINE=1` | — | — | **`Client.withOffline(true)`**, and the same variable |

---

## 4. How the Hub works

§4.1–4.3 were observed on the live Hub on 2026-12-16 (except the Xet token
row, which is documented). §4.4–4.5 are from the `huggingface_hub` docs.

### 4.1 Endpoints

| What | Request | Notes |
| --- | --- | --- |
| A file | `GET /{id}/resolve/{rev}/{path}` (models), `/datasets/{id}/resolve/...`, `/spaces/{id}/resolve/...` | Redirects (below). Takes a branch, tag, `refs/pr/N` or full commit |
| Repo info | `GET /api/models/{id}/revision/{rev}` | JSON: `sha` (the commit), `siblings[].rfilename`, `gated`, `private`, `tags`, `safetensors`, `cardData`, `config` |
| File tree | `GET /api/models/{id}/tree/{rev}/{dir}?recursive=true` | JSON array of `{type, oid, size, path, lfs?: {oid, size}, xetHash?}`. **Paginated**: a `Link: <...&cursor=...>; rel="next"` header, 1000 entries a page |
| Some paths | `POST /api/models/{id}/paths-info/{rev}` with `paths=a&paths=b` | Size and oid for named files, without listing the repo |
| Identity | `GET /api/whoami-v2` with the token | Anonymous gives `{"error": ...}` |
| Xet token | `GET /api/models/{id}/xet-read-token/{rev}` | Documented. For the Xet protocol only (§11) |

`datasets` and `spaces` replace `models` in every `/api` path.

### 4.2 Downloading a file

`HEAD /openai-community/gpt2/resolve/main/model.safetensors` without following
redirects answers `302` with:

```
location: https://us.aws.cdn.hf.co/xet-bridge-us/...    (a signed CDN URL)
x-repo-commit: 607a30d783dfa663caf39e06633721c8d4cfcd7e
x-linked-etag: "248dfc39...a707"                         (SHA-256 of the content)
x-linked-size: 548105171
x-xet-hash: 63bed808...8758
link: <.../xet-read-token/607a30d...>; rel="xet-auth", <https://cas-server.xethub.hf.co/v1/reconstructions/...>
```

For a small file (`config.json`) it answers `307` to a **relative** URL on the
Hub (`/api/resolve-cache/...`), with `x-linked-etag` holding the **git blob
SHA-1** (40 hex digits) instead.

Following the redirect gives a plain `200` with the whole file,
`content-length`, and `accept-ranges: bytes`, and a `Range` request gives
`206`. So a client that only speaks HTTP downloads every file, Xet-backed or
not. That is the Xet "Git LFS bridge", and it is how `hf` works at first:

1. `HEAD` the resolve URL, not following redirects. Record the commit, the
   etag and the size.
2. If `blobs/{etag}` is already in the cache, link it into
   `snapshots/{commit}/{path}` and stop.
3. Otherwise `GET` the `location`, streaming to `blobs/{etag}.incomplete`.
   If that file exists, resume with `Range: bytes={its size}-`.
4. Check the size and hash: SHA-256 when the etag has 64 hex digits; git
   blob SHA-1 (`"blob {size}\0" + content`) when it has 40.
5. Rename it to `blobs/{etag}` and link it into the snapshot.

The `Authorization` header goes to the Hub only: the CDN URL is signed, and
`http` strips the header on a cross-origin redirect anyway.

### 4.3 Errors

The Hub puts a code in `x-error-code` and a sentence in `x-error-message`:

| Status | `x-error-code` | Means |
| --- | --- | --- |
| 404 | `EntryNotFound` | No such file at that revision |
| 404 | `RevisionNotFound` | No such branch, tag or commit |
| 401 | `GatedRepo` | The repo needs you to accept its terms and log in |
| 401 | (none) | **A repo that doesn't exist, or a private one without a token.** The Hub doesn't tell them apart, so nobody can probe for private repos |
| 429 | | Rate limited: honor `Retry-After` |

The last row matters for the error message. Without a token it says "not
found, or private: log in with a token that can read it". With one, it says
"not found, or your token can't read it".

### 4.4 The cache everyone shares

`$HF_HUB_CACHE`, by default `~/.cache/huggingface/hub` (`$HF_HOME/hub`, and
`$XDG_CACHE_HOME/huggingface` when that is set):

```text
models--Qwen--Qwen3-8B/
├── refs/main                          the commit `main` pointed to last time
├── blobs/<etag>                       each file's content once, named by its etag
├── snapshots/<commit>/<path>          symlinks to ../../blobs/<etag>
└── .no_exist/<commit>/<path>          empty: "checked, this file isn't there"
datasets--org--name/   spaces--org--name/
.locks/models--Qwen--Qwen3-8B/<etag>.lock
```

- **Writing the same layout** means a model pulled by Python, `hf`, the Rust
  crate or `ollm` is pulled once for all of them. That is worth more than any
  layout of our own.
- **Windows without symlinks** (no Developer Mode): files go straight into
  `snapshots/` and `blobs/` isn't used. `HF_HUB_DISABLE_SYMLINKS=1` asks for
  that everywhere.
- **Newer Python clients** keep Xet files in a shared store and make
  `blobs/<etag>` a symlink to it. Reading through a symlink is the same, so
  `hf` reads those and writes plain files.
- **Locks** are files under `.locks/`, taken with `flock` (Python's
  `filelock`), which is why `fs` needs locks (§0 #5).

### 4.5 Environment

The same variables as the official clients, so a machine set up for Python
works unchanged:

| Variable | Default | Effect |
| --- | --- | --- |
| `HF_TOKEN` | — | The token. Wins over the file |
| `HF_TOKEN_PATH` | `$HF_HOME/token` | Where `hf auth login` saved it |
| `HF_HOME` | `~/.cache/huggingface` | Root of everything |
| `HF_HUB_CACHE` | `$HF_HOME/hub` | The cache above |
| `HF_ENDPOINT` | `https://huggingface.co` | Mirrors and private hubs |
| `HF_HUB_OFFLINE` | off | Never touch the network; cache only |
| `HF_HUB_DISABLE_IMPLICIT_TOKEN` | off | Send the token only when a call needs it |
| `HF_HUB_DOWNLOAD_TIMEOUT`, `HF_HUB_ETAG_TIMEOUT` | 10 s | Timeouts |
| `HF_HUB_DISABLE_SYMLINKS` | off | Copy instead of link |
| `HUGGING_FACE_HUB_TOKEN`, `HUGGINGFACE_HUB_CACHE` | — | Old names, still read, lower priority |

---

## 5. Design rules

1. **The shared cache is the contract.** Same paths, same names, same locks,
   same variables as Python. Never a cache of our own.
2. **Verify everything.** Every downloaded file is checked against its size and
   hash before it is renamed into place. A file is in the cache only if it is
   right.
3. **Streams, not buffers.** No file passes through memory whole: download,
   hash and write in one pass, at constant memory.
4. **Resumable and safe to interrupt.** Partial files are `.incomplete`, a
   second run resumes them, and Ctrl-C never leaves a broken file in
   `snapshots/`.
5. **The token is a secret.** It is held in a `crypto.SecretString`, whose
   `Debug` prints only `SecretString(N bytes)`. It is sent only to the Hub's
   own origin, and never put in a URL.
6. **Offline works.** With `withOffline(true)` (or `HF_HUB_OFFLINE`), every
   read comes from the cache, and a miss is a clear error naming what is
   missing, not a hang.
7. **Async first, blocking always.** Like `http` and `fs`: `downloadFile` and
   `downloadFileBlocking`.
8. **Paths out, not tensors.** `hf` returns files. Loading weights is
   `tensor`'s job, and choosing a model is `ollm`'s.

---

## 6. The API by example

### 6.1 A whole program

```vertex
package main

import "hf"

async func main() -> Result<(), hf.Error> {
    let hub = hf.Client.new()                          // token from HF_TOKEN or the token file
    let repo = hub.model("openai-community/gpt2")?

    // One file: downloaded once, then found in the cache.
    let config = repo.downloadFile("config.json").await?
    println("config at {config}")

    // The weights and tokenizer, not the other formats.
    let snap = repo.downloadSnapshot(&hf.SnapshotOptions.new()
        .withInclude(&["*.json", "*.safetensors", "tokenizer*"])
        .withExclude(&["onnx/*"])
    ).await?
    println("{} files at commit {} in {}", snap.files().len(), snap.commit(), snap.dir())
    Ok(())
}
```

### 6.2 Blocking, revisions, local directories

```vertex
func main() -> Result<(), hf.Error> {
    let repo = hf.Client.new().model("Qwen/Qwen3-8B")?.withRevision("v1.0")

    // Into the cache (the default): returns a path inside snapshots/<commit>/.
    let path = repo.downloadFileBlocking("config.json")?

    // Into a plain folder you own, as `hf download --local-dir` does: real files,
    // and a .cache/huggingface/ folder so a rerun skips what hasn't changed.
    repo.downloadSnapshotBlocking(&hf.SnapshotOptions.new()
        .withInclude(&["*.safetensors", "*.json"])
        .withLocalDir("models/qwen3-8b"))?
    Ok(())
}
```

### 6.3 Looking before downloading

```vertex
let repo = hub.model("Qwen/Qwen3-8B")?
let info = repo.info().await?                        // commit, gated, private, tags, card data
for f in repo.listFiles().await? {                   // every page of the tree
    println("{:>12} {}", f.size(), f.path())
}
if repo.fileExists("model.safetensors.index.json").await? { /* sharded */ }

// What a snapshot would fetch, and how much of it is already cached
// (`hf download --dry-run`).
let options = hf.SnapshotOptions.new().withInclude(&["*.safetensors", "*.json"])
let plan = repo.planSnapshot(&options).await?
println("{} to download, {} cached", plan.downloadBytes(), plan.cachedBytes())
```

### 6.4 Progress

```vertex
let hub = hf.Client.new()
    .withConcurrency(8)                               // files at a time
    .withProgress(func(p: &hf.Progress) {
        eprintln("{} {}/{} bytes", p.path(), p.done(), p.total())
    })
```

`hf` reports progress and never draws it. Bars are the program's choice
(`ollm` draws them on a TTY only, per `proposed_ollm.md`).

### 6.5 `hf://` URIs

```vertex
let uri = hf.Uri.parse("hf://datasets/stanfordnlp/imdb@main/README.md")?
let path = hub.download(&uri).await?                 // one file, or a snapshot when the URI has no path
```

The grammar is the CLI's, `hf://[TYPE/]ID[@REVISION][/PATH]`, with `%2F` for a
`/` inside a revision. `ollm` should take the same strings, so a model name
means the same thing in both (§13).

### 6.6 The cache

```vertex
let cache = hf.Cache.open()?                         // $HF_HUB_CACHE
for entry in cache.scan()?.repos() {                 // hf cache ls
    println("{} {} {} revisions", entry.id(), entry.sizeOnDisk(), entry.revisions().len())
}

let gpt2 = hf.RepoId.model("openai-community/gpt2")?
// Without the network: Some(path) if cached, None if not.
let cached = cache.find(&gpt2, "main", "config.json")?

cache.removeRevision(&gpt2, &oldCommit)?             // hf cache rm
cache.prune()?                                       // revisions no ref points to, .incomplete files
cache.verify(&gpt2, "main")?                         // hf cache verify: hashes match etags
```

### 6.7 With `tensor`

```vertex
let snap = hub.model("Qwen/Qwen3-0.6B")?.downloadSnapshot(&hf.SnapshotOptions.new()
    .withInclude(&["*.safetensors", "config.json"])).await?
var weights = tensor.safetensors.loadBlocking(snap.path("model.safetensors").asStr(), &device)?
```

Sharded models (`model-00001-of-00004.safetensors`) come with a
`model.safetensors.index.json`. Reading it is `tensor`'s job, or `llm`'s.

---

## 7. The types

| Type | What it is |
| --- | --- |
| `Client` | Endpoint, token, cache dir, offline flag, concurrency, timeouts, progress callback: `new`, `withToken`, `withEndpoint`, `withCacheDir`, `withOffline`, `withConcurrency`, `withProgress`. Hands out repos (`model`, `dataset`, `space`), and has `download(&Uri)` and `whoami`. Cheap to clone (shares one `http.Client`) |
| `RepoId` | `"org/name"` (or a bare legacy `"gpt2"`), validated: `RepoId.model(s)`, `.dataset(s)`, `.space(s)`, `.parse(s, type)` |
| `RepoType` | `Model`, `Dataset`, `Space` |
| `Repo` | A `Client`, a `RepoId` and a revision. `withRevision`, `info`, `listFiles`, `fileExists`, `downloadFile`, `downloadSnapshot`, `planSnapshot`, each with a `…Blocking` form |
| `RepoInfo` | `id`, `commit`, `private`, `gated`, `tags`, `lastModified`, `files`, and the raw `json.Value` for the rest |
| `FileEntry` | `path`, `size`, `oid` (git), `lfs` (`Option<{sha256, size}>`), `xetHash` |
| `SnapshotOptions` | `withInclude`, `withExclude`, `withLocalDir`, `withForce` |
| `Snapshot` | `dir`, `commit`, `files`, `path(name)` |
| `SnapshotPlan` | From `planSnapshot`: each file, whether it is cached, `downloadBytes`, `cachedBytes` |
| `Uri` | A parsed `hf://` URI |
| `Cache` | `open`, `openAt`, `scan`, `find`, `removeRepo`, `removeRevision`, `prune`, `verify` |
| `Progress` | `path`, `done`, `total`, `filesDone`, `filesTotal` |
| `Token` | Resolution and storage: `Token.load()`, `Token.save()`, `Token.remove()`; holds a `SecretString` |
| `Error`, `ErrorKind` | As `http.Error`: `kind()`, `message()`, the underlying `http.Error` or `io.Error` |

`ErrorKind`: `RepoNotFound` (which includes "private, no access"),
`RevisionNotFound`, `EntryNotFound`, `GatedRepo`, `Unauthorized`, `Forbidden`,
`RateLimited`, `Offline` (needed the network), `NotCached` (offline, and not
there), `Checksum`, `InvalidRepoId`, `InvalidResponse`, `Http`, `Io`.

---

## 8. Downloads in detail

- **Concurrency.** Files download in parallel, 8 at a time by default (the
  Python default), one connection each. The CDN is fast enough that one
  connection per file fills most links. Splitting one file across
  connections is a later optimization (§13).
- **Resume.** An `.incomplete` file is resumed with a `Range` request. If the
  server answers `200` instead of `206`, or the `Content-Range` doesn't
  start where the file ends, start over.
- **Hashing as it streams.** On a resume, the part already on disk is hashed
  first, then the rest as it arrives. Nothing is read twice.
- **Retries.** Connection drops and `5xx` retry with backoff, resuming where
  they stopped. `429` waits for `Retry-After`. `4xx` doesn't retry.
- **`refs/<name>`.** After a download at a branch or tag, write its commit to
  `refs/<name>`, so offline mode can resolve `main` to it.
- **Atomicity.** A file is renamed into `blobs/` first, then linked into the
  snapshot. A crash leaves only `.incomplete` files, which the next run
  resumes or `prune` removes.
- **Gated repos.** `GatedRepo` explains that the terms must be accepted on the
  website first. `hf` never accepts them itself.

---

## 9. Authentication

The token comes from the first of these that is set, the order the Python
and Rust clients use: `Client.withToken`, `HF_TOKEN`, the file at
`HF_TOKEN_PATH`. With none, requests are anonymous, and public repos need
nothing more.

- `hf.Token.save(token)` writes the same file `hf auth login` writes (mode
  `0600`), so logging in with either works for both.
- `HF_HUB_DISABLE_IMPLICIT_TOKEN` sends the token only where a call needs
  it (private repos, gated repos, writes).
- The token goes in `Authorization: Bearer ...` to `HF_ENDPOINT`'s origin and
  nowhere else, and errors never include it.

---

## 10. Uploads (later)

Not in the first version. When they come:

- `client.createRepo(&id, &options)`, `repo.uploadFile(local, pathInRepo)`,
  `repo.uploadFolder(dir, &options)`, `repo.commit(&operations, message)`,
  `repo.createBranch`, `repo.createTag`, `repo.deleteFile`.
- Small files go inline in the commit payload (NDJSON to
  `/api/{type}s/{id}/commit/{rev}`). Large ones need Xet's upload protocol
  (chunking, xorbs, shards), or the legacy LFS batch API for old repos. That
  is the `xet` package (§11), and the reason uploads wait.

## 11. Xet (later, its own package)

The Xet protocol is documented
([download](https://huggingface.co/docs/xet/download-protocol),
[auth](https://huggingface.co/docs/xet/auth)): a read token from
`/api/{type}s/{id}/xet-read-token/{rev}`, then
`GET {casUrl}/v2/reconstructions/{xetHash}` for a list of terms, then ranged
fetches of the xorbs they name, reassembled in order. It buys deduplicated
uploads, chunk-level resume, and less transfer when a new model version
shares most of its bytes with the old one. A `xet` package can implement it
behind the same `downloadFile`, used when the `x-xet-hash` header is present.
None of this is needed to ship.

## 12. A command line?

Many users already have Hugging Face's own `hf` CLI installed, so a Vertex
binary called `hf` would collide with it on `PATH`. Don't ship one. Instead:

- `ollm pull` and `ollm ls` are the user-facing commands for models.
- The repo's `examples/` has `download` (`vertex run ./examples/download --
  openai-community/gpt2 config.json`), `cache` (list and prune) and `info`.
  They show the API and are useful as they are.

---

## 13. Open questions

1. **`hf:` or `hf://` in `ollm`?** `proposed_ollm.md` writes `hf:Qwen/Qwen3-8B`,
   and the official CLI `hf://Qwen/Qwen3-8B`. Accepting both costs nothing,
   but the docs should use `hf://`.
2. **Where does `json` live?** Settled by `proposed_json.md`: its own module,
   `json`, on serde's design (`serial` for the traits, `@derive(Serialize,
   Deserialize)` once procedural macros exist). `json.Value` and hand-written
   impls are available before the derive.
3. **Glob matching in std?** `path.matches("*.safetensors")` would serve
   `hf`, `vertex` itself (test filters) and build tools.
4. **Parallel ranges within a file.** Python's old `hf_transfer` and `hf_xet`
   both split big files across connections. It may be worth it on 10 Gbit
   links: measure first.
5. **Datasets beyond files.** The Hub serves Parquet conversions and a
   rows API (`datasets-server`). Out of scope until there's a dataframe
   package to hand them to.

---

## 14. The repository

```text
hf/
├── README.md               community client notice, then a whole program
├── vs.mod                  require http, tls, url, crypto, json
├── hf.vs                   Client, Repo, RepoId, RepoType, Uri
├── api.vs                  info, tree pages, paths-info, whoami
├── download.vs             HEAD, stream, resume, verify, link
├── cache.vs                layout, locks, scan, find, remove, prune, verify
├── token.vs                resolution and storage
├── glob.vs                 include and exclude (until std has one)
├── error.vs
├── examples/{download,cache,info}/main.vs
└── tests/
    ├── offline_tests.vs    a fake Hub on 127.0.0.1 (http's server), every path through download
    ├── cache_tests.vs      Python-made cache fixtures read back; our cache read by Python in CI
    └── live_tests.vs       against huggingface.co, small public repos, behind HF_LIVE_TESTS=1
```

The fake Hub serves recorded responses, including both redirect kinds, every
error code, a dropped connection mid-file, a `200` answer to a `Range`
request, and paginated trees. Most tests need no network.

## 15. Order of work

1. **`json`** (§0 #1), with `tensor` switching to it from its private parser.
2. **`http`**: streaming bodies, a "don't follow" redirect policy, ranges
   (§0 #2–4).
3. **`fs` locks** (§0 #5).
4. **`hf` 0.1**: `Client`, `Repo`, `downloadFile`, `downloadSnapshot`,
   `listFiles`, `info`, the shared cache, offline mode, tokens. Tested against
   the fake Hub and against caches Python made.
5. **`ollm pull`** on top of it, and `tensor` loading a downloaded model end to
   end: the first real user.
6. **`hf` 0.2**: the cache commands, `planSnapshot`, retries tuned on real
   multi-gigabyte pulls.
7. **Later**: `xet`, then uploads.

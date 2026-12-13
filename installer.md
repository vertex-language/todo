# Vertex Installer & Release Distribution Todo

Plan for hosting and maintaining cross-platform (`Linux`, `macOS`, `Windows`) one-line installers for `vertex` via GitHub Pages and GitHub Releases, including SHA-256 checksum verification.


## Status (2026-12-13)

Done for Linux and macOS; Windows waits on the MSVC linker work below.

- **Releases:** `vertex-language/vertex` [`.github/workflows/release.yml`](https://github.com/vertex-language/vertex/blob/main/.github/workflows/release.yml) builds on a `v*` tag (or by hand for an existing tag), smoke-tests each build, and publishes the archives with `SHA256SUMS.txt`. First release: [v0.1.0](https://github.com/vertex-language/vertex/releases/tag/v0.1.0). Linux, macOS (x86_64, aarch64).
- **CI:** `.github/workflows/ci.yml` runs `./x test` on Linux and macOS and `.\x.ps1 build` on Windows for every push and pull request.
- **Installers:** [`install.sh`](https://vertex-language.github.io/install.sh) and [`install.ps1`](https://vertex-language.github.io/install.ps1) on GitHub Pages, tested on every platform by [`test.yml`](https://github.com/vertex-language/vertex-language.github.io/blob/main/.github/workflows/test.yml) (on push and weekly).
- **READMEs:** the install command is near the top of vertex, vertex-language and the module repos (url, tls, http, crypto, window, darwin, windows, sample).

### Left to do

- [ ] **Windows linking:** `vsc` passes GCC-style arguments (`-o`) to MSVC `link.exe` (`compiler/vsc_codegen_ssa/src/back/link.rs`, `invoke_linker`), so programs don't link on Windows. It also runs `link.exe` from `PATH`, which needs a Developer PowerShell. Fix: an MSVC branch (`/OUT:`, `/LIBPATH:`, `.lib` names, CRT and system libraries) and finding `link.exe` and the SDK libraries through `vswhere`, as rustc does. The Windows release jobs are optional: once their smoke test passes, releases include Windows builds and `install.ps1` installs them (until then it points at WSL).
- [ ] **musl:** the Linux builds need glibc 2.35+ (built on Ubuntu 22.04); `install.sh` refuses Alpine with a clear message. A `*-musl` build would cover it.

Notes on what changed from the plan below: the installers take `VERTEX_HOME` (default `~/.vertex`, as `./x install`), not `VERTEX_INSTALL_DIR`, since the archive holds `bin/` and `lib/vsc/library`; they add `~/.vertex/bin` to the shell profile (opt out with `VERTEX_NO_MODIFY_PATH=1`) and build the standard library's metadata after installing.

---

## 1. GitHub Pages Setup (`vertex-language.github.io`)
- [x] Create public repository `vertex-language/vertex-language.github.io`.
- [x] Enable GitHub Pages in repository **Settings -> Pages** (deploy from `main` branch, root `/`).
- [x] Verify HTTPS is enforced so `https://vertex-language.github.io/install.sh` and `https://vertex-language.github.io/install.ps1` resolve cleanly.

---

## 2. Standardize GitHub Release Assets & Checksums
Ensure every release in `vertex-language/vertex` publishes predictable archive names alongside a checksum manifest so both the install scripts and end users can verify downloads without hitting GitHub API rate limits.

- [x] **Linux:**
  - `vertex-linux-x86_64.tar.gz`
  - `vertex-linux-aarch64.tar.gz`
- [x] **macOS:**
  - `vertex-darwin-x86_64.tar.gz`
  - `vertex-darwin-aarch64.tar.gz` *(ad-hoc sign with `codesign --force --sign -` during build)*
- [ ] **Windows:**
  - `vertex-windows-x86_64.zip`
  - `vertex-windows-aarch64.zip` *(optional initially; x64 runs via emulation)*
- [x] **Checksums file:**
  - Generate and upload `SHA256SUMS.txt` (standard `sha256sum` format: `<hash>  <filename>`) with every release.

---

## 3. Build `install.sh` (Linux & macOS)
- [x] Commit `install.sh` (pure POSIX `#!/bin/sh`, `set -eu`) to the root of `vertex-language.github.io`.
- [x] Support `VERTEX_VERSION` (default `latest`) and `VERTEX_INSTALL_DIR` (default `$HOME/.vertex/bin` or `$HOME/.local/bin`).
- [x] Detect OS (`Linux`, `Darwin`) and architecture (`x86_64`, `aarch64`).
- [x] Download archive and `SHA256SUMS.txt` from `releases/latest/download/` (or `releases/download/${VERSION}/`).
- [x] **Verify SHA-256 checksum automatically** before extracting:
  - Use `sha256sum` on Linux and `shasum -a 256` on macOS.
  - Abort with a clear error message if the hash does not match.
- [x] Extract binary, set `chmod +x`, and run ad-hoc `codesign --force --sign -` fallback on macOS `aarch64`.
- [x] Check if `$INSTALL_DIR` is on `$PATH` and print shell-specific export instructions if missing.

---

## 4. Build `install.ps1` (Windows)
- [x] Commit `install.ps1` to the root of `vertex-language.github.io`.
- [x] Support `$env:VERTEX_VERSION` (default `latest`) and `$env:VERTEX_INSTALL_DIR` (default `$HOME\.vertex\bin`).
- [x] Detect true OS architecture (`AMD64` -> `x86_64`, `ARM64` -> `aarch64`).
- [x] Download `.zip` archive and `SHA256SUMS.txt` using TLS 1.2+.
- [x] **Verify SHA-256 checksum automatically** using `Get-FileHash -Algorithm SHA256` before calling `Expand-Archive`; abort on mismatch.
- [x] Move `vertex.exe` into `$InstallDir`.
- [x] Add `$InstallDir` to the persistent User `PATH` (without duplicates) and update `$env:Path` for the current session.

---

## 5. Update `vertex-language/vertex` README
- [x] **Quick Install (macOS & Linux):**
  ```sh
  curl -fsSL https://vertex-language.github.io/install.sh | sh
  ```
- [ ] **Quick Install (Windows PowerShell):**
  ```powershell
  irm https://vertex-language.github.io/install.ps1 | iex
  ```
- [x] **Inspect Before Running:**
  - Linux/macOS: `curl -fsSL https://vertex-language.github.io/install.sh -o install.sh && less install.sh && sh install.sh`
  - Windows: `irm https://vertex-language.github.io/install.ps1 -OutFile install.ps1; notepad install.ps1; powershell -ExecutionPolicy Bypass -File .\install.ps1`
- [ ] **Manual Checksum Verification (for security-conscious users):**
  - Linux: `sha256sum -c SHA256SUMS.txt --ignore-missing`
  - macOS: `shasum -a 256 -c SHA256SUMS.txt --ignore-missing`
  - Windows (PowerShell): `Get-FileHash .\vertex-windows-x86_64.zip -Algorithm SHA256` and compare against `SHA256SUMS.txt`.
- [x] **Version Pinning & Uninstall Instructions:**
  - Document `VERTEX_VERSION=vX.Y.Z` usage.
  - Document how to remove the install directory (`rm -rf ~/.vertex` or removing `$HOME\.vertex`).

---

## 6. Testing Checklist
- [x] Test `install.sh` on Ubuntu/Debian (`x86_64`) and Alpine (`sh` without Bash).
- [x] Test `install.sh` on macOS Apple Silicon (`aarch64`) to confirm no `Killed: 9` errors.
- [ ] Test `install.ps1` on Windows PowerShell 5.1 and PowerShell 7+.
- [x] Intentionally tamper with a local test archive or checksum to confirm both scripts abort cleanly on a hash mismatch.
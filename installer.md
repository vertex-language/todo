# Vertex Installer & Release Distribution Todo

Plan for hosting and maintaining cross-platform (`Linux`, `macOS`, `Windows`) one-line installers for `vertex` via GitHub Pages and GitHub Releases, including SHA-256 checksum verification.

---

## 1. GitHub Pages Setup (`vertex-language.github.io`)
- [ ] Create public repository `vertex-language/vertex-language.github.io`.
- [ ] Enable GitHub Pages in repository **Settings -> Pages** (deploy from `main` branch, root `/`).
- [ ] Verify HTTPS is enforced so `https://vertex-language.github.io/install.sh` and `https://vertex-language.github.io/install.ps1` resolve cleanly.

---

## 2. Standardize GitHub Release Assets & Checksums
Ensure every release in `vertex-language/vertex` publishes predictable archive names alongside a checksum manifest so both the install scripts and end users can verify downloads without hitting GitHub API rate limits.

- [ ] **Linux:**
  - `vertex-linux-x86_64.tar.gz`
  - `vertex-linux-aarch64.tar.gz`
- [ ] **macOS:**
  - `vertex-darwin-x86_64.tar.gz`
  - `vertex-darwin-aarch64.tar.gz` *(ad-hoc sign with `codesign --force --sign -` during build)*
- [ ] **Windows:**
  - `vertex-windows-x86_64.zip`
  - `vertex-windows-aarch64.zip` *(optional initially; x64 runs via emulation)*
- [ ] **Checksums file:**
  - Generate and upload `SHA256SUMS.txt` (standard `sha256sum` format: `<hash>  <filename>`) with every release.

---

## 3. Build `install.sh` (Linux & macOS)
- [ ] Commit `install.sh` (pure POSIX `#!/bin/sh`, `set -eu`) to the root of `vertex-language.github.io`.
- [ ] Support `VERTEX_VERSION` (default `latest`) and `VERTEX_INSTALL_DIR` (default `$HOME/.vertex/bin` or `$HOME/.local/bin`).
- [ ] Detect OS (`Linux`, `Darwin`) and architecture (`x86_64`, `aarch64`).
- [ ] Download archive and `SHA256SUMS.txt` from `releases/latest/download/` (or `releases/download/${VERSION}/`).
- [ ] **Verify SHA-256 checksum automatically** before extracting:
  - Use `sha256sum` on Linux and `shasum -a 256` on macOS.
  - Abort with a clear error message if the hash does not match.
- [ ] Extract binary, set `chmod +x`, and run ad-hoc `codesign --force --sign -` fallback on macOS `aarch64`.
- [ ] Check if `$INSTALL_DIR` is on `$PATH` and print shell-specific export instructions if missing.

---

## 4. Build `install.ps1` (Windows)
- [ ] Commit `install.ps1` to the root of `vertex-language.github.io`.
- [ ] Support `$env:VERTEX_VERSION` (default `latest`) and `$env:VERTEX_INSTALL_DIR` (default `$HOME\.vertex\bin`).
- [ ] Detect true OS architecture (`AMD64` -> `x86_64`, `ARM64` -> `aarch64`).
- [ ] Download `.zip` archive and `SHA256SUMS.txt` using TLS 1.2+.
- [ ] **Verify SHA-256 checksum automatically** using `Get-FileHash -Algorithm SHA256` before calling `Expand-Archive`; abort on mismatch.
- [ ] Move `vertex.exe` into `$InstallDir`.
- [ ] Add `$InstallDir` to the persistent User `PATH` (without duplicates) and update `$env:Path` for the current session.

---

## 5. Update `vertex-language/vertex` README
- [ ] **Quick Install (macOS & Linux):**
  ```sh
  curl -fsSL https://vertex-language.github.io/install.sh | sh
  ```
- [ ] **Quick Install (Windows PowerShell):**
  ```powershell
  irm https://vertex-language.github.io/install.ps1 | iex
  ```
- [ ] **Inspect Before Running:**
  - Linux/macOS: `curl -fsSL https://vertex-language.github.io/install.sh -o install.sh && less install.sh && sh install.sh`
  - Windows: `irm https://vertex-language.github.io/install.ps1 -OutFile install.ps1; notepad install.ps1; powershell -ExecutionPolicy Bypass -File .\install.ps1`
- [ ] **Manual Checksum Verification (for security-conscious users):**
  - Linux: `sha256sum -c SHA256SUMS.txt --ignore-missing`
  - macOS: `shasum -a 256 -c SHA256SUMS.txt --ignore-missing`
  - Windows (PowerShell): `Get-FileHash .\vertex-windows-x86_64.zip -Algorithm SHA256` and compare against `SHA256SUMS.txt`.
- [ ] **Version Pinning & Uninstall Instructions:**
  - Document `VERTEX_VERSION=vX.Y.Z` usage.
  - Document how to remove the install directory (`rm -rf ~/.vertex` or removing `$HOME\.vertex`).

---

## 6. Testing Checklist
- [ ] Test `install.sh` on Ubuntu/Debian (`x86_64`) and Alpine (`sh` without Bash).
- [ ] Test `install.sh` on macOS Apple Silicon (`aarch64`) to confirm no `Killed: 9` errors.
- [ ] Test `install.ps1` on Windows PowerShell 5.1 and PowerShell 7+.
- [ ] Intentionally tamper with a local test archive or checksum to confirm both scripts abort cleanly on a hash mismatch.
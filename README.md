# HPCM Win

[![Latest Release](https://img.shields.io/github/v/release/JackB-4/hpcm-win?style=flat-square&color=blue)](https://github.com/JackB-4/hpcm-win/releases/latest)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-0078D6?style=flat-square)](https://github.com/JackB-4/hpcm-win/releases/latest)
[![Runtime Size](https://img.shields.io/badge/runtime-2.1%20MB-brightgreen?style=flat-square)](https://github.com/JackB-4/hpcm-win/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

**Fast, native neural image compression for Windows.**

HPCM Win compresses photos into ultra-small `.hpcm` files using the [LIC-HPCM](https://github.com/lyq133/LIC-HPCM) (*ICCV 2025*) neural compression architecture, accelerates inference natively on **NVIDIA Tensor Cores**, **Intel Arc XMX**, **AMD Radeon WMMA**, Direct3D 12 GPUs (discrete and integrated), and hybrid/classic 64-bit CPUs, and integrates directly into Windows so you can rename files to convert them, preview thumbnails in File Explorer, and double-click `.hpcm` images to open them straight in **Windows Photos**.

---

## Install

Run in **PowerShell** (Windows 10 or 11, 64-bit):

```powershell
irm https://raw.githubusercontent.com/JackB-4/hpcm-win/main/install.ps1 | iex
```

**What this does:**
- Installs the **~2.1 MB** native Windows runtime (`hpcm`, GUI app, background codec service, Windows WIC codec, Explorer thumbnail handler, and MSIX Image Extension) to `%LOCALAPPDATA%\HPCM` — no Python, PyTorch, CUDA Toolkit, or Vulkan SDK required.
- Downloads the built-in quantized **`HPCM.hpcmq`** model (~87 MB) once (skipped automatically on future updates if unchanged), trained with perceptual visual masking (MILO), DINOv2 Jacobian Lens (JLD), human-portrait data, anti-weave regularization, and exact W7×A8 quantization-aware training for `hpcm-win`.
- Sets **Windows Photos** as the default app for `.hpcm` files, assigns a Windows 11 photo icon to `.hpcm` files and the progress loader, registers File Explorer thumbnails & right-click actions with a live 0–100% native Windows progress bar and working Cancel button, adds `hpcm` to your `PATH`, adds **HPCM** to the Start Menu, and registers **HPCM Win** in **Settings → Installed apps**.
- If **Windows Developer Mode** is not yet enabled, the installer opens Windows Settings directly to the Developer Mode switch and pauses so you can turn it on (or skip MSIX) before finishing.

**Updating:** Run the exact same PowerShell command again anytime, run `hpcm update` from any terminal, or click **Update** in the HPCM app. Updates replace binaries in-place, skip re-downloading `HPCM.hpcmq` when unchanged, and preserve your settings.

You can also download standalone binaries, the MSIX package, and `HPCM.hpcmq` directly from the [**Releases page**](https://github.com/JackB-4/hpcm-win/releases/latest).

---

## Features

- **Automatic seamless GPU grid tiling (500+ MP panoramas)** — Images above 20 MP or 8192 px automatically encode/decode as a feathered overlapping tile grid (`<1.4 GB` peak VRAM, zero visible seams), keeping massive panoramas (e.g. `50000×10620` / 531 MP) 100% on GPU with zero CPU fallback. Standard photos `<= 20 MP` remain untouched single-tile `.hpcm` v2 bitstreams.
- **Optional rename-to-convert** — Enable anytime with `hpcm watch on` (off by default): rename `photo.png` (or `.jpg`, `.webp`, `.bmp`, `.tif`, `.gif`, `.heic`, `.avif`) to `photo.hpcm` in `Desktop`, `Downloads`, `Pictures`, or `Documents` to compress in-place, or rename `photo.hpcm` back to `.png`/`.jpg`/`.bmp`/`.tif` to decompress (`hpcm watch on|off|status`).
- **Instant Windows Photos viewing & thumbnails** — Double-click any `.hpcm` image to open it directly in Microsoft Windows Photos with zero terminal flash (backed by fast streaming preview writes), alongside instant File Explorer thumbnails (<1 ms via embedded preview thumbnails) and right-click context menu actions with a native Windows progress dialog.
- **Tiny footprint, zero heavy dependencies** — Complete native C++20 runtime is **2.1 MB** with no Python runtime, no CUDA Toolkit, and no Vulkan SDK DLLs shipped.
- **High-fidelity perceptual + QAT default model** — Our built-in `HPCM.hpcmq` model runs natively in INT8 (`W7×A8`) and outperforms the official ICCV 2025 `HPCM_Large` (`λ=0.0018`) **FP32** paper model across every metric (PSNR, MS-SSIM, LPIPS, JLD-fast, and MILO MOS) on Kodak, CLIC Pro Valid, Tecnick, and real human portraits — with crisp eyes, faces, and fine textures.
- **Native hardware matrix acceleration across every GPU vendor** — Automatically picks the fastest available GPU path at runtime:
  - **NVIDIA GPUs:** CUDA PTX INT8 Tensor Cores / DP4a (via Windows' built-in `nvcuda.dll`)
  - **Intel Arc Xe / Xe2 (Lunar Lake, Battlemage, Alchemist) & AMD Radeon RDNA 3 / 3.5 / 4 (dGPU & iGPU):** Vulkan 1.3 `VK_KHR_cooperative_matrix` hardware matrix engines (Intel XMX `8×16×32` & AMD WMMA `16×16×16`) with persistent disk pipeline caching (`~170 ms` warm startup)
  - **All other GPUs (AMD Vega/RDNA 1–2, Intel Iris Xe/UHD):** Direct3D 12 Shader Model 6.4 compute shaders
- **Fast on modern hybrid & classic 64-bit CPUs** — Runs on every 64-bit Windows PC with automatic runtime SIMD selection (`AVX-512 VNNI`, `AVX-VNNI`, `AVX2`, `SSSE3`, `SSE2`) and lock-free dynamic work-stealing across heterogeneous P-core / E-core layouts (Intel Core Ultra / 12th–15th Gen & AMD Ryzen).
- **Cross-device compatible `.hpcm` files** — Files compressed on any GPU or CPU decode identically on any other GPU or CPU.
- **Warm background service with automatic VRAM unload** — Keeps the model warm while browsing or converting photos, then frees 100% of GPU VRAM back to 0 MB after 5 minutes of inactivity.
- **Clean, complete uninstall** — Remove everything cleanly via `hpcm uninstall`, Windows **Settings → Installed apps**, the **Uninstall...** button in the app, or a one-line PowerShell command.

---

## Performance

Steady-state encode / decode times measured with `HPCM.hpcmq` (`HPCM_Large`, 89.7M parameters):

| Resolution | NVIDIA RTX 3070 *(CUDA Tensor)* | NVIDIA RTX 3070 *(Vulkan CoopMat)* | Intel Arc 140V iGPU *(Vulkan XMX)* | CPU *(Ryzen 7 5800X, AVX2 16T)* | CPU *(Core Ultra 7 258V, AVX-VNNI 8T)* |
|---|---|---|---|---|---|
| **512 × 512** | **20 ms** / **18 ms** | **23 ms** / **22 ms** | **75 ms** / **74 ms** | **304 ms** / **307 ms** | **336 ms** / **336 ms** |
| **768 × 512 (Kodak)** | **36 ms** / **26 ms** | **39 ms** / **33 ms** | **118 ms** / **108 ms** | **480 ms** / **479 ms** | **541 ms** / **485 ms** |
| **1024 × 1024** | **78 ms** / **62 ms** | **89 ms** / **73 ms** | **311 ms** / **293 ms** | **1.33 s** / **1.24 s** | **1.42 s** / **1.33 s** |
| **1920 × 1080** | **182 ms** / **143 ms** | **196 ms** / **169 ms** | **793 ms** / **771 ms** | **3.28 s** / **3.30 s** | — |
| **3840 × 2160 (4K)** | **598 ms** / **467 ms** | **659 ms** / **559 ms** | **2.81 s** / **2.62 s** | — | — |
| **3249 × 4061 (13.2 MP)** | — | — | **4.06 s** / **3.96 s** *(4.96 s cold wall)* | — | — |

### Built-In Model Quality (`HPCM.hpcmq`, Live `hpcm.exe` INT8)

| Benchmark | Bitrate | PSNR | MS-SSIM | vs. Official `HPCM_Large` FP32 |
|---|---|---|---|---|
| **Kodak (24)** | `0.108 bpp` | `29.34 dB` | `12.35 dB` | **`+0.04 dB` BD-PSNR (`+0.17 dB` vs INT8) · `+0.97 dB` MS-SSIM · `-15.8%` LPIPS · `+0.32` MILO MOS** |
| **CLIC Pro Valid (41)** | `0.085 bpp` | `31.33 dB` | `13.88 dB` | **`+0.09 dB` BD-PSNR (`-2.7%` BD-rate) · `+0.43 dB` MS-SSIM vs v2** |
| **Tecnick (100)** | `0.096 bpp` | `31.62 dB` | `14.60 dB` | **`+0.08 dB` BD-PSNR (`-1.9%` BD-rate) · `+0.30 dB` MS-SSIM vs v2** |
| **Human Portraits (24)** | `0.060 bpp` | `33.93 dB` | `14.78 dB` | **`+1.09 dB` PSNR · `+1.38 dB` MS-SSIM · `-19.9%` LPIPS · `+0.40` MILO MOS** |

- **Windows WIC decode (`1920 × 1080`):** ~184 ms full decode via the warm background service on desktop RTX; **<1 ms** for File Explorer thumbnails.
- **Persistent Vulkan pipeline cache:** After first launch, Vulkan XMX / WMMA startup drops to **~170 ms**.

---

## Usage

### File Explorer & Windows Photos

- **Optional rename-to-convert (`hpcm watch on`):** Once enabled, rename `photo.png`/`.jpg` → `photo.hpcm` in `Desktop`, `Downloads`, `Pictures`, or `Documents` to compress in-place (or rename `.hpcm` → `.png`/`.jpg`/`.bmp`/`.tif` to decompress).
- **Open in Windows Photos:** Double-click any `.hpcm` file to view it straight in Windows Photos.
- **Right-click menus:**
  - Right-click any image → **Compress to .hpcm (HPCM)**
  - Right-click any `.hpcm` file → **Open in Photos**, **Open in HPCM App**, or **Convert to PNG (HPCM)**
- **HPCM App:** Open **HPCM** from the Start Menu and drag-and-drop any PNG, JPG, WebP, BMP, TIFF, or `.hpcm` file to compress, decompress, update, or uninstall.

### Command Line (`hpcm`)

```powershell
# Compress an image (auto-selects CUDA -> Vulkan XMX/WMMA -> D3D12 -> CPU)
hpcm encode photo.png
hpcm encode photo.jpg output.hpcm --no-thumb    # smallest possible file (omit Explorer preview thumb)

# Decompress back to PNG, JPG, BMP, or TIFF (or decode and open immediately)
hpcm decode output.hpcm
hpcm decode output.hpcm restored.jpg --open

# Select a specific backend
hpcm encode photo.png --cuda                    # NVIDIA GPU (CUDA Tensor Core / DP4a)
hpcm encode photo.png --vulkan                  # Intel Arc XMX / AMD RDNA 3+ WMMA / Vulkan CoopMatrix
hpcm encode photo.png --d3d12                   # Direct3D 12 GPU (AMD / Intel / NVIDIA)
hpcm encode photo.png --cpu                     # CPU (auto-detects best SIMD + dynamic work-stealing)

# Toggle automatic rename-to-convert watcher
hpcm watch status
hpcm watch off
hpcm watch on

# Inspect file metadata & benchmark your hardware
hpcm info output.hpcm
hpcm bench
hpcm bench photo.png --iters 5

# Manage background decoder service, updates & uninstall
hpcm service status
hpcm update --check
hpcm update
hpcm uninstall
```

---

## Hardware Support

| Hardware | Backend | Notes |
|---|---|---|
| **NVIDIA RTX 30 / 40 / 50 series** | CUDA INT8 Tensor Cores | Uses Windows' built-in `nvcuda.dll` (no CUDA Toolkit needed) |
| **NVIDIA GTX 10 / 16 / RTX 20 series** | CUDA INT8 DP4a | Automatic fallback via `nvcuda.dll` |
| **Intel Arc Xe / Xe2 (Lunar Lake 140V/130V, Battlemage B580, Alchemist)** | Vulkan 1.3 XMX (`8×16×32`) | Native DPAS matrix acceleration via `vulkan-1.dll` + disk pipeline cache |
| **AMD Radeon RDNA 3 / 3.5 / 4 (RX 7000/9000, Radeon 780M/880M/890M iGPUs)** | Vulkan 1.3 WMMA (`16×16×16`) | Native WMMA matrix acceleration via `vulkan-1.dll` |
| **AMD Radeon (RDNA 1–2 / Vega) & Intel Iris Xe / UHD Graphics** | Direct3D 12 SM 6.4 | Built into Windows 10/11 with iGPU-tuned tiling |
| **AMD Ryzen 7000/9000, Intel AVX-512** | CPU AVX-512 VNNI | Automatic runtime detection + dynamic work-stealing |
| **Intel 12th–15th Gen / Core Ultra (Hybrid P+E)** | CPU AVX-VNNI | Lock-free atomic work-stealing eliminates E-core stragglers |
| **AMD Ryzen 1000–5000, Intel 4th–11th Gen** | CPU AVX2 | Automatic runtime detection + dynamic work-stealing |
| **Older 64-bit x86 CPUs / VMs** | CPU SSSE3 / SSE2 | Runs on any 64-bit Windows CPU |

**Requirements:** Windows 10 (1903+) or Windows 11 (64-bit). For sandboxed Windows 11 Photos MSIX registration, Windows Developer Mode is recommended (the installer guides you through enabling it if it's turned off).

---

## Uninstall

You can completely remove HPCM Win (binaries, background rename watcher & startup entry, Windows Photos MSIX extension, WIC codec, Explorer context menus, Start Menu shortcut, User PATH, Installed Apps entry, and downloaded model) in any of four ways:

- **CLI:** `hpcm uninstall` *(add `--yes` to skip confirmation)*
- **Windows Settings:** Open **Settings → Apps → Installed apps**, find **HPCM Win**, and click **Uninstall**
- **HPCM App:** Click **Uninstall...** inside the app
- **PowerShell one-liner:**
  ```powershell
  irm https://raw.githubusercontent.com/JackB-4/hpcm-win/main/uninstall.ps1 | iex
  ```

---

## Building from Source

Requires **Visual Studio 2022 C++ Build Tools** and the **Windows 10/11 SDK** (`dxc.exe`, `makeappx.exe`, `signtool.exe`). Precompiled Vulkan 1.3 SPIR-V shaders are included in `native/core/shaders/hpcm_shaders_spv.h` (or rebuilt automatically if `glslang` is present). No Python, CUDA Toolkit, or Vulkan SDK is needed to build the native binaries:

```powershell
git clone https://github.com/JackB-4/hpcm-win.git
cd hpcm-win
.\build.ps1 -SignMsix -PackageRelease
.\install.ps1 -LocalBuildDir .\build -Force
```

---

## Attribution & License

Built on the **LIC-HPCM** neural image compression architecture:
- Paper: *Learned Image Compression with Hierarchical Progressive Context Modeling* (ICCV 2025) — Yuqi Li, Haotian Zhang, Li Li, Dong Liu ([arXiv:2507.19125](https://arxiv.org/abs/2507.19125))
- Reference implementation: [lyq133/LIC-HPCM](https://github.com/lyq133/LIC-HPCM)

Licensed under the [MIT License](LICENSE).

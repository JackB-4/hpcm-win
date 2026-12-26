# HPCM Win

[![Latest Release](https://img.shields.io/github/v/release/JackB-4/hpcm-win?style=flat-square&color=blue)](https://github.com/JackB-4/hpcm-win/releases/latest)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-0078D6?style=flat-square)](https://github.com/JackB-4/hpcm-win/releases/latest)
[![Runtime Size](https://img.shields.io/badge/runtime-1.2%20MB-brightgreen?style=flat-square)](https://github.com/JackB-4/hpcm-win/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

**Fast, native neural image compression for Windows.**

HPCM Win compresses photos into ultra-small `.hpcm` files using the [LIC-HPCM](https://github.com/lyq133/LIC-HPCM) (*ICCV 2025*) neural compression architecture, runs natively on NVIDIA, AMD, Intel GPUs (including integrated graphics), and 64-bit CPUs, and integrates directly into Windows so `.hpcm` images display thumbnails in File Explorer and open in Windows Photos, Paint, and other WIC-compatible apps.

---

## Install

Run in **PowerShell** (Windows 10 or 11, 64-bit):

```powershell
irm https://raw.githubusercontent.com/JackB-4/hpcm-win/main/install.ps1 | iex
```

**What this does:**
- Installs the ~1.2 MB native Windows runtime (`hpcm`, GUI app, Windows WIC codec, Explorer thumbnail handler, and MSIX Image Extension) to `%LOCALAPPDATA%\HPCM` — no Python, PyTorch, or CUDA Toolkit required.
- Downloads the default quantized `General-v1.hpcmq` model (~87 MB).
- Adds `hpcm` to your user `PATH`, registers File Explorer thumbnails & right-click actions, and adds **HPCM** to the Start Menu.

**Updating:** Run the exact same PowerShell command again anytime, run `hpcm update` from any terminal, or click **Check Updates** in the HPCM app. Updates replace binaries in-place while keeping your models and settings intact.

You can also download standalone binaries, the MSIX package, and quantized model files directly from the [**Releases page**](https://github.com/JackB-4/hpcm-win/releases/latest).

---

## Features

- **Tiny footprint, zero heavy dependencies** — Complete native C++20 runtime is **1.2 MB** with no Python runtime or multi-GB GPU SDKs.
- **Native Windows Photos & File Explorer support** — Open `.hpcm` files directly in Windows Photos, Paint, Windows Photo Viewer, and other WIC-aware apps, with instant File Explorer thumbnails (<1 ms via embedded preview thumbnails) and right-click context menu actions.
- **Broad GPU acceleration** — Automatically uses native INT8 Tensor Core / DP4a acceleration on NVIDIA GPUs (via Windows' built-in display driver) and Direct3D 12 Shader Model 6.4 compute shaders on AMD and Intel discrete and integrated GPUs.
- **Fast on any 64-bit CPU** — Runs on every 64-bit Windows PC and automatically picks the fastest available SIMD instruction set at runtime (`AVX-512 VNNI`, `AVX-VNNI`, `AVX2`, `SSSE3`, or `SSE2`).
- **Cross-device compatible `.hpcm` files** — Files compressed on any GPU or CPU decode identically on any other GPU or CPU.
- **Warm background decoder** — Automatically keeps the model ready while browsing `.hpcm` images in Explorer or Photos, then frees GPU/system memory after 5 minutes of inactivity.
- **GUI & CLI included** — Drag-and-drop native Win32 desktop app alongside a scriptable command-line tool.

---

## Performance

Steady-state encode / decode times measured with the `General-v1` model (`HPCM_Large`, 89.7M parameters) on an **NVIDIA RTX 3070** and **AMD Ryzen 7 5800X (8C/16T)**:

| Resolution | NVIDIA RTX GPU *(CUDA)* | Direct3D 12 GPU *(AMD / Intel / iGPU)* | CPU *(AVX2, 16T)* |
|---|---|---|---|
| **512 × 512** | **20 ms** enc / **18 ms** dec | **35 ms** enc / **31 ms** dec | **318 ms** enc / **300 ms** dec |
| **1024 × 1024** | **77 ms** enc / **61 ms** dec | **134 ms** enc / **108 ms** dec | **1.28 s** enc / **1.22 s** dec |
| **1920 × 1080** | **184 ms** enc / **143 ms** dec | **306 ms** enc / **253 ms** dec | **3.28 s** enc / **3.30 s** dec |
| **3840 × 2160 (4K)** | **597 ms** enc / **464 ms** dec | **1.01 s** enc / **839 ms** dec | — |

- **Image quality:** ~34.6 dB PSNR at ~0.05 bpp on natural photographs (`General-v1`), within 0.03 dB of the unquantized FP32 model.
- **Windows WIC decode (`1920 × 1080`):** ~184 ms full decode via the warm background service; **<1 ms** for File Explorer thumbnails.
- **Modern VNNI CPUs:** Intel 12th Gen+ (`AVX-VNNI`) and AMD Ryzen 7000/9000 (`AVX-512 VNNI`) automatically accelerate CPU mode further with native INT8 dot-product instructions.

---

## Usage

### Desktop App & File Explorer

- **HPCM App:** Open **HPCM** from the Start Menu and drag-and-drop any PNG, JPG, WebP, BMP, TIFF, or `.hpcm` file to compress, decompress, switch models, or pick a GPU/CPU backend.
- **File Explorer:**
  - Right-click any image → **Compress to .hpcm**
  - Right-click any `.hpcm` file → **Convert to PNG**
  - Double-click or preview `.hpcm` files directly in Windows Photos, Paint, or any WIC-compatible viewer.

### Command Line (`hpcm`)

```powershell
# Compress an image (auto-selects the fastest GPU or CPU available)
hpcm encode photo.png
hpcm encode photo.jpg output.hpcm --no-thumb    # smallest possible file (omit Explorer preview thumb)

# Decompress back to PNG (or decode and open immediately)
hpcm decode output.hpcm
hpcm decode output.hpcm restored.png --open

# Select a specific backend
hpcm encode photo.png --cuda                    # NVIDIA GPU
hpcm encode photo.png --d3d12                   # Direct3D 12 GPU (AMD / Intel / NVIDIA)
hpcm encode photo.png --cpu                     # CPU (auto-detects best SIMD)

# Inspect file metadata (dimensions, bitrate, model)
hpcm info output.hpcm

# Benchmark your hardware
hpcm bench
hpcm bench photo.png --iters 5

# Manage background decoder service & updates
hpcm service status
hpcm update --check
hpcm update
```

### Models & Custom Checkpoints

HPCM embeds a 64-bit model identifier inside every `.hpcm` file, so you can keep multiple `.hpcmq` models in `%LOCALAPPDATA%\HPCM\models\` and the decoder will automatically select the matching one.

Pre-quantized models (`General-v1.hpcmq` and `Cat-FINAL.hpcmq`) are available on the [Releases page](https://github.com/JackB-4/hpcm-win/releases/latest). You can also convert any PyTorch `HPCM_Base` or `HPCM_Large` checkpoint from [LIC-HPCM](https://github.com/lyq133/LIC-HPCM):

```powershell
python tools/convert_hpcmq.py -i checkpoint.pth.tar -o "$env:LOCALAPPDATA\HPCM\models\MyModel.hpcmq" --name "MyModel"
```

---

## Hardware Support

| Hardware | Backend | Notes |
|---|---|---|
| **NVIDIA RTX 30 / 40 / 50 series** | CUDA INT8 Tensor Cores | Uses Windows' built-in `nvcuda.dll` (no CUDA Toolkit needed) |
| **NVIDIA GTX 10 / 16 / RTX 20 series** | CUDA INT8 DP4a | Automatic fallback via `nvcuda.dll` |
| **AMD Radeon (RDNA / Vega dGPU & iGPU)** | Direct3D 12 SM 6.4 | Built into Windows 10/11 |
| **Intel Arc, Iris Xe & UHD Graphics** | Direct3D 12 SM 6.4 | Built into Windows 10/11 |
| **AMD Ryzen 7000/9000, Intel AVX-512** | CPU AVX-512 VNNI | Automatic runtime detection |
| **Intel 12th–15th Gen / Core Ultra** | CPU AVX-VNNI | Automatic runtime detection |
| **AMD Ryzen 1000–5000, Intel 4th–11th Gen** | CPU AVX2 | Automatic runtime detection |
| **Older 64-bit x86 CPUs / VMs** | CPU SSSE3 / SSE2 | Runs on any 64-bit Windows CPU |

**Requirements:** Windows 10 (1903+) or Windows 11 (64-bit). For sandboxed Windows 11 Photos MSIX registration, Windows Developer Mode is recommended (classic WIC apps and File Explorer thumbnails work regardless).

---

## Building from Source

Requires **Visual Studio 2022 C++ Build Tools** and the **Windows 10/11 SDK** (`dxc.exe`, `makeappx.exe`, `signtool.exe`). No Python or CUDA Toolkit is needed to build the native binaries:

```powershell
git clone https://github.com/JackB-4/hpcm-win.git
cd hpcm-win
.\build.ps1 -SignMsix -PackageRelease
.\install.ps1 -LocalBuildDir .\build -Force
```

## Uninstall

```powershell
irm https://raw.githubusercontent.com/JackB-4/hpcm-win/main/uninstall.ps1 | iex
```

Add `-RemoveModels` if you also want to delete downloaded `.hpcmq` model files.

---

## Attribution & License

Built on the **LIC-HPCM** neural image compression architecture:
- Paper: *Learned Image Compression with Hierarchical Progressive Context Modeling* (ICCV 2025) — Yuqi Li, Haotian Zhang, Li Li, Dong Liu ([arXiv:2507.19125](https://arxiv.org/abs/2507.19125))
- Reference implementation: [lyq133/LIC-HPCM](https://github.com/lyq133/LIC-HPCM)

Licensed under the [MIT License](LICENSE).

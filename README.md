# HPCM Win v2

**Ultra-lightweight native Windows neural image codec** built on **LIC-HPCM** (*Hierarchical Progressive Context Modeling*, ICCV 2025) — rewritten from scratch in **C++20, AVX2 SIMD, and Direct3D 12 HLSL Shader Model 6.4**.

- **Zero Python, zero PyTorch, zero CUDA install** — entire native runtime (engine DLL, Windows WIC codec, Explorer thumbnail provider, warm background service, CLI, and GUI) is **615 KB** (vs **461 MB** in v1 — **750× smaller**).
- **Sub-second GPU encode & decode** on **NVIDIA, AMD, and Intel GPUs** via native Direct3D 12 SM 6.4 compute shaders (built into Windows 10/11), plus a hand-tuned **AVX2 `vpmaddubsw` CPU backend**.
- **100% bit-exact CPU ↔ GPU cross-device compatibility** — encode on GPU and decode on CPU (or vice versa) with zero rANS desync (`0.000 dB` delta even at 1080p!).
- **Native Windows Photo App & Explorer integration** — includes a Windows Imaging Component (**WIC**) codec (`hpcm_wic.dll`), **MSIX Windows Image Extension**, Explorer `IThumbnailProvider`, embedded instant preview thumbnails, and a warm auto-sleeping background service (`hpcm_svc.exe`).

---

## One-Line Install & Over-The-Air Updates (PowerShell)

```powershell
irm https://raw.githubusercontent.com/JackB-4/hpcm-win/main/install.ps1 | iex
```

- **First run:** Downloads the ~550 KB native runtime + quantized `General-v1.hpcmq` (~87 MB, 4× smaller than FP32), adds `hpcm` to your `PATH`, registers the Windows WIC codec, Explorer thumbnails, right-click context menu, Start Menu GUI app, and MSIX Windows Image Extension, and starts the auto-sleeping warm service.
- **Run it again anytime to update:** Running the exact same one-liner detects your installed version (`%LOCALAPPDATA%\HPCM\version.txt`), compares it against the latest GitHub Release, gracefully hot-swaps updated binaries in-place while preserving all models & settings, or reports `Already up to date`.
- **Built-in OTA CLI & GUI updater:** You can also run `hpcm update` (or `hpcm update --check`) from any terminal, or click **Check Updates** inside the HPCM GUI app.

---

## Benchmarks (HPCM_Large `General-v1` — 89.7M Params)

Measured on **RTX 3070** + **Ryzen 7 5800X (8C/16T)** against the original PyTorch FP32 reference (`LIC-HPCM`):

### Speed & Size

| Metric / Resolution | PyTorch FP32 (v1) | **HPCM v2 Native** | Improvement |
|---|---|---|---|
| **Runtime / Installer Size** | 461.5 MB (CPU) / ~2.8 GB (CUDA) | **615 KB** (548 KB zip) | **750× smaller** |
| **Model Weights (`HPCM_Large`)** | 342.4 MiB (FP32 `.pth.tar`) | **87.35 MB** (`.hpcmq`) | **3.92× smaller** |
| **GPU `512×512` (enc / dec)** | 100.4 ms / 88.7 ms (CUDA) | **60.5 ms / 60.1 ms** (D3D12) | **1.48–1.66× faster** (no CUDA) |
| **GPU `768×512` (enc / dec)** | 159.9 ms / 113.0 ms (CUDA) | **90.4 ms / 80.2 ms** (D3D12) | **1.41–1.77× faster** |
| **GPU `1024×1024` (enc / dec)** | 289.8 ms / 266.0 ms (CUDA) | **223.2 ms / 189.9 ms** (D3D12) | **1.30–1.40× faster** |
| **GPU `1920×1080` (enc / dec)** | 659.4 ms / 616.9 ms (CUDA) | **509.1 ms / 450.4 ms** (D3D12) | **1.30–1.37× faster (<0.5s!)** |
| **CPU `512×512` (enc / dec)** | 1,239 ms / 1,162 ms | **555.8 ms / 523.3 ms** (AVX2) | **2.22× faster (<0.6s!)** |
| **CPU `768×512` (enc / dec)** | 1,744 ms / 1,747 ms | **922.2 ms / 797.0 ms** (AVX2) | **2.19× faster (<0.8s!)** |
| **CPU `1024×1024` (enc / dec)** | 4,808 ms / 4,983 ms | **2,293 ms / 2,336 ms** (AVX2) | **2.13× faster** |
| **Explorer Thumbnail** | N/A | **0.27 ms** (embedded preview) | Instant folders |

### Quality Preservation & Cross-Device Exactness

| Model (`HPCM_Large`) | FP32 Reference (PSNR / BPP) | **HPCM v2 Quantized (PSNR / BPP)** | Delta |
|---|---|---|---|
| `General-v1` (real photos) | 34.647 dB / 0.04898 bpp | **34.618 dB / 0.04969 bpp** | **-0.029 dB, +1.4% bpp** |
| `Cat-FINAL` (real photos) | 32.951 dB / 0.05494 bpp | **32.849 dB / 0.05493 bpp** | **-0.102 dB, -0.02% bpp** |

**Verified CPU ↔ GPU Cross-Device Parity (GPU-encoded `.hpcm` decoded on both GPU & CPU):**
- `1024×1024`: GPU→GPU **40.225 dB** vs GPU→CPU **40.225 dB** (max pixel diff `1/255`, 0 rANS desyncs)
- `1920×1080`: GPU→GPU **39.638 dB** vs GPU→CPU **39.638 dB** (max pixel diff `1/255`, 0 rANS desyncs)

---

## Windows Photos & File Explorer Integration

HPCM v2 integrates natively into the Windows imaging stack so `.hpcm` behaves like JPEG/PNG/WebP:

1. **Windows Imaging Component Codec (`hpcm_wic.dll`)** — Implements `IWICBitmapDecoder` & `IWICBitmapFrameDecode` registered under `CATID_WICBitmapDecoders` with magic-byte matching (`HPCMBIT2`). Works automatically in WIC-aware apps (Paint, Windows Photo Viewer, WPF/WinUI/.NET apps, IrfanView, FastStone, QuickLook).
2. **MSIX Windows Image Extension (`HPCMImageExtension.msix`)** — Packages the COM surrogate and `com.microsoft.imaging.decoder` `AppExtension` so sandboxed **Windows 11 Photos** can discover `.hpcm` natively (registered automatically by `install.ps1` when Developer Mode is enabled).
3. **Instant File Explorer Thumbnails (`IThumbnailProvider`)** — `.hpcm` v2 optionally embeds a tiny ~2–3 KB preview thumbnail in its 88-byte binary header (`--no-thumb` disables it for absolute minimum size). Explorer renders folders of hundreds of `.hpcm` photos in **<1 ms per thumbnail**, and falls back seamlessly to full neural decoding if no thumbnail is embedded.
4. **Warm Background Codec Service (`hpcm_svc.exe`)** — Automatically starts on demand and communicates over a local AppContainer-accessible Named Pipe + Shared Memory section, keeping quantized weights warm in VRAM while browsing photos and automatically unloading VRAM after 5 minutes of inactivity.
5. **Explorer Right-Click Context Menu** — Right-click any image → **Compress to .hpcm (HPCM v2)**; right-click any `.hpcm` → **Convert to PNG (HPCM)**.

---

## Usage

### CLI (`hpcm`)

```powershell
# Compress an image (uses GPU automatically, falls back to AVX2 CPU)
hpcm encode photo.png
hpcm encode photo.jpg out.hpcm --no-thumb          # minimum file size (no preview thumb)
hpcm encode photo.png out.hpcm --cpu               # force AVX2 CPU

# Decode back to PNG (or decode & open immediately)
hpcm decode out.hpcm
hpcm decode out.hpcm decoded.png --open

# Inspect .hpcm header instantly (without loading neural weights)
hpcm info out.hpcm

# Benchmark your GPU & CPU
hpcm bench --gpu
hpcm bench --cpu

# Warm background service control
hpcm service status
hpcm service start
hpcm service stop

# Over-the-air updates
hpcm update --check
hpcm update
```

### Native GUI (`hpcm_gui.exe`)

Launch **HPCM** from the Start Menu (only 76 KB, native Win32, DPI-aware). Drag and drop any PNG/JPG/WebP/BMP/TIFF or `.hpcm` file onto the window to encode, decode, switch models/devices, or check for OTA updates.

### Converting Your Own PyTorch Checkpoints (`.pth.tar` → `.hpcmq`)

Any `HPCM_Base` or `HPCM_Large` checkpoint from [LIC-HPCM](https://github.com/lyq133/LIC-HPCM) converts cleanly to `.hpcmq`:

```powershell
python tools/convert_hpcmq.py -i path\to\checkpoint.pth.tar -o "$env:LOCALAPPDATA\HPCM\models\MyModel.hpcmq" --name "MyModel"
```

The decoder identifies models automatically via a 64-bit weight hash embedded in every `.hpcm` v2 header — drop multiple `.hpcmq` files into `%LOCALAPPDATA%\HPCM\models\` and HPCM selects the right one automatically.

---

## How the Optimization Works

1. **Zero-Saturation `W7 × A8` Integer Quantization:** 99.88% of weights (`1×1` convs, `conv2x2_down`, `deconv2x2_up`, `pconv3x3`) are quantized per-output-channel to signed `[-64, 64]` (`int8`), paired with dynamic per-pixel asymmetric `uint8 [0, 255]` activations (capturing full 8-bit precision after `LeakyReLU`). Because `255 × 64 × 2 = 32,640 < 32,767`, x86 AVX2 `_mm256_maddubs_epi16` **mathematically can never saturate**, delivering **1.85+ TOPS** on an 8-core Ryzen 7 5800X while producing **100% bit-identical `int32` accumulators** with Direct3D 12 SM 6.4 `dot4add_i8packed` (**28.7 TOPS** on RTX 3070).
2. **Zero-Division Cross-Device Determinism:** Hardware float division (`1/x`) can vary by 1 ULP between x86 `vdivss` and GPU SFUs, which in autoregressive learned compression causes rANS desynchronization. HPCM v2 eliminates float division across the entire entropy network using a 16-bucket mantissa/exponent scale LUT (`det_quant_scales`), Newton-Raphson `det_rcpf`, Cody-Waite polynomial `det_expf`, and non-contracted IEEE epilogues — guaranteeing identical probability bins across CPU and GPU.
3. **Zero-Allocation Architecture & O(1) LUT rANS:** Replaces PyTorch's periodic checkerboard mask allocations and `torch.stack`/`sum` loops with direct closed-form index math, uses L3-cache row-stripping (keeping VRAM < 250 MB even at 4K), embeds all 14 precompiled DXIL shaders directly into `hpcm_core.dll` (~80 KB, zero runtime shader compile), and replaces `unbounded_rans`'s linear CDF scan with a 256-bucket O(1) LUT + precomputed reciprocal multipliers.

---

## Build From Source

Requires **Visual Studio 2022 C++ Build Tools** and **Windows 10/11 SDK** (includes `dxc.exe`, `makeappx.exe`, `signtool.exe`):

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

*(Pass `-RemoveModels` if you also want to delete downloaded `.hpcmq` models.)*

---

## Attribution & License

Built on the **LIC-HPCM** neural image compression architecture:
- Repository: https://github.com/lyq133/LIC-HPCM
- Paper: *Learned Image Compression with Hierarchical Progressive Context Modeling* (ICCV 2025) — Yuqi Li, Haotian Zhang, Li Li, Dong Liu ([arXiv:2507.19125](https://arxiv.org/abs/2507.19125))

Legacy v1 Python/PyTorch reference code is archived under `legacy-v1/`. Retained under the upstream [MIT License](LICENSE).

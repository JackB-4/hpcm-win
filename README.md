# HPCM Win v2.1

**Ultra-lightweight native Windows neural image codec** built on **LIC-HPCM** (*Hierarchical Progressive Context Modeling*, ICCV 2025) — engineered in **C++20, embedded NVIDIA CUDA PTX, universal Direct3D 12 HLSL SM 6.4, and 5-tier runtime-dispatched x86-64 SIMD**.

- **Zero Python, zero PyTorch, zero CUDA Toolkit install** — the entire native runtime (engine DLL with all 8 GPU & CPU backends, Windows WIC codec, Explorer thumbnail provider, warm background service, CLI, and Win32 GUI) is **1.15 MB** (vs **461 MB CPU / 2.8 GB CUDA** in v1 — **400×–2,400× smaller**).
- **Sub-0.5s 4K GPU decode & 18 ms 512×512 decode on NVIDIA** — dynamically loads built-in `nvcuda.dll` with compressed embedded PTX kernels (**INT8 `mma.m16n8k32` Tensor Cores + `cp.async`** on RTX 30xx/40xx/50xx, automatic **INT8 DP4a** on GTX 10xx/16xx/RTX 20xx).
- **Universal AMD & Intel discrete + integrated GPU acceleration** — hyper-optimized **Direct3D 12 HLSL SM 6.4** compute shaders (built into Windows 10/11) with wave-size-agnostic reductions (SIMD8/16/32/64), UMA/iGPU-aware tiling, FP16 transform buffers, and overlapped GPU/CPU entropy execution — matching bare-metal CUDA DP4a throughput!
- **Universal 5-tier x86-64 CPU acceleration** — compiles host code to baseline x64 SSE2 so it runs crash-free on every 64-bit Windows CPU since 2003, while dynamically dispatching via CPUID to **AVX-512 VNNI** (AMD Zen 4/5, Intel AVX-512), **VEX AVX-VNNI** (Intel 12th–15th Gen / Core Ultra), **AVX2** (Zen 1/2/3, Intel 4th–11th Gen), **SSSE3** (Core 2 / Sandy / Ivy Bridge / Pentium / Celeron / Atom / VMs), or **SSE2**.
- **100% bit-exact cross-device compatibility** — encode on any GPU or CPU backend (CUDA TC, CUDA DP4a, D3D12 dGPU/iGPU, AVX-512/VNNI/AVX2/SSSE3/SSE2) and decode on any other with **0 rANS desyncs** and **0.00 dB delta**.
- **Native Windows Photos & File Explorer integration** — includes a Windows Imaging Component (**WIC**) codec (`hpcm_wic.dll`), **MSIX Windows Image Extension**, Explorer `IThumbnailProvider`, embedded instant preview thumbnails, and a warm auto-sleeping background service (`hpcm_svc.exe`).

---

## One-Line Install & Over-The-Air Updates (PowerShell)

```powershell
irm https://raw.githubusercontent.com/JackB-4/hpcm-win/main/install.ps1 | iex
```

- **First run:** Downloads the ~1.4 MB native runtime + quantized `General-v1.hpcmq` (~87 MB, 4× smaller than FP32), adds `hpcm` to your `PATH`, registers the Windows WIC codec, Explorer thumbnails, right-click context menu, Start Menu GUI app, and MSIX Windows Image Extension, and starts the auto-sleeping warm service.
- **Run it again anytime to update:** Running the exact same one-liner checks your installed version (`%LOCALAPPDATA%\HPCM\version.txt`) against the latest GitHub Release, gracefully hot-swaps updated binaries in-place while preserving all models & settings, or reports `Already up to date`.
- **Built-in OTA CLI & GUI updater:** Run `hpcm update` (or `hpcm update --check`) from any terminal, or click **Check Updates** inside the HPCM GUI app.

---

## Benchmarks (HPCM_Large `General-v1` — 89.7M Params)

Steady-state warm timings measured on **RTX 3070** + **Ryzen 7 5800X (8C/16T)** against the original PyTorch FP32 reference (`LIC-HPCM`) and HPCM v2.0:

### GPU & CPU Speed (Encode / Decode)

| Resolution | PyTorch FP32 (v1) | HPCM v2.0 (D3D12) | **HPCM v2.1 CUDA TC** *(RTX 30/40/50)* | **HPCM v2.1 CUDA DP4a** *(GTX 10/16/RTX 20)* | **HPCM v2.1 D3D12 SM6.4** *(AMD / Intel / iGPU)* | **HPCM v2.1 CPU AVX2** *(5800X 16T)* |
|---|---|---|---|---|---|---|
| **`512×512`** | 100.4 / 88.7 ms | 60.5 / 60.1 ms | **19.9 / 18.3 ms** | **34.8 / 32.9 ms** | **34.6 / 31.4 ms** | **318 / 300 ms** *(vs 1,239 ms v1)* |
| **`768×512`** | 159.9 / 113.0 ms | 90.4 / 80.2 ms | **35.6 / 27.2 ms** | **55.9 / 47.4 ms** | **57.2 / 46.7 ms** | **469.5 / 453.8 ms** *(vs 1,744 ms v1)* |
| **`1024×1024`** | 289.8 / 266.0 ms | 223.2 / 189.9 ms | **77.0 / 61.4 ms** | **129.2 / 111.8 ms** | **134.3 / 108.2 ms** | **1,277 / 1,215 ms** *(vs 4,808 ms v1)* |
| **`1920×1080`** | 659.4 / 616.9 ms | 509.1 / 450.4 ms | **183.8 / 143.4 ms** | **302.8 / 260.5 ms** | **306.4 / 252.7 ms** | **3,275 / 3,298 ms** *(vs 5,489 ms v2.0)* |
| **`3840×2160` (4K)** | ~2,600 / ~2,450 ms | ~1,643 / ~1,505 ms | **597.2 / 464.3 ms** | **995.4 / 857.3 ms** | **1,011 / 838.6 ms** | — |

- **Speedup vs PyTorch FP32 (v1):** **3.6×–5.3× faster on NVIDIA GPU** (with zero CUDA Toolkit!), **1.6×–2.6× faster on D3D12 (AMD/Intel/iGPU)**, and **3.8×–4.1× faster on AVX2 CPU** (plus another **2×–3.5×** automatically on AVX-VNNI / AVX-512 VNNI CPUs!).
- **Older non-AVX2 CPU fallback (`512×512`):** **588 / 625 ms** on SSSE3 (2006+ CPUs), **1,067 / 1,038 ms** on universal SSE2 (2003+ CPUs).
- **Footprint:** **1.15 MB** total native runtime (`hpcm_core.dll` 875 KB + `hpcm_wic.dll` 76 KB + `hpcm_svc.exe` 62 KB + `hpcm.exe` 93 KB + `hpcm_gui.exe` 77 KB) + **87.35 MB** quantized `.hpcmq` model (3.92× smaller than 342 MiB FP32).
- **Explorer Thumbnails:** **0.27 ms** per image via embedded preview thumbnail.

### Quality Preservation & 7-Backend Cross-Device Parity

| Model (`HPCM_Large`) | FP32 Reference (PSNR / BPP) | **HPCM v2.1 Quantized (PSNR / BPP)** | Delta |
|---|---|---|---|
| `General-v1` (real photos) | 34.647 dB / 0.04898 bpp | **34.618 dB / 0.04969 bpp** | **-0.029 dB, +1.4% bpp** |
| `Cat-FINAL` (real photos) | 32.951 dB / 0.05494 bpp | **32.849 dB / 0.05493 bpp** | **-0.102 dB, -0.02% bpp** |

Every `.hpcm` v2 bitstream is **100% interchangeable** across **CUDA SM80 TC ↔ CUDA SM61 DP4a ↔ D3D12 dGPU ↔ D3D12 iGPU ↔ CPU AVX-512 / AVX-VNNI / AVX2 / SSSE3 / SSE2** (`0.00 dB` decode delta, 0 rANS desyncs verified across all 28 cross-device pairs on `General-v1` and `Cat-FINAL`).

---

## Windows Photos & File Explorer Integration

HPCM v2.1 integrates natively into the Windows imaging stack so `.hpcm` behaves like JPEG/PNG/WebP:

1. **Windows Imaging Component Codec (`hpcm_wic.dll`)** — Implements `IWICBitmapDecoder` & `IWICBitmapFrameDecode` registered under `CATID_WICBitmapDecoders` with magic-byte matching (`HPCMBIT2`). Works automatically in WIC-aware apps (Paint, Windows Photo Viewer, WPF/WinUI/.NET apps, IrfanView, FastStone, QuickLook).
2. **MSIX Windows Image Extension (`HPCMImageExtension.msix`)** — Packages the COM surrogate and `com.microsoft.imaging.decoder` `AppExtension` so sandboxed **Windows 11 Photos** can discover `.hpcm` natively (registered automatically by `install.ps1` when Developer Mode is enabled).
3. **Instant File Explorer Thumbnails (`IThumbnailProvider`)** — `.hpcm` v2 optionally embeds a tiny ~2–3 KB preview thumbnail in its 88-byte binary header (`--no-thumb` disables it for absolute minimum size). Explorer renders folders of hundreds of `.hpcm` photos in **<1 ms per thumbnail**, and falls back seamlessly to full neural decoding if no thumbnail is embedded.
4. **Warm Background Codec Service (`hpcm_svc.exe`)** — Automatically starts on demand and communicates over a local AppContainer-accessible Named Pipe + Shared Memory section, keeping quantized weights warm in VRAM while browsing photos and automatically unloading VRAM after 5 minutes of inactivity.
5. **Explorer Right-Click Context Menu** — Right-click any image → **Compress to .hpcm (HPCM v2)**; right-click any `.hpcm` → **Convert to PNG (HPCM)**.

---

## Usage

### CLI (`hpcm`)

```powershell
# Compress an image (auto-selects CUDA PTX -> D3D12 SM6.4 -> Multi-ISA CPU)
hpcm encode photo.png
hpcm encode photo.jpg out.hpcm --no-thumb          # minimum file size (no preview thumb)
hpcm encode photo.png out.hpcm --cuda              # force NVIDIA CUDA PTX
hpcm encode photo.png out.hpcm --d3d12             # force Direct3D 12 (AMD/Intel/NVIDIA)
hpcm encode photo.png out.hpcm --cpu               # force CPU (auto AVX-512/VNNI/AVX2/SSSE3/SSE2)

# Decode back to PNG (or decode & open immediately)
hpcm decode out.hpcm
hpcm decode out.hpcm decoded.png --open

# Inspect .hpcm header instantly (without loading neural weights)
hpcm info out.hpcm

# Benchmark your GPU & CPU (512x512 through 4K)
hpcm bench --gpu
hpcm bench --d3d12
hpcm bench --cpu
hpcm bench photo.png --gpu --iters 5

# Warm background service control
hpcm service status
hpcm service start
hpcm service stop

# Over-the-air updates
hpcm update --check
hpcm update
```

### Native GUI (`hpcm_gui.exe`)

Launch **HPCM** from the Start Menu (only 77 KB, native Win32, DPI-aware). Drag and drop any PNG/JPG/WebP/BMP/TIFF or `.hpcm` file onto the window to encode, decode, switch models or backends (`Auto`, `GPU Auto`, `CUDA PTX`, `D3D12`, `CPU`), or check for OTA updates.

### Converting Your Own PyTorch Checkpoints (`.pth.tar` → `.hpcmq`)

Any `HPCM_Base` or `HPCM_Large` checkpoint from [LIC-HPCM](https://github.com/lyq133/LIC-HPCM) converts cleanly to `.hpcmq`:

```powershell
python tools/convert_hpcmq.py -i path\to\checkpoint.pth.tar -o "$env:LOCALAPPDATA\HPCM\models\MyModel.hpcmq" --name "MyModel"
```

The decoder identifies models automatically via a 64-bit weight hash embedded in every `.hpcm` v2 header — drop multiple `.hpcmq` files into `%LOCALAPPDATA%\HPCM\models\` and HPCM selects the right one automatically.

---

## How the Optimization Works

1. **Zero-Bloat NVIDIA INT8 Tensor Core PTX (`nvcuda.dll`):** Precompiled PTX kernels (~319 KB XPRESS_HUFF-compressed inside `hpcm_core.dll`, decompressed via Windows' built-in `ntdll.dll`) run **3-stage `cp.async` + XOR-swizzled SMEM + `ldmatrix.x4` + `mma.sync.aligned.m16n8k32` INT8 Tensor Cores** (~95–107 TOPS on RTX 3070) on SM 8.0+ GPUs and **DP4a** on SM 6.1+ GPUs — zero CUDA Toolkit install required.
2. **Hyper-Optimized Universal Direct3D 12 SM 6.4 (AMD / Intel dGPU & iGPU):** 21 embedded DXIL compute shaders using 128-bit `ByteAddressBuffer` loads/stores, register-prefetched 128×128 & low-LDS 64×64 INT8 `dot4add_i8packed` GEMM, wave-size-agnostic `WaveActiveMin/Max` (SIMD8/16/32/64), 8-pixel sliding-window `DWConv3x3(960)`, fused FP16 (IEEE RNE) transforms in `g_a`/`g_s`, 100% GPU HPCM scale transitions, and dual-allocator overlapped GPU `cross_attn` + CPU rANS execution.
3. **5-Tier Zero-Spill Multi-ISA CPU Engine:** Zero-saturation `W7 × A8` integer quantization (`255 × 64 × 2 = 32,640 < 32,767`) runs across **AVX-512 VNNI** (`4×4` 512-bit `vpdpbusd`), **VEX AVX-VNNI** (`3×4` 256-bit `vpdpbusd`), **AVX2** (`2×4` zero-spill `vpmaddubsw`, **1.85+ TOPS** on Ryzen 7 5800X), **SSSE3** (`pmaddubsw`), and universal **SSE2** — paired with L2-cache-resident single-barrier strip fusion (`DWConvRB`, `PConvRB`, `Conv2x2`, `Deconv2x2`), 8-wide AVX2 bit-exact `CrossAttentionCell`, and hybrid spin-park threading.
4. **Zero-Division Cross-Device Determinism & Branchless O(1) rANS:** Eliminates float division across the entire entropy network via a 16-bucket mantissa/exponent scale LUT (`det_quant_scales`), Newton-Raphson `det_rcpf`, Cody-Waite polynomial `det_expf`, and non-contracted IEEE epilogues, paired with branchless binary-search scale lookup and 256-bucket O(1) LUT rANS.

---

## Build From Source

Requires **Visual Studio 2022 C++ Build Tools** and **Windows 10/11 SDK** (includes `dxc.exe`, `makeappx.exe`, `signtool.exe`) — **no CUDA Toolkit or Python required** (PTX kernels are precompiled in `native/core/cuda/hpcm_kernels_ptx.h`):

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

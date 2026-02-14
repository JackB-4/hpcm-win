# HPCM Win

HPCM Win is a native-feeling Windows desktop tool for neural image compression.

It encodes common images into `.hpcm` bitstreams and decodes `.hpcm` back to viewable images, with Explorer right-click integration for everyday use.

This app is built on the **LIC-HPCM** codec from the official repository:
- https://github.com/lyq133/LIC-HPCM

The underlying compression algorithm is **Hierarchical Progressive Context Modeling (HPCM)** from:
- *Learned Image Compression with Hierarchical Progressive Context Modeling* (ICCV 2025)
- Authors: **Yuqi Li, Haotian Zhang, Li Li, Dong Liu**
- arXiv: https://arxiv.org/abs/2507.19125

## What This Repo Contains
- `hpcm_tool.py`: tabbed desktop app (`Encode`, `Decode`, `Settings`)
- `src/`: minimal HPCM model + entropy coding runtime needed by the app
- `installer/HPCMTool.iss`: Inno Setup installer definition
- `build_windows_app.ps1`: PyInstaller build script
- `make_installer.ps1`: installer build script (`cpu` or `cuda`)
- `prepare_cpu_venv.ps1`: creates a CPU-only build venv
- `release/HPCMTool-Setup-CPU.exe`: prebuilt CPU installer (release artifact)

## Main Features
- Encode common image formats to `.hpcm`
- Decode `.hpcm` back to PNG and open it automatically
- Explorer integration:
  - open `.hpcm` -> decode + view
  - right-click images -> `Compress with HPCM Tool`
- Persistent settings:
  - default model
  - default checkpoint
  - CPU/CUDA preference
  - checkpoint import management
- Detailed error popups with exact failure reason

## Install (CPU Release)
1. Run `release/HPCMTool-Setup-CPU.exe`
2. Complete installer steps
3. Launch `HPCM Tool` from Start Menu
4. In `Settings`, confirm default checkpoint/model

## Usage
### Encode
1. Open `Encode` tab
2. Pick an input image (`png/jpg/jpeg/webp/bmp/tif/tiff`)
3. Choose model/checkpoint
4. Save output as `.hpcm`

### Decode
1. Open `Decode` tab
2. Select `.hpcm`
3. Click `Decode and Open` or `Decode and Save PNG`

### Explorer Shortcuts
- Double-click `.hpcm`: decodes to temp PNG and opens viewer
- Right-click image -> `Compress with HPCM Tool`: opens app preloaded with that image

## Checkpoint Notes
- Decoding requires the checkpoint weights used for encoding.
- This release bundles one default `epoch_best.pth.tar` checkpoint.
- If you receive `.hpcm` made with a different checkpoint, import that checkpoint in `Settings`.

## CPU vs CUDA Compatibility
- CPU and CUDA builds can decode each other's `.hpcm` files.
- Bitstream format is checkpoint/model dependent, not device dependent.

## Build From Source
### CPU build
```powershell
.\prepare_cpu_venv.ps1
.\make_installer.ps1 -Flavor cpu
```

### CUDA build
```powershell
.\make_installer.ps1 -Flavor cuda
```

Output installers are written to `installer/dist/`.

## License
This repository includes code derived from LIC-HPCM and retains the upstream `LICENSE`.

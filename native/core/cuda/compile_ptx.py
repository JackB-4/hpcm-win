"""
Build-time CUDA C++ -> embedded XPRESS_HUFF-compressed PTX header generator for HPCM v2.1+.
Splits common kernels (compiled once for sm_61+) from GEMM kernels (sm_80 Tensor Core + sm_61 DP4a)
so the embedded PTX adds <120 KB to hpcm_core.dll with ZERO runtime CUDA Toolkit dependencies!
"""
import ctypes
import glob
import os
import re

def find_nvrtc():
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if not d or not os.path.isdir(d):
            continue
        for pat in ("nvrtc64_12*.dll", "nvrtc64_11*.dll"):
            hits = glob.glob(os.path.join(d, pat))
            if hits:
                return d, hits[0]
    try:
        import torch
        tlib = os.path.join(os.path.dirname(torch.__file__), "lib")
        for pat in ("nvrtc64_12*.dll", "nvrtc64_11*.dll"):
            hits = [h for h in glob.glob(os.path.join(tlib, pat)) if ".alt." not in h]
            if hits:
                return tlib, hits[0]
    except Exception:
        pass
    raise RuntimeError("Could not locate nvrtc64_*.dll")

def strip_ptx(raw: bytes) -> bytes:
    txt = raw.decode("ascii", errors="ignore").rstrip("\x00")
    out_lines = []
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.startswith("//"):
            continue
        # Remove inline trailing comments
        idx = s.find("//")
        if idx >= 0:
            s = s[:idx].rstrip()
        if s:
            out_lines.append(s)
    return ("\n".join(out_lines) + "\n\x00").encode("ascii")

def xpress_huff_compress(raw: bytes) -> bytes:
    # Use documented public Windows Compression API (Cabinet.dll / compressapi.h)
    cabinet = ctypes.WinDLL("cabinet.dll")
    COMPRESS_ALGORITHM_XPRESS_HUFF = 4
    h_comp = ctypes.c_void_p()
    assert cabinet.CreateCompressor(COMPRESS_ALGORITHM_XPRESS_HUFF, None, ctypes.byref(h_comp)), "CreateCompressor failed"
    try:
        comp_sz = ctypes.c_size_t(0)
        cabinet.Compress(h_comp, raw, len(raw), None, 0, ctypes.byref(comp_sz))
        assert comp_sz.value > 0, "Compress size query failed"
        out = ctypes.create_string_buffer(comp_sz.value)
        final_sz = ctypes.c_size_t(0)
        ok = cabinet.Compress(h_comp, raw, len(raw), out, comp_sz.value, ctypes.byref(final_sz))
        assert ok, "Cabinet Compress failed"
        comp = out.raw[:final_sz.value]
    finally:
        cabinet.CloseCompressor(h_comp)

    # Verify round-trip decompression via public Cabinet.dll CreateDecompressor/Decompress
    h_dec = ctypes.c_void_p()
    assert cabinet.CreateDecompressor(COMPRESS_ALGORITHM_XPRESS_HUFF, None, ctypes.byref(h_dec)), "CreateDecompressor failed"
    try:
        decomp = ctypes.create_string_buffer(len(raw))
        dec_sz = ctypes.c_size_t(0)
        ok = cabinet.Decompress(h_dec, comp, len(comp), decomp, len(raw), ctypes.byref(dec_sz))
        assert ok and dec_sz.value == len(raw) and decomp.raw == raw, "Cabinet round-trip verify failed"
    finally:
        cabinet.CloseDecompressor(h_dec)
    return comp

def compile_variant(nvrtc, cu_src: bytes, arch: str, defines: list[str]) -> bytes:
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), cu_src, b"hpcm_kernels.cu", 0, None, None) == 0
    opt_list = [f"--gpu-architecture={arch}".encode(), b"--fmad=false"] + [f"-D{d}".encode() for d in defines]
    opts = (ctypes.c_char_p * len(opt_list))(*opt_list)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opt_list), opts)

    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    if log_sz.value > 1:
        log = ctypes.create_string_buffer(log_sz.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        print(f"[{arch} {defines}] NVRTC log:\n{log.value.decode(errors='replace')}")
    if rc != 0:
        raise RuntimeError(f"nvrtcCompileProgram({arch}) failed: {rc}")

    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return strip_ptx(ptx.raw)

def fmt_c_array(name: str, data: bytes, raw_len: int) -> str:
    lines = [
        f"static constexpr size_t {name}_raw_size = {raw_len};",
        f"static constexpr size_t {name}_comp_size = {len(data)};",
        f"static const uint8_t {name}_comp[{len(data)}] = {{",
    ]
    for i in range(0, len(data), 20):
        chunk = data[i:i+20]
        lines.append("    " + ",".join(f"0x{b:02x}" for b in chunk) + ",")
    lines.append("};")
    return "\n".join(lines)

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    cu_path = os.path.join(here, "hpcm_kernels.cu")
    out_path = os.path.join(here, "hpcm_kernels_ptx.h")

    with open(cu_path, "rb") as f:
        cu_src = f.read()

    dll_dir, nvrtc_path = find_nvrtc()
    os.add_dll_directory(dll_dir)
    nvrtc = ctypes.CDLL(nvrtc_path)
    print(f"Using NVRTC: {nvrtc_path}")

    p_common = compile_variant(nvrtc, cu_src, "compute_61", ["HPCM_ONLY_COMMON=1"])
    c_common = xpress_huff_compress(p_common)
    print(f"  common_sm61:    {len(p_common):,} B stripped -> {len(c_common):,} B XPRESS_HUFF")

    p_gemm80 = compile_variant(nvrtc, cu_src, "compute_80", ["HPCM_ONLY_GEMM=1", "HPCM_SM80=1"])
    c_gemm80 = xpress_huff_compress(p_gemm80)
    print(f"  gemm_sm80 (TC): {len(p_gemm80):,} B stripped -> {len(c_gemm80):,} B XPRESS_HUFF")

    p_gemm61 = compile_variant(nvrtc, cu_src, "compute_61", ["HPCM_ONLY_GEMM=1"])
    c_gemm61 = xpress_huff_compress(p_gemm61)
    print(f"  gemm_sm61(DP4): {len(p_gemm61):,} B stripped -> {len(c_gemm61):,} B XPRESS_HUFF")

    total = len(c_common) + len(c_gemm80) + len(c_gemm61)
    hdr = (
        "#pragma once\n"
        "// Auto-generated by native/core/cuda/compile_ptx.py — DO NOT EDIT MANUALLY.\n"
        "// XPRESS_HUFF-compressed PTX (decompressed via public Windows Cabinet.dll Compression API).\n"
        "#include <cstdint>\n"
        "#include <cstddef>\n\n"
        "namespace hpcm_ptx {\n\n"
        + fmt_c_array("ptx_common",    c_common, len(p_common)) + "\n\n"
        + fmt_c_array("ptx_gemm_sm80", c_gemm80, len(p_gemm80)) + "\n\n"
        + fmt_c_array("ptx_gemm_sm61", c_gemm61, len(p_gemm61)) + "\n\n"
        "} // namespace hpcm_ptx\n"
    )
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(hdr)
    print(f"Wrote {out_path} (TOTAL embedded compressed PTX: {total/1024:.1f} KB!!)")

if __name__ == "__main__":
    main()

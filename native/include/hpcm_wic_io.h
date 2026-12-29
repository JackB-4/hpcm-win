#pragma once
// Zero-dependency image I/O using Windows Imaging Component (windowscodecs.dll built into Windows).
// Reads PNG, JPG, BMP, TIFF, WebP, GIF, HEIC, AVIF -> RGB8; writes RGBA8 -> PNG; encodes small JPEG thumbnails.

#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace hpcm {

inline std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), w.data(), n);
    return w;
}

inline std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

struct ScopedComInit {
    HRESULT hr;
    ScopedComInit() : hr(CoInitializeEx(nullptr, COINIT_MULTITHREADED)) {}
    ~ScopedComInit() { if (SUCCEEDED(hr)) CoUninitialize(); }
};

inline bool wic_load_rgb8(const std::string& path, std::vector<uint8_t>& rgb, uint32_t& w, uint32_t& h, std::string& err) {
    using Microsoft::WRL::ComPtr;
    ScopedComInit com;
    ComPtr<IWICImagingFactory> fac;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac));
    if (FAILED(hr)) { err = "WIC factory init failed"; return false; }

    std::wstring wpath = utf8_to_wide(path);
    ComPtr<IWICBitmapDecoder> dec;
    hr = fac->CreateDecoderFromFilename(wpath.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &dec);
    if (FAILED(hr)) { err = "Failed to open image via WIC: " + path; return false; }

    ComPtr<IWICBitmapFrameDecode> frame;
    hr = dec->GetFrame(0, &frame);
    if (FAILED(hr)) { err = "Failed to get image frame"; return false; }

    UINT iw = 0, ih = 0;
    frame->GetSize(&iw, &ih);
    w = iw; h = ih;

    ComPtr<IWICFormatConverter> conv;
    hr = fac->CreateFormatConverter(&conv);
    if (FAILED(hr)) { err = "CreateFormatConverter failed"; return false; }

    hr = conv->Initialize(frame.Get(), GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) { err = "Format conversion to RGB24 failed"; return false; }

    uint32_t stride = w * 3;
    uint64_t total_bytes = (uint64_t)stride * (uint64_t)h;
    rgb.resize((size_t)total_bytes);
    if (total_bytes <= 0xF0000000ull) {
        hr = conv->CopyPixels(nullptr, stride, (UINT)total_bytes, rgb.data());
        if (FAILED(hr)) { err = "CopyPixels failed"; return false; }
    } else {
        // Strip-read images >3.75 GiB raw RGB without overflowing 32-bit cbBufferSize
        uint32_t strip_h = std::max(1u, (uint32_t)(0x40000000ull / std::max(1u, stride)));
        for (uint32_t y = 0; y < h; y += strip_h) {
            uint32_t rows = std::min(strip_h, h - y);
            WICRect rc = {0, (INT)y, (INT)w, (INT)rows};
            hr = conv->CopyPixels(&rc, stride, (UINT)((uint64_t)rows * stride), rgb.data() + (size_t)y * stride);
            if (FAILED(hr)) { err = "CopyPixels strip failed"; return false; }
        }
    }
    return true;
}

inline bool fast_save_bmp_bgra(const std::string& path, const uint8_t* bgra, uint32_t w, uint32_t h, std::string& err);

inline bool wic_save_image_rgba(const std::string& path, const uint8_t* pixels, uint32_t w, uint32_t h, bool is_bgra, std::string& err) {
    // Fast direct BMP path (~100x faster than WIC PNG/BMP overhead on large photos)
    if (is_bgra && path.size() >= 4) {
        std::string tail = path.substr(path.size() - 4);
        for (char& c : tail) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
        if (tail == ".bmp") return fast_save_bmp_bgra(path, pixels, w, h, err);
    }
    using Microsoft::WRL::ComPtr;
    ScopedComInit com;
    ComPtr<IWICImagingFactory> fac;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac));
    if (FAILED(hr)) { err = "WIC factory init failed"; return false; }

    ComPtr<IWICStream> stream;
    hr = fac->CreateStream(&stream);
    if (FAILED(hr)) { err = "CreateStream failed"; return false; }

    std::wstring wpath = utf8_to_wide(path);
    // Pick WIC container format from output file extension (.png, .jpg/.jpeg, .bmp, .tif/.tiff)
    GUID fmt = GUID_ContainerFormatPng;
    bool is_jpeg = false;
    size_t dot = wpath.find_last_of(L'.');
    if (dot != std::wstring::npos) {
        std::wstring ext = wpath.substr(dot);
        for (auto& c : ext) c = (wchar_t)towlower(c);
        if (ext == L".jpg" || ext == L".jpeg" || ext == L".jfif") { fmt = GUID_ContainerFormatJpeg; is_jpeg = true; }
        else if (ext == L".bmp") { fmt = GUID_ContainerFormatBmp; }
        else if (ext == L".tif" || ext == L".tiff") { fmt = GUID_ContainerFormatTiff; }
    }

    hr = stream->InitializeFromFilename(wpath.c_str(), GENERIC_WRITE);
    if (FAILED(hr)) { err = "Failed to open output image for writing: " + path; return false; }

    ComPtr<IWICBitmapEncoder> enc;
    hr = fac->CreateEncoder(fmt, nullptr, &enc);
    if (FAILED(hr)) { err = "CreateEncoder failed"; return false; }
    hr = enc->Initialize(stream.Get(), WICBitmapEncoderNoCache);
    if (FAILED(hr)) { err = "Encoder initialize failed"; return false; }

    ComPtr<IWICBitmapFrameEncode> frame;
    ComPtr<IPropertyBag2> props;
    hr = enc->CreateNewFrame(&frame, is_jpeg ? props.GetAddressOf() : nullptr);
    if (FAILED(hr)) { err = "CreateNewFrame failed"; return false; }
    if (is_jpeg && props) {
        PROPBAG2 opt = {};
        opt.pstrName = const_cast<LPOLESTR>(L"ImageQuality");
        VARIANT var; VariantInit(&var); var.vt = VT_R4; var.fltVal = 0.95f;
        props->Write(1, &opt, &var);
        hr = frame->Initialize(props.Get());
    } else {
        hr = frame->Initialize(nullptr);
    }
    if (FAILED(hr)) { err = "Frame initialize failed"; return false; }
    hr = frame->SetSize(w, h);
    if (FAILED(hr)) { err = "Frame SetSize failed"; return false; }

    WICPixelFormatGUID target = GUID_WICPixelFormat24bppBGR;
    hr = frame->SetPixelFormat(&target);
    if (FAILED(hr)) { err = "Frame SetPixelFormat failed"; return false; }

    // Stream BGR rows in small <=16 MB chunks instead of duplicating a multi-GB full image buffer!
    const uint32_t bgr_stride = w * 3u;
    const uint32_t strip_rows = std::max(1u, std::min(h, (uint32_t)((16ull * 1024 * 1024) / std::max(1u, bgr_stride))));
    std::vector<uint8_t> bgr((size_t)strip_rows * bgr_stride);
    for (uint32_t y0 = 0; y0 < h; y0 += strip_rows) {
        uint32_t rows = std::min(strip_rows, h - y0);
        size_t n = (size_t)rows * w;
        const uint8_t* src = pixels + (size_t)y0 * w * 4u;
        for (size_t i = 0; i < n; ++i) {
            if (is_bgra) {
                bgr[i * 3 + 0] = src[i * 4 + 0];
                bgr[i * 3 + 1] = src[i * 4 + 1];
                bgr[i * 3 + 2] = src[i * 4 + 2];
            } else {
                bgr[i * 3 + 0] = src[i * 4 + 2];
                bgr[i * 3 + 1] = src[i * 4 + 1];
                bgr[i * 3 + 2] = src[i * 4 + 0];
            }
        }
        hr = frame->WritePixels(rows, bgr_stride, (UINT)((size_t)rows * bgr_stride), bgr.data());
        if (FAILED(hr)) { err = "WritePixels failed"; return false; }
    }
    hr = frame->Commit();
    if (FAILED(hr)) { err = "Frame Commit failed"; return false; }
    hr = enc->Commit();
    if (FAILED(hr)) { err = "Encoder Commit failed"; return false; }
    return true;
}

inline bool wic_save_png_rgba(const std::string& path, const uint8_t* pixels, uint32_t w, uint32_t h, bool is_bgra, std::string& err) {
    return wic_save_image_rgba(path, pixels, w, h, is_bgra, err);
}

// Instant (~10-20 ms on 13 MP vs ~1,930 ms WIC PNG!) uncompressed 32-bit BGRA BMP writer for Windows Photos previews.
// Writes standard bottom-up 32bpp BI_RGB BMP universally opened instantaneously by Windows Photos / WIC / Paint.
inline bool fast_save_bmp_bgra(const std::string& path, const uint8_t* bgra, uint32_t w, uint32_t h, std::string& err) {
    if (!bgra || w == 0 || h == 0) { err = "Invalid BMP arguments"; return false; }
    const uint64_t row_bytes = (uint64_t)w * 4ull;
    const uint64_t pix_bytes = row_bytes * (uint64_t)h;
    const uint64_t file_size = 54ull + pix_bytes;
    if (file_size > 0xFFFFFFFFull) { err = "Image too large for BMP preview"; return false; }

    uint8_t hdr[54] = {};
    hdr[0] = 'B'; hdr[1] = 'M';
    auto wr32 = [&](int off, uint32_t v) { std::memcpy(hdr + off, &v, 4); };
    auto wr16 = [&](int off, uint16_t v) { std::memcpy(hdr + off, &v, 2); };
    wr32(2,  (uint32_t)file_size);
    wr32(10, 54u);               // bfOffBits
    wr32(14, 40u);               // biSize (BITMAPINFOHEADER)
    wr32(18, w);                 // biWidth
    wr32(22, h);                 // biHeight (positive = universal bottom-up)
    wr16(26, 1u);                // biPlanes
    wr16(28, 32u);               // biBitCount (BGRA)
    wr32(30, 0u);                // biCompression = BI_RGB
    wr32(34, (uint32_t)pix_bytes);

    // Stream bottom-up rows in a compact <=16 MB chunk buffer (avoids duplicating 2+ GB RAM on 500+ MP images!)
    std::wstring wpath = utf8_to_wide(path);
    HANDLE hf = CreateFileW(wpath.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) { err = "Failed to open BMP preview for writing: " + path; return false; }
    DWORD wr = 0;
    if (!WriteFile(hf, hdr, 54, &wr, nullptr) || wr != 54) {
        CloseHandle(hf);
        err = "Write header failed: " + path;
        return false;
    }
    const uint32_t chunk_rows = std::max(1u, std::min(h, (uint32_t)((16ull * 1024 * 1024) / std::max<uint64_t>(1ull, row_bytes))));
    std::vector<uint8_t> chunk_buf((size_t)chunk_rows * (size_t)row_bytes);
    for (uint32_t y0 = 0; y0 < h; y0 += chunk_rows) {
        uint32_t rows = std::min(chunk_rows, h - y0);
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t src_y = h - 1u - (y0 + r);
            std::memcpy(chunk_buf.data() + (size_t)r * (size_t)row_bytes,
                        bgra + (size_t)src_y * (size_t)row_bytes, (size_t)row_bytes);
        }
        size_t bytes = (size_t)rows * (size_t)row_bytes;
        if (!WriteFile(hf, chunk_buf.data(), (DWORD)bytes, &wr, nullptr) || wr != (DWORD)bytes) {
            CloseHandle(hf);
            err = "Write failed: " + path;
            return false;
        }
    }
    CloseHandle(hf);
    return true;
}

// Create a tiny (~1.5-3 KB) JPEG preview thumbnail from RGB8 for instant Explorer folders
inline bool wic_encode_jpeg_thumb(const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t stride,
                                  uint32_t max_dim, std::vector<uint8_t>& out_jpeg) {
    using Microsoft::WRL::ComPtr;
    if (max_dim == 0 || w == 0 || h == 0) return false;
    ScopedComInit com;
    ComPtr<IWICImagingFactory> fac;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac)))) return false;

    uint32_t tw = w, th = h;
    if (w > max_dim || h > max_dim) {
        if (w >= h) { tw = max_dim; th = (uint32_t)std::max(1u, (h * max_dim + w / 2) / w); }
        else        { th = max_dim; tw = (uint32_t)std::max(1u, (w * max_dim + h / 2) / h); }
    }

    ComPtr<IWICBitmap> bmp;
    std::vector<uint8_t> pre_rgb;
    if ((uint64_t)stride * (uint64_t)h > 0xE0000000ull) {
        // Box-subsample huge (>1.2 GP) images directly to thumbnail dimensions without 32-bit WIC overflow
        pre_rgb.resize((size_t)tw * th * 3u);
        for (uint32_t ty = 0; ty < th; ++ty) {
            uint32_t sy = (uint32_t)(((uint64_t)ty * h) / th);
            const uint8_t* srow = rgb + (size_t)sy * stride;
            uint8_t* drow = pre_rgb.data() + (size_t)ty * tw * 3u;
            for (uint32_t tx = 0; tx < tw; ++tx) {
                uint32_t sx = (uint32_t)(((uint64_t)tx * w) / tw);
                drow[tx * 3 + 0] = srow[sx * 3 + 0];
                drow[tx * 3 + 1] = srow[sx * 3 + 1];
                drow[tx * 3 + 2] = srow[sx * 3 + 2];
            }
        }
        if (FAILED(fac->CreateBitmapFromMemory(tw, th, GUID_WICPixelFormat24bppRGB, tw * 3u, (UINT)pre_rgb.size(), pre_rgb.data(), &bmp)))
            return false;
    } else {
        if (FAILED(fac->CreateBitmapFromMemory(w, h, GUID_WICPixelFormat24bppRGB, stride, (UINT)((uint64_t)stride * h), const_cast<BYTE*>(rgb), &bmp)))
            return false;
    }

    ComPtr<IWICBitmapScaler> scaler;
    if (FAILED(fac->CreateBitmapScaler(&scaler))) return false;
    if (FAILED(scaler->Initialize(bmp.Get(), tw, th, WICBitmapInterpolationModeFant))) return false;

    ComPtr<IStream> memStream;
    if (FAILED(CreateStreamOnHGlobal(nullptr, TRUE, &memStream))) return false;

    ComPtr<IWICBitmapEncoder> enc;
    if (FAILED(fac->CreateEncoder(GUID_ContainerFormatJpeg, nullptr, &enc))) return false;
    if (FAILED(enc->Initialize(memStream.Get(), WICBitmapEncoderNoCache))) return false;

    ComPtr<IWICBitmapFrameEncode> frame;
    ComPtr<IPropertyBag2> props;
    if (FAILED(enc->CreateNewFrame(&frame, &props))) return false;
    PROPBAG2 opt = {};
    opt.pstrName = const_cast<LPOLESTR>(L"ImageQuality");
    VARIANT var; VariantInit(&var); var.vt = VT_R4; var.fltVal = 0.65f;
    props->Write(1, &opt, &var);
    if (FAILED(frame->Initialize(props.Get()))) return false;
    if (FAILED(frame->SetSize(tw, th))) return false;
    WICPixelFormatGUID pf = GUID_WICPixelFormat24bppBGR;
    frame->SetPixelFormat(&pf);
    if (FAILED(frame->WriteSource(scaler.Get(), nullptr))) return false;
    if (FAILED(frame->Commit())) return false;
    if (FAILED(enc->Commit())) return false;

    HGLOBAL hMem = nullptr;
    if (FAILED(GetHGlobalFromStream(memStream.Get(), &hMem)) || !hMem) return false;
    STATSTG st = {};
    memStream->Stat(&st, STATFLAG_NONAME);
    size_t sz = (size_t)st.cbSize.QuadPart;
    void* ptr = GlobalLock(hMem);
    if (!ptr) return false;
    out_jpeg.assign((const uint8_t*)ptr, (const uint8_t*)ptr + sz);
    GlobalUnlock(hMem);
    return !out_jpeg.empty();
}

} // namespace hpcm

#pragma once
// Zero-dependency image I/O using Windows Imaging Component (windowscodecs.dll built into Windows).
// Reads PNG, JPG, BMP, TIFF, WebP, GIF, HEIC, AVIF -> RGB8; writes RGBA8 -> PNG; encodes small JPEG thumbnails.

#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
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
    rgb.resize((size_t)stride * h);
    hr = conv->CopyPixels(nullptr, stride, (UINT)rgb.size(), rgb.data());
    if (FAILED(hr)) { err = "CopyPixels failed"; return false; }
    return true;
}

inline bool wic_save_image_rgba(const std::string& path, const uint8_t* pixels, uint32_t w, uint32_t h, bool is_bgra, std::string& err) {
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

    std::vector<uint8_t> bgr((size_t)w * h * 3);
    for (size_t i = 0, n = (size_t)w * h; i < n; ++i) {
        if (is_bgra) {
            bgr[i * 3 + 0] = pixels[i * 4 + 0];
            bgr[i * 3 + 1] = pixels[i * 4 + 1];
            bgr[i * 3 + 2] = pixels[i * 4 + 2];
        } else {
            bgr[i * 3 + 0] = pixels[i * 4 + 2];
            bgr[i * 3 + 1] = pixels[i * 4 + 1];
            bgr[i * 3 + 2] = pixels[i * 4 + 0];
        }
    }
    hr = frame->WritePixels(h, w * 3, (UINT)bgr.size(), bgr.data());
    if (FAILED(hr)) { err = "WritePixels failed"; return false; }
    hr = frame->Commit();
    if (FAILED(hr)) { err = "Frame Commit failed"; return false; }
    hr = enc->Commit();
    if (FAILED(hr)) { err = "Encoder Commit failed"; return false; }
    return true;
}

inline bool wic_save_png_rgba(const std::string& path, const uint8_t* pixels, uint32_t w, uint32_t h, bool is_bgra, std::string& err) {
    return wic_save_image_rgba(path, pixels, w, h, is_bgra, err);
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
    if (FAILED(fac->CreateBitmapFromMemory(w, h, GUID_WICPixelFormat24bppRGB, stride, stride * h, const_cast<BYTE*>(rgb), &bmp)))
        return false;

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

// Native Windows Imaging Component (WIC) Codec + Shell Thumbnail Provider for .hpcm v2 images.
// Enables Windows 11 Photos, File Explorer Thumbnails & Preview Pane, Paint, Windows Photo Viewer,
// WPF/WinUI/.NET apps, and WIC-aware viewers to open .hpcm images natively!
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wincodecsdk.h>
#include <thumbcache.h>
#include <propsys.h>
#include <shlobj.h>
#include <wrl/client.h>

#include "../include/hpcm_capi.h"
#include "../include/hpcm_format.h"
#include "../include/hpcm_ipc.h"
#include "../include/hpcm_wic_io.h"

#include <atomic>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "oleaut32.lib")
#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "gdi32.lib")

namespace fs = std::filesystem;
using Microsoft::WRL::ComPtr;

// {B7E21F4A-8C3D-4A91-9E5F-2D6B4C8A1F01}
static const GUID CLSID_HpcmWicDecoder =
    {0xb7e21f4a, 0x8c3d, 0x4a91, {0x9e, 0x5f, 0x2d, 0x6b, 0x4c, 0x8a, 0x1f, 0x01}};

// {A3F90C12-5D4E-4B8A-8F21-7C6E9D2A4B02}
static const GUID GUID_ContainerFormatHpcm =
    {0xa3f90c12, 0x5d4e, 0x4b8a, {0x8f, 0x21, 0x7c, 0x6e, 0x9d, 0x2a, 0x4b, 0x02}};

// {C8D32E5B-9F4A-4C12-8A6E-3E7C5D9B2A03}
static const GUID CLSID_HpcmThumbnailProvider =
    {0xc8d32e5b, 0x9f4a, 0x4c12, {0x8a, 0x6e, 0x3e, 0x7c, 0x5d, 0x9b, 0x2a, 0x03}};

// {D2A41B8C-6E2F-4F91-A12B-8C4E5F6A7B04}
static const GUID GUID_VendorHpcm =
    {0xd2a41b8c, 0x6e2f, 0x4f91, {0xa1, 0x2b, 0x8c, 0x4e, 0x5f, 0x6a, 0x7b, 0x04}};

static HMODULE g_hModule = nullptr;
static std::atomic<long> g_dllRefCount{0};

namespace {

std::wstring get_dll_dir() {
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(g_hModule, buf, MAX_PATH);
    return fs::path(buf).parent_path().wstring();
}

std::wstring get_dll_path() {
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(g_hModule, buf, MAX_PATH);
    return std::wstring(buf);
}

std::wstring get_local_appdata_hpcm() {
    wchar_t* p = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &p)) && p) {
        std::wstring s = std::wstring(p) + L"\\HPCM";
        CoTaskMemFree(p);
        return s;
    }
    return L"";
}

// Try spawning hpcm_svc.exe silently in background so subsequent opens are warm & instant
void try_spawn_service_async() {
    static std::atomic<uint64_t> last_try_ms{0};
    uint64_t now = GetTickCount64();
    uint64_t prev = last_try_ms.load();
    if (now - prev < 5000) return; // debounce 5s
    if (!last_try_ms.compare_exchange_strong(prev, now)) return;

    std::vector<std::wstring> candidates = {
        get_dll_dir() + L"\\hpcm_svc.exe",
        get_local_appdata_hpcm() + L"\\bin\\hpcm_svc.exe",
        get_local_appdata_hpcm() + L"\\hpcm_svc.exe",
    };
    for (const auto& svc : candidates) {
        if (GetFileAttributesW(svc.c_str()) != INVALID_FILE_ATTRIBUTES) {
            STARTUPINFOW si = {}; si.cb = sizeof(si);
            PROCESS_INFORMATION pi = {};
            std::wstring cmd = L"\"" + svc + L"\" --idle-timeout 300";
            if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE,
                               CREATE_NO_WINDOW | DETACHED_PROCESS, nullptr, nullptr, &si, &pi)) {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                break;
            }
        }
    }
}

// Process-local fallback codec cache (used when warm service isn't reachable, e.g. cold boot or strict sandbox)
class InProcDecoderCache {
public:
    static InProcDecoderCache& instance() {
        static InProcDecoderCache inst;
        return inst;
    }

    bool decode(const uint8_t* data, size_t size, std::vector<uint8_t>& out_bgra, uint32_t& out_w, uint32_t& out_h) {
        // 1. Fast path: talk to warm background service (GPU stays resident across processes!)
        if (hpcm_ipc::client_decode_via_service(data, size, true, out_bgra, out_w, out_h)) {
            return true;
        }
        // Kick off warm service in background for subsequent images
        try_spawn_service_async();

        // 2. Fallback: in-process hpcm_core.dll decode (cached in this host process!)
        std::lock_guard<std::mutex> lk(mtx_);
        HpcmFileInfo info = {};
        if (hpcm_probe_memory(data, size, &info) != 0) return false;

        if (!ctx_ || (info.model_hash != 0 && hpcm_model_hash(ctx_) != info.model_hash)) {
            std::string mpath = find_model(info.model_hash);
            if (mpath.empty()) return false;
            if (ctx_) { hpcm_destroy(ctx_); ctx_ = nullptr; }
            ctx_ = hpcm_create(mpath.c_str(), HPCM_DEVICE_AUTO, 0);
            if (!ctx_) return false;
        }

        uint8_t* pix = nullptr;
        uint32_t w = 0, h = 0;
        if (hpcm_decode_memory(ctx_, data, size, 1, &pix, &w, &h, nullptr) != 0 || !pix) return false;
        out_bgra.assign(pix, pix + (size_t)w * h * 4);
        hpcm_free(pix);
        out_w = w;
        out_h = h;
        return true;
    }

    void release_if_idle() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (ctx_) { hpcm_destroy(ctx_); ctx_ = nullptr; }
    }

    // Do NOT call ID3D12Device::Release() inside DLL_PROCESS_DETACH static destructor (Windows Loader Lock)!
    ~InProcDecoderCache() = default;

private:
    std::string find_model(uint64_t hash) {
        std::vector<std::wstring> dirs = {
            get_local_appdata_hpcm() + L"\\models",
            get_local_appdata_hpcm(),
            get_dll_dir() + L"\\models",
            get_dll_dir(),
        };
        // Also check registry HKCU\Software\HPCM\ModelsDir or HKLM\Software\HPCM\ModelsDir
        for (HKEY root : {HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE}) {
            wchar_t regbuf[MAX_PATH] = {};
            DWORD sz = sizeof(regbuf);
            if (RegGetValueW(root, L"Software\\HPCM", L"ModelsDir", RRF_RT_REG_SZ, nullptr, regbuf, &sz) == ERROR_SUCCESS) {
                dirs.insert(dirs.begin(), std::wstring(regbuf));
            }
        }

        std::string fallback;
        int best_rank = -1;
        for (const auto& d : dirs) {
            std::error_code ec;
            if (d.empty() || !fs::exists(d, ec)) continue;
            for (auto& ent : fs::directory_iterator(d, ec)) {
                if (!ent.is_regular_file(ec)) continue;
                auto ext = ent.path().extension().wstring();
                for (auto& c : ext) c = (wchar_t)towlower(c);
                if (ext != L".hpcmq") continue;
                HANDLE hf = CreateFileW(ent.path().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (hf == INVALID_HANDLE_VALUE) continue;
                hpcm::HpcmqHeader hdr = {};
                DWORD rd = 0;
                ReadFile(hf, &hdr, sizeof(hdr), &rd, nullptr);
                CloseHandle(hf);
                if (rd == sizeof(hdr) && std::memcmp(hdr.magic, hpcm::HPCMQ_MAGIC, 8) == 0) {
                    std::string u8 = hpcm::wide_to_utf8(ent.path().wstring());
                    if (hash != 0 && hdr.model_hash == hash) return u8;
                    std::wstring stem = ent.path().stem().wstring();
                    for (auto& c : stem) c = (wchar_t)towlower(c);
                    int rank = 1;
                    if (stem == L"hpcm") rank = 4;
                    else if (stem.find(L"hpcm") != std::wstring::npos) rank = 3;
                    else if (stem.find(L"general") != std::wstring::npos) rank = 2;
                    if (rank > best_rank) {
                        best_rank = rank;
                        fallback = u8;
                    }
                }
            }
        }
        return fallback;
    }

    std::mutex mtx_;
    HpcmContext* ctx_ = nullptr;
};

bool read_stream_all(IStream* stream, std::vector<uint8_t>& out) {
    if (!stream) return false;
    LARGE_INTEGER zero = {};
    stream->Seek(zero, STREAM_SEEK_SET, nullptr);
    STATSTG st = {};
    if (SUCCEEDED(stream->Stat(&st, STATFLAG_NONAME)) && st.cbSize.QuadPart > 0 && st.cbSize.QuadPart < 256ll * 1024 * 1024) {
        out.resize((size_t)st.cbSize.QuadPart);
        size_t off = 0;
        while (off < out.size()) {
            ULONG rd = 0;
            HRESULT hr = stream->Read(out.data() + off, (ULONG)std::min<size_t>(out.size() - off, 1048576), &rd);
            if (FAILED(hr) || rd == 0) break;
            off += rd;
        }
        out.resize(off);
        return !out.empty();
    }
    out.clear();
    uint8_t buf[65536];
    for (;;) {
        ULONG rd = 0;
        HRESULT hr = stream->Read(buf, sizeof(buf), &rd);
        if (FAILED(hr) || rd == 0) break;
        out.insert(out.end(), buf, buf + rd);
        if (out.size() > 128u * 1024 * 1024) return false;
    }
    return !out.empty();
}

// Decode embedded JPEG thumbnail bytes -> IWICBitmapSource (instant, <1ms!)
HRESULT decode_jpeg_to_wic_source(const uint8_t* jpeg, size_t len, IWICBitmapSource** out_src) {
    ComPtr<IWICImagingFactory> fac;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac));
    if (FAILED(hr)) return hr;
    ComPtr<IWICStream> stream;
    hr = fac->CreateStream(&stream);
    if (FAILED(hr)) return hr;
    hr = stream->InitializeFromMemory(const_cast<BYTE*>(jpeg), (DWORD)len);
    if (FAILED(hr)) return hr;
    ComPtr<IWICBitmapDecoder> dec;
    hr = fac->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnLoad, &dec);
    if (FAILED(hr)) return hr;
    ComPtr<IWICBitmapFrameDecode> frame;
    hr = dec->GetFrame(0, &frame);
    if (FAILED(hr)) return hr;
    ComPtr<IWICFormatConverter> conv;
    hr = fac->CreateFormatConverter(&conv);
    if (FAILED(hr)) return hr;
    hr = conv->Initialize(frame.Get(), GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) return hr;
    // Materialize into an independent WIC bitmap so caller can immediately free the JPEG buffer!
    ComPtr<IWICBitmap> bmp;
    hr = fac->CreateBitmapFromSource(conv.Get(), WICBitmapCacheOnLoad, &bmp);
    if (FAILED(hr)) return hr;
    *out_src = bmp.Detach();
    return S_OK;
}

// ============================================================================
// IWICBitmapFrameDecode implementation
// ============================================================================
class HpcmWicFrame final : public IWICBitmapFrameDecode {
public:
    HpcmWicFrame(std::vector<uint8_t> data, const HpcmFileInfo& info)
        : data_(std::move(data)), info_(info) {
        g_dllRefCount.fetch_add(1);
    }
    ~HpcmWicFrame() { g_dllRefCount.fetch_sub(1); }

    // IUnknown
    IFACEMETHODIMP QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == IID_IUnknown || riid == IID_IWICBitmapSource || riid == IID_IWICBitmapFrameDecode) {
            *ppv = static_cast<IWICBitmapFrameDecode*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    IFACEMETHODIMP_(ULONG) AddRef() override { return ++ref_; }
    IFACEMETHODIMP_(ULONG) Release() override {
        ULONG r = --ref_;
        if (r == 0) delete this;
        return r;
    }

    // IWICBitmapSource
    IFACEMETHODIMP GetSize(UINT* puiWidth, UINT* puiHeight) override {
        if (!puiWidth || !puiHeight) return E_POINTER;
        *puiWidth = info_.width;
        *puiHeight = info_.height;
        return S_OK;
    }
    IFACEMETHODIMP GetPixelFormat(WICPixelFormatGUID* pPixelFormat) override {
        if (!pPixelFormat) return E_POINTER;
        *pPixelFormat = GUID_WICPixelFormat32bppBGRA;
        return S_OK;
    }
    IFACEMETHODIMP GetResolution(double* pDpiX, double* pDpiY) override {
        if (!pDpiX || !pDpiY) return E_POINTER;
        *pDpiX = 96.0;
        *pDpiY = 96.0;
        return S_OK;
    }
    IFACEMETHODIMP CopyPalette(IWICPalette*) override { return WINCODEC_ERR_PALETTEUNAVAILABLE; }

    IFACEMETHODIMP CopyPixels(const WICRect* prc, UINT cbStride, UINT cbBufferSize, BYTE* pbBuffer) override {
        if (!pbBuffer) return E_POINTER;
        HRESULT hr = ensure_decoded();
        if (FAILED(hr)) return hr;

        UINT x = 0, y = 0, w = info_.width, h = info_.height;
        if (prc) {
            if (prc->X < 0 || prc->Y < 0 || prc->Width < 0 || prc->Height < 0 ||
                (UINT)(prc->X + prc->Width) > info_.width || (UINT)(prc->Y + prc->Height) > info_.height) {
                return E_INVALIDARG;
            }
            x = (UINT)prc->X; y = (UINT)prc->Y; w = (UINT)prc->Width; h = (UINT)prc->Height;
        }
        UINT row_bytes = w * 4;
        if (cbStride < row_bytes || (uint64_t)cbStride * (h > 0 ? h - 1 : 0) + row_bytes > cbBufferSize) {
            return WINCODEC_ERR_INSUFFICIENTBUFFER;
        }
        for (UINT r = 0; r < h; ++r) {
            const uint8_t* src = pixels_.data() + ((size_t)(y + r) * info_.width + x) * 4;
            std::memcpy(pbBuffer + (size_t)r * cbStride, src, row_bytes);
        }
        return S_OK;
    }

    // IWICBitmapFrameDecode
    IFACEMETHODIMP GetMetadataQueryReader(IWICMetadataQueryReader** pp) override {
        if (pp) *pp = nullptr;
        return WINCODEC_ERR_UNSUPPORTEDOPERATION;
    }
    IFACEMETHODIMP GetColorContexts(UINT cCount, IWICColorContext** ppIColorContexts, UINT* pcActualCount) override {
        if (!pcActualCount) return E_POINTER;
        *pcActualCount = 0;
        return S_OK;
    }
    IFACEMETHODIMP GetThumbnail(IWICBitmapSource** ppIThumbnail) override {
        if (!ppIThumbnail) return E_POINTER;
        *ppIThumbnail = nullptr;
        uint8_t* jpg = nullptr; size_t jsz = 0;
        if (hpcm_extract_thumbnail(data_.data(), data_.size(), &jpg, &jsz) == 0 && jpg && jsz > 0) {
            HRESULT hr = decode_jpeg_to_wic_source(jpg, jsz, ppIThumbnail);
            hpcm_free(jpg);
            if (SUCCEEDED(hr)) return S_OK;
        }
        return WINCODEC_ERR_CODECNOTHUMBNAIL;
    }

private:
    HRESULT ensure_decoded() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (decoded_) return S_OK;
        uint32_t w = 0, h = 0;
        if (!InProcDecoderCache::instance().decode(data_.data(), data_.size(), pixels_, w, h)) {
            return WINCODEC_ERR_BADIMAGE;
        }
        if (w != info_.width || h != info_.height) return WINCODEC_ERR_BADIMAGE;
        decoded_ = true;
        return S_OK;
    }

    std::atomic<ULONG> ref_{1};
    std::mutex mtx_;
    std::vector<uint8_t> data_;
    HpcmFileInfo info_;
    std::vector<uint8_t> pixels_;
    bool decoded_ = false;
};

// ============================================================================
// IWICBitmapDecoder implementation
// ============================================================================
class HpcmWicDecoder final : public IWICBitmapDecoder {
public:
    HpcmWicDecoder() { g_dllRefCount.fetch_add(1); }
    ~HpcmWicDecoder() { g_dllRefCount.fetch_sub(1); }

    IFACEMETHODIMP QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == IID_IUnknown || riid == IID_IWICBitmapDecoder) {
            *ppv = static_cast<IWICBitmapDecoder*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    IFACEMETHODIMP_(ULONG) AddRef() override { return ++ref_; }
    IFACEMETHODIMP_(ULONG) Release() override {
        ULONG r = --ref_;
        if (r == 0) delete this;
        return r;
    }

    IFACEMETHODIMP QueryCapability(IStream* pIStream, DWORD* pdwCapability) override {
        if (!pIStream || !pdwCapability) return E_POINTER;
        *pdwCapability = 0;
        LARGE_INTEGER zero = {};
        pIStream->Seek(zero, STREAM_SEEK_SET, nullptr);
        uint8_t hdr[sizeof(hpcm::HpcmV2Header)] = {};
        ULONG rd = 0;
        if (FAILED(pIStream->Read(hdr, sizeof(hdr), &rd)) || rd < 8) return S_OK;
        pIStream->Seek(zero, STREAM_SEEK_SET, nullptr);
        if (std::memcmp(hdr, hpcm::HPCMBIT2_MAGIC, 8) == 0) {
            *pdwCapability = WICBitmapDecoderCapabilityCanDecodeAllImages |
                             WICBitmapDecoderCapabilityCanDecodeSomeImages |
                             WICBitmapDecoderCapabilityCanDecodeThumbnail;
        }
        return S_OK;
    }

    IFACEMETHODIMP Initialize(IStream* pIStream, WICDecodeOptions) override {
        if (!pIStream) return E_INVALIDARG;
        std::lock_guard<std::mutex> lk(mtx_);
        std::vector<uint8_t> data;
        if (!read_stream_all(pIStream, data)) return WINCODEC_ERR_BADSTREAMDATA;
        HpcmFileInfo info = {};
        if (hpcm_probe_memory(data.data(), data.size(), &info) != 0) return WINCODEC_ERR_BADHEADER;
        frame_.Attach(new HpcmWicFrame(std::move(data), info));
        return S_OK;
    }

    IFACEMETHODIMP GetContainerFormat(GUID* pguidContainerFormat) override {
        if (!pguidContainerFormat) return E_POINTER;
        *pguidContainerFormat = GUID_ContainerFormatHpcm;
        return S_OK;
    }

    IFACEMETHODIMP GetDecoderInfo(IWICBitmapDecoderInfo** ppIDecoderInfo) override {
        if (!ppIDecoderInfo) return E_POINTER;
        ComPtr<IWICImagingFactory> fac;
        HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac));
        if (FAILED(hr)) return hr;
        ComPtr<IWICComponentInfo> cinfo;
        hr = fac->CreateComponentInfo(CLSID_HpcmWicDecoder, &cinfo);
        if (FAILED(hr)) return hr;
        return cinfo->QueryInterface(IID_PPV_ARGS(ppIDecoderInfo));
    }

    IFACEMETHODIMP CopyPalette(IWICPalette*) override { return WINCODEC_ERR_PALETTEUNAVAILABLE; }
    IFACEMETHODIMP GetMetadataQueryReader(IWICMetadataQueryReader** pp) override {
        if (pp) *pp = nullptr;
        return WINCODEC_ERR_UNSUPPORTEDOPERATION;
    }
    IFACEMETHODIMP GetPreview(IWICBitmapSource** pp) override {
        if (pp) *pp = nullptr;
        return WINCODEC_ERR_UNSUPPORTEDOPERATION;
    }
    IFACEMETHODIMP GetColorContexts(UINT, IWICColorContext**, UINT* pcActualCount) override {
        if (!pcActualCount) return E_POINTER;
        *pcActualCount = 0;
        return S_OK;
    }
    IFACEMETHODIMP GetThumbnail(IWICBitmapSource** ppIThumbnail) override {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!frame_) return WINCODEC_ERR_NOTINITIALIZED;
        return frame_->GetThumbnail(ppIThumbnail);
    }
    IFACEMETHODIMP GetFrameCount(UINT* pCount) override {
        if (!pCount) return E_POINTER;
        std::lock_guard<std::mutex> lk(mtx_);
        *pCount = frame_ ? 1 : 0;
        return S_OK;
    }
    IFACEMETHODIMP GetFrame(UINT index, IWICBitmapFrameDecode** ppIBitmapFrame) override {
        if (!ppIBitmapFrame) return E_POINTER;
        if (index != 0) return WINCODEC_ERR_FRAMEMISSING;
        std::lock_guard<std::mutex> lk(mtx_);
        if (!frame_) return WINCODEC_ERR_NOTINITIALIZED;
        *ppIBitmapFrame = frame_.Get();
        frame_->AddRef();
        return S_OK;
    }

private:
    std::atomic<ULONG> ref_{1};
    std::mutex mtx_;
    ComPtr<HpcmWicFrame> frame_;
};

// ============================================================================
// Explorer IThumbnailProvider (instant embedded preview OR full neural decode!)
// ============================================================================
class HpcmThumbnailProvider final : public IInitializeWithStream, public IThumbnailProvider {
public:
    HpcmThumbnailProvider() { g_dllRefCount.fetch_add(1); }
    ~HpcmThumbnailProvider() { g_dllRefCount.fetch_sub(1); }

    IFACEMETHODIMP QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == IID_IUnknown || riid == IID_IInitializeWithStream) {
            *ppv = static_cast<IInitializeWithStream*>(this);
            AddRef(); return S_OK;
        }
        if (riid == IID_IThumbnailProvider) {
            *ppv = static_cast<IThumbnailProvider*>(this);
            AddRef(); return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    IFACEMETHODIMP_(ULONG) AddRef() override { return ++ref_; }
    IFACEMETHODIMP_(ULONG) Release() override {
        ULONG r = --ref_;
        if (r == 0) delete this;
        return r;
    }

    IFACEMETHODIMP Initialize(IStream* pstream, DWORD) override {
        if (!pstream) return E_INVALIDARG;
        return read_stream_all(pstream, data_) ? S_OK : E_FAIL;
    }

    IFACEMETHODIMP GetThumbnail(UINT cx, HBITMAP* phbmp, WTS_ALPHATYPE* pdwAlpha) override {
        if (!phbmp || !pdwAlpha) return E_POINTER;
        *phbmp = nullptr;
        *pdwAlpha = WTSAT_RGB;
        if (data_.empty()) return E_FAIL;

        ComPtr<IWICImagingFactory> fac;
        HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac));
        if (FAILED(hr)) return hr;

        ComPtr<IWICBitmapSource> src;
        uint8_t* jpg = nullptr; size_t jsz = 0;
        if (hpcm_extract_thumbnail(data_.data(), data_.size(), &jpg, &jsz) == 0 && jpg && jsz > 0) {
            hr = decode_jpeg_to_wic_source(jpg, jsz, &src);
            hpcm_free(jpg);
        }
        if (!src) {
            // No embedded thumbnail -> decode via warm service / in-proc neural decoder
            std::vector<uint8_t> bgra; uint32_t w = 0, h = 0;
            if (!InProcDecoderCache::instance().decode(data_.data(), data_.size(), bgra, w, h)) return E_FAIL;
            ComPtr<IWICBitmap> bmp;
            hr = fac->CreateBitmapFromMemory(w, h, GUID_WICPixelFormat32bppBGRA, w * 4, (UINT)bgra.size(), bgra.data(), &bmp);
            if (FAILED(hr)) return hr;
            src = bmp;
        }

        UINT sw = 0, sh = 0;
        src->GetSize(&sw, &sh);
        if (sw == 0 || sh == 0) return E_FAIL;
        UINT tw = sw, th = sh;
        if (sw > cx || sh > cx) {
            if (sw >= sh) { tw = cx; th = std::max(1u, (sh * cx + sw / 2) / sw); }
            else          { th = cx; tw = std::max(1u, (sw * cx + sh / 2) / sh); }
        }

        ComPtr<IWICBitmapSource> final_src = src;
        if (tw != sw || th != sh) {
            ComPtr<IWICBitmapScaler> scaler;
            if (SUCCEEDED(fac->CreateBitmapScaler(&scaler)) &&
                SUCCEEDED(scaler->Initialize(src.Get(), tw, th, WICBitmapInterpolationModeFant))) {
                final_src = scaler;
            }
        }

        BITMAPINFO bmi = {};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = (LONG)tw;
        bmi.bmiHeader.biHeight = -(LONG)th; // top-down DIB
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;

        void* bits = nullptr;
        HBITMAP hbmp = CreateDIBSection(nullptr, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
        if (!hbmp || !bits) return E_OUTOFMEMORY;

        hr = final_src->CopyPixels(nullptr, tw * 4, tw * th * 4, (BYTE*)bits);
        if (FAILED(hr)) { DeleteObject(hbmp); return hr; }

        *phbmp = hbmp;
        *pdwAlpha = WTSAT_RGB;
        return S_OK;
    }

private:
    std::atomic<ULONG> ref_{1};
    std::vector<uint8_t> data_;
};

// ============================================================================
// COM Class Factory
// ============================================================================
class HpcmClassFactory final : public IClassFactory {
public:
    explicit HpcmClassFactory(bool is_thumb) : is_thumb_(is_thumb) { g_dllRefCount.fetch_add(1); }
    ~HpcmClassFactory() { g_dllRefCount.fetch_sub(1); }

    IFACEMETHODIMP QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == IID_IUnknown || riid == IID_IClassFactory) {
            *ppv = static_cast<IClassFactory*>(this);
            AddRef(); return S_OK;
        }
        *ppv = nullptr; return E_NOINTERFACE;
    }
    IFACEMETHODIMP_(ULONG) AddRef() override { return ++ref_; }
    IFACEMETHODIMP_(ULONG) Release() override {
        ULONG r = --ref_;
        if (r == 0) delete this;
        return r;
    }
    IFACEMETHODIMP CreateInstance(IUnknown* pUnkOuter, REFIID riid, void** ppv) override {
        if (pUnkOuter) return CLASS_E_NOAGGREGATION;
        IUnknown* obj = is_thumb_
            ? static_cast<IUnknown*>(static_cast<IInitializeWithStream*>(new HpcmThumbnailProvider()))
            : static_cast<IUnknown*>(new HpcmWicDecoder());
        HRESULT hr = obj->QueryInterface(riid, ppv);
        obj->Release();
        return hr;
    }
    IFACEMETHODIMP LockServer(BOOL fLock) override {
        if (fLock) g_dllRefCount.fetch_add(1);
        else g_dllRefCount.fetch_sub(1);
        return S_OK;
    }

private:
    std::atomic<ULONG> ref_{1};
    bool is_thumb_;
};

// Registry helpers
bool set_reg_sz(HKEY root, const wchar_t* subkey, const wchar_t* name, const wchar_t* val) {
    HKEY hk = nullptr;
    if (RegCreateKeyExW(root, subkey, 0, nullptr, 0, KEY_WRITE, nullptr, &hk, nullptr) != ERROR_SUCCESS) return false;
    LSTATUS st = RegSetValueExW(hk, name, 0, REG_SZ, (const BYTE*)val, (DWORD)((wcslen(val) + 1) * sizeof(wchar_t)));
    RegCloseKey(hk);
    return st == ERROR_SUCCESS;
}

bool set_reg_dword(HKEY root, const wchar_t* subkey, const wchar_t* name, DWORD val) {
    HKEY hk = nullptr;
    if (RegCreateKeyExW(root, subkey, 0, nullptr, 0, KEY_WRITE, nullptr, &hk, nullptr) != ERROR_SUCCESS) return false;
    LSTATUS st = RegSetValueExW(hk, name, 0, REG_DWORD, (const BYTE*)&val, sizeof(val));
    RegCloseKey(hk);
    return st == ERROR_SUCCESS;
}

bool set_reg_bin(HKEY root, const wchar_t* subkey, const wchar_t* name, const void* val, DWORD len) {
    HKEY hk = nullptr;
    if (RegCreateKeyExW(root, subkey, 0, nullptr, 0, KEY_WRITE, nullptr, &hk, nullptr) != ERROR_SUCCESS) return false;
    LSTATUS st = RegSetValueExW(hk, name, 0, REG_BINARY, (const BYTE*)val, len);
    RegCloseKey(hk);
    return st == ERROR_SUCCESS;
}

HRESULT register_codec(HKEY root) {
    std::wstring dll = get_dll_path();
    const wchar_t* decClsid   = L"{B7E21F4A-8C3D-4A91-9E5F-2D6B4C8A1F01}";
    const wchar_t* fmtGuid    = L"{A3F90C12-5D4E-4B8A-8F21-7C6E9D2A4B02}";
    const wchar_t* thumbClsid = L"{C8D32E5B-9F4A-4C12-8A6E-3E7C5D9B2A03}";
    const wchar_t* vendorGuid = L"{D2A41B8C-6E2F-4F91-A12B-8C4E5F6A7B04}";
    const wchar_t* bgraGuid   = L"{6FDDC324-4E03-4BFE-B185-3D77768DC90F}";
    const wchar_t* wicCatDec  = L"{7ED96837-96F0-4812-B211-F13C24117ED3}";
    const wchar_t* thumbIid   = L"{E357FCCD-A995-4576-B01F-234630154E96}";

    std::wstring base = (root == HKEY_CURRENT_USER) ? L"Software\\Classes\\" : L"Software\\Classes\\";
    std::wstring kDec = base + L"CLSID\\" + decClsid;

    if (!set_reg_sz(root, kDec.c_str(), nullptr, L"HPCM Neural Image Decoder")) return E_ACCESSDENIED;
    set_reg_sz(root, (kDec + L"\\InprocServer32").c_str(), nullptr, dll.c_str());
    set_reg_sz(root, (kDec + L"\\InprocServer32").c_str(), L"ThreadingModel", L"Both");

    set_reg_sz(root, kDec.c_str(), L"Author", L"HPCM Win");
    set_reg_sz(root, kDec.c_str(), L"FriendlyName", L"HPCM Neural Image Decoder");
    set_reg_sz(root, kDec.c_str(), L"Version", L"2.5.0.0");
    set_reg_sz(root, kDec.c_str(), L"SpecVersion", L"1.0.0.0");
    set_reg_sz(root, kDec.c_str(), L"Vendor", vendorGuid);
    set_reg_sz(root, kDec.c_str(), L"ContainerFormat", fmtGuid);
    set_reg_sz(root, kDec.c_str(), L"MimeTypes", L"image/x-hpcm");
    set_reg_sz(root, kDec.c_str(), L"FileExtensions", L".hpcm");
    set_reg_dword(root, kDec.c_str(), L"SupportsAnimation", 0);
    set_reg_dword(root, kDec.c_str(), L"SupportMultiframe", 0);
    set_reg_dword(root, kDec.c_str(), L"SupportLossless", 0);

    // Supported pixel format (32bppBGRA)
    set_reg_sz(root, (kDec + L"\\Formats\\" + bgraGuid).c_str(), nullptr, L"");

    // Pattern 0: magic bytes "HPCMBIT2" at offset 0
    const uint8_t pat[8]  = {'H','P','C','M','B','I','T','2'};
    const uint8_t mask[8] = {0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF};
    std::wstring kPat = kDec + L"\\Patterns\\0";
    set_reg_dword(root, kPat.c_str(), L"Position", 0);
    set_reg_dword(root, kPat.c_str(), L"Length", 8);
    set_reg_bin(root, kPat.c_str(), L"Pattern", pat, 8);
    set_reg_bin(root, kPat.c_str(), L"Mask", mask, 8);

    // Register in WIC Bitmap Decoders category
    std::wstring kCat = base + L"CLSID\\" + wicCatDec + L"\\Instance\\" + decClsid;
    set_reg_sz(root, kCat.c_str(), L"CLSID", decClsid);
    set_reg_sz(root, kCat.c_str(), L"FriendlyName", L"HPCM Neural Image Decoder");

    // Register Explorer IThumbnailProvider
    std::wstring kTh = base + L"CLSID\\" + thumbClsid;
    set_reg_sz(root, kTh.c_str(), nullptr, L"HPCM Thumbnail Provider");
    set_reg_sz(root, (kTh + L"\\InprocServer32").c_str(), nullptr, dll.c_str());
    set_reg_sz(root, (kTh + L"\\InprocServer32").c_str(), L"ThreadingModel", L"Both");

    set_reg_sz(root, (base + L".hpcm").c_str(), L"Content Type", L"image/x-hpcm");
    set_reg_sz(root, (base + L".hpcm").c_str(), L"PerceivedType", L"image");
    set_reg_sz(root, (base + L".hpcm\\ShellEx\\" + thumbIid).c_str(), nullptr, thumbClsid);

    SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, nullptr, nullptr);
    return S_OK;
}

HRESULT unregister_codec(HKEY root) {
    std::wstring base = L"Software\\Classes\\";
    RegDeleteTreeW(root, (base + L"CLSID\\{B7E21F4A-8C3D-4A91-9E5F-2D6B4C8A1F01}").c_str());
    RegDeleteTreeW(root, (base + L"CLSID\\{7ED96837-96F0-4812-B211-F13C24117ED3}\\Instance\\{B7E21F4A-8C3D-4A91-9E5F-2D6B4C8A1F01}").c_str());
    RegDeleteTreeW(root, (base + L"CLSID\\{C8D32E5B-9F4A-4C12-8A6E-3E7C5D9B2A03}").c_str());
    RegDeleteTreeW(root, (base + L".hpcm\\ShellEx\\{E357FCCD-A995-4576-B01F-234630154E96}").c_str());
    SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, nullptr, nullptr);
    return S_OK;
}

} // namespace

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_hModule = hinst;
        DisableThreadLibraryCalls(hinst);
    }
    return TRUE;
}

STDAPI DllCanUnloadNow(void) {
    if (g_dllRefCount.load() == 0) {
        InProcDecoderCache::instance().release_if_idle();
        return S_OK;
    }
    return S_FALSE;
}

STDAPI DllGetClassObject(REFCLSID rclsid, REFIID riid, LPVOID* ppv) {
    if (!ppv) return E_POINTER;
    *ppv = nullptr;
    if (rclsid == CLSID_HpcmWicDecoder) {
        HpcmClassFactory* f = new HpcmClassFactory(false);
        HRESULT hr = f->QueryInterface(riid, ppv);
        f->Release();
        return hr;
    }
    if (rclsid == CLSID_HpcmThumbnailProvider) {
        HpcmClassFactory* f = new HpcmClassFactory(true);
        HRESULT hr = f->QueryInterface(riid, ppv);
        f->Release();
        return hr;
    }
    return CLASS_E_CLASSNOTAVAILABLE;
}

STDAPI DllRegisterServer(void) {
    // Register in HKLM if admin, always register in HKCU so non-admin installs work out of the box!
    register_codec(HKEY_LOCAL_MACHINE);
    return register_codec(HKEY_CURRENT_USER);
}

STDAPI DllUnregisterServer(void) {
    unregister_codec(HKEY_LOCAL_MACHINE);
    return unregister_codec(HKEY_CURRENT_USER);
}

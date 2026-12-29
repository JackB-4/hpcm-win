// hpcm_gui.exe - Ultra-lightweight (~130 KB) native Win32 GUI & silent Windows Photos launcher for HPCM v2
// Zero Python, zero Electron, zero runtime bloat. Supports drag-and-drop, GPU/CPU selection,
// instant encode/decode, embedded preview thumbnails, silent Windows Photos opening (--open-photos),
// one-click OTA updates, and clean uninstall.
#define NOMINMAX
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <shellapi.h>
#include <shlobj.h>

#include "../include/hpcm_capi.h"
#include "../include/hpcm_format.h"
#include "../include/hpcm_ipc.h"
#include "../include/hpcm_progress.h"
#include "../include/hpcm_wic_io.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "comctl32.lib")
#pragma comment(lib, "comdlg32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "oleaut32.lib")
#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "advapi32.lib")

namespace fs = std::filesystem;

namespace {

static constexpr const wchar_t* PHOTOS_PROGID = L"AppX43hnxtbyyps62jhe9sqpdzxn1790zetc";

enum ControlIds : int {
    ID_EDIT_INPUT    = 101,
    ID_BTN_BROWSE_IN = 102,
    ID_COMBO_DEVICE  = 104,
    ID_CHK_THUMB     = 105,
    ID_BTN_ENCODE    = 106,
    ID_BTN_DECODE    = 107,
    ID_BTN_OPEN      = 108,
    ID_BTN_UPDATE    = 109,
    ID_BTN_UNINSTALL = 112,
    ID_EDIT_LOG      = 110,
    ID_STATUS        = 111,
};

static constexpr UINT WM_APP_LOG = WM_APP + 1;
static constexpr UINT WM_APP_DONE = WM_APP + 2;
static constexpr UINT WM_APP_STATUS = WM_APP + 3;

HWND g_hwnd = nullptr;
HWND g_edIn, g_cbDev, g_chkThumb, g_edLog, g_status;
HFONT g_font = nullptr, g_fontBold = nullptr;
HpcmContext* g_ctx = nullptr;
std::string g_loadedModel;
HpcmDevice g_loadedDev = HPCM_DEVICE_AUTO;
bool g_busy = false;

std::wstring get_exe_dir() {
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    return fs::path(buf).parent_path().wstring();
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

std::string find_model_for_hash(uint64_t required_hash) {
    std::vector<fs::path> dirs = {
        fs::path(get_local_appdata_hpcm()) / L"models",
        fs::path(get_exe_dir()) / L"models",
        fs::path(get_exe_dir()),
    };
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
                if (required_hash != 0 && hdr.model_hash == required_hash) return u8;
                std::wstring stem = ent.path().stem().wstring();
                for (auto& c : stem) c = (wchar_t)towlower(c);
                int rank = 1;
                if (stem == L"hpcm") rank = 4;
                else if (stem.find(L"hpcm") != std::wstring::npos) rank = 3;
                else if (stem.find(L"general") != std::wstring::npos) rank = 2;
                if (rank > best_rank) { best_rank = rank; fallback = u8; }
            }
        }
    }
    return fallback;
}

void start_service_bg() {
    fs::path svc = fs::path(get_exe_dir()) / L"hpcm_svc.exe";
    if (!fs::exists(svc)) svc = fs::path(get_local_appdata_hpcm()) / L"bin" / L"hpcm_svc.exe";
    if (!fs::exists(svc)) return;
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    std::wstring cmd = L"\"" + svc.wstring() + L"\" --idle-timeout 300";
    if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
}

// Launch image specifically in Microsoft Windows Photos (falls back cleanly to default viewer if Photos is absent)
bool launch_in_windows_photos(const fs::path& img_path) {
    HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    bool launched = false;
    HKEY hk = nullptr;
    if (RegOpenKeyExW(HKEY_CLASSES_ROOT, PHOTOS_PROGID, 0, KEY_READ, &hk) == ERROR_SUCCESS) {
        RegCloseKey(hk);
        SHELLEXECUTEINFOW sei = {};
        sei.cbSize = sizeof(sei);
        sei.fMask = SEE_MASK_CLASSNAME | SEE_MASK_FLAG_NO_UI;
        sei.lpVerb = L"open";
        sei.lpFile = img_path.c_str();
        sei.lpClass = PHOTOS_PROGID;
        sei.nShow = SW_SHOWNORMAL;
        launched = (ShellExecuteExW(&sei) != FALSE);
    }
    if (!launched) {
        HINSTANCE r = ShellExecuteW(nullptr, L"open", img_path.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        launched = ((INT_PTR)r > 32);
    }
    if (SUCCEEDED(hr)) CoUninitialize();
    return launched;
}

uint64_t fnv1a_64(const void* data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int open_hpcm_in_photos_silent(const std::wstring& hpcm_wpath) {
    fs::path p(hpcm_wpath);
    std::error_code ec;
    if (!fs::exists(p, ec)) {
        MessageBoxW(nullptr, (L"File not found:\n" + hpcm_wpath).c_str(), L"HPCM", MB_ICONERROR);
        return 1;
    }

    // Read .hpcm file bytes
    std::vector<uint8_t> blob;
    HANDLE hf = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        MessageBoxW(nullptr, (L"Cannot open file:\n" + hpcm_wpath).c_str(), L"HPCM", MB_ICONERROR);
        return 1;
    }
    LARGE_INTEGER sz = {};
    GetFileSizeEx(hf, &sz);
    blob.resize((size_t)sz.QuadPart);
    DWORD rd = 0;
    BOOL rok = ReadFile(hf, blob.data(), (DWORD)blob.size(), &rd, nullptr);
    CloseHandle(hf);
    if (!rok || rd != blob.size() || blob.size() < 16) {
        MessageBoxW(nullptr, L"Invalid or unreadable .hpcm file.", L"HPCM", MB_ICONERROR);
        return 1;
    }

    // Decode via warm background service first (~25-30ms on GPU), falling back in-proc if cold.
    // Show native Windows 11 progress bar only if decoding exceeds 150 ms (zero flicker on fast GPU opens!).
    HpcmFileInfo probe_info = {};
    bool have_probe = (hpcm_probe_memory(blob.data(), blob.size(), &probe_info) == 0);

    hpcm::ScopedWindowsProgress progress(
        L"HPCM - Opening Image",
        L"Opening " + p.filename().wstring(),
        L"Preparing image for Windows Photos...",
        150,
        true,
        false);
    if (have_probe) progress.set_image_info(probe_info.width, probe_info.height, false);

    auto ipc_prog = [&progress](int32_t pct, int32_t cap, const char* stage) -> bool {
        progress.update_utf8(pct, cap, stage);
        return !progress.is_cancelled();
    };

    std::vector<uint8_t> bgra;
    uint8_t* raw_pix = nullptr;
    uint32_t w = 0, h = 0;
    bool cancelled = false;
    bool ok = hpcm_ipc::client_decode_via_service(
        blob.data(), blob.size(), true, bgra, w, h, nullptr, nullptr,
        ipc_prog, &cancelled, progress.cancel_event());
    if (!ok && !cancelled && !progress.is_cancelled()) {
        start_service_bg();
        progress.update(0, 0, L"Loading neural codec...");
        HpcmFileInfo info = {};
        if (hpcm_probe_memory(blob.data(), blob.size(), &info) != 0) {
            progress.close();
            MessageBoxW(nullptr, hpcm::utf8_to_wide(hpcm_last_error()).c_str(), L"HPCM", MB_ICONERROR);
            return 1;
        }
        std::string mp = find_model_for_hash(info.model_hash);
        if (mp.empty()) {
            progress.close();
            MessageBoxW(nullptr, L"No matching .hpcmq model found in %LOCALAPPDATA%\\HPCM\\models.", L"HPCM", MB_ICONWARNING);
            return 1;
        }
        HpcmContext* ctx = hpcm_create(mp.c_str(), HPCM_DEVICE_AUTO, 0);
        if (ctx) {
            hpcm_set_progress_callback(ctx, &hpcm::ScopedWindowsProgress::capi_callback, &progress);
            int32_t rc = hpcm_decode_memory(ctx, blob.data(), blob.size(), 1, &raw_pix, &w, &h, nullptr);
            if (rc == 0 && raw_pix) {
                ok = true;
            } else if (rc == -99) {
                cancelled = true;
            }
            hpcm_destroy(ctx);
        }
    }
    if (cancelled || progress.is_cancelled()) {
        if (raw_pix) hpcm_free(raw_pix);
        progress.close();
        return 0;
    }
    if (!ok) {
        if (raw_pix) hpcm_free(raw_pix);
        progress.close();
        MessageBoxW(nullptr, L"Failed to decode .hpcm image.", L"HPCM", MB_ICONERROR);
        return 1;
    }

    progress.update(985, 998, L"Opening in Windows Photos...");

    // Save instant uncompressed 32-bit BMP into %TEMP%\hpcm_view\<hash>\<stem>.bmp (~15 ms on 13 MP vs ~1,930 ms PNG!)
    // and prune cached previews older than 1 hour.
    fs::path view_dir = fs::temp_directory_path(ec) / L"hpcm_view";
    fs::create_directories(view_dir, ec);
    {
        auto cutoff = fs::file_time_type::clock::now() - std::chrono::hours(1);
        for (auto& ent : fs::directory_iterator(view_dir, ec)) {
            auto ft = ent.last_write_time(ec);
            if (!ec && ft < cutoff) {
                std::error_code rm_ec;
                if (ent.is_directory(rm_ec)) fs::remove_all(ent.path(), rm_ec);
                else fs::remove(ent.path(), rm_ec);
            }
        }
    }

    std::wstring hash_key = p.wstring() + L"|" + std::to_wstring(blob.size());
    uint64_t h64 = fnv1a_64(hash_key.data(), hash_key.size() * sizeof(wchar_t));
    wchar_t hex[20];
    swprintf_s(hex, L"%08llx", (unsigned long long)(h64 & 0xFFFFFFFFULL));
    fs::path sub_dir = view_dir / hex;
    fs::create_directories(sub_dir, ec);
    fs::path out_bmp = sub_dir / (p.stem().wstring() + L".bmp");

    std::string werr;
    const uint8_t* bmp_ptr = raw_pix ? raw_pix : bgra.data();
    bool saved = hpcm::fast_save_bmp_bgra(hpcm::wide_to_utf8(out_bmp.wstring()), bmp_ptr, w, h, werr);
    if (raw_pix) hpcm_free(raw_pix);
    if (!saved) {
        progress.close();
        MessageBoxW(nullptr, hpcm::utf8_to_wide(werr).c_str(), L"HPCM", MB_ICONERROR);
        return 1;
    }

    progress.finish();
    launch_in_windows_photos(out_bmp);
    return 0;
}

// Explorer right-click "Compress to .hpcm" with native Windows transfer progress dialog (zero console window!)
int encode_file_with_progress(const std::wstring& in_wpath) {
    fs::path in_p(in_wpath);
    std::error_code ec;
    if (!fs::exists(in_p, ec)) {
        MessageBoxW(nullptr, (L"File not found:\n" + in_wpath).c_str(), L"HPCM", MB_ICONERROR);
        return 1;
    }
    fs::path out_p = in_p;
    out_p.replace_extension(L".hpcm");

    hpcm::ScopedWindowsProgress progress(
        L"HPCM - Compressing",
        L"Compressing " + in_p.filename().wstring() + L" -> " + out_p.filename().wstring(),
        L"Loading image...",
        0,
        true,
        true);

    std::vector<uint8_t> rgb;
    uint32_t w = 0, h = 0;
    std::string err;
    if (!hpcm::wic_load_rgb8(hpcm::wide_to_utf8(in_p.wstring()), rgb, w, h, err)) {
        progress.close();
        MessageBoxW(nullptr, hpcm::utf8_to_wide(err).c_str(), L"HPCM", MB_ICONERROR);
        return 1;
    }
    if (progress.is_cancelled()) { progress.close(); return 0; }
    progress.set_image_info(w, h, true);
    progress.update(0, 0, L"Starting neural encoder...");

    auto ipc_prog = [&progress](int32_t pct, int32_t cap, const char* stage) -> bool {
        progress.update_utf8(pct, cap, stage);
        return !progress.is_cancelled();
    };

    std::vector<uint8_t> hpcm_bytes;
    bool cancelled = false;
    bool ok = hpcm_ipc::client_encode_via_service(
        rgb.data(), w, h, 160, hpcm_bytes, nullptr, nullptr,
        ipc_prog, &cancelled, progress.cancel_event());
    if (!ok && !cancelled && !progress.is_cancelled()) {
        start_service_bg();
        progress.update(0, 0, L"Loading neural codec...");
        std::string mp = find_model_for_hash(0);
        if (mp.empty()) {
            progress.close();
            MessageBoxW(nullptr, L"No .hpcmq model found in %LOCALAPPDATA%\\HPCM\\models.", L"HPCM", MB_ICONWARNING);
            return 1;
        }
        HpcmContext* ctx = hpcm_create(mp.c_str(), HPCM_DEVICE_AUTO, 0);
        if (!ctx) {
            progress.close();
            MessageBoxW(nullptr, hpcm::utf8_to_wide(hpcm_last_error()).c_str(), L"HPCM", MB_ICONERROR);
            return 1;
        }
        hpcm_set_progress_callback(ctx, &hpcm::ScopedWindowsProgress::capi_callback, &progress);
        uint8_t* buf = nullptr;
        size_t sz = 0;
        int32_t rc = hpcm_encode_rgb(ctx, rgb.data(), w, h, w * 3, 160, &buf, &sz, nullptr);
        if (rc == 0 && buf) {
            hpcm_bytes.assign(buf, buf + sz);
            hpcm_free(buf);
            ok = true;
        } else if (rc == -99) {
            cancelled = true;
        } else {
            err = hpcm_last_error();
        }
        hpcm_destroy(ctx);
    }

    if (cancelled || progress.is_cancelled()) {
        progress.close();
        return 0;
    }
    if (!ok || hpcm_bytes.empty()) {
        progress.close();
        MessageBoxW(nullptr, hpcm::utf8_to_wide(err.empty() ? "Compression failed." : err).c_str(), L"HPCM", MB_ICONERROR);
        return 1;
    }

    progress.update(990, 998, L"Writing .hpcm file...");
    HANDLE hf = CreateFileW(out_p.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        progress.close();
        MessageBoxW(nullptr, (L"Could not write output file:\n" + out_p.wstring()).c_str(), L"HPCM", MB_ICONERROR);
        return 1;
    }
    DWORD wr = 0;
    BOOL wok = WriteFile(hf, hpcm_bytes.data(), (DWORD)hpcm_bytes.size(), &wr, nullptr);
    CloseHandle(hf);
    if (!wok || wr != hpcm_bytes.size()) {
        progress.close();
        MessageBoxW(nullptr, L"Failed to write compressed .hpcm file.", L"HPCM", MB_ICONERROR);
        return 1;
    }

    SHChangeNotify(SHCNE_CREATE, SHCNF_PATHW | SHCNF_FLUSHNOWAIT, out_p.c_str(), nullptr);
    progress.finish();
    return 0;
}

// Explorer right-click "Convert to PNG" with native Windows transfer progress dialog (zero console window!)
int decode_file_with_progress(const std::wstring& in_wpath) {
    fs::path in_p(in_wpath);
    std::error_code ec;
    if (!fs::exists(in_p, ec)) {
        MessageBoxW(nullptr, (L"File not found:\n" + in_wpath).c_str(), L"HPCM", MB_ICONERROR);
        return 1;
    }
    fs::path out_p = in_p;
    out_p.replace_extension(L".png");

    hpcm::ScopedWindowsProgress progress(
        L"HPCM - Decoding",
        L"Decoding " + in_p.filename().wstring() + L" -> " + out_p.filename().wstring(),
        L"Reading compressed image...",
        0,
        true,
        false);

    std::vector<uint8_t> blob;
    HANDLE hf = CreateFileW(in_p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        progress.close();
        MessageBoxW(nullptr, (L"Cannot open file:\n" + in_wpath).c_str(), L"HPCM", MB_ICONERROR);
        return 1;
    }
    LARGE_INTEGER sz = {};
    GetFileSizeEx(hf, &sz);
    blob.resize((size_t)sz.QuadPart);
    DWORD rd = 0;
    BOOL rok = ReadFile(hf, blob.data(), (DWORD)blob.size(), &rd, nullptr);
    CloseHandle(hf);
    if (!rok || rd != blob.size() || blob.size() < 16) {
        progress.close();
        MessageBoxW(nullptr, L"Invalid or unreadable .hpcm file.", L"HPCM", MB_ICONERROR);
        return 1;
    }
    if (progress.is_cancelled()) { progress.close(); return 0; }
    {
        HpcmFileInfo probe_info = {};
        if (hpcm_probe_memory(blob.data(), blob.size(), &probe_info) == 0) {
            progress.set_image_info(probe_info.width, probe_info.height, false);
        }
    }
    progress.update(0, 0, L"Starting neural decoder...");

    auto ipc_prog = [&progress](int32_t pct, int32_t cap, const char* stage) -> bool {
        progress.update_utf8(pct, cap, stage);
        return !progress.is_cancelled();
    };

    std::vector<uint8_t> bgra;
    uint32_t w = 0, h = 0;
    bool cancelled = false;
    bool ok = hpcm_ipc::client_decode_via_service(
        blob.data(), blob.size(), true, bgra, w, h, nullptr, nullptr,
        ipc_prog, &cancelled, progress.cancel_event());
    if (!ok && !cancelled && !progress.is_cancelled()) {
        start_service_bg();
        progress.update(0, 0, L"Loading neural codec...");
        HpcmFileInfo info = {};
        if (hpcm_probe_memory(blob.data(), blob.size(), &info) != 0) {
            progress.close();
            MessageBoxW(nullptr, hpcm::utf8_to_wide(hpcm_last_error()).c_str(), L"HPCM", MB_ICONERROR);
            return 1;
        }
        std::string mp = find_model_for_hash(info.model_hash);
        if (mp.empty()) {
            progress.close();
            MessageBoxW(nullptr, L"No matching .hpcmq model found in %LOCALAPPDATA%\\HPCM\\models.", L"HPCM", MB_ICONWARNING);
            return 1;
        }
        HpcmContext* ctx = hpcm_create(mp.c_str(), HPCM_DEVICE_AUTO, 0);
        if (ctx) {
            hpcm_set_progress_callback(ctx, &hpcm::ScopedWindowsProgress::capi_callback, &progress);
            uint8_t* pix = nullptr;
            int32_t rc = hpcm_decode_memory(ctx, blob.data(), blob.size(), 1, &pix, &w, &h, nullptr);
            if (rc == 0 && pix) {
                bgra.assign(pix, pix + (size_t)w * h * 4);
                hpcm_free(pix);
                ok = true;
            } else if (rc == -99) {
                cancelled = true;
            }
            hpcm_destroy(ctx);
        }
    }
    if (cancelled || progress.is_cancelled()) {
        progress.close();
        return 0;
    }
    if (!ok) {
        progress.close();
        MessageBoxW(nullptr, L"Failed to decode .hpcm file.", L"HPCM", MB_ICONERROR);
        return 1;
    }

    progress.update(980, 998, L"Saving PNG image...");
    std::string werr;
    if (!hpcm::wic_save_png_rgba(hpcm::wide_to_utf8(out_p.wstring()), bgra.data(), w, h, true, werr)) {
        progress.close();
        MessageBoxW(nullptr, hpcm::utf8_to_wide(werr).c_str(), L"HPCM", MB_ICONERROR);
        return 1;
    }

    SHChangeNotify(SHCNE_CREATE, SHCNF_PATHW | SHCNF_FLUSHNOWAIT, out_p.c_str(), nullptr);
    progress.finish();
    return 0;
}

void post_status(const std::wstring& msg) {
    auto* s = new std::wstring(msg);
    PostMessageW(g_hwnd, WM_APP_STATUS, 0, (LPARAM)s);
}

int32_t gui_progress_cb(int32_t permille, int32_t /*cap*/, const char* stage, void* /*ud*/) {
    if (permille < 0) return 0;
    if (stage && stage[0] == '@') return 0;
    wchar_t buf[256];
    std::wstring st = stage ? hpcm::utf8_to_wide(stage) : L"Working...";
    swprintf_s(buf, L"%d%% - %s", permille / 10, st.c_str());
    post_status(buf);
    return 0;
}

void post_log(const std::wstring& msg) {
    auto* s = new std::wstring(msg);
    PostMessageW(g_hwnd, WM_APP_LOG, 0, (LPARAM)s);
}

void append_log(const std::wstring& msg) {
    int len = GetWindowTextLengthW(g_edLog);
    SendMessageW(g_edLog, EM_SETSEL, len, len);
    std::wstring line = msg + L"\r\n";
    SendMessageW(g_edLog, EM_REPLACESEL, FALSE, (LPARAM)line.c_str());
}

HpcmDevice selected_device() {
    int idx = (int)SendMessageW(g_cbDev, CB_GETCURSEL, 0, 0);
    if (idx == 1) return HPCM_DEVICE_GPU;
    if (idx == 2) return HPCM_DEVICE_CUDA;
    if (idx == 3) return HPCM_DEVICE_VULKAN;
    if (idx == 4) return HPCM_DEVICE_D3D12;
    if (idx == 5) return HPCM_DEVICE_CPU;
    return HPCM_DEVICE_AUTO;
}

std::string default_model_utf8(uint64_t required_hash = 0) {
    return find_model_for_hash(required_hash);
}

std::wstring get_input_path() {
    int n = GetWindowTextLengthW(g_edIn);
    std::wstring s(n + 1, L'\0');
    GetWindowTextW(g_edIn, s.data(), n + 1);
    s.resize(wcslen(s.c_str()));
    return s;
}

void run_encode(bool /*unused*/) {
    if (g_busy) return;
    std::wstring in_w = get_input_path();
    if (in_w.empty() || !fs::exists(in_w)) {
        MessageBoxW(g_hwnd, L"Please choose or drag-and-drop an input image first.", L"HPCM", MB_ICONINFORMATION);
        return;
    }
    std::string mp = default_model_utf8(0);
    if (mp.empty()) {
        MessageBoxW(g_hwnd, L"HPCM.hpcmq model not found in %LOCALAPPDATA%\\HPCM\\models. Run `hpcm update` to restore it.", L"HPCM", MB_ICONWARNING);
        return;
    }
    HpcmDevice dev = selected_device();
    int thumb = (SendMessageW(g_chkThumb, BM_GETCHECK, 0, 0) == BST_CHECKED) ? 160 : 0;
    fs::path out_p = fs::path(in_w); out_p.replace_extension(L".hpcm");

    g_busy = true;
    SetWindowTextW(g_status, L"Encoding...");
    std::thread([in_w, out_p, mp, dev, thumb]() {
        if (!g_ctx || g_loadedModel != mp || g_loadedDev != dev) {
            post_log(L"Loading quantized model...");
            if (g_ctx) { hpcm_destroy(g_ctx); g_ctx = nullptr; }
            g_ctx = hpcm_create(mp.c_str(), dev, 0);
            if (!g_ctx) {
                post_log(L"ERROR: " + hpcm::utf8_to_wide(hpcm_last_error()));
                PostMessageW(g_hwnd, WM_APP_DONE, 0, 0);
                return;
            }
            g_loadedModel = mp; g_loadedDev = dev;
            post_log(L"Ready on " + hpcm::utf8_to_wide(hpcm_device_name(g_ctx)));
        }
        HpcmStats st = {};
        hpcm_set_progress_callback(g_ctx, &gui_progress_cb, nullptr);
        std::string in_u8 = hpcm::wide_to_utf8(in_w);
        std::string out_u8 = hpcm::wide_to_utf8(out_p.wstring());
        int rc = hpcm_encode_file(g_ctx, in_u8.c_str(), out_u8.c_str(), thumb, &st);
        hpcm_set_progress_callback(g_ctx, nullptr, nullptr);
        if (rc != 0) {
            post_log(L"Encode failed: " + hpcm::utf8_to_wide(hpcm_last_error()));
        } else {
            double orig_kb = fs::file_size(in_w) / 1024.0;
            double new_kb = st.total_bytes / 1024.0;
            double bpp = (double)(st.y_bytes + st.z_bytes) * 8.0 / (double)((uint64_t)st.width * st.height);
            wchar_t msg[512];
            swprintf_s(msg, L"Encoded %ux%u in %.1f ms (%S): %.1f KB -> %.1f KB (%.4f bpp) -> %s",
                       st.width, st.height, st.elapsed_ms, st.device_name, orig_kb, new_kb, bpp, out_p.filename().c_str());
            post_log(msg);
        }
        PostMessageW(g_hwnd, WM_APP_DONE, 0, 0);
    }).detach();
}

void run_decode(bool open_after) {
    if (g_busy) return;
    std::wstring in_w = get_input_path();
    if (in_w.empty() || !fs::exists(in_w)) {
        MessageBoxW(g_hwnd, L"Please choose or drag-and-drop a .hpcm file first.", L"HPCM", MB_ICONINFORMATION);
        return;
    }
    HpcmFileInfo info = {};
    uint64_t req_hash = (hpcm_probe_file(hpcm::wide_to_utf8(in_w).c_str(), &info) == 0) ? info.model_hash : 0;
    std::string mp = default_model_utf8(req_hash);
    if (mp.empty()) {
        MessageBoxW(g_hwnd, L"HPCM.hpcmq model not found in %LOCALAPPDATA%\\HPCM\\models. Run `hpcm update` to restore it.", L"HPCM", MB_ICONWARNING);
        return;
    }
    HpcmDevice dev = selected_device();
    fs::path out_p = open_after
        ? (fs::temp_directory_path() / (fs::path(in_w).stem().wstring() + L"_decoded.bmp"))
        : fs::path(in_w).replace_extension(L".png");

    g_busy = true;
    SetWindowTextW(g_status, L"Decoding...");
    std::thread([in_w, out_p, mp, dev, open_after]() {
        if (!g_ctx || g_loadedModel != mp || g_loadedDev != dev) {
            post_log(L"Loading quantized model...");
            if (g_ctx) { hpcm_destroy(g_ctx); g_ctx = nullptr; }
            g_ctx = hpcm_create(mp.c_str(), dev, 0);
            if (!g_ctx) {
                post_log(L"ERROR: " + hpcm::utf8_to_wide(hpcm_last_error()));
                PostMessageW(g_hwnd, WM_APP_DONE, 0, 0);
                return;
            }
            g_loadedModel = mp; g_loadedDev = dev;
            post_log(L"Ready on " + hpcm::utf8_to_wide(hpcm_device_name(g_ctx)));
        }
        HpcmStats st = {};
        hpcm_set_progress_callback(g_ctx, &gui_progress_cb, nullptr);
        int rc = hpcm_decode_file(g_ctx, hpcm::wide_to_utf8(in_w).c_str(), hpcm::wide_to_utf8(out_p.wstring()).c_str(), &st);
        hpcm_set_progress_callback(g_ctx, nullptr, nullptr);
        if (rc != 0) {
            post_log(L"Decode failed: " + hpcm::utf8_to_wide(hpcm_last_error()));
        } else {
            wchar_t msg[512];
            swprintf_s(msg, L"Decoded %ux%u in %.1f ms (%S) -> %s",
                       st.width, st.height, st.elapsed_ms, st.device_name, out_p.filename().c_str());
            post_log(msg);
            if (open_after) launch_in_windows_photos(out_p);
        }
        PostMessageW(g_hwnd, WM_APP_DONE, 0, 0);
    }).detach();
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE: {
        UINT dpi = GetDpiForWindow(hwnd);
        if (dpi == 0) dpi = 96;
        auto S = [&](int v) -> int { return MulDiv(v, (int)dpi, 96); };
        if (dpi != 96) {
            SetWindowPos(hwnd, nullptr, 0, 0, S(650), S(480), SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
        }
        g_font = CreateFontW(-S(15), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
        g_fontBold = CreateFontW(-S(20), 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");

        auto mk = [&](const wchar_t* cls, const wchar_t* txt, DWORD style, int x, int y, int w, int h, int id, bool bold = false) {
            HWND c = CreateWindowExW(0, cls, txt, WS_CHILD | WS_VISIBLE | style, S(x), S(y), S(w), S(h), hwnd, (HMENU)(intptr_t)id, nullptr, nullptr);
            SendMessageW(c, WM_SETFONT, (WPARAM)(bold ? g_fontBold : g_font), TRUE);
            return c;
        };

        mk(L"STATIC", L"HPCM v2.5.3 - Neural Image Codec (CUDA / Vulkan XMX+WMMA / D3D12 + CPU)", 0, 16, 12, 610, 28, 0, true);
        mk(L"STATIC", L"Input image or .hpcm (drag & drop supported):", 0, 16, 50, 360, 20, 0);
        g_edIn = mk(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL, 16, 72, 500, 26, ID_EDIT_INPUT);
        mk(L"BUTTON", L"Browse...", BS_PUSHBUTTON, 526, 71, 90, 28, ID_BTN_BROWSE_IN);

        mk(L"STATIC", L"Device:", 0, 16, 112, 60, 20, 0);
        g_cbDev = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST, 82, 108, 534, 180, ID_COMBO_DEVICE);
        SendMessageW(g_cbDev, CB_ADDSTRING, 0, (LPARAM)L"Auto (CUDA -> Vulkan XMX/WMMA -> D3D12 -> CPU)");
        SendMessageW(g_cbDev, CB_ADDSTRING, 0, (LPARAM)L"GPU (Auto: CUDA / Vulkan / D3D12)");
        SendMessageW(g_cbDev, CB_ADDSTRING, 0, (LPARAM)L"GPU (NVIDIA CUDA PTX)");
        SendMessageW(g_cbDev, CB_ADDSTRING, 0, (LPARAM)L"GPU (Vulkan XMX / AMD WMMA)");
        SendMessageW(g_cbDev, CB_ADDSTRING, 0, (LPARAM)L"GPU (Direct3D 12 SM6.4)");
        SendMessageW(g_cbDev, CB_ADDSTRING, 0, (LPARAM)L"CPU (Auto AVX-512/VNNI/AVX2/SSE)");
        SendMessageW(g_cbDev, CB_SETCURSEL, 0, 0);

        g_chkThumb = mk(L"BUTTON", L"Embed tiny preview thumbnail (instant File Explorer icons)", BS_AUTOCHECKBOX, 16, 146, 460, 22, ID_CHK_THUMB);
        SendMessageW(g_chkThumb, BM_SETCHECK, BST_CHECKED, 0);

        mk(L"BUTTON", L"Encode -> .hpcm", BS_DEFPUSHBUTTON, 16, 180, 130, 34, ID_BTN_ENCODE);
        mk(L"BUTTON", L"Decode -> PNG",   BS_PUSHBUTTON,    154, 180, 120, 34, ID_BTN_DECODE);
        mk(L"BUTTON", L"Decode & Open",   BS_PUSHBUTTON,    282, 180, 120, 34, ID_BTN_OPEN);
        mk(L"BUTTON", L"Update",          BS_PUSHBUTTON,    410, 180, 98,  34, ID_BTN_UPDATE);
        mk(L"BUTTON", L"Uninstall...",    BS_PUSHBUTTON,    516, 180, 100, 34, ID_BTN_UNINSTALL);

        g_edLog = mk(L"EDIT", L"", WS_BORDER | WS_VSCROLL | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL, 16, 226, 600, 175, ID_EDIT_LOG);
        g_status = mk(L"STATIC", L"Ready. Rename image.png <-> image.hpcm or double-click to open in Windows Photos.", 0, 16, 410, 600, 22, ID_STATUS);

        DragAcceptFiles(hwnd, TRUE);
        append_log(L"HPCM v2.5.3 ready. Drop any PNG/JPG/WebP or .hpcm file, or rename files directly in Explorer.");
        return 0;
    }
    case WM_DROPFILES: {
        wchar_t path[MAX_PATH] = {};
        if (DragQueryFileW((HDROP)wp, 0, path, MAX_PATH)) {
            SetWindowTextW(g_edIn, path);
            append_log(std::wstring(L"Loaded: ") + path);
        }
        DragFinish((HDROP)wp);
        return 0;
    }
    case WM_COMMAND: {
        int id = LOWORD(wp);
        if (id == ID_BTN_BROWSE_IN) {
            wchar_t file[MAX_PATH] = {};
            OPENFILENAMEW ofn = {};
            ofn.lStructSize = sizeof(ofn);
            ofn.hwndOwner = hwnd;
            ofn.lpstrFilter = L"Images & HPCM\0*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tif;*.tiff;*.hpcm\0All Files\0*.*\0";
            ofn.lpstrFile = file;
            ofn.nMaxFile = MAX_PATH;
            ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
            if (GetOpenFileNameW(&ofn)) SetWindowTextW(g_edIn, file);
        } else if (id == ID_BTN_ENCODE) {
            run_encode(false);
        } else if (id == ID_BTN_DECODE) {
            run_decode(false);
        } else if (id == ID_BTN_OPEN) {
            run_decode(true);
        } else if (id == ID_BTN_UPDATE) {
            fs::path cli = fs::path(get_exe_dir()) / L"hpcm.exe";
            ShellExecuteW(hwnd, L"open", cli.c_str(), L"update", nullptr, SW_SHOWNORMAL);
        } else if (id == ID_BTN_UNINSTALL) {
            int ans = MessageBoxW(
                hwnd,
                L"Uninstall HPCM Win completely?\n\n"
                L"This removes HPCM Win, the Windows Photos extension, rename watcher, and the downloaded model.",
                L"Uninstall HPCM Win",
                MB_OKCANCEL | MB_ICONWARNING | MB_DEFBUTTON2);
            if (ans == IDOK) {
                DWORD pid = GetCurrentProcessId();
                fs::path app_root = fs::path(get_local_appdata_hpcm());
                fs::path src_ps1 = app_root / L"uninstall.ps1";
                if (!fs::exists(src_ps1)) src_ps1 = fs::path(get_exe_dir()) / L"uninstall.ps1";
                fs::path tmp_ps1 = fs::temp_directory_path() / (L"hpcm_uninstall_" + std::to_wstring(pid) + L".ps1");
                std::wstring args;
                std::error_code ec;
                if (fs::exists(src_ps1, ec) && fs::copy_file(src_ps1, tmp_ps1, fs::copy_options::overwrite_existing, ec)) {
                    args = L"-NoProfile -ExecutionPolicy Bypass -File \"" + tmp_ps1.wstring() +
                           L"\" -Yes -SelfDelete -WaitPid " + std::to_wstring(pid);
                } else {
                    args = L"-NoProfile -ExecutionPolicy Bypass -Command \"& { $s = irm 'https://raw.githubusercontent.com/JackB-4/hpcm-win/main/uninstall.ps1'; & ([scriptblock]::Create($s)) -Yes -WaitPid " +
                           std::to_wstring(pid) + L" }\"";
                }
                ShellExecuteW(nullptr, L"open", L"powershell.exe", args.c_str(), nullptr, SW_SHOWNORMAL);
                DestroyWindow(hwnd);
            }
        }
        return 0;
    }
    case WM_APP_LOG: {
        auto* s = reinterpret_cast<std::wstring*>(lp);
        append_log(*s);
        delete s;
        return 0;
    }
    case WM_APP_STATUS: {
        auto* s = reinterpret_cast<std::wstring*>(lp);
        SetWindowTextW(g_status, s->c_str());
        delete s;
        return 0;
    }
    case WM_APP_DONE: {
        g_busy = false;
        SetWindowTextW(g_status, L"Ready.");
        return 0;
    }
    case WM_DESTROY:
        if (g_ctx) { hpcm_destroy(g_ctx); g_ctx = nullptr; }
        if (g_font) DeleteObject(g_font);
        if (g_fontBold) DeleteObject(g_fontBold);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR, int nShow) {
    // Enable crisp Per-Monitor V2 DPI scaling & ComCtl32 v6 BEFORE any progress dialog or window is created!
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    INITCOMMONCONTROLSEX ic = {sizeof(ic), ICC_STANDARD_CLASSES | ICC_PROGRESS_CLASS};
    InitCommonControlsEx(&ic);

    // Handle silent Windows Photos double-click launcher BEFORE creating any UI window (zero flash!)
    // Triggers on BOTH `--open-photos <file.hpcm>` (classic ProgId) AND bare `<file.hpcm>` (MSIX FileTypeAssociation).
    // Pass `--gui <file>` to explicitly open the HPCM GUI window.
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::wstring init_file;
    if (argv) {
        if (argc >= 3 && std::wstring(argv[1]) == L"--open-photos") {
            std::wstring target = argv[2];
            LocalFree(argv);
            return open_hpcm_in_photos_silent(target);
        }
        if (argc >= 3 && std::wstring(argv[1]) == L"--encode") {
            std::wstring target = argv[2];
            LocalFree(argv);
            return encode_file_with_progress(target);
        }
        if (argc >= 3 && std::wstring(argv[1]) == L"--decode") {
            std::wstring target = argv[2];
            LocalFree(argv);
            return decode_file_with_progress(target);
        }
        if (argc >= 3 && std::wstring(argv[1]) == L"--gui") {
            init_file = argv[2];
        } else if (argc >= 2 && std::wstring(argv[1]) != L"--gui") {
            std::wstring arg1 = argv[1];
            fs::path p1(arg1);
            std::wstring ext = p1.extension().wstring();
            for (auto& c : ext) c = (wchar_t)towlower(c);
            if (ext == L".hpcm") {
                LocalFree(argv);
                return open_hpcm_in_photos_silent(arg1);
            }
            init_file = arg1;
        }
        LocalFree(argv);
    }

    WNDCLASSEXW wc = {};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hIcon = (HICON)LoadImageW(hInst, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR);
    wc.hIconSm = (HICON)LoadImageW(hInst, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR);
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.lpszClassName = L"HPCMGuiWindow";
    RegisterClassExW(&wc);

    g_hwnd = CreateWindowExW(
        0, L"HPCMGuiWindow", L"HPCM v2.5.3 - Neural Image Codec",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT, CW_USEDEFAULT, 650, 480, nullptr, nullptr, hInst, nullptr);

    if (!init_file.empty() && fs::exists(init_file)) {
        SetWindowTextW(g_edIn, init_file.c_str());
    }

    ShowWindow(g_hwnd, nShow);
    UpdateWindow(g_hwnd);

    MSG m;
    while (GetMessageW(&m, nullptr, 0, 0) > 0) {
        TranslateMessage(&m);
        DispatchMessageW(&m);
    }
    return 0;
}

// hpcm_gui.exe - Ultra-lightweight (~120 KB) native Win32 GUI for HPCM v2
// Zero Python, zero Electron, zero runtime bloat. Supports drag-and-drop, GPU/CPU selection,
// instant encode/decode, embedded preview thumbnails, and one-click OTA updates!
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
#include "../include/hpcm_wic_io.h"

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

namespace fs = std::filesystem;

namespace {

enum ControlIds : int {
    ID_EDIT_INPUT    = 101,
    ID_BTN_BROWSE_IN = 102,
    ID_COMBO_MODEL   = 103,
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

HWND g_hwnd = nullptr;
HWND g_edIn, g_cbModel, g_cbDev, g_chkThumb, g_edLog, g_status;
HFONT g_font = nullptr, g_fontBold = nullptr;
std::vector<std::wstring> g_modelPaths;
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

void scan_models() {
    g_modelPaths.clear();
    SendMessageW(g_cbModel, CB_RESETCONTENT, 0, 0);
    std::vector<fs::path> dirs = {
        fs::path(get_local_appdata_hpcm()) / L"models",
        fs::path(get_exe_dir()) / L"models",
        fs::path(get_exe_dir()),
    };
    int default_idx = 0;
    int best_rank = -1;
    for (const auto& d : dirs) {
        std::error_code ec;
        if (d.empty() || !fs::exists(d, ec)) continue;
        for (auto& ent : fs::directory_iterator(d, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            auto ext = ent.path().extension().wstring();
            for (auto& c : ext) c = (wchar_t)towlower(c);
            if (ext != L".hpcmq") continue;
            int idx = (int)g_modelPaths.size();
            g_modelPaths.push_back(ent.path().wstring());
            SendMessageW(g_cbModel, CB_ADDSTRING, 0, (LPARAM)ent.path().filename().c_str());
            std::wstring stem = ent.path().stem().wstring();
            for (auto& c : stem) c = (wchar_t)towlower(c);
            int rank = 1;
            if (stem.find(L"hpcm-v2") != std::wstring::npos) rank = 3;
            else if (stem.find(L"general") != std::wstring::npos) rank = 2;
            if (rank > best_rank) { best_rank = rank; default_idx = idx; }
        }
    }
    if (!g_modelPaths.empty()) SendMessageW(g_cbModel, CB_SETCURSEL, default_idx, 0);
}

HpcmDevice selected_device() {
    int idx = (int)SendMessageW(g_cbDev, CB_GETCURSEL, 0, 0);
    if (idx == 1) return HPCM_DEVICE_GPU;
    if (idx == 2) return HPCM_DEVICE_CUDA;
    if (idx == 3) return HPCM_DEVICE_D3D12;
    if (idx == 4) return HPCM_DEVICE_CPU;
    return HPCM_DEVICE_AUTO;
}

std::string selected_model_utf8() {
    int idx = (int)SendMessageW(g_cbModel, CB_GETCURSEL, 0, 0);
    if (idx >= 0 && idx < (int)g_modelPaths.size()) return hpcm::wide_to_utf8(g_modelPaths[idx]);
    return "";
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
    std::string mp = selected_model_utf8();
    if (mp.empty()) {
        MessageBoxW(g_hwnd, L"No .hpcmq model found in %LOCALAPPDATA%\\HPCM\\models.", L"HPCM", MB_ICONWARNING);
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
        std::string in_u8 = hpcm::wide_to_utf8(in_w);
        std::string out_u8 = hpcm::wide_to_utf8(out_p.wstring());
        int rc = hpcm_encode_file(g_ctx, in_u8.c_str(), out_u8.c_str(), thumb, &st);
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
    std::string mp = selected_model_utf8();
    HpcmDevice dev = selected_device();
    fs::path out_p = open_after
        ? (fs::temp_directory_path() / (fs::path(in_w).stem().wstring() + L"_decoded.png"))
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
        int rc = hpcm_decode_file(g_ctx, hpcm::wide_to_utf8(in_w).c_str(), hpcm::wide_to_utf8(out_p.wstring()).c_str(), &st);
        if (rc != 0) {
            post_log(L"Decode failed: " + hpcm::utf8_to_wide(hpcm_last_error()));
        } else {
            wchar_t msg[512];
            swprintf_s(msg, L"Decoded %ux%u in %.1f ms (%S) -> %s",
                       st.width, st.height, st.elapsed_ms, st.device_name, out_p.filename().c_str());
            post_log(msg);
            if (open_after) ShellExecuteW(nullptr, L"open", out_p.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        }
        PostMessageW(g_hwnd, WM_APP_DONE, 0, 0);
    }).detach();
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE: {
        g_font = CreateFontW(-15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
        g_fontBold = CreateFontW(-20, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");

        auto mk = [&](const wchar_t* cls, const wchar_t* txt, DWORD style, int x, int y, int w, int h, int id, bool bold = false) {
            HWND c = CreateWindowExW(0, cls, txt, WS_CHILD | WS_VISIBLE | style, x, y, w, h, hwnd, (HMENU)(intptr_t)id, nullptr, nullptr);
            SendMessageW(c, WM_SETFONT, (WPARAM)(bold ? g_fontBold : g_font), TRUE);
            return c;
        };

        mk(L"STATIC", L"HPCM v2.2  —  Neural Image Codec (CUDA / D3D12 GPU + Multi-ISA CPU)", 0, 16, 12, 600, 28, 0, true);
        mk(L"STATIC", L"Input image or .hpcm (drag & drop supported):", 0, 16, 50, 360, 20, 0);
        g_edIn = mk(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL, 16, 72, 500, 26, ID_EDIT_INPUT);
        mk(L"BUTTON", L"Browse...", BS_PUSHBUTTON, 526, 71, 90, 28, ID_BTN_BROWSE_IN);

        mk(L"STATIC", L"Model (.hpcmq):", 0, 16, 112, 120, 20, 0);
        g_cbModel = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL, 130, 108, 220, 200, ID_COMBO_MODEL);
        mk(L"STATIC", L"Device:", 0, 360, 112, 55, 20, 0);
        g_cbDev = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST, 418, 108, 198, 160, ID_COMBO_DEVICE);
        SendMessageW(g_cbDev, CB_ADDSTRING, 0, (LPARAM)L"Auto (CUDA -> D3D12 -> CPU)");
        SendMessageW(g_cbDev, CB_ADDSTRING, 0, (LPARAM)L"GPU (Auto: CUDA / D3D12)");
        SendMessageW(g_cbDev, CB_ADDSTRING, 0, (LPARAM)L"GPU (NVIDIA CUDA PTX)");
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
        g_status = mk(L"STATIC", L"Ready. Windows Photos & File Explorer open .hpcm natively.", 0, 16, 410, 600, 22, ID_STATUS);

        DragAcceptFiles(hwnd, TRUE);
        scan_models();
        append_log(L"HPCM v2.2.0 ready. Drop any PNG/JPG/WebP or .hpcm file onto this window.");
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
                L"Click YES to remove HPCM Win AND all downloaded models.\n"
                L"Click NO to remove HPCM Win but keep your .hpcmq models.\n"
                L"Click CANCEL to abort.",
                L"Uninstall HPCM Win",
                MB_YESNOCANCEL | MB_ICONWARNING | MB_DEFBUTTON3);
            if (ans == IDYES || ans == IDNO) {
                bool keep_models = (ans == IDNO);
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
                    if (keep_models) args += L" -KeepModels";
                } else {
                    args = L"-NoProfile -ExecutionPolicy Bypass -Command \"& { $s = irm 'https://raw.githubusercontent.com/JackB-4/hpcm-win/main/uninstall.ps1'; & ([scriptblock]::Create($s)) -Yes -WaitPid " +
                           std::to_wstring(pid);
                    if (keep_models) args += L" -KeepModels";
                    args += L" }\"";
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

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR cmdLine, int nShow) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    INITCOMMONCONTROLSEX ic = {sizeof(ic), ICC_STANDARD_CLASSES};
    InitCommonControlsEx(&ic);

    WNDCLASSEXW wc = {};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.lpszClassName = L"HPCMGuiWindow";
    RegisterClassExW(&wc);

    g_hwnd = CreateWindowExW(
        0, L"HPCMGuiWindow", L"HPCM v2.2 — Neural Image Codec",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT, CW_USEDEFAULT, 650, 480, nullptr, nullptr, hInst, nullptr);

    if (cmdLine && *cmdLine) {
        std::wstring arg = cmdLine;
        if (arg.size() >= 2 && arg.front() == L'"' && arg.back() == L'"') arg = arg.substr(1, arg.size() - 2);
        if (fs::exists(arg)) SetWindowTextW(g_edIn, arg.c_str());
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

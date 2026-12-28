// hpcm.exe - Ultra-lightweight native CLI, benchmark, service manager, and OTA updater for HPCM v2
#define NOMINMAX
#include "../include/hpcm_capi.h"
#include "../include/hpcm_format.h"
#include "../include/hpcm_ipc.h"
#include "../include/hpcm_wic_io.h"

#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <winhttp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "oleaut32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "winhttp.lib")

namespace fs = std::filesystem;

static constexpr const char* HPCM_VERSION = "2.5.0";
static constexpr const char* GITHUB_OWNER = "JackB-4";
static constexpr const char* GITHUB_REPO  = "hpcm-win";

namespace {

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

std::string find_default_model(uint64_t required_hash = 0) {
    std::vector<fs::path> dirs = {
        fs::path(get_local_appdata_hpcm()) / L"models",
        fs::path(get_exe_dir()) / L"models",
        fs::path(get_exe_dir()),
        fs::current_path() / L"models",
        fs::current_path(),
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
            hpcm::HpcmqHeader hdr = {}; DWORD rd = 0;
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
                if (rank > best_rank) {
                    best_rank = rank;
                    fallback = u8;
                }
            }
        }
    }
    return fallback;
}

bool send_service_cmd(uint32_t cmd, hpcm_ipc::IpcRespHeader& resp, uint32_t flags = 0) {
    HANDLE hPipe = CreateFileW(hpcm_ipc::PIPE_NAME, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (hPipe == INVALID_HANDLE_VALUE) return false;
    hpcm_ipc::IpcReqHeader req = {};
    req.magic = hpcm_ipc::IPC_MAGIC;
    req.cmd = cmd;
    req.flags = flags;
    bool ok = hpcm_ipc::write_exact(hPipe, &req, sizeof(req)) &&
              hpcm_ipc::read_exact(hPipe, &resp, sizeof(resp)) &&
              resp.magic == hpcm_ipc::IPC_MAGIC;
    CloseHandle(hPipe);
    return ok;
}

bool read_watch_enabled_reg() {
    HKEY hk = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, L"Software\\HPCM", 0, KEY_READ, &hk) != ERROR_SUCCESS) return true;
    DWORD val = 1, sz = sizeof(val), type = 0;
    LSTATUS st = RegQueryValueExW(hk, L"WatchEnabled", nullptr, &type, (LPBYTE)&val, &sz);
    RegCloseKey(hk);
    return (st == ERROR_SUCCESS && type == REG_DWORD) ? (val != 0) : true;
}

bool set_watch_enabled_reg(bool enable) {
    HKEY hk = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, L"Software\\HPCM", 0, nullptr, 0, KEY_SET_VALUE, nullptr, &hk, nullptr) != ERROR_SUCCESS) {
        return false;
    }
    DWORD val = enable ? 1u : 0u;
    RegSetValueExW(hk, L"WatchEnabled", 0, REG_DWORD, (const BYTE*)&val, sizeof(val));
    RegCloseKey(hk);

    // Sync Windows login auto-start entry (HKCU\...\Run\HPCMService)
    HKEY hrun = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Run",
                        0, nullptr, 0, KEY_SET_VALUE, nullptr, &hrun, nullptr) == ERROR_SUCCESS) {
        if (enable) {
            fs::path svc = fs::path(get_exe_dir()) / L"hpcm_svc.exe";
            if (!fs::exists(svc)) svc = fs::path(get_local_appdata_hpcm()) / L"bin" / L"hpcm_svc.exe";
            std::wstring cmd = L"\"" + svc.wstring() + L"\" --idle-timeout 300 --lazy";
            RegSetValueExW(hrun, L"HPCMService", 0, REG_SZ,
                           (const BYTE*)cmd.c_str(), (DWORD)((cmd.size() + 1) * sizeof(wchar_t)));
        } else {
            RegDeleteValueW(hrun, L"HPCMService");
        }
        RegCloseKey(hrun);
    }
    return true;
}

bool start_service_bg(const std::wstring& extra_args = L"--idle-timeout 300") {
    fs::path svc = fs::path(get_exe_dir()) / L"hpcm_svc.exe";
    if (!fs::exists(svc)) svc = fs::path(get_local_appdata_hpcm()) / L"bin" / L"hpcm_svc.exe";
    if (!fs::exists(svc)) return false;
    STARTUPINFOW si = {}; si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    std::wstring cmd = L"\"" + svc.wstring() + L"\" " + extra_args;
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW | DETACHED_PROCESS, nullptr, nullptr, &si, &pi)) {
        return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}

std::string query_latest_github_tag() {
    HINTERNET hSession = WinHttpOpen(L"HPCM-Updater/2.1", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, nullptr, nullptr, 0);
    if (!hSession) return "";
    HINTERNET hConn = WinHttpConnect(hSession, L"api.github.com", INTERNET_DEFAULT_HTTPS_PORT, 0);
    if (!hConn) { WinHttpCloseHandle(hSession); return ""; }
    std::wstring path = L"/repos/" + hpcm::utf8_to_wide(GITHUB_OWNER) + L"/" + hpcm::utf8_to_wide(GITHUB_REPO) + L"/releases/latest";
    HINTERNET hReq = WinHttpOpenRequest(hConn, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE);
    if (!hReq) { WinHttpCloseHandle(hConn); WinHttpCloseHandle(hSession); return ""; }
    WinHttpAddRequestHeaders(hReq, L"Accept: application/vnd.github+json\r\n", -1L, WINHTTP_ADDREQ_FLAG_ADD);

    std::string body;
    if (WinHttpSendRequest(hReq, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
        WinHttpReceiveResponse(hReq, nullptr)) {
        DWORD avail = 0;
        while (WinHttpQueryDataAvailable(hReq, &avail) && avail > 0) {
            size_t old_sz = body.size();
            body.resize(old_sz + avail);
            DWORD rd = 0;
            if (!WinHttpReadData(hReq, body.data() + old_sz, avail, &rd) || rd == 0) break;
            body.resize(old_sz + rd);
        }
    }
    WinHttpCloseHandle(hReq);
    WinHttpCloseHandle(hConn);
    WinHttpCloseHandle(hSession);

    // Lightweight JSON parse for "tag_name":"..."
    size_t pos = body.find("\"tag_name\"");
    if (pos == std::string::npos) return "";
    size_t q1 = body.find('"', pos + 10);
    if (q1 == std::string::npos) return "";
    size_t q2 = body.find('"', q1 + 1);
    if (q2 == std::string::npos) return "";
    return body.substr(q1 + 1, q2 - q1 - 1);
}

int cmd_update(bool check_only, bool force) {
    printf("HPCM installed version: v%s\n", HPCM_VERSION);
    printf("Checking GitHub Releases (%s/%s)...\n", GITHUB_OWNER, GITHUB_REPO);
    std::string tag = query_latest_github_tag();
    if (tag.empty()) {
        fprintf(stderr, "Could not query GitHub releases (offline or rate-limited).\n");
        return 1;
    }
    std::string clean = (!tag.empty() && (tag[0] == 'v' || tag[0] == 'V')) ? tag.substr(1) : tag;
    printf("Latest available release: %s\n", tag.c_str());
    if (!force && clean == HPCM_VERSION) {
        printf("Already up to date!\n");
        return 0;
    }
    if (check_only) {
        printf("Update available: v%s -> %s\nRun `hpcm update` to install.\n", HPCM_VERSION, tag.c_str());
        return 2;
    }
    printf("Launching over-the-air updater...\n");
    // Stop warm service before OTA replacement
    hpcm_ipc::IpcRespHeader r = {};
    send_service_cmd(hpcm_ipc::CMD_STOP, r);
    Sleep(200);

    std::wstring ps_cmd = L"powershell -NoProfile -ExecutionPolicy Bypass -Command \"& { $f = ";
    ps_cmd += force ? L"$true" : L"$false";
    ps_cmd += L"; $s = irm 'https://raw.githubusercontent.com/JackB-4/hpcm-win/main/install.ps1'; & ([scriptblock]::Create($s)) -Force:$f }\"";
    int rc = _wsystem(ps_cmd.c_str());
    return rc;
}

int cmd_uninstall(bool keep_models, bool yes) {
    std::wstring app_root = get_local_appdata_hpcm();
    if (!yes) {
        printf("This will uninstall HPCM Win (runtime, Windows Photos/WIC codec, Explorer menus, PATH");
        if (!keep_models) printf(", and downloaded models");
        printf(").\n");
        if (keep_models) printf("Downloaded .hpcmq models in %%LOCALAPPDATA%%\\HPCM\\models will be preserved.\n");
        printf("Continue? [y/N]: ");
        fflush(stdout);
        char ans[32] = {};
        if (!fgets(ans, sizeof(ans), stdin) || (ans[0] != 'y' && ans[0] != 'Y')) {
            printf("Uninstall cancelled.\n");
            return 0;
        }
    }

    // Stop warm service first
    hpcm_ipc::IpcRespHeader r = {};
    send_service_cmd(hpcm_ipc::CMD_STOP, r);
    Sleep(200);

    // Copy local uninstall.ps1 to %TEMP% so %LOCALAPPDATA%\HPCM can be deleted completely
    std::vector<fs::path> cands = {
        fs::path(app_root) / L"uninstall.ps1",
        fs::path(get_exe_dir()) / L"uninstall.ps1",
        fs::path(get_exe_dir()).parent_path() / L"uninstall.ps1",
    };
    fs::path src_script;
    for (const auto& c : cands) {
        std::error_code ec;
        if (!c.empty() && fs::exists(c, ec)) { src_script = c; break; }
    }

    DWORD pid = GetCurrentProcessId();
    fs::path tmp_dir = fs::temp_directory_path();
    fs::path tmp_ps1 = tmp_dir / (L"hpcm_uninstall_" + std::to_wstring(pid) + L".ps1");
    bool have_local = false;
    if (!src_script.empty()) {
        std::error_code ec;
        have_local = fs::copy_file(src_script, tmp_ps1, fs::copy_options::overwrite_existing, ec);
    }

    // IMPORTANT: hpcm.exe must exit BEFORE Remove-AppxPackage runs, because Windows AppX
    // terminates any live process (and its child tree) belonging to the MSIX package being removed.
    // Launching PowerShell in a new process group with -WaitPid <pid> lets hpcm.exe exit immediately
    // while uninstall.ps1 completes cleanly and removes 100% of %LOCALAPPDATA%\HPCM + itself.
    std::wstring ps_cmd;
    if (have_local) {
        ps_cmd = L"powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"" + tmp_ps1.wstring() +
                 L"\" -Yes -SelfDelete -WaitPid " + std::to_wstring(pid);
        if (keep_models) ps_cmd += L" -KeepModels";
    } else {
        ps_cmd = L"powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \"& { $s = irm 'https://raw.githubusercontent.com/JackB-4/hpcm-win/main/uninstall.ps1'; & ([scriptblock]::Create($s)) -Yes -WaitPid " +
                 std::to_wstring(pid);
        if (keep_models) ps_cmd += L" -KeepModels";
        ps_cmd += L" }\"";
    }

    printf("Launching HPCM Win uninstaller...\n");
    fflush(stdout);

    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(nullptr, ps_cmd.data(), nullptr, nullptr, TRUE, CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi)) {
        fprintf(stderr, "Failed to launch uninstaller (err %lu).\n", GetLastError());
        return 1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}

void print_help() {
    printf(
        "HPCM v%s - Native GPU (CUDA / Vulkan XMX+WMMA / D3D12) & Multi-ISA CPU Neural Image Codec\n\n"
        "Usage:\n"
        "  hpcm encode <image> [out.hpcm] [--auto|--gpu|--cuda|--vulkan|--d3d12|--cpu] [--no-thumb]\n"
        "  hpcm decode <file.hpcm> [out.png|jpg|bmp|tif] [--auto|--gpu|--cuda|--vulkan|--d3d12|--cpu] [--open]\n"
        "  hpcm info   <file.hpcm>\n"
        "  hpcm bench  [image] [--auto|--gpu|--cuda|--vulkan|--d3d12|--cpu] [--iters N]\n"
        "  hpcm watch  <on|off|status>          Toggle automatic rename-to-encode/decode watcher\n"
        "  hpcm service <start|stop|status>\n"
        "  hpcm update [--check] [--force]\n"
        "  hpcm uninstall [--yes]\n"
        "  hpcm version\n\n"
        "One-line install / OTA update:\n"
        "  irm https://raw.githubusercontent.com/JackB-4/hpcm-win/main/install.ps1 | iex\n",
        HPCM_VERSION);
}

static double calc_psnr(const uint8_t* rgb, const uint8_t* rgba, uint32_t w, uint32_t h) {
    double mse = 0.0;
    size_t n = (size_t)w * h;
    for (size_t i = 0; i < n; ++i) {
        double dr = (double)rgb[i*3+0] - (double)rgba[i*4+0];
        double dg = (double)rgb[i*3+1] - (double)rgba[i*4+1];
        double db = (double)rgb[i*3+2] - (double)rgba[i*4+2];
        mse += dr*dr + dg*dg + db*db;
    }
    mse /= (double)(n * 3);
    return (mse <= 1e-12) ? 99.0 : 10.0 * std::log10((255.0 * 255.0) / mse);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { print_help(); return 0; }

    std::string cmd = argv[1];
    // Handle direct Explorer file double-click / context menu (hpcm.exe <filepath>)
    if (cmd != "encode" && cmd != "decode" && cmd != "info" && cmd != "bench" && cmd != "watch" &&
        cmd != "service" && cmd != "update" && cmd != "uninstall" && cmd != "version" && cmd != "-h" && cmd != "--help") {
        fs::path p = hpcm::utf8_to_wide(cmd);
        if (fs::exists(p)) {
            auto ext = p.extension().wstring();
            for (auto& c : ext) c = (wchar_t)towlower(c);
            if (ext == L".hpcm") {
                // Delegate cleanly to silent Windows Photos launcher (no orphaned %TEMP%\*_decoded.png)
                fs::path gui = fs::path(get_exe_dir()) / L"hpcm_gui.exe";
                if (!fs::exists(gui)) gui = fs::path(get_local_appdata_hpcm()) / L"bin" / L"hpcm_gui.exe";
                if (fs::exists(gui)) {
                    std::wstring args = L"--open-photos \"" + p.wstring() + L"\"";
                    HINSTANCE r = ShellExecuteW(nullptr, L"open", gui.c_str(), args.c_str(), nullptr, SW_SHOWNORMAL);
                    if ((INT_PTR)r > 32) return 0;
                }
                // Fallback if hpcm_gui.exe is unavailable
                std::vector<uint8_t> blob;
                HANDLE hf = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (hf != INVALID_HANDLE_VALUE) {
                    LARGE_INTEGER sz = {}; GetFileSizeEx(hf, &sz);
                    blob.resize((size_t)sz.QuadPart);
                    DWORD rd = 0; ReadFile(hf, blob.data(), (DWORD)blob.size(), &rd, nullptr);
                    CloseHandle(hf);
                }
                std::vector<uint8_t> bgra; uint32_t w = 0, h = 0;
                bool ok = hpcm_ipc::client_decode_via_service(blob.data(), blob.size(), true, bgra, w, h);
                if (!ok) {
                    start_service_bg();
                    HpcmFileInfo info = {};
                    hpcm_probe_memory(blob.data(), blob.size(), &info);
                    std::string mp = find_default_model(info.model_hash);
                    HpcmContext* ctx = hpcm_create(mp.c_str(), HPCM_DEVICE_AUTO, 0);
                    if (ctx) {
                        uint8_t* pix = nullptr;
                        if (hpcm_decode_memory(ctx, blob.data(), blob.size(), 1, &pix, &w, &h, nullptr) == 0 && pix) {
                            bgra.assign(pix, pix + (size_t)w * h * 4);
                            hpcm_free(pix);
                            ok = true;
                        }
                        hpcm_destroy(ctx);
                    }
                }
                if (ok) {
                    std::error_code ec;
                    fs::path view_dir = fs::temp_directory_path(ec) / L"hpcm_view";
                    fs::create_directories(view_dir, ec);
                    fs::path tmp = view_dir / (p.stem().wstring() + L".bmp");
                    std::string err;
                    hpcm::fast_save_bmp_bgra(hpcm::wide_to_utf8(tmp.wstring()), bgra.data(), w, h, err);
                    ShellExecuteW(nullptr, L"open", tmp.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                    return 0;
                }
                fprintf(stderr, "Failed to decode %s\n", cmd.c_str());
                return 1;
            } else {
                // Right-click "Compress to .hpcm" shortcut!
                fs::path out_p = p; out_p.replace_extension(L".hpcm");
                std::string mp = find_default_model();
                if (mp.empty()) { fprintf(stderr, "No .hpcmq model found.\n"); return 1; }
                HpcmContext* ctx = hpcm_create(mp.c_str(), HPCM_DEVICE_AUTO, 0);
                if (!ctx) { fprintf(stderr, "Error: %s\n", hpcm_last_error()); return 1; }
                HpcmStats st = {};
                int rc = hpcm_encode_file(ctx, cmd.c_str(), hpcm::wide_to_utf8(out_p.wstring()).c_str(), 160, &st);
                hpcm_destroy(ctx);
                if (rc != 0) { fprintf(stderr, "Encode failed: %s\n", hpcm_last_error()); return 1; }
                printf("Compressed -> %s (%.1f KB in %.1f ms on %s)\n",
                       hpcm::wide_to_utf8(out_p.wstring()).c_str(), st.total_bytes / 1024.0, st.elapsed_ms, st.device_name);
                return 0;
            }
        }
    }

    if (cmd == "-h" || cmd == "--help") { print_help(); return 0; }
    if (cmd == "version") { printf("hpcm v%s\n", HPCM_VERSION); return 0; }

    if (cmd == "update") {
        bool check_only = false, force = false;
        for (int i = 2; i < argc; ++i) {
            if (std::strcmp(argv[i], "--check") == 0) check_only = true;
            if (std::strcmp(argv[i], "--force") == 0) force = true;
        }
        return cmd_update(check_only, force);
    }

    if (cmd == "uninstall") {
        bool keep_models = false, yes = false;
        for (int i = 2; i < argc; ++i) {
            if (std::strcmp(argv[i], "--keep-models") == 0) keep_models = true;
            if (std::strcmp(argv[i], "--yes") == 0 || std::strcmp(argv[i], "-y") == 0) yes = true;
        }
        return cmd_uninstall(keep_models, yes);
    }

    if (cmd == "watch") {
        std::string sub = (argc >= 3) ? argv[2] : "status";
        hpcm_ipc::IpcRespHeader resp = {};
        if (sub == "on" || sub == "enable") {
            set_watch_enabled_reg(true);
            send_service_cmd(hpcm_ipc::CMD_STOP, resp);
            Sleep(250);
            if (!start_service_bg(L"--idle-timeout 300 --lazy")) {
                fprintf(stderr, "Enabled rename watcher in registry, but could not locate hpcm_svc.exe.\n");
                return 1;
            }
            for (int t = 0; t < 30; ++t) {
                Sleep(100);
                if (send_service_cmd(hpcm_ipc::CMD_PING, resp, 1)) break;
            }
            printf("Rename-to-convert watcher: ON (watching %%USERPROFILE%%; starts automatically at login).\n");
            printf("  Rename any photo.png/.jpg -> photo.hpcm to compress, or photo.hpcm -> photo.png/.jpg to decompress.\n");
            return 0;
        } else if (sub == "off" || sub == "disable") {
            set_watch_enabled_reg(false);
            send_service_cmd(hpcm_ipc::CMD_STOP, resp);
            Sleep(200);
            printf("Rename-to-convert watcher: OFF (login auto-start removed; service stopped).\n");
            return 0;
        } else {
            bool reg_on = read_watch_enabled_reg();
            bool live = send_service_cmd(hpcm_ipc::CMD_PING, resp, 1);
            printf("Rename-to-convert watcher: %s\n", reg_on ? "ON" : "OFF");
            if (live) printf("Background service:        Running (%s)\n", resp.device_name);
            else      printf("Background service:        Not running\n");
            printf("Scope:                     %%USERPROFILE%% (skipping AppData, hidden/dot dirs, Temp, node_modules)\n");
            return 0;
        }
    }

    if (cmd == "service") {
        std::string sub = (argc >= 3) ? argv[2] : "status";
        hpcm_ipc::IpcRespHeader resp = {};
        if (sub == "start") {
            if (send_service_cmd(hpcm_ipc::CMD_PING, resp, 0)) {
                printf("HPCM warm service already running (%s)\n", resp.device_name);
                return 0;
            }
            if (!start_service_bg()) { fprintf(stderr, "Could not find hpcm_svc.exe\n"); return 1; }
            for (int t = 0; t < 40; ++t) {
                Sleep(100);
                if (send_service_cmd(hpcm_ipc::CMD_PING, resp, 0)) {
                    printf("HPCM warm service started (%s)\n", resp.device_name);
                    return 0;
                }
            }
            printf("HPCM warm service launched in background.\n");
            return 0;
        } else if (sub == "stop") {
            if (send_service_cmd(hpcm_ipc::CMD_STOP, resp)) printf("HPCM warm service stopped.\n");
            else printf("HPCM warm service was not running.\n");
            return 0;
        } else {
            if (send_service_cmd(hpcm_ipc::CMD_PING, resp, 1)) {
                printf("Running (%s)\n", resp.device_name);
                return 0;
            }
            printf("Not running (auto-starts on demand when opening .hpcm images).\n");
            return 0;
        }
    }

    if (cmd == "info" && argc >= 3) {
        HpcmFileInfo info = {};
        int rc = hpcm_probe_file(argv[2], &info);
        if (rc != 0) { fprintf(stderr, "Probe failed: %s\n", hpcm_last_error()); return 1; }
        double bpp = (double)(info.y_len + info.z_len) * 8.0 / (double)((uint64_t)info.width * info.height);
        printf("File:       %s\n", argv[2]);
        printf("Format:     HPCMBIT%u (v%u)\n", info.version, info.version);
        printf("Dimensions: %u x %u\n", info.width, info.height);
        printf("Model:      %s (hash 0x%016llx)\n", info.model_name, (unsigned long long)info.model_hash);
        printf("Streams:    y=%u B, z=%u B, thumb=%u B (%.4f bpp)\n", info.y_len, info.z_len, info.thumb_len, bpp);
        return 0;
    }

    // Parse common options for encode / decode / bench
    HpcmDevice dev = HPCM_DEVICE_AUTO;
    std::string model_path;
    int thumb_dim = 160;
    bool open_after = false;
    int threads = 0;
    int iters = 1;
    std::vector<std::string> pos;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cpu") dev = HPCM_DEVICE_CPU;
        else if (a == "--gpu") dev = HPCM_DEVICE_GPU;
        else if (a == "--cuda") dev = HPCM_DEVICE_CUDA;
        else if (a == "--vulkan") dev = HPCM_DEVICE_VULKAN;
        else if (a == "--d3d12") dev = HPCM_DEVICE_D3D12;
        else if (a == "--auto") dev = HPCM_DEVICE_AUTO;
        else if (a == "--no-thumb") thumb_dim = 0;
        else if (a == "--open") open_after = true;
        else if (a == "--thumb-size" && i + 1 < argc) thumb_dim = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if ((a == "--model" || a == "-m") && i + 1 < argc) model_path = argv[++i];
        else pos.push_back(a);
    }

    if (cmd == "encode") {
        if (pos.empty()) { fprintf(stderr, "Missing input image.\n"); return 1; }
        std::string in_path = pos[0];
        fs::path out_p = (pos.size() >= 2) ? fs::path(hpcm::utf8_to_wide(pos[1])) : fs::path(hpcm::utf8_to_wide(in_path)).replace_extension(L".hpcm");
        if (model_path.empty()) model_path = find_default_model();
        if (model_path.empty()) { fprintf(stderr, "HPCM.hpcmq model not found. Run `hpcm update` to download it.\n"); return 1; }

        HpcmContext* ctx = hpcm_create(model_path.c_str(), dev, threads);
        if (!ctx) { fprintf(stderr, "Init failed: %s\n", hpcm_last_error()); return 1; }
        HpcmStats st = {};
        int rc = hpcm_encode_file(ctx, in_path.c_str(), hpcm::wide_to_utf8(out_p.wstring()).c_str(), thumb_dim, &st);
        hpcm_destroy(ctx);
        if (rc != 0) { fprintf(stderr, "Encode failed: %s\n", hpcm_last_error()); return 1; }

        double bpp = (double)(st.y_bytes + st.z_bytes) * 8.0 / (double)((uint64_t)st.width * st.height);
        printf("Encoded %ux%u -> %s\n", st.width, st.height, hpcm::wide_to_utf8(out_p.wstring()).c_str());
        printf("  Device:  %s\n", st.device_name);
        printf("  Model:   %s\n", st.model_name);
        printf("  Size:    %.2f KB (bitstream %.2f KB = %.4f bpp, thumb %.2f KB)\n",
               st.total_bytes / 1024.0, (st.y_bytes + st.z_bytes) / 1024.0, bpp, st.thumb_bytes / 1024.0);
        printf("  Time:    %.1f ms\n", st.elapsed_ms);
        return 0;
    }

    if (cmd == "decode") {
        if (pos.empty()) { fprintf(stderr, "Missing input .hpcm file.\n"); return 1; }
        std::string in_path = pos[0];
        fs::path out_p = (pos.size() >= 2) ? fs::path(hpcm::utf8_to_wide(pos[1])) : fs::path(hpcm::utf8_to_wide(in_path)).replace_extension(L".png");
        HpcmFileInfo info = {};
        if (hpcm_probe_file(in_path.c_str(), &info) != 0) {
            fprintf(stderr, "Invalid .hpcm file: %s\n", hpcm_last_error()); return 1;
        }
        if (model_path.empty()) model_path = find_default_model(info.model_hash);
        if (model_path.empty()) { fprintf(stderr, "HPCM.hpcmq model not found. Run `hpcm update` to download it.\n"); return 1; }

        HpcmContext* ctx = hpcm_create(model_path.c_str(), dev, threads);
        if (!ctx) { fprintf(stderr, "Init failed: %s\n", hpcm_last_error()); return 1; }
        HpcmStats st = {};
        int rc = hpcm_decode_file(ctx, in_path.c_str(), hpcm::wide_to_utf8(out_p.wstring()).c_str(), &st);
        hpcm_destroy(ctx);
        if (rc != 0) { fprintf(stderr, "Decode failed: %s\n", hpcm_last_error()); return 1; }

        printf("Decoded %ux%u -> %s\n", st.width, st.height, hpcm::wide_to_utf8(out_p.wstring()).c_str());
        printf("  Device:  %s\n", st.device_name);
        printf("  Time:    %.1f ms\n", st.elapsed_ms);
        if (open_after) ShellExecuteW(nullptr, L"open", out_p.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        return 0;
    }

    if (cmd == "bench") {
        if (model_path.empty()) model_path = find_default_model();
        if (model_path.empty()) { fprintf(stderr, "HPCM.hpcmq model not found. Run `hpcm update` to download it.\n"); return 1; }
        auto t0 = std::chrono::high_resolution_clock::now();
        HpcmContext* ctx = hpcm_create(model_path.c_str(), dev, threads);
        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        if (!ctx) { fprintf(stderr, "Init failed: %s\n", hpcm_last_error()); return 1; }
        printf("Model: %s | Device: %s | Load: %.1f ms\n", hpcm_model_name(ctx), hpcm_device_name(ctx), load_ms);

        if (!pos.empty() && fs::exists(hpcm::utf8_to_wide(pos[0]))) {
            std::vector<uint8_t> rgb; uint32_t w = 0, h = 0; std::string err;
            if (!hpcm::wic_load_rgb8(pos[0], rgb, w, h, err)) { fprintf(stderr, "%s\n", err.c_str()); hpcm_destroy(ctx); return 1; }
            uint8_t *eb = nullptr, *dp = nullptr; size_t esz = 0; uint32_t dw = 0, dh = 0; HpcmStats es = {}, ds = {};
            // Warmup pass (populates GPU/CPU caches & boosts clocks)
            hpcm_encode_rgb(ctx, rgb.data(), w, h, w*3, 0, &eb, &esz, &es);
            hpcm_decode_memory(ctx, eb, esz, 0, &dp, &dw, &dh, &ds);
            double psnr = calc_psnr(rgb.data(), dp, w, h);
            hpcm_free(eb); hpcm_free(dp);

            double sum_enc = 0.0, sum_dec = 0.0;
            uint32_t stream_bytes = 0;
            for (int it = 0; it < iters; ++it) {
                hpcm_encode_rgb(ctx, rgb.data(), w, h, w*3, 0, &eb, &esz, &es);
                hpcm_decode_memory(ctx, eb, esz, 0, &dp, &dw, &dh, &ds);
                sum_enc += es.elapsed_ms;
                sum_dec += ds.elapsed_ms;
                stream_bytes = es.y_bytes + es.z_bytes;
                hpcm_free(eb); hpcm_free(dp);
            }
            double bpp = (double)stream_bytes * 8.0 / (double)(w * h);
            printf("  %s (%ux%u): enc=%.1f ms | dec=%.1f ms | %u B (%.4f bpp) | PSNR=%.2f dB\n",
                   pos[0].c_str(), w, h, sum_enc / iters, sum_dec / iters, stream_bytes, bpp, psnr);
        } else {
            uint32_t res[5][2] = {{512,512},{768,512},{1024,1024},{1920,1080},{3840,2160}};
            int count = hpcm_is_gpu(ctx) ? 5 : 3;
            for (int r = 0; r < count; ++r) {
                uint32_t sw = res[r][0], sh = res[r][1];
                std::vector<uint8_t> srgb((size_t)sw * sh * 3);
                for (uint32_t y = 0; y < sh; ++y) {
                    float yn = (float)y / sh;
                    for (uint32_t x = 0; x < sw; ++x) {
                        float xn = (float)x / sw;
                        float rr = 0.5f + 0.3f*sinf(6.283185f*xn*2.3f + cosf(6.283185f*yn*1.7f));
                        float gg = 0.5f + 0.25f*cosf(6.283185f*yn*3.1f - xn*4.0f);
                        float bb = 0.45f + 0.35f*(1.0f - yn);
                        auto cl = [](float v) -> uint8_t { v = v < 0 ? 0 : (v > 1 ? 1 : v); return (uint8_t)lroundf(v * 255.0f); };
                        srgb[(y*sw+x)*3+0] = cl(rr); srgb[(y*sw+x)*3+1] = cl(gg); srgb[(y*sw+x)*3+2] = cl(bb);
                    }
                }
                uint8_t *eb = nullptr, *dp = nullptr; size_t esz = 0; uint32_t dw = 0, dh = 0; HpcmStats es = {}, ds = {};
                if (r == 0) {
                    hpcm_encode_rgb(ctx, srgb.data(), sw, sh, sw*3, 0, &eb, &esz, &es);
                    hpcm_decode_memory(ctx, eb, esz, 0, &dp, &dw, &dh, &ds);
                    hpcm_free(eb); hpcm_free(dp);
                }
                hpcm_encode_rgb(ctx, srgb.data(), sw, sh, sw*3, 0, &eb, &esz, &es);
                hpcm_decode_memory(ctx, eb, esz, 0, &dp, &dw, &dh, &ds);
                double psnr = calc_psnr(srgb.data(), dp, sw, sh);
                double bpp = (double)(es.y_bytes + es.z_bytes) * 8.0 / (double)(sw * sh);
                printf("  %4ux%-4u: enc=%6.1f ms | dec=%6.1f ms | %6u B (%.4f bpp) | PSNR=%.2f dB\n",
                       sw, sh, es.elapsed_ms, ds.elapsed_ms, es.y_bytes + es.z_bytes, bpp, psnr);
                hpcm_free(eb); hpcm_free(dp);
            }
        }
        hpcm_destroy(ctx);
        return 0;
    }

    print_help();
    return 1;
}

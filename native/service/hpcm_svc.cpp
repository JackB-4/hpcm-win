// HPCM Warm Codec Background Service (hpcm_svc.exe)
// Keeps the quantized neural codec warm in GPU VRAM / CPU RAM so Windows Photos,
// File Explorer, and CLI decode .hpcm images instantaneously (<100ms), then
// automatically unloads VRAM and exits cleanly after idle timeout (default 5 min).
#define NOMINMAX
#include "../include/hpcm_capi.h"
#include "../include/hpcm_format.h"
#include "../include/hpcm_ipc.h"
#include "../include/hpcm_wic_io.h"

#include <windows.h>
#include <shlobj.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::wstring get_exe_dir() {
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    fs::path p(buf);
    return p.parent_path().wstring();
}

std::wstring get_local_appdata_hpcm() {
    wchar_t* p = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &p)) && p) {
        std::wstring res = std::wstring(p) + L"\\HPCM";
        CoTaskMemFree(p);
        return res;
    }
    return L"";
}

struct ModelCatalog {
    std::unordered_map<uint64_t, std::string> by_hash;
    std::string default_path;
    std::vector<std::wstring> search_dirs;

    void scan() {
        by_hash.clear();
        default_path.clear();
        int best_rank = -1;
        for (const auto& dir : search_dirs) {
            std::error_code ec;
            if (dir.empty() || !fs::exists(dir, ec)) continue;
            for (auto& ent : fs::directory_iterator(dir, ec)) {
                if (!ent.is_regular_file(ec)) continue;
                auto ext = ent.path().extension().wstring();
                for (auto& ch : ext) ch = (wchar_t)towlower(ch);
                if (ext != L".hpcmq") continue;

                HANDLE hf = CreateFileW(ent.path().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (hf == INVALID_HANDLE_VALUE) continue;
                hpcm::HpcmqHeader hdr = {};
                DWORD rd = 0;
                ReadFile(hf, &hdr, sizeof(hdr), &rd, nullptr);
                CloseHandle(hf);
                if (rd == sizeof(hdr) && std::memcmp(hdr.magic, hpcm::HPCMQ_MAGIC, 8) == 0) {
                    std::string u8 = hpcm::wide_to_utf8(ent.path().wstring());
                    by_hash[hdr.model_hash] = u8;
                    std::wstring stem = ent.path().stem().wstring();
                    for (auto& ch : stem) ch = (wchar_t)towlower(ch);
                    int rank = 1;
                    if (stem.find(L"hpcm-v2") != std::wstring::npos) rank = 3;
                    else if (stem.find(L"general") != std::wstring::npos) rank = 2;
                    if (rank > best_rank) {
                        best_rank = rank;
                        default_path = u8;
                    }
                }
            }
        }
    }

    std::string resolve(uint64_t hash) {
        if (hash != 0) {
            auto it = by_hash.find(hash);
            if (it != by_hash.end()) return it->second;
            scan();
            it = by_hash.find(hash);
            if (it != by_hash.end()) return it->second;
        }
        if (default_path.empty()) scan();
        return default_path;
    }
};

class ServiceHost {
public:
    ServiceHost(HpcmDevice dev, const std::vector<std::wstring>& extra_dirs) : dev_pref_(dev) {
        for (const auto& d : extra_dirs) catalog_.search_dirs.push_back(d);
        std::wstring app = get_local_appdata_hpcm();
        if (!app.empty()) {
            catalog_.search_dirs.push_back(app + L"\\models");
            catalog_.search_dirs.push_back(app);
        }
        std::wstring exe = get_exe_dir();
        catalog_.search_dirs.push_back(exe + L"\\models");
        catalog_.search_dirs.push_back(exe);
        catalog_.scan();
    }

    ~ServiceHost() {
        if (ctx_) hpcm_destroy(ctx_);
    }

    HpcmContext* get_context(uint64_t hash, std::string& err) {
        if (ctx_ && (hash == 0 || hpcm_model_hash(ctx_) == hash)) {
            return ctx_;
        }
        std::string path = catalog_.resolve(hash);
        if (path.empty()) {
            err = "No matching .hpcmq model found in HPCM models folder";
            return nullptr;
        }
        if (ctx_) {
            hpcm_destroy(ctx_);
            ctx_ = nullptr;
        }
        ctx_ = hpcm_create(path.c_str(), dev_pref_, 0);
        if (!ctx_) {
            err = hpcm_last_error();
            return nullptr;
        }
        return ctx_;
    }

private:
    HpcmDevice dev_pref_;
    ModelCatalog catalog_;
    HpcmContext* ctx_ = nullptr;
};

} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    // Parse simple args: --idle-timeout <sec> --device <auto|gpu|cpu> --models-dir <dir>
    int idle_timeout_sec = 300;
    HpcmDevice dev_pref = HPCM_DEVICE_AUTO;
    std::vector<std::wstring> extra_dirs;

    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    for (int i = 1; i < argc; ++i) {
        std::wstring a = argv[i];
        if (a == L"--idle-timeout" && i + 1 < argc) {
            idle_timeout_sec = _wtoi(argv[++i]);
        } else if (a == L"--device" && i + 1 < argc) {
            std::wstring d = argv[++i];
            if (d == L"cpu") dev_pref = HPCM_DEVICE_CPU;
            else if (d == L"gpu") dev_pref = HPCM_DEVICE_GPU;
            else dev_pref = HPCM_DEVICE_AUTO;
        } else if (a == L"--models-dir" && i + 1 < argc) {
            extra_dirs.push_back(argv[++i]);
        }
    }
    if (argv) LocalFree(argv);

    // Ensure single instance
    HANDLE hMutex = CreateMutexW(nullptr, TRUE, L"Local\\HPCMCodecSvc_SingleInstance_v2");
    if (!hMutex || GetLastError() == ERROR_ALREADY_EXISTS) {
        if (hMutex) CloseHandle(hMutex);
        return 0;
    }

    hpcm_ipc::AppContainerSecurity sec;
    ServiceHost host(dev_pref, extra_dirs);
    // Warm up default model immediately on startup if present
    {
        std::string ignore;
        host.get_context(0, ignore);
    }

    uint64_t shm_seq = 0;
    DWORD pid = GetCurrentProcessId();
    auto last_active = std::chrono::steady_clock::now();
    bool running = true;

    while (running) {
        HANDLE hPipe = CreateNamedPipeW(
            hpcm_ipc::PIPE_NAME,
            PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
            4,
            1024 * 1024,
            1024 * 1024,
            0,
            sec.ptr());
        if (hPipe == INVALID_HANDLE_VALUE) {
            Sleep(50);
            continue;
        }

        OVERLAPPED ov = {};
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        BOOL connected = ConnectNamedPipe(hPipe, &ov);
        if (!connected) {
            DWORD e = GetLastError();
            if (e == ERROR_IO_PENDING) {
                while (true) {
                    DWORD wr = WaitForSingleObject(ov.hEvent, 1000);
                    if (wr == WAIT_OBJECT_0) { connected = TRUE; break; }
                    if (idle_timeout_sec > 0) {
                        auto idle = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now() - last_active).count();
                        if (idle >= idle_timeout_sec) {
                            CancelIo(hPipe);
                            running = false;
                            break;
                        }
                    }
                }
            } else if (e == ERROR_PIPE_CONNECTED) {
                connected = TRUE;
            }
        }
        CloseHandle(ov.hEvent);

        if (!connected || !running) {
            CloseHandle(hPipe);
            break;
        }

        // Switch handle back to synchronous blocking I/O? No, overlapped handle needs sync helper —
        // actually create a second non-overlapped pipe? No, simple sync helper with OVERLAPPED works cleanly!
        auto read_ov = [&](void* buf, size_t n) -> bool {
            uint8_t* p = (uint8_t*)buf;
            HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            while (n > 0) {
                DWORD chunk = (DWORD)(n > 1048576 ? 1048576 : n);
                DWORD rd = 0;
                OVERLAPPED o = {}; o.hEvent = ev;
                ResetEvent(ev);
                if (!ReadFile(hPipe, p, chunk, &rd, &o)) {
                    if (GetLastError() != ERROR_IO_PENDING || !GetOverlappedResult(hPipe, &o, &rd, TRUE)) {
                        CloseHandle(ev); return false;
                    }
                }
                if (rd == 0) { CloseHandle(ev); return false; }
                p += rd; n -= rd;
            }
            CloseHandle(ev);
            return true;
        };
        auto write_ov = [&](const void* buf, size_t n) -> bool {
            const uint8_t* p = (const uint8_t*)buf;
            HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            while (n > 0) {
                DWORD chunk = (DWORD)(n > 1048576 ? 1048576 : n);
                DWORD wr = 0;
                OVERLAPPED o = {}; o.hEvent = ev;
                ResetEvent(ev);
                if (!WriteFile(hPipe, p, chunk, &wr, &o)) {
                    if (GetLastError() != ERROR_IO_PENDING || !GetOverlappedResult(hPipe, &o, &wr, TRUE)) {
                        CloseHandle(ev); return false;
                    }
                }
                if (wr == 0) { CloseHandle(ev); return false; }
                p += wr; n -= wr;
            }
            CloseHandle(ev);
            return true;
        };

        last_active = std::chrono::steady_clock::now();
        hpcm_ipc::IpcReqHeader req = {};
        if (read_ov(&req, sizeof(req)) && req.magic == hpcm_ipc::IPC_MAGIC) {
            hpcm_ipc::IpcRespHeader resp = {};
            resp.magic = hpcm_ipc::IPC_MAGIC;

            if (req.cmd == hpcm_ipc::CMD_STOP) {
                resp.status = 0;
                write_ov(&resp, sizeof(resp));
                running = false;
            } else if (req.cmd == hpcm_ipc::CMD_PING) {
                std::string err;
                HpcmContext* ctx = host.get_context(req.model_hash, err);
                resp.status = ctx ? 0 : -1;
                if (ctx) {
                    resp.used_gpu = hpcm_is_gpu(ctx);
                    std::strncpy(resp.device_name, hpcm_device_name(ctx), sizeof(resp.device_name) - 1);
                }
                write_ov(&resp, sizeof(resp));
            } else if (req.cmd == hpcm_ipc::CMD_DECODE && req.payload_len > 0 && req.payload_len <= 128u * 1024 * 1024) {
                std::vector<uint8_t> blob(req.payload_len);
                if (read_ov(blob.data(), blob.size())) {
                    HpcmFileInfo info = {};
                    uint64_t target_hash = req.model_hash;
                    if (hpcm_probe_memory(blob.data(), blob.size(), &info) == 0 && info.model_hash != 0) {
                        target_hash = info.model_hash;
                    }
                    std::string err;
                    HpcmContext* ctx = host.get_context(target_hash, err);
                    if (!ctx) {
                        resp.status = -1;
                        resp.payload_len = (uint32_t)err.size();
                        write_ov(&resp, sizeof(resp));
                        write_ov(err.data(), err.size());
                    } else {
                        uint8_t* pix = nullptr; uint32_t w = 0, h = 0;
                        HpcmStats st = {};
                        int32_t rc = hpcm_decode_memory(ctx, blob.data(), blob.size(), (req.flags & 1u) ? 1 : 0, &pix, &w, &h, &st);
                        if (rc != 0) {
                            std::string e = hpcm_last_error();
                            resp.status = rc;
                            resp.payload_len = (uint32_t)e.size();
                            write_ov(&resp, sizeof(resp));
                            write_ov(e.data(), e.size());
                        } else {
                            size_t nbytes = (size_t)w * h * 4;
                            char shm_name[64];
                            std::snprintf(shm_name, sizeof(shm_name), "Local\\HPCMShm_%lu_%llu", (unsigned long)pid, (unsigned long long)(++shm_seq));
                            wchar_t wshm[64] = {};
                            MultiByteToWideChar(CP_UTF8, 0, shm_name, -1, wshm, 64);

                            HANDLE hMap = CreateFileMappingW(INVALID_HANDLE_VALUE, sec.ptr(), PAGE_READWRITE, 0, (DWORD)nbytes, wshm);
                            if (hMap) {
                                void* view = MapViewOfFile(hMap, FILE_MAP_WRITE, 0, 0, nbytes);
                                if (view) {
                                    std::memcpy(view, pix, nbytes);
                                    UnmapViewOfFile(view);
                                    resp.status = 0;
                                    resp.width = w;
                                    resp.height = h;
                                    resp.shm_bytes = (uint32_t)nbytes;
                                    resp.elapsed_ms = st.elapsed_ms;
                                    resp.used_gpu = st.used_gpu;
                                    std::strncpy(resp.shm_name, shm_name, sizeof(resp.shm_name) - 1);
                                    std::strncpy(resp.device_name, st.device_name, sizeof(resp.device_name) - 1);
                                    write_ov(&resp, sizeof(resp));
                                    uint8_t ack = 0;
                                    read_ov(&ack, 1); // wait for client to copy out of shared memory
                                }
                                CloseHandle(hMap);
                            } else {
                                resp.status = 0;
                                resp.width = w;
                                resp.height = h;
                                resp.payload_len = (uint32_t)nbytes;
                                resp.elapsed_ms = st.elapsed_ms;
                                resp.used_gpu = st.used_gpu;
                                std::strncpy(resp.device_name, st.device_name, sizeof(resp.device_name) - 1);
                                write_ov(&resp, sizeof(resp));
                                write_ov(pix, nbytes);
                            }
                            hpcm_free(pix);
                        }
                    }
                }
            }
        }

        FlushFileBuffers(hPipe);
        DisconnectNamedPipe(hPipe);
        CloseHandle(hPipe);
        last_active = std::chrono::steady_clock::now();
    }

    CloseHandle(hMutex);
    return 0;
}

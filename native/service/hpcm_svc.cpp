// HPCM Warm Codec Background Service & Rename-to-Convert Watcher (hpcm_svc.exe)
// 1. Keeps the quantized neural codec warm in GPU VRAM / CPU RAM so Windows Photos,
//    File Explorer, and CLI decode .hpcm images instantaneously (<30ms on GPU).
// 2. Watches %USERPROFILE% (skipping AppData, hidden/dot dirs, Temp, node_modules, etc.)
//    so renaming image.png -> image.hpcm compresses automatically in-place, and renaming
//    image.hpcm -> image.png/.jpg/.bmp/.tif decompresses automatically in-place.
// 3. Automatically unloads GPU VRAM back to 0 MB after idle timeout (default 5 min) while
//    keeping the lightweight (~3 MB RAM, 0% CPU) watcher alive; exits cleanly on CMD_STOP.
#define NOMINMAX
#include "../include/hpcm_capi.h"
#include "../include/hpcm_format.h"
#include "../include/hpcm_ipc.h"
#include "../include/hpcm_progress.h"
#include "../include/hpcm_wic_io.h"

#include <windows.h>
#include <commctrl.h>
#include <shlobj.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwctype>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace {

int64_t now_steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::wstring to_lower_w(std::wstring s) {
    for (auto& ch : s) ch = (wchar_t)std::towlower(ch);
    return s;
}

std::wstring get_exe_dir() {
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    return fs::path(buf).parent_path().wstring();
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

std::wstring get_user_profile_dir() {
    wchar_t* p = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_Profile, 0, nullptr, &p)) && p) {
        std::wstring res(p);
        CoTaskMemFree(p);
        if (!res.empty()) return res;
    }
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"USERPROFILE", buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return std::wstring(buf, n);
    return L"";
}

bool read_watch_enabled_registry(bool default_val = false) {
    HKEY hk = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, L"Software\\HPCM", 0, KEY_READ, &hk) != ERROR_SUCCESS) {
        return default_val;
    }
    DWORD val = default_val ? 1u : 0u;
    DWORD sz = sizeof(val);
    DWORD type = 0;
    LSTATUS st = RegQueryValueExW(hk, L"WatchEnabled", nullptr, &type, (LPBYTE)&val, &sz);
    RegCloseKey(hk);
    if (st == ERROR_SUCCESS && type == REG_DWORD) return val != 0;
    return default_val;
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
                auto ext = to_lower_w(ent.path().extension().wstring());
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
                    std::wstring stem = to_lower_w(ent.path().stem().wstring());
                    int rank = 1;
                    if (stem == L"hpcm") rank = 4;
                    else if (stem.find(L"hpcm") != std::wstring::npos) rank = 3;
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
        unload_if_loaded();
    }

    void warm_default() {
        std::lock_guard<std::mutex> lk(mtx_);
        std::string ignore;
        get_context_locked(0, ignore);
    }

    void unload_if_loaded() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (ctx_) {
            hpcm_destroy(ctx_);
            ctx_ = nullptr;
        }
    }

    bool ping(uint64_t hash, bool peek_only, bool watch_active, int32_t& out_used_gpu, char* out_dev, size_t dev_sz) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (peek_only) {
            if (ctx_) {
                out_used_gpu = hpcm_is_gpu(ctx_);
                std::snprintf(out_dev, dev_sz, "%s%s",
                              hpcm_device_name(ctx_),
                              watch_active ? " | rename-watch: ON" : "");
            } else {
                out_used_gpu = 0;
                std::snprintf(out_dev, dev_sz, "%s",
                              watch_active ? "Standby (0 MB VRAM) | rename-watch: ON"
                                           : "Standby (0 MB VRAM)");
            }
            return true;
        }
        std::string err;
        HpcmContext* ctx = get_context_locked(hash, err);
        if (!ctx) return false;
        out_used_gpu = hpcm_is_gpu(ctx);
        std::snprintf(out_dev, dev_sz, "%s%s",
                      hpcm_device_name(ctx),
                      watch_active ? " | rename-watch: ON" : "");
        return true;
    }

    int32_t decode_memory(const uint8_t* data, size_t len, uint64_t req_hash, int output_bgra,
                          uint8_t** out_pix, uint32_t* out_w, uint32_t* out_h, HpcmStats* out_st, std::string& err,
                          HpcmProgressFn prog_fn = nullptr, void* prog_ud = nullptr) {
        std::lock_guard<std::mutex> lk(mtx_);
        HpcmFileInfo info = {};
        uint64_t target_hash = req_hash;
        if (hpcm_probe_memory(data, len, &info) == 0 && info.model_hash != 0) {
            target_hash = info.model_hash;
        }
        if (prog_fn && prog_fn(0, 0, "Loading neural codec...", prog_ud) != 0) {
            err = "Cancelled by user"; return -99;
        }
        HpcmContext* ctx = get_context_locked(target_hash, err);
        if (!ctx) return -1;
        hpcm_set_progress_callback(ctx, prog_fn, prog_ud);
        int32_t rc = hpcm_decode_memory(ctx, data, len, output_bgra, out_pix, out_w, out_h, out_st);
        hpcm_set_progress_callback(ctx, nullptr, nullptr);
        if (rc != 0) err = hpcm_last_error();
        return rc;
    }

    int32_t encode_rgb(const uint8_t* rgb, uint32_t w, uint32_t h, int32_t thumb_max_dim, uint64_t req_hash,
                       uint8_t** out_buf, size_t* out_size, HpcmStats* out_st, std::string& err,
                       HpcmProgressFn prog_fn = nullptr, void* prog_ud = nullptr) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (prog_fn && prog_fn(0, 0, "Loading neural codec...", prog_ud) != 0) {
            err = "Cancelled by user"; return -99;
        }
        HpcmContext* ctx = get_context_locked(req_hash, err);
        if (!ctx) return -1;
        hpcm_set_progress_callback(ctx, prog_fn, prog_ud);
        int32_t rc = hpcm_encode_rgb(ctx, rgb, w, h, w * 3, thumb_max_dim, out_buf, out_size, out_st);
        hpcm_set_progress_callback(ctx, nullptr, nullptr);
        if (rc != 0) err = hpcm_last_error();
        return rc;
    }

    bool encode_file_to_path(const std::wstring& src_path, const std::wstring& dst_path, int thumb_dim, std::string& err,
                             HpcmProgressFn prog_fn = nullptr, void* prog_ud = nullptr) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (prog_fn && prog_fn(0, 0, "Loading neural codec...", prog_ud) != 0) {
            err = "Cancelled by user"; return false;
        }
        HpcmContext* ctx = get_context_locked(0, err);
        if (!ctx) return false;
        std::string src_u8 = hpcm::wide_to_utf8(src_path);
        std::string dst_u8 = hpcm::wide_to_utf8(dst_path);
        HpcmStats st = {};
        hpcm_set_progress_callback(ctx, prog_fn, prog_ud);
        int32_t rc = hpcm_encode_file(ctx, src_u8.c_str(), dst_u8.c_str(), thumb_dim, &st);
        hpcm_set_progress_callback(ctx, nullptr, nullptr);
        if (rc != 0) { err = hpcm_last_error(); return false; }
        return true;
    }

    bool decode_file_to_image(const std::wstring& src_path, const std::wstring& dst_path, std::string& err,
                              HpcmProgressFn prog_fn = nullptr, void* prog_ud = nullptr) {
        std::lock_guard<std::mutex> lk(mtx_);
        std::string src_u8 = hpcm::wide_to_utf8(src_path);
        HpcmFileInfo info = {};
        if (hpcm_probe_file(src_u8.c_str(), &info) != 0) {
            err = hpcm_last_error();
            return false;
        }
        if (prog_fn && prog_fn(0, 0, "Loading neural codec...", prog_ud) != 0) {
            err = "Cancelled by user"; return false;
        }
        HpcmContext* ctx = get_context_locked(info.model_hash, err);
        if (!ctx) return false;
        std::string dst_u8 = hpcm::wide_to_utf8(dst_path);
        HpcmStats st = {};
        hpcm_set_progress_callback(ctx, prog_fn, prog_ud);
        int32_t rc = hpcm_decode_file(ctx, src_u8.c_str(), dst_u8.c_str(), &st);
        hpcm_set_progress_callback(ctx, nullptr, nullptr);
        if (rc != 0) { err = hpcm_last_error(); return false; }
        return true;
    }

private:
    HpcmContext* get_context_locked(uint64_t hash, std::string& err) {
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

    std::mutex mtx_;
    HpcmDevice dev_pref_;
    ModelCatalog catalog_;
    HpcmContext* ctx_ = nullptr;
};

// ---------------- Rename-to-Convert Watcher ----------------

bool is_skipped_dir_name(const std::wstring& lower_comp) {
    if (lower_comp.empty() || lower_comp[0] == L'.') return true;
    static const std::unordered_set<std::wstring> kSkip = {
        L"appdata",
        L"application data",
        L"local settings",
        L"node_modules",
        L"__pycache__",
        L"temp",
        L"tmp",
        L"$recycle.bin",
        L"intelgraphicsprofiles",
        L"contacts",
        L"searches",
        L"links",
        L"saved games",
    };
    return kSkip.find(lower_comp) != kSkip.end();
}

bool is_decode_target_ext(const std::wstring& ext_lower) {
    return ext_lower == L".png" || ext_lower == L".jpg" || ext_lower == L".jpeg" ||
           ext_lower == L".bmp" || ext_lower == L".tif" || ext_lower == L".tiff";
}

// Fast zero-I/O path & extension filter run directly on the ReadDirectoryChangesW thread
bool should_watch_candidate(const std::wstring& rel_path) {
    if (rel_path.empty()) return false;
    size_t start = 0;
    std::wstring filename;
    while (start < rel_path.size()) {
        size_t sep = rel_path.find_first_of(L"\\/", start);
        if (sep == std::wstring::npos) {
            filename = rel_path.substr(start);
            break;
        }
        std::wstring comp = to_lower_w(rel_path.substr(start, sep - start));
        if (is_skipped_dir_name(comp)) return false;
        start = sep + 1;
    }
    if (filename.empty() || filename[0] == L'.') return false;
    if (filename.size() >= 2 && filename[0] == L'~' && filename[1] == L'$') return false;
    std::wstring fn_lower = to_lower_w(filename);
    if (fn_lower.find(L".hpcm_tmp_") != std::wstring::npos) return false;

    size_t dot = fn_lower.find_last_of(L'.');
    if (dot == std::wstring::npos) return false;
    std::wstring ext = fn_lower.substr(dot);
    return (ext == L".hpcm") || is_decode_target_ext(ext);
}

bool looks_like_standard_image(const uint8_t* m, DWORD n) {
    if (n < 4) return false;
    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if (n >= 8 && m[0] == 0x89 && m[1] == 0x50 && m[2] == 0x4E && m[3] == 0x47 &&
        m[4] == 0x0D && m[5] == 0x0A && m[6] == 0x1A && m[7] == 0x0A) return true;
    // JPEG: FF D8 FF
    if (m[0] == 0xFF && m[1] == 0xD8 && m[2] == 0xFF) return true;
    // BMP: 'B' 'M'
    if (m[0] == 'B' && m[1] == 'M') return true;
    // GIF: 'G' 'I' 'F' '8'
    if (m[0] == 'G' && m[1] == 'I' && m[2] == 'F' && m[3] == '8') return true;
    // TIFF: II*\0 or MM\0*
    if ((m[0] == 'I' && m[1] == 'I' && m[2] == 0x2A && m[3] == 0x00) ||
        (m[0] == 'M' && m[1] == 'M' && m[2] == 0x00 && m[3] == 0x2A)) return true;
    // WebP: RIFF....WEBP
    if (n >= 12 && std::memcmp(m, "RIFF", 4) == 0 && std::memcmp(m + 8, "WEBP", 4) == 0) return true;
    // HEIC / AVIF / ISOBMFF: ....ftyp
    if (n >= 12 && std::memcmp(m + 4, "ftyp", 4) == 0) return true;
    return false;
}

std::vector<std::wstring> get_watched_media_dirs() {
    std::vector<std::wstring> dirs;
    std::unordered_set<std::wstring> seen;
    auto add_dir = [&](std::wstring p) {
        while (!p.empty() && (p.back() == L'\\' || p.back() == L'/')) p.pop_back();
        if (p.empty()) return;
        DWORD attr = GetFileAttributesW(p.c_str());
        if (attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY)) return;
        std::wstring key = to_lower_w(p);
        if (seen.insert(key).second) dirs.push_back(std::move(p));
    };
    const KNOWNFOLDERID kfids[] = {
        FOLDERID_Desktop,
        FOLDERID_Downloads,
        FOLDERID_Pictures,
        FOLDERID_Documents,
    };
    for (const auto& id : kfids) {
        wchar_t* p = nullptr;
        if (SUCCEEDED(SHGetKnownFolderPath(id, 0, nullptr, &p)) && p) {
            add_dir(p);
            CoTaskMemFree(p);
        }
    }
    std::wstring prof = get_user_profile_dir();
    if (!prof.empty()) {
        add_dir(prof + L"\\Desktop");
        add_dir(prof + L"\\Downloads");
        add_dir(prof + L"\\Pictures");
        add_dir(prof + L"\\Documents");
    }
    wchar_t od[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"OneDrive", od, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        std::wstring ods(od, n);
        add_dir(ods + L"\\Desktop");
        add_dir(ods + L"\\Pictures");
        add_dir(ods + L"\\Documents");
    }
    return dirs;
}

class RenameWatcher {
public:
    RenameWatcher(ServiceHost& host, std::atomic<int64_t>& last_active_ms, HANDLE stop_event)
        : host_(host), last_active_ms_(last_active_ms), stop_event_(stop_event) {}

    bool start(const std::vector<std::wstring>& root_dirs) {
        for (auto root : root_dirs) {
            while (!root.empty() && (root.back() == L'\\' || root.back() == L'/')) root.pop_back();
            if (root.empty()) continue;
            HANDLE h = CreateFileW(
                root.c_str(),
                FILE_LIST_DIRECTORY,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED,
                nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                watched_dirs_.push_back({std::move(root), h});
            }
        }
        if (watched_dirs_.empty()) return false;

        active_ = true;
        worker_thread_ = std::thread([this]() { worker_loop(); });
        for (size_t i = 0; i < watched_dirs_.size(); ++i) {
            watch_threads_.emplace_back([this, i]() { watch_loop(i); });
        }
        return true;
    }

    void stop() {
        if (!active_) return;
        active_ = false;
        for (auto& wd : watched_dirs_) {
            if (wd.handle != INVALID_HANDLE_VALUE) CancelIoEx(wd.handle, nullptr);
        }
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            stopping_ = true;
        }
        q_cv_.notify_all();
        for (auto& t : watch_threads_) {
            if (t.joinable()) t.join();
        }
        watch_threads_.clear();
        if (worker_thread_.joinable()) worker_thread_.join();
        for (auto& wd : watched_dirs_) {
            if (wd.handle != INVALID_HANDLE_VALUE) {
                CloseHandle(wd.handle);
                wd.handle = INVALID_HANDLE_VALUE;
            }
        }
        watched_dirs_.clear();
    }

    bool is_active() const { return active_; }

private:
    struct WatchedDir {
        std::wstring root;
        HANDLE handle = INVALID_HANDLE_VALUE;
    };

    void enqueue(const std::wstring& full_path) {
        std::wstring key = to_lower_w(full_path);
        std::lock_guard<std::mutex> lk(q_mtx_);
        if (queued_set_.find(key) != queued_set_.end()) return;
        queued_set_.insert(key);
        queue_.push_back(full_path);
        q_cv_.notify_one();
    }

    bool is_recent_self_write(const std::wstring& lower_path) {
        std::lock_guard<std::mutex> lk(self_mtx_);
        int64_t now = now_steady_ms();
        for (auto it = self_writes_.begin(); it != self_writes_.end(); ) {
            if (now - it->second > 5000) it = self_writes_.erase(it);
            else ++it;
        }
        auto it = self_writes_.find(lower_path);
        return (it != self_writes_.end() && (now - it->second) < 2500);
    }

    void mark_self_write(const std::wstring& lower_path) {
        std::lock_guard<std::mutex> lk(self_mtx_);
        self_writes_[lower_path] = now_steady_ms();
    }

    void watch_loop(size_t dir_idx) {
        HANDLE dir_handle = watched_dirs_[dir_idx].handle;
        const std::wstring& root_dir = watched_dirs_[dir_idx].root;
        std::vector<uint8_t> buf(64 * 1024);
        HANDLE io_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        HANDLE waits[2] = { stop_event_, io_ev };

        while (WaitForSingleObject(stop_event_, 0) != WAIT_OBJECT_0) {
            ResetEvent(io_ev);
            OVERLAPPED ov = {};
            ov.hEvent = io_ev;
            DWORD bytes_ret = 0;
            BOOL ok = ReadDirectoryChangesW(
                dir_handle,
                buf.data(),
                (DWORD)buf.size(),
                TRUE, // watch media folder subtree (Desktop/Downloads/Pictures/Documents)
                FILE_NOTIFY_CHANGE_FILE_NAME,
                &bytes_ret,
                &ov,
                nullptr);
            if (!ok) {
                DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) {
                    if (WaitForSingleObject(stop_event_, 200) == WAIT_OBJECT_0) break;
                    continue;
                }
            }

            DWORD wr = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
            if (wr == WAIT_OBJECT_0) {
                CancelIoEx(dir_handle, &ov);
                break;
            }
            if (wr != WAIT_OBJECT_0 + 1) break;

            if (!GetOverlappedResult(dir_handle, &ov, &bytes_ret, FALSE)) {
                if (WaitForSingleObject(stop_event_, 0) == WAIT_OBJECT_0) break;
                continue;
            }
            if (bytes_ret == 0) continue;

            size_t offset = 0;
            while (offset < bytes_ret) {
                auto* info = reinterpret_cast<const FILE_NOTIFY_INFORMATION*>(buf.data() + offset);
                if (info->Action == FILE_ACTION_RENAMED_NEW_NAME && info->FileNameLength > 0) {
                    std::wstring rel(info->FileName, info->FileNameLength / sizeof(wchar_t));
                    if (should_watch_candidate(rel)) {
                        enqueue(root_dir + L"\\" + rel);
                    }
                }
                if (info->NextEntryOffset == 0) break;
                offset += info->NextEntryOffset;
            }
        }

        CloseHandle(io_ev);
    }

    void worker_loop() {
        std::unique_ptr<hpcm::ScopedWindowsProgress> batch_prog;
        int batch_done = 0;
        int batch_total = 0;

        while (true) {
            std::wstring path;
            size_t pending_after = 0;
            {
                std::unique_lock<std::mutex> lk(q_mtx_);
                if (queue_.empty() && batch_prog) {
                    batch_prog->finish();
                    batch_prog.reset();
                    batch_done = 0;
                    batch_total = 0;
                }
                q_cv_.wait(lk, [&]() { return stopping_ || !queue_.empty(); });
                if (stopping_) break;
                path = std::move(queue_.front());
                queue_.pop_front();
                queued_set_.erase(to_lower_w(path));
                pending_after = queue_.size();
            }
            if (batch_prog && batch_prog->is_cancelled()) {
                std::lock_guard<std::mutex> lk(q_mtx_);
                queue_.clear();
                queued_set_.clear();
                batch_prog->close();
                batch_prog.reset();
                batch_done = 0;
                batch_total = 0;
                continue;
            }
            int cur_total = batch_done + 1 + (int)pending_after;
            if (cur_total > batch_total) batch_total = cur_total;
            bool did_work = process_path(path, batch_prog, batch_done, batch_total);
            if (did_work) ++batch_done;
        }
        if (batch_prog) {
            batch_prog->close();
            batch_prog.reset();
        }
    }

    bool process_path(const std::wstring& full_path, std::unique_ptr<hpcm::ScopedWindowsProgress>& batch_prog,
                      int batch_idx, int batch_total) {
        std::wstring lower_path = to_lower_w(full_path);
        if (is_recent_self_write(lower_path)) return false;

        // Brief settle delay so Explorer / caller releases rename handles
        if (WaitForSingleObject(stop_event_, 60) == WAIT_OBJECT_0) return false;

        DWORD attr = GetFileAttributesW(full_path.c_str());
        if (attr == INVALID_FILE_ATTRIBUTES) return false;
        if (attr & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM | FILE_ATTRIBUTE_OFFLINE)) return false;

        // Peek first 16 bytes with retry on sharing violation
        uint8_t magic[16] = {};
        DWORD rd = 0;
        LARGE_INTEGER fsz = {};
        HANDLE hf = INVALID_HANDLE_VALUE;
        for (int attempt = 0; attempt < 10; ++attempt) {
            hf = CreateFileW(full_path.c_str(), GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (hf != INVALID_HANDLE_VALUE) break;
            DWORD err = GetLastError();
            if (err != ERROR_SHARING_VIOLATION && err != ERROR_LOCK_VIOLATION) return false;
            if (WaitForSingleObject(stop_event_, 50) == WAIT_OBJECT_0) return false;
        }
        if (hf == INVALID_HANDLE_VALUE) return false;
        GetFileSizeEx(hf, &fsz);
        ReadFile(hf, magic, sizeof(magic), &rd, nullptr);
        CloseHandle(hf);

        if (fsz.QuadPart < 16 || fsz.QuadPart > (LONGLONG)(1024LL * 1024 * 1024)) return false;

        bool is_hpcm = (rd >= 8 && std::memcmp(magic, hpcm::HPCMBIT2_MAGIC, 8) == 0);
        fs::path p(full_path);
        std::wstring ext = to_lower_w(p.extension().wstring());
        uint64_t seq = ++tmp_seq_;
        DWORD pid = GetCurrentProcessId();

        auto ensure_progress = [&](const std::wstring& title, const std::wstring& verb,
                                   uint32_t w, uint32_t h, bool is_enc) -> hpcm::ScopedWindowsProgress& {
            std::wstring l1 = (batch_total > 1)
                ? (verb + L" (" + std::to_wstring(batch_idx + 1) + L" of " + std::to_wstring(batch_total) + L"): " + p.filename().wstring())
                : (verb + L" " + p.filename().wstring());
            if (!batch_prog) {
                batch_prog = std::make_unique<hpcm::ScopedWindowsProgress>(
                    title, l1, L"Preparing...", 120, true, is_enc);
            }
            batch_prog->begin_batch_item(title, l1, w, h, is_enc, batch_idx, batch_total);
            return *batch_prog;
        };

        if (ext == L".hpcm") {
            // Rename-to-Encode: standard image renamed to *.hpcm
            if (is_hpcm) return false; // already HPCM!
            if (!looks_like_standard_image(magic, rd)) return false; // not an image!

            auto& progress = ensure_progress(L"HPCM - Compressing", L"Compressing", 0, 0, true);

            fs::path tmp_path = p.parent_path() / (p.stem().wstring() + L".hpcm_tmp_" +
                                std::to_wstring(pid) + L"_" + std::to_wstring(seq) + L".hpcm");
            std::string err;
            if (!host_.encode_file_to_path(full_path, tmp_path.wstring(), 160, err,
                                           &hpcm::ScopedWindowsProgress::capi_callback, &progress)) {
                DeleteFileW(tmp_path.c_str());
                return true;
            }
            std::error_code ec;
            auto out_sz = fs::file_size(tmp_path, ec);
            if (ec || out_sz < sizeof(hpcm::HpcmV2Header)) {
                DeleteFileW(tmp_path.c_str());
                return true;
            }
            progress.update(990, 998, L"Replacing file...");
            mark_self_write(lower_path);
            bool swapped = false;
            for (int r = 0; r < 6; ++r) {
                if (MoveFileExW(tmp_path.c_str(), full_path.c_str(),
                                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                    swapped = true;
                    break;
                }
                if (WaitForSingleObject(stop_event_, 80) == WAIT_OBJECT_0) break;
            }
            if (!swapped) {
                DeleteFileW(tmp_path.c_str());
                return true;
            }
            progress.finish_item_calibration();
            progress.update(1000, 1000, L"Done");
            last_active_ms_.store(now_steady_ms());
            SHChangeNotify(SHCNE_UPDATEITEM, SHCNF_PATHW | SHCNF_FLUSHNOWAIT, full_path.c_str(), nullptr);
            return true;
        } else if (is_decode_target_ext(ext)) {
            // Rename-to-Decode: real HPCMBIT2 file renamed to *.png/.jpg/.jpeg/.bmp/.tif/.tiff
            if (!is_hpcm) return false; // regular image rename -- ignore!

            HpcmFileInfo info = {};
            hpcm_probe_file(hpcm::wide_to_utf8(full_path).c_str(), &info);
            auto& progress = ensure_progress(L"HPCM - Decoding", L"Decoding", info.width, info.height, false);

            fs::path tmp_path = p.parent_path() / (p.stem().wstring() + L".hpcm_tmp_" +
                                std::to_wstring(pid) + L"_" + std::to_wstring(seq) + ext);
            std::string err;
            if (!host_.decode_file_to_image(full_path, tmp_path.wstring(), err,
                                            &hpcm::ScopedWindowsProgress::capi_callback, &progress)) {
                DeleteFileW(tmp_path.c_str());
                return true;
            }
            std::error_code ec;
            auto out_sz = fs::file_size(tmp_path, ec);
            if (ec || out_sz < 16) {
                DeleteFileW(tmp_path.c_str());
                return true;
            }
            progress.update(990, 998, L"Replacing file...");
            mark_self_write(lower_path);
            bool swapped = false;
            for (int r = 0; r < 6; ++r) {
                if (MoveFileExW(tmp_path.c_str(), full_path.c_str(),
                                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                    swapped = true;
                    break;
                }
                if (WaitForSingleObject(stop_event_, 80) == WAIT_OBJECT_0) break;
            }
            if (!swapped) {
                DeleteFileW(tmp_path.c_str());
                return true;
            }
            progress.finish_item_calibration();
            progress.update(1000, 1000, L"Done");
            last_active_ms_.store(now_steady_ms());
            SHChangeNotify(SHCNE_UPDATEITEM, SHCNF_PATHW | SHCNF_FLUSHNOWAIT, full_path.c_str(), nullptr);
            return true;
        }
        return false;
    }

    ServiceHost& host_;
    std::atomic<int64_t>& last_active_ms_;
    HANDLE stop_event_ = nullptr;
    std::vector<WatchedDir> watched_dirs_;
    bool active_ = false;
    std::atomic<uint64_t> tmp_seq_{0};

    std::vector<std::thread> watch_threads_;
    std::thread worker_thread_;

    std::mutex q_mtx_;
    std::condition_variable q_cv_;
    std::deque<std::wstring> queue_;
    std::unordered_set<std::wstring> queued_set_;
    bool stopping_ = false;

    std::mutex self_mtx_;
    std::unordered_map<std::wstring, int64_t> self_writes_;
};

void prune_old_photo_previews() {
    std::error_code ec;
    fs::path view_dir = fs::temp_directory_path(ec) / L"hpcm_view";
    if (ec || !fs::exists(view_dir, ec)) return;
    auto cutoff = fs::file_time_type::clock::now() - std::chrono::minutes(10);
    for (auto& ent : fs::directory_iterator(view_dir, ec)) {
        auto ft = ent.last_write_time(ec);
        if (!ec && ft < cutoff) {
            std::error_code rm_ec;
            if (ent.is_directory(rm_ec)) fs::remove_all(ent.path(), rm_ec);
            else fs::remove(ent.path(), rm_ec);
        }
    }
}

} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    // Enable crisp Per-Monitor V2 DPI scaling & ComCtl32 v6 for rename-to-convert progress dialogs!
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    INITCOMMONCONTROLSEX ic = {sizeof(ic), ICC_STANDARD_CLASSES | ICC_PROGRESS_CLASS};
    InitCommonControlsEx(&ic);

    // Parse args: --idle-timeout <sec> --device <auto|gpu|cpu> --models-dir <dir> --lazy --watch --no-watch
    int idle_timeout_sec = 300;
    HpcmDevice dev_pref = HPCM_DEVICE_AUTO;
    std::vector<std::wstring> extra_dirs;
    bool lazy_start = false;
    int watch_override = -1; // -1 = use registry (default ON), 0 = off, 1 = on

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
        } else if (a == L"--lazy") {
            lazy_start = true;
        } else if (a == L"--watch") {
            watch_override = 1;
        } else if (a == L"--no-watch") {
            watch_override = 0;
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
    if (!lazy_start) {
        host.warm_default();
    }

    HANDLE hStopEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    std::atomic<int64_t> last_active_ms(now_steady_ms());

    bool want_watch = (watch_override >= 0) ? (watch_override != 0) : read_watch_enabled_registry(false);
    RenameWatcher watcher(host, last_active_ms, hStopEvent);
    bool watch_active = false;
    if (want_watch) {
        watch_active = watcher.start(get_watched_media_dirs());
    }

    uint64_t shm_seq = 0;
    DWORD pid = GetCurrentProcessId();
    bool running = true;

    HANDLE hPipe = CreateNamedPipeW(
        hpcm_ipc::PIPE_NAME,
        PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
        4,
        1024 * 1024,
        1024 * 1024,
        0,
        sec.ptr());

    while (running) {
        if (hPipe == INVALID_HANDLE_VALUE) {
            Sleep(50);
            hPipe = CreateNamedPipeW(
                hpcm_ipc::PIPE_NAME,
                PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                4,
                1024 * 1024,
                1024 * 1024,
                0,
                sec.ptr());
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
                        int64_t idle_sec = (now_steady_ms() - last_active_ms.load()) / 1000;
                        if (idle_sec >= idle_timeout_sec) {
                            prune_old_photo_previews();
                            if (watch_active) {
                                // Free 100% GPU VRAM & model weights while keeping the lightweight rename watcher alive!
                                host.unload_if_loaded();
                            } else {
                                CancelIo(hPipe);
                                running = false;
                                break;
                            }
                        }
                    }
                }
            } else if (e == ERROR_PIPE_CONNECTED) {
                connected = TRUE;
            }
        }
        CloseHandle(ov.hEvent);

        if (!connected || !running) {
            break;
        }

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

        hpcm_ipc::IpcReqHeader req = {};
        if (read_ov(&req, sizeof(req)) && req.magic == hpcm_ipc::IPC_MAGIC) {
            hpcm_ipc::IpcRespHeader resp = {};
            resp.magic = hpcm_ipc::IPC_MAGIC;

            if (req.cmd == hpcm_ipc::CMD_STOP) {
                resp.status = 0;
                write_ov(&resp, sizeof(resp));
                running = false;
            } else if (req.cmd == hpcm_ipc::CMD_PING) {
                bool peek_only = (req.flags & 1u) != 0;
                bool ok = host.ping(req.model_hash, peek_only, watch_active, resp.used_gpu, resp.device_name, sizeof(resp.device_name));
                resp.status = ok ? 0 : -1;
                if (!peek_only && ok) last_active_ms.store(now_steady_ms());
                write_ov(&resp, sizeof(resp));
            } else if (req.cmd == hpcm_ipc::CMD_DECODE && req.payload_len > 0 && req.payload_len <= hpcm_ipc::IPC_MAX_PAYLOAD) {
                last_active_ms.store(now_steady_ms());
                std::vector<uint8_t> blob(req.payload_len);
                if (read_ov(blob.data(), blob.size())) {
                    uint8_t* pix = nullptr; uint32_t w = 0, h = 0;
                    HpcmStats st = {};
                    std::string err;
                    bool stream_prog = (req.flags & hpcm_ipc::IPC_FLAG_STREAM_PROGRESS) != 0;

                    struct StreamCtx {
                        decltype(write_ov)* wfn;
                        HANDLE cancel_ev;
                        bool broken;
                    };
                    uint8_t cancel_byte = 0;
                    DWORD cancel_rd = 0;
                    OVERLAPPED cancel_ov = {};
                    bool cancel_armed = false;
                    StreamCtx sctx = { &write_ov, nullptr, false };
                    if (stream_prog) {
                        cancel_ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                        if (cancel_ov.hEvent) {
                            BOOL rok = ReadFile(hPipe, &cancel_byte, 1, &cancel_rd, &cancel_ov);
                            if (rok || GetLastError() != ERROR_IO_PENDING) {
                                sctx.broken = true; // Client already closed pipe or sent abort
                            } else {
                                cancel_armed = true;
                                sctx.cancel_ev = cancel_ov.hEvent;
                            }
                        }
                    }

                    auto prog_cb = [](int32_t pct, int32_t cap, const char* stage, void* ud) -> int32_t {
                        auto* sc = static_cast<StreamCtx*>(ud);
                        if (sc->broken) return 1;
                        if (sc->cancel_ev && WaitForSingleObject(sc->cancel_ev, 0) == WAIT_OBJECT_0) {
                            sc->broken = true;
                            return 1;
                        }
                        if (pct < 0 && cap < 0) return 0; // fast cancel-poll only (zero pipe overhead!)
                        hpcm_ipc::IpcProgressPacket pkt = {};
                        pkt.magic = hpcm_ipc::IPC_PROG_MAGIC;
                        pkt.pct = pct;
                        pkt.cap_pct = cap;
                        if (stage) std::strncpy(pkt.stage, stage, sizeof(pkt.stage) - 1);
                        if (!(*sc->wfn)(&pkt, sizeof(pkt))) {
                            sc->broken = true;
                            return 1;
                        }
                        return 0;
                    };
                    int32_t rc = host.decode_memory(blob.data(), blob.size(), req.model_hash, (req.flags & 1u) ? 1 : 0,
                                                    &pix, &w, &h, &st, err,
                                                    stream_prog ? +prog_cb : nullptr,
                                                    stream_prog ? static_cast<void*>(&sctx) : nullptr);
                    if (cancel_armed) {
                        CancelIoEx(hPipe, &cancel_ov);
                        DWORD dummy = 0;
                        GetOverlappedResult(hPipe, &cancel_ov, &dummy, TRUE);
                    }
                    if (cancel_ov.hEvent) CloseHandle(cancel_ov.hEvent);

                    if (rc != 0 || !pix) {
                        resp.status = (rc != 0) ? rc : -1;
                        resp.payload_len = (uint32_t)err.size();
                        if (!sctx.broken) {
                            write_ov(&resp, sizeof(resp));
                            if (!err.empty()) write_ov(err.data(), err.size());
                        }
                    } else {
                        size_t nbytes = (size_t)w * (size_t)h * 4u;
                        HANDLE hMap = nullptr;
                        char shm_name[64] = {};
                        if (nbytes <= 0xFFFFFFFFull) {
                            std::snprintf(shm_name, sizeof(shm_name), "Local\\HPCMShm_%lu_%llu", (unsigned long)pid, (unsigned long long)(++shm_seq));
                            wchar_t wshm[64] = {};
                            MultiByteToWideChar(CP_UTF8, 0, shm_name, -1, wshm, 64);
                            hMap = CreateFileMappingW(INVALID_HANDLE_VALUE, sec.ptr(), PAGE_READWRITE,
                                                      (DWORD)((uint64_t)nbytes >> 32), (DWORD)((uint64_t)nbytes & 0xFFFFFFFFull), wshm);
                        }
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
                                read_ov(&ack, 1);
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
                last_active_ms.store(now_steady_ms());
            } else if (req.cmd == hpcm_ipc::CMD_ENCODE && req.payload_len > 0 && req.payload_len <= hpcm_ipc::IPC_MAX_PAYLOAD &&
                       req.width > 0 && req.height > 0 && (size_t)req.width * req.height * 3 == req.payload_len) {
                last_active_ms.store(now_steady_ms());
                std::vector<uint8_t> rgb(req.payload_len);
                if (read_ov(rgb.data(), rgb.size())) {
                    uint8_t* out_buf = nullptr;
                    size_t out_sz = 0;
                    HpcmStats st = {};
                    std::string err;
                    bool stream_prog = (req.flags & hpcm_ipc::IPC_FLAG_STREAM_PROGRESS) != 0;
                    int32_t thumb_dim = (int32_t)(req.flags & 0xFFFFu);

                    struct StreamCtx {
                        decltype(write_ov)* wfn;
                        HANDLE cancel_ev;
                        bool broken;
                    };
                    uint8_t cancel_byte = 0;
                    DWORD cancel_rd = 0;
                    OVERLAPPED cancel_ov = {};
                    bool cancel_armed = false;
                    StreamCtx sctx = { &write_ov, nullptr, false };
                    if (stream_prog) {
                        cancel_ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                        if (cancel_ov.hEvent) {
                            BOOL rok = ReadFile(hPipe, &cancel_byte, 1, &cancel_rd, &cancel_ov);
                            if (rok || GetLastError() != ERROR_IO_PENDING) {
                                sctx.broken = true;
                            } else {
                                cancel_armed = true;
                                sctx.cancel_ev = cancel_ov.hEvent;
                            }
                        }
                    }

                    auto prog_cb = [](int32_t pct, int32_t cap, const char* stage, void* ud) -> int32_t {
                        auto* sc = static_cast<StreamCtx*>(ud);
                        if (sc->broken) return 1;
                        if (sc->cancel_ev && WaitForSingleObject(sc->cancel_ev, 0) == WAIT_OBJECT_0) {
                            sc->broken = true;
                            return 1;
                        }
                        if (pct < 0 && cap < 0) return 0;
                        hpcm_ipc::IpcProgressPacket pkt = {};
                        pkt.magic = hpcm_ipc::IPC_PROG_MAGIC;
                        pkt.pct = pct;
                        pkt.cap_pct = cap;
                        if (stage) std::strncpy(pkt.stage, stage, sizeof(pkt.stage) - 1);
                        if (!(*sc->wfn)(&pkt, sizeof(pkt))) {
                            sc->broken = true;
                            return 1;
                        }
                        return 0;
                    };
                    int32_t rc = host.encode_rgb(rgb.data(), req.width, req.height, thumb_dim, req.model_hash,
                                                 &out_buf, &out_sz, &st, err,
                                                 stream_prog ? +prog_cb : nullptr,
                                                 stream_prog ? static_cast<void*>(&sctx) : nullptr);
                    if (cancel_armed) {
                        CancelIoEx(hPipe, &cancel_ov);
                        DWORD dummy = 0;
                        GetOverlappedResult(hPipe, &cancel_ov, &dummy, TRUE);
                    }
                    if (cancel_ov.hEvent) CloseHandle(cancel_ov.hEvent);

                    if (rc != 0 || !out_buf) {
                        resp.status = (rc != 0) ? rc : -1;
                        resp.payload_len = (uint32_t)err.size();
                        if (!sctx.broken) {
                            write_ov(&resp, sizeof(resp));
                            if (!err.empty()) write_ov(err.data(), err.size());
                        }
                    } else {
                        resp.status = 0;
                        resp.width = req.width;
                        resp.height = req.height;
                        resp.payload_len = (uint32_t)out_sz;
                        resp.elapsed_ms = st.elapsed_ms;
                        resp.used_gpu = st.used_gpu;
                        std::strncpy(resp.device_name, st.device_name, sizeof(resp.device_name) - 1);
                        write_ov(&resp, sizeof(resp));
                        write_ov(out_buf, out_sz);
                        hpcm_free(out_buf);
                    }
                }
                last_active_ms.store(now_steady_ms());
            }
        }

        FlushFileBuffers(hPipe);
        DisconnectNamedPipe(hPipe);
    }

    if (hPipe != INVALID_HANDLE_VALUE) CloseHandle(hPipe);
    SetEvent(hStopEvent);
    watcher.stop();
    host.unload_if_loaded();
    CloseHandle(hStopEvent);
    CloseHandle(hMutex);
    return 0;
}

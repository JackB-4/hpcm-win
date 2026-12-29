#pragma once
// Local Named Pipe + Shared Memory IPC protocol between hpcm_wic.dll / hpcm_gui.exe / hpcm.exe and hpcm_svc.exe.
// Keeps quantized model weights warm in GPU VRAM / RAM for instant (<100ms) photo browsing,
// streams FLOP-calibrated 0..1000 permille stage progress packets, and supports sub-millisecond
// overlapped Cancel via a Win32 cancel_event HANDLE!

#define NOMINMAX
#include <windows.h>
#include <sddl.h>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace hpcm_ipc {

static constexpr const wchar_t* PIPE_NAME = L"\\\\.\\pipe\\HPCMCodecSvc_v2";
static constexpr uint32_t IPC_MAGIC      = 0x48504332u; // "HPC2"
static constexpr uint32_t IPC_PROG_MAGIC = 0x50435048u; // "HPCP"

// Optional request flag bit 31: stream IpcProgressPacket frames before IpcRespHeader
static constexpr uint32_t IPC_FLAG_STREAM_PROGRESS = 0x80000000u;

// Max IPC payload (1 GiB handles up to ~256 MP RGB8/RGBA8 photos cleanly through the warm service!)
static constexpr uint32_t IPC_MAX_PAYLOAD = 1024u * 1024u * 1024u;

enum IpcCommand : uint32_t {
    CMD_PING   = 1,
    CMD_DECODE = 2, // payload: .hpcm bytes -> response: shared-memory section name + w, h, stats
    CMD_ENCODE = 3, // payload: RGB bytes   -> response: .hpcm bytes
    CMD_STOP   = 4,
};

#pragma pack(push, 1)
struct IpcReqHeader {
    uint32_t magic;
    uint32_t cmd;
    uint32_t flags;       // DECODE: bit0 = output_bgra, bit31 = stream progress; ENCODE: low16 = thumb_max_dim, bit31 = stream progress
    uint32_t payload_len;
    uint64_t model_hash;  // 0 = default model
    uint32_t width;       // used by ENCODE
    uint32_t height;      // used by ENCODE
};

struct IpcProgressPacket {
    uint32_t magic;       // IPC_PROG_MAGIC
    int32_t  pct;         // 0..1000 permille (FLOP-weighted)
    int32_t  cap_pct;     // pct..1000
    char     stage[96];   // null-terminated UTF-8 stage label or "@DEV:<name>" / "@DIM:<W>x<H>"
};

struct IpcRespHeader {
    uint32_t magic;
    int32_t  status;      // 0 = ok, -99 = cancelled, other non-zero = error
    uint32_t width;
    uint32_t height;
    uint32_t payload_len; // bytes following header (error msg, or .hpcm bytes, or 0 if shm used)
    uint32_t shm_bytes;   // >0 means pixels are in shared memory section `shm_name`
    double   elapsed_ms;
    int32_t  used_gpu;
    char     shm_name[64];
    char     device_name[96];
};
#pragma pack(pop)

// Client progress callback: return true to continue, false to cancel (closes pipe immediately)
using ClientProgressFn = std::function<bool(int32_t permille, int32_t cap_permille, const char* stage)>;

inline bool write_exact_ov(HANDLE h, const void* buf, size_t n, HANDLE cancel_ev = nullptr, bool* out_cancelled = nullptr) {
    const uint8_t* p = (const uint8_t*)buf;
    HANDLE io_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!io_ev) return false;
    while (n > 0) {
        if (cancel_ev && WaitForSingleObject(cancel_ev, 0) == WAIT_OBJECT_0) {
            if (out_cancelled) *out_cancelled = true;
            CloseHandle(io_ev);
            return false;
        }
        DWORD chunk = (DWORD)(n > 1048576 ? 1048576 : n);
        DWORD wr = 0;
        OVERLAPPED ov = {};
        ov.hEvent = io_ev;
        ResetEvent(io_ev);
        BOOL ok = WriteFile(h, p, chunk, &wr, &ov);
        if (!ok) {
            if (GetLastError() != ERROR_IO_PENDING) { CloseHandle(io_ev); return false; }
            if (cancel_ev) {
                HANDLE waits[2] = { io_ev, cancel_ev };
                DWORD w = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
                if (w != WAIT_OBJECT_0) {
                    CancelIoEx(h, &ov);
                    DWORD dummy = 0;
                    GetOverlappedResult(h, &ov, &dummy, TRUE);
                    if (out_cancelled) *out_cancelled = true;
                    CloseHandle(io_ev);
                    return false;
                }
            }
            if (!GetOverlappedResult(h, &ov, &wr, TRUE)) { CloseHandle(io_ev); return false; }
        }
        if (wr == 0) { CloseHandle(io_ev); return false; }
        p += wr; n -= wr;
    }
    CloseHandle(io_ev);
    return true;
}

inline bool read_exact_ov(HANDLE h, void* buf, size_t n, HANDLE cancel_ev = nullptr, bool* out_cancelled = nullptr) {
    uint8_t* p = (uint8_t*)buf;
    HANDLE io_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!io_ev) return false;
    while (n > 0) {
        if (cancel_ev && WaitForSingleObject(cancel_ev, 0) == WAIT_OBJECT_0) {
            if (out_cancelled) *out_cancelled = true;
            CloseHandle(io_ev);
            return false;
        }
        DWORD chunk = (DWORD)(n > 1048576 ? 1048576 : n);
        DWORD rd = 0;
        OVERLAPPED ov = {};
        ov.hEvent = io_ev;
        ResetEvent(io_ev);
        BOOL ok = ReadFile(h, p, chunk, &rd, &ov);
        if (!ok) {
            if (GetLastError() != ERROR_IO_PENDING) { CloseHandle(io_ev); return false; }
            if (cancel_ev) {
                HANDLE waits[2] = { io_ev, cancel_ev };
                DWORD w = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
                if (w != WAIT_OBJECT_0) {
                    CancelIoEx(h, &ov);
                    DWORD dummy = 0;
                    GetOverlappedResult(h, &ov, &dummy, TRUE);
                    if (out_cancelled) *out_cancelled = true;
                    CloseHandle(io_ev);
                    return false;
                }
            }
            if (!GetOverlappedResult(h, &ov, &rd, TRUE)) { CloseHandle(io_ev); return false; }
        }
        if (rd == 0) { CloseHandle(io_ev); return false; }
        p += rd; n -= rd;
    }
    CloseHandle(io_ev);
    return true;
}

// Keep synchronous helpers for legacy callers (e.g. hpcm_cli.cpp ping/stop)
inline bool write_exact(HANDLE h, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    while (n > 0) {
        DWORD chunk = (DWORD)(n > 1048576 ? 1048576 : n);
        DWORD wr = 0;
        if (!WriteFile(h, p, chunk, &wr, nullptr) || wr == 0) return false;
        p += wr; n -= wr;
    }
    return true;
}

inline bool read_exact(HANDLE h, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    while (n > 0) {
        DWORD chunk = (DWORD)(n > 1048576 ? 1048576 : n);
        DWORD rd = 0;
        if (!ReadFile(h, p, chunk, &rd, nullptr) || rd == 0) return false;
        p += rd; n -= rd;
    }
    return true;
}

// Read zero or more IpcProgressPacket frames until the final IpcRespHeader arrives (instant cancel via cancel_ev!)
inline bool read_response_with_progress(HANDLE hPipe, IpcRespHeader& resp, const ClientProgressFn& cb,
                                        HANDLE cancel_ev = nullptr, bool* out_cancelled = nullptr) {
    while (true) {
        uint32_t magic = 0;
        if (!read_exact_ov(hPipe, &magic, sizeof(magic), cancel_ev, out_cancelled)) return false;
        if (magic == IPC_PROG_MAGIC) {
            IpcProgressPacket pkt = {};
            pkt.magic = magic;
            if (!read_exact_ov(hPipe, reinterpret_cast<uint8_t*>(&pkt) + sizeof(magic),
                               sizeof(pkt) - sizeof(magic), cancel_ev, out_cancelled)) {
                return false;
            }
            pkt.stage[sizeof(pkt.stage) - 1] = '\0';
            if (cb && !cb(pkt.pct, pkt.cap_pct, pkt.stage)) {
                if (out_cancelled) *out_cancelled = true;
                return false;
            }
            continue;
        }
        if (magic != IPC_MAGIC) return false;
        resp = {};
        resp.magic = magic;
        return read_exact_ov(hPipe, reinterpret_cast<uint8_t*>(&resp) + sizeof(magic),
                             sizeof(resp) - sizeof(magic), cancel_ev, out_cancelled);
    }
}

// Create least-privilege SECURITY_ATTRIBUTES allowing ONLY the current user + AppContainer
// (Windows 11 Photos sandbox) Read/Write access — never GENERIC_ALL to all Authenticated Users.
struct AppContainerSecurity {
    PSECURITY_DESCRIPTOR sd = nullptr;
    SECURITY_ATTRIBUTES sa = {};
    bool valid = false;

    AppContainerSecurity() {
        std::wstring sddl = L"D:(A;;GRGW;;;OW)(A;;GRGW;;;AC)";
        HANDLE hTok = nullptr;
        if (OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &hTok)) {
            DWORD len = 0;
            GetTokenInformation(hTok, TokenUser, nullptr, 0, &len);
            if (len > 0) {
                std::vector<uint8_t> buf(len);
                if (GetTokenInformation(hTok, TokenUser, buf.data(), len, &len)) {
                    auto* tu = reinterpret_cast<const TOKEN_USER*>(buf.data());
                    LPWSTR sid_str = nullptr;
                    if (ConvertSidToStringSidW(tu->User.Sid, &sid_str) && sid_str) {
                        sddl = L"D:(A;;GRGW;;;" + std::wstring(sid_str) + L")(A;;GRGW;;;AC)";
                        LocalFree(sid_str);
                    }
                }
            }
            CloseHandle(hTok);
        }
        if (ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &sd, nullptr)) {
            sa.nLength = sizeof(sa);
            sa.lpSecurityDescriptor = sd;
            sa.bInheritHandle = FALSE;
            valid = true;
        }
    }
    ~AppContainerSecurity() {
        if (sd) LocalFree(sd);
    }
    SECURITY_ATTRIBUTES* ptr() { return valid ? &sa : nullptr; }
};

// Open the warm service pipe (overlapped for instant cancel!), waiting briefly if another client just finished
inline HANDLE open_pipe_retry(DWORD wait_ms = 500, HANDLE cancel_ev = nullptr) {
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (cancel_ev && WaitForSingleObject(cancel_ev, 0) == WAIT_OBJECT_0) return INVALID_HANDLE_VALUE;
        HANDLE h = CreateFileW(PIPE_NAME, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
        if (h != INVALID_HANDLE_VALUE) return h;
        if (GetLastError() != ERROR_PIPE_BUSY) return INVALID_HANDLE_VALUE;
        if (!WaitNamedPipeW(PIPE_NAME, wait_ms)) return INVALID_HANDLE_VALUE;
    }
    return INVALID_HANDLE_VALUE;
}

// Client helper: try decoding via warm background service (returns false if service unavailable -> fallback in-proc)
inline bool client_decode_via_service(
    const uint8_t* hpcm_data, size_t hpcm_size, bool output_bgra,
    std::vector<uint8_t>& out_pixels, uint32_t& out_w, uint32_t& out_h,
    double* out_ms = nullptr, bool* out_gpu = nullptr,
    const ClientProgressFn& progress_cb = nullptr, bool* out_cancelled = nullptr,
    HANDLE cancel_ev = nullptr)
{
    if (out_cancelled) *out_cancelled = false;
    if (hpcm_size == 0 || hpcm_size > IPC_MAX_PAYLOAD) return false;
    HANDLE hPipe = open_pipe_retry(500, cancel_ev);
    if (hPipe == INVALID_HANDLE_VALUE) {
        if (cancel_ev && WaitForSingleObject(cancel_ev, 0) == WAIT_OBJECT_0 && out_cancelled) *out_cancelled = true;
        return false;
    }

    IpcReqHeader req = {};
    req.magic = IPC_MAGIC;
    req.cmd = CMD_DECODE;
    req.flags = (output_bgra ? 1u : 0u) | (progress_cb ? IPC_FLAG_STREAM_PROGRESS : 0u);
    req.payload_len = (uint32_t)hpcm_size;

    if (!write_exact_ov(hPipe, &req, sizeof(req), cancel_ev, out_cancelled) ||
        !write_exact_ov(hPipe, hpcm_data, hpcm_size, cancel_ev, out_cancelled)) {
        CloseHandle(hPipe);
        return false;
    }

    IpcRespHeader resp = {};
    if (!read_response_with_progress(hPipe, resp, progress_cb, cancel_ev, out_cancelled) || resp.status != 0) {
        if (resp.status == -99 && out_cancelled) *out_cancelled = true;
        CloseHandle(hPipe);
        return false;
    }

    bool ok = false;
    if (resp.shm_bytes > 0 && resp.shm_name[0] != '\0') {
        wchar_t wname[64] = {};
        MultiByteToWideChar(CP_UTF8, 0, resp.shm_name, -1, wname, 64);
        HANDLE hMap = OpenFileMappingW(FILE_MAP_READ, FALSE, wname);
        if (hMap) {
            void* p = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, resp.shm_bytes);
            if (p) {
                out_pixels.resize(resp.shm_bytes);
                std::memcpy(out_pixels.data(), p, resp.shm_bytes);
                UnmapViewOfFile(p);
                ok = true;
            }
            CloseHandle(hMap);
        }
        uint8_t ack = 1;
        write_exact_ov(hPipe, &ack, 1);
    } else if (resp.payload_len > 0) {
        out_pixels.resize(resp.payload_len);
        ok = read_exact_ov(hPipe, out_pixels.data(), resp.payload_len, cancel_ev, out_cancelled);
    }

    CloseHandle(hPipe);
    if (ok) {
        out_w = resp.width;
        out_h = resp.height;
        if (out_ms) *out_ms = resp.elapsed_ms;
        if (out_gpu) *out_gpu = (resp.used_gpu != 0);
    }
    return ok;
}

// Client helper: try encoding RGB8 via warm background service (returns false if service unavailable -> fallback in-proc)
inline bool client_encode_via_service(
    const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t thumb_max_dim,
    std::vector<uint8_t>& out_hpcm,
    double* out_ms = nullptr, bool* out_gpu = nullptr,
    const ClientProgressFn& progress_cb = nullptr, bool* out_cancelled = nullptr,
    HANDLE cancel_ev = nullptr)
{
    if (out_cancelled) *out_cancelled = false;
    size_t rgb_bytes = (size_t)w * h * 3;
    if (!rgb || w == 0 || h == 0 || rgb_bytes > IPC_MAX_PAYLOAD) return false;

    HANDLE hPipe = open_pipe_retry(500, cancel_ev);
    if (hPipe == INVALID_HANDLE_VALUE) {
        if (cancel_ev && WaitForSingleObject(cancel_ev, 0) == WAIT_OBJECT_0 && out_cancelled) *out_cancelled = true;
        return false;
    }

    IpcReqHeader req = {};
    req.magic = IPC_MAGIC;
    req.cmd = CMD_ENCODE;
    req.flags = (thumb_max_dim & 0xFFFFu) | (progress_cb ? IPC_FLAG_STREAM_PROGRESS : 0u);
    req.payload_len = (uint32_t)rgb_bytes;
    req.width = w;
    req.height = h;

    if (!write_exact_ov(hPipe, &req, sizeof(req), cancel_ev, out_cancelled) ||
        !write_exact_ov(hPipe, rgb, rgb_bytes, cancel_ev, out_cancelled)) {
        CloseHandle(hPipe);
        return false;
    }

    IpcRespHeader resp = {};
    if (!read_response_with_progress(hPipe, resp, progress_cb, cancel_ev, out_cancelled) || resp.status != 0 || resp.payload_len == 0) {
        if (resp.status == -99 && out_cancelled) *out_cancelled = true;
        CloseHandle(hPipe);
        return false;
    }

    out_hpcm.resize(resp.payload_len);
    bool ok = read_exact_ov(hPipe, out_hpcm.data(), resp.payload_len, cancel_ev, out_cancelled);
    CloseHandle(hPipe);
    if (ok) {
        if (out_ms) *out_ms = resp.elapsed_ms;
        if (out_gpu) *out_gpu = (resp.used_gpu != 0);
    }
    return ok;
}

} // namespace hpcm_ipc

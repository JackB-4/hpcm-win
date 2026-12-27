#pragma once
// Local Named Pipe + Shared Memory IPC protocol between hpcm_wic.dll / hpcm.exe and hpcm_svc.exe.
// Keeps quantized model weights warm in GPU VRAM / RAM for instant (<100ms) photo browsing!

#define NOMINMAX
#include <windows.h>
#include <sddl.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace hpcm_ipc {

static constexpr const wchar_t* PIPE_NAME = L"\\\\.\\pipe\\HPCMCodecSvc_v2";
static constexpr uint32_t IPC_MAGIC = 0x48504332u; // "HPC2"

enum IpcCommand : uint32_t {
    CMD_PING   = 1,
    CMD_DECODE = 2, // payload: .hpcm bytes -> response: shared-memory section name + w, h, stats
    CMD_ENCODE = 3, // payload: Header + RGB bytes -> response: .hpcm bytes
    CMD_STOP   = 4,
};

#pragma pack(push, 1)
struct IpcReqHeader {
    uint32_t magic;
    uint32_t cmd;
    uint32_t flags;       // DECODE: bit0 = output_bgra; ENCODE: thumb_max_dim
    uint32_t payload_len;
    uint64_t model_hash;  // 0 = default model
    uint32_t width;       // used by ENCODE
    uint32_t height;      // used by ENCODE
};

struct IpcRespHeader {
    uint32_t magic;
    int32_t  status;      // 0 = ok, non-zero = error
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

// Create SECURITY_ATTRIBUTES allowing current user + AppContainer (Windows 11 Photos sandbox) access
struct AppContainerSecurity {
    PSECURITY_DESCRIPTOR sd = nullptr;
    SECURITY_ATTRIBUTES sa = {};
    bool valid = false;

    AppContainerSecurity() {
        // Grant full pipe/shm access to Authenticated Users (AU) and ALL APPLICATION PACKAGES (AC / Windows 11 Photos sandbox)
        const wchar_t* sddl = L"D:(A;;GA;;;AU)(A;;GA;;;AC)";
        if (ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, &sd, nullptr)) {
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

// Client helper: try decoding via warm background service (returns false if service unavailable -> fallback in-proc)
inline bool client_decode_via_service(
    const uint8_t* hpcm_data, size_t hpcm_size, bool output_bgra,
    std::vector<uint8_t>& out_pixels, uint32_t& out_w, uint32_t& out_h,
    double* out_ms = nullptr, bool* out_gpu = nullptr)
{
    HANDLE hPipe = CreateFileW(PIPE_NAME, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (hPipe == INVALID_HANDLE_VALUE) return false;

    IpcReqHeader req = {};
    req.magic = IPC_MAGIC;
    req.cmd = CMD_DECODE;
    req.flags = output_bgra ? 1u : 0u;
    req.payload_len = (uint32_t)hpcm_size;

    if (!write_exact(hPipe, &req, sizeof(req)) || !write_exact(hPipe, hpcm_data, hpcm_size)) {
        CloseHandle(hPipe);
        return false;
    }

    IpcRespHeader resp = {};
    if (!read_exact(hPipe, &resp, sizeof(resp)) || resp.magic != IPC_MAGIC || resp.status != 0) {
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
        // Send 1-byte ACK so server can release shared memory section cleanly
        uint8_t ack = 1;
        write_exact(hPipe, &ack, 1);
    } else if (resp.payload_len > 0) {
        out_pixels.resize(resp.payload_len);
        ok = read_exact(hPipe, out_pixels.data(), resp.payload_len);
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

// Client helper: try encoding RGB8 via warm background service (returns false if unavailable -> fallback in-proc)
inline bool client_encode_via_service(
    const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t thumb_max_dim,
    std::vector<uint8_t>& out_hpcm,
    double* out_ms = nullptr, bool* out_gpu = nullptr)
{
    size_t rgb_bytes = (size_t)w * h * 3;
    if (!rgb || w == 0 || h == 0 || rgb_bytes > 128u * 1024 * 1024) return false;

    HANDLE hPipe = CreateFileW(PIPE_NAME, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (hPipe == INVALID_HANDLE_VALUE) return false;

    IpcReqHeader req = {};
    req.magic = IPC_MAGIC;
    req.cmd = CMD_ENCODE;
    req.flags = thumb_max_dim;
    req.payload_len = (uint32_t)rgb_bytes;
    req.width = w;
    req.height = h;

    if (!write_exact(hPipe, &req, sizeof(req)) || !write_exact(hPipe, rgb, rgb_bytes)) {
        CloseHandle(hPipe);
        return false;
    }

    IpcRespHeader resp = {};
    if (!read_exact(hPipe, &resp, sizeof(resp)) || resp.magic != IPC_MAGIC || resp.status != 0 || resp.payload_len == 0) {
        CloseHandle(hPipe);
        return false;
    }

    out_hpcm.resize(resp.payload_len);
    bool ok = read_exact(hPipe, out_hpcm.data(), resp.payload_len);
    CloseHandle(hPipe);
    if (ok) {
        if (out_ms) *out_ms = resp.elapsed_ms;
        if (out_gpu) *out_gpu = (resp.used_gpu != 0);
    }
    return ok;
}

} // namespace hpcm_ipc

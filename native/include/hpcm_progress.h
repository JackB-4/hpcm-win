#pragma once
// Native Windows 11 Fluent Progress Dialog for HPCM Win.
// Features:
//  - Zero external dependencies (pure Win32 double-buffered GDI + DWM dark/light mode + ITaskbarList3)
//  - Crisp Per-Monitor V2 DPI scaling, Windows 11 rounded corners & embedded Fluent photo icon
//  - FLOP-weighted 0..1000 permille progress with honest, self-calibrating ETA (never fooled by fake easing!)
//  - Per-device MP/s speed memory (HKCU\Software\HPCM) blended seamlessly into live measured stage velocity
//  - Instant Cancel on [Cancel], [X], or Esc via Win32 cancel_event() -> immediately breaks overlapped IPC & GPU slices

#define NOMINMAX
#include <windows.h>
#include <windowsx.h>
#include <shobjidl.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

namespace hpcm {

class ScopedWindowsProgress {
public:
    ScopedWindowsProgress(std::wstring title, std::wstring line1, std::wstring line2,
                          DWORD delay_ms = 120, bool allow_cancel = true, bool is_encode = true)
        : title_(std::move(title)),
          line1_(std::move(line1)),
          line2_(std::move(line2)),
          delay_ms_(delay_ms),
          allow_cancel_(allow_cancel),
          is_encode_(is_encode)
    {
        t_created_ = now_sec();
        done_ev_   = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        cancel_ev_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (done_ev_) {
            th_ = std::thread([this]() { run(); });
        }
    }

    ~ScopedWindowsProgress() {
        close();
        if (cancel_ev_) {
            CloseHandle(cancel_ev_);
            cancel_ev_ = nullptr;
        }
    }

    ScopedWindowsProgress(const ScopedWindowsProgress&) = delete;
    ScopedWindowsProgress& operator=(const ScopedWindowsProgress&) = delete;

    // Signaled immediately (<1ms) when user clicks Cancel, X, or presses Esc.
    HANDLE cancel_event() const { return cancel_ev_; }

    bool is_cancelled() const {
        return cancelled_.load(std::memory_order_relaxed);
    }

    void set_image_info(uint32_t w, uint32_t h, bool is_encode) {
        std::lock_guard<std::mutex> lk(mtx_);
        img_w_ = w;
        img_h_ = h;
        is_encode_ = is_encode;
        if (w > 0 && h > 0) {
            uint64_t hp = ((uint64_t)h + 255ull) / 256ull * 256ull;
            uint64_t wp = ((uint64_t)w + 255ull) / 256ull * 256ull;
            padded_mpx_ = (double)(hp * wp) / 1e6;
            raw_mpx_    = (double)((uint64_t)w * h) / 1e6;
            refresh_prior_locked();
        }
        dirty_ = true;
    }

    void set_device_utf8(const char* dev_utf8) {
        if (!dev_utf8 || !*dev_utf8) return;
        std::wstring w = utf8_to_wide_local(dev_utf8);
        std::lock_guard<std::mutex> lk(mtx_);
        if (device_w_ != w) {
            device_w_ = std::move(w);
            device_u8_ = dev_utf8;
            refresh_prior_locked();
            dirty_ = true;
        }
    }

    void set_line1(const std::wstring& line1) {
        std::lock_guard<std::mutex> lk(mtx_);
        line1_ = line1;
        dirty_ = true;
    }

    // Begin a new item inside a batch (e.g. RenameWatcher processing 1 of 5 files)
    void begin_batch_item(const std::wstring& title, const std::wstring& line1,
                          uint32_t w, uint32_t h, bool is_encode, int idx, int total) {
        std::lock_guard<std::mutex> lk(mtx_);
        title_ = title;
        line1_ = line1;
        batch_idx_ = idx;
        batch_total_ = std::max(1, total);
        sub_base_ = (batch_total_ > 1) ? ((idx * 1000) / batch_total_) : 0;
        sub_span_ = (batch_total_ > 1) ? std::max(1, 1000 / batch_total_) : 1000;
        // Reset per-item compute estimator while keeping overall dialog alive!
        compute_started_ = false;
        item_real_m_ = 0.0;
        item_cap_m_  = 0.0;
        item_disp_m_ = 0.0;
        item_last_real_m_ = 0.0;
        ewma_rate_ = 0.0;
        live_rate_ = 0.0;
        t_compute_start_ = 0.0;
        t_last_real_ = 0.0;
        is_encode_ = is_encode;
        img_w_ = w;
        img_h_ = h;
        if (w > 0 && h > 0) {
            uint64_t hp = ((uint64_t)h + 255ull) / 256ull * 256ull;
            uint64_t wp = ((uint64_t)w + 255ull) / 256ull * 256ull;
            padded_mpx_ = (double)(hp * wp) / 1e6;
            raw_mpx_    = (double)((uint64_t)w * h) / 1e6;
            refresh_prior_locked();
        } else {
            padded_mpx_ = 0.0;
            raw_mpx_ = 0.0;
        }
        line2_ = L"Preparing...";
        dirty_ = true;
    }

    // permille in [0, 1000]; 0 = setup phase (no ETA yet), 1..1000 = FLOP-weighted compute progress.
    // permille == -1 && cap_permille == -1 = lightweight cancel poll only.
    void update(int32_t permille, int32_t cap_permille, const std::wstring& stage) {
        if (permille < 0 && cap_permille < 0) return;
        double now = now_sec();
        std::lock_guard<std::mutex> lk(mtx_);
        if (cancelled_.load(std::memory_order_relaxed)) return;

        if (!stage.empty()) {
            line2_ = stage;
            dirty_ = true;
        }

        int32_t p = std::clamp(permille, 0, 1000);
        int32_t c = std::clamp(cap_permille, p, 1000);

        if (p == 0) {
            // Pre-compute setup stage (disk read / model load)
            if (!compute_started_) {
                item_cap_m_ = (double)c;
                dirty_ = true;
            }
            return;
        }

        if (!compute_started_) {
            compute_started_ = true;
            t_compute_start_ = now;
            t_last_real_ = now;
            item_last_real_m_ = (double)p;
            item_real_m_ = (double)p;
            item_cap_m_ = (double)c;
            if (item_disp_m_ < item_real_m_) item_disp_m_ = item_real_m_;
            dirty_ = true;
            return;
        }

        double new_m = (double)p;
        if (new_m > item_real_m_) {
            double dm = new_m - item_last_real_m_;
            double dt_seg = now - t_last_real_;
            double dt_tot = now - t_compute_start_;

            if (dt_tot >= 0.015 && new_m >= 25.0) {
                double overall_r = new_m / dt_tot;
                if (dm >= 10.0 && dt_seg >= 0.008) {
                    double seg_r = dm / dt_seg;
                    // Clamp extreme outliers (e.g., cached 5ms transition) before blending into EWMA
                    seg_r = std::clamp(seg_r, overall_r * 0.25, overall_r * 3.0);
                    ewma_rate_ = (ewma_rate_ <= 0.0) ? overall_r : (0.60 * ewma_rate_ + 0.40 * seg_r);
                } else if (ewma_rate_ <= 0.0) {
                    ewma_rate_ = overall_r;
                }
                live_rate_ = 0.65 * overall_r + 0.35 * ewma_rate_;
            }

            item_real_m_ = new_m;
            item_last_real_m_ = new_m;
            t_last_real_ = now;
            if (item_disp_m_ < item_real_m_) item_disp_m_ = item_real_m_;
            dirty_ = true;
        }
        if ((double)c > item_cap_m_) item_cap_m_ = (double)c;
        if (item_cap_m_ < item_real_m_) item_cap_m_ = item_real_m_;
    }

    void update_utf8(int32_t permille, int32_t cap_permille, const char* stage_utf8) {
        if (permille < 0 && cap_permille < 0) return;
        if (stage_utf8 && stage_utf8[0] == '@') {
            if (std::strncmp(stage_utf8, "@DEV:", 5) == 0) {
                set_device_utf8(stage_utf8 + 5);
                return;
            }
            if (std::strncmp(stage_utf8, "@DIM:", 5) == 0) {
                unsigned w = 0, h = 0;
                if (std::sscanf(stage_utf8 + 5, "%ux%u", &w, &h) == 2 && w > 0 && h > 0) {
                    bool enc = false;
                    { std::lock_guard<std::mutex> lk(mtx_); enc = is_encode_; }
                    set_image_info(w, h, enc);
                }
                return;
            }
            if (std::strncmp(stage_utf8, "@RESET:", 7) == 0) {
                std::lock_guard<std::mutex> lk(mtx_);
                compute_started_ = false;
                item_real_m_ = 0.0;
                item_last_real_m_ = 0.0;
                item_cap_m_ = 0.0;
                item_disp_m_ = 0.0;
                ewma_rate_ = 0.0;
                live_rate_ = 0.0;
                t_compute_start_ = 0.0;
                t_last_real_ = 0.0;
                if (stage_utf8[7] != '\0') line2_ = utf8_to_wide_local(stage_utf8 + 7);
                dirty_ = true;
                return;
            }
        }
        update(permille, cap_permille, utf8_to_wide_local(stage_utf8));
    }

    // Adapter matching HpcmProgressFn signature (returns 0 to continue, 1 to cancel)
    static int32_t capi_callback(int32_t permille, int32_t cap_permille, const char* stage, void* user_data) {
        auto* self = static_cast<ScopedWindowsProgress*>(user_data);
        if (!self) return 0;
        if (self->is_cancelled()) return 1;
        if (permille >= 0 || (stage && stage[0] == '@')) {
            self->update_utf8(permille, cap_permille, stage);
        }
        return self->is_cancelled() ? 1 : 0;
    }

    // Record achieved MP/s calibration for future ultra-accurate ETAs, then snap to 100% and close.
    void finish_item_calibration() {
        double now = now_sec();
        std::lock_guard<std::mutex> lk(mtx_);
        if (!cancelled_.load(std::memory_order_relaxed) && compute_started_ && padded_mpx_ >= 0.25 && !device_u8_.empty()) {
            double sec = now - t_compute_start_;
            if (sec >= 0.04 && sec <= 3600.0) {
                double mpx_s = padded_mpx_ / sec;
                save_device_speed(device_u8_, is_encode_, mpx_s);
            }
        }
    }

    void finish() {
        finish_item_calibration();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            item_real_m_ = 1000.0;
            item_cap_m_  = 1000.0;
            item_disp_m_ = 1000.0;
            dirty_ = true;
        }
        close();
    }

    void close() {
        if (closed_.exchange(true)) return;
        if (done_ev_) SetEvent(done_ev_);
        if (th_.joinable()) th_.join();
        if (done_ev_) {
            CloseHandle(done_ev_);
            done_ev_ = nullptr;
        }
    }

private:
    static constexpr UINT WM_APP_CLOSE = WM_APP + 77;
    static constexpr int  WND_BASE_W   = 492;
    static constexpr int  WND_BASE_H   = 186;

    static double now_sec() {
        using clk = std::chrono::steady_clock;
        return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
    }

    static std::wstring utf8_to_wide_local(const char* s) {
        if (!s || !*s) return L"";
        int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
        if (n <= 1) return L"";
        std::wstring w((size_t)(n - 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
        return w;
    }

    static uint32_t fnv1a_32(const std::string& s) {
        uint32_t h = 2166136261u;
        for (unsigned char c : s) { h ^= c; h *= 16777619u; }
        return h;
    }

    static std::wstring perf_reg_name(const std::string& dev, bool is_enc) {
        wchar_t buf[64];
        swprintf_s(buf, L"Perf_%s_%08x", is_enc ? L"Enc" : L"Dec", fnv1a_32(dev));
        return buf;
    }

    static double load_device_speed(const std::string& dev, bool is_enc) {
        if (dev.empty()) return 0.0;
        DWORD val = 0, sz = sizeof(val);
        std::wstring name = perf_reg_name(dev, is_enc);
        if (RegGetValueW(HKEY_CURRENT_USER, L"Software\\HPCM", name.c_str(),
                         RRF_RT_REG_DWORD, nullptr, &val, &sz) == ERROR_SUCCESS && val >= 5 && val <= 10000000) {
            return (double)val / 1000.0; // stored as milli-MP/s
        }
        return 0.0;
    }

    static void save_device_speed(const std::string& dev, bool is_enc, double mpx_s) {
        if (dev.empty() || !(mpx_s > 0.005 && mpx_s < 10000.0)) return;
        double prev = load_device_speed(dev, is_enc);
        double blended = (prev > 0.0) ? (0.50 * prev + 0.50 * mpx_s) : mpx_s;
        DWORD val = (DWORD)std::clamp((int64_t)std::llround(blended * 1000.0), 5LL, 10000000LL);
        HKEY hk = nullptr;
        if (RegCreateKeyExW(HKEY_CURRENT_USER, L"Software\\HPCM", 0, nullptr, 0, KEY_WRITE, nullptr, &hk, nullptr) == ERROR_SUCCESS) {
            std::wstring name = perf_reg_name(dev, is_enc);
            RegSetValueExW(hk, name.c_str(), 0, REG_DWORD, reinterpret_cast<const BYTE*>(&val), sizeof(val));
            RegCloseKey(hk);
        }
    }

    static bool is_windows_dark_mode() {
        DWORD val = 1, sz = sizeof(val);
        if (RegGetValueW(HKEY_CURRENT_USER,
                         L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                         L"AppsUseLightTheme", RRF_RT_REG_DWORD, nullptr, &val, &sz) == ERROR_SUCCESS) {
            return val == 0;
        }
        return false;
    }

    static std::wstring format_duration_eta(double sec) {
        if (sec < 0.8) return L"Less than a second remaining";
        int s = (int)std::ceil(sec);
        if (s < 60) {
            wchar_t buf[64];
            swprintf_s(buf, s == 1 ? L"About 1 second remaining" : L"About %d seconds remaining", s);
            return buf;
        }
        int m = s / 60;
        int rem = s % 60;
        if (m < 60) {
            wchar_t buf[64];
            if (rem == 0) swprintf_s(buf, m == 1 ? L"About 1 minute remaining" : L"About %d minutes remaining", m);
            else          swprintf_s(buf, L"About %d min %d sec remaining", m, rem);
            return buf;
        }
        int hr = m / 60;
        m %= 60;
        wchar_t buf[64];
        swprintf_s(buf, L"About %d hr %d min remaining", hr, m);
        return buf;
    }

    static std::wstring format_elapsed(double sec) {
        if (sec < 60.0) {
            wchar_t buf[32];
            swprintf_s(buf, L"%.1fs elapsed", sec);
            return buf;
        }
        int total = (int)sec;
        wchar_t buf[32];
        swprintf_s(buf, L"%dm %02ds elapsed", total / 60, total % 60);
        return buf;
    }

    void refresh_prior_locked() {
        prior_rate_ = 0.0;
        if (padded_mpx_ > 0.0 && !device_u8_.empty()) {
            double mpx_s = load_device_speed(device_u8_, is_encode_);
            if (mpx_s > 0.005) {
                double est_total_s = padded_mpx_ / mpx_s;
                if (est_total_s > 0.01) {
                    prior_rate_ = 1000.0 / est_total_s; // permille / sec
                }
            }
        }
    }

    void trigger_cancel() {
        if (!allow_cancel_) return;
        if (!cancelled_.exchange(true)) {
            if (cancel_ev_) SetEvent(cancel_ev_);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                line2_ = L"Canceling...";
                dirty_ = true;
            }
            if (taskbar_ && hwnd_) {
                taskbar_->SetProgressState(hwnd_, TBPF_PAUSED);
            }
            if (hwnd_) InvalidateRect(hwnd_, nullptr, FALSE);
        }
    }

    struct Snapshot {
        std::wstring title;
        std::wstring line1;
        std::wstring subtitle;
        std::wstring stage;
        std::wstring eta_line;
        double       bar_frac = 0.0;      // 0..1
        bool         indeterminate = true;
        bool         cancelled = false;
        int          pct_int = 0;
    };

    Snapshot compute_snapshot(double now) {
        Snapshot snap;
        std::lock_guard<std::mutex> lk(mtx_);
        snap.title = title_;
        snap.line1 = line1_;
        snap.stage = line2_;
        snap.cancelled = cancelled_.load(std::memory_order_relaxed);

        // Build clean subtitle: "6000 x 4000 (24.0 MP)  |  NVIDIA GeForce RTX 3070 (CUDA)"
        if (img_w_ > 0 && img_h_ > 0) {
            wchar_t dbuf[96];
            swprintf_s(dbuf, L"%u \u00D7 %u (%.1f MP)", img_w_, img_h_, raw_mpx_);
            snap.subtitle = dbuf;
            if (!device_w_.empty()) {
                snap.subtitle += L"  \u00B7  " + device_w_;
            }
        } else if (!device_w_.empty()) {
            snap.subtitle = device_w_;
        }

        double total_elapsed = std::max(0.0, now - t_created_);
        if (snap.cancelled) {
            snap.indeterminate = false;
            double global_m = (double)sub_base_ + (item_disp_m_ * (double)sub_span_) / 1000.0;
            snap.bar_frac = std::clamp(global_m / 1000.0, 0.0, 1.0);
            snap.pct_int  = std::clamp((int)std::floor(snap.bar_frac * 100.0 + 0.5), 0, 100);
            snap.eta_line = L"Stopping current operation...  \u00B7  " + format_elapsed(total_elapsed);
            return snap;
        }

        if (!compute_started_) {
            snap.indeterminate = (batch_total_ <= 1 && sub_base_ == 0);
            snap.bar_frac = (double)sub_base_ / 1000.0;
            snap.pct_int  = (int)(sub_base_ / 10);
            snap.eta_line = L"Estimating time remaining...  \u00B7  " + format_elapsed(total_elapsed);
            return snap;
        }

        // Compute effective work rate (permille/sec) from REAL milestones + optional device prior
        double rate = 0.0;
        if (live_rate_ > 0.0 && prior_rate_ > 0.0) {
            double w_live = std::clamp(item_real_m_ / 220.0, 0.0, 1.0);
            rate = (1.0 - w_live) * prior_rate_ + w_live * live_rate_;
        } else if (live_rate_ > 0.0) {
            rate = live_rate_;
        } else if (prior_rate_ > 0.0) {
            rate = prior_rate_;
        }

        double dt_since_real = std::max(0.0, now - t_last_real_);
        double dt_compute    = std::max(0.001, now - t_compute_start_);

        // Honest anti-runaway guard: if current stage takes longer than predicted, slow rate smoothly!
        double gap = std::max(0.0, item_cap_m_ - item_last_real_m_);
        if (rate > 0.0 && gap > 0.0) {
            double expected_seg_t = gap / rate;
            if (dt_since_real > expected_seg_t * 0.85) {
                // Blend downward toward actual elapsed time so ETA never sticks at "1 second remaining"!
                double conservative_m = item_last_real_m_ + gap * 0.85;
                double conservative_r = std::max(0.5, conservative_m / dt_compute);
                rate = std::min(rate, conservative_r);
            }
        }

        // Advance display position smoothly at TRUE physical rate (never exceeding cap_m_)
        if (rate > 0.0) {
            double target_m = item_real_m_;
            if (gap > 1.0) {
                double linear_adv = rate * dt_since_real;
                if (linear_adv <= gap * 0.82) {
                    target_m = item_last_real_m_ + linear_adv;
                } else {
                    // Gentle asymptotic cushion in final 18% of stage gap until next real milestone confirms
                    double excess = linear_adv - gap * 0.82;
                    double tail = (gap * 0.16) * (1.0 - std::exp(-excess / std::max(1.0, gap * 0.25)));
                    target_m = item_last_real_m_ + gap * 0.82 + tail;
                }
            }
            if (target_m > item_disp_m_) {
                item_disp_m_ = std::min(item_cap_m_, target_m);
            }
        } else {
            // Very first run on an uncalibrated device during stage 1: stay strictly honest (gentle micro-crawl <= 25% of stage 1)
            double max_uncal = item_last_real_m_ + gap * 0.25;
            double crawl = item_last_real_m_ + (gap * 0.25) * (1.0 - std::exp(-dt_since_real / 6.0));
            if (crawl > item_disp_m_) item_disp_m_ = std::min(max_uncal, crawl);
        }

        double global_m = (double)sub_base_ + (item_disp_m_ * (double)sub_span_) / 1000.0;
        snap.indeterminate = false;
        snap.bar_frac = std::clamp(global_m / 1000.0, 0.0, 1.0);
        snap.pct_int  = std::clamp((int)std::floor(snap.bar_frac * 100.0 + 0.5), 0, 100);

        if (rate > 0.0) {
            double rem_item_sec = std::max(0.0, 1000.0 - item_disp_m_) / rate;
            // For multi-file batches, include remaining queued files at the same per-file rate
            double rem_batch_sec = rem_item_sec;
            if (batch_total_ > 1 && batch_idx_ + 1 < batch_total_) {
                double per_item_sec = 1000.0 / rate;
                rem_batch_sec += per_item_sec * (double)(batch_total_ - batch_idx_ - 1);
            }
            snap.eta_line = format_duration_eta(rem_batch_sec) + L"  \u00B7  " + format_elapsed(total_elapsed);
            if (padded_mpx_ > 0.0 && item_real_m_ >= 50.0) {
                double mpx_s = (padded_mpx_ * (item_real_m_ / 1000.0)) / dt_compute;
                wchar_t sbuf[32];
                swprintf_s(sbuf, L"  \u00B7  %.1f MP/s", mpx_s);
                snap.eta_line += sbuf;
            }
        } else {
            snap.eta_line = L"Calculating time remaining...  \u00B7  " + format_elapsed(total_elapsed);
        }
        return snap;
    }

    int S(int v) const { return MulDiv(v, (int)dpi_, 96); }

    void paint(HWND hwnd) {
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);
        RECT rc = {};
        GetClientRect(hwnd, &rc);
        int cw = rc.right - rc.left;
        int ch = rc.bottom - rc.top;
        if (cw <= 0 || ch <= 0) { EndPaint(hwnd, &ps); return; }

        HDC mem = CreateCompatibleDC(hdc);
        HBITMAP bmp = CreateCompatibleBitmap(hdc, cw, ch);
        HGDIOBJ oldBmp = SelectObject(mem, bmp);

        // Windows 11 Fluent palette
        const COLORREF cBg        = dark_ ? RGB(32, 32, 32)    : RGB(249, 249, 249);
        const COLORREF cText      = dark_ ? RGB(243, 243, 243) : RGB(24, 24, 24);
        const COLORREF cMuted     = dark_ ? RGB(166, 166, 166) : RGB(96, 96, 96);
        const COLORREF cTrack     = dark_ ? RGB(58, 58, 58)    : RGB(226, 226, 226);
        const COLORREF cFill      = dark_ ? RGB(76, 194, 255)  : RGB(0, 103, 192);
        const COLORREF cFillDone  = dark_ ? RGB(108, 203, 95)  : RGB(15, 123, 15);
        const COLORREF cCancelBg  = btn_down_ ? (dark_ ? RGB(42, 42, 42) : RGB(235, 235, 235))
                                  : btn_hover_ ? (dark_ ? RGB(62, 62, 62) : RGB(242, 242, 242))
                                  : (dark_ ? RGB(48, 48, 48) : RGB(255, 255, 255));
        const COLORREF cCancelBdr = dark_ ? RGB(74, 74, 74)    : RGB(208, 208, 208);

        HBRUSH hBg = CreateSolidBrush(cBg);
        FillRect(mem, &rc, hBg);
        DeleteObject(hBg);

        SetBkMode(mem, TRANSPARENT);

        int padX = S(20);
        int yTitle = S(16);
        int pctW = S(74);

        // 1. Header Left (File/action) & Header Right (Big bold percentage)
        RECT rLine1 = { padX, yTitle, cw - padX - pctW, yTitle + S(24) };
        SelectObject(mem, f_title_);
        SetTextColor(mem, cText);
        DrawTextW(mem, last_snap_.line1.c_str(), -1, &rLine1, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);

        if (!last_snap_.indeterminate) {
            wchar_t pbuf[16];
            swprintf_s(pbuf, L"%d%%", last_snap_.pct_int);
            RECT rPct = { cw - padX - pctW, yTitle - S(2), cw - padX, yTitle + S(26) };
            SelectObject(mem, f_pct_);
            SetTextColor(mem, last_snap_.cancelled ? cMuted : cText);
            DrawTextW(mem, pbuf, -1, &rPct, DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
        }

        // 2. Subtitle (Dimensions + Hardware Engine)
        RECT rSub = { padX, S(42), cw - padX, S(62) };
        SelectObject(mem, f_small_);
        SetTextColor(mem, cMuted);
        if (!last_snap_.subtitle.empty()) {
            DrawTextW(mem, last_snap_.subtitle.c_str(), -1, &rSub, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
        }

        // 3. Smooth Rounded Fluent Progress Bar
        int barX = padX;
        int barY = S(74);
        int barW = cw - padX * 2;
        int barH = S(10);
        int barR = barH;

        HBRUSH hTrk = CreateSolidBrush(cTrack);
        HPEN hNull = (HPEN)GetStockObject(NULL_PEN);
        SelectObject(mem, hNull);
        SelectObject(mem, hTrk);
        RoundRect(mem, barX, barY, barX + barW + 1, barY + barH + 1, barR, barR);
        DeleteObject(hTrk);

        COLORREF activeFill = last_snap_.cancelled ? cMuted : (last_snap_.pct_int >= 100 ? cFillDone : cFill);
        HBRUSH hFl = CreateSolidBrush(activeFill);
        SelectObject(mem, hFl);
        if (last_snap_.indeterminate) {
            // Smooth sweeping pill during initial load
            double phase = std::fmod(now_sec() * 0.85, 1.0);
            int pillW = std::max(S(60), barW / 3);
            int startX = barX + (int)((barW + pillW) * phase) - pillW;
            int x0 = std::max(barX, startX);
            int x1 = std::min(barX + barW, startX + pillW);
            if (x1 > x0 + 2) {
                RoundRect(mem, x0, barY, x1 + 1, barY + barH + 1, barR, barR);
            }
        } else {
            int fillW = (int)std::llround((double)barW * last_snap_.bar_frac);
            if (fillW > 0) {
                fillW = std::max(fillW, barH);
                fillW = std::min(fillW, barW);
                RoundRect(mem, barX, barY, barX + fillW + 1, barY + barH + 1, barR, barR);
            }
        }
        DeleteObject(hFl);

        // 4. Bottom Row: Stage Label + Accurate ETA/Speed on left, Fluent Cancel Button on right
        int btnW = allow_cancel_ ? S(92) : 0;
        int btnH = S(30);
        int btnX = cw - padX - btnW;
        int btnY = S(100);
        btn_rc_ = { btnX, btnY, btnX + btnW, btnY + btnH };

        int textRight = allow_cancel_ ? (btnX - S(12)) : (cw - padX);

        RECT rStage = { padX, S(96), textRight, S(116) };
        SelectObject(mem, f_body_);
        SetTextColor(mem, cText);
        DrawTextW(mem, last_snap_.stage.c_str(), -1, &rStage, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);

        RECT rEta = { padX, S(118), textRight, S(138) };
        SelectObject(mem, f_small_);
        SetTextColor(mem, cMuted);
        DrawTextW(mem, last_snap_.eta_line.c_str(), -1, &rEta, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);

        if (allow_cancel_) {
            HPEN hBdr = CreatePen(PS_SOLID, 1, cCancelBdr);
            HBRUSH hBtn = CreateSolidBrush(cCancelBg);
            SelectObject(mem, hBdr);
            SelectObject(mem, hBtn);
            RoundRect(mem, btn_rc_.left, btn_rc_.top, btn_rc_.right, btn_rc_.bottom, S(6), S(6));
            DeleteObject(hBtn);
            DeleteObject(hBdr);

            SelectObject(mem, f_body_);
            SetTextColor(mem, last_snap_.cancelled ? cMuted : cText);
            DrawTextW(mem, last_snap_.cancelled ? L"Canceling" : L"Cancel", -1, &btn_rc_, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        }

        BitBlt(hdc, 0, 0, cw, ch, mem, 0, 0, SRCCOPY);
        SelectObject(mem, oldBmp);
        DeleteObject(bmp);
        DeleteDC(mem);
        EndPaint(hwnd, &ps);
    }

    static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        auto* self = reinterpret_cast<ScopedWindowsProgress*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            self = static_cast<ScopedWindowsProgress*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            return TRUE;
        }
        if (!self) return DefWindowProcW(hwnd, msg, wp, lp);

        switch (msg) {
        case WM_ERASEBKGND:
            return 1;
        case WM_PAINT:
            self->paint(hwnd);
            return 0;
        case WM_MOUSEMOVE: {
            if (self->allow_cancel_ && !self->is_cancelled()) {
                POINT pt = { GET_X_LPARAM(lp), GET_Y_LPARAM(lp) };
                bool over = PtInRect(&self->btn_rc_, pt) != FALSE;
                if (over != self->btn_hover_) {
                    self->btn_hover_ = over;
                    InvalidateRect(hwnd, &self->btn_rc_, FALSE);
                    if (over) {
                        TRACKMOUSEEVENT tme = { sizeof(tme), TME_LEAVE, hwnd, 0 };
                        TrackMouseEvent(&tme);
                    }
                }
            }
            return 0;
        }
        case WM_MOUSELEAVE:
            if (self->btn_hover_ || self->btn_down_) {
                self->btn_hover_ = false;
                self->btn_down_ = false;
                InvalidateRect(hwnd, &self->btn_rc_, FALSE);
            }
            return 0;
        case WM_LBUTTONDOWN: {
            if (self->allow_cancel_ && !self->is_cancelled()) {
                POINT pt = { GET_X_LPARAM(lp), GET_Y_LPARAM(lp) };
                if (PtInRect(&self->btn_rc_, pt)) {
                    self->btn_down_ = true;
                    SetCapture(hwnd);
                    InvalidateRect(hwnd, &self->btn_rc_, FALSE);
                }
            }
            return 0;
        }
        case WM_LBUTTONUP: {
            if (self->btn_down_) {
                ReleaseCapture();
                self->btn_down_ = false;
                POINT pt = { GET_X_LPARAM(lp), GET_Y_LPARAM(lp) };
                if (PtInRect(&self->btn_rc_, pt)) {
                    self->trigger_cancel();
                } else {
                    InvalidateRect(hwnd, &self->btn_rc_, FALSE);
                }
            }
            return 0;
        }
        case WM_KEYDOWN:
            if (wp == VK_ESCAPE && self->allow_cancel_) {
                self->trigger_cancel();
                return 0;
            }
            break;
        case WM_CLOSE:
            if (self->allow_cancel_) {
                self->trigger_cancel();
            }
            return 0; // Keep showing "Canceling..." cleanly until worker exits (<200ms) and closes us!
        case WM_APP_CLOSE:
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
        }
        return DefWindowProcW(hwnd, msg, wp, lp);
    }

    void apply_dwm_chrome(HWND hwnd) {
        HMODULE hDwm = LoadLibraryW(L"dwmapi.dll");
        if (!hDwm) return;
        using PfnDwmSet = HRESULT(WINAPI*)(HWND, DWORD, LPCVOID, DWORD);
        auto pSet = reinterpret_cast<PfnDwmSet>(GetProcAddress(hDwm, "DwmSetWindowAttribute"));
        if (pSet) {
            BOOL darkVal = dark_ ? TRUE : FALSE;
            pSet(hwnd, 20 /*DWMWA_USE_IMMERSIVE_DARK_MODE*/, &darkVal, sizeof(darkVal));
            DWORD corner = 2 /*DWMWCP_ROUND*/;
            pSet(hwnd, 33 /*DWMWA_WINDOW_CORNER_PREFERENCE*/, &corner, sizeof(corner));
        }
        FreeLibrary(hDwm);
    }

    void run() {
        if (delay_ms_ > 0) {
            if (WaitForSingleObject(done_ev_, delay_ms_) == WAIT_OBJECT_0) return;
        } else if (WaitForSingleObject(done_ev_, 0) == WAIT_OBJECT_0) {
            return;
        }

        HRESULT hrCom = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        dark_ = is_windows_dark_mode();

        HINSTANCE hInst = GetModuleHandleW(nullptr);
        wchar_t clsName[64];
        swprintf_s(clsName, L"HPCMFluentProg_%lu_%p", GetCurrentProcessId(), this);

        icon_lg_ = (HICON)LoadImageW(hInst, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXICON),   GetSystemMetrics(SM_CYICON),   LR_DEFAULTCOLOR);
        icon_sm_ = (HICON)LoadImageW(hInst, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR);

        WNDCLASSEXW wc = {};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = &wnd_proc;
        wc.hInstance = hInst;
        wc.hIcon = icon_lg_;
        wc.hIconSm = icon_sm_;
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.lpszClassName = clsName;
        RegisterClassExW(&wc);

        // Center on the monitor containing the mouse cursor
        POINT cur = {};
        GetCursorPos(&cur);
        HMONITOR hMon = MonitorFromPoint(cur, MONITOR_DEFAULTTONEAREST);
        MONITORINFO mi = { sizeof(mi) };
        GetMonitorInfoW(hMon, &mi);

        dpi_ = GetDpiForSystem();
        if (dpi_ == 0) dpi_ = 96;

        DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
        RECT wr = { 0, 0, S(WND_BASE_W), S(WND_BASE_H - 36) };
        AdjustWindowRectEx(&wr, style, FALSE, 0);
        int winW = wr.right - wr.left;
        int winH = wr.bottom - wr.top;
        int posX = mi.rcWork.left + ((mi.rcWork.right - mi.rcWork.left) - winW) / 2;
        int posY = mi.rcWork.top  + ((mi.rcWork.bottom - mi.rcWork.top) - winH) / 2;

        std::wstring initTitle;
        { std::lock_guard<std::mutex> lk(mtx_); initTitle = title_; }

        hwnd_ = CreateWindowExW(
            WS_EX_APPWINDOW, clsName, initTitle.c_str(), style,
            posX, posY, winW, winH, nullptr, nullptr, hInst, this);

        if (hwnd_) {
            UINT wdpi = GetDpiForWindow(hwnd_);
            if (wdpi > 0 && wdpi != dpi_) {
                dpi_ = wdpi;
                wr = { 0, 0, S(WND_BASE_W), S(WND_BASE_H - 36) };
                AdjustWindowRectEx(&wr, style, FALSE, 0);
                winW = wr.right - wr.left;
                winH = wr.bottom - wr.top;
                posX = mi.rcWork.left + ((mi.rcWork.right - mi.rcWork.left) - winW) / 2;
                posY = mi.rcWork.top  + ((mi.rcWork.bottom - mi.rcWork.top) - winH) / 2;
                SetWindowPos(hwnd_, nullptr, posX, posY, winW, winH, SWP_NOZORDER | SWP_NOACTIVATE);
            }

            if (icon_sm_) SendMessageW(hwnd_, WM_SETICON, ICON_SMALL, (LPARAM)icon_sm_);
            if (icon_lg_) SendMessageW(hwnd_, WM_SETICON, ICON_BIG,   (LPARAM)icon_lg_);
            apply_dwm_chrome(hwnd_);

            f_title_ = CreateFontW(-S(15), 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
            f_pct_   = CreateFontW(-S(19), 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
            f_body_  = CreateFontW(-S(13), 0, 0, 0, FW_NORMAL,   FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
            f_small_ = CreateFontW(-S(12), 0, 0, 0, FW_NORMAL,   FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");

            if (SUCCEEDED(hrCom)) {
                if (SUCCEEDED(CoCreateInstance(CLSID_TaskbarList, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&taskbar_))) && taskbar_) {
                    taskbar_->HrInit();
                }
            }

            last_snap_ = compute_snapshot(now_sec());
            ShowWindow(hwnd_, SW_SHOWNORMAL);
            UpdateWindow(hwnd_);

            std::wstring lastWinTitle = initTitle;
            while (!closed_.load(std::memory_order_relaxed)) {
                DWORD wrWait = MsgWaitForMultipleObjects(1, &done_ev_, FALSE, 33, QS_ALLINPUT);
                if (wrWait == WAIT_OBJECT_0) break;

                MSG msg;
                while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                    if (msg.message == WM_QUIT) goto done_loop;
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                if (closed_.load(std::memory_order_relaxed)) break;

                last_snap_ = compute_snapshot(now_sec());
                std::wstring desiredTitle = last_snap_.indeterminate
                    ? last_snap_.title
                    : (last_snap_.title + L" (" + std::to_wstring(last_snap_.pct_int) + L"%)");
                if (desiredTitle != lastWinTitle) {
                    SetWindowTextW(hwnd_, desiredTitle.c_str());
                    lastWinTitle = desiredTitle;
                }
                if (taskbar_) {
                    if (last_snap_.cancelled) {
                        taskbar_->SetProgressState(hwnd_, TBPF_PAUSED);
                    } else if (last_snap_.indeterminate) {
                        taskbar_->SetProgressState(hwnd_, TBPF_INDETERMINATE);
                    } else {
                        taskbar_->SetProgressState(hwnd_, TBPF_NORMAL);
                        taskbar_->SetProgressValue(hwnd_, (ULONGLONG)std::llround(last_snap_.bar_frac * 10000.0), 10000ULL);
                    }
                }
                InvalidateRect(hwnd_, nullptr, FALSE);
            }

        done_loop:
            if (taskbar_) {
                if (!cancelled_.load(std::memory_order_relaxed)) {
                    taskbar_->SetProgressValue(hwnd_, 10000ULL, 10000ULL);
                }
                taskbar_->SetProgressState(hwnd_, TBPF_NOPROGRESS);
                taskbar_.Reset();
            }
            if (IsWindow(hwnd_)) {
                DestroyWindow(hwnd_);
                MSG msg;
                while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            hwnd_ = nullptr;
            if (f_title_) { DeleteObject(f_title_); f_title_ = nullptr; }
            if (f_pct_)   { DeleteObject(f_pct_);   f_pct_   = nullptr; }
            if (f_body_)  { DeleteObject(f_body_);  f_body_  = nullptr; }
            if (f_small_) { DeleteObject(f_small_); f_small_ = nullptr; }
        }

        UnregisterClassW(clsName, hInst);
        if (icon_sm_) { DestroyIcon(icon_sm_); icon_sm_ = nullptr; }
        if (icon_lg_) { DestroyIcon(icon_lg_); icon_lg_ = nullptr; }
        if (SUCCEEDED(hrCom)) CoUninitialize();
    }

    // UI thread state
    HWND  hwnd_ = nullptr;
    UINT  dpi_ = 96;
    bool  dark_ = false;
    bool  btn_hover_ = false;
    bool  btn_down_ = false;
    RECT  btn_rc_ = {};
    HICON icon_sm_ = nullptr, icon_lg_ = nullptr;
    HFONT f_title_ = nullptr, f_pct_ = nullptr, f_body_ = nullptr, f_small_ = nullptr;
    Microsoft::WRL::ComPtr<ITaskbarList3> taskbar_;
    Snapshot last_snap_;

    // Shared state
    std::wstring title_;
    std::wstring line1_;
    std::wstring line2_;
    std::wstring device_w_;
    std::string  device_u8_;
    uint32_t img_w_ = 0, img_h_ = 0;
    double   raw_mpx_ = 0.0, padded_mpx_ = 0.0;
    bool     is_encode_ = true;
    DWORD    delay_ms_ = 120;
    bool     allow_cancel_ = true;

    HANDLE   done_ev_ = nullptr;
    HANDLE   cancel_ev_ = nullptr;

    std::mutex mtx_;
    int32_t sub_base_ = 0;
    int32_t sub_span_ = 1000;
    int     batch_idx_ = 0;
    int     batch_total_ = 1;
    bool    compute_started_ = false;
    double  t_created_ = 0.0;
    double  t_compute_start_ = 0.0;
    double  t_last_real_ = 0.0;
    double  item_real_m_ = 0.0;
    double  item_last_real_m_ = 0.0;
    double  item_cap_m_ = 0.0;
    double  item_disp_m_ = 0.0;
    double  ewma_rate_ = 0.0;
    double  live_rate_ = 0.0;
    double  prior_rate_ = 0.0;
    bool    dirty_ = false;

    std::atomic<bool> closed_{false};
    std::atomic<bool> cancelled_{false};
    std::thread th_;
};

} // namespace hpcm

#pragma once
// Native Windows Shell File-Transfer Progress Dialog (IProgressDialog) helper.
// Runs on a dedicated STA thread so it never conflicts with WIC MTA COM, supports
// real determinate 0-100% stage progress with smooth inter-stage easing, native
// Windows ETA, working Cancel button, crisp embedded app icon, and zero-flicker
// delayed appearance (skips showing when an operation finishes faster than delay_ms).

#define NOMINMAX
#include <windows.h>
#include <oleidl.h>
#include <shlobj.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace hpcm {

class ScopedWindowsProgress {
public:
    ScopedWindowsProgress(std::wstring title, std::wstring line1, std::wstring line2,
                          DWORD delay_ms = 150, bool allow_cancel = true)
        : title_(std::move(title)),
          line1_(std::move(line1)),
          line2_(std::move(line2)),
          delay_ms_(delay_ms),
          allow_cancel_(allow_cancel)
    {
        done_ev_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (done_ev_) {
            th_ = std::thread([this]() { run(); });
        }
    }

    ~ScopedWindowsProgress() {
        close();
    }

    ScopedWindowsProgress(const ScopedWindowsProgress&) = delete;
    ScopedWindowsProgress& operator=(const ScopedWindowsProgress&) = delete;

    // Map incoming 0..100 progress into a sub-range [base_pct, base_pct + span_pct] (great for batch queues!)
    void set_subrange(int32_t base_pct, int32_t span_pct) {
        std::lock_guard<std::mutex> lk(mtx_);
        sub_base_ = std::clamp(base_pct, 0, 100);
        sub_span_ = std::clamp(span_pct, 1, 100 - sub_base_);
    }

    void set_line1(const std::wstring& line1) {
        std::lock_guard<std::mutex> lk(mtx_);
        line1_ = line1;
        text_dirty_ = true;
    }

    void update(int32_t pct, int32_t cap_pct, const std::wstring& line2) {
        std::lock_guard<std::mutex> lk(mtx_);
        int32_t p = std::clamp(pct, 0, 100);
        int32_t c = std::clamp(cap_pct, p, 100);
        int32_t mapped_p = (sub_base_ * 10) + (p * sub_span_ * 10) / 100;
        int32_t mapped_c = (sub_base_ * 10) + (c * sub_span_ * 10) / 100;
        if (mapped_p > floor_mille_) floor_mille_ = mapped_p;
        if (mapped_c > cap_mille_)   cap_mille_   = mapped_c;
        if (cap_mille_ < floor_mille_) cap_mille_ = floor_mille_;
        if (!line2.empty()) {
            line2_ = line2;
            text_dirty_ = true;
        }
    }

    void update_utf8(int32_t pct, int32_t cap_pct, const char* stage_utf8) {
        std::wstring w;
        if (stage_utf8 && *stage_utf8) {
            int n = MultiByteToWideChar(CP_UTF8, 0, stage_utf8, -1, nullptr, 0);
            if (n > 1) {
                w.resize((size_t)(n - 1));
                MultiByteToWideChar(CP_UTF8, 0, stage_utf8, -1, w.data(), n);
            }
        }
        update(pct, cap_pct, w);
    }

    bool is_cancelled() const {
        return cancelled_.load(std::memory_order_relaxed);
    }

    // Adapter matching HpcmProgressFn signature (returns 0 to continue, 1 to cancel)
    static int32_t capi_callback(int32_t pct, int32_t cap_pct, const char* stage, void* user_data) {
        auto* self = static_cast<ScopedWindowsProgress*>(user_data);
        if (!self) return 0;
        self->update_utf8(pct, cap_pct, stage);
        return self->is_cancelled() ? 1 : 0;
    }

    void finish() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            floor_mille_ = 1000;
            cap_mille_ = 1000;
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
    bool apply_dialog_icon(IProgressDialog* dlg) {
        if (!dlg) return false;
        Microsoft::WRL::ComPtr<IOleWindow> ow;
        if (FAILED(dlg->QueryInterface(IID_PPV_ARGS(&ow))) || !ow) return false;
        HWND hwndDlg = nullptr;
        if (FAILED(ow->GetWindow(&hwndDlg)) || !hwndDlg) return false;

        HINSTANCE hInst = GetModuleHandleW(nullptr);
        int smW = GetSystemMetrics(SM_CXSMICON);
        int smH = GetSystemMetrics(SM_CYSMICON);
        int lgW = GetSystemMetrics(SM_CXICON);
        int lgH = GetSystemMetrics(SM_CYICON);
        if (!icon_sm_) icon_sm_ = (HICON)LoadImageW(hInst, MAKEINTRESOURCEW(1), IMAGE_ICON, smW, smH, LR_DEFAULTCOLOR);
        if (!icon_lg_) icon_lg_ = (HICON)LoadImageW(hInst, MAKEINTRESOURCEW(1), IMAGE_ICON, lgW, lgH, LR_DEFAULTCOLOR);
        if (icon_sm_) SendMessageW(hwndDlg, WM_SETICON, ICON_SMALL, (LPARAM)icon_sm_);
        if (icon_lg_) SendMessageW(hwndDlg, WM_SETICON, ICON_BIG,   (LPARAM)icon_lg_);
        return (icon_sm_ != nullptr || icon_lg_ != nullptr);
    }

    void run() {
        if (delay_ms_ > 0) {
            if (WaitForSingleObject(done_ev_, delay_ms_) == WAIT_OBJECT_0) {
                return; // Completed fast -- no need to flash a dialog!
            }
        } else if (WaitForSingleObject(done_ev_, 0) == WAIT_OBJECT_0) {
            return;
        }

        HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        if (FAILED(hr)) return;

        {
            Microsoft::WRL::ComPtr<IProgressDialog> dlg;
            if (SUCCEEDED(CoCreateInstance(CLSID_ProgressDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dlg))) && dlg) {
                std::wstring l1, l2;
                int32_t floor_m = 0, cap_m = 50;
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    l1 = line1_;
                    l2 = line2_;
                    floor_m = floor_mille_;
                    cap_m = cap_mille_;
                    text_dirty_ = false;
                }
                dlg->SetTitle(title_.c_str());
                dlg->SetLine(1, l1.c_str(), TRUE, nullptr);
                dlg->SetLine(2, l2.c_str(), TRUE, nullptr);
                if (allow_cancel_) {
                    dlg->SetCancelMsg(L"Canceling...", nullptr);
                }
                DWORD flags = PROGDLG_NORMAL | PROGDLG_AUTOTIME | (allow_cancel_ ? 0u : PROGDLG_NOCANCEL);
                if (SUCCEEDED(dlg->StartProgressDialog(nullptr, nullptr, flags, nullptr))) {
                    bool icon_applied = apply_dialog_icon(dlg.Get());
                    double disp_m = (double)floor_m;
                    DWORD last_sent = 0xFFFFFFFFu;
                    dlg->SetProgress((DWORD)std::clamp((int)disp_m, 0, 1000), 1000);

                    while (WaitForSingleObject(done_ev_, 30) == WAIT_TIMEOUT) {
                        if (!icon_applied) icon_applied = apply_dialog_icon(dlg.Get());
                        MSG msg;
                        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                            TranslateMessage(&msg);
                            DispatchMessageW(&msg);
                        }
                        if (allow_cancel_ && dlg->HasUserCancelled()) {
                            cancelled_.store(true, std::memory_order_relaxed);
                        }

                        bool dirty = false;
                        {
                            std::lock_guard<std::mutex> lk(mtx_);
                            floor_m = floor_mille_;
                            cap_m = cap_mille_;
                            if (text_dirty_) {
                                l1 = line1_;
                                l2 = line2_;
                                text_dirty_ = false;
                                dirty = true;
                            }
                        }
                        if (dirty) {
                            dlg->SetLine(1, l1.c_str(), TRUE, nullptr);
                            dlg->SetLine(2, l2.c_str(), TRUE, nullptr);
                        }

                        if (disp_m < (double)floor_m) {
                            double step = ((double)floor_m - disp_m) * 0.45;
                            if (step < 14.0) step = 14.0;
                            disp_m = std::min((double)floor_m, disp_m + step);
                        } else if (disp_m < (double)cap_m) {
                            // Smooth asymptotic ease toward current stage ceiling so GPU batches never look frozen
                            double rem = (double)cap_m - disp_m;
                            double step = rem * 0.035;
                            if (step < 0.6 && rem > 0.6) step = 0.6;
                            disp_m = std::min((double)cap_m, disp_m + step);
                        }
                        DWORD cur_u = (DWORD)std::clamp((int)disp_m, 0, 1000);
                        if (cur_u != last_sent) {
                            dlg->SetProgress(cur_u, 1000);
                            last_sent = cur_u;
                        }
                    }

                    if (!cancelled_.load(std::memory_order_relaxed)) {
                        dlg->SetProgress(1000, 1000);
                    }
                    dlg->StopProgressDialog();
                }
            }
        }

        if (icon_sm_) { DestroyIcon(icon_sm_); icon_sm_ = nullptr; }
        if (icon_lg_) { DestroyIcon(icon_lg_); icon_lg_ = nullptr; }
        CoUninitialize();
    }

    std::wstring title_;
    std::wstring line1_;
    std::wstring line2_;
    DWORD delay_ms_ = 150;
    bool allow_cancel_ = true;
    HANDLE done_ev_ = nullptr;
    HICON icon_sm_ = nullptr;
    HICON icon_lg_ = nullptr;

    std::mutex mtx_;
    int32_t sub_base_ = 0;
    int32_t sub_span_ = 100;
    int32_t floor_mille_ = 20;
    int32_t cap_mille_ = 80;
    bool text_dirty_ = false;

    std::atomic<bool> closed_{false};
    std::atomic<bool> cancelled_{false};
    std::thread th_;
};

} // namespace hpcm

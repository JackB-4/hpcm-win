#pragma once
// Native Windows Shell File-Transfer Progress Dialog (IProgressDialog) helper.
// Runs on a dedicated STA thread so it never conflicts with WIC MTA COM and supports
// zero-flicker delayed appearance (only shows when an operation exceeds delay_ms).

#define NOMINMAX
#include <windows.h>
#include <shlobj.h>
#include <wrl/client.h>

#include <atomic>
#include <string>
#include <thread>

namespace hpcm {

class ScopedWindowsProgress {
public:
    ScopedWindowsProgress(std::wstring title, std::wstring line1, std::wstring line2, DWORD delay_ms = 150)
        : title_(std::move(title)), line1_(std::move(line1)), line2_(std::move(line2)), delay_ms_(delay_ms)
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
    void run() {
        if (delay_ms_ > 0) {
            if (WaitForSingleObject(done_ev_, delay_ms_) == WAIT_OBJECT_0) {
                return; // Completed fast — no need to flash a dialog!
            }
        } else if (WaitForSingleObject(done_ev_, 0) == WAIT_OBJECT_0) {
            return;
        }

        HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        if (FAILED(hr)) return;

        {
            Microsoft::WRL::ComPtr<IProgressDialog> dlg;
            if (SUCCEEDED(CoCreateInstance(CLSID_ProgressDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dlg))) && dlg) {
                dlg->SetTitle(title_.c_str());
                dlg->SetLine(1, line1_.c_str(), TRUE, nullptr);
                dlg->SetLine(2, line2_.c_str(), TRUE, nullptr);
                // Native Windows Explorer transfer progress bar (indeterminate marquee, no cancel mid-write)
                DWORD flags = PROGDLG_NORMAL | PROGDLG_MARQUEEPROGRESS | PROGDLG_NOCANCEL;
                if (SUCCEEDED(dlg->StartProgressDialog(nullptr, nullptr, flags, nullptr))) {
                    // Pump briefly / wait until operation completes
                    while (WaitForSingleObject(done_ev_, 40) == WAIT_TIMEOUT) {
                        MSG msg;
                        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                            TranslateMessage(&msg);
                            DispatchMessageW(&msg);
                        }
                    }
                    dlg->StopProgressDialog();
                }
            }
        }

        CoUninitialize();
    }

    std::wstring title_;
    std::wstring line1_;
    std::wstring line2_;
    DWORD delay_ms_ = 150;
    HANDLE done_ev_ = nullptr;
    std::atomic<bool> closed_{false};
    std::thread th_;
};

} // namespace hpcm

#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace hpcm {

inline bool profile_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("HPCM_PROFILE");
        return v && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
}

struct StageProfiler {
    bool on = false;
    const char* tag = "";
    std::chrono::high_resolution_clock::time_point t_start;
    std::chrono::high_resolution_clock::time_point t_prev;
    std::vector<std::pair<std::string, double>> stages;

    explicit StageProfiler(const char* name) : on(profile_enabled()), tag(name) {
        if (on) {
            t_start = std::chrono::high_resolution_clock::now();
            t_prev = t_start;
            stages.reserve(32);
        }
    }

    void mark(const char* stage_name) {
        if (!on) return;
        auto now = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(now - t_prev).count();
        t_prev = now;
        for (auto& kv : stages) {
            if (kv.first == stage_name) {
                kv.second += ms;
                return;
            }
        }
        stages.emplace_back(stage_name, ms);
    }

    void dump() const {
        if (!on) return;
        double total = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_start).count();
        std::fprintf(stderr, "  [PROFILE %s] total=%.2f ms:\n", tag, total);
        for (const auto& kv : stages) {
            std::fprintf(stderr, "    %-22s %7.2f ms  (%5.1f%%)\n",
                         kv.first.c_str(), kv.second, (total > 0.0) ? (100.0 * kv.second / total) : 0.0);
        }
    }
};

} // namespace hpcm

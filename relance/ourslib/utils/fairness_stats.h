#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <time.h>
#include <unordered_map>
#include <vector>

namespace fairness {

class QueryStats {
public:
    void add(double latency_ms, double recall) {
        std::lock_guard<std::mutex> lock(mu_);
        latencies_ms_.push_back(latency_ms);
        recall_sum_ += recall;
        query_count_++;
    }

    struct Snapshot {
        size_t query_count = 0;
        double mean_recall = 0.0;
        double avg_latency_ms = 0.0;
        double p95_latency_ms = 0.0;
        double p99_latency_ms = 0.0;
        double p999_latency_ms = 0.0;
    };

    Snapshot snapshot() const {
        std::vector<double> latencies;
        double recall_sum = 0.0;
        size_t query_count = 0;
        {
            std::lock_guard<std::mutex> lock(mu_);
            latencies = latencies_ms_;
            recall_sum = recall_sum_;
            query_count = query_count_;
        }

        Snapshot s;
        s.query_count = query_count;
        if (query_count == 0 || latencies.empty()) return s;

        std::sort(latencies.begin(), latencies.end());
        auto pct = [&](double p) {
            if (latencies.empty()) return 0.0;
            size_t idx = static_cast<size_t>((latencies.size() - 1) * p);
            if (idx >= latencies.size()) idx = latencies.size() - 1;
            return latencies[idx];
        };

        s.mean_recall = recall_sum / query_count;
        s.avg_latency_ms = std::accumulate(latencies.begin(), latencies.end(), 0.0) / latencies.size();
        s.p95_latency_ms = pct(0.95);
        s.p99_latency_ms = pct(0.99);
        s.p999_latency_ms = pct(0.999);
        return s;
    }

private:
    mutable std::mutex mu_;
    std::vector<double> latencies_ms_;
    double recall_sum_ = 0.0;
    size_t query_count_ = 0;
};

class BusyTimer {
public:
    explicit BusyTimer(std::atomic<uint64_t>& sink_ns)
        : sink_ns_(sink_ns), start_ns_(threadCpuNs()) {}

    ~BusyTimer() {
        uint64_t end_ns = threadCpuNs();
        if (start_ns_ != 0 && end_ns >= start_ns_)
            sink_ns_.fetch_add(end_ns - start_ns_, std::memory_order_relaxed);
    }

private:
    static uint64_t threadCpuNs() {
        timespec ts{};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0;
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL
             + static_cast<uint64_t>(ts.tv_nsec);
    }

    std::atomic<uint64_t>& sink_ns_;
    uint64_t start_ns_;
};

inline std::unordered_map<std::string, std::string> parseArgs(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key.rfind("--", 0) != 0 || i + 1 >= argc) continue;
        key = key.substr(2);
        args[key] = argv[++i];
    }
    return args;
}

inline std::string csvEscape(const std::string& s) {
    if (s.find_first_of(",\"\n") == std::string::npos) return s;
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\"\"";
        else out += c;
    }
    out += "\"";
    return out;
}

inline void appendRunSummary(
    const std::string& path,
    const std::string& dataset,
    const std::string& method,
    const std::string& config_id,
    int seed,
    double run_hours,
    const QueryStats::Snapshot& stats,
    double goodput_qps,
    double maintenance_budget,
    const std::string& rebuild_interval,
    const std::string& throttle_level,
    const std::string& repair_budget,
    const std::string& notes)
{
    bool write_header = false;
    {
        std::ifstream in(path);
        write_header = !in.good() || in.peek() == std::ifstream::traits_type::eof();
    }

    std::ofstream out(path, std::ios::app);
    if (!out.is_open()) return;

    if (write_header) {
        out << "dataset,method,config_id,seed,run_hours,mean_recall_at_10,"
            << "avg_latency_ms,p95_latency_ms,p99_latency_ms,p999_latency_ms,"
            << "goodput_qps,maintenance_budget_core_s_per_s,rebuild_interval,"
            << "throttle_level,repair_batch_or_budget,notes\n";
    }

    out << csvEscape(dataset) << ","
        << csvEscape(method) << ","
        << csvEscape(config_id) << ","
        << seed << ","
        << std::fixed << std::setprecision(4) << run_hours << ","
        << std::setprecision(6) << stats.mean_recall << ","
        << std::setprecision(6) << stats.avg_latency_ms << ","
        << stats.p95_latency_ms << ","
        << stats.p99_latency_ms << ","
        << stats.p999_latency_ms << ","
        << goodput_qps << ","
        << maintenance_budget << ","
        << csvEscape(rebuild_interval) << ","
        << csvEscape(throttle_level) << ","
        << csvEscape(repair_budget) << ","
        << csvEscape(notes) << "\n";

}

} // namespace fairness

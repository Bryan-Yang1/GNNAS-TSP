#ifndef SRS_EAX_EVENTS_HPP
#define SRS_EAX_EVENTS_HPP
// Managed instrumentation: a durable, complete permutation for each incumbent.
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <time.h>
inline long long srs_monotonic_ns() {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value)) throw std::runtime_error("Cannot read CLOCK_MONOTONIC");
    return (long long)value.tv_sec * 1000000000LL + value.tv_nsec;
}
inline void srs_record_configuration(const std::string& parameters) {
    const char* path = std::getenv("SRS_EVENT_LOG");
    const char* start = std::getenv("SRS_START_MONOTONIC_NS");
    if (!path || !start) throw std::runtime_error("Missing SRS event environment");
    std::ofstream out(path, std::ios::app);
    if (!out) throw std::runtime_error("Cannot open SRS_EVENT_LOG");
    out.precision(17);
    out << "{\"event\":\"configuration\",\"elapsed_wall_seconds\":"
        << (srs_monotonic_ns() - std::stoll(start)) / 1e9
        << ",\"effective_parameters\":" << parameters << "}\n";
    out.flush();
    if (!out) throw std::runtime_error("Cannot flush EAX effective parameters");
}
inline void srs_record_tour(const std::vector<int>& nodes, long long cost) {
    static long long best = std::numeric_limits<long long>::max();
    static unsigned long long next_event_id = 0;
    if (cost >= best) return;
    const char* path = std::getenv("SRS_EVENT_LOG");
    const char* start = std::getenv("SRS_START_MONOTONIC_NS");
    if (!path || !start) throw std::runtime_error("Missing SRS event environment");
    std::vector<bool> seen(nodes.size(), false);
    for (int node : nodes) {
        if (node < 0 || node >= (int)nodes.size() || seen[node])
            throw std::runtime_error("Invalid EAX incumbent permutation");
        seen[node] = true;
    }
    const double elapsed = (srs_monotonic_ns() - std::stoll(start)) / 1e9;
    if (elapsed < 0) throw std::runtime_error("Incompatible monotonic clock epochs");
    const unsigned long long event_id = ++next_event_id;
    std::ofstream out(path, std::ios::app);
    if (!out) throw std::runtime_error("Cannot open SRS_EVENT_LOG");
    out.precision(17);
    out << "{\"event_id\":" << event_id << ",\"elapsed_wall_seconds\":" << elapsed << ",\"reported_cost\":"
        << cost << ",\"tour\":[";
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (i) out << ',';
        out << nodes[i];
    }
    out << "]}\n";
    out.flush();
    if (!out) throw std::runtime_error("Failed to flush SRS incumbent");
    out.close();
    if (!out) throw std::runtime_error("Failed to close SRS incumbent");
    // This timestamp is taken only after the complete tour record is available
    // to the parent. A tour found before T but flushed after T is not eligible.
    const double committed = (srs_monotonic_ns() - std::stoll(start)) / 1e9;
    std::ofstream commit(path, std::ios::app);
    if (!commit) throw std::runtime_error("Cannot open SRS commit log");
    commit.precision(17);
    commit << "{\"event\":\"commit\",\"event_id\":" << event_id
           << ",\"elapsed_wall_seconds\":" << committed << "}\n";
    commit.flush();
    if (!commit) throw std::runtime_error("Failed to flush SRS commit");
    commit.close();
    if (!commit) throw std::runtime_error("Failed to close SRS commit");
    best = cost;
}
#endif

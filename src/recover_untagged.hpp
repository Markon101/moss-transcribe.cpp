#pragma once
// Opt-in recovery. Look for one missing speaker label after strict
// parsing produced no segments. Never infer an identity or alter decoded words.
#include "transcript_parser.hpp"
#include <cmath>
#include <optional>
#include <string>
#include <utility>

namespace mt {
inline std::optional<TranscriptSegment> recover_untagged(
        const std::string &raw, double seconds) {
    if (!std::isfinite(seconds) || seconds <= 0 || raw.empty() ||
        raw.front() != '[' || raw.back() != ']') return std::nullopt;
    const auto start_close = raw.find(']');
    const auto end_open = raw.rfind('[');
    if (start_close >= end_open ||
        raw.find_first_of("[]", 1) != start_close ||
        raw.find_first_of("[]", start_close + 1) != end_open ||
        raw.find_first_of("[]", end_open + 1) != raw.size()-1) return std::nullopt;
    for (unsigned char ch : raw)
        if (ch < 32 || ch == 127 || ch == '<' || ch == '>') return std::nullopt;

    // Require two fractional digits as in the observed single-speaker failure.
    auto valid_time = [](const std::string &token) {
        if (token.size() < 4 || token.size() > 10 || token[token.size()-3] != '.') return false;
        for (size_t i=0; i<token.size(); ++i)
            if (i != token.size()-3 && (token[i] < '0' || token[i] > '9')) return false;
        return true;
    };
    if (!valid_time(raw.substr(1, start_close-1)) ||
        !valid_time(raw.substr(end_open+1, raw.size()-end_open-2))) return std::nullopt;
    auto seconds_at = [&](size_t pos, size_t close) {
        int ticks = 0;
        for (; pos<close; ++pos) if (raw[pos] != '.') ticks = ticks*10 + raw[pos]-'0';
        return ticks / 100.;
    };
    const double start = seconds_at(1, start_close);
    const double end = seconds_at(end_open+1, raw.size()-1);
    if (!(end > start && end <= seconds)) return std::nullopt;
    const auto first = raw.find_first_not_of(' ', start_close+1);
    if (first >= end_open) return std::nullopt;
    const auto last = raw.find_last_not_of(' ', end_open-1);
    return TranscriptSegment{start, end, "", raw.substr(first,last-first+1)};
}
// Keep parse_transcript strict for reference parity. Consumers of this
// variant must handle an empty speaker without assigning an identity.
inline std::vector<TranscriptSegment> parse_with_untagged_recovery(
        const std::string &raw, double seconds) {
    auto segments = parse_transcript(raw);
    if (segments.empty()) {
        if (auto recovered = recover_untagged(raw, seconds)) {
            segments.push_back(std::move(*recovered));
        }
    }
    return segments;
}

} // namespace mt

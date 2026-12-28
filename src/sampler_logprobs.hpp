// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace xe2 {

struct TokenLogprobInfo {
    int token = -1;
    double logprob = 0.0;
    std::vector<std::pair<int, double>> top;
    // Raw pre-softmax logits at SamplingParams::score_token_ids (empty unless requested).
    std::vector<double> score_logits{};
};

// Capture exact raw pre-softmax logits at declared token IDs (for POST /v1/systemone).
// Out-of-range IDs record NaN so downstream softmax fails closed instead of reading OOB.
inline void set_score_token_logits(TokenLogprobInfo& report, std::span<const int32_t> score_ids,
                                   const float* logits, int vocab_size) {
    report.score_logits.clear();
    report.score_logits.reserve(score_ids.size());
    for (int32_t id : score_ids) {
        if (id >= 0 && id < vocab_size) {
            report.score_logits.push_back(static_cast<double>(logits[id]));
        } else {
            report.score_logits.push_back(std::numeric_limits<double>::quiet_NaN());
        }
    }
}

// Report the model's original distribution. Temperature, top-k and top-p
// affect the choice, but must not change its likelihood or the alternatives.
inline void set_token_logprobs(TokenLogprobInfo& report, int token, int top_n,
                               const float* logits, int vocab_size) {
    constexpr double neg_inf = -std::numeric_limits<double>::infinity();
    report.token = token;
    report.logprob = neg_inf;
    report.top.clear();
    float maximum = -std::numeric_limits<float>::infinity();
    for (int id = 0; id < vocab_size; ++id) {
        if (std::isfinite(logits[id])) maximum = std::max(maximum, logits[id]);
    }
    if (!std::isfinite(maximum)) return;

    double total = 0.0;
    for (int id = 0; id < vocab_size; ++id) {
        if (!std::isfinite(logits[id])) continue;
        const double shifted = static_cast<double>(logits[id]) - maximum;
        // exp(-40) ~= 4.2e-18 < DBL_EPSILON contributes 0.0 to total >= 1.0.
        if (shifted > -40.0) total += std::exp(shifted);
        if (id == token) report.logprob = shifted;
        if (top_n <= 0) continue;
        const auto capacity = static_cast<size_t>(top_n);
        // IDs are visited in ascending order, so an equal logit never displaces a lower ID.
        if (report.top.size() == capacity && shifted <= report.top.back().second) continue;
        const auto before = std::upper_bound(report.top.begin(), report.top.end(), shifted,
            [](double score, const auto& candidate) { return score > candidate.second; });
        const size_t index = before - report.top.begin();
        if (report.top.size() == capacity) report.top.pop_back();
        report.top.insert(report.top.begin() + index, {id, shifted});
    }

    const double log_total = std::log(total);
    report.logprob -= log_total;
    for (auto& alternative : report.top) alternative.second -= log_total;
}

inline void record_sample_logprobs(TokenLogprobInfo& report, int choice, const float* logits,
                                   int vocab_size, int logprob_top, std::span<const int32_t> score_ids) {
    if (logprob_top >= 0) {
        set_token_logprobs(report, choice, logprob_top, logits, vocab_size);
    } else {
        report.token = choice;
        report.logprob = 0.0;
        report.top.clear();
    }
    if (!score_ids.empty()) {
        set_score_token_logits(report, score_ids, logits, vocab_size);
    } else {
        report.score_logits.clear();
    }
}

} // namespace xe2

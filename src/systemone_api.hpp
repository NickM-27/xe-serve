// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// TypeSafe System One API adapter: POST /v1/systemone.
//
// Evaluates structured questions (`noul`, `choice`, `score`) over a shared `state` by reading
// native full-vocabulary last-position logits restricted to single-token answer slots (SemIf
// direct-options-v1 prompt format, thinking off, zero generated completion tokens).
// Putting `"evidence": state` first and advertising the batch's shared token prefix as
// `system_prefix_tokens` lets Qwen4 Tier-2 GDN/QSA and LineagePrefixCache engines reuse `state`
// across all remaining questions in the request. Header-only and socket-free for CPU unit tests.

#include "json_mini.hpp"
#include "proto_common.hpp"
#include "sampling_params.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xe2::systemone {

inline constexpr const char* kSystemPrompt =
    "Apply the supplied criterion to the supplied evidence. Choose exactly one "
    "listed option. Respond with only its uppercase slot, with no explanation "
    "or reasoning.";

inline constexpr const char* kRequestIdHeader = "x-typesafe-request-id";
inline constexpr size_t kMaxQuestions = 64;
inline constexpr size_t kMaxOptions = SamplingParams::kMaxScoreTokens; // 255
inline constexpr size_t kMaxTotalTokens = 1u << 20;                    // 1,048,576
inline constexpr int kMaxNestingDepth = 64;

enum class QuestionKind { Noul, Choice, Score };

struct FieldError {
    std::vector<std::string> loc;
    std::string msg;
    std::string type = "value_error";
};

struct Slot {
    std::string label;
    int32_t token_id = -1;
};

struct QuestionSpec {
    std::string id;
    QuestionKind kind = QuestionKind::Noul;
    bool has_instructions = false;
    JsonVal instructions;
    std::vector<std::string> labels;
    std::vector<JsonVal> descriptions;
};

struct ParsedRequest {
    std::string model;
    JsonVal state;
    std::vector<QuestionSpec> questions;
    double priority_weight = 1.0;
    bool has_timeout = false;
    double timeout_seconds = 0.0;
};

struct PreparedQuestion {
    QuestionSpec spec;
    bool needs_inference = false;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> slot_token_ids;
    int system_prefix_tokens = 0;
};

enum class PrepareErrorKind {
    None,
    Validation422,
    ContextLength400,
    Render400,
    Unsupported500,
    Timeout504,
    Disconnected,
};

struct PrepareError {
    PrepareErrorKind kind = PrepareErrorKind::None;
    std::string message;
    std::string code;
    int prompt_tokens = 0;
    int context_limit = 0;
    std::vector<FieldError> details;
};

// ---- helpers ---------------------------------------------------------------------------------

inline std::string make_request_id() {
    const std::string id = proto::make_id("req_");
    return id.size() > 28 ? id.substr(0, 28) : id; // req_<24hex>
}

inline std::string format_double(double value) {
    if (!std::isfinite(value)) return "null";
    if (value == 0.0) return "0";
    std::array<char, 40> buf{};
    const auto res = std::to_chars(buf.data(), buf.data() + buf.size(), value);
    return res.ec == std::errc{} ? std::string(buf.data(), res.ptr) : "null";
}

inline std::vector<std::string> ordered_keys(const JsonVal& obj) {
    std::vector<std::string> keys;
    if (obj.type != JsonVal::Object) return keys;
    keys.reserve(obj.obj.size());
    std::unordered_set<std::string_view> seen;
    for (const auto& k : obj.key_order) {
        auto it = obj.obj.find(k);
        if (it != obj.obj.end() && seen.insert(it->first).second) keys.push_back(it->first);
    }
    if (keys.size() < obj.obj.size()) {
        for (const auto& kv : obj.obj) {
            if (seen.insert(kv.first).second) keys.push_back(kv.first);
        }
    }
    return keys;
}

inline bool is_structured_or_string(const JsonVal& v) {
    return v.type == JsonVal::String || v.type == JsonVal::Object || v.type == JsonVal::Array;
}

inline bool is_json_description(const JsonVal& v) {
    return v.type == JsonVal::Null || is_structured_or_string(v);
}

inline bool check_finite_and_depth(const JsonVal& v, int depth, std::string& reason) {
    if (depth > kMaxNestingDepth) {
        reason = "exceeds maximum nesting depth of " + std::to_string(kMaxNestingDepth);
        return false;
    }
    if (v.type == JsonVal::Number) {
        if (!std::isfinite(v.num)) { reason = "must contain only finite numbers"; return false; }
        return true;
    }
    if (v.type == JsonVal::Array) {
        for (const auto& item : v.arr) {
            if (!check_finite_and_depth(item, depth + 1, reason)) return false;
        }
    } else if (v.type == JsonVal::Object) {
        for (const auto& kv : v.obj) {
            if (!check_finite_and_depth(kv.second, depth + 1, reason)) return false;
        }
    }
    return true;
}

inline FieldError make_field_error(std::vector<std::string> path, std::string msg,
                                   std::string type = "value_error") {
    std::vector<std::string> loc;
    loc.reserve(path.size() + 1);
    loc.emplace_back("body");
    for (auto& p : path) loc.push_back(std::move(p));
    return FieldError{std::move(loc), std::move(msg), std::move(type)};
}

inline std::string format_validation_error_json(std::span<const FieldError> details) {
    std::string out = "{\"detail\":[";
    for (size_t i = 0; i < details.size(); ++i) {
        if (i) out.push_back(',');
        out += "{\"loc\":[";
        for (size_t j = 0; j < details[i].loc.size(); ++j) {
            if (j) out.push_back(',');
            out += json_escape(details[i].loc[j]);
        }
        out += "],\"msg\":" + json_escape(details[i].msg) +
               ",\"type\":" + json_escape(details[i].type) + "}";
    }
    return out + "]}";
}

inline std::string format_error_json(const std::string& message, const std::string& type,
                                     const std::string& code = "") {
    std::string out = "{\"error\":{\"message\":" + json_escape(message) +
                      ",\"type\":" + json_escape(type);
    if (!code.empty()) out += ",\"code\":" + json_escape(code);
    return out + "}}";
}

// ---- validation ------------------------------------------------------------------------------

namespace detail {

inline void check_unsupported_fields(const JsonVal& obj, const std::vector<std::string>& base_loc,
                                     std::span<const std::string_view> allowed, bool ignore_null,
                                     std::vector<FieldError>& details) {
    for (const auto& key : ordered_keys(obj)) {
        const JsonVal& val = obj.obj.at(key);
        if (ignore_null && val.type == JsonVal::Null) continue;
        if (std::ranges::find(allowed, std::string_view(key)) == allowed.end()) {
            auto loc = base_loc;
            loc.push_back(key);
            details.push_back(make_field_error(std::move(loc), "unsupported field", "extra_forbidden"));
        }
    }
}

inline bool parse_priority_field(const JsonVal& v, double& weight, std::string& err) {
    if (v.type == JsonVal::String) {
        const std::string s = proto::lower_ascii(proto::trim_ascii(v.str));
        if (s == "foreground") { weight = 4.0; return true; }
        if (s == "normal") { weight = 1.0; return true; }
        if (s == "background") { weight = 0.25; return true; }
    }
    err = "priority must be \"foreground\", \"normal\", or \"background\"";
    return false;
}

inline bool validate_question(const std::string& qid, const JsonVal& q, QuestionSpec& out,
                              std::vector<FieldError>& details) {
    const std::vector<std::string> base = {"questions", qid};
    auto refuse = [&](const std::string& field, const std::string& msg, const std::string& type = "value_error") {
        auto loc = base;
        loc.push_back(field);
        details.push_back(make_field_error(std::move(loc), msg, type));
    };
    if (q.type != JsonVal::Object) {
        details.push_back(make_field_error(base, "question must be an object", "model_type"));
        return false;
    }

    static constexpr std::array<std::string_view, 3> kQFields = {"type", "instructions", "criteria"};
    const size_t before_errors = details.size();
    check_unsupported_fields(q, base, kQFields, /*ignore_null=*/true, details);

    const JsonVal* type_v = proto::jget(q, "type");
    if (!type_v || type_v->type != JsonVal::String ||
        (type_v->str != "noul" && type_v->str != "choice" && type_v->str != "score")) {
        refuse("type", "type must be noul, choice, or score");
        return false;
    }

    out = QuestionSpec{};
    out.id = qid;
    out.kind = (type_v->str == "noul") ? QuestionKind::Noul
             : (type_v->str == "choice") ? QuestionKind::Choice
                                         : QuestionKind::Score;

    if (const JsonVal* ins = proto::jget(q, "instructions"); ins && ins->type != JsonVal::Null) {
        std::string reason;
        if (!is_structured_or_string(*ins)) {
            refuse("instructions", "instructions must be a string, object, or array");
        } else if (!check_finite_and_depth(*ins, 0, reason)) {
            refuse("instructions", "instructions " + reason);
        } else {
            out.has_instructions = true;
            out.instructions = *ins;
        }
    }

    const JsonVal* crit = proto::jget(q, "criteria");
    if (crit && crit->type == JsonVal::Null) crit = nullptr;

    if (out.kind == QuestionKind::Noul) {
        out.labels = {"true", "false"};
        if (!crit) {
            out.descriptions = {proto::jv_str("true"), proto::jv_str("false")};
        } else if (crit->type != JsonVal::Object) {
            refuse("criteria", "noul criteria must map true/false to a string, object, array, or null");
        } else {
            static constexpr std::array<std::string_view, 2> kNoulKeys = {"true", "false"};
            auto crit_loc = base;
            crit_loc.emplace_back("criteria");
            check_unsupported_fields(*crit, crit_loc, kNoulKeys, /*ignore_null=*/false, details);
            bool ok_vals = true;
            std::string reason;
            out.descriptions.reserve(2);
            for (const char* label : {"true", "false"}) {
                const JsonVal* dv = proto::jget(*crit, label);
                if (!dv || dv->type == JsonVal::Null) out.descriptions.push_back(proto::jv_str(label));
                else if (!is_structured_or_string(*dv)) ok_vals = false;
                else if (!check_finite_and_depth(*dv, 0, reason)) refuse("criteria", "noul criteria " + reason);
                else out.descriptions.push_back(*dv);
            }
            if (!ok_vals) refuse("criteria", "noul criteria must map true/false to a string, object, array, or null");
        }
    } else if (out.kind == QuestionKind::Choice) {
        if (!crit || crit->type != JsonVal::Object || crit->obj.empty()) {
            refuse("criteria", "choice criteria must be a nonempty object mapping labels to descriptions");
        } else if (crit->obj.size() > kMaxOptions) {
            refuse("criteria", "choice supports at most " + std::to_string(kMaxOptions) + " options");
        } else {
            const auto keys = ordered_keys(*crit);
            out.labels.reserve(keys.size());
            out.descriptions.reserve(keys.size());
            std::string reason;
            for (const auto& label : keys) {
                const JsonVal& dv = crit->obj.at(label);
                if (!is_json_description(dv)) {
                    refuse("criteria", "choice descriptions must be strings, objects, arrays, or null");
                    break;
                }
                if (dv.type != JsonVal::Null && !check_finite_and_depth(dv, 0, reason)) {
                    refuse("criteria", "choice criteria " + reason);
                    break;
                }
                out.labels.push_back(label);
                out.descriptions.push_back(dv.type == JsonVal::Null ? proto::jv_str(label) : dv);
            }
        }
    } else {
        if (!crit || crit->type != JsonVal::Array || crit->arr.empty()) {
            refuse("criteria", "score criteria must be a nonempty array of level descriptions");
        } else if (crit->arr.size() > kMaxOptions) {
            refuse("criteria", "score supports at most " + std::to_string(kMaxOptions) + " levels");
        } else {
            out.labels.reserve(crit->arr.size());
            out.descriptions.reserve(crit->arr.size());
            std::string reason;
            for (size_t i = 0; i < crit->arr.size(); ++i) {
                const JsonVal& dv = crit->arr[i];
                if (!is_structured_or_string(dv)) {
                    refuse("criteria", "score descriptions must be strings, objects, or arrays");
                    break;
                }
                if (!check_finite_and_depth(dv, 0, reason)) {
                    refuse("criteria", "score criteria " + reason);
                    break;
                }
                out.labels.push_back(std::to_string(i));
                out.descriptions.push_back(dv);
            }
        }
    }
    return details.size() == before_errors;
}

} // namespace detail

inline bool validate_request(const JsonVal& body, std::string_view served_model,
                             ParsedRequest& out, std::vector<FieldError>& details) {
    out = ParsedRequest{};
    details.clear();
    if (body.type != JsonVal::Object) {
        details.push_back(make_field_error({}, "body must be a JSON object", "model_type"));
        return false;
    }

    static constexpr std::array<std::string_view, 7> kTopFields = {
        "model", "state", "questions", "temperature", "timeout", "priority", "x_priority",
    };
    detail::check_unsupported_fields(body, {}, kTopFields, /*ignore_null=*/true, details);

    const JsonVal* model_v = proto::jget(body, "model");
    if (!model_v || model_v->type == JsonVal::Null) {
        details.push_back(make_field_error({"model"}, "field required", "missing"));
    } else if (model_v->type != JsonVal::String || model_v->str.empty()) {
        details.push_back(make_field_error({"model"}, "model must be a non-empty string"));
    } else if (!served_model.empty() && model_v->str != served_model) {
        details.push_back(make_field_error({"model"}, "model " + model_v->str + " is not served by this endpoint"));
    } else {
        out.model = model_v->str;
    }

    const JsonVal* state_v = proto::jget(body, "state");
    if (!state_v || state_v->type == JsonVal::Null) {
        details.push_back(make_field_error({"state"}, "field required", "missing"));
    } else if (!is_structured_or_string(*state_v)) {
        details.push_back(make_field_error({"state"}, "state must be a string, object, or array"));
    } else {
        std::string reason;
        if (!check_finite_and_depth(*state_v, 0, reason)) {
            details.push_back(make_field_error({"state"}, "state " + reason));
        } else {
            out.state = *state_v;
        }
    }

    const JsonVal* qs_v = proto::jget(body, "questions");
    if (!qs_v || qs_v->type == JsonVal::Null) {
        details.push_back(make_field_error({"questions"}, "field required", "missing"));
    } else if (qs_v->type != JsonVal::Object || qs_v->obj.empty()) {
        details.push_back(make_field_error({"questions"}, "questions must be a nonempty object"));
    } else if (qs_v->obj.size() > kMaxQuestions) {
        details.push_back(make_field_error(
            {"questions"}, "questions must contain at most " + std::to_string(kMaxQuestions) + " entries"));
    } else {
        const auto qids = ordered_keys(*qs_v);
        out.questions.reserve(qids.size());
        for (const auto& qid : qids) {
            QuestionSpec spec;
            if (detail::validate_question(qid, qs_v->obj.at(qid), spec, details)) {
                out.questions.push_back(std::move(spec));
            }
        }
    }

    if (const JsonVal* temp_v = proto::jget(body, "temperature"); temp_v && temp_v->type != JsonVal::Null) {
        if (temp_v->type != JsonVal::Number || !std::isfinite(temp_v->num)) {
            details.push_back(make_field_error({"temperature"}, "temperature must be a finite number"));
        }
    }
    if (const JsonVal* to_v = proto::jget(body, "timeout"); to_v && to_v->type != JsonVal::Null) {
        if (to_v->type != JsonVal::Number || !std::isfinite(to_v->num) || !(to_v->num > 0.0)) {
            details.push_back(make_field_error({"timeout"}, "timeout must be a positive finite number"));
        } else {
            out.has_timeout = true;
            out.timeout_seconds = to_v->num;
        }
    }
    if (const JsonVal* pri_v = proto::jget(body, "priority"); pri_v && pri_v->type != JsonVal::Null) {
        std::string perr;
        if (!detail::parse_priority_field(*pri_v, out.priority_weight, perr)) {
            details.push_back(make_field_error({"priority"}, perr));
        }
    }
    if (const JsonVal* xpri_v = proto::jget(body, "x_priority"); xpri_v && xpri_v->type != JsonVal::Null) {
        std::string perr;
        if (!proto::parse_priority_weight(body, out.priority_weight, perr)) {
            details.push_back(make_field_error({"x_priority"}, perr));
        }
    }
    return details.empty();
}

// ---- single-token answer slots & prompt encoding ---------------------------------------------

inline std::vector<Slot> build_slot_labels(const Tokenizer& tok) {
    std::vector<Slot> slots;
    if (!tok.is_loaded()) return slots;
    slots.reserve(kMaxOptions);

    auto try_label = [&](const std::string& label) -> bool {
        const auto enc = tok.encode(label, /*add_bos=*/false, /*allow_special=*/false);
        int32_t id = -1;
        if (enc.size() == 1 && enc[0] >= 0 && !tok.is_special_token(enc[0]) &&
            tok.decode_token_raw(enc[0], /*skip_special=*/false) == label) {
            id = enc[0];
        } else if (tok.mode() == Tokenizer::Mode::MetaspaceFirst) {
            const int32_t direct = tok.token_to_id(label);
            if (direct >= 0 && !tok.is_special_token(direct) &&
                tok.decode_token_raw(direct, /*skip_special=*/false) == label) {
                id = direct;
            }
        }
        if (id < 0) return false;
        slots.push_back(Slot{label, id});
        return slots.size() >= kMaxOptions;
    };

    for (char c0 = 'A'; c0 <= 'Z'; ++c0) {
        if (try_label(std::string(1, c0))) return slots;
    }
    for (char c0 = 'A'; c0 <= 'Z'; ++c0) {
        for (char c1 = 'A'; c1 <= 'Z'; ++c1) {
            if (try_label(std::string{c0, c1})) return slots;
        }
    }
    for (char c0 = 'A'; c0 <= 'Z'; ++c0) {
        for (char c1 = 'A'; c1 <= 'Z'; ++c1) {
            for (char c2 = 'A'; c2 <= 'Z'; ++c2) {
                if (try_label(std::string{c0, c1, c2})) return slots;
            }
        }
    }
    return slots;
}

inline std::string build_user_payload(const JsonVal& state, const QuestionSpec& spec,
                                      std::span<const Slot> chosen_slots) {
    std::string out = "{\"evidence\": " + json_stringify_py_ordered(state);
    if (spec.has_instructions) out += ", \"criterion\": " + json_stringify_py_ordered(spec.instructions);
    out += ", \"options\": [";
    for (size_t i = 0; i < spec.labels.size(); ++i) {
        if (i) out += ", ";
        out += "{\"slot\": " + json_escape(chosen_slots[i].label) +
               ", \"label\": " + json_escape(spec.labels[i]) +
               ", \"description\": " + json_stringify_py_ordered(spec.descriptions[i]) + "}";
    }
    return out + "]}";
}

inline bool encode_question_prompt(const Tokenizer& tok, const std::string& model_family,
                                   const JsonVal& state, const QuestionSpec& spec,
                                   std::span<const Slot> chosen_slots,
                                   std::vector<int32_t>& out_ids, int& out_sys_prefix,
                                   std::string& err, Tokenizer::ChatReuse* reuse = nullptr) {
    std::vector<ChatMessage> msgs = {
        ChatMessage{"system", kSystemPrompt},
        ChatMessage{"user", build_user_payload(state, spec, chosen_slots)},
    };
    ChatTemplateOptions opt;
    opt.add_generation_prompt = true;
    opt.enable_thinking = false;
    opt.effort = ThinkEffort::Off;

    try {
        out_ids = tok.encode_chat_with_prefix(model_family, msgs, opt, /*prefix_msg_count=*/1,
                                              &out_sys_prefix, reuse);
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }

    // Inkling-2's template ends at <|end_message|>; close an empty thinking block and open text.
    if (model_family == "inkling2" || model_family == "inkling2_loop") {
        const int32_t msg_model = tok.token_to_id("<|message_model|>");
        const int32_t think_tok = tok.token_to_id("<|content_thinking|>");
        const int32_t end_msg = tok.token_to_id("<|end_message|>");
        const int32_t text_tok = tok.token_to_id("<|content_text|>");
        if (msg_model >= 0 && text_tok >= 0) {
            if (think_tok >= 0 && end_msg >= 0) {
                out_ids.insert(out_ids.end(), {msg_model, think_tok, end_msg});
            }
            out_ids.insert(out_ids.end(), {msg_model, text_tok});
        }
    }
    if (out_ids.empty()) { err = "the tokenizer produced an empty prompt"; return false; }
    return true;
}

inline bool verify_prompt_slots(const Tokenizer& tok, std::span<const int32_t> prompt_ids,
                                std::span<const Slot> chosen_slots,
                                const std::function<bool()>& check_abort,
                                bool& aborted, std::string& err) {
    aborted = false;
    if (prompt_ids.empty()) { err = "the tokenizer produced an empty prompt"; return false; }

    size_t tail_start = prompt_ids.size();
    for (size_t i = prompt_ids.size(); i-- > 0;) {
        if (tok.is_special_token(prompt_ids[i])) { tail_start = i; break; }
    }
    const bool has_special_tail = tail_start < prompt_ids.size();
    if (!has_special_tail) tail_start = (prompt_ids.size() > 16) ? (prompt_ids.size() - 16) : 0;

    auto build_tail_text = [&](size_t from) {
        std::string text;
        for (size_t i = from; i < prompt_ids.size(); ++i) text += tok.decode_token_raw(prompt_ids[i], false);
        return text;
    };

    std::vector<int32_t> tail_ids(prompt_ids.begin() + (ptrdiff_t)tail_start, prompt_ids.end());
    std::string tail_text = build_tail_text(tail_start);
    const bool allow_special = has_special_tail;
    if (tok.encode(tail_text, /*add_bos=*/false, allow_special) != tail_ids && tail_start > 0 && !has_special_tail) {
        tail_ids.assign(prompt_ids.begin(), prompt_ids.end());
        tail_text = build_tail_text(0);
    }

    for (const auto& slot : chosen_slots) {
        if (check_abort && check_abort()) { aborted = true; return false; }
        const auto combined = tok.encode(tail_text + slot.label, /*add_bos=*/false, allow_special);
        if (combined.size() != tail_ids.size() + 1 ||
            !std::equal(tail_ids.begin(), tail_ids.end(), combined.begin()) ||
            combined.back() != slot.token_id) {
            err = "answer boundary changes tokenization for slot '" + slot.label + "'";
            return false;
        }
    }
    return true;
}

inline int shared_batch_prefix_tokens(std::span<const PreparedQuestion> prepared) {
    size_t count = 0, lcp = 0, min_len = std::numeric_limits<size_t>::max();
    const std::vector<int32_t>* first = nullptr;
    for (const auto& pq : prepared) {
        if (!pq.needs_inference) continue;
        ++count;
        min_len = std::min(min_len, pq.prompt_ids.size());
        if (!first) {
            first = &pq.prompt_ids;
            lcp = first->size();
        } else {
            const size_t n = std::min(lcp, pq.prompt_ids.size());
            size_t k = 0;
            while (k < n && (*first)[k] == pq.prompt_ids[k]) ++k;
            lcp = k;
        }
    }
    return (count < 2 || min_len <= 1) ? 0 : static_cast<int>(std::min(lcp, min_len - 1));
}

inline bool prepare_batch(const Tokenizer& tok, const std::string& model_family,
                          const ParsedRequest& req, std::span<const Slot> all_slots,
                          int effective_max_seq, std::vector<PreparedQuestion>& out_prepared,
                          PrepareError& err,
                          const std::function<bool()>& check_timeout = {},
                          const std::function<bool()>& check_disconnect = {}) {
    out_prepared.clear();
    out_prepared.reserve(req.questions.size());
    err = PrepareError{};

    size_t total_tokens = 0;
    Tokenizer::ChatEncoding prev_enc;
    bool has_prev_enc = false;

    for (const auto& spec : req.questions) {
        if (check_timeout && check_timeout()) {
            err = {PrepareErrorKind::Timeout504, "request timed out", "request_timeout", 0, 0, {}};
            return false;
        }
        if (check_disconnect && check_disconnect()) {
            err.kind = PrepareErrorKind::Disconnected;
            return false;
        }

        PreparedQuestion pq;
        pq.spec = spec;
        if (spec.labels.size() <= 1) {
            out_prepared.push_back(std::move(pq));
            continue;
        }
        if (spec.labels.size() > all_slots.size()) {
            err.kind = PrepareErrorKind::Validation422;
            err.details.push_back(make_field_error(
                {"questions", spec.id, "criteria"},
                "the served tokenizer supports " + std::to_string(all_slots.size()) +
                    " answer slots; " + std::to_string(spec.labels.size()) + " were requested"));
            return false;
        }

        const auto chosen = all_slots.first(spec.labels.size());
        Tokenizer::ChatEncoding next_enc;
        Tokenizer::ChatReuse reuse{has_prev_enc ? &prev_enc : nullptr, &next_enc, 0, 4u << 20};
        std::string encode_err;
        if (!encode_question_prompt(tok, model_family, req.state, spec, chosen,
                                    pq.prompt_ids, pq.system_prefix_tokens, encode_err, &reuse)) {
            err = {PrepareErrorKind::Render400, "question prompt could not be rendered: " + encode_err,
                   "invalid_request_error", 0, 0, {}};
            return false;
        }
        if (!next_enc.empty()) { prev_enc = std::move(next_enc); has_prev_enc = true; }

        if (effective_max_seq > 0 && static_cast<int>(pq.prompt_ids.size()) >= effective_max_seq) {
            err.kind = PrepareErrorKind::ContextLength400;
            err.prompt_tokens = static_cast<int>(pq.prompt_ids.size());
            err.context_limit = effective_max_seq - 1;
            err.code = "context_length_exceeded";
            err.message = "prompt exceeds the context window: " + std::to_string(err.prompt_tokens) +
                          " tokens > " + std::to_string(err.context_limit) + " maximum input tokens";
            return false;
        }
        if (total_tokens + pq.prompt_ids.size() > kMaxTotalTokens) {
            err.kind = PrepareErrorKind::Validation422;
            err.details.push_back(make_field_error(
                {"questions", spec.id},
                "total prepared question tokens exceed " + std::to_string(kMaxTotalTokens)));
            return false;
        }
        total_tokens += pq.prompt_ids.size();

        bool aborted = false;
        std::string slot_err;
        auto check_abort = [&]() {
            return (check_timeout && check_timeout()) || (check_disconnect && check_disconnect());
        };
        if (!verify_prompt_slots(tok, pq.prompt_ids, chosen, check_abort, aborted, slot_err)) {
            if (aborted) {
                err = (check_timeout && check_timeout())
                    ? PrepareError{PrepareErrorKind::Timeout504, "request timed out", "request_timeout", 0, 0, {}}
                    : PrepareError{PrepareErrorKind::Disconnected, {}, {}, 0, 0, {}};
            } else {
                err = {PrepareErrorKind::Unsupported500, slot_err, "scoring_unsupported", 0, 0, {}};
            }
            return false;
        }

        pq.needs_inference = true;
        pq.slot_token_ids.reserve(chosen.size());
        for (const auto& s : chosen) pq.slot_token_ids.push_back(s.token_id);
        out_prepared.push_back(std::move(pq));
    }

    const int shared_prefix = shared_batch_prefix_tokens(out_prepared);
    if (shared_prefix > 0) {
        for (auto& pq : out_prepared) {
            if (pq.needs_inference && shared_prefix > pq.system_prefix_tokens &&
                shared_prefix < static_cast<int>(pq.prompt_ids.size())) {
                pq.system_prefix_tokens = shared_prefix;
            }
        }
    }
    return true;
}

// ---- probability math & response formatting --------------------------------------------------

inline bool softmax(std::span<const double> logits, std::vector<double>& probs) {
    probs.clear();
    if (logits.size() < 2) return false;
    double mx = -std::numeric_limits<double>::infinity();
    for (double v : logits) {
        if (!std::isfinite(v)) return false;
        if (v > mx) mx = v;
    }
    probs.resize(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(logits[i] - mx);
        sum += probs[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) { probs.clear(); return false; }
    for (double& p : probs) p /= sum;
    return true;
}

// 1 - H(p) / log(K) in [0, 1]: distribution concentration (not calibrated decision confidence).
inline double concentration(std::span<const double> probs) {
    if (probs.size() < 2) return 1.0;
    double entropy = 0.0;
    for (double p : probs) {
        if (p > 0.0) entropy -= p * std::log(p);
    }
    const double denom = std::log(static_cast<double>(probs.size()));
    return (denom > 0.0) ? std::clamp(1.0 - entropy / denom, 0.0, 1.0) : 1.0;
}

inline std::string format_answer_json(const QuestionSpec& spec, std::span<const double> probs) {
    if (spec.kind == QuestionKind::Noul) {
        return "{\"type\":\"noul\",\"noul\":" + format_double(probs.empty() ? 0.0 : probs[0]) + "}";
    }
    std::string probs_json = "{";
    for (size_t i = 0; i < spec.labels.size(); ++i) {
        if (i) probs_json.push_back(',');
        probs_json += json_escape(spec.labels[i]) + ":" + format_double(probs[i]);
    }
    probs_json.push_back('}');
    const double conf = concentration(probs);

    if (spec.kind == QuestionKind::Choice) {
        size_t best_idx = 0;
        for (size_t i = 1; i < probs.size(); ++i) {
            if (probs[i] > probs[best_idx]) best_idx = i;
        }
        return "{\"type\":\"choice\",\"choice\":" + json_escape(spec.labels[best_idx]) +
               ",\"probabilities\":" + probs_json +
               ",\"confidence\":" + format_double(conf) + "}";
    }

    double weighted_score = 0.0;
    std::string legend_json = "{";
    for (size_t i = 0; i < spec.labels.size(); ++i) {
        weighted_score += static_cast<double>(i) * probs[i];
        if (i) legend_json.push_back(',');
        legend_json += json_escape(spec.labels[i]) + ":" + json_stringify_ordered(spec.descriptions[i]);
    }
    legend_json.push_back('}');
    return "{\"type\":\"score\",\"score\":" + format_double(weighted_score) +
           ",\"legend\":" + legend_json +
           ",\"probabilities\":" + probs_json +
           ",\"confidence\":" + format_double(conf) + "}";
}

inline std::string format_response_json(const std::string& model,
                                        std::span<const std::pair<std::string, std::string>> answers,
                                        int64_t input_tokens) {
    std::string out = "{\"model\":" + json_escape(model) + ",\"answers\":{";
    for (size_t i = 0; i < answers.size(); ++i) {
        if (i) out.push_back(',');
        out += json_escape(answers[i].first) + ":" + answers[i].second;
    }
    return out + "},\"usage\":{\"input_tokens\":" + std::to_string(input_tokens) + ",\"output_tokens\":0}}";
}

} // namespace xe2::systemone

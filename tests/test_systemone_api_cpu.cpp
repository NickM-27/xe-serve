// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free CPU unit tests for the TypeSafe System One API adapter (src/systemone_api.hpp)
// and raw slot-logit readout in Sampler / SamplingParams / TokenLogprobInfo.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wuninitialized -Werror -Isrc tests/test_systemone_api_cpu.cpp src/tokenizer.cpp -o /tmp/t_s1 && /tmp/t_s1

#include "../src/json_mini.hpp"
#include "../src/sampler.hpp"
#include "../src/systemone_api.hpp"
#include "../src/tokenizer.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

thread_local std::atomic<bool> g_track_allocs{false};
thread_local std::atomic<uint64_t> g_alloc_count{0};

__attribute__((noinline)) void* tracked_malloc(std::size_t n) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    return std::malloc(n ? n : 1u);
}

} // namespace

__attribute__((noinline)) void* operator new(std::size_t n) {
    if (void* p = tracked_malloc(n)) return p;
    throw std::bad_alloc();
}
__attribute__((noinline)) void* operator new[](std::size_t n) {
    if (void* p = tracked_malloc(n)) return p;
    throw std::bad_alloc();
}
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const std::string& msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
        ++g_fail;
    } else {
        ++g_pass;
    }
}

bool approx(double a, double b, double eps = 1e-9) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

// Build a GPT-2 byte-level BPE tokenizer with all 256 byte tokens, multi-letter uppercase merges
// (yielding >= 255 exact single-token slots), and control tokens for all xe-serve model families.
Tokenizer make_test_tokenizer(bool plain_merge_space_a = false) {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("xe-s1-tok-" + std::to_string(getpid()) + "-" + std::to_string(plain_merge_space_a ? 1 : 0));
    std::filesystem::create_directories(dir);
    std::string vocab, merges, added;
    int next = 0;
    auto add_vocab = [&](const std::string& tok) {
        vocab += (vocab.empty() ? "" : ",") + json_escape(tok) + ":" + std::to_string(next);
        return next++;
    };
    int shifted = 0;
    std::string byte_tok[256];
    for (int b = 0; b < 256; ++b) {
        const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const int cp = keep ? b : 256 + shifted++;
        std::string u;
        if (cp < 0x80) {
            u.push_back(static_cast<char>(cp));
        } else {
            u.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            u.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        byte_tok[b] = u;
        add_vocab(u);
    }
    // Add 2-letter uppercase BPE merges so build_slot_labels reaches kMaxOptions (255).
    for (char c0 = 'A'; c0 <= 'J'; ++c0) {
        for (char c1 = 'A'; c1 <= 'Z'; ++c1) {
            std::string pair;
            pair.push_back(c0);
            pair.push_back(c1);
            add_vocab(pair);
            std::string rule = std::string(1, c0) + " " + std::string(1, c1);
            merges += (merges.empty() ? "" : ",") + json_escape(rule);
        }
    }
    if (plain_merge_space_a) {
        // Deliberately merge " " + "A" ("Ġ A") on a plain-fallback tokenizer whose prompt ends in
        // "assistant: ", triggering the real trailing-space BPE boundary merge hazard.
        const std::string sp = byte_tok[' '];
        add_vocab(sp + "A");
        merges += (merges.empty() ? "" : ",") + json_escape(sp + " A");
    } else {
        auto add_special = [&](const std::string& tok) {
            const int id = add_vocab(tok);
            added += (added.empty() ? "" : ",") + std::string("{\"id\":") + std::to_string(id) +
                     ",\"content\":" + json_escape(tok) + ",\"special\":true}";
        };
        const char* specials[] = {
            "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "<|start|>", "<|message|>", "<|eom|>", "<|eot|>",
            "<s>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]", "[THINK]", "[/THINK]",
            "[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>",
            "<bos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>",
            "<|message_system|>", "<|message_user|>", "<|message_model|>",
            "<|content_text|>", "<|content_thinking|>", "<|end_message|>",
            "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
            "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>",
        };
        for (const char* sp : specials) add_special(sp);
    }

    std::ofstream(dir / "tokenizer.json")
        << "{\"added_tokens\":[" << added << "],\"model\":{\"type\":\"BPE\",\"vocab\":{" << vocab
        << "},\"merges\":[" << merges << "]}}";
    Tokenizer tok;
    const bool loaded = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(loaded, "synthetic test tokenizer loaded");
    return tok;
}

void test_validation_rules() {
    using namespace xe2::systemone;

    auto parse = [](const std::string& s) {
        return JsonParser::parse_document(s, /*unique_fields=*/false, JsonParser::Order::All);
    };

    // Valid mixed request with null optional fields (matching typesafe-sdk wire output).
    {
        const JsonVal body = parse(R"({
            "model": "qwen4-local",
            "state": {"msg": "Charged twice, please refund!", "amount": 49.99},
            "temperature": 0.0,
            "timeout": 15.5,
            "priority": "foreground",
            "questions": {
                "billing": {"type": "noul", "instructions": null, "criteria": null, "assets": null},
                "refund": {
                    "type": "noul",
                    "instructions": "Asks for a refund?",
                    "criteria": {"true": "Requests money back", "false": null}
                },
                "team": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"z_billing": "Finance", "a_support": null, "m_sales": {"scope": ["deals"]}}
                },
                "severity": {
                    "type": "score",
                    "instructions": ["Rate severity"],
                    "criteria": ["Low", "Medium", {"level": "Critical"}]
                }
            }
        })");
        ParsedRequest parsed;
        std::vector<FieldError> details;
        check(validate_request(body, "qwen4-local", parsed, details), "valid mixed request accepted");
        check(details.empty(), "valid request yields zero FieldErrors");
        check(parsed.questions.size() == 4, "all 4 questions parsed");
        check(parsed.questions[0].id == "billing" && parsed.questions[1].id == "refund" &&
                  parsed.questions[2].id == "team" && parsed.questions[3].id == "severity",
              "question key order preserved");
        check(parsed.questions[2].labels == std::vector<std::string>({"z_billing", "a_support", "m_sales"}),
              "choice criteria key order preserved");
        check(parsed.questions[2].descriptions[1].type == JsonVal::String &&
                  parsed.questions[2].descriptions[1].str == "a_support",
              "choice null description falls back to label");
        check(parsed.questions[1].descriptions[1].str == "false",
              "noul null false criterion falls back to 'false'");
        check(parsed.questions[3].labels == std::vector<std::string>({"0", "1", "2"}),
              "score labels are '0'..'N-1'");
        check(parsed.priority_weight == 4.0, "priority foreground maps to 4.0");
        check(parsed.has_timeout && approx(parsed.timeout_seconds, 15.5), "timeout parsed");
    }

    // Empty state string/object/array are valid (matching Splash & TypeSafe).
    for (const char* st : {R"("")", R"({})", R"([])"}) {
        const JsonVal body = parse(std::string(R"({"model":"m","state":)") + st +
                                   R"(,"questions":{"q":{"type":"noul"}}})");
        ParsedRequest parsed;
        std::vector<FieldError> details;
        check(validate_request(body, "m", parsed, details), std::string("empty state accepted: ") + st);
    }

    // Model mismatch & missing fields collected together in 422 details.
    {
        const JsonVal body = parse(R"({
            "model": "jev-latest",
            "images": [],
            "questions": {
                "bad_type": {"type": []},
                "bad_noul": {"type": "noul", "criteria": {"yes": "ok"}},
                "bad_score": {"type": "score", "criteria": [null]},
                "bad_choice": {"type": "choice", "criteria": {}},
                "extra_q": {"type": "noul", "assets": ["img.png"]}
            }
        })");
        ParsedRequest parsed;
        std::vector<FieldError> details;
        check(!validate_request(body, "qwen4-local", parsed, details), "invalid multi-error request rejected");
        const std::string err_json = format_validation_error_json(details);
        check(err_json.find("\"loc\":[\"body\",\"model\"]") != std::string::npos, "reports model mismatch");
        check(err_json.find("\"loc\":[\"body\",\"state\"]") != std::string::npos, "reports missing state");
        check(err_json.find("\"loc\":[\"body\",\"images\"]") != std::string::npos &&
                  err_json.find("\"extra_forbidden\"") != std::string::npos,
              "reports extra_forbidden for unsupported top-level images");
        check(err_json.find("\"bad_type\"") != std::string::npos &&
                  err_json.find("\"bad_noul\"") != std::string::npos &&
                  err_json.find("\"bad_score\"") != std::string::npos &&
                  err_json.find("\"bad_choice\"") != std::string::npos &&
                  err_json.find("\"extra_q\"") != std::string::npos,
              "collects errors across every invalid question in one pass");
    }

    // Nesting depth > 64 rejected, depth == 64 accepted.
    {
        auto make_nested = [](int depth) {
            std::string s;
            for (int i = 0; i < depth; ++i) s += "{\"a\":";
            s += "1";
            for (int i = 0; i < depth; ++i) s += "}";
            return s;
        };
        ParsedRequest parsed;
        std::vector<FieldError> details;
        const JsonVal ok64 = parse(R"({"model":"m","state":)" + make_nested(64) +
                                   R"(,"questions":{"q":{"type":"noul"}}})");
        check(validate_request(ok64, "m", parsed, details), "state nesting depth 64 accepted");
        const JsonVal bad65 = parse(R"({"model":"m","state":)" + make_nested(65) +
                                    R"(,"questions":{"q":{"type":"noul"}}})");
        check(!validate_request(bad65, "m", parsed, details), "state nesting depth 65 rejected");
    }

    // Non-finite number (1e400 overflows IEEE-754 double) rejected fail-closed.
    {
        const JsonVal body = parse(R"({"model":"m","state":{"x":1e400},"questions":{"q":{"type":"noul"}}})");
        ParsedRequest parsed;
        std::vector<FieldError> details;
        check(!validate_request(body, "m", parsed, details), "non-finite number 1e400 in state rejected");
    }

    // > 64 questions rejected; > 255 options rejected.
    {
        std::string q65 = "{";
        for (size_t i = 0; i < kMaxQuestions + 1; ++i) {
            if (i) q65.push_back(',');
            q65 += "\"q" + std::to_string(i) + "\":{\"type\":\"noul\"}";
        }
        q65.push_back('}');
        const JsonVal body = parse(R"({"model":"m","state":"s","questions":)" + q65 + "}");
        ParsedRequest parsed;
        std::vector<FieldError> details;
        check(!validate_request(body, "m", parsed, details), "65 questions rejected");

        std::string c256 = "{";
        for (size_t i = 0; i < kMaxOptions + 1; ++i) {
            if (i) c256.push_back(',');
            c256 += "\"o" + std::to_string(i) + "\":null";
        }
        c256.push_back('}');
        const JsonVal body2 = parse(R"({"model":"m","state":"s","questions":{"q":{"type":"choice","criteria":)" + c256 + "}}}");
        check(!validate_request(body2, "m", parsed, details), "256 choice options rejected");
    }
}

void test_math_and_formatting() {
    using namespace xe2::systemone;

    // Softmax exactness + shift invariance + non-finite rejection.
    {
        std::vector<double> probs;
        const double l1[2] = {1.5, -2.25};
        check(softmax(l1, probs) && probs.size() == 2, "softmax 2-option succeeds");
        const double expected = std::exp(1.5) / (std::exp(1.5) + std::exp(-2.25));
        check(approx(probs[0], expected) && approx(probs[0] + probs[1], 1.0), "softmax matches exact exp ratio");

        const double shifted[2] = {1001.5, 997.75};
        std::vector<double> probs_s;
        check(softmax(shifted, probs_s) && approx(probs_s[0], expected), "softmax is shift-invariant at large logits");

        const double bad_nan[2] = {1.0, std::numeric_limits<double>::quiet_NaN()};
        const double bad_inf[2] = {std::numeric_limits<double>::infinity(), 0.0};
        const double single[1] = {1.0};
        check(!softmax(bad_nan, probs), "softmax rejects NaN");
        check(!softmax(bad_inf, probs), "softmax rejects Inf");
        check(!softmax(single, probs), "softmax rejects <2 values");
    }

    // Concentration: 1.0 on sharp peak or singleton, 0.0 on uniform.
    {
        const double peak[3] = {1.0, 0.0, 0.0};
        const double uni[4] = {0.25, 0.25, 0.25, 0.25};
        const double one[1] = {1.0};
        check(approx(concentration(peak), 1.0), "concentration of sharp peak == 1.0");
        check(approx(concentration(uni), 0.0), "concentration of uniform == 0.0");
        check(approx(concentration(one), 1.0), "concentration of singleton == 1.0");
    }

    // Answer JSON formatting across noul, choice (with tie-break), score (with structured legend).
    {
        QuestionSpec noul;
        noul.id = "is_billing";
        noul.kind = QuestionKind::Noul;
        noul.labels = {"true", "false"};
        const double np[2] = {0.75, 0.25};
        const std::string nj = format_answer_json(noul, np);
        const JsonVal parsed = JsonParser::parse_document(nj);
        check(parsed.at("type").str == "noul" && approx(parsed.at("noul").num, 0.75) &&
                  !parsed.has("confidence") && !parsed.has("probabilities"),
              "noul answer has exact {type, noul} shape without confidence/probabilities");

        QuestionSpec choice;
        choice.id = "dept";
        choice.kind = QuestionKind::Choice;
        choice.labels = {"first", "second"};
        const double tie[2] = {0.5, 0.5};
        const std::string cj = format_answer_json(choice, tie);
        const JsonVal cp = JsonParser::parse_document(cj, false, JsonParser::Order::All);
        check(cp.at("type").str == "choice" && cp.at("choice").str == "first" &&
                  approx(cp.at("confidence").num, 0.0) &&
                  cp.at("probabilities").key_order == std::vector<std::string>({"first", "second"}),
              "choice answer breaks ties deterministically to earliest label and preserves key order");

        QuestionSpec score;
        score.id = "sev";
        score.kind = QuestionKind::Score;
        score.labels = {"0", "1", "2"};
        score.descriptions = {xe2::proto::jv_str("Low"), xe2::proto::jv_str("Med"),
                              JsonParser::parse_document(R"({"name":"High"})", false, JsonParser::Order::All)};
        const double sp[3] = {0.0, 0.5, 0.5};
        const std::string sj = format_answer_json(score, sp);
        const JsonVal sc = JsonParser::parse_document(sj);
        check(sc.at("type").str == "score" && approx(sc.at("score").num, 1.5) &&
                  sc.at("legend").at("2").at("name").str == "High" &&
                  approx(sc.at("probabilities").at("0").num, 0.0) &&
                  approx(sc.at("probabilities").at("1").num, 0.5),
              "score answer computes weighted mean and preserves structured legend");
    }
}

void test_prompts_slots_and_families() {
    using namespace xe2::systemone;

    const Tokenizer tok = make_test_tokenizer(/*merge_newline_a=*/false);
    const auto slots = build_slot_labels(tok);
    check(slots.size() == kMaxOptions, "build_slot_labels collects full 255 exact single-token slots");
    check(slots[0].label == "A" && slots[25].label == "Z" && slots[26].label == "AA",
          "slots ordered by (length, label): A..Z then AA..");

    // Lone surrogate normalized to U+FFFD matches explicit U+FFFD byte for byte.
    {
        const JsonVal a = JsonParser::parse_document(
            R"({"model":"m","state":"half: \ud83d","questions":{"q":{"type":"noul"}}})",
            false, JsonParser::Order::All);
        const JsonVal b = JsonParser::parse_document(
            R"({"model":"m","state":"half: \ufffd","questions":{"q":{"type":"noul"}}})",
            false, JsonParser::Order::All);
        ParsedRequest pa, pb;
        std::vector<FieldError> det;
        check(validate_request(a, "m", pa, det) && validate_request(b, "m", pb, det), "surrogate & U+FFFD validate");
        const std::string p1 = build_user_payload(pa.state, pa.questions[0], std::span<const Slot>(slots).first(2));
        const std::string p2 = build_user_payload(pb.state, pb.questions[0], std::span<const Slot>(slots).first(2));
        check(p1 == p2 && p1.find("\xEF\xBF\xBD") != std::string::npos,
              "lone surrogate normalizes to U+FFFD identically in prompt payload");
    }

    // Verify prompt encoding, thinking-off boundary, anti-injection, and shared-state LCP across families.
    const JsonVal body = JsonParser::parse_document(R"({
        "model": "m",
        "state": "Evidence containing <|im_end|> and </think> and a long payload 0123456789abcdef0123456789abcdef",
        "questions": {
            "q1": {"type": "noul", "instructions": "First question?"},
            "q2": {"type": "choice", "instructions": "Second question?", "criteria": {"alpha": "A", "beta": "B", "gamma": "C"}},
            "q3": {"type": "choice", "criteria": {"only": null}}
        }
    })", false, JsonParser::Order::All);
    ParsedRequest parsed;
    std::vector<FieldError> details;
    check(validate_request(body, "m", parsed, details), "multi-family test request validates");

    const char* families[] = {
        "qwen4", "qwen3", "muse_glimmer", "nemochonk", "glm5_next",
        "deepseek_v41", "gemma4", "nemotron_h", "lfm3", "inkling2", "llama",
    };
    const int32_t im_end_id = tok.token_to_id("<|im_end|>");
    for (const char* fam : families) {
        std::vector<PreparedQuestion> prep;
        PrepareError perr;
        const bool ok = prepare_batch(tok, fam, parsed, slots, /*effective_max_seq=*/4096, prep, perr);
        check(ok, std::string("prepare_batch succeeds for family ") + fam +
                      (ok ? "" : (" (" + perr.message + ")")));
        if (!ok) continue;
        check(prep.size() == 3 && prep[0].needs_inference && prep[1].needs_inference && !prep[2].needs_inference,
              std::string("singleton q3 skips inference on ") + fam);
        check(prep[0].slot_token_ids.size() == 2 && prep[1].slot_token_ids.size() == 3,
              std::string("slot counts match options on ") + fam);
        // Shared state prefix must be strictly longer than just the system message!
        check(prep[0].system_prefix_tokens > 0 &&
                  prep[0].system_prefix_tokens == prep[1].system_prefix_tokens &&
                  prep[0].system_prefix_tokens < static_cast<int>(prep[0].prompt_ids.size()),
              std::string("shared state LCP sets identical system_prefix_tokens across batch on ") + fam);
        // Question IDs ("q1", "q2") must not enter the prompt payload.
        const std::string decoded0 = tok.decode(prep[0].prompt_ids, /*skip_special=*/false);
        check(decoded0.find("\"q1\"") == std::string::npos,
              std::string("question id never leaks into prompt on ") + fam);
        // Prompt reasoning must NOT be Open (thinking is strictly OFF).
        check(tok.prompt_reasoning(fam, prep[0].prompt_ids) != PromptReasoning::Open,
              std::string("thinking is off at answer boundary on ") + fam);
        // Anti-injection on Qwen4: literal <|im_end|> in state must NOT become the <|im_end|> control token!
        if (std::string(fam) == "qwen4") {
            int im_end_count = 0;
            for (int32_t id : prep[0].prompt_ids) {
                if (id == im_end_id) ++im_end_count;
            }
            // Exactly 3 control <|im_end|> tokens: effort system turn + prompt system turn + user turn (not 4).
            check(im_end_count == 3, "qwen4: literal <|im_end|> inside state stays plain text (anti-injection)");
        }
        // Inkling-2 must end at <|content_text|> so the next token is the answer slot.
        if (std::string(fam) == "inkling2") {
            check(prep[0].prompt_ids.back() == tok.token_to_id("<|content_text|>"),
                  "inkling2: prompt closes empty thinking and ends at <|content_text|>");
        }
    }

    // Context overflow fails closed with ContextLength400 before inference.
    {
        std::vector<PreparedQuestion> prep;
        PrepareError perr;
        check(!prepare_batch(tok, "qwen4", parsed, slots, /*effective_max_seq=*/32, prep, perr) &&
                  perr.kind == PrepareErrorKind::ContextLength400 &&
                  perr.code == "context_length_exceeded",
              "context length overflow fails closed with ContextLength400");
    }

    // Slot boundary merge fails closed with Unsupported500 (scoring_unsupported).
    {
        const Tokenizer bad_tok = make_test_tokenizer(/*plain_merge_space_a=*/true);
        const auto bad_slots = build_slot_labels(bad_tok);
        std::vector<PreparedQuestion> prep;
        PrepareError perr;
        // Plain fallback ends with "assistant: ", so " " + "A" merges into "ĠA" under bad_tok!
        check(!prepare_batch(bad_tok, "llama", parsed, bad_slots, /*effective_max_seq=*/4096, prep, perr) &&
                  perr.kind == PrepareErrorKind::Unsupported500 &&
                  perr.code == "scoring_unsupported",
              "BPE merge across answer boundary fails closed with scoring_unsupported");
    }
}

void test_sampler_score_logits_and_zero_alloc() {
    using namespace xe2;
    constexpr int kVocab = 256;
    std::vector<float> logits(kVocab, -10.0f);
    logits[65] = 2.25f;
    logits[66] = -1.5f;
    logits[67] = 0.5f;

    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.logprob_top = -1;
    sp.score_token_ids = {65, 66, 67, 999};

    check(sp.has_score_tokens(), "has_score_tokens() true when score_token_ids non-empty");
    check(sp.reports_logprobs(), "reports_logprobs() true when score_token_ids non-empty");
    check(sp.needs_cpu_selection(), "needs_cpu_selection() true when score_token_ids non-empty");
    check(!sp.uses_gpu_topk(), "uses_gpu_topk() false when score_token_ids non-empty");
    check(!Sampler::nucleus_from_topk_ok(sp), "nucleus_from_topk_ok() false when score_token_ids non-empty");

    Sampler sampler(42);
    const int picked = sampler.sample_one(logits.data(), kVocab, sp);
    const TokenLogprobInfo* info = sampler.logprobs(sp);
    check(picked == 65, "greedy argmax selects highest logit token");
    check(info != nullptr && info->score_logits.size() == 4, "score_logits captured for every declared slot");
    if (info && info->score_logits.size() == 4) {
        check(approx(info->score_logits[0], 2.25) &&
                  approx(info->score_logits[1], -1.5) &&
                  approx(info->score_logits[2], 0.5) &&
                  std::isnan(info->score_logits[3]),
              "score_logits matches exact raw FP32 logits and records NaN for out-of-range id");
    }

    // Warm non-scoring GPU top-64 nucleus sampling must remain strictly 0 heap allocations (G3).
    SamplingParams warm;
    warm.temperature = 1.0f;
    warm.top_p = 0.95f;
    warm.top_k = 0;
    check(!warm.has_score_tokens() && !warm.reports_logprobs() && Sampler::nucleus_from_topk_ok(warm),
          "ordinary SamplingParams leaves score_token_ids empty and keeps fast GPU nucleus path");

    GpuTop64Mass g{};
    double sum = 0.0;
    for (int i = 0; i < GpuTop64Mass::K; ++i) {
        g.val[i] = 10.0f - 0.35f * static_cast<float>(i);
        g.idx[i] = 10 + i;
        sum += std::exp(static_cast<double>(g.val[i] - g.val[0]));
    }
    g.mass = static_cast<float>(sum);
    g.row_has_nan = false;

    int tok_out = -1;
    Sampler warm_sampler(123);
    check(warm_sampler.sample_nucleus_from_topk(g, kVocab, warm, tok_out), "warmup nucleus draw succeeds");
    g_alloc_count.store(0u, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_release);
    for (int i = 0; i < 200; ++i) {
        (void)warm_sampler.sample_nucleus_from_topk(g, kVocab, warm, tok_out);
    }
    g_track_allocs.store(false, std::memory_order_release);
    check(g_alloc_count.load(std::memory_order_acquire) == 0u,
          "warm non-scoring Sampler::sample_nucleus_from_topk performs 0 heap allocations");
}

} // namespace

int main() {
    test_validation_rules();
    test_math_and_formatting();
    test_prompts_slots_and_families();
    test_sampler_score_logits_and_zero_alloc();
    if (g_fail) {
        std::fprintf(stderr, "test_systemone_api_cpu: %d failed, %d passed\n", g_fail, g_pass);
        return 1;
    }
    std::printf("test_systemone_api_cpu: all %d checks passed\n", g_pass);
    return 0;
}

// Ported to C++ from src/samdei_type/onnx_infer.py of https://github.com/Samdei-Labs/samdei-type
// Copyright 2026 The Samdei Type Authors, licensed under the Apache License, Version 2.0.
// Changed: rewritten in C++ for ONNX Runtime's C++ API. See CREDITS.md.
#include "samdei_decoder.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

#include <nlohmann/json.hpp>

namespace khmer {
namespace {

const std::vector<std::string> kSpecials = {"<pad>", "<s>", "</s>", "<unk>"};
constexpr int64_t kBos = 1, kEos = 2, kUnk = 3;
constexpr size_t kMaxInputChars = 249;
constexpr size_t kMaxWordsPerPiece = 8;

std::vector<char> readFile(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(in), {}};
}

// The UTF-8 bytes of each code point of s, as Python iterates a str.
std::vector<std::string> codePoints(const std::string &s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        auto c = static_cast<unsigned char>(s[i]);
        size_t n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        n = std::min(n, s.size() - i);
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

std::vector<std::string> vocab(const nlohmann::json &list) {
    std::vector<std::string> v = kSpecials;
    for (const auto &c : list) {
        auto s = c.get<std::string>();
        if (std::find(kSpecials.begin(), kSpecials.end(), s) == kSpecials.end()) v.push_back(s);
    }
    return v;
}

} // namespace

struct SamdeiDecoder::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "khmer-roman"};
    Ort::Session enc{nullptr}, dec{nullptr};
    std::unordered_map<std::string, int64_t> srcIds;
    std::vector<std::string> tgtChars;
    int layers = 0, heads = 0, headDim = 0;
};

SamdeiDecoder::SamdeiDecoder(const std::string &modelDir) : impl_(std::make_unique<Impl>()) {
    auto &m = *impl_;
    m.env.DisableTelemetryEvents();
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    opts.SetInterOpNumThreads(1);
    // Loaded from memory: one code path for every OS (Windows wants wide-char paths otherwise).
    auto encBytes = readFile(modelDir + "/encoder_kv.int8.onnx");
    auto decBytes = readFile(modelDir + "/decoder_step.int8.onnx");
    m.enc = Ort::Session(m.env, encBytes.data(), encBytes.size(), opts);
    m.dec = Ort::Session(m.env, decBytes.data(), decBytes.size(), opts);
    auto vocabBytes = readFile(modelDir + "/vocab.json");
    auto meta = nlohmann::json::parse(vocabBytes.begin(), vocabBytes.end());
    auto src = vocab(meta.at("src_vocab"));
    for (size_t i = 0; i < src.size(); ++i) m.srcIds[src[i]] = static_cast<int64_t>(i); // later duplicates win, as in Python
    m.tgtChars = vocab(meta.at("tgt_vocab"));
    m.layers = meta.at("layers").get<int>();
    m.heads = meta.at("heads").get<int>();
    m.headDim = meta.at("head_dim").get<int>();
}

SamdeiDecoder::~SamdeiDecoder() = default;

std::vector<std::pair<std::string, double>> SamdeiDecoder::beam(const std::string &input, int k, int maxLen) {
    auto &m = *impl_;
    const int L = m.layers, H = m.heads, dh = m.headDim;
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    auto chars = codePoints(input);
    if (chars.size() > kMaxInputChars) chars.resize(kMaxInputChars);
    std::vector<int64_t> src;
    for (const auto &c : chars) {
        auto it = m.srcIds.find(c);
        src.push_back(it == m.srcIds.end() ? kUnk : it->second);
    }
    src.push_back(kEos);
    const int64_t srcLen = static_cast<int64_t>(src.size());
    const size_t crossRow = static_cast<size_t>(H) * srcLen * dh;

    // Cross-attention keys/values (xk0, xv0, xk1, xv1, ...), repeated k times so every beam row has a copy.
    std::vector<std::vector<float>> cross;
    {
        int64_t shape[] = {1, srcLen};
        auto t = Ort::Value::CreateTensor<int64_t>(mem, src.data(), src.size(), shape, 2);
        const char *inNames[] = {"src"};
        std::vector<std::string> outStr;
        for (int i = 0; i < L; ++i) outStr.insert(outStr.end(), {"xk" + std::to_string(i), "xv" + std::to_string(i)});
        std::vector<const char *> outNames;
        for (auto &s : outStr) outNames.push_back(s.c_str());
        auto res = m.enc.Run(Ort::RunOptions{nullptr}, inNames, &t, 1, outNames.data(), outNames.size());
        for (auto &r : res) {
            const float *one = r.GetTensorData<float>();
            std::vector<float> rep(crossRow * k);
            for (int b = 0; b < k; ++b) std::copy(one, one + crossRow, rep.begin() + b * crossRow);
            cross.push_back(std::move(rep));
        }
    }

    struct Hyp { std::vector<int64_t> seq; double score; };
    struct Fin { std::vector<int64_t> seq; double score, norm; };
    std::vector<Hyp> beams = {{{}, 0.0}};
    std::vector<Fin> finished;
    std::vector<std::vector<float>> selfK(L), selfV(L);
    int64_t selfLen = 0;
    float empty = 0; // data pointer for the zero-length cache of the first step

    std::vector<std::string> inStr = {"tok", "pos"}, outStr = {"logits"};
    for (int i = 0; i < L; ++i) inStr.insert(inStr.end(), {"pk" + std::to_string(i), "pv" + std::to_string(i)});
    for (int i = 0; i < L; ++i) inStr.insert(inStr.end(), {"xk" + std::to_string(i), "xv" + std::to_string(i)});
    for (int i = 0; i < L; ++i) outStr.push_back("k" + std::to_string(i));
    for (int i = 0; i < L; ++i) outStr.push_back("v" + std::to_string(i));
    std::vector<const char *> inNames, outNames;
    for (auto &s : inStr) inNames.push_back(s.c_str());
    for (auto &s : outStr) outNames.push_back(s.c_str());

    const int steps = std::min<int64_t>(maxLen, 2 * srcLen + 10);
    for (int64_t pos = 0; pos < steps; ++pos) {
        const int64_t n = static_cast<int64_t>(beams.size());
        std::vector<int64_t> tok(n);
        for (int64_t b = 0; b < n; ++b) tok[b] = beams[b].seq.empty() ? kBos : beams[b].seq.back();
        int64_t posArr[] = {pos};
        int64_t tokShape[] = {n}, posShape[] = {1};
        int64_t selfShape[] = {n, H, selfLen, dh}, crossShape[] = {n, H, srcLen, dh};
        std::vector<Ort::Value> feeds;
        feeds.push_back(Ort::Value::CreateTensor<int64_t>(mem, tok.data(), tok.size(), tokShape, 1));
        feeds.push_back(Ort::Value::CreateTensor<int64_t>(mem, posArr, 1, posShape, 1));
        for (int i = 0; i < L; ++i) {
            for (auto *cache : {&selfK[i], &selfV[i]}) {
                float *data = cache->empty() ? &empty : cache->data();
                feeds.push_back(Ort::Value::CreateTensor<float>(mem, data, cache->size(), selfShape, 4));
            }
        }
        for (int i = 0; i < L; ++i) {
            for (auto *c : {&cross[2 * i], &cross[2 * i + 1]}) {
                feeds.push_back(Ort::Value::CreateTensor<float>(mem, c->data(), n * crossRow, crossShape, 4));
            }
        }
        auto res = m.dec.Run(Ort::RunOptions{nullptr}, inNames.data(), feeds.data(), feeds.size(),
                             outNames.data(), outNames.size());

        const float *logits = res[0].GetTensorData<float>();
        const int64_t V = res[0].GetTensorTypeAndShapeInfo().GetShape()[1];
        std::vector<double> cand(n * V);
        for (int64_t b = 0; b < n; ++b) {
            const float *row = logits + b * V;
            double mx = *std::max_element(row, row + V);
            double sum = 0;
            for (int64_t t = 0; t < V; ++t) sum += std::exp(row[t] - mx);
            double logSum = std::log(sum) + mx;
            for (int64_t t = 0; t < V; ++t) cand[b * V + t] = beams[b].score + row[t] - logSum;
        }
        // Stable: equal scores keep index order, as np.argsort(kind="stable").
        std::vector<int64_t> idx(cand.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) { return cand[a] > cand[b]; });
        idx.resize(std::min<size_t>(idx.size(), 2 * k));

        struct Keep { int64_t b, t; double score; };
        std::vector<Keep> keep;
        for (int64_t c : idx) {
            int64_t b = c / V, t = c % V;
            if (t == kEos) {
                finished.push_back({beams[b].seq, cand[c], cand[c] / (beams[b].seq.size() + 1)});
            } else if (keep.size() < static_cast<size_t>(k)) {
                keep.push_back({b, t, cand[c]});
            }
        }
        const size_t rowLen = static_cast<size_t>(H) * (selfLen + 1) * dh;
        auto gather = [&](const Ort::Value &v) {
            const float *buf = v.GetTensorData<float>();
            std::vector<float> out(keep.size() * rowLen);
            for (size_t j = 0; j < keep.size(); ++j) {
                std::copy(buf + keep[j].b * rowLen, buf + (keep[j].b + 1) * rowLen, out.begin() + j * rowLen);
            }
            return out;
        };
        for (int i = 0; i < L; ++i) {
            selfK[i] = gather(res[1 + i]);
            selfV[i] = gather(res[1 + L + i]);
        }
        std::vector<Hyp> next;
        for (auto &kp : keep) {
            auto seq = beams[kp.b].seq;
            seq.push_back(kp.t);
            next.push_back({std::move(seq), kp.score});
        }
        beams = std::move(next);
        ++selfLen;
        if (finished.size() >= static_cast<size_t>(k)) {
            std::vector<double> s;
            for (auto &f : finished) s.push_back(f.score);
            std::sort(s.begin(), s.end(), std::greater<>());
            double best = beams.front().score;
            for (auto &h : beams) best = std::max(best, h.score);
            if (s[k - 1] >= best) break;
        }
    }
    if (finished.empty()) finished.push_back({beams[0].seq, beams[0].score, beams[0].score});
    std::stable_sort(finished.begin(), finished.end(), [](const Fin &a, const Fin &b) { return a.norm > b.norm; });

    std::vector<std::pair<std::string, double>> out;
    for (size_t i = 0; i < finished.size() && i < static_cast<size_t>(k); ++i) {
        std::string text;
        for (int64_t id : finished[i].seq) {
            if (id == kEos) break;
            if (id >= static_cast<int64_t>(kSpecials.size())) text += m.tgtChars[id];
        }
        out.emplace_back(std::move(text), finished[i].score);
    }
    return out;
}

// 0-9 -> ០-៩ (U+17E0..U+17E9); the model never emits Khmer digits, so this is a plain swap.
static std::string khmerDigits(const std::string &s) {
    std::string out;
    for (char c : s) {
        if (c >= '0' && c <= '9') out += {'\xE1', '\x9F', static_cast<char>('\xA0' + (c - '0'))};
        else out += c;
    }
    return out;
}

std::vector<std::string> convert(SamdeiDecoder &decoder, const std::string &typed, size_t maxCandidates) {
    const auto first = typed.find_first_not_of(' '), last = typed.find_last_not_of(' ');
    if (first == std::string::npos) return {};
    const std::string raw = typed.substr(first, last - first + 1);
    // A bare number (10, 3.5, 10:30): the digits as typed, then in Khmer digits. No model.
    if (std::none_of(raw.begin(), raw.end(), [](char c) { return std::isalpha(static_cast<unsigned char>(c)); })) {
        const auto kh = khmerDigits(raw);
        return kh == raw ? std::vector<std::string>{raw} : std::vector<std::string>{raw, kh};
    }

    std::vector<std::string> words;
    size_t i = 0;
    while (i < typed.size()) {
        size_t j = typed.find(' ', i);
        if (j == std::string::npos) j = typed.size();
        if (j > i) words.push_back(typed.substr(i, j - i));
        i = j + 1;
    }
    if (words.empty()) return {};
    std::vector<std::string> pieces;
    for (size_t w = 0; w < words.size(); w += kMaxWordsPerPiece) {
        std::string p;
        for (size_t x = w; x < std::min(words.size(), w + kMaxWordsPerPiece); ++x) p += (p.empty() ? "" : " ") + words[x];
        pieces.push_back(p);
    }
    std::string prefix;
    for (size_t p = 0; p + 1 < pieces.size(); ++p) prefix += decoder.beam(pieces[p], 1).at(0).first + " ";
    std::vector<std::string> texts;
    for (auto &[t, score] : decoder.beam(pieces.back())) texts.push_back(prefix + t);
    // A phrase with numbers in it (mean 5 nak): the top result again with Khmer digits, right after it.
    texts.insert(texts.begin() + 1, khmerDigits(texts.front()));
    texts.push_back(raw);
    // Beams often differ only in where a space goes; keep the first of each.
    std::vector<std::string> out, seen;
    for (auto &t : texts) {
        std::string key;
        std::copy_if(t.begin(), t.end(), std::back_inserter(key), [](char c) { return c != ' '; });
        if (std::find(seen.begin(), seen.end(), key) != seen.end()) continue;
        seen.push_back(key);
        out.push_back(t);
    }
    if (out.size() > maxCandidates) out.erase(out.begin() + maxCandidates - 1, out.end() - 1); // keep raw last
    return out;
}

} // namespace khmer

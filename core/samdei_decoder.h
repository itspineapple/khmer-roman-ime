// Romanized Khmer -> Khmer script with the int8 ONNX graphs of samdei/samdei-type-mini (v4.0).
// Ported to C++ from src/samdei_type/onnx_infer.py of https://github.com/Samdei-Labs/samdei-type
// Copyright 2026 The Samdei Type Authors, licensed under the Apache License, Version 2.0.
// Changed: rewritten in C++ for ONNX Runtime's C++ API. See CREDITS.md.
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace khmer {

class SamdeiDecoder {
public:
    // modelDir holds encoder_kv.int8.onnx, decoder_step.int8.onnx and vocab.json. Throws on failure.
    explicit SamdeiDecoder(const std::string &modelDir);
    ~SamdeiDecoder();

    // The n-best (khmer, log probability), ranked by log probability / length, best first.
    // Same beam search and stopping rule as onnx_infer.py, without the word-LM rerank.
    std::vector<std::pair<std::string, double>> beam(const std::string &input, int k = 5, int maxLen = 200);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Whole-phrase candidates for what the user typed: the input is cut into pieces of at most 8 words (longer
// inputs make the model repeat words), earlier pieces use their best conversion, the last piece gives the
// beams. Candidates that differ only in spaces are merged; the Latin text as typed is always last.
std::vector<std::string> convert(SamdeiDecoder &decoder, const std::string &typed, size_t maxCandidates = 6);

} // namespace khmer

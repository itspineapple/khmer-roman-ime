// khmer-roman [--model DIR] "knhom jong tov phsar"  -> prints the candidates, best first.
#include "samdei_decoder.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

#ifndef KHMER_MODEL_DIR
#define KHMER_MODEL_DIR "model"
#endif

int main(int argc, char **argv) {
    std::string model = KHMER_MODEL_DIR, text;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else text += (text.empty() ? "" : " ") + std::string(argv[i]);
    }
    if (text.empty()) {
        std::fprintf(stderr, "usage: %s [--model DIR] <romanized khmer>\n", argv[0]);
        return 2;
    }
    khmer::SamdeiDecoder dec(model);
    auto t0 = std::chrono::steady_clock::now();
    auto out = khmer::convert(dec, text);
    auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (auto &c : out) std::printf("%s\n", c.c_str());
    std::fprintf(stderr, "(%.1f ms)\n", ms);
}

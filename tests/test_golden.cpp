// Checks the C++ decoder against tests/golden.json, written by tools/golden.py from the Python reference.
//   test_golden <model dir> <golden.json>
#include "samdei_decoder.h"

#include <cmath>
#include <cstdio>
#include <fstream>

#include <nlohmann/json.hpp>

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <model dir> <golden.json>\n", argv[0]);
        return 2;
    }
    khmer::SamdeiDecoder dec(argv[1]);
    std::ifstream in(argv[2]);
    auto golden = nlohmann::json::parse(in);
    int failures = 0;
    for (auto &[input, expected] : golden.items()) {
        auto got = dec.beam(input, 5);
        bool ok = got.size() == expected.size();
        for (size_t i = 0; ok && i < got.size(); ++i) {
            ok = got[i].first == expected[i][0].get<std::string>() &&
                 std::fabs(got[i].second - expected[i][1].get<double>()) < 0.05; // int8 kernels differ slightly between onnxruntime versions; texts must match exactly
        }
        if (!ok) {
            ++failures;
            std::printf("MISMATCH %s\n  got:", input.c_str());
            for (auto &[t, s] : got) std::printf(" [%s %.4f]", t.c_str(), s);
            std::printf("\n  want: %s\n", expected.dump().c_str());
        }
    }
    // The phrase logic: chunking keeps 9+ words whole, and the Latin text is the last candidate.
    auto c = khmer::convert(dec, "  knhom jong tov phsar knhom jong tov phsar knhom  ");
    if (c.empty() || c.back() != "knhom jong tov phsar knhom jong tov phsar knhom" ||
        c.front().rfind("ខ្ញុំចង់ទៅផ្សារ", 0) != 0) {
        ++failures;
        std::printf("MISMATCH convert:");
        for (auto &t : c) std::printf(" [%s]", t.c_str());
        std::printf("\n");
    }
    // Numbers: as typed, then Khmer digits; in a phrase the top result also comes with Khmer digits.
    const bool numOk = khmer::convert(dec, "10:30") == std::vector<std::string>{"10:30", "១០:៣០"};
    c = khmer::convert(dec, "knhom mean 5 nak");
    if (!numOk || c.size() < 2 || c[1].find("៥") == std::string::npos) {
        ++failures;
        std::printf("MISMATCH numbers:");
        for (auto &t : c) std::printf(" [%s]", t.c_str());
        std::printf("\n");
    }
    std::printf(failures ? "%d failure(s)\n" : "all match\n", failures);
    return failures ? 1 : 0;
}

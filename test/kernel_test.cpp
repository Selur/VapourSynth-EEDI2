// Every instruction set of this CPU and build against the C stages on synthetic planes; --bench times them.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../source/Core.h"

namespace {

struct Image {
    int width, height, bits;
    std::vector<uint16_t> data;
};

Image makeImage(int width, int height, int bits, unsigned seed) {
    Image img{ width, height, bits, std::vector<uint16_t>(static_cast<size_t>(width) * height) };
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> noise(-6, 6);
    const double slope = 0.3 + (seed % 7) * 0.4;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int v = ((x + static_cast<int>(y * slope)) / 9) % 2 ? 200 : 40;
            if (((x / 23) + (y / 11)) % 3 == 0)
                v = 120 + ((x * 7 + y * 3) % 50);
            if ((x - y * 2) % 37 == 0)
                v = 250;
            v += noise(rng);
            v = v < 0 ? 0 : v > 255 ? 255 : v;
            img.data[static_cast<size_t>(y) * width + x] = static_cast<uint16_t>((v << (bits - 8)) | (v >> (16 - bits)));
        }
    }
    return img;
}

// Output rows of one plane, packed without padding.
std::vector<uint16_t> run(const Image & img, const eedi2::Args & a, eedi2::Isa isa, int ssw, unsigned field) {
    eedi2::Params p;
    const std::string err = eedi2::makeParams(a, img.bits, &p);
    if (!err.empty()) {
        std::fprintf(stderr, "makeParams: %s\n", err.c_str());
        std::exit(2);
    }
    eedi2::Engine engine(p, isa, img.width, img.height);
    const int outHeight = (a.map == 0 || a.map == 3) ? img.height * 2 : img.height;
    const int bps = img.bits > 8 ? 2 : 1;
    std::vector<uint8_t> src(static_cast<size_t>(img.width) * img.height * bps);
    for (size_t i = 0; i < img.data.size(); i++) {
        if (bps == 1)
            src[i] = static_cast<uint8_t>(img.data[i]);
        else
            std::memcpy(&src[i * 2], &img.data[i], 2);
    }
    std::vector<uint8_t> dst(static_cast<size_t>(img.width) * outHeight * bps);
    engine.processPlane(src.data(), img.width * bps, dst.data(), img.width * bps, img.width, img.height, ssw, field);
    std::vector<uint16_t> out(static_cast<size_t>(img.width) * outHeight);
    for (size_t i = 0; i < out.size(); i++) {
        if (bps == 1)
            out[i] = dst[i];
        else
            std::memcpy(&out[i], &dst[i * 2], 2);
    }
    return out;
}

std::vector<eedi2::Isa> availableIsas() {
    std::vector<eedi2::Isa> isas;
    for (int opt = 1; opt <= 5; opt++) {
        eedi2::Isa isa;
        if (eedi2::selectIsa(opt, &isa))
            isas.push_back(isa);
    }
    return isas;
}

int test() {
    struct Case {
        int width, height, bits, ssw;
        unsigned field;
        eedi2::Args a;
    };
    std::vector<Case> cases;
    const int sizes[][2] = { { 720, 288 }, { 333, 113 }, { 17, 9 }, { 64, 40 }, { 351, 237 } };
    const int bitDepths[] = { 8, 10, 16 };
    for (const auto & s : sizes) {
        for (int bits : bitDepths) {
            for (int pp = 0; pp <= 3; pp++) {
                eedi2::Args a;
                a.pp = pp;
                cases.push_back(Case{ s[0], s[1], bits, 0, static_cast<unsigned>(pp & 1), a });
            }
            for (int map = 1; map <= 3; map++) {
                eedi2::Args a;
                a.map = map;
                cases.push_back(Case{ s[0], s[1], bits, 1, static_cast<unsigned>(map & 1), a });
            }
            eedi2::Args a;
            a.mthresh = 4;
            a.lthresh = 6;
            a.vthresh = 5;
            a.estr = 1;
            a.dstr = 2;
            a.maxd = 29;
            a.nt = 0;
            a.pp = 3;
            cases.push_back(Case{ s[0], s[1], bits, 1, 0, a });
            a.maxd = 3;
            a.nt = 200;
            a.estr = 12;
            a.dstr = 0;
            cases.push_back(Case{ s[0], s[1], bits, 0, 1, a });
        }
    }

    const std::vector<eedi2::Isa> isas = availableIsas();
    std::printf("instruction sets:");
    for (eedi2::Isa isa : isas)
        std::printf(" %s", eedi2::isaName(isa));
    std::printf("\n");

    int failures = 0;
    unsigned seed = 1;
    for (const Case & k : cases) {
        const Image img = makeImage(k.width, k.height, k.bits, seed++);
        const std::vector<uint16_t> ref = run(img, k.a, eedi2::Isa::C, k.ssw, k.field);
        for (eedi2::Isa isa : isas) {
            const std::vector<uint16_t> out = run(img, k.a, isa, k.ssw, k.field);
            size_t diff = 0;
            for (size_t i = 0; i < ref.size(); i++)
                diff += out[i] != ref[i];
            if (diff) {
                failures++;
                std::printf("FAIL %s %dx%d %d bit map=%d pp=%d field=%u maxd=%d: %zu samples differ\n", eedi2::isaName(isa), k.width, k.height,
                            k.bits, k.a.map, k.a.pp, k.field, k.a.maxd, diff);
            }
        }
    }
    std::printf("%zu cases, %d failures\n", cases.size(), failures);
    return failures ? 1 : 0;
}

int bench() {
    std::vector<eedi2::Isa> isas = availableIsas();
    isas.insert(isas.begin(), eedi2::Isa::C);
    for (int bits : { 8, 16 }) {
        const Image img = makeImage(720, 288, bits, 7);
        eedi2::Args a;
        a.pp = 3;
        for (eedi2::Isa isa : isas) {
            run(img, a, isa, 0, 1);
            const int reps = 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; i++)
                run(img, a, isa, 0, i & 1);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("%2d bit %-7s %7.2f ms per 720x288 plane\n", bits, eedi2::isaName(isa), ms);
        }
    }
    return 0;
}

}

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
        return bench();
    return test();
}

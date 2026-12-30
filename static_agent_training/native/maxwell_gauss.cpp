// Same 53-bit uniform samples, Box-Muller order, and spare variate as CPython Random.gauss.
// Compile with floating-point contraction disabled. Each four uint32 words consume two
// random() draws. CPython's randbytes(16*n) exposes them in little-endian MT order.
#include <cmath>
#include <cstdint>

static double uniform(const uint32_t* w) {
    return ((w[0] >> 5) * 67108864.0 + (w[1] >> 6)) * (1.0 / 9007199254740992.0);
}

extern "C" void maxwell_gauss(const uint32_t* words, double* dst, size_t pairs) {
    for (size_t i = 0; i < pairs; ++i) {
        const double angle = uniform(words + 4*i) * 0x1.921fb54442d18p+2;
        const double radius = std::sqrt(-2.0 * std::log(1.0 - uniform(words + 4*i+2)));
        dst[2*i]   = std::cos(angle) * radius;
        dst[2*i+1] = std::sin(angle) * radius;
    }
}

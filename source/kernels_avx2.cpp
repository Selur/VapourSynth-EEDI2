// Kernels for one instruction set; meson.build passes the compiler flags.
#define EEDI2_SIMD_AVX2
#define EEDI2_SCALAR_NS scalar_avx2
#include "kernels_impl.hpp"

namespace eedi2 {
extern constexpr Kernels kernels_avx2 = makeSimdKernels();
}

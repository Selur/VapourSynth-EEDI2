// Kernels for one instruction set; meson.build passes the compiler flags.
#define EEDI2_SIMD_SSE41
#define EEDI2_SCALAR_NS scalar_sse41
#include "kernels_impl.hpp"

namespace eedi2 {
extern constexpr Kernels kernels_sse41 = makeSimdKernels();
}

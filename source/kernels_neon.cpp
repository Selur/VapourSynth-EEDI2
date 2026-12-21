// Kernels for one instruction set; meson.build passes the compiler flags.
#define EEDI2_SIMD_NEON
#define EEDI2_SCALAR_NS scalar_neon
#include "kernels_impl.hpp"

namespace eedi2 {
extern constexpr Kernels kernels_neon = makeSimdKernels();
}

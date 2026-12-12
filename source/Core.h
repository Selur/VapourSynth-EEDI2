/*
**   EEDI2 v0.9.2 for AviSynth 2.5.x, VapourSynth port by HolyWu
**
**   Copyright (C) 2005-2006 Kevin Stone
**
**   This program is free software; you can redistribute it and/or modify
**   it under the terms of the GNU General Public License as published by
**   the Free Software Foundation; either version 2 of the License, or
**   (at your option) any later version.
**
**   This program is distributed in the hope that it will be useful,
**   but WITHOUT ANY WARRANTY; without even the implied warranty of
**   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
**   GNU General Public License for more details.
**
**   You should have received a copy of the GNU General Public License
**   along with this program; if not, write to the Free Software
**   Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
*/

#ifndef EEDI2_CORE_H_
#define EEDI2_CORE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace eedi2 {

enum class Isa { C, SSE2, SSE41, AVX, AVX2, NEON };

// Maps the "opt" value to an instruction set; false if this CPU or build lacks it.
bool selectIsa(int opt, Isa * isa);
const char * isaName(Isa isa);

// User arguments, already defaulted by the host glue.
struct Args {
    int mthresh = 10, lthresh = 20, vthresh = 20, estr = 2, dstr = 4, maxd = 24, map = 0, nt = 50, pp = 1;
};

// Thresholds and tables derived from Args for one bit depth.
struct Params {
    int bits = 8;
    int mthresh = 0, lthresh = 0, vthresh = 0, estr = 0, dstr = 0, maxd = 0, map = 0, pp = 0;
    unsigned nt4 = 0, nt7 = 0, nt8 = 0, nt13 = 0, nt19 = 0;
    int8_t limlut[33] = {};
    int16_t limlut2[33] = {};
};

// Checks the arguments (field is checked by the host glue); returns the error message, empty on success.
std::string makeParams(const Args & a, int bits, Params * p);

// One plane: sample pointer and stride in samples.
template<typename T>
struct Plane {
    T * p = nullptr;
    ptrdiff_t s = 0;
    T * row(ptrdiff_t y) const noexcept { return p + y * s; }
};

// Per-plane constants shared by all stages.
template<typename T>
struct Ctx {
    const Params * prm;
    int width, height;
    int ssw;
    int peak, neutral, shift, shift2;
};

// Stages that have SIMD versions; every table sets every pointer.
template<typename T>
struct StageTable {
    void (*buildEdgeMask)(const Ctx<T> &, Plane<const T>, Plane<T>);
    void (*erode)(const Ctx<T> &, Plane<const T>, Plane<T>);
    void (*dilate)(const Ctx<T> &, Plane<const T>, Plane<T>);
    void (*removeSmallHorzGaps)(const Ctx<T> &, Plane<const T>, Plane<T>);
    void (*calcDirections)(const Ctx<T> &, Plane<const T>, Plane<const T>, Plane<T>);
    void (*filterDirMap)(const Ctx<T> &, Plane<const T>, Plane<const T>, Plane<T>);
    void (*expandDirMap)(const Ctx<T> &, Plane<const T>, Plane<const T>, Plane<T>);
    void (*markDirections2X)(const Ctx<T> &, Plane<const T>, Plane<const T>, Plane<T>, unsigned);
    void (*filterDirMap2X)(const Ctx<T> &, Plane<const T>, Plane<const T>, Plane<T>, unsigned);
    void (*expandDirMap2X)(const Ctx<T> &, Plane<const T>, Plane<const T>, Plane<T>, unsigned);
    void (*filterMap)(const Ctx<T> &, Plane<const T>, Plane<const T>, Plane<T>);
    void (*fillGaps2X)(const Ctx<T> &, Plane<const T>, Plane<const T>, Plane<T>, unsigned);
    void (*interpolateLattice)(const Ctx<T> &, Plane<const T>, Plane<T>, Plane<T>, unsigned);
    void (*postProcess)(const Ctx<T> &, Plane<const T>, Plane<const T>, Plane<T>, unsigned);
    void (*gaussianBlur1)(const Ctx<T> &, Plane<const T>, Plane<T>, Plane<T>);
    void (*calcDerivatives)(const Ctx<T> &, Plane<const T>, int *, int *, int *);
    void (*postProcessCorner)(const Ctx<T> &, Plane<const T>, Plane<T>, const int *, const int *, const int *, unsigned);
};

struct Kernels {
    StageTable<uint8_t> k8;
    StageTable<uint16_t> k16;
    void (*gaussianBlurSqrt2)(const int *, int *, int *, int, int);
};

const Kernels * getKernels(Isa isa);

extern const Kernels kernels_c;
#if defined(EEDI2_X86)
extern const Kernels kernels_sse2;
extern const Kernels kernels_sse41;
extern const Kernels kernels_avx;
extern const Kernels kernels_avx2;
#elif defined(EEDI2_NEON)
extern const Kernels kernels_neon;
#endif

struct Workspace;

// Runs EEDI2 on single planes; thread safe, every call takes a workspace from the pool.
class Engine {
public:
    Engine(const Params & p, Isa isa, int maxWidth, int maxHeight);
    ~Engine();
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;

    // Output height is 2 * height for map 0 and 3, height otherwise; strides in bytes; ssw is the plane's horizontal subsampling.
    void processPlane(const void * src, ptrdiff_t srcStride, void * dst, ptrdiff_t dstStride,
                      int width, int height, int ssw, unsigned field) const;

    const Params & params() const noexcept { return prm; }

private:
    Workspace * acquire() const;
    void release(Workspace * ws) const;

    template<typename T>
    void run(Workspace & ws, const T * src, ptrdiff_t srcStride, T * dst, ptrdiff_t dstStride,
             int width, int height, int ssw, unsigned field) const;

    Params prm;
    const Kernels * k;
    int maxW, maxH;
    mutable std::mutex lock;
    mutable std::vector<Workspace *> pool;
};

}

#endif

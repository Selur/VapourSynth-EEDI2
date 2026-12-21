#include <cstdlib>
#include <cstring>
#include <new>

#include "Core.h"
#include "Stages.hpp"

#ifdef _WIN32
#include <malloc.h>
#endif

namespace eedi2 {

std::string makeParams(const Args & a, int bits, Params * p) {
    if (a.mthresh < 0)
        return "mthresh must be greater than or equal to 0";
    if (a.lthresh < 0)
        return "lthresh must be greater than or equal to 0";
    if (a.vthresh < 0)
        return "vthresh must be greater than or equal to 0";
    if (a.estr < 0)
        return "estr must be greater than or equal to 0";
    if (a.dstr < 0)
        return "dstr must be greater than or equal to 0";
    if (a.maxd < 1 || a.maxd > 29)
        return "maxd must be between 1 and 29 (inclusive)";
    if (a.map < 0 || a.map > 3)
        return "map must be 0, 1, 2 or 3";
    if (a.nt < 0)
        return "nt must be greater than or equal to 0";
    if (a.pp < 0 || a.pp > 3)
        return "pp must be 0, 1, 2 or 3";

    *p = Params{};
    p->bits = bits;
    p->mthresh = a.mthresh * a.mthresh;
    p->lthresh = a.lthresh;
    p->vthresh = a.vthresh * 81;
    p->estr = a.estr;
    p->dstr = a.dstr;
    p->maxd = a.maxd;
    p->map = a.map;
    p->pp = a.pp;

    static const int8_t limlut[33]{
        6, 6, 7, 7, 8, 8, 9, 9, 9, 10,
        10, 11, 11, 12, 12, 12, 12, 12, 12, 12,
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
        12, -1, -1
    };

    const unsigned shift = bits - 8;
    const unsigned nt = static_cast<unsigned>(a.nt) << shift;
    for (unsigned i = 0; i < 33; i++) {
        p->limlut[i] = limlut[i];
        p->limlut2[i] = static_cast<int16_t>(limlut[i] * (1 << shift));
    }

    p->nt4 = nt * 4;
    p->nt7 = nt * 7;
    p->nt8 = nt * 8;
    p->nt13 = nt * 13;
    p->nt19 = nt * 19;
    return {};
}

namespace {

// Columns left and right of every internal row; SIMD loads may read into them, only scalar reads at x = -1 and x = width matter.
constexpr int kPad = 64;
// Spare rows above and below every internal plane.
constexpr int kGuardRows = 2;

void * alignedAlloc(size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, 64);
#else
    void * p = nullptr;
    return posix_memalign(&p, 64, size) == 0 ? p : nullptr;
#endif
}

void alignedFree(void * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

struct Buffer {
    void * mem = nullptr;
    ptrdiff_t stride = 0;
    int rows = 0;
    int bps = 1;
    int padValue = 0;

    ~Buffer() { alignedFree(mem); }

    void alloc(int width, int height, int bytesPerSample, int pad) {
        bps = bytesPerSample;
        padValue = pad;
        rows = height + 2 * kGuardRows;
        stride = (width + 2 * kPad + 63) & ~63;
        mem = alignedAlloc(static_cast<size_t>(stride) * rows * bps);
        if (!mem)
            throw std::bad_alloc{};
        fill(0, static_cast<int>(stride), pad);
    }

    // Sets columns [x0, x1) of every row, guard rows included, counted from the row start (the plane origin is at kPad).
    void fill(int x0, int x1, int value) {
        for (int y = 0; y < rows; y++) {
            if (bps == 1) {
                uint8_t * r = static_cast<uint8_t *>(mem) + y * stride;
                std::fill(r + x0, r + x1, static_cast<uint8_t>(value));
            } else {
                uint16_t * r = static_cast<uint16_t *>(mem) + y * stride;
                std::fill(r + x0, r + x1, static_cast<uint16_t>(value));
            }
        }
    }

    // Right padding of a plane of this width: chroma planes are narrower than the buffer.
    void padRight(int width) {
        fill(kPad + width, std::min(static_cast<int>(stride), kPad + width + kPad), padValue);
    }

    template<typename T>
    Plane<T> plane() const noexcept {
        return Plane<T>{ static_cast<T *>(mem) + kGuardRows * stride + kPad, stride };
    }
};

struct IntBuffer {
    int * mem = nullptr;
    ~IntBuffer() { alignedFree(mem); }
    void alloc(size_t count) {
        mem = static_cast<int *>(alignedAlloc(count * sizeof(int)));
        if (!mem)
            throw std::bad_alloc{};
    }
};

}

struct Workspace {
    // src copy, edge mask, scratch and direction map at field size.
    Buffer src, msk, tmp, dmap;
    // Frame size: output, direction maps and edge mask.
    Buffer dst2, dst2M, tmp2, tmp2_2, msk2;
    IntBuffer cx2, cy2, cxy, tmpc;
};

Engine::Engine(const Params & p, Isa isa, int maxWidth, int maxHeight)
    : prm(p), k(getKernels(isa)), maxW(maxWidth), maxH(maxHeight) {}

Engine::~Engine() {
    for (Workspace * ws : pool)
        delete ws;
}

Workspace * Engine::acquire() const {
    {
        std::lock_guard<std::mutex> guard{ lock };
        if (!pool.empty()) {
            Workspace * ws = pool.back();
            pool.pop_back();
            return ws;
        }
    }

    std::unique_ptr<Workspace> ws{ new Workspace };
    const int bps = prm.bits > 8 ? 2 : 1;
    const int peak = (1 << prm.bits) - 1;
    ws->src.alloc(maxW, maxH, bps, 0);
    ws->msk.alloc(maxW, maxH, bps, 0);
    ws->tmp.alloc(maxW, maxH, bps, 0);
    ws->dmap.alloc(maxW, maxH, bps, 0);
    if (prm.map == 0 || prm.map == 3) {
        ws->dst2.alloc(maxW, maxH * 2, bps, 0);
        ws->dst2M.alloc(maxW, maxH * 2, bps, peak);
        ws->tmp2.alloc(maxW, maxH * 2, bps, peak);
        ws->tmp2_2.alloc(maxW, maxH * 2, bps, peak);
        ws->msk2.alloc(maxW, maxH * 2, bps, 0);
    }
    if (prm.pp > 1 && prm.map == 0) {
        const size_t count = static_cast<size_t>(maxW) * maxH;
        ws->cx2.alloc(count);
        ws->cy2.alloc(count);
        ws->cxy.alloc(count);
        ws->tmpc.alloc(count);
    }
    return ws.release();
}

void Engine::release(Workspace * ws) const {
    std::lock_guard<std::mutex> guard{ lock };
    pool.push_back(ws);
}

void Engine::processPlane(const void * src, ptrdiff_t srcStride, void * dst, ptrdiff_t dstStride,
                          int width, int height, int ssw, unsigned field) const {
    Workspace * ws = acquire();
    if (prm.bits > 8)
        run<uint16_t>(*ws, static_cast<const uint16_t *>(src), srcStride / 2, static_cast<uint16_t *>(dst), dstStride / 2, width, height, ssw, field);
    else
        run<uint8_t>(*ws, static_cast<const uint8_t *>(src), srcStride, static_cast<uint8_t *>(dst), dstStride, width, height, ssw, field);
    release(ws);
}

template<typename T>
static const StageTable<T> & stages(const Kernels * k);

template<>
const StageTable<uint8_t> & stages<uint8_t>(const Kernels * k) { return k->k8; }

template<>
const StageTable<uint16_t> & stages<uint16_t>(const Kernels * k) { return k->k16; }

template<typename T>
void Engine::run(Workspace & ws, const T * srcp, ptrdiff_t srcStride, T * dstp, ptrdiff_t dstStride,
                 int width, int height, int ssw, unsigned field) const {
    using namespace scalar;
    const StageTable<T> & st = stages<T>(k);

    const Ctx<T> c1{ &prm, width, height, ssw, (1 << prm.bits) - 1, 1 << (prm.bits - 1), prm.bits - 8, 2 + prm.bits - 8 };
    Ctx<T> c2 = c1;
    c2.height = height * 2;

    auto cp = [](const Plane<T> & p) { return Plane<const T>{ p.p, p.s }; };

    const Plane<T> S = ws.src.plane<T>(), M = ws.msk.plane<T>(), Tm = ws.tmp.plane<T>(), D = ws.dmap.plane<T>();
    for (Buffer * b : { &ws.src, &ws.msk, &ws.tmp, &ws.dmap })
        b->padRight(width);

    copyPlane(S, Plane<const T>{ srcp, srcStride }, width, height);

    st.buildEdgeMask(c1, cp(S), M);
    st.erode(c1, cp(M), Tm);
    st.dilate(c1, cp(Tm), M);
    st.erode(c1, cp(M), Tm);
    st.removeSmallHorzGaps(c1, cp(Tm), M);

    const Plane<T> * out = &M;
    int outHeight = height;

    Plane<T> D2, D2M, T2, T22, M2;
    if (prm.map != 1) {
        st.calcDirections(c1, cp(S), cp(M), Tm);
        st.filterDirMap(c1, cp(M), cp(Tm), D);
        st.expandDirMap(c1, cp(M), cp(D), Tm);
        st.filterMap(c1, cp(M), cp(Tm), D);
        out = &D;

        if (prm.map != 2) {
            for (Buffer * b : { &ws.dst2, &ws.dst2M, &ws.tmp2, &ws.tmp2_2, &ws.msk2 })
                b->padRight(width);
            D2 = ws.dst2.plane<T>();
            D2M = ws.dst2M.plane<T>();
            T2 = ws.tmp2.plane<T>();
            T22 = ws.tmp2_2.plane<T>();
            M2 = ws.msk2.plane<T>();

            upscaleBy2(cp(S), D2, width, height, field);
            upscaleBy2(cp(D), T22, width, height, field);
            upscaleBy2(cp(M), M2, width, height, field);
            st.markDirections2X(c2, cp(M2), cp(T22), T2, field);
            st.filterDirMap2X(c2, cp(M2), cp(T2), D2M, field);
            st.expandDirMap2X(c2, cp(M2), cp(D2M), T2, field);
            st.fillGaps2X(c2, cp(M2), cp(T2), D2M, field);
            st.fillGaps2X(c2, cp(M2), cp(D2M), T2, field);
            out = &T2;
            outHeight = height * 2;

            if (prm.map != 3) {
                st.interpolateLattice(c2, cp(T22), T2, D2, field);
                out = &D2;

                if (prm.pp == 1 || prm.pp == 3) {
                    copyPlane(T22, cp(T2), width, height * 2);
                    st.filterDirMap2X(c2, cp(M2), cp(T2), D2M, field);
                    st.expandDirMap2X(c2, cp(M2), cp(D2M), T2, field);
                    st.postProcess(c2, cp(T2), cp(T22), D2, field);
                }

                if (prm.pp == 2 || prm.pp == 3) {
                    st.gaussianBlur1(c1, cp(S), Tm, D);
                    st.calcDerivatives(c1, cp(D), ws.cx2.mem, ws.cy2.mem, ws.cxy.mem);
                    k->gaussianBlurSqrt2(ws.cx2.mem, ws.tmpc.mem, ws.cx2.mem, width, height);
                    k->gaussianBlurSqrt2(ws.cy2.mem, ws.tmpc.mem, ws.cy2.mem, width, height);
                    k->gaussianBlurSqrt2(ws.cxy.mem, ws.tmpc.mem, ws.cxy.mem, width, height);
                    // pp=3 copied the lattice direction map from tmp2 into tmp2_2 above; with pp=2 alone tmp2 holds it.
                    st.postProcessCorner(c2, cp(prm.pp == 3 ? T22 : T2), D2, ws.cx2.mem, ws.cy2.mem, ws.cxy.mem, field);
                }
            }
        }
    }

    copyPlane(Plane<T>{ dstp, dstStride }, cp(*out), width, outHeight);
}

static void blurSqrt2C(const int * src, int * tmp, int * dst, int width, int height) {
    scalar::gaussianBlurSqrt2(src, tmp, dst, width, height);
}

extern constexpr Kernels kernels_c = { scalar::scalarStages<uint8_t>(), scalar::scalarStages<uint16_t>(), blurSqrt2C };

}

// Scalar EEDI2 stages; the SIMD kernels call the row functions for the columns their vectors do not cover.
#ifndef EEDI2_STAGES_HPP_
#define EEDI2_STAGES_HPP_

#include <cstdlib>
#include <cstring>

#include "Core.h"

// Kernel files compile these with their own instruction set flags and set their own namespace.
#ifndef EEDI2_SCALAR_NS
#define EEDI2_SCALAR_NS scalar
#endif

namespace eedi2 {
namespace EEDI2_SCALAR_NS {

// Own helpers instead of std algorithms: a template instance compiled with AVX2 flags must not be shared with the C path.
template<typename T> inline T mn(T a, T b) noexcept { return b < a ? b : a; }
template<typename T> inline T mx(T a, T b) noexcept { return a < b ? b : a; }
template<typename T> inline T mn(T a, T b, T c) noexcept { return mn(mn(a, b), c); }
template<typename T> inline T mx(T a, T b, T c) noexcept { return mx(mx(a, b), c); }
template<typename T> inline T mx(T a, T b, T c, T d) noexcept { return mx(mx(a, b), mx(c, d)); }

inline void sortSmall(int * a, unsigned n) noexcept {
    for (unsigned i = 1; i < n; i++) {
        const int v = a[i];
        unsigned j = i;
        for (; j > 0 && a[j - 1] > v; j--)
            a[j] = a[j - 1];
        a[j] = v;
    }
}

template<typename T>
inline void copyPlane(Plane<T> dst, Plane<const T> src, int width, int height) noexcept {
    for (int y = 0; y < height; y++)
        std::memcpy(dst.row(y), src.row(y), width * sizeof(T));
}

template<typename T>
inline void fillPlane(Plane<T> dst, int width, int height, int value) noexcept {
    for (int y = 0; y < height; y++)
        {
        T * r = dst.row(y);
        for (int x = 0; x < width; x++)
            r[x] = static_cast<T>(value);
    }
}

template<typename T>
inline void edgeMaskRow(const Ctx<T> & c, const T * srcpp, const T * srcp, const T * srcpn, T * dstp, int x0, int x1) noexcept {
    const int shift = c.shift;
    const int ten = 10 << shift;
    const T peak = static_cast<T>(c.peak);

    for (int x = x0; x < x1; x++) {
        if ((std::abs(srcpp[x] - srcp[x]) < ten && std::abs(srcp[x] - srcpn[x]) < ten && std::abs(srcpp[x] - srcpn[x]) < ten) ||
            (std::abs(srcpp[x - 1] - srcp[x - 1]) < ten && std::abs(srcp[x - 1] - srcpn[x - 1]) < ten && std::abs(srcpp[x - 1] - srcpn[x - 1]) < ten &&
             std::abs(srcpp[x + 1] - srcp[x + 1]) < ten && std::abs(srcp[x + 1] - srcpn[x + 1]) < ten && std::abs(srcpp[x + 1] - srcpn[x + 1]) < ten))
            continue;

        const unsigned sum = (srcpp[x - 1] + srcpp[x] + srcpp[x + 1] +
                              srcp[x - 1] + srcp[x] + srcp[x + 1] +
                              srcpn[x - 1] + srcpn[x] + srcpn[x + 1]) >> shift;
        const unsigned sumsq = (srcpp[x - 1] >> shift) * (srcpp[x - 1] >> shift) + (srcpp[x] >> shift) * (srcpp[x] >> shift) + (srcpp[x + 1] >> shift) * (srcpp[x + 1] >> shift) +
                               (srcp[x - 1] >> shift) * (srcp[x - 1] >> shift) + (srcp[x] >> shift) * (srcp[x] >> shift) + (srcp[x + 1] >> shift) * (srcp[x + 1] >> shift) +
                               (srcpn[x - 1] >> shift) * (srcpn[x - 1] >> shift) + (srcpn[x] >> shift) * (srcpn[x] >> shift) + (srcpn[x + 1] >> shift) * (srcpn[x + 1] >> shift);
        if (9 * sumsq - sum * sum < static_cast<unsigned>(c.prm->vthresh))
            continue;

        const unsigned Ix = std::abs(srcp[x + 1] - srcp[x - 1]) >> shift;
        const unsigned Iy = mx(std::abs(srcpp[x] - srcpn[x]), std::abs(srcpp[x] - srcp[x]), std::abs(srcp[x] - srcpn[x])) >> shift;
        if (Ix * Ix + Iy * Iy >= static_cast<unsigned>(c.prm->mthresh)) {
            dstp[x] = peak;
            continue;
        }

        const unsigned Ixx = std::abs(srcp[x - 1] - 2 * srcp[x] + srcp[x + 1]) >> shift;
        const unsigned Iyy = std::abs(srcpp[x] - 2 * srcp[x] + srcpn[x]) >> shift;
        if (Ixx + Iyy >= static_cast<unsigned>(c.prm->lthresh))
            dstp[x] = peak;
    }
}

// Rows 0 and height - 1 and columns 0 and width - 1 stay 0.
template<typename T>
void buildEdgeMask(const Ctx<T> & c, Plane<const T> src, Plane<T> dst) noexcept {
    fillPlane(dst, c.width, c.height, 0);
    for (int y = 1; y < c.height - 1; y++)
        edgeMaskRow(c, src.row(y - 1), src.row(y), src.row(y + 1), dst.row(y), 1, c.width - 1);
}

template<typename T>
inline unsigned countPeak(const T * mskpp, const T * mskp, const T * mskpn, int x, T peak) noexcept {
    return (mskpp[x - 1] == peak) + (mskpp[x] == peak) + (mskpp[x + 1] == peak) +
           (mskp[x - 1] == peak) + (mskp[x + 1] == peak) +
           (mskpn[x - 1] == peak) + (mskpn[x] == peak) + (mskpn[x + 1] == peak);
}

template<typename T>
inline void erodeRow(const Ctx<T> & c, const T * mskpp, const T * mskp, const T * mskpn, T * dstp, int x0, int x1) noexcept {
    const T peak = static_cast<T>(c.peak);
    for (int x = x0; x < x1; x++)
        dstp[x] = (mskp[x] == peak && countPeak(mskpp, mskp, mskpn, x, peak) < static_cast<unsigned>(c.prm->estr)) ? 0 : mskp[x];
}

template<typename T>
inline void dilateRow(const Ctx<T> & c, const T * mskpp, const T * mskp, const T * mskpn, T * dstp, int x0, int x1) noexcept {
    const T peak = static_cast<T>(c.peak);
    for (int x = x0; x < x1; x++)
        dstp[x] = (mskp[x] == 0 && countPeak(mskpp, mskp, mskpn, x, peak) >= static_cast<unsigned>(c.prm->dstr)) ? peak : mskp[x];
}

template<typename T>
void erode(const Ctx<T> & c, Plane<const T> msk, Plane<T> dst) noexcept {
    copyPlane(dst, msk, c.width, c.height);
    for (int y = 1; y < c.height - 1; y++)
        erodeRow(c, msk.row(y - 1), msk.row(y), msk.row(y + 1), dst.row(y), 1, c.width - 1);
}

template<typename T>
void dilate(const Ctx<T> & c, Plane<const T> msk, Plane<T> dst) noexcept {
    copyPlane(dst, msk, c.width, c.height);
    for (int y = 1; y < c.height - 1; y++)
        dilateRow(c, msk.row(y - 1), msk.row(y), msk.row(y + 1), dst.row(y), 1, c.width - 1);
}

template<typename T>
inline void gapsRow(const Ctx<T> & c, const T * mskp, T * dstp, int x0, int x1) noexcept {
    const T peak = static_cast<T>(c.peak);
    for (int x = x0; x < x1; x++) {
        if (mskp[x]) {
            if (mskp[x - 3] || mskp[x - 2] || mskp[x - 1] ||
                mskp[x + 1] || mskp[x + 2] || mskp[x + 3])
                dstp[x] = mskp[x];
            else
                dstp[x] = 0;
        } else {
            if ((mskp[x + 1] && (mskp[x - 1] || mskp[x - 2] || mskp[x - 3])) ||
                (mskp[x + 2] && (mskp[x - 1] || mskp[x - 2])) ||
                (mskp[x + 3] && mskp[x - 1]))
                dstp[x] = peak;
            else
                dstp[x] = mskp[x];
        }
    }
}

template<typename T>
void removeSmallHorzGaps(const Ctx<T> & c, Plane<const T> msk, Plane<T> dst) noexcept {
    copyPlane(dst, msk, c.width, c.height);
    for (int y = 1; y < c.height - 1; y++)
        gapsRow(c, msk.row(y), dst.row(y), 3, c.width - 3);
}

// Rows around the current one for calcDirections.
template<typename T>
struct DirRows {
    const T * src2p, * srcpp, * srcp, * srcpn, * src2n;
    const T * mskpp, * mskp, * mskpn;
    T * dstp;
    int y;
};

template<typename T>
inline bool dirActive(const T * mskp, int x, T peak) noexcept {
    return !(mskp[x] != peak || (mskp[x - 1] != peak && mskp[x + 1] != peak));
}

// The median filter at the end of calcDirections for one pixel from its five direction candidates.
template<typename T>
inline void dirFinish(const Ctx<T> & c, T * dstp, int x, int dirA, int dirB, int dirC, int dirD, int dirE) noexcept {
    int order[5];
    unsigned k = 0;

    if (dirA != -5000)
        order[k++] = dirA;
    if (dirB != -5000)
        order[k++] = dirB;
    if (dirC != -5000)
        order[k++] = dirC;
    if (dirD != -5000)
        order[k++] = dirD;
    if (dirE != -5000)
        order[k++] = dirE;

    if (k > 1) {
        sortSmall(order, k);

        // Directions can be negative: >> rounds down like the AviSynth original, / would round toward zero.
        const int mid = (k & 1) ? order[k / 2] : (order[(k - 1) / 2] + order[k / 2] + 1) >> 1;
        const int lim = mx(c.prm->limlut[std::abs(mid)] / 4, 2);
        int sum = 0;
        unsigned count = 0;

        for (unsigned i = 0; i < k; i++) {
            if (std::abs(order[i] - mid) <= lim) {
                sum += order[i];
                count++;
            }
        }

        dstp[x] = static_cast<T>((count > 1) ? c.neutral + (static_cast<int>(static_cast<float>(sum) / count) << c.shift2) : c.neutral);
    } else {
        dstp[x] = static_cast<T>(c.neutral);
    }
}

template<typename T>
inline void dirPixel(const Ctx<T> & c, const DirRows<T> & r, int x, int maxd) noexcept {
    const T peak = static_cast<T>(c.peak);
    const int width = c.width;
    const int y = r.y;
    const int height = c.height;
    const T * src2p = r.src2p, * srcpp = r.srcpp, * srcp = r.srcp, * srcpn = r.srcpn, * src2n = r.src2n;
    const T * mskpp = r.mskpp, * mskpn = r.mskpn;

    // The comparisons read x - 1 - u as well as x - 1 + u, so the range has to be symmetric: the one-sided bounds of the
    // original let negative u read past the end of the row (on the last row past the end of the frame, nondeterministic).
    const int uLim = mn(x - 1, width - 2 - x, maxd);
    const unsigned min0 = std::abs(srcp[x] - srcpn[x]) + std::abs(srcp[x] - srcpp[x]);
    unsigned minA = mn(c.prm->nt19, min0 * 9);
    unsigned minB = mn(c.prm->nt13, min0 * 6);
    unsigned minC = minA;
    unsigned minD = minB;
    unsigned minE = minB;
    int dirA = -5000, dirB = -5000, dirC = -5000, dirD = -5000, dirE = -5000;

    for (int u = -uLim; u <= uLim; u++) {
        if ((y == 1 || mskpp[x - 1 + u] == peak || mskpp[x + u] == peak || mskpp[x + 1 + u] == peak) &&
            (y == height - 2 || mskpn[x - 1 - u] == peak || mskpn[x - u] == peak || mskpn[x + 1 - u] == peak)) {
            const unsigned diffsn = std::abs(srcp[x - 1] - srcpn[x - 1 - u]) + std::abs(srcp[x] - srcpn[x - u]) + std::abs(srcp[x + 1] - srcpn[x + 1 - u]);
            const unsigned diffsp = std::abs(srcp[x - 1] - srcpp[x - 1 + u]) + std::abs(srcp[x] - srcpp[x + u]) + std::abs(srcp[x + 1] - srcpp[x + 1 + u]);
            const unsigned diffps = std::abs(srcpp[x - 1] - srcp[x - 1 - u]) + std::abs(srcpp[x] - srcp[x - u]) + std::abs(srcpp[x + 1] - srcp[x + 1 - u]);
            const unsigned diffns = std::abs(srcpn[x - 1] - srcp[x - 1 + u]) + std::abs(srcpn[x] - srcp[x + u]) + std::abs(srcpn[x + 1] - srcp[x + 1 + u]);
            const unsigned diff = diffsn + diffsp + diffps + diffns;
            unsigned diffD = diffsp + diffns;
            unsigned diffE = diffsn + diffps;

            if (diff < minB) {
                dirB = u;
                minB = diff;
            }

            if (y > 1) {
                const unsigned diff2pp = std::abs(src2p[x - 1] - srcpp[x - 1 - u]) + std::abs(src2p[x] - srcpp[x - u]) + std::abs(src2p[x + 1] - srcpp[x + 1 - u]);
                const unsigned diffp2p = std::abs(srcpp[x - 1] - src2p[x - 1 + u]) + std::abs(srcpp[x] - src2p[x + u]) + std::abs(srcpp[x + 1] - src2p[x + 1 + u]);
                const unsigned diffA = diff + diff2pp + diffp2p;
                diffD += diffp2p;
                diffE += diff2pp;

                if (diffA < minA) {
                    dirA = u;
                    minA = diffA;
                }
            }

            if (y < height - 2) {
                const unsigned diff2nn = std::abs(src2n[x - 1] - srcpn[x - 1 + u]) + std::abs(src2n[x] - srcpn[x + u]) + std::abs(src2n[x + 1] - srcpn[x + 1 + u]);
                const unsigned diffn2n = std::abs(srcpn[x - 1] - src2n[x - 1 - u]) + std::abs(srcpn[x] - src2n[x - u]) + std::abs(srcpn[x + 1] - src2n[x + 1 - u]);
                const unsigned diffC = diff + diff2nn + diffn2n;
                diffD += diff2nn;
                diffE += diffn2n;

                if (diffC < minC) {
                    dirC = u;
                    minC = diffC;
                }
            }

            if (diffD < minD) {
                dirD = u;
                minD = diffD;
            }

            if (diffE < minE) {
                dirE = u;
                minE = diffE;
            }
        }
    }

    dirFinish(c, r.dstp, x, dirA, dirB, dirC, dirD, dirE);
}

template<typename T>
inline void dirRow(const Ctx<T> & c, const DirRows<T> & r, int x0, int x1, int maxd) noexcept {
    const T peak = static_cast<T>(c.peak);
    for (int x = x0; x < x1; x++)
        if (dirActive(r.mskp, x, peak))
            dirPixel(c, r, x, maxd);
}

template<typename T>
inline DirRows<T> dirRows(Plane<const T> src, Plane<const T> msk, Plane<T> dst, int y) noexcept {
    // src2p and src2n point outside the plane on the first and last row; they are only read for y > 1 and y < height - 2.
    return DirRows<T>{ src.p + (y - 2) * src.s, src.row(y - 1), src.row(y), src.row(y + 1), src.p + (y + 2) * src.s,
                       msk.row(y - 1), msk.row(y), msk.row(y + 1), dst.row(y), y };
}

template<typename T>
inline int planeMaxd(const Ctx<T> & c) noexcept {
    return c.prm->maxd >> c.ssw;
}

template<typename T>
void calcDirections(const Ctx<T> & c, Plane<const T> src, Plane<const T> msk, Plane<T> dst) noexcept {
    fillPlane(dst, c.width, c.height, c.peak);
    const int maxd = planeMaxd(c);
    for (int y = 1; y < c.height - 1; y++)
        dirRow(c, dirRows(src, msk, dst, y), 1, c.width - 1, maxd);
}

// Median of the gathered directions and the mean of the ones close to it; returns false if fewer than minCount qualify.
template<typename T>
inline int medianLimit(const Ctx<T> & c, int * order, unsigned u, int * sum, unsigned * count) noexcept {
    sortSmall(order, u);
    const int mid = (u & 1) ? order[u / 2] : (order[(u - 1) / 2] + order[u / 2] + 1) / 2;
    const int lim = c.prm->limlut2[std::abs(mid - c.neutral) >> c.shift2];
    int s = 0;
    unsigned n = 0;
    for (unsigned i = 0; i < u; i++) {
        if (std::abs(order[i] - mid) <= lim) {
            s += order[i];
            n++;
        }
    }
    *sum = s;
    *count = n;
    return mid;
}

template<typename T>
inline T meanRound(int sum, int mid, unsigned count) noexcept {
    return static_cast<T>(static_cast<int>(static_cast<float>(sum + mid) / (count + 1) + 0.5f));
}

// Rows for the direction map median filters: field size passes use the same edge mask row twice and have both neighbours.
template<typename T>
struct MedRows {
    const T * mskp, * mskpn;
    const T * dmskpp, * dmskp, * dmskpn;
    T * dstp;
    bool prev, next;
};

template<typename T>
inline void filterDirRow(const Ctx<T> & c, const MedRows<T> & r, int x0, int x1) noexcept {
    const T peak = static_cast<T>(c.peak);
    const T * dmskpp = r.dmskpp, * dmskp = r.dmskp, * dmskpn = r.dmskpn;

    for (int x = x0; x < x1; x++) {
        if (r.mskp[x] != peak && r.mskpn[x] != peak)
            continue;

        int order[9];
        unsigned u = 0;

        if (r.prev) {
            if (dmskpp[x - 1] != peak) order[u++] = dmskpp[x - 1];
            if (dmskpp[x] != peak) order[u++] = dmskpp[x];
            if (dmskpp[x + 1] != peak) order[u++] = dmskpp[x + 1];
        }

        if (dmskp[x - 1] != peak) order[u++] = dmskp[x - 1];
        if (dmskp[x] != peak) order[u++] = dmskp[x];
        if (dmskp[x + 1] != peak) order[u++] = dmskp[x + 1];

        if (r.next) {
            if (dmskpn[x - 1] != peak) order[u++] = dmskpn[x - 1];
            if (dmskpn[x] != peak) order[u++] = dmskpn[x];
            if (dmskpn[x + 1] != peak) order[u++] = dmskpn[x + 1];
        }

        if (u < 4) {
            r.dstp[x] = peak;
            continue;
        }

        int sum;
        unsigned count;
        const int mid = medianLimit(c, order, u, &sum, &count);

        if (count < 4 || (count < 5 && dmskp[x] == peak)) {
            r.dstp[x] = peak;
            continue;
        }

        r.dstp[x] = meanRound<T>(sum, mid, count);
    }
}

template<typename T>
inline void expandDirRow(const Ctx<T> & c, const MedRows<T> & r, int x0, int x1) noexcept {
    const T peak = static_cast<T>(c.peak);
    const T * dmskpp = r.dmskpp, * dmskp = r.dmskp, * dmskpn = r.dmskpn;

    for (int x = x0; x < x1; x++) {
        if (dmskp[x] != peak || (r.mskp[x] != peak && r.mskpn[x] != peak))
            continue;

        int order[9];
        unsigned u = 0;

        if (r.prev) {
            if (dmskpp[x - 1] != peak) order[u++] = dmskpp[x - 1];
            if (dmskpp[x] != peak) order[u++] = dmskpp[x];
            if (dmskpp[x + 1] != peak) order[u++] = dmskpp[x + 1];
        }

        if (dmskp[x - 1] != peak) order[u++] = dmskp[x - 1];
        if (dmskp[x + 1] != peak) order[u++] = dmskp[x + 1];

        if (r.next) {
            if (dmskpn[x - 1] != peak) order[u++] = dmskpn[x - 1];
            if (dmskpn[x] != peak) order[u++] = dmskpn[x];
            if (dmskpn[x + 1] != peak) order[u++] = dmskpn[x + 1];
        }

        if (u < 5)
            continue;

        int sum;
        unsigned count;
        const int mid = medianLimit(c, order, u, &sum, &count);

        if (count < 5)
            continue;

        r.dstp[x] = meanRound<T>(sum, mid, count);
    }
}

template<typename T>
inline MedRows<T> medRows(Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst, int y) noexcept {
    return MedRows<T>{ msk.row(y), msk.row(y), dmsk.row(y - 1), dmsk.row(y), dmsk.row(y + 1), dst.row(y), true, true };
}

// Interpolated row y of a frame size pass: edge mask rows y - 1 and y + 1, direction map rows y - 2, y and y + 2.
template<typename T>
inline MedRows<T> medRows2X(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst, int y) noexcept {
    return MedRows<T>{ msk.row(y - 1), msk.row(y + 1), dmsk.p + (y - 2) * dmsk.s, dmsk.row(y), dmsk.p + (y + 2) * dmsk.s, dst.row(y),
                       y > 1, y < c.height - 2 };
}

template<typename T>
void filterDirMap(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst) noexcept {
    copyPlane(dst, dmsk, c.width, c.height);
    for (int y = 1; y < c.height - 1; y++)
        filterDirRow(c, medRows(msk, dmsk, dst, y), 1, c.width - 1);
}

template<typename T>
void expandDirMap(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst) noexcept {
    copyPlane(dst, dmsk, c.width, c.height);
    for (int y = 1; y < c.height - 1; y++)
        expandDirRow(c, medRows(msk, dmsk, dst, y), 1, c.width - 1);
}

template<typename T>
void filterDirMap2X(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst, unsigned field) noexcept {
    copyPlane(dst, dmsk, c.width, c.height);
    for (int y = 2 - field; y < c.height - 1; y += 2)
        filterDirRow(c, medRows2X(c, msk, dmsk, dst, y), 1, c.width - 1);
}

template<typename T>
void expandDirMap2X(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst, unsigned field) noexcept {
    copyPlane(dst, dmsk, c.width, c.height);
    for (int y = 2 - field; y < c.height - 1; y += 2)
        expandDirRow(c, medRows2X(c, msk, dmsk, dst, y), 1, c.width - 1);
}

// mskp, mskpn, dmskp and dmskpn are the rows above and below the interpolated row dstp.
template<typename T>
inline void markRow(const Ctx<T> & c, const T * mskp, const T * mskpn, const T * dmskp, const T * dmskpn, T * dstp, int x0, int x1) noexcept {
    const T peak = static_cast<T>(c.peak);

    for (int x = x0; x < x1; x++) {
        if (mskp[x] != peak && mskpn[x] != peak)
            continue;

        int order[6];
        unsigned v = 0;

        if (dmskp[x - 1] != peak) order[v++] = dmskp[x - 1];
        if (dmskp[x] != peak) order[v++] = dmskp[x];
        if (dmskp[x + 1] != peak) order[v++] = dmskp[x + 1];
        if (dmskpn[x - 1] != peak) order[v++] = dmskpn[x - 1];
        if (dmskpn[x] != peak) order[v++] = dmskpn[x];
        if (dmskpn[x + 1] != peak) order[v++] = dmskpn[x + 1];

        if (v < 3)
            continue;

        sortSmall(order, v);

        const int mid = (v & 1) ? order[v / 2] : (order[(v - 1) / 2] + order[v / 2] + 1) / 2;
        const int lim = c.prm->limlut2[std::abs(mid - c.neutral) >> c.shift2];
        int sum = 0;
        unsigned count = 0;

        // The third test compares dmskp[x + 1] with dmskpn[x - 1], as in the AviSynth original.
        unsigned u = 0;
        if (std::abs(dmskp[x - 1] - dmskpn[x - 1]) <= lim || dmskp[x - 1] == peak || dmskpn[x - 1] == peak)
            u++;
        if (std::abs(dmskp[x] - dmskpn[x]) <= lim || dmskp[x] == peak || dmskpn[x] == peak)
            u++;
        if (std::abs(dmskp[x + 1] - dmskpn[x - 1]) <= lim || dmskp[x + 1] == peak || dmskpn[x + 1] == peak)
            u++;
        if (u < 2)
            continue;

        for (unsigned i = 0; i < v; i++) {
            if (std::abs(order[i] - mid) <= lim) {
                sum += order[i];
                count++;
            }
        }

        if (count < v - 2 || count < 2)
            continue;

        dstp[x] = meanRound<T>(sum, mid, count);
    }
}

template<typename T>
void markDirections2X(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst, unsigned field) noexcept {
    fillPlane(dst, c.width, c.height, c.peak);
    for (int y = 2 - field; y < c.height - 1; y += 2)
        markRow(c, msk.row(y - 1), msk.row(y + 1), dmsk.row(y - 1), dmsk.row(y + 1), dst.row(y), 1, c.width - 1);
}

template<typename T>
inline bool filterMapCandidate(const Ctx<T> & c, const T * mskp, const T * dmskp, int x) noexcept {
    return dmskp[x] != c.peak && mskp[x] == c.peak;
}

template<typename T>
inline void filterMapPixel(const Ctx<T> & c, const T * dmskpp, const T * dmskp, const T * dmskpn, T * dstp, int x) noexcept {
    const int peak = c.peak;
    const int width = c.width;

    int dir = (dmskp[x] - c.neutral) >> 2;
    const int lim = mx(std::abs(dir) * 2, 12 << c.shift);
    dir >>= c.shift;
    bool ict = false, icb = false;

    if (dir < 0) {
        for (int j = mx(-x, dir); j <= 0; j++) {
            if ((std::abs(dmskpp[x + j] - dmskp[x]) > lim && dmskpp[x + j] != peak) ||
                (dmskp[x + j] == peak && dmskpp[x + j] == peak) ||
                (std::abs(dmskp[x + j] - dmskp[x]) > lim && dmskp[x + j] != peak)) {
                ict = true;
                break;
            }
        }
    } else {
        for (int j = 0; j <= mn(width - x - 1, dir); j++) {
            if ((std::abs(dmskpp[x + j] - dmskp[x]) > lim && dmskpp[x + j] != peak) ||
                (dmskp[x + j] == peak && dmskpp[x + j] == peak) ||
                (std::abs(dmskp[x + j] - dmskp[x]) > lim && dmskp[x + j] != peak)) {
                ict = true;
                break;
            }
        }
    }

    if (ict) {
        if (dir < 0) {
            for (int j = 0; j <= mn(width - x - 1, std::abs(dir)); j++) {
                if ((std::abs(dmskpn[x + j] - dmskp[x]) > lim && dmskpn[x + j] != peak) ||
                    (dmskpn[x + j] == peak && dmskp[x + j] == peak) ||
                    (std::abs(dmskp[x + j] - dmskp[x]) > lim && dmskp[x + j] != peak)) {
                    icb = true;
                    break;
                }
            }
        } else {
            for (int j = mx(-x, -dir); j <= 0; j++) {
                if ((std::abs(dmskpn[x + j] - dmskp[x]) > lim && dmskpn[x + j] != peak) ||
                    (dmskpn[x + j] == peak && dmskp[x + j] == peak) ||
                    (std::abs(dmskp[x + j] - dmskp[x]) > lim && dmskp[x + j] != peak)) {
                    icb = true;
                    break;
                }
            }
        }

        if (icb)
            dstp[x] = static_cast<T>(peak);
    }
}

template<typename T>
inline void filterMapRow(const Ctx<T> & c, const T * mskp, const T * dmskpp, const T * dmskp, const T * dmskpn, T * dstp, int x0, int x1) noexcept {
    for (int x = x0; x < x1; x++)
        if (filterMapCandidate(c, mskp, dmskp, x))
            filterMapPixel(c, dmskpp, dmskp, dmskpn, dstp, x);
}

template<typename T>
void filterMap(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst) noexcept {
    copyPlane(dst, dmsk, c.width, c.height);
    for (int y = 1; y < c.height - 1; y++)
        filterMapRow(c, msk.row(y), dmsk.row(y - 1), dmsk.row(y), dmsk.row(y + 1), dst.row(y), 1, c.width - 1);
}

// Copies src to the rows 1 - field, 3 - field, ... of dst.
template<typename T>
void upscaleBy2(Plane<const T> src, Plane<T> dst, int width, int height, unsigned field) noexcept {
    for (int y = 0; y < height; y++)
        std::memcpy(dst.row(2 * y + 1 - field), src.row(y), width * sizeof(T));
}

// Rows around the interpolated row y of fillGaps2X; mskpp, mskpnn and dmskpp, dmskpn may lie outside the plane and are only read inside it.
template<typename T>
struct GapRows {
    const T * mskpp, * mskp, * mskpn, * mskpnn;
    const T * dmskpp, * dmskp, * dmskpn;
    T * dstp;
    unsigned y;
};

template<typename T>
inline GapRows<T> gapRows(Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst, unsigned y) noexcept {
    const ptrdiff_t yy = y;
    return GapRows<T>{ msk.p + (yy - 3) * msk.s, msk.row(yy - 1), msk.row(yy + 1), msk.p + (yy + 3) * msk.s,
                       dmsk.p + (yy - 2) * dmsk.s, dmsk.row(yy), dmsk.p + (yy + 2) * dmsk.s, dst.row(yy), y };
}

template<typename T>
inline bool gapCandidate(const Ctx<T> & c, const GapRows<T> & r, unsigned x) noexcept {
    return !(r.dmskp[x] != c.peak || (r.mskp[x] != c.peak && r.mskpn[x] != c.peak));
}

// Reads one sample right of the row (column width) when a gap runs to the right edge; the plane padding holds defined values.
template<typename T>
inline void gapPixel(const Ctx<T> & c, const GapRows<T> & r, unsigned x) noexcept {
    const int peak = c.peak;
    const int neutral = c.neutral;
    const int shift = c.shift;
    const int eight = 8 << shift;
    const int twenty = 20 << shift;
    const int fiveHundred = 500 << shift;
    const unsigned width = c.width;
    const unsigned height = c.height;
    const unsigned y = r.y;
    const T * mskpp = r.mskpp, * mskp = r.mskp, * mskpn = r.mskpn, * mskpnn = r.mskpnn;
    const T * dmskpp = r.dmskpp, * dmskp = r.dmskp, * dmskpn = r.dmskpn;

    unsigned u = x - 1, v = x + 1;
    int back = fiveHundred, forward = -fiveHundred;

    while (u) {
        if (dmskp[u] != peak) {
            back = dmskp[u];
            break;
        }
        if (mskp[u] != peak && mskpn[u] != peak)
            break;
        u--;
    }

    while (v < width) {
        if (dmskp[v] != peak) {
            forward = dmskp[v];
            break;
        }
        if (mskp[v] != peak && mskpn[v] != peak)
            break;
        v++;
    }

    bool tc = true, bc = true;
    int mint = fiveHundred, maxt = -twenty;
    int minb = fiveHundred, maxb = -twenty;

    for (unsigned j = u; j <= v; j++) {
        if (tc) {
            if (y <= 2 || dmskpp[j] == peak || (mskpp[j] != peak && mskp[j] != peak)) {
                tc = false;
                mint = maxt = twenty;
            } else {
                if (dmskpp[j] < mint)
                    mint = dmskpp[j];
                if (dmskpp[j] > maxt)
                    maxt = dmskpp[j];
            }
        }

        if (bc) {
            if (y >= height - 3 || dmskpn[j] == peak || (mskpn[j] != peak && mskpnn[j] != peak)) {
                bc = false;
                minb = maxb = twenty;
            } else {
                if (dmskpn[j] < minb)
                    minb = dmskpn[j];
                if (dmskpn[j] > maxb)
                    maxb = dmskpn[j];
            }
        }
    }

    if (maxt == -twenty)
        maxt = mint = twenty;
    if (maxb == -twenty)
        maxb = minb = twenty;

    const int thresh = mx(mx(std::abs(forward - neutral), std::abs(back - neutral)) / 4, eight, std::abs(mint - maxt), std::abs(minb - maxb));
    const unsigned lim = mn(mx(std::abs(forward - neutral), std::abs(back - neutral)) >> c.shift2, 6);
    if (std::abs(forward - back) <= thresh && (v - u - 1 <= lim || tc || bc)) {
        const float step = static_cast<float>(forward - back) / (v - u);
        for (unsigned j = 0; j < v - u - 1; j++)
            r.dstp[u + j + 1] = static_cast<T>(back + static_cast<int>(j * step + 0.5));
    }
}

template<typename T>
inline void gapRow(const Ctx<T> & c, const GapRows<T> & r, unsigned x0, unsigned x1) noexcept {
    for (unsigned x = x0; x < x1; x++)
        if (gapCandidate(c, r, x))
            gapPixel(c, r, x);
}

template<typename T>
void fillGaps2X(const Ctx<T> & c, Plane<const T> msk, Plane<const T> dmsk, Plane<T> dst, unsigned field) noexcept {
    copyPlane(dst, dmsk, c.width, c.height);
    for (unsigned y = 2 - field; y < static_cast<unsigned>(c.height) - 1; y += 2)
        gapRow(c, gapRows(msk, dmsk, dst, y), 1, c.width - 1);
}

// Rows of interpolateLattice for the interpolated row dstpn; dmskp is updated in place, so pixels run left to right.
template<typename T>
struct LatRows {
    const T * omskp, * omskn;
    T * dmskp;
    const T * dstp;
    T * dstpn;
    const T * dstpnn;
};

// Low variance around x: the vertical mean, no direction.
template<typename T>
inline bool latticeFlat(const Ctx<T> & c, const LatRows<T> & r, int x) noexcept {
    const int shift = c.shift;
    const T * dstp = r.dstp, * dstpnn = r.dstpnn;
    const unsigned sum = (dstp[x - 1] + dstp[x] + dstp[x + 1] +
                          dstpnn[x - 1] + dstpnn[x] + dstpnn[x + 1]) >> shift;
    const unsigned sumsq = (dstp[x - 1] >> shift) * (dstp[x - 1] >> shift) + (dstp[x] >> shift) * (dstp[x] >> shift) + (dstp[x + 1] >> shift) * (dstp[x + 1] >> shift) +
                           (dstpnn[x - 1] >> shift) * (dstpnn[x - 1] >> shift) + (dstpnn[x] >> shift) * (dstpnn[x] >> shift) + (dstpnn[x + 1] >> shift) * (dstpnn[x + 1] >> shift);
    return 6 * sumsq - sum * sum < 576;
}

// A local minimum or maximum in both rows: the vertical mean.
template<typename T>
inline bool latticeExtremum(const Ctx<T> & c, const LatRows<T> & r, int x) noexcept {
    const int three = 3 << c.shift;
    const T * dstp = r.dstp, * dstpnn = r.dstpnn;
    return x > 1 && x < c.width - 2 &&
           ((dstp[x] < mx(dstp[x - 2], dstp[x - 1]) - three && dstp[x] < mx(dstp[x + 2], dstp[x + 1]) - three &&
             dstpnn[x] < mx(dstpnn[x - 2], dstpnn[x - 1]) - three && dstpnn[x] < mx(dstpnn[x + 2], dstpnn[x + 1]) - three) ||
            (dstp[x] > mn(dstp[x - 2], dstp[x - 1]) + three && dstp[x] > mn(dstp[x + 2], dstp[x + 1]) + three &&
             dstpnn[x] > mn(dstpnn[x - 2], dstpnn[x - 1]) + three && dstpnn[x] > mn(dstpnn[x + 2], dstpnn[x + 1]) + three));
}

// Search around the direction of x (dmskp[x] still unchanged); true with the value and direction if one fits.
template<typename T>
inline bool latticeSearch(const Ctx<T> & c, const LatRows<T> & r, int x, int lim, unsigned * valOut, int * dirOut) noexcept {
    const int peak = c.peak;
    const int width = c.width;
    const Params & d = *c.prm;
    const T * omskp = r.omskp, * omskn = r.omskn, * dstp = r.dstp, * dstpnn = r.dstpnn;
    const T * dmskp = r.dmskp;

    int dir = (dmskp[x] - c.neutral + (1 << (c.shift2 - 1))) >> c.shift2;
    const int uStart = (dir - 2 < 0) ? mx(-x + 1, dir - 2, -width + 2 + x) : mn(x - 1, dir - 2, width - 2 - x);
    const int uStop = (dir + 2 < 0) ? mx(-x + 1, dir + 2, -width + 2 + x) : mn(x - 1, dir + 2, width - 2 - x);
    unsigned min = d.nt8;
    unsigned val = (dstp[x] + dstpnn[x] + 1) / 2;

    for (int u = uStart; u <= uStop; u++) {
        const unsigned diff = std::abs(dstp[x - 1] - dstpnn[x - u - 1]) + std::abs(dstp[x] - dstpnn[x - u]) + std::abs(dstp[x + 1] - dstpnn[x - u + 1]) +
                              std::abs(dstpnn[x - 1] - dstp[x + u - 1]) + std::abs(dstpnn[x] - dstp[x + u]) + std::abs(dstpnn[x + 1] - dstp[x + u + 1]);
        if (diff < min &&
            ((omskp[x - 1 + u] != peak && std::abs(omskp[x - 1 + u] - dmskp[x]) <= lim) ||
             (omskp[x + u] != peak && std::abs(omskp[x + u] - dmskp[x]) <= lim) ||
             (omskp[x + 1 + u] != peak && std::abs(omskp[x + 1 + u] - dmskp[x]) <= lim)) &&
            ((omskn[x - 1 - u] != peak && std::abs(omskn[x - 1 - u] - dmskp[x]) <= lim) ||
             (omskn[x - u] != peak && std::abs(omskn[x - u] - dmskp[x]) <= lim) ||
             (omskn[x + 1 - u] != peak && std::abs(omskn[x + 1 - u] - dmskp[x]) <= lim))) {
            const unsigned diff2 = std::abs(dstp[x + (u >> 1) - 1] - dstpnn[x - (u >> 1) - 1]) +
                                   std::abs(dstp[x + (u >> 1)] - dstpnn[x - (u >> 1)]) +
                                   std::abs(dstp[x + (u >> 1) + 1] - dstpnn[x - (u >> 1) + 1]);
            if (diff2 < d.nt4 &&
                (((std::abs(omskp[x + (u >> 1)] - omskn[x - (u >> 1)]) <= lim ||
                   std::abs(omskp[x + (u >> 1)] - omskn[x - ((u + 1) >> 1)]) <= lim) &&
                  omskp[x + (u >> 1)] != peak) ||
                 ((std::abs(omskp[x + ((u + 1) >> 1)] - omskn[x - (u >> 1)]) <= lim ||
                   std::abs(omskp[x + ((u + 1) >> 1)] - omskn[x - ((u + 1) >> 1)]) <= lim) &&
                  omskp[x + ((u + 1) >> 1)] != peak))) {
                if ((std::abs(dmskp[x] - omskp[x + (u >> 1)]) <= lim || std::abs(dmskp[x] - omskp[x + ((u + 1) >> 1)]) <= lim) &&
                    (std::abs(dmskp[x] - omskn[x - (u >> 1)]) <= lim || std::abs(dmskp[x] - omskn[x - ((u + 1) >> 1)]) <= lim)) {
                    val = (dstp[x + (u >> 1)] + dstp[x + ((u + 1) >> 1)] +
                           dstpnn[x - (u >> 1)] + dstpnn[x - ((u + 1) >> 1)] + 2) / 4;
                    min = diff;
                    dir = u;
                }
            }
        }
    }

    if (min == d.nt8)
        return false;
    *valOut = val;
    *dirOut = dir;
    return true;
}

// Short search in a fixed range when latticeSearch finds nothing; sets *found if a candidate lies between the two rows.
template<typename T>
inline void latticeFallback(const Ctx<T> & c, const LatRows<T> & r, int x, unsigned * valOut, int * dirOut, bool * found) noexcept {
    const int width = c.width;
    const T * dstp = r.dstp, * dstpnn = r.dstpnn;
    const int dt = 4 >> c.ssw;
    const int uStart2 = mx(-x + 1, -dt);
    const int uStop2 = mn(width - 2 - x, dt);
    const unsigned minm = mn(dstp[x], dstpnn[x]);
    const unsigned maxm = mx(dstp[x], dstpnn[x]);
    unsigned min = c.prm->nt7;
    unsigned val = (dstp[x] + dstpnn[x] + 1) / 2;
    int dir = 0;

    for (int u = uStart2; u <= uStop2; u++) {
        const int p1 = dstp[x + (u >> 1)] + dstp[x + ((u + 1) >> 1)];
        const int p2 = dstpnn[x - (u >> 1)] + dstpnn[x - ((u + 1) >> 1)];
        const unsigned diff = std::abs(dstp[x - 1] - dstpnn[x - u - 1]) + std::abs(dstp[x] - dstpnn[x - u]) + std::abs(dstp[x + 1] - dstpnn[x - u + 1]) +
                              std::abs(dstpnn[x - 1] - dstp[x + u - 1]) + std::abs(dstpnn[x] - dstp[x + u]) + std::abs(dstpnn[x + 1] - dstp[x + u + 1]) +
                              std::abs(p1 - p2);
        if (diff < min) {
            const unsigned valt = (p1 + p2 + 2) / 4;
            if (valt >= minm && valt <= maxm) {
                val = valt;
                min = diff;
                dir = u;
            }
        }
    }

    *valOut = val;
    *dirOut = dir;
    *found = min != c.prm->nt7;
}

// The steps after the direction test of latticePixel, with the flat and extremum tests already done.
template<typename T>
inline void latticeFinish(const Ctx<T> & c, const LatRows<T> & r, int x, int lim) noexcept {
    unsigned val;
    int dir;
    if (latticeSearch(c, r, x, lim, &val, &dir)) {
        r.dstpn[x] = static_cast<T>(val);
        r.dmskp[x] = static_cast<T>(c.neutral + (dir << c.shift2));
        return;
    }
    bool found;
    latticeFallback(c, r, x, &val, &dir, &found);
    r.dstpn[x] = static_cast<T>(val);
    r.dmskp[x] = static_cast<T>(found ? c.neutral + (dir << c.shift2) : c.neutral);
}

// Reads one sample left and right of the row at x = 0 and x = width - 1; the plane padding holds defined values.
template<typename T>
inline void latticePixel(const Ctx<T> & c, const LatRows<T> & r, int x) noexcept {
    const int neutral = c.neutral;
    const int peak = c.peak;
    T * dmskp = r.dmskp, * dstpn = r.dstpn;
    const int mean = (r.dstp[x] + r.dstpnn[x] + 1) / 2;

    const int dir = dmskp[x];
    const int lim = c.prm->limlut2[std::abs(dir - neutral) >> c.shift2];

    if (dir == peak || (std::abs(dmskp[x] - dmskp[x - 1]) > lim && std::abs(dmskp[x] - dmskp[x + 1]) > lim)) {
        dstpn[x] = static_cast<T>(mean);
        if (dir != peak)
            dmskp[x] = static_cast<T>(neutral);
        return;
    }

    if (lim < (9 << c.shift) && latticeFlat(c, r, x)) {
        dstpn[x] = static_cast<T>(mean);
        dmskp[x] = static_cast<T>(peak);
        return;
    }

    if (latticeExtremum(c, r, x)) {
        dstpn[x] = static_cast<T>(mean);
        dmskp[x] = static_cast<T>(neutral);
        return;
    }

    latticeFinish(c, r, x, lim);
}

template<typename T>
inline LatRows<T> latRows(Plane<const T> omsk, Plane<T> dmsk, Plane<T> dst, int y) noexcept {
    return LatRows<T>{ omsk.row(y - 1), omsk.row(y + 1), dmsk.row(y), dst.row(y - 1), dst.row(y), dst.row(y + 1) };
}

// The row copied over the one interpolateLattice does not reach.
template<typename T>
inline void latticeEdgeRow(const Ctx<T> & c, Plane<T> dst, unsigned field) noexcept {
    if (field)
        std::memcpy(dst.row(c.height - 1), dst.row(c.height - 2), c.width * sizeof(T));
    else
        std::memcpy(dst.row(0), dst.row(1), c.width * sizeof(T));
}

template<typename T>
void interpolateLattice(const Ctx<T> & c, Plane<const T> omsk, Plane<T> dmsk, Plane<T> dst, unsigned field) noexcept {
    latticeEdgeRow(c, dst, field);
    for (int y = 2 - field; y < c.height - 1; y += 2) {
        const LatRows<T> r = latRows(omsk, dmsk, dst, y);
        for (int x = 0; x < c.width; x++)
            latticePixel(c, r, x);
    }
}

template<typename T>
inline void postProcessRow(const Ctx<T> & c, const T * nmskp, const T * omskp, const T * dstpp, T * dstp, const T * dstpn, int x0, int x1) noexcept {
    for (int x = x0; x < x1; x++) {
        const int lim = c.prm->limlut2[std::abs(nmskp[x] - c.neutral) >> c.shift2];
        if (std::abs(nmskp[x] - omskp[x]) > lim && omskp[x] != c.peak && omskp[x] != c.neutral)
            dstp[x] = static_cast<T>((dstpp[x] + dstpn[x] + 1) / 2);
    }
}

template<typename T>
void postProcess(const Ctx<T> & c, Plane<const T> nmsk, Plane<const T> omsk, Plane<T> dst, unsigned field) noexcept {
    for (int y = 2 - field; y < c.height - 1; y += 2)
        postProcessRow(c, nmsk.row(y), omsk.row(y), dst.row(y - 1), dst.row(y), dst.row(y + 1), 0, c.width);
}

template<typename T>
inline T blur1h(const T * s, int x) noexcept {
    return static_cast<T>(((s[x - 3] + s[x + 3]) * 291u + (s[x - 2] + s[x + 2]) * 3539u + (s[x - 1] + s[x + 1]) * 15862u + s[x] * 26152u + 32768u) / 65536u);
}

template<typename T>
inline void blur1hEdges(const T * srcp, T * dstp, int width) noexcept {
    dstp[0] = static_cast<T>((srcp[3] * 582u + srcp[2] * 7078u + srcp[1] * 31724u + srcp[0] * 26152u + 32768u) / 65536u);
    dstp[1] = static_cast<T>((srcp[4] * 582u + srcp[3] * 7078u + (srcp[0] + srcp[2]) * 15862u + srcp[1] * 26152u + 32768u) / 65536u);
    dstp[2] = static_cast<T>((srcp[5] * 582u + (srcp[0] + srcp[4]) * 3539u + (srcp[1] + srcp[3]) * 15862u + srcp[2] * 26152u + 32768u) / 65536u);
    int x = width - 3;
    dstp[x] = static_cast<T>((srcp[x - 3] * 582u + (srcp[x - 2] + srcp[x + 2]) * 3539u + (srcp[x - 1] + srcp[x + 1]) * 15862u + srcp[x] * 26152u + 32768u) / 65536u); x++;
    dstp[x] = static_cast<T>((srcp[x - 3] * 582u + srcp[x - 2] * 7078u + (srcp[x - 1] + srcp[x + 1]) * 15862u + srcp[x] * 26152u + 32768u) / 65536u); x++;
    dstp[x] = static_cast<T>((srcp[x - 3] * 582u + srcp[x - 2] * 7078u + srcp[x - 1] * 31724u + srcp[x] * 26152u + 32768u) / 65536u);
}

template<typename T>
inline void blur1vRow(const T * s3p, const T * s2p, const T * spp, const T * sp, const T * spn, const T * s2n, const T * s3n, T * dstp, int x0, int x1) noexcept {
    for (int x = x0; x < x1; x++)
        dstp[x] = static_cast<T>(((s3p[x] + s3n[x]) * 291u + (s2p[x] + s2n[x]) * 3539u + (spp[x] + spn[x]) * 15862u + sp[x] * 26152u + 32768u) / 65536u);
}

// The three rows at the top and bottom, where the kernel is mirrored.
template<typename T>
inline void blur1vEdges(Plane<const T> src, Plane<T> dst, int width, int height) noexcept {
    for (int i = 0; i < 3; i++) {
        const int y = i;
        const T * sp = src.row(y), * spn = src.row(y + 1), * s2n = src.row(y + 2), * s3n = src.row(y + 3);
        T * dstp = dst.row(y);
        for (int x = 0; x < width; x++) {
            if (i == 0)
                dstp[x] = static_cast<T>((s3n[x] * 582u + s2n[x] * 7078u + spn[x] * 31724u + sp[x] * 26152u + 32768u) / 65536u);
            else if (i == 1)
                dstp[x] = static_cast<T>((s3n[x] * 582u + s2n[x] * 7078u + (src.row(y - 1)[x] + spn[x]) * 15862u + sp[x] * 26152u + 32768u) / 65536u);
            else
                dstp[x] = static_cast<T>((s3n[x] * 582u + (src.row(y - 2)[x] + s2n[x]) * 3539u + (src.row(y - 1)[x] + spn[x]) * 15862u + sp[x] * 26152u + 32768u) / 65536u);
        }
    }
    for (int i = 0; i < 3; i++) {
        const int y = height - 3 + i;
        const T * s3p = src.row(y - 3), * s2p = src.row(y - 2), * spp = src.row(y - 1), * sp = src.row(y);
        T * dstp = dst.row(y);
        for (int x = 0; x < width; x++) {
            if (i == 0)
                dstp[x] = static_cast<T>((s3p[x] * 582u + (s2p[x] + src.row(y + 2)[x]) * 3539u + (spp[x] + src.row(y + 1)[x]) * 15862u + sp[x] * 26152u + 32768u) / 65536u);
            else if (i == 1)
                dstp[x] = static_cast<T>((s3p[x] * 582u + s2p[x] * 7078u + (spp[x] + src.row(y + 1)[x]) * 15862u + sp[x] * 26152u + 32768u) / 65536u);
            else
                dstp[x] = static_cast<T>((s3p[x] * 582u + s2p[x] * 7078u + spp[x] * 31724u + sp[x] * 26152u + 32768u) / 65536u);
        }
    }
}

template<typename T>
void gaussianBlur1(const Ctx<T> & c, Plane<const T> src, Plane<T> tmp, Plane<T> dst) noexcept {
    const int width = c.width, height = c.height;
    for (int y = 0; y < height; y++) {
        const T * srcp = src.row(y);
        T * dstp = tmp.row(y);
        blur1hEdges(srcp, dstp, width);
        for (int x = 3; x < width - 3; x++)
            dstp[x] = blur1h(srcp, x);
    }

    const Plane<const T> t{ tmp.p, tmp.s };
    blur1vEdges(t, dst, width, height);
    for (int y = 3; y < height - 3; y++)
        blur1vRow(t.row(y - 3), t.row(y - 2), t.row(y - 1), t.row(y), t.row(y + 1), t.row(y + 2), t.row(y + 3), dst.row(y), 0, width);
}

template<typename T>
inline void derivPixel(int Ix, int Iy, int * x2, int * y2, int * xy, int x) noexcept {
    x2[x] = (Ix * Ix) / 2;
    y2[x] = (Iy * Iy) / 2;
    xy[x] = (Ix * Iy) >> 1;
}

template<typename T>
inline void derivRow(const T * srcpp, const T * srcp, const T * srcpn, int * x2, int * y2, int * xy, int x0, int x1, int shift) noexcept {
    for (int x = x0; x < x1; x++)
        derivPixel<T>((srcp[x + 1] - srcp[x - 1]) >> shift, (srcpp[x] - srcpn[x]) >> shift, x2, y2, xy, x);
}

// srcpp and srcpn are the rows used for Iy: the row itself on the first and last row.
template<typename T>
inline void derivRowEdges(const T * srcpp, const T * srcp, const T * srcpn, int * x2, int * y2, int * xy, int width, int shift) noexcept {
    derivPixel<T>((srcp[1] - srcp[0]) >> shift, (srcpp[0] - srcpn[0]) >> shift, x2, y2, xy, 0);
    const int x = width - 1;
    derivPixel<T>((srcp[x] - srcp[x - 1]) >> shift, (srcpp[x] - srcpn[x]) >> shift, x2, y2, xy, x);
}

template<typename T>
void calcDerivatives(const Ctx<T> & c, Plane<const T> src, int * x2, int * y2, int * xy) noexcept {
    const int width = c.width, height = c.height;
    for (int y = 0; y < height; y++) {
        const T * srcp = src.row(y);
        const T * srcpp = y == 0 ? srcp : src.row(y - 1);
        const T * srcpn = y == height - 1 ? srcp : src.row(y + 1);
        int * rx2 = x2 + static_cast<ptrdiff_t>(width) * y, * ry2 = y2 + static_cast<ptrdiff_t>(width) * y, * rxy = xy + static_cast<ptrdiff_t>(width) * y;
        derivRowEdges(srcpp, srcp, srcpn, rx2, ry2, rxy, width, c.shift);
        derivRow(srcpp, srcp, srcpn, rx2, ry2, rxy, 1, width - 1, c.shift);
    }
}

inline int blurS2h(const int * s, int x) noexcept {
    return ((s[x - 4] + s[x + 4]) * 339 + (s[x - 3] + s[x + 3]) * 1951 + (s[x - 2] + s[x + 2]) * 6809 + (s[x - 1] + s[x + 1]) * 14415 + s[x] * 18508 + 32768) >> 16;
}

inline void blurS2hEdges(const int * srcp, int * dstp, int width) noexcept {
    int x = 0;
    dstp[x] = (srcp[x + 4] * 678 + srcp[x + 3] * 3902 + srcp[x + 2] * 13618 + srcp[x + 1] * 28830 + srcp[x] * 18508 + 32768) >> 16; x++;
    dstp[x] = (srcp[x + 4] * 678 + srcp[x + 3] * 3902 + srcp[x + 2] * 13618 + (srcp[x - 1] + srcp[x + 1]) * 14415 + srcp[x] * 18508 + 32768) >> 16; x++;
    dstp[x] = (srcp[x + 4] * 678 + srcp[x + 3] * 3902 + (srcp[x - 2] + srcp[x + 2]) * 6809 + (srcp[x - 1] + srcp[x + 1]) * 14415 + srcp[x] * 18508 + 32768) >> 16; x++;
    dstp[x] = (srcp[x + 4] * 678 + (srcp[x - 3] + srcp[x + 3]) * 1951 + (srcp[x - 2] + srcp[x + 2]) * 6809 + (srcp[x - 1] + srcp[x + 1]) * 14415 + srcp[x] * 18508 + 32768) >> 16;
    x = width - 4;
    dstp[x] = (srcp[x - 4] * 678 + (srcp[x - 3] + srcp[x + 3]) * 1951 + (srcp[x - 2] + srcp[x + 2]) * 6809 + (srcp[x - 1] + srcp[x + 1]) * 14415 + srcp[x] * 18508 + 32768) >> 16; x++;
    dstp[x] = (srcp[x - 4] * 678 + srcp[x - 3] * 3902 + (srcp[x - 2] + srcp[x + 2]) * 6809 + (srcp[x - 1] + srcp[x + 1]) * 14415 + srcp[x] * 18508 + 32768) >> 16; x++;
    dstp[x] = (srcp[x - 4] * 678 + srcp[x - 3] * 3902 + srcp[x - 2] * 13618 + (srcp[x - 1] + srcp[x + 1]) * 14415 + srcp[x] * 18508 + 32768) >> 16; x++;
    dstp[x] = (srcp[x - 4] * 678 + srcp[x - 3] * 3902 + srcp[x - 2] * 13618 + srcp[x - 1] * 28830 + srcp[x] * 18508 + 32768) >> 16;
}

inline void blurS2vRow(const int * const r[9], int * dstp, int x0, int x1) noexcept {
    for (int x = x0; x < x1; x++)
        dstp[x] = ((r[0][x] + r[8][x]) * 339 + (r[1][x] + r[7][x]) * 1951 + (r[2][x] + r[6][x]) * 6809 + (r[3][x] + r[5][x]) * 14415 + r[4][x] * 18508 + 32768) >> 18;
}

// The four rows at the top and bottom, where the kernel is mirrored.
inline void blurS2vEdges(const int * src, int * dst, int width, int height) noexcept {
    auto row = [&](int y) { return src + static_cast<ptrdiff_t>(width) * y; };
    for (int i = 0; i < 4; i++) {
        const int y = i;
        int * dstp = dst + static_cast<ptrdiff_t>(width) * y;
        const int * sp = row(y), * spn = row(y + 1), * s2n = row(y + 2), * s3n = row(y + 3), * s4n = row(y + 4);
        for (int x = 0; x < width; x++) {
            switch (i) {
            case 0: dstp[x] = (s4n[x] * 678 + s3n[x] * 3902 + s2n[x] * 13618 + spn[x] * 28830 + sp[x] * 18508 + 32768) >> 18; break;
            case 1: dstp[x] = (s4n[x] * 678 + s3n[x] * 3902 + s2n[x] * 13618 + (row(y - 1)[x] + spn[x]) * 14415 + sp[x] * 18508 + 32768) >> 18; break;
            case 2: dstp[x] = (s4n[x] * 678 + s3n[x] * 3902 + (row(y - 2)[x] + s2n[x]) * 6809 + (row(y - 1)[x] + spn[x]) * 14415 + sp[x] * 18508 + 32768) >> 18; break;
            default: dstp[x] = (s4n[x] * 678 + (row(y - 3)[x] + s3n[x]) * 1951 + (row(y - 2)[x] + s2n[x]) * 6809 + (row(y - 1)[x] + spn[x]) * 14415 + sp[x] * 18508 + 32768) >> 18; break;
            }
        }
    }
    for (int i = 0; i < 4; i++) {
        const int y = height - 4 + i;
        int * dstp = dst + static_cast<ptrdiff_t>(width) * y;
        const int * sp = row(y), * spp = row(y - 1), * s2p = row(y - 2), * s3p = row(y - 3), * s4p = row(y - 4);
        for (int x = 0; x < width; x++) {
            switch (i) {
            case 0: dstp[x] = (s4p[x] * 678 + (s3p[x] + row(y + 3)[x]) * 1951 + (s2p[x] + row(y + 2)[x]) * 6809 + (spp[x] + row(y + 1)[x]) * 14415 + sp[x] * 18508 + 32768) >> 18; break;
            case 1: dstp[x] = (s4p[x] * 678 + s3p[x] * 3902 + (s2p[x] + row(y + 2)[x]) * 6809 + (spp[x] + row(y + 1)[x]) * 14415 + sp[x] * 18508 + 32768) >> 18; break;
            case 2: dstp[x] = (s4p[x] * 678 + s3p[x] * 3902 + s2p[x] * 13618 + (spp[x] + row(y + 1)[x]) * 14415 + sp[x] * 18508 + 32768) >> 18; break;
            default: dstp[x] = (s4p[x] * 678 + s3p[x] * 3902 + s2p[x] * 13618 + spp[x] * 28830 + sp[x] * 18508 + 32768) >> 18; break;
            }
        }
    }
}

// The vertical pass shifts by 18, not 16, as in the AviSynth original; xy can be negative, so both passes use >>.
inline void gaussianBlurSqrt2(const int * src, int * tmp, int * dst, int width, int height) noexcept {
    for (int y = 0; y < height; y++) {
        const int * srcp = src + static_cast<ptrdiff_t>(width) * y;
        int * dstp = tmp + static_cast<ptrdiff_t>(width) * y;
        blurS2hEdges(srcp, dstp, width);
        for (int x = 4; x < width - 4; x++)
            dstp[x] = blurS2h(srcp, x);
    }

    blurS2vEdges(tmp, dst, width, height);
    for (int y = 4; y < height - 4; y++) {
        const int * r[9];
        for (int i = 0; i < 9; i++)
            r[i] = tmp + static_cast<ptrdiff_t>(width) * (y - 4 + i);
        blurS2vRow(r, dst + static_cast<ptrdiff_t>(width) * y, 0, width);
    }
}

template<typename T>
inline void cornerRow(const Ctx<T> & c, const T * mskp, const T * dstpp, T * dstp, const T * dstpn,
                      const int * x2, const int * y2, const int * xy, const int * x2n, const int * y2n, const int * xyn, int x0, int x1) noexcept {
    for (int x = x0; x < x1; x++) {
        if (mskp[x] == c.peak || mskp[x] == c.neutral)
            continue;

        const int c1 = static_cast<int>(x2[x] * y2[x] - xy[x] * xy[x] - 0.09f * (x2[x] + y2[x]) * (x2[x] + y2[x]));
        const int c2 = static_cast<int>(x2n[x] * y2n[x] - xyn[x] * xyn[x] - 0.09f * (x2n[x] + y2n[x]) * (x2n[x] + y2n[x]));
        if (c1 > 775 || c2 > 775)
            dstp[x] = static_cast<T>((dstpp[x] + dstpn[x] + 1) / 2);
    }
}

// x2, y2 and xy hold one row per source row (plane width wide); row y of the output reads source rows (y - 1) / 2 and the next.
template<typename T>
void postProcessCorner(const Ctx<T> & c, Plane<const T> msk, Plane<T> dst, const int * x2, const int * y2, const int * xy, unsigned field) noexcept {
    const int width = c.width;
    for (int y = 8 - field, i = 3; y < c.height - 7; y += 2, i++) {
        const ptrdiff_t o = static_cast<ptrdiff_t>(width) * i;
        cornerRow(c, msk.row(y), dst.row(y - 1), dst.row(y), dst.row(y + 1), x2 + o, y2 + o, xy + o, x2 + o + width, y2 + o + width, xy + o + width, 4, width - 4);
    }
}

template<typename T>
constexpr StageTable<T> scalarStages() noexcept {
    StageTable<T> t{};
    t.buildEdgeMask = buildEdgeMask<T>;
    t.erode = erode<T>;
    t.dilate = dilate<T>;
    t.removeSmallHorzGaps = removeSmallHorzGaps<T>;
    t.calcDirections = calcDirections<T>;
    t.filterDirMap = filterDirMap<T>;
    t.expandDirMap = expandDirMap<T>;
    t.markDirections2X = markDirections2X<T>;
    t.filterDirMap2X = filterDirMap2X<T>;
    t.expandDirMap2X = expandDirMap2X<T>;
    t.filterMap = filterMap<T>;
    t.fillGaps2X = fillGaps2X<T>;
    t.interpolateLattice = interpolateLattice<T>;
    t.postProcess = postProcess<T>;
    t.gaussianBlur1 = gaussianBlur1<T>;
    t.calcDerivatives = calcDerivatives<T>;
    t.postProcessCorner = postProcessCorner<T>;
    return t;
}

} // namespace EEDI2_SCALAR_NS
} // namespace eedi2

#endif

/*
**   EEDI2 - AviSynth+ interface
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

#include <memory>
#include <string>

#include <avisynth.h>

#include "Core.h"
#include "Version.h"

namespace {

// Argument list of the original AviSynth plugin, plus opt.
const char * const kSignature = "c[mthresh]i[lthresh]i[vthresh]i[estr]i[dstr]i[maxd]i[field]i[map]i[nt]i[pp]i[opt]i";

class EEDI2Avs : public GenericVideoFilter {
    std::unique_ptr<eedi2::Engine> engine;
    int planes[4];
    int planeCount = 0;
    unsigned field = 0, fieldS = 0;
    bool hasV8 = false;

public:
    EEDI2Avs(PClip clip, const AVSValue & args, IScriptEnvironment * env) : GenericVideoFilter(clip) {
        if (vi.IsY()) {
            planes[0] = PLANAR_Y;
            planeCount = 1;
        } else if (vi.IsPlanarRGB() || vi.IsPlanarRGBA()) {
            planes[0] = PLANAR_G;
            planes[1] = PLANAR_B;
            planes[2] = PLANAR_R;
            planeCount = 3;
        } else if (vi.IsPlanar() && (vi.IsYUV() || vi.IsYUVA())) {
            planes[0] = PLANAR_Y;
            planes[1] = PLANAR_U;
            planes[2] = PLANAR_V;
            planeCount = 3;
        } else {
            env->ThrowError("EEDI2: only planar Y, YUV and RGB input supported, convert YUY2 with ConvertToYV16()");
        }
        if (vi.IsYUVA() || vi.IsPlanarRGBA())
            planes[planeCount++] = PLANAR_A;

        if (vi.BitsPerComponent() > 16)
            env->ThrowError("EEDI2: only 8-16 bits integer input supported");
        if (vi.width < 8)
            env->ThrowError("EEDI2: the clip's width must be greater than or equal to 8");
        if (vi.height < 7)
            env->ThrowError("EEDI2: the clip's height must be greater than or equal to 7");

        eedi2::Args a;
        auto getInt = [&](int index, int def) { return args[index].AsInt(def); };
        a.mthresh = getInt(1, a.mthresh);
        a.lthresh = getInt(2, a.lthresh);
        a.vthresh = getInt(3, a.vthresh);
        a.estr = getInt(4, a.estr);
        a.dstr = getInt(5, a.dstr);
        a.maxd = getInt(6, a.maxd);
        int f = getInt(7, -1);
        a.map = getInt(8, a.map);
        a.nt = getInt(9, a.nt);
        a.pp = getInt(10, a.pp);
        const int opt = getInt(11, -1);

        if (f < -2 || f > 3)
            env->ThrowError("EEDI2: field must be -2, -1, 0, 1, 2 or 3");

        eedi2::Params prm;
        const std::string error = eedi2::makeParams(a, vi.BitsPerComponent(), &prm);
        if (!error.empty())
            env->ThrowError("EEDI2: %s", error.c_str());

        eedi2::Isa isa;
        if (!eedi2::selectIsa(opt, &isa))
            env->ThrowError("EEDI2: opt=%d is not supported by this CPU or build", opt);

        // -2 and -1 take the start field from the clip's parity: top field first starts with field 1.
        if (f == -2)
            f = child->GetParity(0) ? 3 : 2;
        else if (f == -1)
            f = child->GetParity(0) ? 1 : 0;
        fieldS = f;
        field = f == 2 ? 0 : f == 3 ? 1 : f;

        engine.reset(new eedi2::Engine(prm, isa, vi.width, vi.height));

        if (a.map == 0 || a.map == 3) {
            vi.height *= 2;
            vi.SetFieldBased(false);
        }

        try {
            env->CheckVersion(8);
            hasV8 = true;
        } catch (const AvisynthError &) {
            hasV8 = false;
        }
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment * env) override {
        PVideoFrame src = child->GetFrame(n, env);
        PVideoFrame dst = hasV8 ? env->NewVideoFrameP(vi, &src) : env->NewVideoFrame(vi);

        unsigned f = field;
        if (fieldS > 1)
            f = (n & 1) ? (fieldS == 2 ? 1 : 0) : (fieldS == 2 ? 0 : 1);

        const int bytes = vi.ComponentSize();
        try {
            for (int i = 0; i < planeCount; i++) {
                const int p = planes[i];
                engine->processPlane(src->GetReadPtr(p), src->GetPitch(p), dst->GetWritePtr(p), dst->GetPitch(p),
                                     src->GetRowSize(p) / bytes, src->GetHeight(p),
                                     (p == PLANAR_U || p == PLANAR_V) ? vi.GetPlaneWidthSubsampling(p) : 0, f);
            }
        } catch (const std::bad_alloc &) {
            env->ThrowError("EEDI2: out of memory");
        }

        return dst;
    }

    int __stdcall SetCacheHints(int cachehints, int frame_range) override {
        return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
};

AVSValue __cdecl eedi2Create(AVSValue args, void * userData, IScriptEnvironment * env) {
    return new EEDI2Avs(args[0].AsClip(), args, env);
}

}

#ifdef _WIN32
#define EEDI2_AVS_EXPORT extern "C" __declspec(dllexport)
#else
#define EEDI2_AVS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

const AVS_Linkage * AVS_linkage = nullptr;

EEDI2_AVS_EXPORT const char * __stdcall AvisynthPluginInit3(IScriptEnvironment * env, const AVS_Linkage * const vectors) {
    AVS_linkage = vectors;
    env->AddFunction("EEDI2", kSignature, eedi2Create, nullptr);
    return "EEDI2 " EEDI2_VERSION;
}

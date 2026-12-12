/*
**   EEDI2 - VapourSynth interface (port by HolyWu)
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

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "Core.h"
#include "Version.h"

namespace {

struct EEDI2Data {
    VSNode * node = nullptr;
    const VSVideoInfo * vi = nullptr;
    VSVideoInfo vi2{};
    unsigned field = 0, fieldS = 0;
    std::unique_ptr<eedi2::Engine> engine;
};

const VSFrame * VS_CC eedi2GetFrame(int n, int activationReason, void * instanceData, void ** frameData, VSFrameContext * frameCtx, VSCore * core, const VSAPI * vsapi) {
    EEDI2Data * d = static_cast<EEDI2Data *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        const VSFrame * src = vsapi->getFrameFilter(n, d->node, frameCtx);
        VSFrame * dst = vsapi->newVideoFrame(&d->vi2.format, d->vi2.width, d->vi2.height, src, core);

        unsigned field = d->field;
        if (d->fieldS > 1)
            field = (n & 1) ? (d->fieldS == 2 ? 1 : 0) : (d->fieldS == 2 ? 0 : 1);

        try {
            for (int plane = 0; plane < d->vi->format.numPlanes; plane++)
                d->engine->processPlane(vsapi->getReadPtr(src, plane), vsapi->getStride(src, plane),
                                        vsapi->getWritePtr(dst, plane), vsapi->getStride(dst, plane),
                                        vsapi->getFrameWidth(src, plane), vsapi->getFrameHeight(src, plane),
                                        plane ? d->vi->format.subSamplingW : 0, field);
        } catch (const std::bad_alloc &) {
            vsapi->freeFrame(src);
            vsapi->freeFrame(dst);
            vsapi->setFilterError("EEDI2: out of memory", frameCtx);
            return nullptr;
        }

        vsapi->freeFrame(src);
        return dst;
    }

    return nullptr;
}

void VS_CC eedi2Free(void * instanceData, VSCore * core, const VSAPI * vsapi) {
    EEDI2Data * d = static_cast<EEDI2Data *>(instanceData);
    vsapi->freeNode(d->node);
    delete d;
}

void VS_CC eedi2Create(const VSMap * in, VSMap * out, void * userData, VSCore * core, const VSAPI * vsapi) {
    std::unique_ptr<EEDI2Data> d{ new EEDI2Data };
    int err;

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);
    d->vi2 = *d->vi;

    try {
        if (!vsh::isConstantVideoFormat(d->vi) || d->vi->format.sampleType != stInteger || d->vi->format.bitsPerSample > 16)
            throw std::string{ "only constant format 8-16 bits integer input supported" };

        if (d->vi->width < 8)
            throw std::string{ "the clip's width must be greater than or equal to 8" };

        if (d->vi->height < 7)
            throw std::string{ "the clip's height must be greater than or equal to 7" };

        auto getInt = [&](const char * name, int def) {
            const int v = vsh::int64ToIntS(vsapi->mapGetInt(in, name, 0, &err));
            return err ? def : v;
        };

        const int field = vsh::int64ToIntS(vsapi->mapGetInt(in, "field", 0, nullptr));
        eedi2::Args a;
        a.mthresh = getInt("mthresh", a.mthresh);
        a.lthresh = getInt("lthresh", a.lthresh);
        a.vthresh = getInt("vthresh", a.vthresh);
        a.estr = getInt("estr", a.estr);
        a.dstr = getInt("dstr", a.dstr);
        a.maxd = getInt("maxd", a.maxd);
        a.map = getInt("map", a.map);
        a.nt = getInt("nt", a.nt);
        a.pp = getInt("pp", a.pp);
        const int opt = getInt("opt", -1);

        if (field < 0 || field > 3)
            throw std::string{ "field must be 0, 1, 2 or 3" };

        eedi2::Params prm;
        const std::string error = eedi2::makeParams(a, d->vi->format.bitsPerSample, &prm);
        if (!error.empty())
            throw error;

        eedi2::Isa isa;
        if (!eedi2::selectIsa(opt, &isa))
            throw std::string{ "opt=" } + std::to_string(opt) + " is not supported by this CPU or build";

        d->fieldS = field;
        d->field = field == 2 ? 0 : field == 3 ? 1 : field;

        if (a.map == 0 || a.map == 3)
            d->vi2.height *= 2;

        d->engine.reset(new eedi2::Engine(prm, isa, d->vi->width, d->vi->height));
    } catch (const std::string & error) {
        vsapi->mapSetError(out, ("EEDI2: " + error).c_str());
        vsapi->freeNode(d->node);
        return;
    }

    VSFilterDependency deps[] = { { d->node, rpStrictSpatial } };
    vsapi->createVideoFilter(out, "EEDI2", &d->vi2, eedi2GetFrame, eedi2Free, fmParallel, deps, 1, d.get(), core);
    d.release();
}

}

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin * plugin, const VSPLUGINAPI * vspapi) {
    vspapi->configPlugin("com.holywu.eedi2", "eedi2", "EEDI2", VS_MAKE_VERSION(EEDI2_VERSION_MAJOR, EEDI2_VERSION_MINOR), VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction("EEDI2",
                             "clip:vnode;"
                             "field:int;"
                             "mthresh:int:opt;"
                             "lthresh:int:opt;"
                             "vthresh:int:opt;"
                             "estr:int:opt;"
                             "dstr:int:opt;"
                             "maxd:int:opt;"
                             "map:int:opt;"
                             "nt:int:opt;"
                             "pp:int:opt;"
                             "opt:int:opt;",
                             "clip:vnode;",
                             eedi2Create, nullptr, plugin);
}

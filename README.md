Description
===========

EEDI2 resizes an image by 2x in the vertical direction by copying the existing image to 2*y(n) and interpolating the missing field. It is intended for edge-directed interpolation for deinterlacing (i.e. not really made for resizing a normal image, but can do that as well).

Ported from AviSynth plugin http://bengal.missouri.edu/~kes25c/

One library serves VapourSynth (API 4, R55 or newer) and AviSynth+ (3.6 or newer). SSE2, SSE4.1, AVX, AVX2 (x86) and NEON (arm64) code paths are picked at runtime; every path gives the same output as the C code.


How it works
============

Dotted lines show which parameter controls which step. `map` 1, 2 and 3 stop at the step named in the chart and show its result.

```mermaid
flowchart TD
    IN["Input: every other line<br/>of the output"] --> EDGE["Build the edge map"]
    EDGE --> CLEAN["Clean the edge map<br/>(map=1)"]
    CLEAN --> DIR["Find the edge directions"]
    DIR --> FILT["Filter and extend<br/>the directions (map=2)"]
    FILT --> UP["Double the height of image,<br/>edge map and directions"]
    UP --> FILL["Fill in the directions of<br/>the missing lines (map=3)"]
    FILL --> INT["Interpolate the missing lines<br/>along the directions"]
    INT --> PP["Replace problem areas with<br/>vertical interpolation"]

    P1(["mthresh, lthresh, vthresh"]) -.-> EDGE
    P2(["estr, dstr"]) -.-> CLEAN
    P3(["maxd"]) -.-> DIR
    P4(["nt"]) -.-> DIR
    P4 -.-> INT
    P5(["field"]) -.-> UP
    P6(["pp"]) -.-> PP
```

Usage
=====

    core.eedi2.EEDI2(clip clip, int field[, int mthresh=10, int lthresh=20, int vthresh=20, int estr=2, int dstr=4, int maxd=24, int map=0, int nt=50, int pp=1, int opt=-1])

* clip: Clip to process. Any planar format with integer sample type of 8-16 bit depth is supported.

* field: Controls which field in the resized image the original image will be copied to.
  * 0 = bottom field
  * 1 = top field
  * 2 = alternates each frame, starts with bottom
  * 3 = alternates each frame, starts with top

* mthresh, lthresh, vthresh: These all control edge detection used for building the initial edge map. mthresh is the edge magnitude threshold... its range is from 0 to 255, lower values will detect weaker edges. lthresh is the laplacian threshold... its range is 0 to 510, lower values will detect weaker lines. vthresh is the variance threshold... its range is 0 to a large number, lower values will detect weaker edges. Use the "map" option to tweak these settings as needed.

* estr, dstr: These are used for dilation and erosion of the edge map. estr sets the required number of edge pixels (<=) in a 3x3 area, in which the center pixel has been detected as an edge pixel, for the center pixel to be removed from the edge map. dstr sets the required number of edge pixels (>=) in a 3x3 area, in which the center pixel has not been detected as an edge pixel, for the center pixel to be added to the edge map. Use the "map" option to tweak these settings as needed.

* maxd: Sets the maximum pixel search distance for determining the interpolation direction. Larger values will be able to connect edges and lines of smaller slope but can lead to artifacts. Sometimes using a smaller maxd will give better results than a larger setting. The maximum possible value for maxd is 29.

* map: Allows one of three possible maps to be shown.
  * 0 = no map
  * 1 = edge map (Edge pixels will be set to 255 and non-edge pixels will be set to 0)
  * 2 = original scale direction map
  * 3 = 2x scale direction map

* nt: Defines a noise threshold between pixels in the sliding vectors, this is used to set initial starting values. Lower values should reduce artifacts but sacrifice edge reconstruction... while higher values should improve edge recontruction but lead to more artifacts. The possible range of values is 0 to 256.

* pp: Enables two optional post-processing modes aimed at reducing artifacts by identifying problem areas and then using plain vertical linear interpolation in those parts. Using the pp modes will slow down processing and can cause some loss of edge directedness.
  * 0 = no post-processing
  * 1 = check for spatial consistency of final interpolation directions
  * 2 = check for junctions and corners
  * 3 = do both 1 and 2

* opt: Instruction set. An error is raised if the CPU or the build lacks the one requested.
  * -1 = best available (default)
  * 0 = C
  * 1 = SSE2
  * 2 = SSE4.1
  * 3 = AVX
  * 4 = AVX2
  * 5 = NEON


AviSynth+
=========

    EEDI2(clip, int mthresh=10, int lthresh=20, int vthresh=20, int estr=2, int dstr=4, int maxd=24, int field=-1, int map=0, int nt=50, int pp=1, int opt=-1)

* The argument list is that of the original AviSynth plugin, plus `opt`, so existing scripts keep working.
* field takes two more values than in VapourSynth, both using the clip's parity (`AssumeTFF()`/`AssumeBFF()`):
  * -2 = alternates each frame, starts with the field given by the parity (top field first: 3, else 2)
  * -1 = the field given by the parity (top field first: 1, else 0), the default
* Input: planar 8-16 bit integer Y, YUV and RGB, with or without alpha; the alpha plane is processed like the luma plane. YUY2 is rejected: convert it with `ConvertToYV16()` first.
* With map=0 and map=3 the output is frame based, as in the original plugin.
* The output is identical to the VapourSynth interface for the same input. The filter is `MT_NICE_FILTER`.

```
LWLibavVideoSource("interlaced.mkv")
AssumeTFF()
SeparateFields()
EEDI2(field=-2)
```


Compilation
===========

```
meson setup build
ninja -C build
```

If no system VapourSynth development files are found, the vendored API 4 headers in `include/vapoursynth` are used; the AviSynth+ headers are vendored in `include/avisynth`. On Windows, `build.bat` builds `build\eedi2.dll` with clang-cl or MSVC and a static runtime.

`build/kernel_test` (also run by `meson test`) compares every instruction set this CPU offers with the C code on synthetic planes; `kernel_test --bench` times them.


Installation
============

Download the prebuilt wheels from the [latest release](https://github.com/Selur/VapourSynth-EEDI2/releases/latest).

Every push builds Python wheels for Windows x64, Linux x86_64 and macOS arm64 (see `.github/workflows/build-wheels.yml`); tagged releases (`v*`) attach them to a GitHub release. The wheel installs the plugin into the VapourSynth plugin folder of the Python package, so it is autoloaded:

```
pip install vapoursynth_eedi2-*.whl
```

For other VapourSynth installs (installer, system package) and for AviSynth+, copy the library from the `EEDI2-<version>-<platform>.zip` archive of the release into the plugin folder (or load it with `LoadPlugin`).

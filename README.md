# hyperdiamond

**4-D sensor data on the D4 lattice, in one C++23 header.**

![A diamond's Doppler slice: rhombic dodecahedra on staggered FCC sites, one tracked target](docs/diamond_slice.png)

A 4-D radar measures distance, azimuth, elevation and Doppler. The usual way to hold that is a
4-D array, a grid of tiny hypercubes. hyperdiamond holds it on the **D4 lattice** instead, where
every cell is a **24-cell** (also called the *hyper-diamond* or *octaplex*), the one regular 4-D
polytope with no 3-D counterpart. Its cells pack tighter than hypercubes, and each one meets 24
neighbors, all the same distance away, across 24 identical octahedral facets.

hyperdiamond provides:

- **`tessar<T>`**: a dense 4-D tensor with named, coordinated axes: the familiar radar cube.
- **`diamond<T>`**: data on the D4 lattice, stored densely with no wasted cells.
- **`tess2diamond` / `diamond2tess`** to convert between the two.
- The lattice's algebra: **Hurwitz quaternions**, the 24 units that name the facets, and all
  **1,152 symmetries**.
- JSON files, and fixed-layout frames for zero-copy shared memory.

The repository also holds two programs built on the header:

- **hypertrack**, a radar tracker: detection, sensor fusion, tracking and time to collision.
- **hyperscope**, a PyVista viewer for 4-D scenes.

To see a diamond straight away: `python3 hyperscope.py example.json`.

| File | What it is |
|---|---|
| `hyperdiamond.hpp` | The library. Header-only; standard library only. |
| `hypertrack.cpp` | Example: three simulated radars → D4 detection → fused EKF tracks → time to collision. |
| `hyperscope.py` | Viewer for tessars, diamonds, NumPy arrays, CSV point clouds and hypertrack scenes. |
| `example.json` | An example diamond: one frame from hypertrack's front radar, with its three targets as regions T1 to T3. |

## Contents

- [Why D4](#why-d4)
- [Quick start](#quick-start)
- [tessar](#tessar)
- [diamond](#diamond)
- [Conversions](#conversions)
- [The algebra](#the-algebra)
- [Files and frames](#files-and-frames)
- [hypertrack](#hypertrack)
- [hyperscope](#hyperscope)
- [Limits](#limits)
- [Building](#building)
- [Using with Signet](#using-with-signet)
- [References](#references)

## Why D4

D4 is every integer point (i, j, k, l) whose coordinates add up to an even number: a 4-D
checkerboard. Every point's cell, the region nearer to it than to any other point, is a 24-cell.

| | Hypercube grid (Z4) | D4 lattice |
|---|---|---|
| Nearest neighbors | 8 across faces, then 72 more at √2, √3 and 2 | **24**, all at √2, one across each facet |
| Mean-squared quantization error, equal density | 0.0833 (1/12) | **0.0766**, about 8% lower (0.37 dB) |
| Worst-case quantization error, equal density | 1 | **0.84**, 16% lower |
| Symmetries fixing a point | 384 | **1,152** |
| 3-D slice at fixed l | a cubic grid | a face-centered cubic (FCC) grid, shifted half a cell per slice |

For radar, the 24 equal neighbors matter most. A target moving diagonally across distance,
angle and Doppler stays facet-connected to its neighbors instead of being split across corners,
so detections fragment less. The quantization gain is real but modest, and this README won't
oversell it.

**The two caveats that decide whether D4 helps you:**

1. **"Equidistant" only holds in index units.** Meters, degrees and m/s share no metric, so each
   axis has to be scaled to its own resolution cell (one index step = one resolution cell) before
   the lattice's isotropy means anything. hyperdiamond works in index units throughout and keeps
   the physical coordinates on the axes.
2. **A cube sampled on a hypercube grid doesn't become D4 for free.** At the same index spacing,
   D4 is the even half of the cubic grid, and each odd cell sits the same distance from 8 D4
   sites. Converting therefore either drops half the cells or spreads them (see
   [Conversions](#conversions)). D4 pays off most when detections or point clouds are snapped
   straight onto it (`nearest_site`), or when the sensor's own sampling is chosen for it.

## Quick start

```cpp
#include "hyperdiamond.hpp"
#include <cstdio>
namespace hd = hyperdiamond;

int main() {
    using hd::axis;
    hd::tessar<float> cube({axis::uniform("distance", "m", 0.625, 1.25, 48),
                            axis::uniform("azimuth", "deg", -57.5, 5.0, 24),
                            axis::uniform("elevation", "deg", -8.75, 2.5, 8),
                            axis::uniform("doppler", "m/s", -16.0, 1.0, 32)});
    for (auto& v : cube.data()) v = 1.0f;          // a noise floor
    cube[20, 12, 4, 10] = 400.0f;                  // one target (C++23 multidimensional [])

    auto d = hd::tess2diamond(cube, hd::policy::max);   // onto D4: half the cells
    d.find_regions(100.0);                              // facet-connected regions above 100
    for (const auto& id : d.region_ids())
        std::printf("%s at %.1f m, %.0f m/s\n", id.c_str(),
                    *d.region(id).peak("distance"), *d.region(id).peak("doppler"));
    hd::save("cube.json", d);                           // view it: python3 hyperscope.py cube.json
}
```

```sh
g++ -std=c++23 -O2 example.cpp -o example     # or clang++
```

## tessar

A `tessar<T>` is a dense 4-D array with a name, units and coordinates on each axis, stored with
axis 0 outermost. `T` is `float`, `double`, or `std::complex` of either. An empty cell is NaN.
The first axis is the tessar's *domain*. Its coordinates need not be evenly spaced.

| Member | What it does |
|---|---|
| `t[i, j, k, l]`, `t[index4]`, `t.at(index4)` | Cell access (`at` checks bounds) |
| `t.axes()`, `t.extents()`, `t.size()`, `t.data()` | Shape and storage |
| `t.for_each(f)` | `f(index4, T&)` over every cell |
| `t.peak()`, `t.peak(axis)` | The strongest cell, or its coordinate on one axis |
| `t.support(axis)`, `t.support()` | How far the occupied cells reach, to their edges: `[lo, hi]`, or a 4 × 2 box |
| `t.signature()` | The occupied cells cropped to their bounding box, with their regions |
| `t.regions()`, `t.region_ids()`, `t.region(id)` | Named groups of cells; one region on its own |
| `t.add_region(r)` | Adds a region; every cell must be occupied and in no other region |
| `t.project(axis)` | A series along one axis: the strongest cell across the other three |
| `t.line(axis, {a, b, c})` | The line along one axis through the cells nearest those coordinates |
| `tessar<T>::wrap(axes, span)` | A tessar over someone else's memory, with no copy |
| `outer(axes, a, b, c, d)` | The outer product of four series |

An axis is named by its index or by its name: `t.peak(3)` is `t.peak("doppler")`.

## diamond

A `diamond<T>` holds the sites (i, j, k, l) whose index sum has one parity: 0 for D4 itself, 1
for its other half. Its axes must be evenly spaced, and the last one needs an even length.

**Layout.** Sites are stored densely as (i, j, k, l / 2), with l innermost and contiguous. The
low bit of l isn't stored, because it follows from i + j + k and the parity. So a diamond uses
exactly half the memory of the tessar it came from, with no checkerboard holes:

```
tessar (Z4)                 diamond (D4, parity 0)       storage, per (i, j, k)
l:  0 1 2 3 4 5 6 7         l:  0 . 2 . 4 . 6 .   (i+j+k even)   [l0 l2 l4 l6]
    ■ ■ ■ ■ ■ ■ ■ ■             . 1 . 3 . 5 . 7   (i+j+k odd)    [l1 l3 l5 l7]
```

Everything a tessar has, a diamond has too: `peak`, `support`, `signature`, `regions`, `region`,
`project`, `line`, `wrap`. On top of that, it has what the lattice gives:

| Member | What it does |
|---|---|
| `d.position(site)`, `d.nearest(x)` | Physical coordinates of a site; the nearest site to a point |
| `d.for_each_facet(site, f)` | `f(k, neighbor)`: the site across each facet, where it's in range; `k` indexes `facets` and `hurwitz_units` |
| `d.jumps(offsets)` | How far through storage each lattice offset lands, one table for each low bit of l |
| `d.has_margin(site, m)` | True when every site within `m` steps is in range |
| `d.for_each_in_layer(l, f)` | The FCC layer at one l |
| `d.find_regions(threshold)`, `d.find_regions(pred)` | Facet-connected groups of sites, as regions `R0`, `R1`, … (largest first) |
| `d.parity()`, `d.offset(site)`, `d.site_of(offset)` | The lattice bookkeeping |

**Fast neighborhoods.** `jumps` turns any set of lattice offsets into constant jumps through
storage. In an inner loop over l at fixed (i, j, k), the low bit of l alternates, so each step
picks one of two fixed tables. hypertrack's CFAR runs this way:

```cpp
const auto t = d.jumps(hd::facets);              // two tables of 24 jumps
const float* v = d.data().data();
for (std::size_t n = 0; n < d.size(); ++n) {
    const auto s = d.site_of(n);
    if (!d.has_margin(s, 1)) continue;
    float sum = 0;
    for (auto o : t[s[3] & 1]) sum += v[n + o];   // the site across each facet
}
```

`support` of a diamond reaches one full step either side of a site, not half a step, because a
24-cell's vertices lie one step along each axis.

## Conversions

```cpp
hd::tessar<float>  t = hd::diamond2tess(d);                      // lossless
hd::diamond<float> d = hd::tess2diamond(t, hd::policy::max);    // see below
```

`diamond2tess` copies each site into its cell, leaves the other half empty, and marks the tessar
as D4 (`t.lattice()`). Converting that tessar back with `policy::exact` returns the same diamond,
bit for bit.

`tess2diamond` needs evenly spaced axes, and gives an odd last axis one extra empty coordinate.
What happens to the off-lattice half depends on the policy:

| Policy | Each D4 site gets | Use it for |
|---|---|---|
| `exact` (default) | its own cell; refuses if an off-lattice cell is occupied | tessars already on D4 |
| `decimate` | its own cell; the rest are dropped | a quick look; loses half the samples |
| `split` | its own cell plus an eighth of each of its 8 off-lattice neighbors | power data, where energy should be kept |
| `max` | the strongest of itself and its 8 off-lattice neighbors | detection: no target falls between sites |

A tessar marked D4 keeps its own parity. Its regions carry over: lattice cells stay put, and an
off-lattice cell joins a neighboring site.

## The algebra

D4 is the Hurwitz quaternions (the quaternions whose coordinates are all integers or all
half-integers) multiplied by (1 + i). The units of that ring, the 24 quaternions of norm 1, form
the binary tetrahedral group and are the vertices of a 24-cell. hyperdiamond uses them to name
the facets, so facet `k` is `hurwitz_units[k]` carried onto the lattice:

| Name | What it is |
|---|---|
| `hurwitz` | A Hurwitz quaternion in doubled integer coordinates: `*`, `conj`, `norm`, `valid` |
| `hurwitz_units` | The 24 units; `hurwitz_units[0]` is 1 |
| `cayley` | `cayley[i][j]` is the index of `hurwitz_units[i] * hurwitz_units[j]`: the group's Cayley table |
| `to_offset`, `to_hurwitz` | (1 + i) h and its inverse: quaternions ↔ lattice offsets |
| `facets` | The offset across each of the 24 facets: `facets[k] == to_offset(hurwitz_units[k])` |
| `layer_facets` | The 12 facets within one layer of l: the 12 faces of the layer's rhombic dodecahedra |
| `vertices` | The offset to each of the 24 cells that touch only at a vertex: twice that vertex |
| `symmetries()` | All 1,152 symmetries that fix a site (the Weyl group W(F4)); `[0]` is the identity |
| `symmetry` | `s(v)`, `s * t`, `s.inverse()`, `s.permutation()`: which facet each facet becomes |
| `transform(values, s)` | 24 per-facet values (weights, a template) carried by a symmetry: integer lookups, no trigonometry |
| `nearest_site(x, parity)` | The nearest lattice point to any point (Conway and Sloane's algorithm) |

```cpp
static_assert(hd::cayley[2][4] == hd::find_unit({0, 0, 0, 2}));   // i * j == k
const auto& g = hd::symmetries();                                   // 1,152 of them
auto turned = hd::transform(weights, g[700]);                       // per-facet weights, moved
```

The tables are built at compile time and checked with `static_assert`s: the units form a group,
the facets are the 24 shortest offsets, and `nearest_site` handles known cases. `hd::verify()`
runs the checks too slow for the compiler: the 1,152 symmetries are distinct, each permutes the
facets, they're closed under composition, and `nearest_site` never misses a nearer site (20,000
random points). It returns an empty string on success.

The symmetries act on lattice *offsets* (differences between sites), so they move per-facet
weights and neighborhoods. They don't model motion: a constant-velocity target shears the
(distance, Doppler) plane, and no symmetry does that. hypertrack's motion model is an ordinary
Kalman filter for that reason.

## Files and frames

**JSON.** `save`, `load_tessar`, `load_diamond`, `to_json` and `tessar_from_json` read and
write this format:

```json
{"axes": [{"name": "distance", "units": "m", "coords": [0.625, 1.875, ...]}, ...three more...],
 "values": [[[[null, 1.03, ...]]]],
 "regions": [{"id": "T2", "cells": [[16, 9, 3, 10], [16, 10, 3, 9], ...]}],
 "lattice": {"type": "D4", "parity": 0}}
```

- `values` nest with axis 0 outermost, and `null` marks an empty cell.
- Complex values are written as `{"re": [...], "im": [...]}`, with the same nesting in each.
- `regions` and `lattice` are optional; a diamond is saved as its D4 tessar.
- `to_json(x, false)` leaves out `lattice`, for readers that don't know it.

**Shared memory.** `write_frame(buffer, x)` writes a 64-byte-aligned `frame_header` (dtype,
parity, extents, uniform axes) followed by the raw cells. A consumer then calls
`wrap_frame<hd::diamond<float>>(buffer)` and gets a diamond that views the buffer without
copying. The IPC itself (shared memory, a ring, signalling) is left to you.

## hypertrack

![hypertrack's scene in hyperscope: three tracks, Doppler-colored lattice cells, time to collision](docs/scene.png)

hypertrack is a complete example of a perception pipeline on the lattice. Three radars on a car
(front, and front corners at ±50°) each produce a 48 × 24 × 8 × 32 tessar per frame. For each
radar:

1. `tess2diamond(cube, policy::max)` puts the cube on D4.
2. **CA-CFAR** on the lattice. The guard cells are the 48 sites across each facet and each
   vertex, which `policy::max` can spread a target into. The training cells are the 24 facets doubled. All
   offsets come from `jumps`.
3. `find_regions` groups detections into facet-connected regions. Each region's power-weighted centroid
   becomes one measurement: distance, azimuth, elevation and Doppler.
4. Each measurement updates an **EKF**. The state is position and velocity in the vehicle frame;
   the Jacobian is numeric; association is a greedy global nearest neighbor with a χ² gate.
   Tracks are confirmed after 3 hits and dropped after 2 misses (tentative) or 10 (confirmed).
   Fragments near a track that has already been updated are dropped, and two tracks on one
   target are merged.
5. **Time to collision**: when each confirmed track's relative path first enters the car's
   footprint, within 10 s.

Each radar's diamond is saved with its regions renamed to the tracks they fed, so the tensor
itself says which cells are which target.

```sh
g++ -std=c++23 -O2 hypertrack.cpp -o hypertrack
./hypertrack --selftest
./hypertrack --simulate                      # 80 frames, 20 Hz -> scene/
./hypertrack --simulate --raw --cube-every 1 --frames 20 --out run    # also the raw cubes
./hypertrack --input run --out rerun         # track recorded cubes: run/scene.json, run/cubes/*.json
python3 hyperscope.py scene --truth
```

The simulated scene, after 80 frames (4 s). The run takes about 4 seconds here, simulation
included:

| Target | Track | Position error | Velocity error | Time to collision (truth) |
|---|---|---|---|---|
| Lead car, closing at 6 m/s | T2 | 0.04 m | 0.10 m/s | 2.90 s (2.90 s) |
| Cyclist crossing from the left | T3 | 0.26 m | 0.48 m/s | 0.07 s (0.06 s) |
| Car in the next lane | T1 | 0.14 m | 0.17 m/s | none (none) |

There were no false tracks. `--input` mode reproduces the simulated run's tracks exactly from
the saved cubes. `--alpha` sets the CFAR threshold (default 8, about 9 dB over the local mean).

## hyperscope

```sh
pip install pyvista numpy          # imageio too, for --movie
python3 hyperscope.py example.json                 # slice view, with a slider through the fourth axis
python3 hyperscope.py example.json --view color    # strongest cell per 3-D position, colored by Doppler
python3 hyperscope.py example.json --cartesian     # distance/azimuth/elevation drawn as x, y, z
python3 hyperscope.py tessar.json --view volume    # a tessar's maximum over the fourth axis
python3 hyperscope.py scene --truth                # hypertrack output, with a frame slider
python3 hyperscope.py scene --movie scene.mp4      # or .gif
python3 hyperscope.py data.npy                     # any 4-D NumPy array
python3 hyperscope.py points.csv                   # columns: four coordinates, then a value
```

- `--screenshot file.png` renders without a window.
- `--threshold` (dB over the median, default 10) chooses which cells to draw.

In a diamond's slice view, each site is drawn as a **rhombic dodecahedron**, the exact 3-D
section of its 24-cell. The sites sit on that slice's FCC grid, and the grid moves half a cell
as you move the slider. A diamond's slices aren't aligned 3-D arrays, and hyperscope never draws
them as if they were.

`example.json` is frame 40 of `hypertrack --simulate`, from the front radar: the diamond images
here are drawn from it, and the tessar is the same frame before conversion.

| Tessar, maximum over Doppler | Diamond, colored by Doppler |
|---|---|
| ![](docs/tessar_volume.png) | ![](docs/diamond_color.png) |

## Limits

- Diamond axes must be evenly spaced, and the last axis needs an even length.
- Converting from a hypercube grid costs half the samples, or spreads them (see the caveats
  under [Why D4](#why-d4)).
- `find_regions` and the queries are written for clarity, not for speed. The `jumps` path is
  the fast one.
- JSON is fine for frames of a few hundred thousand cells; use `write_frame` for live data.
- hypertrack's sensor rig and scene are fixed in the source; it's an example, not a product.

## Building

hyperdiamond needs C++23 for the multidimensional `operator[]`. It's tested with GCC 13.3 and
Clang 18.1 on Linux. It's clean under `-Wall -Wextra -Wpedantic -Wshadow -Wconversion` on GCC, and on Clang
apart from `-Wsign-conversion`.
`std::mdspan` is used only if your standard library has it: then `t.mdspan()` and `d.mdspan()`
view the storage, and the diamond's mdspan is (i, j, k, l / 2).

hyperscope needs Python 3.10+, NumPy and PyVista. It renders without a display, as in CI.

## Using with Signet

[Signet](https://signet-lang.org/documentation) is a coordination language that wires programs
in different languages together, passing typed results between them. Its `tessar` type uses
the same JSON as hyperdiamond, so a Signet system can hand tessars to a hyperdiamond program and
read its results back.

hypertrack runs as a Signet module without changes. When it's built where Signet's `signet.hpp`
is on the include path, it reads its ports from its `// signet:` line: three tessars, the track
state from the previous pass, and the frame interval. It writes the new state, the time to
collision, and the front radar's diamond with regions named for tracks. That needs a Signet that
builds C++ modules as C++23 (planned for 26.b.0.1.9.6):

```
for k = 0:79
  connect(k, sensors.frame)
  run(sensors)
  connect(sensors.front!, hypertrack.front)
  connect(sensors.front_left!, hypertrack.front_left)
  connect(sensors.front_right!, hypertrack.front_right)
  if k > 0 then
    connect(hypertrack.state!, hypertrack.prior)
  end if
  run(hypertrack)
next k
echo(regions(hypertrack.tracked!))
echo(support(region(hypertrack.tracked!, "T2"), "distance"))
```

Signet doesn't yet know the `lattice` marker, so hypertrack writes its Signet output without it.

## References

- J. H. Conway and N. J. A. Sloane, *Sphere Packings, Lattices and Groups*, 3rd ed., Springer,
  1999. D4, its nearest-point algorithm (ch. 20), and second moments (ch. 2).
- H. S. M. Coxeter, *Regular Polytopes*, 3rd ed., Dover, 1973. The 24-cell.
- J. H. Conway and D. A. Smith, *On Quaternions and Octonions*, A K Peters, 2003. Hurwitz
  quaternions and the binary tetrahedral group.

## License

MIT. See `LICENSE`.

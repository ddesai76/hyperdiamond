#!/usr/bin/env python3
# hyperscope.py:  SEE 4-D SENSOR SCENES: TESSARS, DIAMONDS AND TRACKS
# AUTHOR:         DANIEL DESAI
# UPDATED:        2026-12-03
# VERSION:        0.1.0
"""hyperscope: a PyVista viewer for 4-D sensor data.

  hyperscope.py cube.json                 a tessar or diamond (hyperdiamond JSON, or a Signet Signal)
  hyperscope.py cube.npy                  any 4-D NumPy array
  hyperscope.py points.csv                four coordinate columns and a value column
  hyperscope.py scene/                    hypertrack output: tracks, detections, sensors, diamonds

Views: slice (a 3-D slice through the fourth axis, with a slider), color (the strongest
cell at each 3-D position, colored by its fourth coordinate), volume (tessars), scene.
A diamond's slices are drawn as rhombic dodecahedra, the 3-D sections of its 24-cells,
on their staggered face-centered cubic sites.
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np
import pyvista as pv

BACKGROUND, FOREGROUND, AMBER = "#14161a", "#d8dbe0", "#ffb000"
TRACK_COLORS = ["#ffb000", "#4cc9f0", "#f72585", "#80ed99", "#b388ff", "#ff7f50", "#e0e0e0"]
CMAP = "inferno"


# ---------------------------------------------------------------- data

class Cells:
    """Occupied cells: coords (N, 4) in physical units, values (N,), region labels (N,),
    axes [(name, units, coords)], parity (None for a full grid, 0 or 1 for D4)."""

    def __init__(self, coords, values, labels, axes, parity=None, name=""):
        self.coords = np.asarray(coords, float).reshape(-1, 4)
        self.values = np.asarray(values, float)
        self.labels = np.asarray(labels, object)
        self.axes, self.parity, self.name = axes, parity, name

    @property
    def is_diamond(self):
        return self.parity is not None

    def index(self, a, x):
        """Fractional index along axis a (linear beyond the ends)."""
        c = self.axes[a][2]
        if len(c) == 1:
            return np.zeros_like(np.asarray(x, float))
        i = np.interp(x, c, np.arange(len(c)))
        lo, hi = x < c[0], x > c[-1]
        i = np.where(lo, (x - c[0]) / (c[1] - c[0]), i)
        return np.where(hi, len(c) - 1 + (x - c[-1]) / (c[-1] - c[-2]), i)

    def physical(self, a, i):
        c = self.axes[a][2]
        if len(c) == 1:
            return np.full_like(np.asarray(i, float), c[0])
        x = np.interp(i, np.arange(len(c)), c)
        x = np.where(i < 0, c[0] + i * (c[1] - c[0]), x)
        return np.where(i > len(c) - 1, c[-1] + (i - len(c) + 1) * (c[-1] - c[-2]), x)


def cells_from_tessar(t, name=""):
    axes = [(a["name"], a.get("units", ""), np.asarray(a["coords"], float)) for a in t["axes"]]
    raw = t["values"]
    v = np.array(raw, dtype=object)
    if v.ndim != 4:
        raise ValueError(f"{name}: values are not 4-D")
    first = next((x for x in v.flat if x is not None), None)
    if isinstance(first, dict):                                # complex: plot the magnitude
        v = np.vectorize(lambda x: math.hypot(x["re"], x["im"]) if x else np.nan, otypes=[float])(v)
    else:
        v = np.array(raw, dtype=float)
    lat = t.get("lattice") or {}
    parity = int(lat.get("parity", 0)) & 1 if lat.get("type") == "D4" else None
    idx = np.argwhere(~np.isnan(v))
    labels = np.full(len(idx), "", object)
    if t.get("regions"):
        pos = {tuple(i): n for n, i in enumerate(map(tuple, idx))}
        for r in t["regions"]:
            for c in r["cells"]:
                if tuple(c) in pos:
                    labels[pos[tuple(c)]] = r["id"]
    coords = np.stack([axes[a][2][idx[:, a]] for a in range(4)], axis=1) if len(idx) else np.zeros((0, 4))
    return Cells(coords, v[tuple(idx.T)], labels, axes, parity, name)


def load_cells(path):
    ext = os.path.splitext(path)[1].lower()
    name = os.path.basename(path)
    if ext == ".npy":
        v = np.load(path)
        if v.ndim != 4:
            raise ValueError(f"{name}: a {v.ndim}-D array; hyperscope takes 4-D")
        v = np.abs(v) if np.iscomplexobj(v) else v.astype(float)
        t = {"axes": [{"name": f"axis{a}", "coords": list(range(v.shape[a]))} for a in range(4)], "values": v.tolist()}
        return cells_from_tessar(t, name)
    if ext == ".csv":
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        head, data = rows[0], np.array(rows[1:], float)
        if data.shape[1] < 5:
            raise ValueError(f"{name}: needs four coordinate columns and a value column")
        axes = []
        for a in range(4):
            u = np.unique(data[:, a])
            m = re.match(r"\s*([^(\[]+?)\s*[(\[]\s*([^)\]]*)\s*[)\]]", head[a])   # name (units)
            axes.append((m.group(1) if m else head[a].strip(), m.group(2) if m else "", u))
        return Cells(data[:, :4], data[:, 4], np.full(len(data), "", object), axes, None, name)
    with open(path) as f:
        j = json.load(f)
    if isinstance(j.get("value"), dict):                       # a Signet Signal
        j = j["value"]
    return cells_from_tessar(j, name)


def threshold_mask(c, db):
    """Cells at least db above the median (in power), or all cells of a sparse set."""
    v = c.values[np.isfinite(c.values) & (c.values > 0)]
    if not len(v):
        return np.zeros(len(c.values), bool)
    return c.values >= np.median(v) * 10 ** (db / 10)


# ---------------------------------------------------------------- shapes

def rhombic_dodecahedron():
    """The 3-D section of a 24-cell through its center, in index units: the Voronoi cell of FCC."""
    axis_v = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    cube_v = [(x, y, z) for x in (.5, -.5) for y in (.5, -.5) for z in (.5, -.5)]
    verts = np.array(axis_v + cube_v, float)
    faces = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for sa in (1, -1):
            for sb in (1, -1):
                p = np.zeros(3); p[a] = sa
                q = np.zeros(3); q[b] = sb
                c = 3 - a - b
                r1 = p / 2 + q / 2; r1[c] = .5
                r2 = p / 2 + q / 2; r2[c] = -.5
                ids = [int(np.where((verts == v).all(1))[0][0]) for v in (p, r1, q, r2)]
                faces.append(ids)
    return verts, faces


def box():
    verts = np.array([(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], float)
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return verts, faces


def glyphs(centers, shape, scale, to_xyz, values):
    """One mesh of a shape at each center (index units), mapped to display by to_xyz."""
    verts, faces = shape
    n, nv = len(centers), len(verts)
    pts = (centers[:, None, :] + verts[None, :, :] * scale).reshape(-1, 3)
    cells = []
    for k in range(n):
        for f in faces:
            cells += [len(f)] + [k * nv + i for i in f]
    mesh = pv.PolyData(to_xyz(pts), np.array(cells, np.int64))
    mesh.cell_data["value"] = np.repeat(values, len(faces))
    return mesh


# ---------------------------------------------------------------- coordinates

def spherical(c):
    names = [a[0].lower() for a in c.axes[:3]]
    return (names[0] in ("distance", "range") and names[1].startswith("azimuth") and names[2].startswith("elevation"))


def mapper(c, cartesian, pose=None):
    """index (N, 3) on the first three axes -> display (N, 3): index units, or meters."""
    def to_xyz(ix):
        if not cartesian:
            return np.asarray(ix, float)
        r, az, el = (c.physical(a, ix[:, a]) for a in range(3))
        az, el = np.radians(az), np.radians(el)
        p = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], 1)
        if pose is not None:
            p = p @ pose[0].T + pose[1]
        return p
    return to_xyz


def rotation(yaw, pitch, roll):
    y, p, r = np.radians([yaw, pitch, roll])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return rz @ ry @ rx


def db(v):
    return 10 * np.log10(np.maximum(v, 1e-12))


# ---------------------------------------------------------------- plotter

def plotter(args, title):
    pv.global_theme.font.color = FOREGROUND
    pl = pv.Plotter(off_screen=args.off_screen or bool(args.screenshot) or bool(args.movie), window_size=(1400, 900), title=title)
    pl.set_background(BACKGROUND)
    return pl


def finish(pl, args, frames=None, update=None):
    if args.movie:
        (pl.open_gif if args.movie.lower().endswith(".gif") else pl.open_movie)(args.movie)
        for k in frames:
            update(k)
            pl.write_frame()
        pl.close()
        print(f"hyperscope: wrote {args.movie}")
    elif args.screenshot:
        pl.screenshot(args.screenshot)
        print(f"hyperscope: wrote {args.screenshot}")
    else:
        pl.show()


def axis_title(a):
    return f"{a[0]} ({a[1]})" if a[1] else a[0]


def bounds_labels(pl, c, cartesian, mesh_bounds):
    if cartesian:
        pl.show_bounds(xtitle="x (m)", ytitle="y (m)", ztitle="z (m)", color=FOREGROUND, grid=False, location="outer", font_size=10)
        return
    lo = [float(c.physical(a, np.array(mesh_bounds[2 * a]))) for a in range(3)]
    hi = [float(c.physical(a, np.array(mesh_bounds[2 * a + 1]))) for a in range(3)]
    pl.show_bounds(axes_ranges=[lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]], xtitle=axis_title(c.axes[0]), ytitle=axis_title(c.axes[1]),
                   ztitle=axis_title(c.axes[2]), color=FOREGROUND, grid=False, location="outer", font_size=10, bounds=mesh_bounds)


def view_slice(c, args):
    """A 3-D slice through the fourth axis; a slider moves it."""
    keep = threshold_mask(c, args.threshold)
    if not keep.any():
        sys.exit("hyperscope: nothing above the threshold (try --threshold 0)")
    ix = np.stack([c.index(a, c.coords[:, a]) for a in range(4)], 1)
    l_all = np.rint(ix[:, 3]).astype(int)
    levels = np.arange(len(c.axes[3][2]))
    vmax = db(c.values[keep]).max()
    clim = [vmax - 30, vmax]
    shape = rhombic_dodecahedron() if c.is_diamond else box()
    to_xyz = mapper(c, args.cartesian and spherical(c))
    pl = plotter(args, f"hyperscope: {c.name}")
    whole = ix[keep][:, :3]
    pts = to_xyz(whole)
    frame = pv.PolyData(pts).outline()
    pl.add_mesh(frame, color="#3a3f47")
    state = {"actor": None, "text": None, "labels": None}

    def show(level):
        level = int(round(level))
        sel = keep & (l_all == level)
        for k in ("actor", "labels"):
            if state[k] is not None:
                pl.remove_actor(state[k])
                state[k] = None
        if sel.any():
            mesh = glyphs(ix[sel][:, :3], shape, 1.0 if c.is_diamond else 1.0, to_xyz, db(c.values[sel]))
            state["actor"] = pl.add_mesh(mesh, scalars="value", cmap=CMAP, clim=clim, show_edges=c.is_diamond, edge_color="#000000",
                                         line_width=0.5, opacity=0.95, scalar_bar_args={"title": "dB", "color": FOREGROUND, "vertical": True})
            named = sel & (c.labels != "")
            if named.any():
                ids, first = np.unique(c.labels[named], return_index=True)
                where = to_xyz(ix[named][first][:, :3])
                state["labels"] = pl.add_point_labels(where, list(ids), text_color=AMBER, font_size=14, shape=None, show_points=False, always_visible=True)
        a3 = c.axes[3]
        lattice = f"D4 diamond, parity {c.parity}: sites with l = {level} form an FCC layer" if c.is_diamond else "box grid"
        msg = f"{c.name}\n{lattice}\n{axis_title(a3)} = {a3[2][level]:g}   ({int(sel.sum())} cells above {args.threshold:g} dB)"
        if state["text"] is None:
            state["text"] = pl.add_text(msg, position="upper_left", font_size=10, color=FOREGROUND)
        else:
            state["text"].SetText(2, msg)

    if args.slice is not None:
        start = int(np.argmin(np.abs(c.axes[3][2] - args.slice)))
    else:
        start = int(l_all[keep][np.argmax(c.values[keep])])
    show(start)
    bounds_labels(pl, c, args.cartesian and spherical(c), frame.bounds)
    if not (args.screenshot or args.movie or args.off_screen):
        pl.add_slider_widget(show, [0, len(levels) - 1], value=start, title=c.axes[3][0], fmt="%.0f", color=FOREGROUND,
                             pointa=(0.6, 0.06), pointb=(0.95, 0.06), style="modern")
    pl.camera_position = "iso"
    pl.camera.zoom(1.1)
    finish(pl, args, levels, show)


def view_color(c, args):
    """The strongest cell at each 3-D position, colored by its fourth coordinate."""
    keep = threshold_mask(c, args.threshold)
    if not keep.any():
        sys.exit("hyperscope: nothing above the threshold (try --threshold 0)")
    ix = np.stack([c.index(a, c.coords[:, a]) for a in range(4)], 1)[keep]
    v = c.values[keep]
    key = np.round(ix[:, :3] * 2).astype(int)
    order = np.lexsort((-v, key[:, 2], key[:, 1], key[:, 0]))
    _, first = np.unique(key[order], axis=0, return_index=True)
    pick = order[first]
    to_xyz = mapper(c, args.cartesian and spherical(c))
    cloud = pv.PolyData(to_xyz(ix[pick][:, :3]))
    cloud["fourth"] = c.physical(3, ix[pick][:, 3])
    cloud["size"] = db(v[pick])
    pl = plotter(args, f"hyperscope: {c.name}")
    pl.add_mesh(cloud, scalars="fourth", cmap="coolwarm", render_points_as_spheres=True, point_size=9,
                scalar_bar_args={"title": axis_title(c.axes[3]), "color": FOREGROUND, "vertical": True})
    pl.add_text(f"{c.name}\nstrongest cell per position, colored by {c.axes[3][0]}", position="upper_left", font_size=10, color=FOREGROUND)
    bounds_labels(pl, c, args.cartesian and spherical(c), cloud.bounds)
    pl.camera_position = "iso"
    finish(pl, args)


def view_volume(c, args):
    """A dense tessar's maximum over the fourth axis, volume rendered in index space."""
    shape = [len(a[2]) for a in c.axes]
    grid = np.full(shape, np.nan)
    ix = np.stack([np.rint(c.index(a, c.coords[:, a])).astype(int) for a in range(4)], 1)
    grid[tuple(ix.T)] = c.values
    m = db(np.nan_to_num(np.nanmax(grid, axis=3), nan=1e-12))
    img = pv.ImageData(dimensions=m.shape)
    img.point_data["dB"] = m.ravel(order="F")
    lo = np.median(m)
    pl = plotter(args, f"hyperscope: {c.name}")
    pl.add_volume(img, scalars="dB", cmap=CMAP, clim=[lo, m.max()], opacity="sigmoid_6",
                  scalar_bar_args={"title": "dB", "color": FOREGROUND, "vertical": True})
    pl.add_text(f"{c.name}\nmaximum over {c.axes[3][0]}", position="upper_left", font_size=10, color=FOREGROUND)
    bounds_labels(pl, c, False, img.bounds)
    pl.camera_position = "iso"
    finish(pl, args)


# ---------------------------------------------------------------- scenes (hypertrack output)

def view_scene(path, args):
    tj = os.path.join(path, "tracks.json") if os.path.isdir(path) else path
    folder = os.path.dirname(os.path.abspath(tj))
    with open(tj) as f:
        doc = json.load(f)
    frames, scene = doc["frames"], doc["scene"]
    sensors = {s["name"]: s for s in scene["sensors"]}
    pl = plotter(args, "hyperscope: scene")
    pl.add_mesh(pv.Plane(center=(25, 0, 0), i_size=70, j_size=50, i_resolution=14, j_resolution=10), style="wireframe", color="#2a2e35")
    pl.add_mesh(pv.Box((-1.0, 3.9, -0.95, 0.95, 0.0, 1.4)), color="#5c6370", opacity=0.9)
    for s in scene["sensors"]:
        R, p = rotation(s["yaw"], s["pitch"], s["roll"]), np.array(s["position"])
        fan = [p] + [p + R @ (60 * np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0])) for a in np.linspace(-60, 60, 25)]
        poly = pv.PolyData(np.array(fan), faces=np.hstack([[26], np.arange(26)]))
        pl.add_mesh(poly, color=AMBER, opacity=0.05)
        pl.add_mesh(pv.Sphere(radius=0.15, center=p), color=AMBER)
    colors = {}
    state = {"actors": []}
    diamonds = {}
    for f in sorted(glob.glob(os.path.join(folder, "diamonds", "*.json"))):
        m = re.match(r"(.+)_(\d+)\.json$", os.path.basename(f))
        if m:
            diamonds.setdefault(int(m.group(2)), []).append((m.group(1), f))

    def color(i):
        if i not in colors:
            colors[i] = TRACK_COLORS[len(colors) % len(TRACK_COLORS)]
        return colors[i]

    def show(k):
        k = int(round(k))
        for a in state["actors"]:
            pl.remove_actor(a)
        state["actors"] = []
        add = lambda *a, **kw: state["actors"].append(pl.add_mesh(*a, **kw))
        fr = frames[k]
        if args.truth:
            for t in fr["truth"]:
                path_t = np.array([[*(np.array(t["position"]) - (fr["time"] - g["time"]) * np.array(t["velocity"]))] for g in frames[:k + 1]])
                if len(path_t) > 1:
                    add(pv.lines_from_points(path_t), color="#ffffff", opacity=0.35, line_width=1)
        hist = {}
        for g in frames[:k + 1]:
            for t in g["tracks"]:
                if t["confirmed"]:
                    hist.setdefault(t["id"], []).append(t["position"])
        live = {t["id"]: t for t in fr["tracks"]}
        for i, pts in hist.items():
            if i not in live:
                continue
            pts = np.array(pts)
            if len(pts) > 1:
                add(pv.lines_from_points(pts), color=color(i), line_width=4)
        labels, where = [], []
        for t in fr["tracks"]:
            p, v = np.array(t["position"]), np.array(t["velocity"])
            if not t["confirmed"]:
                add(pv.Sphere(radius=0.25, center=p), color="#777777")
                continue
            add(pv.Sphere(radius=0.45, center=p), color=color(t["id"]))
            if np.linalg.norm(v) > 0.1:
                add(pv.Arrow(start=p, direction=v, scale=float(np.linalg.norm(v)) * 0.5, tip_length=0.2, shaft_radius=0.02, tip_radius=0.06), color=color(t["id"]))
            labels.append(t["id"] + (f"  ttc {t['ttc']:.1f} s" if t.get("ttc") is not None else ""))
            where.append(p + [0, 0, 1.2])
        if labels:
            state["actors"].append(pl.add_point_labels(np.array(where), labels, text_color=FOREGROUND, font_size=13, shape=None,
                                                       show_points=False, always_visible=True))
        dets = np.array([d["position"] for d in fr["detections"]]) if fr["detections"] else np.zeros((0, 3))
        if len(dets):
            add(pv.PolyData(dets), color="#4cc9f0", render_points_as_spheres=True, point_size=7)
        near = min(diamonds, key=lambda f: abs(f - k)) if diamonds else None
        if near is not None and abs(near - k) <= (scene.get("cube_every") or 1) // 2:
            for name, f in diamonds[near]:
                c = load_cells(f)
                keep = threshold_mask(c, args.threshold)
                if not keep.any() or name not in sensors:
                    continue
                s = sensors[name]
                pose = (rotation(s["yaw"], s["pitch"], s["roll"]), np.array(s["position"]))
                ix = np.stack([c.index(a, c.coords[keep][:, a]) for a in range(3)], 1)
                cloud = pv.PolyData(mapper(c, True, pose)(ix))
                cloud["doppler (m/s)"] = c.coords[keep][:, 3]
                state["actors"].append(pl.add_mesh(cloud, scalars="doppler (m/s)", cmap="coolwarm", clim=[-12, 12], render_points_as_spheres=True,
                                                   point_size=4, opacity=0.6, scalar_bar_args={"title": "doppler (m/s)", "color": FOREGROUND, "vertical": True}))
        ttc = fr.get("ttc")
        msg = f"t = {fr['time']:.2f} s   frame {fr['frame']}\n" + (f"time to collision {ttc:.2f} s" if ttc is not None else "no collision course")
        state["actors"].append(pl.add_text(msg, position="upper_left", font_size=12, color="#ff4d4d" if ttc is not None and ttc < 2 else FOREGROUND))

    k0 = len(frames) - 1 if args.frame is None else max(0, min(args.frame, len(frames) - 1))
    show(k0)
    pl.camera_position = [(-12, -24, 18), (16, 2, 0), (0, 0, 1)]
    if not (args.screenshot or args.movie or args.off_screen):
        pl.add_slider_widget(show, [0, len(frames) - 1], value=k0, title="frame", fmt="%.0f", color=FOREGROUND,
                             pointa=(0.6, 0.06), pointb=(0.95, 0.06), style="modern")
    finish(pl, args, range(len(frames)), show)


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(prog="hyperscope", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="a .json/.sig/.npy/.csv cube, or a hypertrack scene folder or tracks.json")
    ap.add_argument("--view", choices=["slice", "color", "volume", "scene"], help="default: scene for hypertrack output, else slice")
    ap.add_argument("--slice", type=float, help="the fourth-axis value to show first (default: the peak's)")
    ap.add_argument("--threshold", type=float, default=10.0, help="dB above the median power to draw a cell (default 10)")
    ap.add_argument("--cartesian", action="store_true", help="distance/azimuth/elevation axes as x, y, z in meters")
    ap.add_argument("--frame", type=int, help="scene frame to show first (default: the last)")
    ap.add_argument("--truth", action="store_true", help="scene: draw the simulated truth")
    ap.add_argument("--screenshot", metavar="PNG", help="render to an image and exit")
    ap.add_argument("--movie", metavar="MP4|GIF", help="step the slider or frames into a movie")
    ap.add_argument("--off-screen", action="store_true", help="render without a window")
    args = ap.parse_args(argv)

    is_scene = os.path.isdir(args.path) or os.path.basename(args.path) == "tracks.json"
    view = args.view or ("scene" if is_scene else "slice")
    if view == "scene":
        return view_scene(args.path, args)
    c = load_cells(args.path)
    if view == "volume":
        if c.is_diamond:
            sys.exit("hyperscope: volume is for tessars; a diamond's cells are not a box grid (use slice or color)")
        return view_volume(c, args)
    return (view_color if view == "color" else view_slice)(c, args)


if __name__ == "__main__":
    main()

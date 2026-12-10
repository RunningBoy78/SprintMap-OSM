"""Shared helpers for the sprint map builder (taken from the LiDAR + OS sprintmap tool, build10k.py):
config loading, LiDAR reading, geometry helpers, the OOM .omap writer, contours, form lines, cliffs."""
import glob
import math
import os
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import laspy
import numpy as np
import yaml
from PIL import Image
from pyproj import Transformer
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, box, shape
from shapely.ops import linemerge, unary_union
from skimage import measure, morphology

import rasters

HERE = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------- config / IO
def load_config(path):
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    base = Path(path).resolve().parent
    for k in ("lidar", "dtm", "osm_file", "output_dir", "symbol_set"):
        if cfg.get(k):
            cfg[k] = str((base / cfg[k]).resolve()) if not os.path.isabs(cfg[k]) else cfg[k]
    # the run_*.bat files set MAP_OUTPUT_DIR so each build goes into its own new folder
    if os.environ.get("MAP_OUTPUT_DIR"):
        cfg["output_dir"] = str(Path(os.environ["MAP_OUTPUT_DIR"]).resolve())
    return cfg


def read_points(lidar, bbox):
    x0, y0, x1, y1 = bbox
    files = sorted(glob.glob(os.path.join(lidar, "*.la[sz]"))) if os.path.isdir(lidar) else [lidar]
    parts = []
    for fn in files:
        with laspy.open(fn) as f:
            h = f.header
            if h.maxs[0] < x0 or h.mins[0] > x1 or h.maxs[1] < y0 or h.mins[1] > y1:
                continue
            for p in f.chunk_iterator(5_000_000):
                m = (p.x >= x0) & (p.x <= x1) & (p.y >= y0) & (p.y <= y1)
                if m.any():
                    parts.append(np.column_stack([p.x[m], p.y[m], p.z[m], p.classification[m],
                                                  p.return_number[m], p.number_of_returns[m]]))
    if not parts:
        sys.exit(f"No LiDAR points found in {bbox} under {lidar}")
    return np.vstack(parts)


# ----------------------------------------------------------------------------- geometry helpers
def chaikin(coords, n=2, closed=False):
    pts = np.asarray(coords, float)
    for _ in range(n):
        if len(pts) < 3:
            break
        if closed:
            p = np.vstack([pts[:-1], pts[:1]]) if np.allclose(pts[0], pts[-1]) else np.vstack([pts, pts[:1]])
            q = 0.75 * p[:-1] + 0.25 * p[1:]
            r = 0.25 * p[:-1] + 0.75 * p[1:]
            pts = np.empty((2 * len(q), 2)); pts[0::2] = q; pts[1::2] = r
            pts = np.vstack([pts, pts[:1]])
        else:
            q = 0.75 * pts[:-1] + 0.25 * pts[1:]
            r = 0.25 * pts[:-1] + 0.75 * pts[1:]
            mid = np.empty((2 * len(q), 2)); mid[0::2] = q; mid[1::2] = r
            pts = np.vstack([pts[:1], mid, pts[-1:]])
    return pts


def smooth_poly(poly, tol, n=2):
    poly = poly.simplify(tol, preserve_topology=True)
    if poly.is_empty or not isinstance(poly, Polygon):
        return poly
    ext = chaikin(poly.exterior.coords, n, closed=True)
    ints = [chaikin(r.coords, n, closed=True) for r in poly.interiors if Polygon(r).area > 1]
    out = Polygon(ext, ints)
    return out if out.is_valid else out.buffer(0)


def polys(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)] + \
        [p for g in getattr(geom, "geoms", []) if isinstance(g, MultiPolygon) for p in g.geoms]


def lines(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, MultiLineString):
        return list(geom.geoms)
    out = []
    for g in getattr(geom, "geoms", []):
        out += lines(g)
    return out


def mask_to_polys(mask, transform, min_area, tol, open_r=0, close_r=0):
    m = mask.copy()
    if close_r:
        m = ndimage.binary_closing(m, morphology.disk(close_r))
    if open_r:
        m = ndimage.binary_opening(m, morphology.disk(open_r))
    m = morphology.remove_small_objects(m, int(min_area))
    m = morphology.remove_small_holes(m, int(min_area))
    out = []
    for geom, v in features.shapes(m.astype(np.uint8), mask=m, transform=transform):
        p = shape(geom)
        if p.area >= min_area:
            p = smooth_poly(p, tol)
            out += [q for q in polys(p) if q.area >= min_area]
    return out


# ----------------------------------------------------------------------------- OMAP writer
class Omap:
    def __init__(self, symbol_set, scale, ref_e, ref_n):
        self.src = open(symbol_set, encoding="utf-8").read()
        self.scale = scale
        self.k = 1_000_000 / scale  # map units (1/1000 mm) per metre
        self.ref = (ref_e, ref_n)
        self.ids = {}
        for m in re.finditer(r'<symbol type="\d+" id="(\d+)" code="([^"]+)"', self.src):
            self.ids[m.group(2)] = int(m.group(1))
        self.parts = {}

    def xy(self, e, n):
        return int(round((e - self.ref[0]) * self.k)), int(round(-(n - self.ref[1]) * self.k))

    def _add(self, part, code, xml):
        if code not in self.ids:
            raise KeyError(f"symbol {code} not in symbol set")
        self.parts.setdefault(part, []).append(xml.replace("SYM", str(self.ids[code])))

    def area(self, part, code, poly):
        for p in polys(poly):
            if p.area < 1:
                continue
            rings = [p.exterior] + list(p.interiors)
            c = []
            for r in rings:
                pts = [self.xy(*q) for q in r.coords]
                c += [f"{x} {y}" for x, y in pts[:-1]] + [f"{pts[-1][0]} {pts[-1][1]} 18"]
            self._add(part, code, f'<object type="1" symbol="SYM"><coords count="{len(c)}">'
                      + ";".join(c) + ';</coords><pattern rotation="0"><coord x="0" y="0"/></pattern></object>')

    def line(self, part, code, ls, closed=False):
        for l in lines(ls):
            pts = [self.xy(*q) for q in l.coords]
            if len(pts) < 2:
                continue
            c = [f"{x} {y}" for x, y in pts]
            if closed or (l.is_closed and len(pts) > 3):
                c[-1] += " 18"
            self._add(part, code, f'<object type="1" symbol="SYM"><coords count="{len(c)}">'
                      + ";".join(c) + ';</coords><pattern rotation="0"><coord x="0" y="0"/></pattern></object>')

    def point(self, part, code, e, n, rot=0.0):
        x, y = self.xy(e, n)
        self._add(part, code, f'<object type="0" symbol="SYM" rotation="{rot:.4f}"><coords count="1">{x} {y};</coords></object>')

    def text(self, part, code, e, n, s):
        x, y = self.xy(e, n)
        s = s.replace("&", "&amp;").replace("<", "&lt;")
        self._add(part, code, f'<object type="4" symbol="SYM" rotation="0" h_align="1" v_align="1"><coords count="1">{x} {y};</coords><text>{s}</text></object>')

    def save(self, path, templates=(), declination=0.0, crs=27700, notes="Base map generated automatically. Field check required."):
        s = self.src
        tr = Transformer.from_crs(crs, 4326, always_xy=True)
        lon, lat = tr.transform(*self.ref)
        geo = (f'<georeferencing scale="{self.scale}" auxiliary_scale_factor="1" declination="{declination:.2f}" '
               f'grivation="{declination:.2f}"><ref_point x="0" y="0"/>'
               f'<projected_crs id="EPSG"><spec language="PROJ.4">+init=epsg:{crs}</spec><parameter>{crs}</parameter>'
               f'<ref_point x="{self.ref[0]:.6f}" y="{self.ref[1]:.6f}"/></projected_crs>'
               f'<geographic_crs id="Geographic coordinates"><spec language="PROJ.4">+proj=latlong +datum=WGS84</spec>'
               f'<ref_point_deg lat="{lat:.10f}" lon="{lon:.10f}"/></geographic_crs></georeferencing>')
        s = re.sub(r"<georeferencing.*?</georeferencing>", lambda m: geo, s, count=1, flags=re.S)
        order = list(self.parts)
        body = "".join(
            f'<part name="{name}"><objects count="{len(self.parts[name])}">\n' + "\n".join(self.parts[name]) + "\n</objects></part>\n"
            for name in order)
        s = re.sub(r"<parts .*?</parts>", lambda m: f'<parts count="{len(order)}" current="0">\n{body}</parts>', s, count=1, flags=re.S)
        t = "".join(f'<template type="TemplateImage" open="true" name="{n}" path="{n}" relpath="{n}" georef="true">'
                    f'<crs_spec>+init=epsg:{crs}</crs_spec></template>\n' for n in templates)
        s = re.sub(r'<templates count="\d+" first_front_template="\d+">',
                   f'<templates count="{len(templates)}" first_front_template="{len(templates)}">\n{t}', s, count=1)
        s = re.sub(r"<notes>.*?</notes>", lambda m: "<notes>" + notes.replace("&", "&amp;").replace("<", "&lt;") + "</notes>", s, count=1, flags=re.S)
        Path(path).write_text(s, encoding="utf-8")


def save_png(path, arr, x0, y1, res):
    """arr: rows north->south. Writes PNG and world file (.pgw)."""
    Image.fromarray(arr).save(path)
    with open(os.path.splitext(path)[0] + ".pgw", "w") as f:
        f.write(f"{res}\n0\n0\n{-res}\n{x0 + res / 2}\n{y1 - res / 2}\n")


# ----------------------------------------------------------------------------- terrain features
def contours(dtm, x0, y0, res, interval, sigma, min_len, clip):
    sm = ndimage.gaussian_filter(dtm, sigma)
    out = []
    lo, hi = math.ceil(sm.min() / interval) * interval, math.floor(sm.max() / interval) * interval
    for lev in np.arange(lo, hi + interval / 2, interval):
        for c in measure.find_contours(sm, lev):
            pts = np.column_stack([x0 + (c[:, 1] + 0.5) * res, y0 + (c[:, 0] + 0.5) * res])
            if len(pts) < 3:
                continue
            ls = LineString(pts).simplify(0.6)
            ls = LineString(chaikin(ls.coords, 2, closed=ls.is_closed))
            for part in lines(ls.intersection(clip)):
                if part.length >= min_len:
                    out.append((float(lev), part))
    return out


def kp_steepness(dem, form_steep):
    """Karttapullautin's form-line 'steepness' grid (render.rs, load_curve_inputs), on a 2 m DEM.
    Low values = gentle ground, or ground with curvature / a break of slope."""
    z = np.pad(dem, 6, mode="edge")
    H, W = dem.shape
    def at(di, dj):  # value at offset (row di, col dj) for every interior cell
        return z[6 + di:6 + di + H, 6 + dj:6 + dj + W]
    c = at(0, 0)
    high = np.full(dem.shape, -np.inf)
    det = np.zeros(dem.shape)
    porr = np.zeros(dem.shape)
    for (a, b, d4, d6, d3) in (((0, 1), (0, 1), 4.0, 12.0, 6.0), ((1, 0), (1, 0), 4.0, 12.0, 6.0),
                               ((1, 1), (1, 1), 5.6, 17.0, 8.5), ((1, -1), (1, -1), 5.6, 17.0, 8.5)):
        di, dj = a
        m4, p4 = at(-4 * di, -4 * dj), at(4 * di, 4 * dj)
        t = np.minimum(np.abs(m4 - c) / d4, np.abs(c - p4) / d4)
        high = np.maximum(high, t)
        det = np.maximum(det, np.abs(c - 0.5 * (m4 + p4)) - 0.05 * np.abs(m4 - p4))
        pr = np.abs(np.abs((at(-6 * di, -6 * dj) - at(6 * di, 6 * dj)) / d6)
                    - np.abs((at(-3 * di, -3 * dj) - at(3 * di, 3 * dj)) / d3))
        porr = np.maximum(porr, pr)
    val = 12.0 * high / (1.0 + 8.0 * det)
    val[porr > 0.25 * 0.67 / (0.3 + form_steep)] = 0.01
    return np.maximum(val, high)


def _runs_true(h):
    out, i, n = [], 0, len(h)
    while i < n:
        if h[i]:
            j = i
            while j < n and h[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def form_lines(dtm, x0, y0, res, interval, sigma, fcfg, clip, exclude):
    """Half-interval form lines chosen the way Karttapullautin does it (formline=2)."""
    thr = fcfg["formlinesteepness"]
    add = int(fcfg["formlineaddition"])
    gap = int(fcfg["minimumgap"])
    step = fcfg.get("point_spacing", 1.5)
    # 2 m DEM like Karttapullautin's xyz2 heightmap
    g = 2
    H, W = (dtm.shape[0] // g) * g, (dtm.shape[1] // g) * g
    dem2 = dtm[:H, :W].reshape(H // g, g, W // g, g).mean(axis=(1, 3))
    steep = kp_steepness(dem2, thr)
    sm = ndimage.gaussian_filter(dtm, sigma)
    out = []
    lo = math.floor(sm.min() / interval) * interval + interval / 2
    for lev in np.arange(lo, sm.max(), interval):
        for c in measure.find_contours(sm, lev):
            pts = np.column_stack([x0 + (c[:, 1] + 0.5) * res, y0 + (c[:, 0] + 0.5) * res])
            if len(pts) < 3:
                continue
            ls = LineString(pts).simplify(0.4)
            closed = ls.is_closed
            ls = LineString(chaikin(ls.coords, 2, closed=closed))
            n = max(int(ls.length / step), 2)
            P = np.array([ls.interpolate(k * ls.length / n).coords[0] for k in range(n + 1)])
            n = len(P)
            if n < 12:
                continue
            ci = np.clip(((P[:, 0] - x0) / (res * g)).astype(int), 0, steep.shape[1] - 2)
            ri = np.clip(((P[:, 1] - y0) / (res * g)).astype(int), 0, steep.shape[0] - 2)
            help_ = ((steep[ri, ci] < thr) | (steep[ri + 1, ci] < thr) |
                     (steep[ri, ci + 1] < thr) | (steep[ri + 1, ci + 1] < thr))
            h2 = np.ones(n, bool)
            for i in range(5, n - 6):
                if help_[i - 5:i + 4].sum() < 5:
                    h2[i] = False
            h2[:6] = h2[6]
            h2[n - 6:] = h2[n - 7]
            # extend each kept stretch by `add` points, both directions
            for order in (range(n), range(n - 1, -1, -1)):
                on = 0
                for i in order:
                    if h2[i]:
                        on = add
                    if on > 0:
                        h2[i] = True
                        on -= 1
            if closed and n < 122 and h2.any():
                h2[:] = True
            # join short gaps
            idx = np.nonzero(h2)[0]
            for a, b in zip(idx[:-1], idx[1:]):
                if 1 < b - a < gap:
                    h2[a:b + 1] = True
            for a, b in _runs_true(h2):
                if b - a < 2:
                    continue
                seg = LineString(P[a:b]) if not (closed and a == 0 and b == n) else LineString(np.vstack([P, P[:1]]))
                seg = seg.intersection(clip)
                if exclude is not None and not exclude.is_empty:
                    seg = seg.difference(exclude)
                for part in lines(seg):
                    if part.length >= fcfg.get("min_length", 10):
                        out.append((float(lev), part))
    return out


def order_skeleton(rr, cc):
    """Order skeleton pixels of one component into a path (longest chain along the main axis)."""
    pts = np.column_stack([cc, rr]).astype(float)
    if len(pts) < 2:
        return pts
    c = pts - pts.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    t = c @ vt[0]
    return pts[np.argsort(t)]


def cliffs(dtm, x0, y0, res, cfg, clip, exclude):
    sm = ndimage.gaussian_filter(dtm, 0.7)
    sl = rasters.slope_deg(sm, res)
    steep = sl >= cfg["cliff_slope_deg"]
    steep = ndimage.binary_opening(steep, np.ones((2, 2)))
    lab, n = ndimage.label(steep, np.ones((3, 3)))
    out = []
    for i, sli in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sli] == i
        if m.sum() < 4:
            continue
        zz = sm[sli][m]
        drop = float(zz.max() - zz.min())
        if drop < cfg["cliff_min_height"]:
            continue
        sk = morphology.skeletonize(np.pad(m, 1))[1:-1, 1:-1]
        rr, cc = np.nonzero(sk if sk.sum() >= 2 else m)
        rr = rr + sli[0].start
        cc = cc + sli[1].start
        p = order_skeleton(rr, cc)
        pts = np.column_stack([x0 + (p[:, 0] + 0.5) * res, y0 + (p[:, 1] + 0.5) * res])
        ls = LineString(pts).simplify(1.0)
        if ls.length < cfg["cliff_min_length"]:
            continue
        # straightness check: ordered-by-axis trick fails for curly blobs
        if ls.length > 3 * Point(ls.coords[0]).distance(Point(ls.coords[-1])) + 5:
            continue
        ls = LineString(chaikin(ls.coords, 2))
        if exclude is not None and ls.intersection(exclude).length > 0.5 * ls.length:
            continue
        # orient: downhill on the right-hand side (where OOM draws the tags)
        mid = ls.interpolate(0.5, normalized=True)
        a, b = ls.interpolate(0.45, normalized=True), ls.interpolate(0.55, normalized=True)
        de, dn = b.x - a.x, b.y - a.y
        L = math.hypot(de, dn) or 1
        re_, rn = dn / L * 3, -de / L * 3  # right-hand normal, 3 m
        def z(e, n):
            c = int((e - x0) / res); r = int((n - y0) / res)
            r = min(max(r, 0), dtm.shape[0] - 1); c = min(max(c, 0), dtm.shape[1] - 1)
            return sm[r, c]
        if z(mid.x + re_, mid.y + rn) > z(mid.x - re_, mid.y - rn):
            ls = LineString(ls.coords[::-1])
        ls = ls.intersection(clip)
        for part in lines(ls):
            if part.length >= cfg["cliff_min_length"]:
                out.append((drop, part))
    return out

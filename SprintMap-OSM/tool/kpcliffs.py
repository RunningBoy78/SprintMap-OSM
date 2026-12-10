"""Cliffs found the way Karttapullautin does it (src/cliffs.rs, makecliffs), then joined into OOM lines.

Karttapullautin compares pairs of LiDAR ground points a few metres apart. Where the higher point is more
than `limit` above the lower one and the drop is steep enough (temp > limit + (dist - limit) * 0.85),
it draws a 2.94 m tick across the midpoint. `limit` depends on how steep the surrounding ground is
(the 'steepness' = max - min height in a 7 x 7 window of the 2 m heightmap):
  cliff2 (small / passable): only where steepness - cliffflatplace < nosmall, limit = cliff1 + bonus
  cliff3 (impassable):       limit2 = cliff2 + cliff2 * cliffsteepfactor * (steep - nosmall), never < cliff2
  cliff4 (big):              2 m heightmap points with a 7.15 m drop
Here the ticks are rasterised on a 0.5 m grid, grouped, thinned to a centre line and turned into
201 / 202.1 / 202 lines with the tags on the downhill side.
"""
import math
from collections import deque

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from skimage import morphology


def _steepness(dtm, res):
    g = int(round(2 / res))
    H, W = (dtm.shape[0] // g) * g, (dtm.shape[1] // g) * g
    dem2 = dtm[:H, :W].reshape(H // g, g, W // g, g).mean(axis=(1, 3))
    return ndimage.maximum_filter(dem2, 7) - ndimage.minimum_filter(dem2, 7), dem2, g * res


def _pairs(x, y, h, r):
    tree = cKDTree(np.column_stack([x, y]))
    p = tree.query_pairs(r, output_type="ndarray")
    if not len(p):
        return p
    # orient every pair high -> low
    swap = h[p[:, 0]] < h[p[:, 1]]
    p[swap] = p[swap][:, ::-1]
    return p


def ticks(ground, dtm, x0, y0, res, cfg):
    """ground: (N,3) x,y,z of class-2 points. Returns arrays of tick midpoints, directions, drops, kind."""
    c1, c2 = cfg.get("cliff1", 1.15), cfg.get("cliff2", 2.0)
    sf, flat = cfg.get("cliffsteepfactor", 0.38), cfg.get("cliffflatplace", 3.5)
    nosmall = cfg.get("cliffnosmallciffs", 5.5)
    nosmall = 6.0 if nosmall == 0 else nosmall - flat
    radius = cfg.get("pair_radius", 4.5)

    steepness, dem2, s2 = _steepness(dtm, res)

    # keep only points where the ground nearby varies by at least cliff1 (huge speed-up, same result)
    rng = ndimage.maximum_filter(dtm, 9) - ndimage.minimum_filter(dtm, 9)
    gx, gy, gz = ground[:, 0], ground[:, 1], ground[:, 2]
    ci = np.clip(((gx - x0) / res).astype(int), 0, dtm.shape[1] - 1)
    ri = np.clip(((gy - y0) / res).astype(int), 0, dtm.shape[0] - 1)
    keep = rng[ri, ci] >= 0.8 * c1
    gx, gy, gz = gx[keep], gy[keep], gz[keep]
    out = []
    if len(gx) < 2:
        return out
    # work in 250 m tiles (with an overlap of `radius`) to keep memory low on big maps
    tile = cfg.get("tile_size", 250.0)
    raw = {2: [], 3: []}
    xs = np.arange(gx.min(), gx.max() + tile, tile)
    ys = np.arange(gy.min(), gy.max() + tile, tile)
    for tx in xs:
        for ty in ys:
            core = (gx >= tx) & (gx < tx + tile) & (gy >= ty) & (gy < ty + tile)
            if core.sum() < 2:
                continue
            sel_ = (gx >= tx - radius) & (gx < tx + tile + radius) & (gy >= ty - radius) & (gy < ty + tile + radius)
            ix = np.nonzero(sel_)[0]
            lx, ly, lz = gx[ix], gy[ix], gz[ix]
            p = _pairs(lx, ly, lz, radius)
            if not len(p):
                continue
            a, b = p[:, 0], p[:, 1]
            # keep each pair once: the one whose higher point lies in this tile's core
            own = core[ix][a]
            a, b = a[own], b[own]
            temp = lz[a] - lz[b]
            dx, dy = lx[a] - lx[b], ly[a] - ly[b]
            dist = np.hypot(dx, dy)
            sc = np.clip(((lx[a] - x0) / s2).astype(int), 0, steepness.shape[1] - 1)
            sr = np.clip(((ly[a] - y0) / s2).astype(int), 0, steepness.shape[0] - 1)
            steep = np.clip(steepness[sr, sc] - flat, 0, 17)
            limit = c1 + (c2 - c1) * (1 - (nosmall - steep) / nosmall)
            limit2 = c2 + np.maximum(c2 * sf * (steep - nosmall), 0)
            small = (steep < nosmall) & (temp > limit) & (temp > limit + (dist - limit) * 0.85)
            big = (temp > limit2) & (temp > limit2 + (dist - limit2) * 0.85)
            for mask, kind in ((small & ~big, 2), (big, 3)):
                if mask.any():
                    raw[kind].append(np.column_stack([(lx[a][mask] + lx[b][mask]) / 2, (ly[a][mask] + ly[b][mask]) / 2,
                                                      dx[mask] / dist[mask], dy[mask] / dist[mask], temp[mask]]))
    for kind in (2, 3):
        if not raw[kind]:
            continue
        R = np.vstack(raw[kind])
        mx, my, ux, uy, dr = R.T
        # one tick per 1 m cell, like Karttapullautin's c2.png check (keep the biggest drop)
        key = np.floor(mx).astype(np.int64) * 10_000_000 + np.floor(my).astype(np.int64)
        order = np.argsort(-dr)
        _, first = np.unique(key[order], return_index=True)
        sel = order[first]
        out.append(dict(x=mx[sel], y=my[sel], ux=ux[sel], uy=uy[sel], drop=dr[sel], kind=np.full(len(sel), kind)))
    return out


def _longest_path(sk):
    """Longest path through the pixels of a skeleton (two breadth-first searches)."""
    pts = list(zip(*np.nonzero(sk)))
    if len(pts) < 2:
        return pts
    S = set(pts)
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def bfs(src):
        prev = {src: None}
        q = deque([src]); last = src
        while q:
            u = q.popleft(); last = u
            for d in nb:
                v = (u[0] + d[0], u[1] + d[1])
                if v in S and v not in prev:
                    prev[v] = u; q.append(v)
        return last, prev
    far, _ = bfs(pts[0])
    end, prev = bfs(far)
    path = []
    u = end
    while u is not None:
        path.append(u); u = prev[u]
    return path


def cliff_lines(ground, dtm, x0, y0, res, cfg, clip, exclude=None):
    """Returns [(code, LineString, drop)] for ISSprOM: 201 impassable, 202.1 passable with tags, 202 small.
    Lines run with the lower side on the right."""
    T = ticks(ground, dtm, x0, y0, res, cfg)
    if not T:
        return []
    X = np.concatenate([t["x"] for t in T]); Y = np.concatenate([t["y"] for t in T])
    UX = np.concatenate([t["ux"] for t in T]); UY = np.concatenate([t["uy"] for t in T])
    D = np.concatenate([t["drop"] for t in T]); K = np.concatenate([t["kind"] for t in T])
    # rasterise ticks (2.94 m long, across the drop) on a 0.5 m grid
    r = 0.5
    W, H = int(dtm.shape[1] * res / r), int(dtm.shape[0] * res / r)
    m = np.zeros((H, W), bool)
    kind_img = np.zeros((H, W), np.uint8)
    drop_img = np.zeros((H, W), np.float32)
    for s in np.linspace(-1.47, 1.47, 7):
        px = ((X + s * UY - x0) / r).astype(int)       # perpendicular to the drop direction
        py = ((Y - s * UX - y0) / r).astype(int)
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        m[py[ok], px[ok]] = True
        np.maximum.at(kind_img, (py[ok], px[ok]), K[ok].astype(np.uint8))
        np.maximum.at(drop_img, (py[ok], px[ok]), D[ok].astype(np.float32))
    m = ndimage.binary_closing(m, morphology.disk(cfg.get("join_gap", 2)))
    lab, n = ndimage.label(m, np.ones((3, 3)))
    sm = ndimage.gaussian_filter(dtm, 0.7)

    def z(e, nn):
        c = min(max(int((e - x0) / res), 0), dtm.shape[1] - 1)
        rr = min(max(int((nn - y0) / res), 0), dtm.shape[0] - 1)
        return sm[rr, c]

    out = []
    min_len = cfg.get("cliff_min_length", 2.0)
    min_ticks = cfg.get("min_ticks", 2)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        comp = lab[sl] == i
        if comp.sum() < 6:
            continue
        kinds = kind_img[sl][comp]
        if (kinds > 0).sum() < min_ticks * 3:
            continue
        sk = morphology.skeletonize(np.pad(comp, 1))[1:-1, 1:-1]
        path = _longest_path(sk if sk.sum() >= 2 else comp)
        if len(path) < 2:
            continue
        pts = np.array([(x0 + (c + sl[1].start + 0.5) * r, y0 + (rr + sl[0].start + 0.5) * r) for rr, c in path])
        ls = LineString(pts).simplify(0.3)
        if ls.length < min_len:
            continue
        if exclude is not None and not exclude.is_empty and ls.intersection(exclude).length > 0.5 * ls.length:
            continue
        drop = float(drop_img[sl][comp].max())
        impass = (kinds == 3).sum() >= 3 and drop >= cfg.get("impassable_height", 2.0)
        # orient: downhill on the right-hand side (OOM draws the tags on the right)
        mid = ls.interpolate(0.5, normalized=True)
        a, b = ls.interpolate(max(0, 0.5 - 1 / ls.length), normalized=True), ls.interpolate(min(1, 0.5 + 1 / ls.length), normalized=True)
        de, dn = b.x - a.x, b.y - a.y
        L = math.hypot(de, dn) or 1
        re_, rn = dn / L * 2.5, -de / L * 2.5
        if z(mid.x + re_, mid.y + rn) > z(mid.x - re_, mid.y - rn):
            ls = LineString(ls.coords[::-1])
        code = "201" if impass else ("202.1" if ls.length >= cfg.get("small_max_length", 4.0) else "202")
        for part in ([ls.intersection(clip)] if not ls.within(clip) else [ls]):
            if part.is_empty:
                continue
            for g in getattr(part, "geoms", [part]):
                if g.length >= min_len:
                    out.append((code, g, drop))
    return out

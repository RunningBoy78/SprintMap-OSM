"""Keep walls and fences clear of paths on the printed map.

At 1:4000 a walled lane 3 m wide is only 0.75 mm across, which is less than the
width of the path symbol plus the two wall symbols. This is how a cartographer
generalises it: the path stays where it was surveyed, and any wall that comes
closer than (half path width + half wall width + a minimum gap) is pushed
sideways, away from the path, to exactly that distance.

- Walls running alongside a path (walled lanes, a path along a field wall) are
  moved outwards. A lane gets wider on the map, and the path sits in the middle.
- Where a path crosses a wall, the wall is cut, which leaves a gap the width of the
  clearance (the gate or stile the path must go through).
- Where a path ends at or near a wall, the wall is left alone, so it doesn't bulge
  round the path end.

Widths come from the ISSprOM 2019-2 symbol set (mm on paper).
"""
import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.strtree import STRtree

PATH_WIDTH_MM = {"505.2": 0.50, "506": 0.27, "507": 0.27, "501.6": 0.35, "501.7": 0.50, "505": 0.50}
WALL_WIDTH_MM = {"513.1": 0.21, "513.2": 0.21, "515": 0.40, "516": 0.21, "518": 0.40, "410.1": 0.40}   # 410.1 = hedge


class PathClearance:
    def __init__(self, paths, scale=4000, gap_mm=0.15, end_tolerance=0.5, path_widths=None, wall_widths=None):
        """paths: list of (symbol code, LineString) in metres.
        path_widths / wall_widths: {symbol code: width in mm}; default the ISSprOM widths above
        (the 1:10000 builders pass ISOM 2017-2 widths)."""
        self.path_w = path_widths or PATH_WIDTH_MM
        self.wall_w = wall_widths or WALL_WIDTH_MM
        # join path pieces that meet end to end (OS splits paths at every junction)
        merged = []
        for code in sorted({c for c, _ in paths}):
            u = shapely.line_merge(shapely.union_all([l for c, l in paths if c == code]))
            for l in getattr(u, "geoms", [u]):
                if isinstance(l, LineString) and l.length > 0:
                    merged.append((code, l))
        self.paths = [l for _, l in merged]
        self.half = np.array([self.path_w.get(c, 0.35) / 2 for c, _ in merged])
        # a path end is "free" unless another path continues from it
        self.free = []
        for i, l in enumerate(self.paths):
            others = shapely.union_all(self.paths[:i] + self.paths[i + 1:]) if len(self.paths) > 1 else None
            ends = [shapely.Point(l.coords[0]), shapely.Point(l.coords[-1])]
            self.free.append([others is None or others.distance(e) > 0.5 for e in ends])
        self.free = np.array(self.free, dtype=bool).reshape(-1, 2)
        self.m_per_mm = scale / 1000.0
        self.gap = gap_mm
        self.end_tol = end_tolerance
        self.tree = STRtree(self.paths) if self.paths else None
        self.moved = 0      # number of wall lines changed

    def clearance(self, wall_code):
        """Distance (m) needed from each path centre line to a wall's centre line."""
        w = self.wall_w.get(wall_code, 0.25) / 2
        return (self.half + w + self.gap) * self.m_per_mm

    def apply(self, line, wall_code):
        """Return a list of LineStrings: the wall, moved clear of the paths."""
        if self.tree is None or line.length == 0:
            return [line]
        clr = self.clearance(wall_code)
        cmax = float(clr.max())
        if not len(self.tree.query(line, predicate="dwithin", distance=cmax)):
            return [line]

        dense = shapely.segmentize(line, 0.5)
        P = np.asarray(dense.coords)[:, :2]
        pts = shapely.points(P)
        (_, pi), dist = self.tree.query_nearest(pts, return_distance=True, all_matches=False)
        if len(pi) != len(P):            # should not happen; be safe
            return [line]
        geoms = np.array(self.paths, dtype=object)[pi]
        c = clr[pi]
        lengths = shapely.length(geoms)
        t = shapely.line_locate_point(geoms, pts)
        near = np.asarray([[g.x, g.y] for g in shapely.line_interpolate_point(geoms, t)])
        a = np.asarray([[g.x, g.y] for g in shapely.line_interpolate_point(geoms, np.maximum(t - 0.5, 0))])
        b = np.asarray([[g.x, g.y] for g in shapely.line_interpolate_point(geoms, np.minimum(t + 0.5, lengths))])
        tang = b - a
        tang /= np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-9)[:, None]
        rel = P - near
        side = np.sign(tang[:, 0] * rel[:, 1] - tang[:, 1] * rel[:, 0])
        # vertices exactly on the path: take the side of the nearest vertex that has one
        if (side == 0).any() and (side != 0).any():
            idx = np.flatnonzero(side != 0)
            for i in np.flatnonzero(side == 0):
                side[i] = side[idx[np.argmin(np.abs(idx - i))]]
        at_end = ((t <= self.end_tol) & self.free[pi, 0]) | ((t >= lengths - self.end_tol) & self.free[pi, 1])
        squeeze = (dist < c) & ~at_end
        if not squeeze.any():
            return [line]

        # move squeezed vertices out to the clearance, on their own side
        normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1) * side[:, None]
        direction = np.where((dist > 0.05)[:, None], rel / np.maximum(dist, 1e-9)[:, None], normal)
        Q = P.copy()
        Q[squeeze] = near[squeeze] + direction[squeeze] * c[squeeze, None]

        # cut the wall where it crosses a path (side flips next to the path)
        runs, cur = [], [Q[0]]
        for i in range(1, len(Q)):
            crossing = side[i] != side[i - 1] and (squeeze[i] or squeeze[i - 1])
            if crossing:
                runs.append(cur); cur = [Q[i]]
            else:
                cur.append(Q[i])
        runs.append(cur)
        out = []
        for r in runs:
            if len(r) >= 2:
                l = LineString(r).simplify(0.05)
                if l.length >= 1.0:
                    out.append(l)
        self.moved += 1
        return out

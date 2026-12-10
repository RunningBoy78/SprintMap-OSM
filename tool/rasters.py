"""LiDAR points -> 1 m grids: DTM, canopy height, vegetation density bands."""
import numpy as np
from scipy import ndimage
from scipy.interpolate import griddata


def grid_stats(pts, x0, y0, nx, ny, res=1.0):
    x, y, z, cls, rn, nr = (pts[:, i] for i in range(6))
    ix = ((x - x0) / res).astype(int)
    iy = ((y - y0) / res).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (cls != 7) & (cls < 18)
    pts, ix, iy = pts[ok], ix[ok], iy[ok]
    x, y, z, cls, rn, nr = (pts[:, i] for i in range(6))
    idx = iy * nx + ix

    # --- DTM from ground (class 2), mean per cell, gaps interpolated
    g = cls == 2
    s = np.bincount(idx[g], z[g], nx * ny)
    c = np.bincount(idx[g], None, nx * ny)
    dtm = np.full(nx * ny, np.nan)
    dtm[c > 0] = s[c > 0] / c[c > 0]
    dtm = dtm.reshape(ny, nx)
    known = ~np.isnan(dtm)
    if nx * ny <= 1_500_000:
        yy, xx = np.mgrid[0:ny, 0:nx]
        lin = griddata((yy[known], xx[known]), dtm[known], (yy, xx), method="linear")
        near = griddata((yy[known], xx[known]), dtm[known], (yy, xx), method="nearest")
        lin[np.isnan(lin)] = near[np.isnan(lin)]
        dtm_f = lin
    else:
        # big areas: nearest-neighbour fill, then relax the filled cells towards their neighbours
        # (uses far less memory than a triangulation of millions of cells)
        idx_r, idx_c = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
        dtm_f = dtm[idx_r, idx_c]
        gap = ~known
        for _ in range(60):
            dtm_f[gap] = ndimage.uniform_filter(dtm_f, 3, mode="nearest")[gap]

    # --- heights above ground
    h = z - dtm_f[iy, ix]
    allc = np.bincount(idx, None, nx * ny).reshape(ny, nx)
    first = rn == 1
    # canopy: max height of any return
    chm = np.zeros(nx * ny)
    np.maximum.at(chm, idx, np.clip(h, 0, 60))
    chm = chm.reshape(ny, nx)
    bands = {}
    for name, lo, hi in [("low", -1, 0.4), ("under", 0.4, 2.5), ("mid", 2.5, 4), ("high", 4, 60)]:
        m = (h >= lo) & (h < hi) & (cls != 6)
        bands[name] = np.bincount(idx[m], None, nx * ny).reshape(ny, nx)
    first_high = np.bincount(idx[first & (h >= 3) & (cls != 6)], None, nx * ny).reshape(ny, nx)
    first_all = np.bincount(idx[first], None, nx * ny).reshape(ny, nx)
    return dict(dtm=dtm_f, ground_count=c.reshape(ny, nx), all=allc, chm=chm,
                first_high=first_high, first_all=first_all, **bands)


def box(a, r):
    return ndimage.uniform_filter(a.astype(float), size=2 * r + 1, mode="nearest")


def vegetation(st, r_canopy=4, r_under=5):
    """Returns canopy fraction and undergrowth density (0..1) grids."""
    canopy = box(st["first_high"], r_canopy) / np.maximum(box(st["first_all"], r_canopy), 1e-6)
    # Undergrowth: share of returns 0.4-2.5 m among returns reaching below 2.5 m
    u = box(st["under"], r_under)
    below = u + box(st["low"], r_under)
    under = u / np.maximum(below, 1e-6)
    return canopy, under


def slope_deg(dtm, res=1.0):
    gy, gx = np.gradient(dtm, res)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def hillshade(dtm, res=1.0, az=315, alt=45):
    """Grid rows run south->north (row 0 = south)."""
    dn, de = np.gradient(dtm, res)
    az, alt = np.radians(az), np.radians(alt)
    L = np.array([np.sin(az) * np.cos(alt), np.cos(az) * np.cos(alt), np.sin(alt)])
    norm = np.sqrt(de**2 + dn**2 + 1)
    hs = (-de * L[0] - dn * L[1] + L[2]) / norm
    return np.clip(hs, 0, 1)

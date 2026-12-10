"""Build a 1:4000 ISSprOM 2019-2 sprint base map for OpenOrienteering Mapper
from OpenStreetMap data (downloaded automatically) and, if you have it, LiDAR.

The terrain part (contours, form lines, cliffs, retaining walls, LiDAR vegetation) is the same as in the
LiDAR + OS sprintmap tool. Everything the OS MasterMap data used to give (buildings, roads, paths, water,
walls, fences, land cover ...) now comes from OpenStreetMap tags.

Terrain sources, in order of preference (set in the area's .yaml file):
  lidar: folder of .laz / .las point clouds   -> contours, form lines, cliffs, retaining walls, green from LiDAR
  dtm:   folder of .tif / .asc DTM rasters      -> contours, form lines, cliffs, retaining walls (no LiDAR green)
  neither                                       -> OpenStreetMap features only

Usage:  python build_osm.py ..\\areas\\my_area.yaml
"""
import datetime
import glob
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from pyproj import Transformer
from rasterio import features as rfeatures
from rasterio.transform import Affine
from scipy import ndimage
from shapely.geometry import LineString, box
from shapely.ops import unary_union

import kpcliffs
import osm
import rasters
from pathclear import PathClearance
from maplib import Omap, contours, form_lines, lines, mask_to_polys, polys, read_points, save_png

HERE = Path(__file__).resolve().parent
EMPTY = box(0, 0, 0, 0).buffer(0)

DEFAULTS = {
    "scale": 4000, "crs": 27700, "size": [1040, 720],
    "symbol_set": str(HERE / "ISSprOM 2019_4000.omap"), "output_dir": str(HERE.parent / "output"),
    "contour_interval": 2.5, "index_every": 5, "contour_smoothing": 1.5, "contour_min_length": 10,
    "cut_contours_at_buildings": True, "uncrossable_water_width": 5.0,
    "form_lines": {"enabled": True, "formlinesteepness": 0.45, "formlineaddition": 17, "minimumgap": 30,
                   "point_spacing": 1.0, "min_length": 6},
    "vegetation": {"canopy_min": 0.20, "tree_height": 5, "min_area_forest": 100, "green1": 0.22,
                   "green2": 0.35, "min_area_green": 50},
    "cliffs": {"method": "karttapullautin", "cliff1": 1.15, "cliff2": 2.0, "cliffsteepfactor": 0.38,
               "cliffflatplace": 3.5, "cliffnosmallciffs": 5.5, "pair_radius": 4.5, "join_gap": 2,
               "impassable_height": 2.0, "small_max_length": 4.0, "cliff_min_length": 2.0, "building_gap": 1.0},
    "retaining_walls": {"enabled": True, "near_distance": 2.0, "min_share": 0.5, "impassable_height": 1.5,
                        "water_distance": 3.0},
    "osm": {"rock": False, "trees": True, "residential_as_gardens": False, "wall_impassable_height": 1.5,
            "min_wall_length": 2.0},
    "path_clearance": {"enabled": True, "gap_mm": 0.15},
    "declination": 0.0,
}

# ----------------------------------------------------------------------------- OSM tag tables
PAVED = {"asphalt", "paved", "concrete", "concrete:plates", "concrete:lanes", "paving_stones", "sett",
         "cobblestone", "unhewn_cobblestone", "metal", "wood", "tartan", "artificial_turf", "acrylic",
         "rubber", "brick", "bricks", "chipseal", "granite", "stone", "clay"}
UNPAVED = {"unpaved", "dirt", "earth", "ground", "grass", "gravel", "fine_gravel", "compacted", "mud", "sand",
           "pebblestone", "rock", "woodchips", "grass_paver", "shells", "stepping_stones"}
ROAD_WIDTH = {"motorway": 12, "trunk": 9, "primary": 8, "secondary": 7, "tertiary": 6.5, "unclassified": 5,
              "residential": 5.5, "living_street": 5, "service": 3.5, "road": 5, "busway": 4, "bus_guideway": 4,
              "pedestrian": 4, "raceway": 6}
HEAVY = {"motorway", "trunk", "primary", "secondary"}
FOREST = (("natural", "wood"), ("landuse", "forest"))
ROUGH = {"heath", "moor", "fell", "grassland", "scrub", "wetland"}
WATER_AREA = (("natural", "water"), ("waterway", "riverbank"), ("waterway", "dock"), ("landuse", "reservoir"),
              ("landuse", "basin"), ("leisure", "swimming_pool"), ("water", None))
OOB = (("power", "substation"), ("power", "plant"), ("landuse", "construction"), ("landuse", "military"),
       ("man_made", "wastewater_plant"), ("man_made", "storage_tank"), ("man_made", "reservoir_covered"),
       ("amenity", "prison"), ("military", None), ("garden:type", "residential"), ("garden:type", "private"))


def num(v, default=None):
    try:
        return float(str(v).split(";")[0].replace("m", "").strip())
    except (TypeError, ValueError):
        return default


def has(t, key, val=None):
    return key in t and (val is None or t[key] == val)


# ----------------------------------------------------------------------------- map area
def gridref_to_en(s):
    """OS grid reference ('SD 95301 26454', 'SD9526') -> easting, northing in metres."""
    s = s.replace(" ", "").upper()
    l1, l2 = ord(s[0]) - 65, ord(s[1]) - 65
    l1 -= l1 > 7
    l2 -= l2 > 7
    e100 = ((l1 - 2) % 5) * 5 + (l2 % 5)
    n100 = (19 - (l1 // 5) * 5) - (l2 // 5)
    d = s[2:]
    if len(d) % 2 or not d.isdigit():
        raise ValueError(f"Can't read the grid reference {s}")
    h = len(d) // 2
    return e100 * 100000 + int(d[:h].ljust(5, "0")), n100 * 100000 + int(d[h:].ljust(5, "0"))


def en_to_tile(e, n, km=5):
    """Easting/northing -> OS tile name of the 5 km LiDAR tile containing it (e.g. SE0025)."""
    e100, n100 = int(e // 100000), int(n // 100000)
    l1 = (19 - n100) - (19 - n100) % 5 + (e100 + 10) // 5
    l2 = (19 - n100) * 5 % 25 + e100 % 5
    l1 += l1 > 7
    l2 += l2 > 7
    ek, nk = int(e % 100000) // 1000 // km * km, int(n % 100000) // 1000 // km * km
    return f"{chr(l1 + 65)}{chr(l2 + 65)}{ek:02d}{nk:02d}"


def map_area(cfg):
    crs = cfg["crs"]
    centre_ll = None
    if cfg.get("bbox_latlon"):
        w, s, e, n = cfg["bbox_latlon"]
        centre_ll = ((w + e) / 2, (s + n) / 2)
    elif isinstance(cfg.get("centre"), (list, tuple)):
        centre_ll = (cfg["centre"][1], cfg["centre"][0])   # given as [lat, lon]
    if str(crs).lower() == "auto":
        if centre_ll is None:
            sys.exit("crs: auto needs 'centre: [lat, lon]' or 'bbox_latlon'")
        zone = int((centre_ll[0] + 180) // 6) + 1
        crs = (32600 if centre_ll[1] >= 0 else 32700) + zone
    crs = int(crs)
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    if cfg.get("extent"):
        E0, N0, E1, N1 = cfg["extent"]
    elif cfg.get("bbox_latlon"):
        w, s, e, n = cfg["bbox_latlon"]
        xs, ys = to_grid.transform([w, e, w, e], [s, s, n, n])
        E0, N0, E1, N1 = min(xs), min(ys), max(xs), max(ys)
    elif cfg.get("centre") is not None:
        c = cfg["centre"]
        if isinstance(c, str):
            if crs != 27700:
                sys.exit("An OS grid reference centre needs crs: 27700")
            ce, cn = gridref_to_en(c)
        else:
            ce, cn = to_grid.transform(c[1], c[0])
        w, h = cfg["size"]
        E0, N0, E1, N1 = ce - w / 2, cn - h / 2, ce + w / 2, cn + h / 2
    else:
        sys.exit("Set the map area: 'centre' + 'size', 'extent' or 'bbox_latlon' in the .yaml file")
    E0, N0, E1, N1 = (math.floor(E0), math.floor(N0), math.ceil(E1), math.ceil(N1))
    return crs, (E0, N0, E1, N1)


def load_cfg(path):
    raw = yaml.safe_load(open(path, encoding="utf-8")) or {}
    cfg = {}
    for k, v in DEFAULTS.items():
        cfg[k] = dict(v, **(raw.get(k) or {})) if isinstance(v, dict) else raw.get(k, v)
    for k, v in raw.items():
        cfg.setdefault(k, v)
    base = Path(path).resolve().parent
    for k in ("lidar", "dtm", "osm_file", "output_dir", "symbol_set"):
        if cfg.get(k) and k in raw and not os.path.isabs(str(cfg[k])):
            cfg[k] = str((base / cfg[k]).resolve())
    cfg.setdefault("name", Path(path).stem)
    return cfg


# ----------------------------------------------------------------------------- terrain input
def lidar_files(folder, bb):
    import laspy
    out = []
    for fn in sorted(glob.glob(os.path.join(folder, "**", "*.la[sz]"), recursive=True)):
        try:
            with laspy.open(fn) as f:
                h = f.header
                if not (h.maxs[0] < bb[0] or h.mins[0] > bb[2] or h.maxs[1] < bb[1] or h.mins[1] > bb[3]):
                    out.append(fn)
        except Exception as ex:
            print(f"  skipping {os.path.basename(fn)}: {ex}")
    return out


def read_dtm(folder, tf, ny, nx, crs):
    import rasterio
    from rasterio.warp import Resampling, reproject
    dst = np.full((ny, nx), np.nan, np.float32)
    files = sorted(glob.glob(os.path.join(folder, "**", "*.tif"), recursive=True) +
                   glob.glob(os.path.join(folder, "**", "*.tiff"), recursive=True) +
                   glob.glob(os.path.join(folder, "**", "*.asc"), recursive=True))
    used = 0
    for fn in files:
        with rasterio.open(fn) as src:
            tmp = np.full((ny, nx), np.nan, np.float32)
            reproject(rasterio.band(src, 1), tmp, src_crs=src.crs or f"EPSG:{crs}", dst_transform=tf,
                      dst_crs=f"EPSG:{crs}", dst_nodata=np.nan, resampling=Resampling.bilinear)
            ok = np.isfinite(tmp) & (tmp > -1000)
            if ok.any():
                dst[ok] = tmp[ok]
                used += 1
    if not np.isfinite(dst).any():
        return None, 0
    miss = ~np.isfinite(dst)
    if miss.any():
        idx = ndimage.distance_transform_edt(miss, return_distances=False, return_indices=True)
        dst = dst[tuple(idx)]
    return dst.astype(float), used


# ----------------------------------------------------------------------------- main
def main(cfg_path):
    t_start = datetime.datetime.now()
    cfg = load_cfg(cfg_path)
    name = cfg["name"]
    crs, (E0, N0, E1, N1) = map_area(cfg)
    clip = box(E0, N0, E1, N1)
    scale = cfg["scale"]
    print(f"Map '{name}': {E1 - E0} x {N1 - N0} m = {(E1 - E0) * 1000 / scale:.0f} x "
          f"{(N1 - N0) * 1000 / scale:.0f} mm at 1:{scale} (EPSG:{crs})")
    if (E1 - E0) * (N1 - N0) > 8e6:
        print("  WARNING: that is a big area - it may take a long time and a lot of memory.")
    buf, res = 60, 1.0
    gx0, gy0 = E0 - buf, N0 - buf
    nx, ny = int((E1 - E0 + 2 * buf) / res), int((N1 - N0 + 2 * buf) / res)
    tf = Affine(res, 0, gx0, 0, res, gy0)
    bb = (gx0, gy0, gx0 + nx * res, gy0 + ny * res)
    stamp = t_start.strftime("%Y-%m-%d_%H%M")
    out_dir = Path(os.environ.get("MAP_OUTPUT_DIR") or Path(cfg["output_dir"]) / f"{name}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {out_dir}")
    log = [f"{name}  built {t_start:%d %b %Y %H:%M}", f"Area EPSG:{crs} {E0} {N0} {E1} {N1}"]

    # ------------------------------------------------ aerial photo (asked first, so you can then leave it running)
    aerial_file = None
    try:
        import aerial
        aerial_file, alog = aerial.make(cfg, name, crs, (E0, N0, E1, N1), out_dir)
        log += alog
    except Exception as ex:
        print(f"  no aerial photo: {ex}")
        log.append(f"Aerial photo failed: {ex}")

    # ------------------------------------------------ OpenStreetMap
    print("OpenStreetMap data ...")
    osm_path = out_dir / "osm_data.json"
    if cfg.get("osm_file"):
        print(f"  using {cfg['osm_file']}")
        shutil.copy(cfg["osm_file"], out_dir / ("osm_data" + Path(cfg["osm_file"]).suffix))
        osm_path = cfg["osm_file"]
    else:
        to_ll = Transformer.from_crs(crs, 4326, always_xy=True)
        lons, lats = to_ll.transform([bb[0], bb[2], bb[0], bb[2]], [bb[1], bb[1], bb[3], bb[3]])
        try:
            osm.download((min(lons), min(lats), max(lons), max(lats)), osm_path)
        except RuntimeError as ex:
            old = sorted(glob.glob(str(Path(cfg["output_dir"]) / f"{name}_*" / "osm_data.json")))
            old = [o for o in old if Path(o) != osm_path]
            if not old:
                sys.exit(f"{ex}\nCheck your internet connection and try again in a few minutes.")
            print(f"  {ex}\n  using the copy from the last run: {old[-1]}")
            shutil.copy(old[-1], osm_path)
    feats = osm.features(osm.load(osm_path), crs)
    print(f"  {len(feats):,} OSM features")
    log.append(f"OpenStreetMap: {len(feats)} features")

    pts_, ars, lns = ([f for f in feats if f.kind == k] for k in ("point", "area", "line"))
    ocfg = cfg["osm"]

    def A(pred):
        g = [f.geom for f in ars if pred(f.tags)]
        return unary_union(g).buffer(0) if g else EMPTY

    def match(t, table):
        return any(has(t, k, v) for k, v in table)

    # ------------------------------------------------ terrain
    have_lidar = have_dtm = False
    st = dtm = canopy = under = pts = None
    if cfg.get("lidar") and os.path.isdir(cfg["lidar"]):
        files = lidar_files(cfg["lidar"], bb)
        if files:
            print(f"Reading LiDAR ({len(files)} file{'s' * (len(files) > 1)}) ...")
            parts = []
            for fn in files:
                try:
                    parts.append(read_points(fn, bb))
                except SystemExit:
                    pass                      # tile overlaps the margin only
            if not parts:
                sys.exit("The LiDAR files do not cover the map area")
            pts = np.vstack(parts)
            print(f"  {len(pts):,} points")
            st = rasters.grid_stats(pts, gx0, gy0, nx, ny, res)
            dtm = st["dtm"]
            canopy, under = rasters.vegetation(st)
            have_lidar = True
            log.append(f"LiDAR: {', '.join(os.path.basename(f) for f in files)} ({len(pts):,} points)")
    if not have_lidar and cfg.get("dtm") and os.path.isdir(cfg["dtm"]):
        print("Reading DTM rasters ...")
        dtm, used = read_dtm(cfg["dtm"], tf, ny, nx, crs)
        if dtm is not None:
            have_dtm = True
            print(f"  {used} raster(s) cover the map")
            log.append(f"DTM rasters: {used}")
    if not (have_lidar or have_dtm):
        msg = "No LiDAR or DTM covering the map was found - making an OpenStreetMap-only map (no contours)."
        if crs == 27700:
            tiles = sorted({en_to_tile(e, n) for e in range(int(E0), int(E1) + 1, 500) for n in range(int(N0), int(N1) + 1, 500)}
                           | {en_to_tile(E1, N1), en_to_tile(E0, N1), en_to_tile(E1, N0)})
            msg += f"\n  LiDAR tiles needed for this area: {', '.join(tiles)}"
        print("  " + msg)
        log.append(msg)
    terrain = have_lidar or have_dtm

    # ------------------------------------------------ OSM layers
    g_build = A(lambda t: has(t, "building") and t["building"] not in ("no", "roof") and t.get("location") != "underground"
                and not has(t, "tunnel"))
    g_canopy = A(lambda t: has(t, "building", "roof"))
    g_water = A(lambda t: match(t, WATER_AREA) and t.get("covered") != "yes" and t.get("location") != "indoor"
                and t.get("indoor") != "yes" and t.get("intermittent") != "yes")
    g_marsh = A(lambda t: has(t, "natural", "wetland"))
    g_forest = A(lambda t: match(t, FOREST))
    g_rough = A(lambda t: t.get("natural") in ROUGH or t.get("landuse") in ("greenfield", "brownfield"))
    g_scrub = A(lambda t: has(t, "natural", "scrub"))
    g_orchard = A(lambda t: has(t, "landuse", "orchard"))
    g_cult = A(lambda t: t.get("landuse") in ("allotments", "vineyard", "plant_nursery"))
    g_oob = A(lambda t: match(t, OOB) or (has(t, "leisure", "garden") and t.get("access") in ("private", "no")))
    paved_area = A(lambda t: (
        has(t, "area:highway") or has(t, "place", "square") or has(t, "railway", "platform")
        or has(t, "amenity", "marketplace")
        or (has(t, "highway") and t.get("area") == "yes")
        or (has(t, "amenity", "parking") and t.get("parking") not in ("underground", "multi-storey", "rooftop")
            and t.get("surface") not in UNPAVED)
        or (t.get("leisure") in ("pitch", "track", "playground", "sports_centre") and t.get("surface") in PAVED)
        or (t.get("surface") in PAVED and (has(t, "landuse") or has(t, "amenity") or has(t, "leisure")))))

    # roads (centre lines) -> paved areas by width
    light_r, heavy_r = [], []
    lines_506, lines_505, lines_5011, lines_532, lines_507, lines_5016, lines_5017 = [], [], [], [], [], [], []
    road_refs = []
    for f in lns:
        t = f.tags
        hw = t.get("highway")
        if not hw or t.get("area") == "yes" or t.get("tunnel") not in (None, "no") or t.get("location") == "underground":
            continue
        if hw in ("proposed", "construction", "abandoned", "disused", "razed", "platform", "corridor", "elevator"):
            continue
        road_refs.append(f.geom)
        surf = t.get("surface")
        base = hw.replace("_link", "")
        w = num(t.get("width"))
        if base in ROAD_WIDTH and base != "pedestrian" or (hw == "track" and (surf in PAVED or t.get("tracktype") == "grade1")):
            if hw == "service" and t.get("service") in ("driveway", "alley", "emergency_access"):
                w = w or 3.0
            w = w or ROAD_WIDTH.get(base, 3.0)
            (heavy_r if base in HEAVY else light_r).append(f.geom.buffer(w / 2, cap_style=2 if t.get("bridge") else 1))
            sw = t.get("sidewalk") or t.get("sidewalk:both")
            sides = {"both": 2, "left": 1, "right": 1}.get(sw, 0)
            if sides:
                light_r.append(f.geom.buffer(w / 2 + 2.0))
        elif hw == "pedestrian":
            light_r.append(f.geom.buffer((w or 4.0) / 2))
        elif hw == "track":
            (lines_505 if surf not in UNPAVED or w is None or w >= 1.8 else lines_506).append(f.geom)
        elif hw == "steps":
            lines_532.append(f.geom)
        elif hw in ("footway", "cycleway", "path", "bridleway"):
            paved = surf in PAVED or (surf is None and hw in ("footway", "cycleway"))
            if t.get("informal") == "yes" or t.get("trail_visibility") in ("bad", "horrible", "no", "intermediate"):
                lines_507.append(f.geom)
            elif paved:
                (lines_5017 if (w or 0) >= 1.8 or hw == "cycleway" else lines_5016).append(f.geom)
            elif hw == "bridleway" or (w or 0) >= 1.8:
                lines_505.append(f.geom)
            else:
                lines_506.append(f.geom)
    g_heavy = unary_union(heavy_r).buffer(0) if heavy_r else EMPTY
    g_light = unary_union(light_r + [paved_area]).buffer(0)
    g_light = g_light.difference(g_heavy).buffer(0) if not g_heavy.is_empty else g_light
    g_paved = unary_union([g_light, g_heavy]).buffer(0)

    # rivers and canals given only as centre lines
    wl = []
    for f in lns:
        ww = f.tags.get("waterway")
        if ww in ("river", "canal") and f.tags.get("tunnel") in (None, "no"):
            g = f.geom.difference(g_water.buffer(1.0)) if not g_water.is_empty else f.geom
            if g.length > 5:
                wl.append(g.buffer((num(f.tags.get("width")) or (6.0 if ww == "river" else 8.0)) / 2))
    if wl:
        g_water = unary_union([g_water] + wl).buffer(0)

    g_garden = EMPTY
    if ocfg.get("residential_as_gardens"):
        resid = A(lambda t: has(t, "landuse", "residential"))
        other = A(lambda t: not has(t, "landuse", "residential") and not has(t, "building")
                  and (has(t, "landuse") or has(t, "leisure") or has(t, "amenity") or has(t, "natural")))
        path_buf = unary_union(lines_506 + lines_505 + lines_5016 + lines_5017 + lines_532 + lines_507).buffer(1.5) \
            if (lines_506 + lines_505 + lines_5016 + lines_5017 + lines_532 + lines_507) else EMPTY
        g_garden = resid.difference(unary_union([g_build, g_paved, g_water, other, path_buf]).buffer(0.3)).buffer(-0.5).buffer(0.5)
        print(f"  private gardens (from residential areas): {g_garden.area / 1e4:.1f} ha")

    def rast(g):
        if g is None or g.is_empty:
            return np.zeros((ny, nx), bool)
        return rfeatures.rasterize([(g, 1)], out_shape=(ny, nx), transform=tf).astype(bool)

    r_build, r_water, r_paved, r_garden = rast(g_build), rast(g_water), rast(g_paved), rast(g_garden)
    manmade = r_build | r_water | r_paved | r_garden

    om = Omap(cfg["symbol_set"], scale, (E0 + E1) / 2, (N0 + N1) / 2)
    P_VEG, P_OSM, P_TER = "Vegetation", "Man-made and water (OSM)", "Landforms (LiDAR)"

    # ------------------------------------------------ vegetation
    print("Vegetation ...")
    v = cfg["vegetation"]
    if have_lidar:
        lidar_forest = (canopy >= v["canopy_min"]) | (ndimage.maximum_filter(st["chm"], 5) >= v["tree_height"]) & (canopy >= v["canopy_min"] / 2)
        forest = (rast(g_forest) | lidar_forest) & ~manmade
    else:
        forest = rast(g_forest) & ~manmade
    forest_polys = mask_to_polys(forest, tf, v["min_area_forest"], 0.7, open_r=2, close_r=2)
    g_forest_map = unary_union(forest_polys) if forest_polys else EMPTY
    nonopen = unary_union([g for g in [g_build, g_water, g_paved, g_garden, g_oob, g_canopy] if not g.is_empty]) \
        if any(not g.is_empty for g in [g_build, g_water, g_paved, g_garden, g_oob, g_canopy]) else EMPTY
    open_area = clip.difference(g_forest_map).difference(nonopen).buffer(0)
    rough = unary_union([g_rough, g_scrub]) if have_lidar else g_rough.difference(g_scrub)
    special = unary_union([g_orchard, g_cult])
    for p in polys(open_area.difference(rough).difference(special).intersection(clip)):
        if p.area >= 8:
            om.area(P_VEG, "401", p)
    for g, code in ((rough, "403"), (g_orchard, "413"), (g_cult, "412")):
        for p in polys(open_area.intersection(g).intersection(clip)):
            if p.area >= 8:
                om.area(P_VEG, code, p)
    if have_lidar:     # green from the LiDAR undergrowth density, inside forest and scrub
        green_zone = (rast(g_forest_map) | rast(g_scrub)) & ~manmade
        for code, thr in (("406", v["green1"]), ("408", v["green2"])):
            m = green_zone & (under >= thr)
            for p in mask_to_polys(m, tf, v["min_area_green"], 0.7, open_r=1, close_r=1):
                for q in polys(p.intersection(clip)):
                    om.area(P_VEG, code, q)
    else:              # no LiDAR: OSM scrub as slow running
        for p in polys(g_scrub.difference(nonopen).intersection(clip)):
            if p.area >= v["min_area_green"]:
                om.area(P_VEG, "406", p)

    # ------------------------------------------------ man-made and water
    print("OSM features ...")
    for g in (g_garden, g_oob):
        for p in polys(g.intersection(clip)):
            if p.area > 2:
                om.area(P_OSM, "520", p)
    for g, code in ((g_light, "501.5"), (g_heavy, "501.11")):
        for p in polys(g.intersection(clip)):
            if p.area > 2:
                om.area(P_OSM, code, p)
    for p in polys(g_marsh.intersection(clip)):
        om.area(P_OSM, "308", p)
    wide = cfg["uncrossable_water_width"]
    for p in polys(g_water.intersection(clip)):
        if p.area > 2:
            width = 2 * p.area / max(p.length, 1e-6)
            om.area(P_OSM, "301" if width >= wide or p.area > 2000 else "302", p)
    for p in polys(g_canopy.difference(g_build).intersection(clip)):
        if p.area > 2:
            om.area(P_OSM, "522", p)
    for p in polys(g_build.intersection(clip)):
        if p.area > 1:
            om.area(P_OSM, "521", p)

    paved_buf = g_paved.buffer(0.5)
    path_lines = []                     # kept so walls can be moved clear of them (pathclear.py)
    def draw(code, geoms, min_len=3, part=P_OSM, cut_paved=True):
        if not geoms:
            return 0
        n = 0
        g = unary_union(geoms).intersection(clip)
        if cut_paved:
            g = g.difference(paved_buf)
        for l in lines(g):
            if l.length >= min_len:
                om.line(part, code, l)
                n += 1
                if code in ("505.2", "506", "507", "501.6", "501.7"):
                    path_lines.append((code, l))
        return n
    draw("505.2", lines_505)
    draw("506", lines_506)
    draw("507", lines_507)
    draw("501.6", lines_5016)
    draw("501.7", lines_5017)
    draw("532.6", lines_532, min_len=1, cut_paved=False)

    # walls closer to a path than the symbols allow are pushed sideways (see pathclear.py)
    pcfg = cfg["path_clearance"]
    pc = PathClearance(path_lines, scale, pcfg.get("gap_mm", 0.15)) if pcfg.get("enabled", True) and path_lines else None

    def clear(l, code):
        return pc.apply(l, code) if pc is not None else [l]

    # watercourses
    wbuf = g_water.buffer(0.3) if not g_water.is_empty else None
    for f in lns:
        ww = f.tags.get("waterway")
        if ww in ("stream", "ditch", "drain") and f.tags.get("tunnel") in (None, "no"):
            g = f.geom.intersection(clip)
            if wbuf is not None:
                g = g.difference(wbuf)
            for l in lines(g):
                if l.length >= 3:
                    om.line(P_OSM, "305" if ww == "stream" else "306", l)

    # railways (one line per track)
    drawn_rail = []
    rails = sorted([f.geom for f in lns if f.tags.get("railway") in ("rail", "light_rail", "narrow_gauge", "preserved")
                    and f.tags.get("tunnel") in (None, "no")], key=lambda g: -g.length)
    for g in rails:
        g = g.intersection(clip)
        if drawn_rail:
            g = g.difference(unary_union(drawn_rail).buffer(5.0))
        for l in lines(g):
            if l.length >= 5:
                om.line(P_OSM, "509.1", l)
                drawn_rail.append(l)
    for f in lns:
        if f.tags.get("railway") == "tram":
            for l in lines(f.geom.intersection(clip)):
                om.line(P_OSM, "509.2", l)
        pw = f.tags.get("power")
        if pw in ("line", "minor_line") or f.tags.get("aerialway") not in (None, "pylon", "station"):
            for l in lines(f.geom.intersection(clip)):
                om.line(P_OSM, "511" if pw == "line" else "510", l)

    # walls, fences, hedges
    wall_h = ocfg["wall_impassable_height"]
    os_walls, other_barriers, osm_retaining = [], [], []
    bb_buf = g_build.buffer(0.3) if not g_build.is_empty else None
    for f in lns + [osm.Feature("line", a.tags, a.geom.boundary) for a in ars if has(a.tags, "barrier")]:
        b = f.tags.get("barrier")
        if not b:
            continue
        hgt = num(f.tags.get("height"))
        if b in ("wall", "city_wall"):
            code = "515" if b == "city_wall" or (hgt or 0) >= wall_h else cfg.get("boundary_symbol", "513.1")
        elif b == "retaining_wall":
            code = "retaining"
        elif b in ("fence", "guard_rail", "railing"):
            code = "518" if (hgt or 0) >= wall_h + 0.3 or f.tags.get("fence_type") in ("palisade", "security") else "516"
        elif b == "hedge":
            code = "410.1"
        else:
            continue
        g = f.geom.intersection(clip)
        if bb_buf is not None and code != "410.1":
            g = g.difference(bb_buf)
        for l in lines(g):
            if l.length < ocfg["min_wall_length"]:
                continue
            if code == "retaining":
                osm_retaining.append((l, hgt))
            elif code in ("513.1", "515"):
                os_walls.append((l, code))
            else:
                other_barriers.append((l, code))
    for l, code in other_barriers:
        for l2 in (clear(l, code) if code in ("516", "518", "410.1") else [l]):   # fences and hedges too
            om.line(P_OSM, code, l2)

    # cliffs drawn in OSM (natural=cliff: lower side on the right, the same as OOM)
    osm_cliffs = [f.geom for f in lns if has(f.tags, "natural", "cliff")] + \
                 [a.geom.boundary for a in ars if has(a.tags, "natural", "cliff")]
    imp_h = cfg["cliffs"]["impassable_height"]

    def drop_near(g, r=3.0):
        m = rast(g.buffer(r))
        return float(dtm[m].max() - dtm[m].min()) if m.any() else 0.0
    for g in osm_cliffs:
        h = drop_near(g) if terrain else imp_h
        for l in lines(g.intersection(clip)):
            if l.length >= 1.0:
                om.line(P_OSM, "201" if h >= imp_h else "202.1", l)
    g_oscliff = unary_union([g.buffer(2.0) for g in osm_cliffs]) if osm_cliffs else None

    if ocfg.get("rock"):
        for g, code in ((A(lambda t: has(t, "natural", "bare_rock")), "214"), (A(lambda t: has(t, "natural", "scree")), "210"),
                        (A(lambda t: has(t, "natural", "shingle")), "210")):
            for p in polys(g.intersection(clip)):
                if p.area > 4:
                    om.area(P_OSM, code, p)

    # point features
    forest_r_geom = g_forest_map
    for f in pts_:
        t, p = f.tags, f.geom
        if not clip.contains(p):
            continue
        code = None
        if has(t, "natural", "spring"):
            code = "312"
        elif has(t, "man_made", "water_well") or has(t, "amenity", "fountain") or has(t, "amenity", "drinking_water"):
            code = "311"
        elif t.get("man_made") in ("tower", "mast", "communications_tower", "chimney", "water_tower") or \
                t.get("generator:source") == "wind" or has(t, "power", "generator") and t.get("generator:method") == "wind_turbine":
            code = "524"
        elif t.get("man_made") in ("cairn", "survey_point") or t.get("historic") in ("memorial", "boundary_stone", "milestone", "wayside_cross") \
                or has(t, "tourism", "artwork") and t.get("artwork_type") in ("statue", "sculpture"):
            code = "526"
        elif ocfg.get("trees") and has(t, "natural", "tree") and not forest_r_geom.contains(p):
            code = "417"
        elif ocfg.get("rock") and t.get("natural") in ("stone", "rock"):
            code = "205"
        if code:
            om.point(P_OSM, code, p.x, p.y)

    # ------------------------------------------------ landforms
    nc = nret = ndrop = nos = 0
    override = []
    if terrain:
        cut = g_build.buffer(0.5) if cfg["cut_contours_at_buildings"] and not g_build.is_empty else None

        def lf(code, ls):
            if cut is not None:
                ls = ls.difference(cut)
            for l in lines(ls):
                if l.length >= 4:
                    om.line(P_TER, code, l)
        ci = cfg["contour_interval"]
        print(f"Contours ({ci} m) ...")
        ncont = 0
        for lev, ls in contours(dtm, gx0, gy0, res, ci, cfg["contour_smoothing"], cfg["contour_min_length"], clip):
            k = lev / ci
            idx = abs(k - round(k)) < 1e-6 and int(round(k)) % cfg["index_every"] == 0
            lf("102" if idx else "101", ls)
            ncont += 1
        print(f"  {ncont} contours")
        log.append(f"{ncont} contour pieces")
        fl = cfg["form_lines"]
        if fl.get("enabled", True):
            print(f"Form lines ({ci / 2} m) ...")
            fexcl = unary_union([g for g in [g_build.buffer(2), g_water] if not g.is_empty]) if not g_build.is_empty or not g_water.is_empty else None
            nf = 0
            for lev, ls in form_lines(dtm, gx0, gy0, res, ci, cfg["contour_smoothing"], fl, clip, fexcl):
                lf("103", ls)
                nf += 1
            print(f"  {nf} form lines")
            log.append(f"{nf} form lines")

        print("Cliffs and retaining walls ...")
        ccfg, rcfg = cfg["cliffs"], cfg["retaining_walls"]
        smz = ndimage.gaussian_filter(dtm, 0.7)

        def zat(e, n):
            return smz[min(max(int((n - gy0) / res), 0), dtm.shape[0] - 1), min(max(int((e - gx0) / res), 0), dtm.shape[1] - 1)]

        def low_on_right(ls):
            if ls.length < 0.5:
                return ls
            mid = ls.interpolate(0.5, normalized=True)
            a = ls.interpolate(max(0, 0.5 - 1 / ls.length), normalized=True)
            b_ = ls.interpolate(min(1, 0.5 + 1 / ls.length), normalized=True)
            de, dn = b_.x - a.x, b_.y - a.y
            L = (de * de + dn * dn) ** 0.5 or 1
            re_, rn = dn / L * 2.5, -de / L * 2.5
            return LineString(ls.coords[::-1]) if zat(mid.x + re_, mid.y + rn) > zat(mid.x - re_, mid.y - rn) else ls

        def wall_height(ls, off=1.5, out=4.0):
            hs = []
            n = max(int(ls.length), 2)
            for k in range(n + 1):
                t_ = k / n
                p = ls.interpolate(t_, normalized=True)
                a = ls.interpolate(max(0.0, t_ - 0.5 / ls.length), normalized=True)
                b_ = ls.interpolate(min(1.0, t_ + 0.5 / ls.length), normalized=True)
                de, dn = b_.x - a.x, b_.y - a.y
                L = (de * de + dn * dn) ** 0.5
                if L == 0:
                    continue
                ue, un = dn / L, -de / L
                z = {d: dtm[min(max(int((p.y + un * d - gy0) / res), 0), dtm.shape[0] - 1),
                            min(max(int((p.x + ue * d - gx0) / res), 0), dtm.shape[1] - 1)] for d in (-out, -off, off, out)}
                step = z[off] - z[-off]
                bg = ((z[out] - z[off]) + (z[-off] - z[-out])) / 2 / (out - off)
                hs.append(abs(step - bg * 2 * off))
            return float(np.median(hs)) if hs else 0.0

        # OSM retaining walls: height from the terrain, tags on the low side
        for l, hgt in osm_retaining:
            h = hgt if hgt is not None else wall_height(l)
            wc = "515" if h >= rcfg["impassable_height"] else "513.2"
            for l2 in clear(l if wc == "515" else low_on_right(l), wc):
                om.line(P_OSM, wc, l2)
        if have_lidar:
            ground = pts[pts[:, 3] == 2][:, :3]
        else:   # DTM cells as ground points
            jj, ii = np.mgrid[0:ny, 0:nx]
            ground = np.column_stack([gx0 + (ii.ravel() + 0.5) * res, gy0 + (jj.ravel() + 0.5) * res, dtm.ravel()])
        excl = unary_union([g for g in [g_build.buffer(ccfg["building_gap"]), g_water.buffer(0.5)] if not g.is_empty]) \
            if not (g_build.is_empty and g_water.is_empty) else None
        found = kpcliffs.cliff_lines(ground, dtm, gx0, gy0, res, ccfg, clip, excl)
        heights = []
        if rcfg.get("enabled", True):
            near = rcfg["near_distance"]
            refs = [l for l, _ in os_walls] + [l for l, _ in other_barriers] + [l for l, _ in osm_retaining]
            refs += [g.boundary for g in (g_build, g_paved, g_garden) if not g.is_empty]
            refs += [f.geom for f in lns if f.tags.get("man_made") in ("embankment", "cutting")
                     or f.tags.get("embankment") == "yes" or f.tags.get("cutting") == "yes"]
            refs += road_refs
            ref_zone = unary_union(refs).buffer(near) if refs else EMPTY
            water_edge = g_water.boundary.buffer(rcfg["water_distance"]) if not g_water.is_empty else None
            wall_lines = unary_union([l for l, _ in os_walls] + [l for l, _ in osm_retaining]) \
                if os_walls or osm_retaining else None
            ret_zone = unary_union([l for l, _ in osm_retaining]).buffer(0.5) if osm_retaining else None
        for code, ls, drop in found:
            if g_oscliff is not None and ls.intersection(g_oscliff).length >= 0.5 * ls.length:
                nos += 1
                continue
            if rcfg.get("enabled", True):
                if water_edge is not None and ls.intersection(water_edge).length >= 0.5 * ls.length:
                    ndrop += 1
                    continue
                if ls.intersection(ref_zone).length >= rcfg["min_share"] * ls.length:
                    hgt = wall_height(ls)
                    heights.append(hgt)
                    wcode = "515" if hgt >= rcfg["impassable_height"] else "513.2"
                    geom = ls
                    if wall_lines is not None:
                        w = wall_lines.intersection(ls.buffer(near + 0.5))
                        if w.length >= 0.6 * ls.length:
                            override.append(ls.buffer(near + 0.5))
                            geom = w
                            if ret_zone is not None and w.intersection(ret_zone).length > 0.5 * w.length:
                                nret += 1
                                continue          # already drawn as an OSM retaining wall
                    for l in lines(geom):
                        if l.length >= 1.0:
                            for l2 in clear(low_on_right(l) if wcode == "513.2" else l, wcode):
                                om.line(P_TER, wcode, l2)
                    nret += 1
                    continue
            om.line(P_TER, code, ls)
            nc += 1
        n515 = sum(h >= rcfg["impassable_height"] for h in heights)
        msg = (f"{nc} rock cliffs, {nret} retaining walls ({n515} x 515, {len(heights) - n515} x 513.2), "
               f"{ndrop} dropped at water edges, {nos} already OSM cliffs")
        print("  " + msg)
        log.append(msg)

    # OSM walls, minus the pieces now drawn as retaining walls
    ov = unary_union(override) if override else None
    for l, code in os_walls:
        for part in lines(l.difference(ov) if ov is not None else l):
            if part.length >= 1.0:
                for p2 in clear(part, code):
                    om.line(P_OSM, code, p2)
    if not terrain:
        for l, hgt in osm_retaining:
            wc = "515" if (hgt or 0) >= cfg["retaining_walls"]["impassable_height"] else "513.2"
            for l2 in clear(l, wc):
                om.line(P_OSM, wc, l2)
    if pc is not None:
        msg = f"{pc.moved} wall / fence lines moved clear of paths (gap {pcfg.get('gap_mm', 0.15)} mm)"
        print("  " + msg)
        log.append(msg)

    # ------------------------------------------------ templates
    tmpl = []
    if terrain:
        print("Templates ...")
        i0, i1 = int((E0 - gx0) / res), int((E1 - gx0) / res)
        j0, j1 = int((N0 - gy0) / res), int((N1 - gy0) / res)
        hs = rasters.hillshade(ndimage.gaussian_filter(dtm, 0.6), res)[j0:j1, i0:i1][::-1]
        save_png(str(out_dir / f"{name}_hillshade.png"), (hs * 255).astype(np.uint8), E0, N1, res)
        sl = np.clip(rasters.slope_deg(ndimage.gaussian_filter(dtm, 0.7), res)[j0:j1, i0:i1][::-1] / 60 * 255, 0, 255).astype(np.uint8)
        save_png(str(out_dir / f"{name}_slope.png"), 255 - sl, E0, N1, res)
        tmpl = [f"{name}_hillshade.png", f"{name}_slope.png"]
        if have_lidar:
            chm = np.clip(st["chm"][j0:j1, i0:i1][::-1] / 25 * 255, 0, 255).astype(np.uint8)
            save_png(str(out_dir / f"{name}_vegheight.png"),
                     np.dstack([255 - chm // 2, 255 - chm // 3, 255 - chm]).astype(np.uint8), E0, N1, res)
            und = np.clip(under[j0:j1, i0:i1][::-1] / 0.6 * 255, 0, 255).astype(np.uint8)
            save_png(str(out_dir / f"{name}_undergrowth.png"),
                     np.dstack([255 - und, 255 - und // 3, 255 - und]).astype(np.uint8), E0, N1, res)
            tmpl += [f"{name}_vegheight.png", f"{name}_undergrowth.png"]

    src = "OpenStreetMap data (c) OpenStreetMap contributors, ODbL" + \
          ("; terrain from LiDAR" if have_lidar else "; terrain from DTM" if have_dtm else "")
    if aerial_file:
        tmpl.append(aerial_file)
        src += "; aerial photo template from Esri World Imagery Wayback (template use only)"
    out = out_dir / f"{name}.omap"
    om.save(out, templates=tmpl, declination=cfg["declination"], crs=crs,
            notes=f"Sprint base map generated automatically. {src}. Field check required.")
    print(f"Saved {out}")
    try:
        subprocess.run([sys.executable, str(HERE / "preview.py"), str(out), str(out_dir / f"{name}_preview.png"), "110"],
                       check=True)
        print(f"Preview: {out_dir / (name + '_preview.png')}")
    except Exception as ex:
        print(f"  (no preview: {ex})")
    log.append(f"Took {(datetime.datetime.now() - t_start).seconds // 60} min {(datetime.datetime.now() - t_start).seconds % 60} s")
    log.append(src)
    (out_dir / "build_report.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python build_osm.py ..\\areas\\my_area.yaml")
    main(sys.argv[1])

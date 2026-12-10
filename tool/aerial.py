"""Aerial photo template from Esri World Imagery Wayback (https://livingatlas.arcgis.com/wayback/).

Wayback keeps every published version ("release") of Esri's World Imagery since 2014. Each release can
contain photos taken at different times of year, so you can choose a leaf-off (winter / early spring)
capture, which shows paths, walls and ground detail in woodland much better than a summer one.

What it does:
  1. reads the list of Wayback releases
  2. asks each release's metadata service when the photo at the centre of your map was taken
     (capture date, resolution, provider) and lists the distinct captures, marking leaf-off ones (Nov-Apr)
  3. you pick one (or it picks the newest leaf-off capture)
  4. downloads the tiles for the map area, reprojects them to the map's grid (British National Grid)
     and saves <name>_aerial_<capture date>.jpg + .jgw world file, ready to use as an OOM template

Settings in the area's .yaml file (all optional):
  aerial: ask            # (default) show the list and ask; press Enter for the suggested capture
  aerial: auto           # take the newest leaf-off capture without asking
  aerial: 2023-03-14     # the capture taken on this date
  aerial: 12457          # a Wayback release number (shown in the list)
  aerial: off            # no aerial photo
or, with more control:
  aerial:
    choose: ask          # any of the values above
    zoom: 19             # tile zoom level (19 = about 0.18 m pixels in northern England)
    resolution: 0.25     # pixel size of the saved image in metres
    margin: 20           # extra metres around the map

Stand-alone (without building a map):
  python aerial.py ..\\areas\\my_area.yaml --list           just list the captures
  python aerial.py ..\\areas\\my_area.yaml [--date 2023-03-14 | --release 12457]

IMPORTANT - terms of use: the imagery is Esri's (sources: Esri, Maxar, Earthstar Geographics and the GIS
User Community). Use the saved photo only as your own drawing template for a small area. Don't publish,
print or share the photo itself.
"""
import concurrent.futures as cf
import datetime
import io
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer

CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
UA = {"User-Agent": "SprintMap-OSM/1.0 (orienteering base map tool)"}
LEAF_OFF = {11, 12, 1, 2, 3, 4}
ORIGIN = math.pi * 6378137.0          # half the width of the Web Mercator world, metres
ATTRIBUTION = "Esri World Imagery Wayback - sources: Esri, Maxar, Earthstar Geographics and the GIS User Community"
DEFAULTS = {"choose": "ask", "zoom": 19, "resolution": 0.25, "margin": 20, "max_tiles": 4000, "threads": 16}
OFF = {"off", "false", "no", "none", "0"}


# ----------------------------------------------------------------------------- web
def _get(url, timeout=30, tries=3):
    last = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as ex:
            if ex.code in (400, 404):
                raise
            last = ex
        except Exception as ex:          # timeouts, dropped connections
            last = ex
        time.sleep(1 + 2 * k)
    raise last


def releases():
    """All Wayback releases, newest first: dicts with id, published, tile_url, meta_url."""
    js = json.loads(_get(CONFIG_URL))
    out = []
    for rid, v in js.items():
        m = re.search(r"(\d{4}-\d{2}-\d{2})", v.get("itemTitle", ""))
        out.append({"id": int(rid), "published": m.group(1) if m else "", "tile_url": v["itemURL"],
                    "meta_url": v.get("metadataLayerUrl")})
    out.sort(key=lambda r: (r["published"], r["id"]), reverse=True)
    return out


# ----------------------------------------------------------------------------- capture metadata
def _date(v):
    if v is None:
        return None
    try:
        if isinstance(v, (int, float)):
            if v > 1e11:                                          # epoch milliseconds
                return datetime.datetime.fromtimestamp(v / 1000, datetime.timezone.utc).date()
            if 19000000 < v < 21000000:                           # 20230314
                return datetime.date(int(v) // 10000, int(v) // 100 % 100, int(v) % 100)
        s = str(v).strip()
        for fmt in ("%Y-%m-%d", "%Y%m%d", "%m/%d/%Y", "%d/%m/%Y"):
            try:
                return datetime.datetime.strptime(s[:10], fmt).date()
            except ValueError:
                pass
    except (ValueError, OverflowError, OSError):
        pass
    return None


def capture_at(rel, lon, lat, zoom):
    """Capture date / resolution / provider of a release at one point, or None."""
    if not rel.get("meta_url"):
        return None
    first = min(max(23 - zoom, 0), 13)
    for layer in dict.fromkeys([first, first + 1, first - 1, first + 2]):
        if layer < 0:
            continue
        q = urllib.parse.urlencode({
            "geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects", "outFields": "*", "returnGeometry": "false", "f": "json"})
        try:
            js = json.loads(_get(f"{rel['meta_url'].rstrip('/')}/{layer}/query?{q}", timeout=20, tries=2))
        except Exception:
            continue
        feats = js.get("features") or []
        if not feats:
            continue
        a = {k.upper(): v for k, v in feats[0].get("attributes", {}).items()}
        d = _date(a.get("SRC_DATE2")) or _date(a.get("SRC_DATE"))
        if d is None:
            continue
        res = a.get("SRC_RES")
        try:
            res = float(res)
        except (TypeError, ValueError):
            res = None
        prov = a.get("NICE_DESC") or a.get("SRC_DESC") or a.get("NICE_NAME") or ""
        return {"date": d.isoformat(), "res": res, "provider": str(prov).strip()}
    return None


def captures(lon, lat, zoom, cache_file=None, threads=16):
    """Distinct captures at a point, newest first. Each: date, res, provider, release, published, leaf_off."""
    rels = releases()
    cache = {}
    key = f"{lon:.4f},{lat:.4f},z{zoom}"
    if cache_file and Path(cache_file).exists():
        try:
            cache = json.loads(Path(cache_file).read_text(encoding="utf-8"))
        except ValueError:
            cache = {}
    known = cache.setdefault(key, {})
    todo = [r for r in rels if str(r["id"]) not in known]
    if todo:
        print(f"  checking capture dates in {len(todo)} Wayback release{'s' * (len(todo) > 1)} ...")
        with cf.ThreadPoolExecutor(threads) as ex:
            for k, (r, info) in enumerate(zip(todo, ex.map(lambda r: capture_at(r, lon, lat, zoom), todo)), 1):
                known[str(r["id"])] = info
                if k % 20 == 0 or k == len(todo):
                    print(f"    {k}/{len(todo)}", end="\r" if k < len(todo) else "\n", flush=True)
        if cache_file:
            Path(cache_file).write_text(json.dumps(cache), encoding="utf-8")
    seen, out = set(), []
    for r in rels:                                    # newest release first -> keep newest release per capture
        info = known.get(str(r["id"]))
        if not info:
            continue
        k = (info["date"], info["provider"], info["res"])
        if k in seen:
            continue
        seen.add(k)
        out.append(dict(info, release=r["id"], published=r["published"], tile_url=r["tile_url"],
                        meta_url=r["meta_url"], leaf_off=int(info["date"][5:7]) in LEAF_OFF))
    out.sort(key=lambda c: (c["date"], c["published"]), reverse=True)
    return out


def suggested(caps):
    leaf = [c for c in caps if c["leaf_off"]]
    return (leaf or caps)[0] if caps else None


def show(caps, best=None):
    print("\n   #  Captured     Season     Pixel   Provider                    Release (published)")
    for i, c in enumerate(caps, 1):
        res = f"{c['res']:.2f} m" if c["res"] else "   ?  "
        mark = "  <- suggested" if c is best else ""
        print(f"  {i:2d}  {c['date']}   {'leaf-off' if c['leaf_off'] else 'leaf-on ':9s}  {res}  "
              f"{c['provider'][:26]:26s}  {c['release']} ({c['published']}){mark}")
    print()


def choose(caps, mode):
    """mode: ask | auto | YYYY-MM-DD | release number."""
    if not caps:
        raise RuntimeError("Wayback has no capture information for this area")
    best = suggested(caps)
    m = str(mode).strip().lower()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", m):
        hit = [c for c in caps if c["date"] == m]
        if not hit:
            show(caps)
            raise RuntimeError(f"No capture taken on {m} - pick a date from the list above")
        return hit[0]
    if m.isdigit():
        hit = [c for c in caps if c["release"] == int(m)]
        if hit:
            return hit[0]
        raise RuntimeError(f"Release {m} is not one of the captures listed for this area")
    show(caps, best)
    if m == "ask" and sys.stdin and sys.stdin.isatty():
        while True:
            a = input(f"Pick an aerial photo by number (Enter = {caps.index(best) + 1}, 0 = none): ").strip()
            if not a:
                return best
            if a == "0":
                return None
            if a.isdigit() and 1 <= int(a) <= len(caps):
                return caps[int(a) - 1]
            print("  type a number from the list")
    print(f"  using the capture from {best['date']}")
    return best


# ----------------------------------------------------------------------------- tiles
def _tile_ranges(x0, y0, x1, y1, z):
    px = 2 * ORIGIN / (256 * 2 ** z)
    tx0, tx1 = int((x0 + ORIGIN) // (256 * px)), int((x1 + ORIGIN) // (256 * px))
    ty0, ty1 = int((ORIGIN - y1) // (256 * px)), int((ORIGIN - y0) // (256 * px))
    return tx0, ty0, tx1, ty1, px


def _fetch_tile(url):
    try:
        raw = _get(url, timeout=30, tries=3)
    except urllib.error.HTTPError:
        return None
    except Exception:
        return None
    try:
        im = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    except Exception:
        return None
    if im.shape[:2] != (256, 256) or im.std() < 1.0:        # blank / "no data" tile
        return None
    return im


def mosaic(tile_url, bounds_3857, z, threads=8, fetch=None):
    """Download and stitch tiles. Returns (rgb array, Affine transform in EPSG:3857, share of tiles missing)."""
    from rasterio.transform import Affine
    fetch = fetch or _fetch_tile
    tx0, ty0, tx1, ty1, px = _tile_ranges(*bounds_3857, z)
    nx, ny = tx1 - tx0 + 1, ty1 - ty0 + 1
    img = np.zeros((ny * 256, nx * 256, 3), np.uint8)
    jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    sep = "&" if "?" in tile_url else "?"

    def url(tx, ty):
        u = tile_url.replace("{level}", str(z)).replace("{row}", str(ty)).replace("{col}", str(tx))
        return u + f"{sep}blankTile=false"

    missing, done = 0, 0
    with cf.ThreadPoolExecutor(threads) as ex:
        for (tx, ty), im in zip(jobs, ex.map(lambda j: fetch(url(*j)), jobs)):
            done += 1
            if im is None:
                missing += 1
            else:
                img[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = im
            if done % 200 == 0 or done == len(jobs):
                print(f"    {done}/{len(jobs)} tiles", end="\r" if done < len(jobs) else "\n", flush=True)
    tf = Affine(px, 0, -ORIGIN + tx0 * 256 * px, 0, -px, ORIGIN - ty0 * 256 * px)
    return img, tf, missing / len(jobs)


def _corners_3857(crs, E0, N0, E1, N1):
    to = Transformer.from_crs(crs, 3857, always_xy=True)
    es = list(np.linspace(E0, E1, 11)) * 2 + [E0] * 11 + [E1] * 11
    ns = [N0] * 11 + [N1] * 11 + list(np.linspace(N0, N1, 11)) * 2
    xs, ys = to.transform(es, ns)
    return min(xs), min(ys), max(xs), max(ys)


def save_photo(cap, crs, extent, out_dir, name, acfg, fetch=None):
    """Download the chosen capture for the extent and save <name>_aerial_<date>.jpg + .jgw in out_dir."""
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject
    E0, N0, E1, N1 = extent
    m, res = float(acfg["margin"]), float(acfg["resolution"])
    E0, N0, E1, N1 = E0 - m, N0 - m, E1 + m, N1 + m
    b = _corners_3857(crs, E0, N0, E1, N1)
    z = int(acfg["zoom"])
    while z > 12:
        tx0, ty0, tx1, ty1, _ = _tile_ranges(*b, z)
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= acfg["max_tiles"]:
            break
        z -= 1
    for zz in (z, z - 1):
        n = (lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1))(_tile_ranges(*b, zz))
        print(f"  downloading {n} tiles at zoom {zz} ...")
        img, src_tf, miss = mosaic(cap["tile_url"], b, zz, int(acfg["threads"]), fetch)
        if miss < 0.5:
            break
        print(f"  {miss:.0%} of the tiles are missing at zoom {zz} - trying one level less detailed")
    if miss >= 0.99:
        raise RuntimeError("no imagery tiles could be downloaded")
    W, H = int(round((E1 - E0) / res)), int(round((N1 - N0) / res))
    dst_tf = Affine(res, 0, E0, 0, -res, N1)
    out = np.zeros((3, H, W), np.uint8)
    for k in range(3):
        reproject(img[:, :, k], out[k], src_transform=src_tf, src_crs="EPSG:3857", dst_transform=dst_tf,
                  dst_crs=f"EPSG:{crs}", resampling=Resampling.bilinear, src_nodata=None)
    fn = f"{name}_aerial_{cap['date']}.jpg"
    Image.fromarray(np.moveaxis(out, 0, -1)).save(Path(out_dir) / fn, quality=88, optimize=True)
    with open(Path(out_dir) / fn.replace(".jpg", ".jgw"), "w") as f:
        f.write(f"{res}\n0\n0\n{-res}\n{E0 + res / 2}\n{N1 - res / 2}\n")
    note = (f"Aerial photo {fn}\nCaptured {cap['date']} ({'leaf-off' if cap['leaf_off'] else 'leaf-on'}), "
            f"{cap['provider']}, source resolution {cap['res'] or '?'} m\n"
            f"Wayback release {cap['release']} published {cap['published']}\n"
            f"Imagery: {ATTRIBUTION}\n"
            "For use as your own drawing template only - do not publish, print or share the photo.\n")
    (Path(out_dir) / fn.replace(".jpg", "_source.txt")).write_text(note, encoding="utf-8")
    if miss > 0:
        print(f"  note: {miss:.0%} of tiles had no imagery (left black)")
    return fn


def corner_check(cap, crs, extent, zoom):
    """Warn if parts of the map come from a different capture than the centre."""
    E0, N0, E1, N1 = extent
    to_ll = Transformer.from_crs(crs, 4326, always_xy=True)
    other = set()
    for e, n in ((E0, N0), (E0, N1), (E1, N0), (E1, N1)):
        lon, lat = to_ll.transform(e, n)
        info = capture_at({"meta_url": cap["meta_url"]}, lon, lat, zoom)
        if info and info["date"] != cap["date"]:
            other.add(info["date"])
    return sorted(other)


# ----------------------------------------------------------------------------- entry points
def settings(value):
    acfg = dict(DEFAULTS)
    if isinstance(value, dict):
        acfg.update(value)
    elif value is not None:
        acfg["choose"] = value
    c = acfg["choose"]
    acfg["choose"] = c.isoformat() if isinstance(c, (datetime.date, datetime.datetime)) else str(c)
    if isinstance(c, bool):
        acfg["choose"] = "ask" if c else "off"
    return acfg


def make(cfg, name, crs, extent, out_dir, value=None):
    """Called by build_osm.py. Returns (image file name or None, log lines)."""
    acfg = settings(value if value is not None else cfg.get("aerial", "ask"))
    if acfg["choose"].lower() in OFF:
        return None, []
    print("Aerial photo (Esri World Imagery Wayback) ...")
    E0, N0, E1, N1 = extent
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform((E0 + E1) / 2, (N0 + N1) / 2)
    cache = Path(cfg.get("output_dir", out_dir)) / "aerial_cache.json"
    caps = captures(lon, lat, int(acfg["zoom"]), cache, int(acfg["threads"]))
    cap = choose(caps, acfg["choose"])
    if cap is None:
        return None, ["Aerial photo: none chosen"]
    print(f"  capture {cap['date']} ({'leaf-off' if cap['leaf_off'] else 'leaf-on'}), {cap['provider']}, "
          f"release {cap['release']}")
    others = corner_check(cap, crs, extent, int(acfg["zoom"]))
    if others:
        print(f"  note: parts of the map come from other captures in this release: {', '.join(others)}")
    fn = save_photo(cap, crs, extent, out_dir, name, acfg)
    print(f"  saved {fn}")
    return fn, [f"Aerial photo: {fn} - captured {cap['date']}, {cap['provider']}, Wayback release "
                f"{cap['release']} ({cap['published']}). {ATTRIBUTION}. Template use only."]


def _main(argv):
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_osm import load_cfg, map_area
    ap = argparse.ArgumentParser(description="Aerial photo template from Esri World Imagery Wayback")
    ap.add_argument("area", help="area .yaml file")
    ap.add_argument("--list", action="store_true", help="only list the captures for the area")
    ap.add_argument("--date", help="capture date YYYY-MM-DD")
    ap.add_argument("--release", help="Wayback release number")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.area)
    crs, ext = map_area(cfg)
    acfg = settings(cfg.get("aerial"))
    if a.list:
        lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform((ext[0] + ext[2]) / 2, (ext[1] + ext[3]) / 2)
        caps = captures(lon, lat, int(acfg["zoom"]), Path(cfg["output_dir"]) / "aerial_cache.json")
        show(caps, suggested(caps))
        return
    acfg["choose"] = a.date or a.release or (acfg["choose"] if acfg["choose"].lower() not in OFF else "ask")
    out_dir = Path(cfg["output_dir"]) / f"{cfg['name']}_aerial_{datetime.datetime.now():%Y-%m-%d_%H%M}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fn, _ = make(cfg, cfg["name"], crs, ext, out_dir, acfg)
    if fn:
        print(f"Open {out_dir / fn} in OOM with Templates > Open template (it is georeferenced by the .jgw file).")


if __name__ == "__main__":
    _main(sys.argv[1:])

"""OpenStreetMap data for the sprint map builder.

download()  fetches the map area from the Overpass API (JSON with way/relation geometry)
load()      reads that JSON, or an .osm XML file exported from openstreetmap.org / JOSM
features()  turns the elements into a list of Feature(kind, tags, geom) in the map's grid (metres):
            kind is "point", "line" or "area" (closed ways with area tags, and multipolygon relations).

OSM data (c) OpenStreetMap contributors, available under the Open Database Licence (ODbL).
"""
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import namedtuple

from pyproj import Transformer
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import linemerge, polygonize, unary_union

Feature = namedtuple("Feature", "kind tags geom")

SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]


def download(bbox_ll, out_path, servers=None, timeout=180):
    """bbox_ll = (west, south, east, north) in degrees. Saves the Overpass JSON to out_path."""
    w, s, e, n = bbox_ll
    bb = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
    q = (f"[out:json][timeout:{timeout}];"
         f"(way({bb});relation[\"type\"=\"multipolygon\"]({bb});node({bb})(if:count_tags()>0););"
         "out geom;")
    data = urllib.parse.urlencode({"data": q}).encode()
    last = None
    for url in servers or SERVERS:
        for attempt in range(2):
            try:
                print(f"  asking {url.split('/')[2]} ...")
                req = urllib.request.Request(url, data=data, headers={
                    "User-Agent": "SprintMap-OSM/1.0 (orienteering base map tool)"})
                with urllib.request.urlopen(req, timeout=timeout + 30) as r:
                    raw = r.read()
                js = json.loads(raw)
                if "elements" not in js:
                    raise ValueError("no elements in reply")
                with open(out_path, "wb") as f:
                    f.write(raw)
                return out_path
            except Exception as ex:  # busy server (429/504), no internet ...
                last = ex
                print(f"    failed: {ex}")
                time.sleep(5)
    raise RuntimeError(f"Could not download OpenStreetMap data ({last})")


# ----------------------------------------------------------------------------- reading
def _from_json(path):
    js = json.load(open(path, encoding="utf-8"))
    out = []
    for el in js.get("elements", []):
        t = el.get("type")
        if t == "node":
            out.append({"type": "node", "tags": el.get("tags", {}), "coords": [(el["lon"], el["lat"])]})
        elif t == "way" and el.get("geometry"):
            out.append({"type": "way", "tags": el.get("tags", {}),
                        "coords": [(p["lon"], p["lat"]) for p in el["geometry"] if p],
                        "closed": el.get("nodes", [0])[0] == el.get("nodes", [1])[-1]})
        elif t == "relation":
            mem = []
            for m in el.get("members", []):
                if m.get("type") == "way" and m.get("geometry"):
                    mem.append((m.get("role", ""), [(p["lon"], p["lat"]) for p in m["geometry"] if p]))
            out.append({"type": "relation", "tags": el.get("tags", {}), "members": mem})
    return out


def _from_xml(path):
    root = ET.parse(path).getroot()
    nodes, ways, out = {}, {}, []
    tags = lambda e: {t.get("k"): t.get("v") for t in e.findall("tag")}
    for nd in root.iter("node"):
        nodes[nd.get("id")] = (float(nd.get("lon")), float(nd.get("lat")))
        tg = tags(nd)
        if tg:
            out.append({"type": "node", "tags": tg, "coords": [nodes[nd.get("id")]]})
    for w in root.iter("way"):
        refs = [r.get("ref") for r in w.findall("nd")]
        c = [nodes[r] for r in refs if r in nodes]
        ways[w.get("id")] = c
        if len(c) >= 2:
            out.append({"type": "way", "tags": tags(w), "coords": c, "closed": len(refs) > 2 and refs[0] == refs[-1]})
    for r in root.iter("relation"):
        mem = [(m.get("role", ""), ways[m.get("ref")]) for m in r.findall("member")
               if m.get("type") == "way" and m.get("ref") in ways]
        out.append({"type": "relation", "tags": tags(r), "members": mem})
    return out


def load(path):
    with open(path, "rb") as f:
        start = f.read(200).lstrip()
    return _from_json(path) if start[:1] == b"{" else _from_xml(path)


# ----------------------------------------------------------------------------- geometry
AREA_KEYS = {"building", "landuse", "leisure", "amenity", "area:highway", "place", "water", "power",
             "man_made", "natural", "military", "tourism", "historic", "shop", "parking", "garden:type"}
LINEAR_NATURAL = {"coastline", "cliff", "tree_row", "ridge", "arete", "valley", "earth_bank", "gully"}
LINEAR_MAN_MADE = {"embankment", "cutting", "pier", "breakwater", "groyne", "dyke", "pipeline", "cable"}


def is_area(tags):
    if tags.get("area") == "no":
        return False
    if tags.get("area") == "yes":
        return True
    if tags.get("natural") in LINEAR_NATURAL or tags.get("man_made") in LINEAR_MAN_MADE:
        return False
    if "barrier" in tags and tags["barrier"] not in ("hedge",):
        return False
    if tags.get("barrier") == "hedge":
        return False                      # a closed hedge way is a hedge line round a field
    if "highway" in tags or "railway" in tags and tags.get("railway") != "platform":
        return False
    if tags.get("waterway") in ("riverbank", "dock", "boatyard"):
        return True
    return any(k in tags for k in AREA_KEYS) or tags.get("railway") == "platform"


def _multipolygon(members, to_xy):
    def rings(role_ok):
        ls = [LineString([to_xy(*p) for p in c]) for r, c in members if role_ok(r) and len(c) >= 2]
        if not ls:
            return None
        merged = unary_union(ls)
        ps = list(polygonize(merged))
        return unary_union(ps) if ps else None
    outer = rings(lambda r: r in ("outer", ""))
    if outer is None or outer.is_empty:
        return None
    inner = rings(lambda r: r == "inner")
    g = outer.difference(inner) if inner is not None and not inner.is_empty else outer
    return g.buffer(0) if not g.is_valid else g


def features(elements, crs):
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    to_xy = lambda lon, lat: tr.transform(lon, lat)
    out = []
    for el in elements:
        tags = el["tags"]
        if el["type"] == "node":
            x, y = to_xy(*el["coords"][0])
            out.append(Feature("point", tags, Point(x, y)))
        elif el["type"] == "way":
            c = [to_xy(*p) for p in el["coords"]]
            if len(c) < 2:
                continue
            if el.get("closed") and len(c) >= 4 and is_area(tags):
                p = Polygon(c)
                p = p if p.is_valid else p.buffer(0)
                if not p.is_empty:
                    out.append(Feature("area", tags, p))
            else:
                out.append(Feature("line", tags, LineString(c)))
        elif el["type"] == "relation" and tags.get("type") == "multipolygon":
            g = _multipolygon(el["members"], to_xy)
            if g is not None and not g.is_empty:
                out.append(Feature("area", tags, g))
    return out

"""Quick check of the Esri Wayback date (metadata) service. Writes output\\aerial_check.txt"""
import json, time, urllib.parse, urllib.request, sys
from pathlib import Path
out = []
def log(s):
    print(s); out.append(s)
def get(url, t=15):
    t0 = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "SprintMap-OSM/1.0"}), timeout=t) as r:
            b = r.read()
        return f"OK {time.time()-t0:.1f}s", b
    except Exception as ex:
        return f"FAIL {time.time()-t0:.1f}s {type(ex).__name__}: {ex}", b""
st, b = get("https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json")
log(f"config: {st} {len(b)} bytes")
js = json.loads(b)
items = sorted(js.items(), key=lambda kv: kv[1].get("itemTitle", ""), reverse=True)
for rid, v in items[:1] + items[-1:]:
    log(f"\nrelease {rid}: {json.dumps(v)}")
lon, lat = -1.8724, 53.6958     # North Dean Woods
rid, v = items[0]
mu = v.get("metadataLayerUrl")
st, b = get(mu + "?f=json")
log(f"\nservice info {mu}: {st}\n{b[:1500].decode('utf-8','replace')}")
for layer in range(0, 15):
    q = urllib.parse.urlencode({"geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects", "outFields": "*", "returnGeometry": "false", "f": "json"})
    st, b = get(f"{mu}/{layer}/query?{q}")
    log(f"layer {layer}: {st} {b[:400].decode('utf-8','replace')}")
tu = v["itemURL"].replace("{level}", "17").replace("{row}", "42271").replace("{col}", "64855")
st, b = get(tu + "?blankTile=false")
log(f"\ntile test: {st} {len(b)} bytes")
Path(__file__).resolve().parent.parent.joinpath("output", "aerial_check.txt").write_text("\n".join(out), encoding="utf-8")
print("\nSaved output\\aerial_check.txt - tell Claude it has finished.")

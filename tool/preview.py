"""Rough preview of an .omap (ISOM / ISSprOM colours) to PNG for checking. Point symbols are not drawn.

Usage:  python preview.py map.omap preview.png [dpi]"""
import re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

src, out = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()
codes = {m.group(1): m.group(2) for m in re.finditer(r'<symbol type="\d+" id="(\d+)" code="([^"]+)"', s)}
STY = {  # code: (kind, colour, width, z)
    "401": ("a", "#FFBA36", 0, 1), "402": ("a", "#FFD98A", 0, 1), "403": ("a", "#FFE8A8", 0, 1),
    "406": ("a", "#C4F0B0", 0, 2), "408": ("a", "#8CD97A", 0, 3), "410": ("a", "#3DB83D", 0, 4),
    "520": ("a", "#B5B568", 0, 2), "501.1": ("a", "#E8D5B5", 0, 5), "308": ("a", "#A8D8F0", 0, 5),
    "301": ("a", "#4FB8F0", 0, 6), "521": ("a", "#555555", 0, 7),
    "101": ("l", "#C0702A", 0.35, 8), "102": ("l", "#C0702A", 0.7, 8),
    "305": ("l", "#2090E0", 0.5, 9), "103": ("l", "#C0702A", 0.45, 8, (0, (6, 1.5))), "513": ("l", "#000000", 0.35, 10), "516": ("l", "#000000", 0.25, 10),
    "502": ("l", "#C0702A", 2.2, 11), "503": ("l", "#000000", 1.0, 11), "504": ("l", "#000000", 0.7, 11),
    "505": ("l", "#000000", 0.6, 11), "506": ("l", "#000000", 0.4, 11),
    "201": ("l", "#000000", 1.6, 12), "202": ("l", "#000000", 0.8, 12),
    # ISSprOM 2019-2 extras
    "501.5": ("a", "#E8D5B5", 0, 5), "501.11": ("a", "#D9B88F", 0, 5), "501.1": ("l", "#000000", 0.3, 10),
    "501.6": ("l", "#D9B88F", 1.0, 10), "505.2": ("l", "#000000", 0.6, 11, (0, (4, 1))),
    "513.1": ("l", "#000000", 0.4, 10), "513.2": ("l", "#000000", 0.5, 10), "302": ("a", "#8FD0F5", 0, 6), "208": ("a", "#D8D8D8", 0, 6), "208.5": ("a", "#BBBBBB", 0, 6), "210": ("a", "#E5E5E5", 0, 6), "214": ("a", "#C8C8C8", 0, 6), "509.1": ("l", "#000000", 1.4, 11), "515": ("l", "#000000", 1.0, 10), "202.1": ("l", "#000000", 0.8, 12),
    # used by the OpenStreetMap builder
    "412": ("a", "#F2D080", 0, 1), "413": ("a", "#F5C060", 0, 1), "522": ("a", "#AAAAAA", 0, 6),
    "306": ("l", "#2090E0", 0.35, 9, (0, (3, 2))), "410.1": ("l", "#3DB83D", 1.2, 10),
    "516": ("l", "#000000", 0.25, 10), "518": ("l", "#000000", 0.7, 10), "510": ("l", "#000000", 0.3, 11),
    "511": ("l", "#000000", 0.6, 11), "501.7": ("l", "#D9B88F", 1.4, 10), "507": ("l", "#000000", 0.4, 11, (0, (2, 2))),
    "532.6": ("l", "#000000", 1.0, 11, (0, (0.6, 0.6))), "509.2": ("l", "#000000", 0.8, 11),
}
fig, ax = plt.subplots(figsize=(18, 13))
for m in re.finditer(r'<object type="1" symbol="(\d+)"><coords count="\d+">(.*?)</coords>', s):
    code = codes.get(m.group(1), "")
    st = STY.get(code)
    if not st:
        continue
    verts, cmds, start = [], [], True
    for tok in m.group(2).split(";"):
        t = tok.split()
        if len(t) < 2:
            continue
        x, y = int(t[0]), -int(t[1])
        verts.append((x, y)); cmds.append(MPath.MOVETO if start else MPath.LINETO); start = False
        if len(t) > 2 and int(t[2]) & 16:
            start = True
    if len(verts) < 2:
        continue
    p = MPath(verts, cmds)
    if st[0] == "a":
        ax.add_patch(PathPatch(p, fc=st[1], ec="none", zorder=st[3]))
    else:
        ax.add_patch(PathPatch(p, fc="none", ec=st[1], lw=st[2], zorder=st[3], ls=st[4] if len(st) > 4 else "-"))
ax.autoscale(); ax.set_aspect("equal"); ax.axis("off")
plt.savefig(out, dpi=int(sys.argv[3]) if len(sys.argv) > 3 else 80, bbox_inches="tight", facecolor="white")

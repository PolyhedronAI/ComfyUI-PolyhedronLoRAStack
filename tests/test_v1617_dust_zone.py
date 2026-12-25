"""v1617: no dust counted in the film's edge zone. Just inside the perforation a clip can carry bright edge stripes;
against the smoothed background the dark gaps in them read as dark specks (clip A: 62 a frame, 87 % of them in the
40 columns next to the picture edge) -- and FX Film then spread that many dark specks over the whole picture.

  Z1  a clip with a standing bright stripe at one side: the dust zone leaves the stripe out, the rest stays
  Z2  that clip reports no more dark specks than the same clip without the stripe (its shadow is no dust)
  Z3  a clip without such a stripe: the zone is the whole picture, dust_share 1
  Z4  the light dust of the picture is still counted, stated for the picture width (within 30 % of the plain clip)
  M1  the zone taken out of the count -> Z2 red
"""
import importlib, os, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def load(name, patch=None):
    pkg = types.ModuleType(name)
    pkg.__path__ = [NODES]
    sys.modules[name] = pkg
    if patch:
        src = open(os.path.join(NODES, "ph_film_profile.py"), encoding="utf-8").read()
        for old, new in patch:
            assert old in src, old
            src = src.replace(old, new, 1)
        mod = types.ModuleType(name + ".ph_film_profile")
        mod.__package__ = name
        mod.__file__ = os.path.join(NODES, "ph_film_profile.py")
        sys.modules[name + ".ph_film_profile"] = mod
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)
        return mod
    return importlib.import_module(name + ".ph_film_profile")


FP = load("plsv1617")
_src = open(os.path.join(HERE, "test_v1606_defect_profile.py"), encoding="utf-8").read().split('FP = load("plsv1606")')[0]
_ns = {"__file__": os.path.join(HERE, "test_v1606_defect_profile.py")}
exec(compile(_src, "v1606_clip", "exec"), _ns)
plain = _ns["clip"]()
N, H, W = plain.shape[:3]
X0, X1 = 8, 34                                          # the stripe


def striped():
    """a standing bright stripe just inside the picture, its brightness swelling along the film (no hard edges, so
    it is not taken for perforation) -- the smoothed background carries it sideways and the picture beside it
    reads as dark marks."""
    out = plain.copy()
    yy = np.arange(H, dtype=np.float32)[:, None]
    for t in range(N):
        f = out[t, :, :, 0].astype(np.float32) / 255
        f[:, X0:X1] = np.maximum(f[:, X0:X1], 0.55 + 0.3 * np.sin(yy / 25.0))
        out[t] = (np.repeat(f[..., None], 3, -1) * 255 + 0.5).astype(np.uint8)
    return out


S = striped()
lum = lambda c: [x[:, :, 0].astype(np.float32) / 255 for x in c]
hs = max(4.0, 12.0 * W / 960.0)

print("Z1 the zone leaves the stripe out")
edge = FP.edge_columns(lum(S))
zone = FP.dust_columns(lum(S), edge, hs)
_need(not zone[X0:X1].any(), "no stripe column in the dust zone")
_need(zone[W // 4: 3 * W // 4].all() and zone.mean() > 0.6, "the picture stays (zone %.2f of the width)" % zone.mean())

print("Z2 the stripe's shadow is no dust")
ps, _ = FP.measure(S, name="striped")
pp, _ = FP.measure(plain, name="plain")
base = pp["specks"]["dark"]["per_frame"]
_need(ps["source"]["edge_columns"] == 0, "the stripe is not taken for perforation (edge columns %d)" % ps["source"]["edge_columns"])
_need(ps["specks"]["dark"]["per_frame"] <= 1.12 * base + 0.5,
      "dark specks per frame %.2f striped / %.2f plain" % (ps["specks"]["dark"]["per_frame"], base))
_need(0.6 < ps["source"]["dust_share"] < ps["source"]["inner_share"], "dust_share %.2f stored" % ps["source"]["dust_share"])

print("Z3 a clip without a stripe keeps the whole picture")
_need(abs(pp["source"]["dust_share"] - pp["source"]["inner_share"]) < 1e-6, "dust_share %.2f = inner_share" % pp["source"]["dust_share"])

print("Z4 the picture's light dust is still counted")
a, b = ps["specks"]["light"]["per_frame"], pp["specks"]["light"]["per_frame"]
_need(b > 0 and abs(a / b - 1.0) < 0.3, "light specks per frame %.1f striped / %.1f plain" % (a, b))

print("M1 the zone out of the count -> Z2 red")
M = load("plsv1617m", [("    dust = dust_columns([l.astype(np.float32) / 255 for l in lumas], edge, haze_sigma)",
                        "    dust = inner.copy()")])
pm, _ = M.measure(S, name="striped")
_need(pm["specks"]["dark"]["per_frame"] > 1.12 * base + 0.5, "without the zone: dark specks per frame %.2f" % pm["specks"]["dark"]["per_frame"])

print("[test_v1617_dust_zone] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)

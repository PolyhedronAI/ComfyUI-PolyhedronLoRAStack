"""v1690: the hair in the gate is a dark line with a soft edge -- between v1688's painted stroke and v1689's grey band.

THE ASK (Frank, 24.12., run PH_104246, noir r41 on v1689): "the hair is too blurred for me now ... I would row back a
little." What a hair in the gate looks like on real film: a dark, squiggly line reaching in from the frame's edge,
twitching through a whole shot -- quite sharp, because it lies very close to the film. v1689 had taken it 0.25..0.4 mm
before the film (a disc of blur twice as wide as the hair); it lies against the aperture plate, about 0.1 mm off, and
the disc is narrower than the hair.

At 768 rows, over six seeds (measured across the hair where it is deepest, in the narrowest of four directions):
  L1  width at half depth: 3.5 .. 5 px in the middle of the hairs, none above 6.5   (v1688: 2 to 3, v1689: 7.6)
  L2  the edge from 10 to 90 % of the depth: 2.2 .. 3.5 px in the middle, none under 1.8   (v1688: about 1, v1689: 4)
  L3  dark: 0.88 .. 0.92 at its deepest, every hair   (v1688: 0.88 flat, v1689: 0.45 .. 0.77)
  L4  the tip does not fade away: 0.55 or more at 60..80 % of its reach, 0.6 or more (middle of the hairs) at 80..95 %
  L5  the numbers: Python = browser, and those of v1690
  M1-M4 mutations: as soft as v1689, as hard as v1688, a tip that fades away, a grey hair -- each is caught
What v1689 brought stays and is held by test_v1689 (sizes by the frame, laid last, jerks, only light taken away,
Python = node value for value).
"""
import importlib, json, os, re, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
_fails, QUIET = [], [False]
SEEDS = range(2094697661, 2094697667)
H, W = 768, 1024


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def load(name, patch=None):
    pkg = types.ModuleType(name); pkg.__path__ = [NODES]; sys.modules[name] = pkg
    if patch is None:
        return importlib.import_module(name + ".ph_fx_core")
    src = open(os.path.join(NODES, "ph_fx_core.py"), encoding="utf-8").read()
    for old, new in patch:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    m = types.ModuleType(name + ".ph_fx_core"); m.__package__ = name
    exec(compile(src, "mut_" + name, "exec"), m.__dict__)
    return m


def across(m):
    """(width at half depth, edge 10..90 %, depth) across the hair where it is deepest inside the frame: the narrowest
    of the cuts along the row, the column and the two diagonals, in pixels."""
    q = m.copy(); q[:24] = 0; q[-24:] = 0; q[:, :24] = 0; q[:, -24:] = 0
    if q.max() <= 0:
        return None
    y, x = np.unravel_index(int(q.argmax()), q.shape)
    best = None
    for dy, dx, st in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5)):
        v = np.array([m[y + k * dy, x + k * dx] if 0 <= y + k * dy < H and 0 <= x + k * dx < W else 0.0 for k in range(-14, 15)])
        xs = np.arange(len(v)) * st; f = np.interp(np.linspace(0, xs[-1], 2000), xs, v); d = xs[-1] / 1999.0
        pk = float(f.max()); L = f[:int(f.argmax()) + 1]
        got = (float((f > pk / 2).sum() * d), float((np.argmax(L >= 0.9 * pk) - np.argmax(L >= 0.1 * pk)) * d), pk)
        if best is None or got[0] < best[0]:
            best = got
    return best


def along(m):
    """(deepest, at 60..80 % of its reach into the frame, at 80..95 %)"""
    ys, xs = np.nonzero(m > 0.02)
    dep = np.minimum(np.minimum(ys, H - 1 - ys), np.minimum(xs, W - 1 - xs)).astype(float)
    if dep.max() < 30:
        return None
    v = m[ys, xs]; t = dep / dep.max()
    g = lambda a, b: float(v[(t > a) & (t < b)].max()) if ((t > a) & (t < b)).any() else 0.0
    return float(m.max()), g(0.6, 0.8), g(0.8, 0.95)


def measure(fx):
    A, B = [], []
    for s in SEEDS:
        for f in range(0, 1500, 47):
            m = fx.gate_hair_mask(H, W, 0.5, f, s)
            if m.max() > 0:
                a, b = across(m), along(m)
                if a: A.append(a)
                if b: B.append(b)
    return np.array(A), np.array(B)


def checks(fx):
    A, B = measure(fx)
    ok = _need(len(A) >= 60 and len(B) >= 60, "%d hairs measured" % len(A))
    fw, ed = A[:, 0], A[:, 1]
    ok &= _need(3.5 <= np.median(fw) <= 5.0 and fw.max() < 6.5, "L1 width at half depth %.1f px in the middle (%.1f .. %.1f)" % (np.median(fw), fw.min(), fw.max()))
    ok &= _need(2.2 <= np.median(ed) <= 3.5 and ed.min() >= 1.8, "L2 edge 10 .. 90 %% %.1f px in the middle (%.1f .. %.1f)" % (np.median(ed), ed.min(), ed.max()))
    ok &= _need(B[:, 0].min() >= 0.88 and B[:, 0].max() <= 0.92 + 1e-9, "L3 dark: %.2f .. %.2f at its deepest" % (B[:, 0].min(), B[:, 0].max()))
    ok &= _need(B[:, 1].min() >= 0.55 and np.median(B[:, 2]) >= 0.6, "L4 the tip stays: %.2f at least at 60..80 %% of its reach, %.2f in the middle at 80..95 %%" % (B[:, 1].min(), np.median(B[:, 2])))
    return ok


FX = load("plsv1690")
checks(FX)
JS = open(os.path.join(ROOT, "web", "js", "ph_fx_core.js"), encoding="utf-8").read()
want = {"HAIR_WIDTH": [0.0034, 0.0016], "HAIR_BLUR": [0.0020, 0.0018], "HAIR_LEAN": [0.6, 0.8], "HAIR_DEEPEST": 0.92, "HAIR_TIP": [0.88, 0.6]}
seg = JS[JS.index("export const HAIR_WIDTH"):JS.index("export function gateHairMask")]
js = {k: json.loads(re.search(r"\b%s = (\[[^\]]*\]|[0-9.eE+-]+)" % k, seg).group(1)) for k in want}
py = {k: (list(getattr(FX, k)) if isinstance(getattr(FX, k), tuple) else getattr(FX, k)) for k in want}
_need(js == py == want, "L5 the numbers: Python = browser = v1690's")
base = list(_fails)

MUT = [("M1 as soft as v1689", [("HAIR_WIDTH = (0.0034, 0.0016)", "HAIR_WIDTH = (0.0032, 0.0024)"), ("HAIR_BLUR = (0.0020, 0.0018)", "HAIR_BLUR = (0.0065, 0.0040)"),
                                ("HAIR_LEAN = (0.6, 0.8)", "HAIR_LEAN = (0.0, 1.4)"), ("HAIR_DEEPEST = 0.92", "HAIR_DEEPEST = 0.85")]),
       ("M2 as hard as v1688", [("            b = b0 * (1.0 + lean * u) + 1.0 ", "            b = 0.05 ")]),
       ("M3 a tip that fades away", [("HAIR_LEAN = (0.6, 0.8)", "HAIR_LEAN = (2.0, 3.0)")]),
       ("M4 a grey hair", [("HAIR_DEEPEST = 0.92", "HAIR_DEEPEST = 0.6")])]
QUIET[0] = True
for i, (what, patch) in enumerate(MUT):
    _fails.clear(); checks(load("plsv1690m%d" % i, patch))
    print(("  ok    " if _fails else "  FAIL  ") + what + " is caught (%s)" % "; ".join(x.split(":")[0].split(" ")[0] for x in _fails))
    if not _fails:
        base.append(what)
print("[test_v1690_gate_hair_line] %s" % ("FAIL (%d): %s" % (len(base), "; ".join(base)) if base else "PASS"))
sys.exit(1 if base else 0)

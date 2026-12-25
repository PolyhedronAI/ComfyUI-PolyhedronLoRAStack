"""v1626: single film defects harvested from scans and clips, each a small file of numbers.

Synthetic sources with known marks stand in for real scans and clips (those are never in the repo).

  V1  outlines: a ring (a blot with a hole) comes back with its hole, fit > 0.9; a turned one is turned
  V2  drawing scales: at twice the width a stroke covers about four times the area at the same opacity
  S1  scan: the arc is a hair, the straight ones scratches, the light blot dust, the dark one dirt, the crowd abrasion
  S2  lengths are right within 8 %; every kept mark comes back at its kind's limit or better
  S3  long scratches lying sideways: the film runs sideways -> every mark turned, the scratches stand upright
  S4  the same scan with upright scratches is not turned
  C1  clip: the slanted running lines are followed (two of them), their slant and their stay in frames measured
  C2  clip on black: no dark marks, no stretch of a running line among the scratches and hairs
  C3  a mark that a running line cuts through is left out, not kept with a straight edge
  C4  a frame whose ground is not the clip's (a flash of bare film) is not read; the lines go on over it
  D1  one file per defect, plain numbers, a source named; loads back; ids stay the same on a second harvest
  D2  a second harvest of a set replaces its own files and leaves others alone; a foreign JSON is refused
  K1  the same mark twice is kept once
  N1  Defect Bank: the kind is appended after the old five; it asks for a name and a source; the node path works
  M   mutations: turning off -> S3 red; the double check off -> K1 red; the upright rule off -> C2 red;
      the stroke test off -> S1 red; the cut test off -> C3 red; odd frames read -> C4 red; holes filled -> V1 red
"""
import json, math, os, shutil, sys, tempfile, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
_fails = []
QUIET = [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def load(name, patch=()):
    src = open(os.path.join(NODES, "ph_film_pieces.py"), encoding="utf-8").read()
    for old, new in patch:
        assert src.count(old) >= 1, old
        src = src.replace(old, new, 1)
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    mod.__file__ = os.path.join(NODES, "ph_film_pieces.py")
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod


def stroke(a, pts, v, w):
    """a soft line through pts laid on a (v > 0 lighter, v < 0 darker)."""
    H, W = a.shape
    o = np.zeros_like(a)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = max(2, int(3 * math.hypot(x1 - x0, y1 - y0)))
        for x, y in zip(np.linspace(x0, x1, n), np.linspace(y0, y1, n)):
            i, j = int(x), int(y)
            yy, xx = np.mgrid[max(0, j - 6):min(H, j + 7), max(0, i - 6):min(W, i + 7)]
            g = np.exp(-0.5 * ((xx + .5 - x) ** 2 + (yy + .5 - y) ** 2) / w ** 2)
            o[yy, xx] = np.maximum(o[yy, xx], g)
    a += v * o


def blot(a, x, y, r, v):
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    t = np.arctan2(yy - y, xx - x)
    a += v * np.clip(r * (1 + 0.2 * np.sin(3 * t)) - np.hypot(xx - x, yy - y) + .5, 0, 1)


def scan(upright=False, twice=False):
    W, H = 1500, 1000
    rng = np.random.default_rng(3)
    a = np.full((H, W), 0.5, np.float32) + rng.normal(0, 0.002, (H, W)).astype(np.float32)
    for k, (x, y, L) in enumerate(((200, 120, 420), (820, 260, 240), (330, 880, 110))):
        p = [(x, y), (x + L, y + 8 - 3 * k)]
        if upright:
            p = [(160 + 170 * k + q[1] - y, 120 + q[0] - x) for q in p]
        stroke(a, p, -0.35 + 0.05 * k, 1.6 + 0.2 * k)
    stroke(a, [(1000 + 130 * math.cos(t), 620 + 130 * math.sin(t)) for t in np.linspace(0.2, 2.6, 30)], -0.4, 1.4)
    blot(a, 600, 560, 7, 0.4)
    blot(a, 760, 700, 8, -0.42)
    if twice:
        blot(a, 1300, 100, 8, -0.42)
    for _ in range(26):
        blot(a, 1250 + rng.uniform(0, 46), 830 + rng.uniform(0, 60), rng.uniform(1.6, 2.6), -0.35)
    return np.repeat(np.clip(a, 0, 1)[..., None], 3, -1)


FLASH = 20                       # one of the frames read for single marks


def clip(n=30):
    W, H = 720, 480
    rng = np.random.default_rng(5)
    out = []
    y = np.arange(H) + .5
    for t in range(n):
        a = np.full((H, W), 0.02, np.float32) + np.abs(rng.normal(0, 0.002, (H, W))).astype(np.float32)
        xx = np.arange(W) + .5
        for x0, sl, on, w in ((200, 0.08, (4, 16), 1.2), (430, -0.04, (0, n), 2.0)):
            if on[0] <= t < on[1]:
                x = x0 + sl * y + 0.4 * math.sin(t)
                a += 0.6 * np.exp(-0.5 * ((xx[None] - x[:, None]) / w) ** 2).astype(np.float32)
        a[60:130, 560:562] += 0.5                          # a stretch of a third line
        a[200:216, 418:470] = 0.6                          # a patch the second line runs through: never whole
        stroke(a, [(300, 300), (380, 330)], 0.5, 1.2)
        blot(a, 620, 380, 5, 0.6)
        if t == FLASH:                                     # bare film with a bright bar, no line on it
            a[:] = 0.45
            a[90:120, 60:200] = 0.95
        out.append((np.repeat(np.clip(a, 0, 1)[..., None], 3, -1) * 255 + .5).astype(np.uint8))
    return out


def kinds(ps):
    return {k: [p for p in ps if p["type"] == k] for k in ("line", "scratch", "hair", "dust", "dirt", "abrasion")}


def check_outline(P):
    O = np.zeros((60, 60), np.float32)
    yy, xx = np.mgrid[0:60, 0:60]
    r = np.hypot(xx - 30, yy - 26)
    O[:] = np.clip(14 - r, 0, 1) * np.clip(r - 6, 0, 1) * 0.8
    sh = P.to_outline(O, 600, 30.5, 26.5)
    D = P.draw({"shape": sh}, 600, 30.5, 26.5, O.shape)
    return _need(P.fit_of(O, D) > 0.9 and D[26, 30] < 0.05 and D[26, 40] > 0.6,
                 "V1 a blot with a hole comes back with its hole (fit %.2f, middle %.2f)" % (P.fit_of(O, D), D[26, 30])) , sh


def check_scan(P, full=True):
    ps, sh, txt = P.harvest({"frames": [scan()], "clip": False}, "t")
    k = kinds(ps)
    _need(len(k["hair"]) == 1 and len(k["scratch"]) == 3 and len(k["dust"]) == 1 and len(k["dirt"]) == 1
          and len(k["abrasion"]) == 1, "S1 each mark gets its kind: %s" % {a: len(b) for a, b in k.items()})
    if k["scratch"]:
        got = sorted(p["length"] * 1500 for p in k["scratch"])
        want = [110.0, 240.0, 420.0]
        _need(len(got) == 3 and all(abs(g - w) < 0.08 * w for g, w in zip(got, want)), "S2 scratch lengths %s (drawn 110, 240, 420)" % [
            round(g) for g in got])
        up = [abs(np.diff(np.array([p["shape"]["path"][0], p["shape"]["path"][-1]]), axis=0))[0] for p in k["scratch"]
              if p["shape"]["form"] == "stroke"]
        _need("turned a quarter" in txt and up and all(u[1] > 10 * u[0] for u in up),
              "S3 sideways film is turned, the scratches stand upright")
    if full:
        _need(all(p["fit"] >= P.MIN_FIT[p["type"]] for p in ps), "S2 every mark comes back at its limit (worst %.2f)" % min(p["fit"] for p in ps))
        _need("turned a quarter" not in P.harvest({"frames": [scan(upright=True)], "clip": False}, "t")[2],
              "S4 a scan with upright scratches stays as it is")
    return ps


def check_clip(P, full=True):
    ps, _, txt = P.harvest({"frames": clip(), "clip": True}, "c")
    k = kinds(ps)
    if full:
        ln = sorted(k["line"], key=lambda p: p["place"])
        _need(len(ln) == 2, "C1 two running lines (%d)" % len(ln))
        if len(ln) == 2:
            s = [(p["shape"]["path"][-1][0] - p["shape"]["path"][0][0]) * 720 / 479.0 for p in ln]
            _need(abs(s[0] - 0.08) < 0.01 and abs(s[1] + 0.04) < 0.01, "C1 their slant %.3f, %.3f (drawn 0.08, -0.04)" % tuple(s))
            _need(ln[0]["time"]["frames"] == 12 and not ln[0]["time"]["at_least"] and ln[1]["time"]["frames"] == 30
                  and ln[1]["time"]["at_least"], "C1 their stay: %d frames, at least %d" % (ln[0]["time"]["frames"], ln[1]["time"]["frames"]))
        _need(len(k["scratch"]) >= 1, "C1 the oblique scratch is found")
    bad = [p for p in ps if p["type"] != "line" and (not p["light"] or P._upright(p) or p["extent"] * 720 > 60 and
                                                    p["_src"].shape[0] > 3 * p["_src"].shape[1])]
    flash = [p for p in ps if p["source"]["frame"] == FLASH]
    _need(not flash, "C4 a flash of bare film is not read (%d)" % len(flash))
    cut = [p for p in ps if p["type"] in ("dust", "abrasion", "scratch") and p["source"]["frame"] >= 0 and 380 < p["_box"][2] < 480]
    _need(not cut, "C3 a mark that a running line cuts through is left out (%d)" % len(cut))
    _need(not bad, "C2 no dark marks on black, no stretch of a line among the rest (%d)" % len(bad))
    return ps


def check_doubles(P):
    ps = P.harvest({"frames": [scan(twice=True)], "clip": False}, "t")[0]
    return _need(len(kinds(ps)["dirt"]) == 1, "K1 the same blot twice is kept once (%d)" % len(kinds(ps)["dirt"]))


P = load("plsv1626")
_, shape = check_outline(P)
t = P._turned(shape)
a0, a1 = np.array(shape["levels"][0]["rings"][0]), np.array(t["levels"][0]["rings"][0])
_need(np.allclose(a1[:, 1], a0[:, 0]) and np.allclose(a1[:, 0], -a0[:, 1]), "V1 a quarter turn swaps the axes")
st = {"shape": {"form": "stroke", "path": [[-0.1, 0.0], [0.1, 0.02]], "w": [0.01, 0.01], "a": [0.7, 0.7]}}
d1, d2 = P.draw(st, 500), P.draw(st, 1000)
_need(3.6 < d2.sum() / d1.sum() < 4.4 and abs(d1.max() - d2.max()) < 0.05, "V2 twice the width, four times the area (%.2f), the same opacity" % (d2.sum() / d1.sum()))
ps = check_scan(P)
check_clip(P)
check_doubles(P)

tmp = tempfile.mkdtemp(prefix="pls1626_")
try:
    f = os.path.join(tmp, "set_a")
    kept, _, _ = P.harvest({"frames": [scan()], "clip": False}, "set_a", f)
    js = sorted(x for x in os.listdir(f) if x.endswith(".json"))
    d = [json.load(open(os.path.join(f, x), encoding="utf-8")) for x in js]

    def flat(o):
        if isinstance(o, dict):
            return all(flat(v) for v in o.values())
        if isinstance(o, list):
            return all(flat(v) for v in o)
        return isinstance(o, (int, float, bool)) or (isinstance(o, str) and len(o) < 200)

    _need(len(js) == len(kept) and all(flat(x) and x["source"]["file"] and x["id"] + ".json" == y for x, y in zip(d, js))
          and os.path.exists(os.path.join(f, "sheet.png")) and os.path.exists(os.path.join(f, "report.txt")),
          "D1 one file per defect, numbers only, the source named (%d)" % len(js))
    _need(len(P.load_set(f)) == len(js), "D1 the set loads back")
    open(os.path.join(f, "mine.json"), "w").write("{\"kind\": \"something else\"}")
    other = dict(d[0], set="set_b", id="dust_other")
    json.dump(other, open(os.path.join(f, "dust_other.json"), "w"))
    stale = dict(d[0], id="dust_stale")
    json.dump(stale, open(os.path.join(f, "dust_stale.json"), "w"))
    P.harvest({"frames": [scan()], "clip": False}, "set_a", f)
    now = set(x for x in os.listdir(f) if x.endswith(".json"))
    _need(set(js) <= now and {"mine.json", "dust_other.json"} <= now and "dust_stale.json" not in now,
          "D2 the ids stay, the set's own old files go, others stay")
    try:
        P.load_piece(os.path.join(f, "mine.json"))
        _need(False, "D2 a foreign JSON is refused")
    except ValueError:
        _need(True, "D2 a foreign JSON is refused")

    import ph_film_defects as FD
    import ph_userdata as UD
    _need(FD.KINDS[4] == "measure clip -> profile" and FD.KINDS[5] == "harvest -> single defects", "N1 the kind is appended after the old five")
    n = FD.ULSDefectBank()
    for kw, what in ((dict(save_as="", scan_folder="x"), "name"), (dict(save_as="t", scan_folder="/nope/x"), "not found")):
        try:
            n.build(FD.KINDS[5], 4.0, **kw)
            _need(False, "N1 refuses without its inputs (%s)" % what)
        except ValueError as e:
            _need(what in str(e), "N1 says what is missing (%s)" % what)
    try:
        import torch
    except ImportError:
        torch = None
        print("  skip  N1 node path (no torch)")
    if torch is not None:
        UD.user_root = lambda: tmp
        bank, img, txt = n.build(FD.KINDS[5], 4.0, save_as="my set", image=torch.from_numpy(scan())[None])
        dd = os.path.join(tmp, "defects", FD.safe_stem("my set"))
        _need(len(bank["pieces"]) == len(kept) == len([x for x in os.listdir(dd) if x.endswith(".json")]) and img.shape[0] == 1
              and img.shape[-1] == 3, "N1 the node saves the set and gives sheet and bank")
        y = FD.apply(np.full((40, 60, 3), 0.5, np.float32), bank, 0.5, 0.0)
        _need(np.allclose(y, 0.5), "N1 a bank of single defects in FX Film leaves the picture alone (not played yet)")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

base = list(_fails)
QUIET[0] = True
for name, patch, run in (
        ("the turning off", [("return a > 1.5 * b and a > 0.1, a, b", "return False, a, b")], lambda m: check_scan(m, False)),
        ("the double check off", [("if dist[i] < near:", "if False:")], check_doubles),
        ("the upright rule off", [("if not _upright(p)]", "if True]")], lambda m: check_clip(m, False)),
        ("the stroke test off", [("if st and st[3] and st[1] > 5 * area / max(st[1], 1.0):", "if False:")], lambda m: check_scan(m, False)),
        ("the cut test off", [("if barred is not None and", "if False and")], lambda m: check_clip(m, False)),
        ("the odd frames read", [("> ODD_GROUND", "> 9.0")], lambda m: check_clip(m, False)),
        ("holes filled", [("im = ImageChops.difference(im, one)", "im = ImageChops.lighter(im, one)")], check_outline)):
    _fails.clear()
    try:
        run(load("plsv1626m", patch))
    except Exception:
        _fails.append("raised")
    red = bool(_fails)
    QUIET[0] = False
    base += [] if red else ["M " + name]
    print(("  ok    " if red else "  FAIL  ") + "M %s -> red" % name)
    QUIET[0] = True
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1626_single_defects")
sys.exit(1 if base else 0)

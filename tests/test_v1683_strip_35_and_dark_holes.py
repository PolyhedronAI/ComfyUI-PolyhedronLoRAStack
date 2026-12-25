"""v1683: the window "35 mm strip" (four holes a picture on both sides, the print on the film's edge) and dark holes.

  S1  the holes are the standard's: 4 a picture on each side, evenly 1/4 apart over the frame line too, their size and
      place in 35 mm film's numbers; nothing asked for = the old varieties without n / print / dark
  S2  each picture shows other holes and another piece of the print; the print stands in the outer margin alone, reads
      the same way on both edges (no mirror), and runs on without a jump: the film a pitch on is the next frame's
  S3  every glyph the texts use is there, 7 rows of 5 dots; no maker's name
  D1  "hole": "dark": the hole is dark, the margin has light of its own (the same under a black and a white picture),
      nothing spills; "light" is as before
  W1  FRESH Python = browser, the row is there; the console and the bank carry it; a window without holes takes no harm
  M   mutations: three holes -> S1; the right print mirrored -> S2; the margin from the picture -> D1
"""
import json, os, re, subprocess, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
import ph_film_gate as GT0
import ph_film_recipe as RC
_fails, QUIET = [], [False]
SEED, W, H = 2094697661, 800, 600
JSB = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def patched(a, b):
    src = open(os.path.join(NODES, "ph_film_gate.py"), encoding="utf-8").read()
    assert src.count(a) == 1, a
    m = types.ModuleType("gt_t"); m.__file__ = os.path.join(NODES, "ph_film_gate.py")
    exec(compile(src.replace(a, b), "gt_t", "exec"), m.__dict__)
    return m


mk = lambda GT, v, h="light", s=5: GT.make(np.random.default_rng([s, 1649]), v, h)
look = lambda GT, g, f=0, film=0.0: GT.perf_look(g, W, H, 0.0, 0.0, SEED, f, 0, film)


def s1(GT):
    g = mk(GT, "35 mm strip"); pf = g["perf"]
    cs = GT._centres(pf, W, H, 0.0)
    ys = sorted(c[1] for c in cs if c[0] < W / 2); d = np.diff(ys)
    p = look(GT, g)["hole"] > 0.5
    col = p[:, int((pf["outer"] + pf["hole_w"] / 2) * H)].astype(int)
    _need(len(cs) % 2 == 0 and np.allclose(d, H * (1 + GT.FRAME_LINE) / 4, atol=1e-6) and int((np.diff(col) == 1).sum() + col[0]) == 4, "S1 four holes a picture on each side, evenly apart")
    _need(abs(pf["hole_h"] - 1.981 / 19) < 1e-3 and abs(pf["hole_w"] - 2.794 / 19) < 1e-3 and abs(pf["outer"] - 2.01 / 19) < 1e-3
          and abs((34.975 - 2 * (2.01 + 2.794)) / 19 - (34.975 / 19 - 2 * (pf["outer"] + pf["hole_w"]))) < 2e-3, "S1 their size and place: the 35 mm standard")
    q = look(GT, g, 2); m = q["hole"]; lr = [m[:, int((pf["outer"] - 0.01) * H):int((pf["outer"] + pf["hole_w"] + 0.01) * H)], m[:, ::-1][:, int((pf["outer"] - 0.01) * H):int((pf["outer"] + pf["hole_w"] + 0.01) * H)]]
    _need(float(np.abs(lr[0] - lr[1][:, ::-1]).max()) > 0.3 and float(np.abs(lr[0] - lr[1]).max()) > 0.3, "S1 the hole across the film is another one, not its twin")
    _need(not any(k in mk(GT, v)["perf"] for v in ("super 8", "perforated strip", "16 mm one side") for k in ("n", "print", "dark", "base")), "S1 the other windows are as they were")


def pr(GT, g, f, film=0.0, w=W):
    pf = g["perf"]
    X = np.arange(w, dtype=np.float32)[None, :] + 0.5; Y = np.arange(H, dtype=np.float32)[:, None] + 0.5
    return GT.edge_print(X, Y, pf, w, H, film * H, f, 7, ("left", "right"))


def s2(GT):
    g = mk(GT, "35 mm strip"); o = g["perf"]["outer"] * H
    a = [pr(GT, g, f) for f in range(6)]
    ink = sum(a); used = np.where(ink.max(0) > 0.05)[0]
    _need(ink.max() > 0.3 and all((x < o) or (x > W - o) for x in used) and len({q.tobytes() for q in a}) >= 3, "S2 the print: in the outer margins alone, not the same from picture to picture")
    p = 1 + GT.FRAME_LINE
    _need(np.abs(pr(GT, g, 3, film=p) - pr(GT, g, 4)).max() < 1e-3, "S2 it is one strip: a picture's pitch further on it is the neighbour's piece")
    # the same words on either edge: the right column read as the left one is
    keep = GT.edge_text
    GT.edge_text = lambda roll, length, side: "49A 7 F"
    try:
        q = pr(GT, g, 1); c = int(round(0.42 * o)); r = 22
        L, R = q[:, c - r:c + r], q[:, W - c - r:W - c + r]
        _need(L.max() > 0.3 and np.abs(L - R).mean() < np.abs(L - R[:, ::-1]).mean() * 0.35, "S2 both edges read the same way, neither is mirrored")
    finally:
        GT.edge_text = keep


def s3(GT):
    t = "".join(GT.edge_text(r, n, s) for r in (1, 99, 12345) for n in range(4) for s in ("left", "right"))
    _need(set(t) <= set(GT.GLYPHS) and all(len(v) == 14 and all(b < 32 for b in bytes.fromhex(v)) for v in GT.GLYPHS.values())
          and not re.search("KODAK|FUJI|AGFA|ORWO|ILFORD", t.upper()), "S3 every letter is there; no maker's name")


def d1(GT):
    k, w_ = np.zeros((H, W, 3), np.float32), np.ones((H, W, 3), np.float32)
    ok, sp = True, True
    for v in ("35 mm strip", "super 8", "perforated strip", "16 mm one side"):
        g, l = mk(GT, v, "dark"), mk(GT, v)
        a, b = GT.lay(k, g, 1.0, SEED, 0), GT.lay(w_, g, 1.0, SEED, 0)
        h = GT.holes(g, W, H, *GT.stand(g, 0, SEED)) > 0.99
        m = np.zeros((H, W), bool); m[:, 3:int(0.7 * g["perf"]["outer"] * H)] = True
        ok = ok and float(np.median(a[h])) < 0.06 and 0.1 < float(np.median(a[m])) < 0.32 and abs(float(np.median(a[m])) - float(np.median(b[m]))) < 0.09
        ok = ok and float(np.median(GT.lay(k, l, 1.0, SEED, 0)[h])) > 0.8 and {q: l["perf"][q] for q in l["perf"]} == {q: g["perf"][q] for q in l["perf"]}
    _need(ok, "D1 dark holes in a margin with its own light, whatever the picture; light ones as before")


def w1():
    fj = json.loads(re.search(r"export const FRESH = (\{.*?\});", JSB).group(1)); lj = json.loads(re.search(r"export const LOOKS = (\{.*?\}\});", JSB).group(1))
    _need(fj == RC.FRESH and lj == RC.LOOKS and '["hole", "holes",' in JSB and "35 mm strip" in RC.FRESH["gate"] and RC.FRESH["gate"][-1] == "projected", "W1 Python = browser, the row 'holes' and the window are there")
    r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "fresh", "worn print", "--gate", "35 mm strip", "--hole", "dark"], capture_output=True, text=True)
    t = [x for x in r.stdout.splitlines() if x.startswith("{")]
    if not t:
        r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "fresh", "--level", "worn print", "--gate", "35 mm strip", "--hole", "dark"], capture_output=True, text=True)
        t = [x for x in r.stdout.splitlines() if x.startswith("{")]
    b = RC.bank_of(text=t[-1]) if t else None
    _need(b and b["gates"][0]["made"]["perf"]["dark"] < 0.05 and "4 holes a picture" in GT0.describe(b["gates"][0]["made"]) and "perf" not in mk(GT0, "clean gate", "dark"), "W1 the console and the bank carry it %s" % r.stderr[-150:])


s1(GT0); s2(GT0); s3(GT0); d1(GT0); w1()
base = list(_fails); QUIET[0] = True
for name, fn in (("three holes a picture", lambda: s1(patched('"n": 4, "print": True', '"n": 3, "print": True'))),
                 ("the right print mirrored", lambda: s2(patched('X[0] - (W - 0.42 * pf["outer"] * H)      # both', '(W - 0.42 * pf["outer"] * H) - X[0]      # both'))),
                 ("no light of the margin's own", lambda: d1(patched('glow = glow + pf["base"] *', 'glow = glow + 0.0 *')))):
    _fails.clear(); fn()
    print(("  ok    " if _fails else "  FAIL  ") + "mutation '%s' is caught" % name)
    if not _fails:
        base.append("mutation " + name)
print("test_v1683: %s" % ("RED: " + "; ".join(base) if base else "all green"))
sys.exit(1 if base else 0)

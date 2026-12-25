"""v1649: the frame window made from numbers (ph_film_gate) -- defect generator D6, first part.

  W1  a gate is numbers only, inside what was measured; the same seed the same gate; the three varieties differ as named
  W2  drawn at any size: 1 in the window, the border's tone outside, the border as wide as its number says (at two
      sizes and two shapes of frame), a round corner cuts the corner, the light falls off toward the corners
  W3  how it stands: a tremble from frame to frame, a slow wander, more along the film than across; closes over a loop
  W4  a film made fresh brings its window in the bank; "gate": "none" or a library recipe brings none; a variety by
      name; FX Film's gate at 0 changes nothing, at 1 the border is dark and the middle untouched
  W5  the Defect Bank's report names the window; the gate widget stays live with a recipe (web)
  M   mutations: the made window not laid -> W4 red; no tremble -> W3 red
"""
import importlib.util, json, os, shutil, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def load(name, file, patch=()):
    src = open(os.path.join(NODES, file), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    m.__file__ = os.path.join(NODES, file)
    sys.modules[name] = m
    exec(compile(src, name, "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1649_")
UD.user_root = lambda: tmp
SEED = 2094697661
TXT = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "light wear", "seed": SEED, "fresh": True}, **k))
rng = lambda i=0: np.random.default_rng([SEED + i, 1649])


def cross(line):
    """where a line from outside inward passes half way between the border and the window."""
    lo, hi = float(line[0]), float(line[len(line) // 2])
    i = int(np.argmax(line > (lo + hi) / 2))
    return i - 1 + ((lo + hi) / 2 - line[i - 1]) / max(line[i] - line[i - 1], 1e-6) + 0.5


def w1(G):
    gs = [G.make(rng(i)) for i in range(60)]
    flat = json.dumps(gs)
    _need(len(flat) / len(gs) < 1500 and all(isinstance(v, (int, float, str, list, dict)) for g in gs for v in g.values()), "W1 a gate is a handful of numbers (%d bytes)" % (len(flat) // len(gs)))
    b = np.array([[g["sides"][s]["border"] for s in G.SIDES] for g in gs])
    _need(0.003 <= b.min() and b.max() <= 0.034 and 0.011 < np.median(b) < 0.014, "W1 borders %.1f to %.1f %% of the width, median %.2f (measured 0.4 to 3.4, 1.2)" % (100 * b.min(), 100 * b.max(), 100 * np.median(b)))
    _need(all(0.0015 <= g["soft"] <= 0.0156 and 0 <= g["tone"] <= 0.13 and 0.945 <= g["field"] <= 1.0 and max(g["corner"]) <= 0.015 for g in gs), "W1 edge, tone, field and corners inside what was measured")
    # AMENDED v1657: "curved sides" and "perforated strip" come only by name (share 0); by seed the three measured ones
    _need(G.make(rng(3)) == G.make(rng(3)) and G.make(rng(3)) != G.make(rng(4)) and {g["variety"] for g in gs} == {n for n, v in G.VARIETIES.items() if v["share"] > 0}, "W1 the same seed the same gate; all varieties come")
    wn = [G.make(rng(i), "worn gate") for i in range(20)]; rd = [G.make(rng(i), "rounded gate") for i in range(20)]; cl = [G.make(rng(i), "clean gate") for i in range(20)]
    _need(all(max(s["border"] for s in g["sides"].values()) >= 0.0199 for g in wn) and all(max(s["border"] for s in g["sides"].values()) < 0.019 for g in cl + rd)
          and np.mean([np.mean(g["corner"]) for g in rd]) > 3 * np.mean([np.mean(g["corner"]) for g in cl]), "W1 worn: one side stands high; rounded: round corners; clean: neither")


def w2(G):
    g = G.make(rng(1), "worn gate"); ok = True; worst = 0.0
    for W, H in ((1920, 1080), (640, 480), (1080, 1920)):
        m = G.draw(g, W, H)
        ok &= m.shape == (H, W) and m.dtype == np.float32 and abs(float(m[H // 2, W // 2]) - 1.0) < 1e-3
        for s, line in (("left", m[H // 2]), ("right", m[H // 2, ::-1]), ("top", m[:, W // 2]), ("bottom", m[::-1, W // 2])):
            S = g["sides"][s]; want = (S["border"] + S["bow"]) * W
            worst = max(worst, abs(cross(line) - want) - 4 * S["rough"] * W)
    _need(ok and worst < 1.5, "W2 at three sizes the border is as wide as its number says (off by %.2f px at most)" % max(worst, 0))
    m = G.draw(g, 960, 540)
    _need(abs(float(m[2, 2]) - g["tone"]) < 0.02 and float(m.min()) >= 0 and float(m.max()) <= 1.0, "W2 the border has its tone (%.2f)" % g["tone"])
    f = G.make(rng(2), "clean gate"); f["field"] = 0.95; f["corner"] = [0, 0, 0, 0]; m = G.draw(f, 960, 540)
    _need(abs(float(m[270, 40]) - 0.954) < 0.01 and float(m[30, 40]) < float(m[270, 40]) - 0.03, "W2 the light falls off: %.3f at an edge's middle, %.3f in the corner" % (m[270, 40], m[30, 40]))
    r = dict(f, corner=[0.015] * 4); a, b = G.draw(f, 960, 540), G.draw(r, 960, 540)
    k = int(f["sides"]["left"]["border"] * 960) + 3
    _need(float(b[k, k]) < float(a[k, k]) - 0.3 and abs(float(a[270, 480]) - float(b[270, 480])) < 1e-6, "W2 a round corner cuts the corner (%.2f against %.2f)" % (b[k, k], a[k, k]))
    sh = G.draw(g, 960, 540, dx=0.01, dy=0.0)
    _need(abs((cross(sh[270]) - cross(G.draw(g, 960, 540)[270])) - 9.6) < 0.6, "W2 moved by 1 % of the width it stands 9.6 px further")


def w3(G):
    g = G.make(rng(5))
    s = np.array([G.stand(g, f, SEED) for f in range(240)]); d = np.diff(s, axis=0)
    _need(0.0018 < d[:, 1].std() < 0.0034 and 0.012 < np.ptp(s[:, 1]) < 0.03, "W3 along the film: step %.2f %% of the height, wandering over %.1f %% (measured 0.18 %% tremble, about 2 %%)" % (100 * d[:, 1].std(), 100 * np.ptp(s[:, 1])))
    _need(0.4 < s[:, 0].std() / s[:, 1].std() < 0.6, "W3 across half as much (%.2f)" % (s[:, 0].std() / s[:, 1].std()))
    _need(G.stand(g, 240, SEED) == G.stand(g, 0, SEED) and G.stand(g, 48, SEED, 48) == G.stand(g, 0, SEED, 48) and G.stand(g, 7, SEED) != G.stand(g, 7, SEED + 1)
          and abs(G.stand(g, 47, SEED, 48)[1] - G.stand(g, 0, SEED, 48)[1]) < 0.012, "W3 closes over a loop; another seed another stand")


def w4(G, FD=None):
    import ph_film_recipe as RC
    FD = FD or __import__("ph_film_defects")
    b = RC.bank_of(text=TXT())
    _need(len(b["gates"]) == 1 and b["gates"][0].get("made", {}).get("variety") in G.VARIETIES and b["gates"][0]["mode"] == "multiply"
          and b["gates"][0]["rgb"].shape == (512, 768, 3), "W4 a film made fresh brings its window (%s)" % (b["gates"][0]["made"]["variety"] if b["gates"] else "-"))
    import ph_film_library as LB
    LB.listing()
    _need(RC.bank_of(text=TXT(gate="none"))["gates"] == [] and RC.bank_of(text=json.dumps({"v": 2, "level": "light wear", "seed": 3}))["gates"] == []
          and RC.bank_of(text=TXT(gate="Rounded Gate"))["gates"][0]["made"]["variety"] == "rounded gate"
          and RC.bank_of(text=TXT())["gates"][0]["made"] == b["gates"][0]["made"], "W4 gate none / a library recipe: no window; a variety by name; the same seed the same window")
    x = np.full((270, 480, 3), 0.6, np.float32); bare = dict(b, gates=[])
    off, none = FD.apply(x, b, 0.0, 0.0, SEED, 3), FD.apply(x, bare, 0.0, 1.0, SEED, 3)
    on = FD.apply(x, b, 0.0, 1.0, SEED, 3); half = FD.apply(x, b, 0.0, 0.5, SEED, 3)
    _need(np.array_equal(off, none) and np.allclose(off, x), "W4 gate 0: nothing changes")
    _need(float(on[0, 240].mean()) < 0.1 and abs(float(on[135, 240].mean()) - 0.6) < 0.004 and abs(float(half[0, 240].mean()) - (0.6 + float(on[0, 240].mean())) / 2) < 0.01,
          "W4 gate 1: the border dark (%.2f), the middle untouched; gate 0.5 half way" % on[0, 240].mean())
    a, c = FD.apply(x, b, 0.0, 1.0, SEED, 3), FD.apply(x, b, 0.0, 1.0, SEED, 4)
    _need(np.array_equal(a, on) and not np.array_equal(a, c), "W4 the same frame the same window, the next frame it has moved")


def w5():
    import ph_film_defects as FD
    _, _, rep = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=TXT())
    bank, _, rep2 = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=TXT(gate="none"))
    _need("frame window (FX Film: gate): " in rep and "% of the width" in rep and "frame window: none" in rep2 and bank["gates"] == [], "W5 the report names the window")
    js = open(os.path.join(ROOT, "web", "js", "ph_fx.js"), encoding="utf-8").read()
    row = js[js.index("const SRC_OFF_WITH_RECIPE"):].split(";")[0]
    _need('"gate"' not in row and '"defects"' in row, "W5 the gate widget stays live with a recipe")


G = load("ph_film_gate", "ph_film_gate.py")
w1(G); w2(G); w3(G); w4(G)
if importlib.util.find_spec("torch"):
    w5()
else:
    print("  skip  W5 (no torch)")
base = list(_fails)
QUIET[0] = True
for name, run in (("the made window not laid", lambda: w4(G, load("ph_film_defects_m", "ph_film_defects.py", [('        if g.get("made"):', '        if g.get("never"):')]))),
                  ("no tremble", lambda: w3(load("ph_film_gate", "ph_film_gate.py", [("STAND_FAST = 0.0018", "STAND_FAST = 0.0")])))):
    _fails.clear()
    try:
        run()
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M %s -> red" % name)
    if not _fails:
        base.append("M " + name)
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1649_frame_window")
sys.exit(1 if base else 0)

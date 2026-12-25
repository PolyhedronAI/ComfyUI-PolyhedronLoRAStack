"""v1657: two frame windows chosen by name -- a perforated 16 mm strip and curved sides.

  G1  "perforated strip": one hole each side, centred on the frame line (half at the top, half at the bottom), 16.8 %
      of the frame's height in all (measured on the scanned strip) at 16:9 and at 4:3 alike; light comes through it;
      the picture between the margins stays
  G2  "curved sides": the window is wider at mid height than at the top and the bottom (the sides bow outward)
  G3  by seed ("auto") neither of them comes, and the three measured gates are the same numbers as in v1653
  G4  FX Film plays a recipe with the strip: light in the holes, the report names the perforation; the browser and
      the recipe offer both
  G5  the pane = the run for the strip (JS layAfter against ph_film_recipe.window): holes and window within 2 levels
  G6  an outline drawn larger than it was taken keeps no corners in the film and the browser's tiles (smooth=True:
      a square of four points drawn 40 px wide has its corners cut); drawn as taken -- and wherever smooth is not
      asked (measuring, matching, making a set) -- it is the same pixels as before
  M   mutations: the holes not laid -> G1 red; the pane ignoring the perforation -> G5 red; corners not cut -> G6 red
"""
import importlib.util, io, json, os, re, shutil, subprocess, sys, tempfile, types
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
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    m.__file__ = os.path.join(NODES, file)
    sys.modules[name] = m
    exec(compile(src, name, "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1657_")
UD.user_root = lambda: tmp
SEED = 2094697661
rng = lambda i: np.random.default_rng([SEED + i, 1649])


def g1(G):
    for W, H in ((960, 540), (720, 540)):
        g = G.make(rng(0), "perforated strip")
        x = np.full((H, W, 3), 0.5, np.float32)
        y = G.lay(x, g, 1.0, SEED, 0)[..., 0]
        pf = g["perf"]
        cx = [int((pf["outer"] + 0.5 * pf["hole_w"]) * H), W - 1 - int((pf["outer"] + 0.5 * pf["hole_w"]) * H)]
        lit = [int((y[:, c] > 0.7).sum()) for c in cx]
        share = [v / float(H) for v in lit]
        _need(all(abs(s - (0.168 - G.FRAME_LINE)) < 0.012 for s in share), "G1 %dx%d: light through the holes on %s of the height each side (16.8 %% less the frame line -- AMENDED v1670: one row of holes a pitch apart)" % (W, H, ["%.3f" % s for s in share]))
        _need(all(y[0, c] > 0.7 and y[H - 1, c] > 0.7 and y[H // 2, c] < 0.2 for c in cx), "G1 %dx%d: the holes sit on the frame line, the margin between them is film base" % (W, H))
        _need(abs(float(y[H // 2, W // 2]) - 0.5) < 0.03, "G1 %dx%d: the picture in the middle stays" % (W, H))


def g2(G):
    g = G.make(rng(1), "curved sides")
    m = G.draw(g, 960, 540)
    left = lambda r: int(np.argmax(m[r] > 0.5))
    _need(left(270) < left(40) - 1 and left(270) < left(500) - 1, "G2 the left side bows outward: %d px at mid height, %d / %d near the ends" % (left(270), left(40), left(500)))


def g3(G):
    gs = [G.make(rng(i)) for i in range(80)]
    _need(not {g["variety"] for g in gs} & {"perforated strip", "curved sides"}, "G3 by seed neither comes")
    old = os.path.join(tempfile.gettempdir(), "old1653", "ComfyUI-PolyhedronLoRAStack", "nodes", "ph_film_gate.py")
    if os.path.isfile(old):
        O = importlib.util.module_from_spec(importlib.util.spec_from_loader("oldgate", loader=None))
        exec(compile(open(old, encoding="utf-8").read(), "oldgate", "exec"), O.__dict__)
        _need(all(O.make(rng(i)) == G.make(rng(i)) for i in range(40)), "G3 the measured gates are those of v1653 (40 seeds)")
    else:
        print("  skip  G3 v1653's file not at hand")


def g4(G):                                                  # AMENDED v1664: the window list goes on after the strip (super 8, 16 mm one side)
    import ph_film_recipe as RC
    js = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
    _need(all(v in RC.FRESH["gate"] for v in ("perforated strip", "curved sides")) and '"curved sides", "perforated strip"' in js, "G4 the recipe and the browser offer both")
    if not importlib.util.find_spec("torch"):
        print("  skip  G4 FX Film (no torch)")
        return
    import torch
    for m in ("pls1657", "pls1657.nodes"):
        q = types.ModuleType(m)
        q.__path__ = [ROOT if m == "pls1657" else NODES]
        sys.modules[m] = q
    importlib.import_module("pls1657.nodes.ph_userdata").user_root = lambda: tmp
    FXN = importlib.import_module("pls1657.nodes.ph_fx_nodes")
    R = importlib.import_module("pls1657.nodes.ph_film_recipe")
    it = FXN.ULSFXFilm.INPUT_TYPES()["required"]
    base = {k: v[1]["default"] if len(v) > 1 and "default" in v[1] else v[0][0] for k, v in it.items() if k != "image"}
    b = R.bank_of(text=json.dumps({"v": 2, "picks": [], "level": "light wear", "seed": SEED, "fresh": True, "gate": "perforated strip", "leak": "none", "slip": "none"}))
    q = FXN.ULSFXFilm().apply(torch.full((3, 135, 240, 3), 0.4), **dict(base, bank=b, damage=0.0, gate=1.0))["result"]
    o = q[0].numpy()
    _need(float(o[:, 1, 12:20, 0].mean()) > 0.7 and "frame window: perforated strip" in q[1], "G4 FX Film: light in the holes, the report names the perforation")


def g5(js):
    import ph_film_recipe as RC
    from PIL import Image
    W, H = 160, 90
    b = RC.bank_of(text=json.dumps({"v": 2, "picks": [], "level": "light wear", "seed": SEED, "fresh": True, "gate": "perforated strip", "leak": "none", "slip": "none"}))
    png, cols, n, info = RC.preview_png(b, SEED, W, H, 0.0, extra=True)
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    m = re.search(r"export function layAfter\(.*?\n}\n", js, re.S)
    if not _need(bool(m) and shutil.which("node") and info["perf"] > 0, "G5 layAfter found, node there, the sheet carries the perforation"):
        return
    d = tempfile.mkdtemp(dir=tmp)
    rgba = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], -1)
    open(os.path.join(d, "s.bin"), "wb").write(rgba.tobytes())
    yy, xx = np.mgrid[0:H, 0:W]
    pic = np.stack([0.3 + 0.4 * xx / W, 0.3 + 0.3 * yy / H, 0.5 + 0 * xx], -1).astype(np.float32)
    q8 = (pic * 255 + 0.5).astype(np.uint8)
    open(os.path.join(d, "p.bin"), "wb").write(np.concatenate([q8, np.full((H, W, 1), 255, np.uint8)], -1).tobytes())
    sh = {"sw": a.shape[1], "cols": cols, "frames": n, "extra": info}
    worst = 0
    for f in (0, 7):
        code = m.group(0).replace("export ", "") + """
const fs = require("fs"); const sh = %s; sh.data = new Uint8ClampedArray(fs.readFileSync(%r));
const px = new Uint8ClampedArray(fs.readFileSync(%r)); layAfter(px, sh, {gate: 1}, %d, %d, %d);
fs.writeFileSync(%r, Buffer.from(px.buffer));""" % (json.dumps(sh), os.path.join(d, "s.bin"), os.path.join(d, "p.bin"), f, W, H, os.path.join(d, "o.bin"))
        r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
        if r.returncode:
            print(r.stderr[-600:])
            _need(False, "G5 node ran")
            return
        got = np.frombuffer(open(os.path.join(d, "o.bin"), "rb").read(), np.uint8).reshape(H, W, 4)[..., :3].astype(int)
        want = (np.clip(RC.window(q8.astype(np.float32) / 255, b, 1.0, SEED, f), 0, 1) * 255 + 0.5).astype(int)
        worst = max(worst, int(np.percentile(np.abs(got - want), 99.5)))
    _need(worst <= 2, "G5 the pane = the run: window and holes (99.5 %% within %d levels)" % worst)


def g6(PC):
    sq = {"shape": {"form": "outline", "soft": 0.0, "levels": [{"a": 1.0, "rings": [[[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]]}]}}
    a = PC.draw(sq, 40.0, 30, 30, (60, 60))
    b = PC.draw(sq, 40.0, 30, 30, (60, 60), smooth=True)
    _need(a[11, 11] > 0.9 and b[11, 11] < 0.5 and abs(float(b[30, 30]) - 1.0) < 1e-6, "G6 drawn large, its corners are cut (corner %.2f -> %.2f), the middle stays" % (a[11, 11], b[11, 11]))
    small = PC.draw(sq, 2.0, 2, 2, (4, 4), smooth=True)
    _need(np.array_equal(small, PC.draw(sq, 2.0, 2, 2, (4, 4))), "G6 drawn at the size it was taken: the same pixels")
    rc = open(os.path.join(NODES, "ph_film_recipe.py"), encoding="utf-8").read()
    th = open(os.path.join(NODES, "ph_film_thumbs.py"), encoding="utf-8").read()
    _need("floor=THIN_FLOOR, smooth=True)" in rc and "(TH, TW), smooth=True)" in th, "G6 the film and the browser's tiles ask for it")


G = load("ph_film_gate", "ph_film_gate.py")
JS = open(os.path.join(ROOT, "web", "js", "ph_fx.js"), encoding="utf-8").read()
g1(G); g2(G); g3(G); g4(G); g5(JS); g6(load("ph_film_pieces", "ph_film_pieces.py"))
base = list(_fails)
QUIET[0] = True
for what, run in (("the holes not laid -> G1 red", lambda: g1(load("ph_film_gate", "ph_film_gate.py", [("    if m[1] is not None:", "    if False:")]))),
                  ("the pane ignoring the perforation -> G5 red", lambda: g5(JS.replace("h = E.perf ? g * sh.data[j + 1] / 255 : 0", "h = 0", 1))),
                  ("corners not cut -> G6 red", lambda: g6(load("ph_film_pieces", "ph_film_pieces.py", [("            if smooth:\n", "            if False:\n")])))):
    _fails.clear()
    load("ph_film_gate", "ph_film_gate.py")              # each mutation on a clean module (ph_film_recipe reads it)
    try:
        run()
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M " + what)
    if not _fails:
        base.append("M " + what)
load("ph_film_gate", "ph_film_gate.py")
load("ph_film_pieces", "ph_film_pieces.py")
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1657_strip_and_curved")
sys.exit(1 if base else 0)

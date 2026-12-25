"""v1627: every film defect has a small running thumbnail, drawn once and kept.

  L1  a loop has the set size; the mark is there in the shown frames and gone in the last two; it moves
  L2  a light mark stands brighter than its deep ground, a dark one darker than its pale ground; a faint mark is lifted
  L3  a running line crosses the whole picture from top to bottom while it is shown, and what is seen changes
  L4  a tiny mark and a large one fill about the same share of the picture
  F1  ensure draws what is missing, keeps what is there, removes what has no defect; no .part left
  F2  the kept file is an animated WebP of 24 frames that reads back close to the loop; a broken one is drawn fresh
  R1  the running sheet holds every loop once; over the limit small kinds stay whole and the sheet says so
  D1  drawing a line through a small window gives the same pixels as cutting them out of the whole
  N1  Defect Bank: the kind is appended; unknown and missing sets are named; the node gives 24 frames and the pieces
  M   mutations: no gap -> L1 red; one ground -> L2 red; nothing removed -> F1 red; the window cut too tight -> D1 red
"""
import json, os, shutil, sys, tempfile, importlib.util
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def load(name, file="ph_film_thumbs.py", patch=()):
    src = open(os.path.join(NODES, file), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    m.__file__ = os.path.join(NODES, file)
    exec(compile(src, name, "exec"), m.__dict__)
    return m


import ph_film_pieces as PC


def ring(r, n=24):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [[round(float(r * np.cos(a)), 7), round(float(r * np.sin(a)), 7)] for a in t]


def blot(r, peak, light):
    p = {"type": "dust" if light else "dirt", "light": light, "peak": peak, "extent": 2 * r, "length": 0.0, "fit": 0.95, "ink": r * r,
         "bend": 0.0, "source": {"file": "synthetic.png", "width": 1000},
         "shape": {"form": "outline", "soft": r / 10, "levels": [{"a": peak * 0.5, "rings": [ring(r)]}, {"a": peak, "rings": [ring(r * 0.7)]}]}}
    return dict(PC.clean(p, "t"))


def line(peak=0.8):
    y = np.linspace(-0.5, 0.5, 33)
    a = peak * (0.6 + 0.4 * np.sin(np.linspace(0, 40, 256)))
    p = {"type": "line", "light": True, "peak": peak, "extent": 1.0, "length": 1.0, "fit": 0.9, "ink": 1e-3, "bend": 0.02, "place": 0.4,
         "source": {"file": "synthetic.mp4", "frame": 3, "width": 1000}, "time": {"frames": 7, "fps": 24.0, "at_least": False},
         "shape": {"form": "stroke", "path": [[round(0.02 * float(v), 6), round(float(v), 6)] for v in y], "w": [0.003] * 8,
                   "a": [round(float(v), 4) for v in a]}}
    return dict(PC.clean(p, "t"))


def lum(a):
    return a.astype(np.float32).mean(-1)


def marks(T, piece):
    """per frame: the difference to the ground it lies on."""
    L = T.loop(piece)
    g = [np.clip(x + .5, 0, 255).astype(np.uint8) for x in T.ground(bool(piece["light"]))]
    return np.stack([lum(L[t]) - lum(g[t]) for t in range(len(L))]), L


def check_loop(T):
    d, L = marks(T, blot(0.004, 0.7, True))
    on = np.abs(d).max((1, 2))
    _need(L.shape == (24, 120, 160, 3) and L.dtype == np.uint8 and (on[:22] > 40).all() and (on[22:] < 1).all(),
          "L1 the mark shows for 22 frames and is gone for 2 (%s)" % np.round(on[[0, 21, 22, 23]], 1))
    _need(np.abs(np.diff(d[:22], axis=0)).max() > 4, "L1 it moves")


def check_ground(T):
    dl, L = marks(T, blot(0.004, 0.7, True))
    dd, D = marks(T, blot(0.004, 0.7, False))
    _need(dl[5].max() > 100 and dd[5].min() < -90 and lum(D[23]).mean() > lum(L[23]).mean() + 60,
          "L2 light on deep blue (+%.0f), dark on pale blue (%.0f)" % (dl[5].max(), dd[5].min()))


def check_window(P):
    p = line()
    k = 1500.0
    whole = P.draw(p, k, 200.0, 800.0, (1600, 400))
    part = P.draw(p, k, 200.0 - 120, 800.0 - 700, (90, 160))
    return _need(np.abs(whole[700:790, 120:280] - part).max() < 1e-3 and part.max() > 0.2, "D1 a window shows the same pixels as the whole line")


def check_ensure(T, tmp):
    f = os.path.join(tmp, "s%d" % len(os.listdir(tmp)))
    ps = [blot(0.004, 0.7, True), blot(0.01, 0.5, False), line()]
    os.makedirs(f)
    for p in ps:
        json.dump(p, open(os.path.join(f, p["id"] + ".json"), "w"))
    a = T.ensure(f)
    b = T.ensure(f)
    os.remove(os.path.join(f, ps[1]["id"] + ".json"))
    open(os.path.join(f, "thumbs", "x.webp.part"), "wb").write(b"x")
    c = T.ensure(f)
    left = sorted(os.listdir(os.path.join(f, "thumbs")))
    _need(a == (3, 0, 0) and b == (0, 3, 0) and c == (0, 2, 2) and len(left) == 2 and all(x.endswith(".webp") for x in left),
          "F1 drawn, kept, removed: %s %s %s" % (a, b, c))
    return f, ps


T = load("plst1627")
check_loop(T)
check_ground(T)
faint, _ = marks(T, blot(0.004, 0.12, True))
_need(faint[5].max() > 70, "L2 a faint mark is lifted (+%.0f)" % faint[5].max())
dl, L = marks(T, line())
_need(all((dl[t].max(1) > 8).mean() > 0.95 for t in range(22)), "L3 a running line crosses the whole picture")
prof = dl[:22].max(2)
_need(min(np.corrcoef(prof[0], prof[t])[0, 1] for t in range(1, 22)) < 0.5, "L3 and another stretch of it is seen later")
share = [float((np.abs(marks(T, blot(r, 0.8, True))[0][4]) > 30).mean()) for r in (0.0012, 0.12)]
_need(0.6 < share[0] / share[1] < 1.6, "L4 a tiny and a large mark fill about the same share (%.2f, %.2f)" % tuple(share))
check_window(PC)

tmp = tempfile.mkdtemp(prefix="pls1627_")
try:
    f, ps = check_ensure(T, tmp)
    p = ps[0]
    with Image.open(T.thumb_path(f, p["id"])) as im:
        _need(im.format == "WEBP" and im.n_frames == 24 and im.size == (160, 120), "F2 an animated WebP of 24 frames")
    size = os.path.getsize(T.thumb_path(f, p["id"]))
    back = T.read_loop(f, p)
    _need(size < 40000 and np.abs(lum(back) - lum(T.loop(p))).mean() < 4, "F2 %d bytes, reads back close to the loop" % size)
    open(T.thumb_path(f, p["id"]), "wb").write(b"broken")
    _need(np.array_equal(T.read_loop(f, p), T.loop(p)), "F2 a broken file is drawn fresh")
    os.remove(T.thumb_path(f, p["id"]))

    fr, n = T.running_sheet([(f, [ps[0], ps[2]])], "t")
    _need(fr.shape[0] == 24 and fr.shape[1] % 2 == 0 and fr.shape[2] % 2 == 0 and n == 2, "R1 the sheet: %s, %d loops" % (fr.shape, n))
    many = [dict(ps[0], id="dust_%08x00" % i) for i in range(30)] + [ps[2]]
    T.read_loop, keep = (lambda a, b: np.zeros((24, 120, 160, 3), np.uint8)), T.read_loop
    fr, n = T.running_sheet([(f, many)], "t", limit=12)
    T.read_loop = keep
    _need(n == 12, "R1 over the limit: %d of %d" % (n, len(many)))

    import ph_film_defects as FD
    import ph_userdata as UD
    _need(FD.KINDS[5] == "harvest -> single defects" and FD.KINDS[6] == "show defects (running thumbnails)", "N1 the kind is appended")
    UD.user_root = lambda: tmp
    nd = FD.ULSDefectBank()
    try:
        nd.build(FD.KINDS[6], 4.0)
        _need(False, "N1 no set yet is said")
    except ValueError as e:
        _need("no set yet" in str(e), "N1 no set yet is said")
    lib = os.path.join(tmp, "defects", "my_set")
    os.makedirs(lib)
    for p in (ps[0], ps[2]):
        json.dump(p, open(os.path.join(lib, p["id"] + ".json"), "w"))
    try:
        nd.build(FD.KINDS[6], 4.0, save_as="my set, other")
        _need(False, "N1 an unknown set is named")
    except ValueError as e:
        _need("other" in str(e) and "my_set" in str(e), "N1 an unknown set is named, with those that are there")
    try:
        import torch
        bank, img, txt = nd.build(FD.KINDS[6], 4.0, save_as="")
        _need(img.shape[0] == 24 and img.dtype == torch.float32 and 0 <= float(img.min()) and float(img.max()) <= 1
              and len(bank["pieces"]) == 2 and "drawn 2" in txt, "N1 24 frames, two defects, thumbnails drawn on the way")
    except ImportError:
        print("  skip  N1 node path (no torch)")

    base = list(_fails)
    QUIET[0] = True
    for name, run in (
            ("no gap", lambda: check_loop(load("m1", patch=[("GONE = 2 ", "GONE = 0 ")]))),
            ("one ground", lambda: check_ground(load("m2", patch=[('ground(bool(piece["light"]))', "ground(True)")]))),
            ("nothing removed", lambda: check_ensure(load("m3", patch=[("            os.remove(os.path.join(d, f))", "            pass")]), tmp)),
            ("the window cut too tight", lambda: check_window(load("m4", "ph_film_pieces.py", [("(Y > -R - 1)", "(Y > R + 9)")])))):
        _fails.clear()
        try:
            run()
        except Exception:
            _fails.append("raised")
        print(("  ok    " if _fails else "  FAIL  ") + "M %s -> red" % name)
        if not _fails:
            base.append("M " + name)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1627_defect_thumbnails")
sys.exit(1 if base else 0)

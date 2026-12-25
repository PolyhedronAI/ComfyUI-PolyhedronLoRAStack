"""v1685: the two quiet pictures film wear is judged on, and which one is shown.

  Q1  mid tones: nearly nothing below 0.10 or (black and white) above 0.5, so light and dark marks both show; grey is
      grey, the sunrise is warm at the horizon and cooler above
  Q2  hardly an outline: the steepest step from pixel to pixel is at most a fifth (grey) and two fifths (colour) of that of
      the old pictures; between two
      frames of a five second loop nearly nothing moves
  Q3  a jump can still be seen: moved by 1 % of its height or width the picture differs clearly more than from frame
      to frame
  A1  "auto" in the monitor: black and white film -> the grey one, colour and auto -> the coloured one, a clip named by
      hand stays; the block says which
  A2  FX Film's pane chooses the same; the old start picture in saved nodes gives way once, a choice of one's own stays
  M   mutations: a hard line -> Q2; auto always coloured -> A1
"""
import json, os, shutil, subprocess, sys, tempfile, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1685_")
UD.user_root = lambda: tmp
import ph_fx_core as FX0
import ph_film_monitor as MO
_fails, QUIET = [], [False]
W, H, N = 480, 360, 120


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def patched(a, b):
    src = open(os.path.join(NODES, "ph_fx_core.py"), encoding="utf-8").read()
    assert src.count(a) == 1, a
    m = types.ModuleType("fx_t"); m.__file__ = os.path.join(NODES, "ph_fx_core.py")
    exec(compile(src.replace(a, b), "fx_t", "exec"), m.__dict__)
    return m


def q1(FX):
    g, c = FX.sample_frame(0, N, H, W, FX.WEAR_BW), FX.sample_frame(0, N, H, W, FX.WEAR_COLOUR)
    lo = [float(np.percentile(q.mean(-1), 0.5)) for q in (g, c)]
    _need(min(lo) > 0.10 and float(g.max()) < 0.5 and float(np.percentile(c.mean(-1), 98)) < 0.80, "Q1 mid tones (darkest %.2f / %.2f, the grey one's lightest %.2f)" % (lo[0], lo[1], g.max()))
    hor, top = c[int(0.42 * H)].mean(0), c[2].mean(0)
    _need(float(np.ptp(g, axis=-1).max()) == 0.0 and hor[0] > hor[2] + 0.15 and top[2] > top[0], "Q1 grey is grey, the sunrise warm at the horizon and cool above")


def edge(q):
    m = q.mean(-1)
    return float(max(np.percentile(np.abs(np.diff(m, axis=0)), 99.5), np.percentile(np.abs(np.diff(m, axis=1)), 99.5)))


def q2(FX):
    old = min(edge(FX.sample_frame(0, N, H, W, k)) for k in ("portrait", "noir"))
    new = [edge(FX.sample_frame(0, N, H, W, k)) for k in (FX.WEAR_BW, FX.WEAR_COLOUR)]
    mv = [max(float(np.abs(FX.sample_frame(f + 1, N, H, W, k) - FX.sample_frame(f, N, H, W, k)).mean()) for f in (0, 40, 90)) for k in (FX.WEAR_BW, FX.WEAR_COLOUR)]
    _need(new[0] < 0.2 * old and new[1] < 0.4 * old, "Q2 hardly an outline (%.4f / %.4f a pixel, the old ones %.3f)" % (new[0], new[1], old))
    _need(max(mv) < 0.0012, "Q2 nearly nothing moves (%.5f a frame)" % max(mv))


def q3(FX):
    ok = True
    for k in (FX.WEAR_BW, FX.WEAR_COLOUR):
        a, b = FX.sample_frame(0, N, H, W, k), FX.sample_frame(1, N, H, W, k)
        s = lambda q: float(np.percentile(np.abs(q).mean(-1), 99.5))
        still = s(b - a)
        ok = ok and s(a[4:] - a[:-4]) > max(4 * still, 0.012) and s(a[:, 5:] - a[:, :-5]) > max(3 * still, 0.006)
    _need(ok, "Q3 a jump of 1 % up or sideways can be seen")


def a1(M):
    R = lambda f: {"recipe": {"film": f}}
    G, C = FX0.WEAR_BW, FX0.WEAR_COLOUR
    _need([M.sample_of("auto", R(f)) for f in ("black and white", "colour", "auto")] == [G, C, C] and M.sample_of("noir", R("colour")) == "noir" and M.sample_of(None, None) == C, "A1 auto goes by the recipe's film; a clip named by hand stays")
    t = lambda f: json.dumps({"v": 2, "picks": [], "level": "faint (barely visible)", "seed": 5, "fresh": True, "film": f})
    s = [M.render_block({"picks": t(f), "w": 160, "h": 120, "sample": "auto", "start": 0, "count": 1, "total": 24})[1]["sample"] for f in ("black and white", "colour")]
    _need(s == [G, C], "A1 the block says which")


def a2():
    node = shutil.which("node")
    fx = open(os.path.join(ROOT, "web", "js", "ph_fx.js"), encoding="utf-8").read(); mo = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
    _need('if (!o.v) { if (o.sample === "portrait") o.sample = "auto"; o.v = 2; }' in mo and 'sample: "auto", speed' in mo and '"film test (auto)"' in mo, "A2 the monitor starts on auto, the old start picture gives way once")
    if not node:
        print("  skip  A2 (no node binary)")
        return
    d = tempfile.mkdtemp(dir=tmp)
    shutil.copy(os.path.join(ROOT, "web", "js", "ph_fx_core.js"), os.path.join(d, "ph_fx_core.js"))
    open(os.path.join(d, "ui.mjs"), "w", encoding="utf-8").write(fx.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {}, graph: { _nodes: [] } };").replace('import { api } from "../../scripts/api.js";', "const api = null;"))
    open(os.path.join(d, "u.mjs"), "w").write('globalThis.requestAnimationFrame = () => 0;\nconst M = await import("./ui.mjs");\nconst n = (film, own) => M.sampleKindOf({ type: "ULSFXFilm", properties: own ? { ph_fx_sample_clip: own } : {}, _fxProf: film ? { extra: { film } } : null });\n'
                                              'console.log(JSON.stringify([n(null), n("black and white"), n("colour"), n("auto"), n("colour", "noir"), M.sampleKindOf({ type: "ULSFXLook", properties: {} })]));\n')
    q = subprocess.run([node, "u.mjs"], cwd=d, capture_output=True, text=True, timeout=60)
    G, C = FX0.WEAR_BW, FX0.WEAR_COLOUR
    got = json.loads(q.stdout.strip().splitlines()[-1]) if q.returncode == 0 and q.stdout.strip() else q.stderr[-300:]
    _need(got == [G, G, C, C, "noir", "synthwave"], "A2 FX Film's pane chooses the same, the other FX panes are as they were %s" % (got if got != [G, G, C, C, "noir", "synthwave"] else ""))


q1(FX0); q2(FX0); q3(FX0); a1(MO); a2()
base = list(_fails); QUIET[0] = True


def always():
    keep = MO.sample_of
    MO.sample_of = lambda s, b: FX0.WEAR_COLOUR
    try:
        a1(MO)
    finally:
        MO.sample_of = keep


for name, fn in (("a hard line", lambda: q2(patched("m = _soft(q / so + 0.5)", "m = _soft(q / (so * 0.02) + 0.5)"))), ("auto always coloured", always)):
    _fails.clear(); fn()
    print(("  ok    " if _fails else "  FAIL  ") + "mutation '%s' is caught" % name)
    if not _fails:
        base.append("mutation " + name)
shutil.rmtree(tmp, ignore_errors=True)
print("test_v1685: %s" % ("RED: " + "; ".join(base) if base else "all green"))
sys.exit(1 if base else 0)

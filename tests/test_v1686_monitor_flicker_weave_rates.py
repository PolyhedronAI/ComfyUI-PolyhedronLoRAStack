"""v1686: the monitor lays FX Film's own flicker and weave; more frequent slips and leaks; the test pictures' grain.

  P1  a real FX Film run with flicker and weave on = the monitor's block, frame for frame, held pictures included
  P2  0 = as before: the picture is not touched; the eye asks for 0, the film's value stays; "only" leaves both out
  R1  12 and 30 a minute can be chosen for slips and leaks, Python = browser; 30 brings more slips than 4
  G1  the standing grain: about one grey level, the same in every frame, no mean shift; the smooth sky no longer has
      long runs of one level
  F   FX Film's pane keeps the coloured test picture while the recipe's frames are being drawn
  M   mutations: the weave left out -> P1; the grain gone -> G1
"""
import io, json, os, re, shutil, subprocess, sys, tempfile, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
import importlib
pk = types.ModuleType("plsfx"); pk.__path__ = [NODES]; sys.modules["plsfx"] = pk
FXN = importlib.import_module("plsfx.ph_fx_nodes"); MO = importlib.import_module("plsfx.ph_film_monitor"); RCP = importlib.import_module("plsfx.ph_film_recipe")
import ph_fx_core as FX0
import ph_film_recipe as RC
_fails, QUIET = [], [False]
SEED = 2094697661
JM = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read(); JB = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
T = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "faint (barely visible)", "seed": SEED, "fresh": True, "film": "colour", "gate": "rounded gate", "leak": "none", "slip": "none"}, **k))


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def run(text, c, fl, wv):
    import torch
    kw = {}
    for grp in FXN.ULSFXFilm.INPUT_TYPES().values():
        for k, v in grp.items():
            if isinstance(v, tuple) and len(v) > 1 and isinstance(v[1], dict) and "default" in v[1]:
                kw[k] = v[1]["default"]
    kw.update(pattern_seed=SEED, damage=1.0, gate=1.0, fade=0.0, flicker=fl, weave=wv, leak=0.0, burn=0.0, loop_frames=0, gate_hair=0.0)
    kw.pop("preset", None); kw.pop("image", None)
    return np.asarray(FXN.ULSFXFilm().apply(torch.from_numpy(c), "custom", bank=RCP.bank_of(text=text), **kw)["result"][0]), kw


def p1():
    from PIL import Image
    w, h, n = 320, 240, 12
    worst = 0.0
    keep = Image.Image.save                                    # the sheet without loss: what is measured is the film, not the JPEG
    Image.Image.save = lambda self, fp, format=None, **k: keep(self, fp, "PNG")
    for cad in ("auto", 16):
        clip = np.stack([np.asarray(FX0.sample_frame(f, n, h, w, FX0.WEAR_COLOUR), np.float32) for f in range(n)])
        out, kw = run(T(cadence=cad), clip, 0.6, 1.0)
        jpg, info = MO.render_block({"picks": T(cadence=cad), "w": w, "h": h, "seed": SEED, "damage": 1.0, "size": kw["defect_size"], "lw": kw["clip_line_width"], "gate": 1.0, "blend": kw["wear_blend"],
                                     "flicker": 0.6, "weave": 1.0, "sample": FX0.WEAR_COLOUR, "start": 0, "count": n, "total": n})
        s = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), np.float32) / 255.0
        for f in range(n):
            y, x = (f // 4) * h, (f % 4) * w
            worst = max(worst, float(np.abs(s[y:y + h, x:x + w] - np.clip(out[f], 0, 1)).max()))
    Image.Image.save = keep
    lum = out[:, 40:200, 40:280].mean((1, 2, 3))
    _need(worst < 0.0025 and float(np.ptp(lum)) > 0.03, "P1 the monitor's frames = the run's with flicker and weave (no pixel off by more than %.4f, brightness moves by %.2f)" % (worst, np.ptp(lum)))


def p2():
    x = np.random.default_rng(1).random((20, 30, 3)).astype(np.float32)
    _need(MO.projector(x, 3, 0.0, 0.0, 1, 0) is x and not np.allclose(MO.projector(x, 3, 0.5, 0.0, 1, 0), x), "P2 0 = untouched")
    node = shutil.which("node")
    if not node:
        print("  skip  P2 (no node binary)")
        return
    d = tempfile.mkdtemp(prefix="pls1686_")
    try:
        cut = lambda s: s.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {} };").replace('import { api } from "../../scripts/api.js";', "const api = {};")
        open(os.path.join(d, "ph_defect_browser.mjs"), "w").write(cut(JB)); mj = lambda s: cut(s).replace("./ph_defect_browser.js", "./ph_defect_browser.mjs").replace("./ph_film_compose.js", "./ph_film_compose.mjs").replace("./ph_fx_core.js", "./ph_fx_core.mjs")   # AMENDED v1691: the monitor's new imports
        for f in ("ph_film_compose", "ph_fx_core"):
            open(os.path.join(d, f + ".mjs"), "w").write(mj(open(os.path.join(ROOT, "web", "js", f + ".js"), encoding="utf-8").read()))
        open(os.path.join(d, "m.mjs"), "w").write(mj(JM))
        open(os.path.join(d, "d.mjs"), "w").write('import * as M from "./m.mjs";\nconst fx = {flicker: 0.25, weave: 0.3};\nconsole.log(JSON.stringify([M.ownOf(fx, []), M.ownOf(fx, ["own:weave"]), M.ownOf(fx, M.onlyOf("part:slip")), M.eye([], "own:flicker"), M.viewOf(["own:flicker"]), M.ownOf({}, [])]));\n')
        q = subprocess.run([node, "d.mjs"], cwd=d, capture_output=True, text=True, timeout=60)
        got = json.loads(q.stdout) if q.returncode == 0 else q.stderr[-300:]
    finally:
        shutil.rmtree(d, ignore_errors=True)
    _need(got == [{"flicker": 0.25, "weave": 0.3}, {"flicker": 0.25, "weave": 0}, {"flicker": 0, "weave": 0}, ["own:flicker"], None, {"flicker": 0, "weave": 0}], "P2 eyes and only: a view, the film's values stay %s" % (got if isinstance(got, str) else ""))


def r1():
    fj = json.loads(re.search(r"export const FRESH = (\{.*?\});", JB).group(1))
    n = {}
    for r in (4, 30):
        b = RC.bank_of(text=T(slip=r)); n[r] = len(RC.slips(b, 1.0, SEED)[0])
    _need(fj == RC.FRESH and all(v in RC.FRESH[k] for k in ("slip", "leak") for v in (12, 30)) and n[30] > 2 * n[4] and RC.slip_of(30, "worn print") == 30.0, "R1 12 and 30 a minute can be chosen; slips planned at 4: %d, at 30: %d" % (n[4], n[30]))


def f1():
    js = open(os.path.join(ROOT, "web", "js", "ph_fx.js"), encoding="utf-8").read()
    i = js.index("function filmNow(node)"); fn = js[i:js.index("\n}", i) + 2]
    cases = [[None, None], [{"picks": T()}, None], [{"picks": T(film="black and white")}, {"extra": {"film": "colour"}}], [{"picks": ""}, {"extra": {"film": "colour"}}],
             [{"name": "x"}, {"loading": True, "old": {"extra": {"film": "colour"}}}], [{"name": "x"}, {"loading": True}],
             [{"picks": T(look="hollywood studio print")}, None], [{"picks": T(look="super 8 violet", film="black and white")}, None]]
    node = shutil.which("node")
    if not node:
        print("  skip  F (no node binary)")
        return
    q = subprocess.run([node, "-e", "const recipeSource = (n) => n.R, app = {phFilmLooks: " + json.dumps(RC.LOOKS) + "};\n" + fn     # AMENDED v1687: a look's film
                        + "\nconsole.log(JSON.stringify(%s.map(([R, p]) => filmNow({R, _fxProf: p}))));" % json.dumps(cases)], capture_output=True, text=True, timeout=60)
    got = json.loads(q.stdout) if q.returncode == 0 else q.stderr[-300:]
    _need(got == ["", "colour", "black and white", "colour", "colour", "", "black and white", "colour"] and "const f = filmNow(node)" in js, "F  the pane knows the film while it draws %s" % got)


def g1(FX):
    a, b = (np.asarray(FX.sample_frame(f, 120, 300, 400, FX.WEAR_BW), np.float64)[..., 0] * 255 for f in (0, 60))
    import cv2
    ga, gb = (q - cv2.GaussianBlur(q, (0, 0), 4) for q in (a, b))
    s = np.s_[30:100, 200:380]
    same = float(np.corrcoef(ga[s].ravel(), gb[s].ravel())[0, 1])
    lv = np.floor(a[s] + 0.5); runs = float((np.diff(lv, axis=1) == 0).mean())
    _need(0.7 < float(ga[s].std()) < 1.5 and same > 0.95 and runs < 0.45 and abs(float(ga[s].mean())) < 0.1, "G1 a standing grain of %.2f grey levels, neighbours alike %.0f %%" % (ga[s].std(), 100 * runs))


p1(); p2(); r1(); f1(); g1(FX0)
base = list(_fails); QUIET[0] = True


def no_weave():
    keep = MO.projector
    MO.projector = lambda x, f, fl, wv, s, l: keep(x, f, fl, 0.0, s, l)
    try:
        p1()
    finally:
        MO.projector = keep



def no_grain():
    keep = FX0.WEAR_GRAIN
    FX0.WEAR_GRAIN = 0.0
    try:
        g1(FX0)
    finally:
        FX0.WEAR_GRAIN = keep


for name, fn in (("the weave left out", no_weave), ("no grain", no_grain)):
    _fails.clear()
    try:
        fn()
    except Exception as e:
        _fails.append(str(e))
    print(("  ok    " if _fails else "  FAIL  ") + "mutation '%s' is caught" % name)
    if not _fails:
        base.append("mutation " + name)
print("test_v1686: %s" % ("RED: " + "; ".join(base) if base else "all green"))
sys.exit(1 if base else 0)

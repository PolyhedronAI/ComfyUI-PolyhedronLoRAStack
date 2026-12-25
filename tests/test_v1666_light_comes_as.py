"""v1666: how the light comes can be said ("leak_as"), a standing glow, and the looks set by the comparison.

  A1  "auto" is the film of v1665: light() with leak_as absent / "auto" gives the same bytes as ph_film_leak.lay
      called the old way (colour and black and white picture)
  A2  "flashes" on black and white film: every episode runs as flashes (as_colour kind "flash"), "glow" as a glow;
      on colour film too; the two do not share a cache with "auto"
  A3  "standing glow": light in every frame also with leak "none"; strongest at the left, a tenth at most at the right edge (AMENDED v1668);
      it breathes (frames differ); damage 0 -> the picture
  A4  FRESH has leak_as (= ph_film_leak.HOWS), the browser's FRESH and LOOKS = Python's, every look names it; the
      recipe carries it to the bank; the console takes --leak-as
  A5  the preview sheet shows the standing glow (info leak true, the leak blocks not empty) with leak "none"
  A6  the looks as the comparison set them: super 8 home movie = standing glow, no episodes; orange dust = amber,
      12 pictures in 24; the leader looks in flashes
  M   mutations: field_standing without the falloff -> A3 red; lay() ignoring `how` on black and white -> A2 red
"""
import importlib.util, json, os, re, subprocess, sys, tempfile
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


def load(patch=()):
    src = open(os.path.join(NODES, "ph_film_leak.py"), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("ph_film_leak_t", loader=None))
    m.__file__ = os.path.join(NODES, "ph_film_leak.py")
    exec(compile(src, "ph_film_leak_t", "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1666_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC
SEED = 2094697661
H, W = 72, 96
WARM = np.ones((H, W, 3), np.float32) * np.array([0.5, 0.35, 0.2], np.float32)
GREY = np.full((H, W, 3), 0.4, np.float32)
TXT = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "badly scratched", "seed": SEED, "fresh": True, "gate": "none", "slip": "none"}, **k))


def a1(LK):
    eps = LK.plan(1440, SEED, 20.0)
    ok = True
    for x in (WARM, GREY):
        for f in range(0, 1440, 37):
            ok &= np.array_equal(LK.lay(x, eps, f, 1440, 1.0, "auto", "auto"), LK.lay(x, eps, f, 1440, 1.0, "auto", "auto", "auto", SEED))
    b = RC.bank_of(text=TXT(leak=20))
    _need(ok and b["recipe"]["leak_as"] == "auto", "A1 'auto' is the film as it was")


def a2(LK):
    eps = LK.plan(1440, SEED, 20.0)
    kinds = lambda how: {LK.as_colour(e, how)["kind"] for e in eps}
    _need(kinds("flashes") == {"flash"} and kinds("glow") == {"glow"} and len(kinds("auto")) == 2, "A2 flashes / glow are said, auto is by chance (%s)" % sorted(kinds("auto")))
    e = [e for e in eps if LK.as_colour(e, "auto")["kind"] == "glow" or e["n"] > 12][0]
    on = lambda how, x, film: sum(1 for f in range(e["t"], e["t"] + e["n"]) if not np.array_equal(LK.lay(x, [e], f % 1440, 1440, 1.0, "white", film, how, SEED), x))
    old, fl = on("auto", GREY, "black and white"), on("flashes", GREY, "black and white")
    _need(fl < old and fl > 0, "A2 on black and white film 'flashes' lights fewer frames of the episode than the soft episode (%d of %d)" % (fl, old))


def a3(LK):
    b = RC.bank_of(text=TXT(leak="none", leak_as="standing glow", film="colour", leak_tone="amber"))
    fr = [RC.light(WARM, b, 1.0, SEED, f) for f in (0, 20, 48)]
    d = [f - WARM for f in fr]
    _need(all(x.max() > 0.02 for x in d), "A3 light in every frame with leak 'none'")
    _need(d[0][:, :8].mean() > 4 * max(d[0][:, 48:56].mean(), 1e-6) and d[0][:, -6:].max() < 0.1 * d[0][:, :8].mean(), "A3 strongest at the perforation side, a tenth at most at the far edge")   # AMENDED v1668: the measured falloff (v1667) has no end
    _need(not np.array_equal(fr[0], fr[1]) and np.array_equal(RC.light(WARM, b, 0.0, SEED, 0), WARM), "A3 it breathes; damage 0 gives the picture")


def a4(LK):
    js = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
    fj = json.loads(re.search(r"export const FRESH = (\{.*?\});", js).group(1)); lj = json.loads(re.search(r"export const LOOKS = (\{.*?\}\});", js).group(1))
    _need(tuple(RC.FRESH["leak_as"]) == tuple(LK.HOWS) and fj == RC.FRESH and lj == RC.LOOKS and '["leak_as", "light comes"' in js, "A4 FRESH and LOOKS: Python = browser, the row is there")
    _need(all(v.get("leak_as") in LK.HOWS for v in RC.LOOKS.values()), "A4 every look says how the light comes")
    r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "fresh", "--leak-as", "standing glow"], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    _need(r.returncode == 0 and '"leak_as":"standing glow"' in r.stdout and RC.bank_of(text=r.stdout.strip().splitlines()[-1])["recipe"]["leak_as"] == "standing glow", "A4 the console and the bank carry it")


def a5(LK):
    from PIL import Image
    import io
    b = RC.bank_of(text=TXT(leak="none", leak_as="standing glow", film="colour"))
    png, cols, frames, info = RC.preview_png(b, SEED, 64, 48, frames=12, cols=4, extra=True)
    a = np.asarray(Image.open(io.BytesIO(png)))
    rows = 3
    _need(info["leak"] is True and a[rows * 48:2 * rows * 48, :, 0].max() > 20 and a[2 * rows * 48:, :, 0].max() > 20, "A5 the preview sheet shows the standing glow")


def a6(LK):
    L = RC.LOOKS
    _need(L["super 8 home movie"]["leak_as"] == "standing glow" and L["super 8 home movie"]["leak"] == "none", "A6 super 8 home movie: a standing glow, no episodes")
    _need(L["orange dust"]["leak_tone"] == "amber" and L["orange dust"]["cadence"] == 12, "A6 orange dust: amber, 12 pictures in 24")
    _need(all(L[k]["leak_as"] == "flashes" for k in ("burnt leader", "super 8 violet", "orange dust", "worn black-and-white leader")), "A6 the leader looks come in flashes")


def mutations():
    QUIET[0] = True
    import ph_film_leak as REAL
    for name, patch, fn in (("no falloff", ("g = np.exp(-np.maximum(xs, 0.0) / STAND_FALL)[None, :]", "g = np.ones_like(xs)[None, :]"), a3),
                            ("how ignored on black and white", ('if col or how in ("flashes", "glow") else', "if col else"), a2)):
        n0 = len(_fails)
        M = load((patch,))
        keep = {k: getattr(REAL, k) for k in ("lay", "field_standing")}
        REAL.lay, REAL.field_standing = M.lay, M.field_standing          # the recipe reaches the leaks through the real module
        try:
            fn(M)
        finally:
            for k, v in keep.items():
                setattr(REAL, k, v)
        red = len(_fails) > n0
        del _fails[n0:]
        QUIET[0] = False
        _need(red, "M  mutation '%s' turns the guard red" % name)
        QUIET[0] = True
    QUIET[0] = False


if __name__ == "__main__":
    import ph_film_leak as LK
    for f in (a1, a2, a3, a4, a5, a6):
        f(LK)
    mutations()
    print("FAILED: " + "; ".join(_fails) if _fails else "PASS test_v1666_light_comes_as")
    sys.exit(1 if _fails else 0)

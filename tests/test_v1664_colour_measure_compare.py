"""v1664: colour film, stages F0 and F6 -- the colour measure of a clip in the pack, and a film of ours measured the
same way against the numbers of the clips the looks came from.

  C1  measure() on a made clip (black ground, violet flashes of 4 frames every 10 in the left third, every picture
      held twice): tone violet, light in flashes of 4 frames with 6 between, light sits left, 12 pictures in 24
  C2  hsv() is colorsys on random pixels
  C3  film(): a look with 18 pictures in 24 measures 18, one "as the clip" measures 24 (the ground drifts, so a held
      picture reads as held and a new one as new)
  C4  compare(): a measure against itself is within every bound; TARGETS belong to looks and carry what compare
      reads; target_line() says the clip's numbers
  C5  the consoles: `ph_film_colour.py targets` and `ph_film_profile.py colour targets` list the looks; the defect
      profile's report carries the colour line when the profile has the block
  M   mutations: HELD 1.0 -> C1 red; FLASH_MAX 0 -> C1 red; DRIFT 0 -> C3 red
"""
import colorsys, importlib.util, os, subprocess, sys, tempfile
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
    src = open(os.path.join(NODES, "ph_film_colour.py"), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("ph_film_colour_t", loader=None))
    m.__file__ = os.path.join(NODES, "ph_film_colour.py")
    m.__package__ = ""
    exec(compile(src, "ph_film_colour_t", "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1664_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC
SEED = 2094697661


def clip():
    H, W, n = 96, 128, 120
    col = np.array(colorsys.hsv_to_rgb(324 / 360.0, 0.46, 0.55), np.float32)
    F = np.zeros((n, H, W, 3), np.float32)
    for k in range(n):
        p = k // 2                                          # every picture held twice
        F[k, 80:90, (p * 5) % (W - 12):(p * 5) % (W - 12) + 12] = 0.5   # something that moves with the picture
        if p % 5 < 2:                                       # two pictures of light, three without
            F[k, :70, :W // 3] = col
    return F


def c1(FC):
    m = FC.measure(clip(), width=128, fps=24.0)
    e = m["episodes"]
    _need(m["tone"] == "violet", "C1 the tone is violet (%s, %s deg off)" % (m["tone"], m["tone_off_deg"]))
    _need(e["kind"] == "flashes" and e["frames"][1] == 4.0 and e["gap"][1] == 6.0, "C1 flashes of 4 frames, 6 between (%s)" % e)
    _need(m["light_from"]["left"] > 0.9, "C1 the light sits left (%s)" % m["light_from"])
    _need(abs(m["cadence"]["in_24_frames"] - 12.0) <= 1.0, "C1 12 pictures in 24 frames (%s)" % m["cadence"])


def c2(FC):
    rng = np.random.default_rng(5)
    x = rng.random((40, 1, 3)).astype(np.float32)
    h, s, v = FC.hsv(x)
    ok = True
    for i in range(40):
        a = colorsys.rgb_to_hsv(*[float(c) for c in x[i, 0]])
        ok &= abs((h[i, 0] - a[0] * 360 + 180) % 360 - 180) < 0.05 and abs(s[i, 0] - a[1]) < 1e-3 and abs(v[i, 0] - a[2]) < 1e-5
    _need(ok, "C2 hsv() is colorsys")


def c3(FC):
    T = lambda cad: RC.fresh_text(level="worn print", seed=SEED, gate="none", leak="none", slip="none", film="colour", cadence=cad)
    a = FC.measure(FC.film(T(18), 96, 128, 96), 96, width=128, fps=24.0)["cadence"]["in_24_frames"]
    b = FC.measure(FC.film(T("as the clip"), 96, 128, 96), 96, width=128, fps=24.0)["cadence"]["in_24_frames"]
    _need(abs(a - 18.0) <= 1.0 and abs(b - 24.0) <= 0.5, "C3 a film of 18 pictures in 24 measures %.1f, one as the clip %.1f" % (a, b))


def c4(FC):
    t = FC.TARGETS["burnt leader"]
    rows = FC.compare(t, t)
    _need(all(r[3] in (True, None) for r in rows) and sum(1 for r in rows if r[3]) >= 6, "C4 a measure against itself is within every bound")
    _need(set(FC.TARGETS) <= set(RC.LOOKS) and len(FC.TARGETS) >= 5, "C4 the targets belong to looks")
    ok = all(all(k in v for k in ("ramp", "tone", "episodes", "light_from", "cadence", "marks")) for v in FC.TARGETS.values())
    _need(ok and all("pictures in 24 frames" in FC.target_line(k) for k in FC.TARGETS) and FC.target_line("cyan burn") == "", "C4 the targets carry what compare reads; target_line() says them")
    _need("OFF" not in FC.report(rows) and "ok " in FC.report(rows), "C4 the report")


def c5(FC):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for f, args in (("ph_film_colour.py", ["targets"]), ("ph_film_profile.py", ["colour", "targets"])):
        r = subprocess.run([sys.executable, os.path.join(NODES, f)] + args, capture_output=True, text=True, env=env)
        _need(r.returncode == 0 and all(k in r.stdout for k in FC.TARGETS), "C5 %s %s lists the looks" % (f, " ".join(args)))
    import ph_film_profile as FP
    src = open(os.path.join(NODES, "ph_film_profile.py"), encoding="utf-8").read()
    _need('prof["colour"] = FC.measure(src' in src and "colour film: light" in src, "C5 the defect profile measures the colour and reports it")
    d = open(os.path.join(NODES, "ph_film_defects.py"), encoding="utf-8").read()
    _need("_mod_colour().target_line(" in d, "C5 the Defect Bank's report names the clip's numbers under a look")


def run(FC, which):
    for f in which:
        f(FC)


def mutations():
    QUIET[0] = True
    for name, patch, fn in (("HELD 1.0", ("HELD = 0.002", "HELD = 1.0"), c1), ("FLASH_MAX 0", ("FLASH_MAX = 5", "FLASH_MAX = 0"), c1),
                            ("DRIFT 0", ("DRIFT = 0.1", "DRIFT = 0.0"), c3)):
        n0 = len(_fails)
        fn(load((patch,)))
        red = len(_fails) > n0
        del _fails[n0:]
        QUIET[0] = False
        _need(red, "M  mutation '%s' turns the guard red" % name)
        QUIET[0] = True
    QUIET[0] = False


if __name__ == "__main__":
    FC = load()
    run(FC, (c1, c2, c3, c4, c5))
    mutations()
    print("FAILED: " + "; ".join(_fails) if _fails else "PASS test_v1664_colour_measure_compare")
    sys.exit(1 if _fails else 0)

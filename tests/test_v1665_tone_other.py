"""v1665: a clip without coloured leak light does not get a leak family's name.

  O1  a clip whose only colour is far from every family (a bright blue, hue 200): tone "other", tone_near names the nearest,
      tone_off_deg > NEAR; a clip in a family's own colours keeps the family
  O2  the defect profile's report says "none of the leak families (nearest: ..., N deg off)"
  O3  the Defect Bank's report lines reach the console at once (flush)
  M   mutation: NEAR 360 -> O1 red
"""
import colorsys, importlib.util, os, sys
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
    m.__file__ = os.path.join(NODES, "ph_film_colour.py"); m.__package__ = ""
    exec(compile(src, "ph_film_colour_t", "exec"), m.__dict__)
    return m


def clip(hue, sat, val):
    F = np.zeros((24, 48, 64, 3), np.float32)
    F[:, 8:40, 8:56] = colorsys.hsv_to_rgb(hue / 360.0, sat, val)
    return F


def o1(FC):
    g = FC.measure(clip(200, 0.6, 0.85), width=64, fps=24.0)
    v = FC.measure(clip(324, 0.46, 0.55), width=64, fps=24.0)
    _need(g["tone"] == "other" and g["tone_near"] in ("burn", "amber", "violet", "cyan") and g["tone_off_deg"] > FC.NEAR,
          "O1 bright blue is none of the families (%s, nearest %s, %s deg)" % (g["tone"], g["tone_near"], g["tone_off_deg"]))
    _need(v["tone"] == "violet" == v["tone_near"], "O1 violet stays violet")


def o2():
    import ph_film_profile as FP
    src = open(os.path.join(NODES, "ph_film_profile.py"), encoding="utf-8").read()
    _need('"none of the leak families" if c["tone"] == "other"' in src and "nearest: %s, %g deg off" in src, "O2 the report names it")


def o3():
    d = open(os.path.join(NODES, "ph_film_defects.py"), encoding="utf-8").read()
    _need(d.count('print("[PLS] " + txt.replace("\\n", " |"), flush=True)') == 5 and 'print("[PLS] " + txt.replace("\\n", " |"))' not in d, "O3 the five report prints flush")


if __name__ == "__main__":
    o1(load()); o2(); o3()
    QUIET[0] = True; n0 = len(_fails); o1(load((("NEAR = 30.0", "NEAR = 360.0"),))); red = len(_fails) > n0; del _fails[n0:]; QUIET[0] = False
    _need(red, "M  mutation 'NEAR 360' turns the guard red")
    print("FAILED: " + "; ".join(_fails) if _fails else "PASS test_v1665_tone_other")
    sys.exit(1 if _fails else 0)

"""v1610: the drawing back holds on a sparse clip too. v1608 drew scratch fields into every clip (clip B, a light
vertical clip without any: scratches 3.7 x, ink 4.9 x), let the scratch keep run to its limit where scratches last
one frame, drew the tramlines twice too bright and let dark specks grow into lakes (clip B: 10 of 18, v1607 13).

  R1  a clip without scratches: the field amount calibrates down to none
  R2  a clip whose scratches do not carry over: the keep stays at 1
  R3  (v1618) the line brightness factor is the fixed LINE_AMP, no longer tuned
  R4  no speck larger than the clip's 90th percentile of speck area
  M1  fields with the old step and floor (x0.33 per round, at least 0.02) -> R1 red
  M4  the area cap off -> R4 red
"""
import importlib.util, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def load(name, patch=None):
    src = open(os.path.join(NODES, "ph_film_profile.py"), encoding="utf-8").read()
    for old, new in (patch or []):
        assert old in src, old
        src = src.replace(old, new, 1)
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(NODES, "ph_film_profile.py")
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod


_src = open(os.path.join(HERE, "test_v1606_defect_profile.py"), encoding="utf-8").read().split('FP = load("plsv1606")')[0]
_ns = {"__file__": os.path.join(HERE, "test_v1606_defect_profile.py")}
exec(compile(_src, "v1606_clip", "exec"), _ns)

OLD_FIELDS = [("""        kf = float(np.clip((sc.get("ink", 0.0) + 1e-6) / (ms.get("ink", 0.0) + 1e-6), 0.1, 10.0))
        d["fields"] = 0.0 if thin else float(np.clip(d["fields"] * kf, 0.0, 30.0))   # v1610: a wider step, down to none --
        if d["fields"] < 0.03:                                      # a clip without fields starts at 1 too
            d["fields"] = 0.0""",
               """        d["fields"] = float(np.clip(d["fields"] * f(sc.get("ink", 0.0), ms.get("ink", 0.0)), 0.02, 30.0))"""),
              # v1616: with the thin-evidence rule of v1615 off as well -- it holds the fields at zero on its own
              ("SCRATCH_EVIDENCE = 20.0", "SCRATCH_EVIDENCE = 0.0")]
NO_CAP = [("""        hi = min(0.003, math.exp(ar["mu"] + 1.28 * ar["sigma"])) if ar else 0.003""", """        hi = 0.003""")]

FP = load("plsv1610")
sparse = _ns["clip"](scratches=False)
prof, _ = FP.measure(sparse, name="no scratches")


def fields_of(mod):
    return mod.calibrate(json.loads(json.dumps(prof)))


d = fields_of(FP)
_need(d["fields"] == 0.0, "R1 no scratches in the clip -> fields %.3f (none)" % d["fields"])
_need(prof["scratches"]["persist"] < 0.05 and d["scr_keep"] == 1.0,
      "R2 scratches do not carry over (%.3f) -> keep %.2f" % (prof["scratches"]["persist"], d["scr_keep"]))

full, _ = FP.measure(_ns["clip"](), name="full")


# AMENDED v1618: R3 / M3 retired. The line brightness is no longer tuned on a few frames (it was a throw of dice:
# clip B 1.67 / 2.08 / 3.0 over three seeds) -- it is the fixed LINE_AMP; tests/test_v1618_line_amp.py guards it.
_need(FP.calibrate(json.loads(json.dumps(full)))["line_amp"] == FP.LINE_AMP, "R3 the line brightness factor is LINE_AMP")


def biggest(mod):
    p = json.loads(json.dumps(full))
    p["specks"]["dark"]["area"] = {"mu": math.log(4.0 / (480 * 480)), "sigma": 2.2, "n": 500}
    p["draw"] = dict(mod.DRAW_DEFAULT)
    w = mod.World(p, 2, width=480, height=270)
    rng = np.random.default_rng(3)
    return max(w._speck(rng, p["specks"]["dark"], None)["area"] for _ in range(600))


cap = math.exp(math.log(4.0 / (480 * 480)) + 1.28 * 2.2) * 480 * 480
b = biggest(FP)
_need(b <= cap * 1.0001, "R4 biggest speck %.0f px <= the clip's 90th percentile %.0f px" % (b, cap))

m1 = fields_of(load("plsv1610m1", OLD_FIELDS))["fields"]
_need(m1 > 0.0, "M1 old field step and floor -> fields %.3f (R1 would fail)" % m1)
m4 = biggest(load("plsv1610m4", NO_CAP))
_need(m4 > cap * 1.0001, "M4 area cap off -> biggest speck %.0f px (R4 would fail)" % m4)
print("[test_v1610_profile_calibration] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)

"""v1615 (S5): the drawn damage closer to the clip. The lines were drawn too wide and all alike, scratches as a
carpet of short strokes, and the tuning ran up on noise where a clip holds next to no scratches.

  R1  measure() carries the local line width and slant, and the place of every line site
  R2  the local width is not above the column width (a slanted, wandering line smears its column profile)
  R3  the world draws lines thinner than the column width says where the local width is smaller
  R4  one soft frame before and after a line, not two (two doubled the time a place shows a line)
  R5  thin evidence: a clip with next to no scratches keeps scr_count 1, scr_keep 1, fields 0
  R6  a seed moves the measured places (no two seeds draw the lines in the same columns)
  M1  the thin-evidence rule taken out -> R5 red
"""
import importlib, os, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def load(name, patch=None):
    pkg = types.ModuleType(name)
    pkg.__path__ = [NODES]
    sys.modules[name] = pkg
    if patch:
        src = open(os.path.join(NODES, "ph_film_profile.py"), encoding="utf-8").read()
        for old, new in patch:
            assert old in src, old
            src = src.replace(old, new, 1)
        mod = types.ModuleType(name + ".ph_film_profile")
        mod.__package__ = name
        mod.__file__ = os.path.join(NODES, "ph_film_profile.py")
        sys.modules[name + ".ph_film_profile"] = mod
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)
        return mod
    return importlib.import_module(name + ".ph_film_profile")


FP = load("plsv1615")
_src = open(os.path.join(HERE, "test_v1606_defect_profile.py"), encoding="utf-8").read().split('FP = load("plsv1606")')[0]
_ns = {"__file__": os.path.join(HERE, "test_v1606_defect_profile.py")}
exec(compile(_src, "v1606_clip", "exec"), _ns)
prof, _ = FP.measure(_ns["clip"](), name="synthetic")
tl = prof["tramlines"]

print("R1 the profile carries local width, slant and places")
_need(isinstance(tl.get("local_fwhm_px"), dict) and tl["local_fwhm_px"].get("n", 0) > 0, "local_fwhm_px measured")
_need(isinstance(tl.get("slant"), dict) and tl["slant"].get("n", 0) > 0, "slant measured")
each = tl["sites"]["each"]
_need(bool(each) and all(len(e) == 5 and 0.0 <= e[4] <= 1.0 for e in each), "every site carries its place (0..1)")

print("R2 the local width is not above the column width")
_need(tl["local_fwhm_px"]["median"] <= tl["fwhm_px"]["median"] + 0.51,
      "local %.2f <= column %.2f" % (tl["local_fwhm_px"]["median"], tl["fwhm_px"]["median"]))

print("R3 the world follows the local width")
p2 = dict(prof, draw=dict(FP.DRAW_DEFAULT))
p2["tramlines"] = dict(tl, local_fwhm_px=dict(tl["local_fwhm_px"], median=0.5 * tl["fwhm_px"]["median"]))
W, H = prof["source"]["work_width"], prof["source"]["work_height"]
w_thin = FP.World(p2, 8, seed=3, width=W, height=H)
p3 = dict(p2, tramlines=dict(tl, local_fwhm_px=dict(tl["local_fwhm_px"], median=tl["fwhm_px"]["median"])))
w_full = FP.World(p3, 8, seed=3, width=W, height=H)
_need(abs(w_thin.fw_local - 0.5) < 0.02 and abs(w_full.fw_local - 1.0) < 0.02,
      "fw_local %.2f / %.2f" % (w_thin.fw_local, w_full.fw_local))

print("R4 one soft frame around a line")
f = FP._fade([0, 0, 0, 1, 1, 0, 0, 0])
_need(f[1] == 0.0 and f[6] == 0.0 and 0.0 < f[2] < 1.0 and 0.0 < f[5] < 1.0 and f[3] == 1.0, "fade %s" % list(np.round(f, 2)))

print("R5 thin evidence keeps the scratch factors")


def tuned(mod):
    q = dict(prof)
    q["scratches"] = dict(prof["scratches"], per_frame=0.2)
    return mod.calibrate(q, frames=4, rounds=1)


d = tuned(FP)
_need(d["scr_count"] == 1.0 and d["scr_keep"] == 1.0 and d["fields"] == 0.0,
      "scr_count %.2f scr_keep %.2f fields %.2f" % (d["scr_count"], d["scr_keep"], d["fields"]))

print("R6 a seed moves the places")
wa, wb = FP.World(p2, 8, seed=1, width=W, height=H), FP.World(p2, 8, seed=2, width=W, height=H)
_need((wa.x_off, wa.x_flip) != (wb.x_off, wb.x_flip), "seed 1 and seed 2 shift / mirror differently")

print("M1 the thin-evidence rule out -> R5 red")
M2 = load("plsv1615n", [("SCRATCH_EVIDENCE = 20.0", "SCRATCH_EVIDENCE = 0.0")])
dn = tuned(M2)
_need(not (dn["scr_count"] == 1.0 and dn["scr_keep"] == 1.0 and dn["fields"] == 0.0),
      "without the rule the factors move: %.2f %.2f %.2f" % (dn["scr_count"], dn["scr_keep"], dn["fields"]))

print("PASS" if not _fails else "FAIL %d" % len(_fails))
sys.exit(1 if _fails else 0)

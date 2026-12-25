"""v1618: the line brightness of a defect profile is not tuned on a few frames any more. Ten frames of a light clip
hold too few lines: over three seeds the tuned factor of clip B came out 1.67 / 2.08 / 3.0 (lines twice too bright in
v1616 / v1617). Measured over the whole clip both clips ask for the same factor -- LINE_AMP.

  A1  calibrate() returns line_amp == LINE_AMP, whatever the seed
  A2  the world draws with it: a line drawn from the calibrated profile is LINE_AMP times the plain one
  A3  the other factors are still tuned (the dict carries them all)
  M1  LINE_AMP changed -> A1 follows (the constant is the single source), DRAW_DEFAULT is not what is stored
"""
import importlib, os, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


pkg = types.ModuleType("plsv1618")
pkg.__path__ = [NODES]
sys.modules["plsv1618"] = pkg
FP = importlib.import_module("plsv1618.ph_film_profile")
_src = open(os.path.join(HERE, "test_v1606_defect_profile.py"), encoding="utf-8").read().split('FP = load("plsv1606")')[0]
_ns = {"__file__": os.path.join(HERE, "test_v1606_defect_profile.py")}
exec(compile(_src, "v1606_clip", "exec"), _ns)
prof, _ = FP.measure(_ns["clip"](), name="synthetic")

print("A1 the factor is LINE_AMP for every seed")
ds = [FP.calibrate(dict(prof), frames=4, rounds=1, seed=s) for s in (0, 1, 2)]
_need(all(d["line_amp"] == FP.LINE_AMP for d in ds), "line_amp %s" % [d["line_amp"] for d in ds])
_need(0.5 < FP.LINE_AMP < 1.0, "LINE_AMP %.2f below 1 (envelope, flicker and fade lift the drawn line)" % FP.LINE_AMP)

print("A2 the world draws with it")
W, H = prof["source"]["work_width"], prof["source"]["work_height"]


def lines_sum(draw):
    w = FP.World(dict(prof, draw=draw), 6, seed=4, width=W, height=H, weight={"scratches": 0.0, "specks_light": 0.0, "specks_dark": 0.0})
    return float(sum(np.asarray(l, np.float64).sum() for l, _ in w.layers(0, 6, False)))


plain = dict(FP.DRAW_DEFAULT)
a, b = lines_sum(dict(plain, line_amp=FP.LINE_AMP)), lines_sum(dict(plain, line_amp=1.0))
_need(b > 0 and abs(a / b - FP.LINE_AMP) < 0.03, "drawn lines %.3f of the plain ones" % (a / b if b else 0))

print("A3 the other factors are there")
_need(set(ds[0]) == set(FP.DRAW_DEFAULT), "draw keys %s" % sorted(ds[0]))

print("M1 the constant is the single source")
old = FP.LINE_AMP
FP.LINE_AMP = 0.5
_need(FP.calibrate(dict(prof), frames=4, rounds=1)["line_amp"] == 0.5, "LINE_AMP 0.5 -> stored 0.5")
FP.LINE_AMP = old

print("[test_v1618_line_amp] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)

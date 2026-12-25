# -*- coding: utf-8 -*-
"""v1696: a film thrown on a wall keeps its whole picture.

  F  the projected window: its top and bottom are a share of the height, the whole picture is laid into it
  K  every other window is as before
  H  FX Film's hair in the gate stands inside the lit window
  M  mutations
"""
import importlib
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nodes"))
GT = importlib.import_module("ph_film_gate")
FX = importlib.import_module("ph_fx_core")
R = importlib.import_module("ph_film_recipe")
fails = []


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


W, H = 672, 384                                             # a wide picture: 16 to 9 and a little
gp = GT.make(np.random.default_rng(7), "projected")
gr = GT.make(np.random.default_rng(7), "rounded gate")
S = gp["sides"]
b0 = GT.box(gp, W, H, rim=False)
b1 = GT.box(gp, W, H)
e = 0.625 * gp["soft"] * W
ok("F1 projected alone is a window the picture is laid into", GT.fits(gp) and not GT.fits(gr) and not GT.fits(None) and GT.FIT == ("projected",))
ok("F2 top and bottom are a share of the height, the sides of the width", abs(b0[1] - S["top"]["border"] * H) < 1e-6 and abs((H - b0[3]) - S["bottom"]["border"] * H) < 1e-6
   and abs(b0[0] - S["left"]["border"] * W) < 1e-6 and abs(b1[0] - (b0[0] - e)) < 1e-6 and abs(b1[3] - (b0[3] + e)) < 1e-6, (b0, b1))
m = GT.draw(gp, W, H)
mid = m[:, W // 2]
lit = np.where(mid > 0.5)[0]
ok("F3 the window is drawn where the box says", abs(lit[0] - b0[1]) < 0.03 * H and abs(lit[-1] - b0[3]) < 0.03 * H and (lit[-1] - lit[0]) / float(H) > 0.72, (int(lit[0]), int(lit[-1]), b0))
x = np.zeros((H, W, 3), np.float32)
x[int(0.08 * H):int(0.12 * H)] = 1.0                        # what stands near the picture's top edge (an ear's tip)
x[:, int(0.03 * W):int(0.06 * W)] = 1.0                     # ... and near its left edge


def kept(g=gp):
    y = GT.lay(x.copy(), g, 1.0, 0, 0)
    return float(y[: H // 2, W // 2].max()), float(y[H // 2, : W // 2].max())


k = kept()
ok("F4 what stands at the picture's edge is still in the picture", k[0] > 0.3 and k[1] > 0.3, k)
full = np.random.default_rng(1).random((H, W, 3)).astype(np.float32)
ok("F5 laid into the whole frame a picture is itself; into a box it is whole and nowhere else", float(np.abs(GT.into(full, (0, 0, W, H)) - full).max()) < 1e-5
   and float(GT.into(full, (100.0, 50.0, 400.0, 250.0))[:50].max()) == 0.0 and float(GT.into(full, (100.0, 50.0, 400.0, 250.0))[:, 400:].max()) == 0.0
   and abs(float(GT.into(full, (100.0, 50.0, 400.0, 250.0))[60:240, 110:390].mean()) - float(full.mean())) < 0.01)

# ---- K
GT._drawn.clear()
yr = GT.lay(full.copy(), gr, 1.0, 0, 0)
dx, dy = GT.stand(gr, 0, 0, 0)
ok("K1 every other window: the picture times the window, as before", float(np.abs(yr - full * GT.seen_at(gr, W, H, dx, dy)[..., None]).max()) < 1e-6)
br = GT.box(gr, W, H)
ok("K2 ... its border a share of the width all round", abs(br[1] - gr["sides"]["top"]["border"] * W) < 1e-6 and abs(br[0] - gr["sides"]["left"]["border"] * W) < 1e-6)

# ---- H
grey = np.full((H, W, 3), 0.5, np.float64)
hs_, hf_ = next((s, f) for s in range(2094697661, 2094697700) for f in range(0, 200, 10) if FX.gate_hair_mask(H, W, 1.0, f, s).any())
h0 = FX.gate_hair_lay(grey.copy(), 1.0, hf_, hs_)
h1 = FX.gate_hair_wall(H, W, 1.0, hf_, hs_, None, b0, b1)       # AMENDED v1713: rooted in the dark rim, laid by the window itself
out = np.ones((H, W), bool)
out[int(b1[1]):int(np.ceil(b1[3])), int(b1[0]):int(np.ceil(b1[2]))] = False
ok("H1 the hair stands inside the projected picture, nothing of it outside", float(np.abs(h0 - 0.5).max()) > 0.05 and float(h1.max()) > 0.05 and float(h1[out].max()) < 1e-9)
bank_p = {"gates": [{"made": gp}]}
ok("H2 only a projected window at full strength gives the box", R.window_box(bank_p, 1.0, W, H, 0, 0) is not None and R.window_box({"gates": [{"made": gr}]}, 1.0, W, H, 0, 0) is None
   and R.window_box(bank_p, 0.5, W, H, 0, 0) is None and R.window_box({}, 1.0, W, H, 0, 0) is None)


# ---- M
def mut(name, attr, val, check):
    old = getattr(GT, attr)
    setattr(GT, attr, val)
    GT._drawn.clear()
    try:
        bad = not check()
    except Exception:
        bad = True
    finally:
        setattr(GT, attr, old)
        GT._drawn.clear()
    ok("M  %s is caught" % name, bad)


mut("a projected window that cuts the picture off", "FIT", (), lambda: min(kept()) > 0.3)
mut("a picture that is not laid into the window", "into", lambda a, bx: a, lambda: float(GT.lay(full.copy(), gp, 1.0, 0, 0)[2:8, W // 2].max()) < 0.05 and min(kept()) > 0.3 and float(np.abs(GT.into(full, (100.0, 50.0, 400.0, 250.0))[:50]).max()) == 0.0)

print("FAILED: %s" % fails if fails else "PASS")

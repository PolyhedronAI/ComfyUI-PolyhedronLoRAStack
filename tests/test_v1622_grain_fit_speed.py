"""v1622: the grain fit after an import was slow and silent (3-6 min in the sandbox for a 1500 px scan): the shape
grid rendered dye clouds of 0.06 px -- thousands of clouds per pixel that look exactly like the smallest one that
can be told apart. Grid points below MIN_FIT_PX pixels are left out; the fit and the import print their stages.

  F1  a coarse scale (42 px/mm): the grid leaves out the sub-pixel cloud sizes, the fit stays the same
  F2  the fit prints a start, the stages and a done line; the import prints reading / measuring / fitting / saved
  F3  the button and the tooltip say: the whole frame, no crop
  M1  MIN_FIT_PX 0 (every grid point) -> F1 renders the full 7 x 7 grid
"""
import contextlib, io, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
import torch                             # noqa: E402
import ph_grain_profile as G             # noqa: E402
import ph_film_emulsion as E             # noqa: E402

torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def coarse_profile():
    """the stock Svema profile carried to 42 px per mm (a scan four times smaller)."""
    p = G.load(os.path.join(ROOT, "grain_profiles", "stock_Svema_BW.json"))
    p.pop("fit", None)
    p["source"] = dict(p["source"], px_per_mm=p["source"]["px_per_mm"] / 4.0)
    p["name"] = "coarse_test"
    return p


print("F1 the grid at a coarse scale")
grids = []
orig = G.render_patch


def counting(*a, **k):
    grids.append(1)
    return orig(*a, **k)


G.render_patch = counting
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    fit = G.fit_model(coarse_profile())
G.render_patch = orig
n_new = len(grids)
txt = buf.getvalue()
_need(n_new < 7 * 7, "%d renders (the full grid alone is 49)" % n_new)
_need(0.3 <= fit["grain_um"] <= 60 and fit["grain"] > 0, "a fit: grain_um %.2f, grain %.4f" % (fit["grain_um"], fit["grain"]))

print("F2 the console")
_need("Grain fit coarse_test: shape, a grid of" in txt and "done: grain_um" in txt and "strength" in txt,
      "start, stages, done")
src = open(os.path.join(NODES, "ph_grain_profile.py"), encoding="utf-8").read()
imp = src.split("def import_file(")[1].split("\ndef ")[0]
_need(all(s in imp for s in ("reading %s", "measuring %s", "fitting the film model", "saved %s")),
      "import: reading, measuring, fitting, saved")

print("F3 whole frame")
J = open(os.path.join(ROOT, "web", "js", "ph_film_emulsion.js"), encoding="utf-8").read()
tip = E.ULSFilmEmulsion.INPUT_TYPES()["required"]["grain_profile"][1]["tooltip"]
_need("whole frame, no crop" in J and "WHOLE film" in tip, "button and tooltip")

print("M1 every grid point -> the full grid")
old = G.MIN_FIT_PX
G.MIN_FIT_PX = 0.0
grids.clear()
G.render_patch = counting
with contextlib.redirect_stdout(io.StringIO()):
    G.fit_model(coarse_profile())
G.render_patch = orig
G.MIN_FIT_PX = old
_need(len(grids) >= 49 > n_new, "without the floor %d renders" % len(grids))

print("[test_v1622_grain_fit_speed] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)

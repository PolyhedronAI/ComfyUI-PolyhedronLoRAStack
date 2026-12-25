"""v1650: the made frame window reaches the picture in FX Film (found in the sandbox run of v1649: a recipe is laid by
its own path in FX Film, and the window was only laid on the scans' path -- gate 1 changed nothing).

  F1  FX Film itself, a film made fresh on its bank socket: gate 0 leaves the frame as without a window; gate 1 makes
      the border dark and leaves the middle; gate 0.5 half way; the report names the window
  F2  a recipe without a window: gate does nothing, and the report says so
  F3  ph_film_recipe.window: nothing at gate 0 or without a made window; the same frame the same result
  M   mutation: the recipe's path without the window -> F1 red
"""
import importlib, importlib.util, json, os, shutil, sys, tempfile, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


if not importlib.util.find_spec("torch"):
    print("  skip  (no torch)\nPASS test_v1650_window_in_fx_film")
    sys.exit(0)
import torch
tmp = tempfile.mkdtemp(prefix="pls1650_")
SEED = 2094697661
TXT = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "light wear", "seed": SEED, "fresh": True}, **k))


def pack(pk, patch=()):
    for m in (pk, pk + ".nodes"):
        q = types.ModuleType(m)
        q.__path__ = [ROOT if m == pk else NODES]
        sys.modules[m] = q
    importlib.import_module(pk + ".nodes.ph_userdata").user_root = lambda: tmp
    if patch:
        src = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
        for a, b in patch:
            assert src.count(a) == 1, a
            src = src.replace(a, b)
        m = types.ModuleType(pk + ".nodes.ph_fx_nodes")
        m.__file__ = os.path.join(NODES, "ph_fx_nodes.py"); m.__package__ = pk + ".nodes"
        sys.modules[pk + ".nodes.ph_fx_nodes"] = m
        exec(compile(src, "ph_fx_nodes", "exec"), m.__dict__)
    return importlib.import_module(pk + ".nodes.ph_fx_nodes"), importlib.import_module(pk + ".nodes.ph_film_recipe")


def run(FXN, R, f23=True):
    it = FXN.ULSFXFilm.INPUT_TYPES()["required"]
    base = {k: v[1]["default"] if len(v) > 1 and "default" in v[1] else v[0][0] for k, v in it.items() if k != "image"}
    img = torch.full((6, 135, 240, 3), 0.6)

    def film(**kw):
        q = FXN.ULSFXFilm().apply(img, **dict(base, damage=0.0, **kw))["result"]
        return q[0].numpy(), q[1]
    b = R.bank_of(text=TXT())
    off, r0 = film(bank=b, gate=0.0)
    bare, _ = film(bank=dict(b, gates=[]), gate=1.0)
    on, r1 = film(bank=b, gate=1.0)
    half, _ = film(bank=b, gate=0.5)
    _need(np.array_equal(off, bare), "F1 gate 0: the frame as without a window")
    edge, mid = float(on[:, 67, 0].mean()), float(on[:, 67, 120].mean())
    _need(edge < 0.12 and abs(mid - float(off[:, 67, 120].mean())) < 0.02 and abs(float(half[:, 67, 0].mean()) - (edge + float(off[:, 67, 0].mean())) / 2) < 0.02,
          "F1 gate 1: the border dark (%.2f), the middle stays (%.2f); gate 0.5 half way" % (edge, mid))
    _need("frame window: " in r1 and "gate 1.00" in r1 and "raise gate to see it" in r0, "F1 the report names the window")
    if not f23:
        return
    lib = R.bank_of(text=TXT(gate="none"))
    a, ra = film(bank=lib, gate=1.0)
    c, rc = film(bank=lib, gate=0.0)
    _need(np.array_equal(a, c) and "brings none" in ra and "frame window" not in rc, "F2 a recipe without a window: gate does nothing, and the report says so")
    x = np.full((90, 160, 3), 0.6, np.float32)
    _need(R.window(x, b, 0.0, SEED, 3) is x and R.window(x, lib, 1.0, SEED, 3) is x and np.array_equal(R.window(x, b, 1.0, SEED, 3), R.window(x, b, 1.0, SEED, 3))
          and float(R.window(x, b, 1.0, SEED, 3)[45, 0].mean()) < 0.12, "F3 window(): nothing at gate 0 or without a made window; the same frame the same result")


run(*pack("plsn1650"))
base = list(_fails)
QUIET[0] = True
_fails.clear()
try:
    # AMENDED v1651: the recipe's path now lays the light leaks before the window
    # AMENDED v1652: and the slip; the window is the path's last line
    run(*pack("plsm1650", [("return _RC.window(y, recipe, rg, rs, frame, rl)", "return y")]), f23=False)
except Exception as e:
    _fails.append("raised %s" % e)
print(("  ok    " if _fails else "  FAIL  ") + "M the recipe's path without the window -> red")
if not _fails:
    base.append("M")
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1650_window_in_fx_film")
sys.exit(1 if base else 0)

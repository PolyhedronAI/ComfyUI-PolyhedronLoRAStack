"""v1614 (S1): ONE source of dirt in FX Film. With a measured profile the synthetic dust and scratches are off --
in v1611-v1613 both were laid on and the dirt doubled. Without a profile nothing changes.

  S1  with a profile (bank socket) dust and scratches do not act: dust 1 / scratches 1 = dust 0 / scratches 0
  S2  the profile itself acts (differs from the plain picture), the report says so
  S3  without a profile dust acts as before; with defect_bank 'profile: missing' and defects 0 dust is off too
  S4  the pane: damageSource, syncSource (three field sets), the preview zeroes dust and scratches with a profile
  M1  the zeroing taken out -> S1 red
"""
import importlib, os, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def pack(name, patch=None):
    pkg = types.ModuleType(name)
    pkg.__path__ = [NODES]
    sys.modules[name] = pkg
    if patch:
        src = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
        for old, new in patch:
            assert old in src, old
            src = src.replace(old, new, 1)
        mod = types.ModuleType(name + ".ph_fx_nodes")
        mod.__package__ = name
        mod.__file__ = os.path.join(NODES, "ph_fx_nodes.py")
        sys.modules[name + ".ph_fx_nodes"] = mod
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return (importlib.import_module(name + ".ph_fx_nodes"), importlib.import_module(name + ".ph_fx_core"),
            importlib.import_module(name + ".ph_film_profile"), importlib.import_module(name + ".ph_film_defects"))


FXN, FX, FP, FD = pack("plsn1614")
sys.path.insert(0, HERE)
_src = open(os.path.join(HERE, "test_v1606_defect_profile.py"), encoding="utf-8").read().split('FP = load("plsv1606")')[0]
_ns = {"__file__": os.path.join(HERE, "test_v1606_defect_profile.py")}
exec(compile(_src, "v1606_clip", "exec"), _ns)
prof, _ = FP.measure(_ns["clip"](), name="synthetic")
prof["draw"] = dict(FP.DRAW_DEFAULT)
bank = {"kind": FD.BANK_KIND, "version": FD.BANK_VERSION, "scan_width": 480, "sprites": [], "gates": [], "profile": prof}
it = FXN.ULSFXFilm.INPUT_TYPES()
fdef = {k: (v[1]["default"] if len(v) > 1 and "default" in v[1] else v[0][0]) for k, v in it["required"].items()
        if k not in ("image", "preset")}
flat = np.full((2, 135, 240, 3), 0.5, np.float32)


def run(mod, **kw):
    FD._PLAY.clear()
    out = mod.ULSFXFilm().apply(flat, FX.P_CUSTOM, **dict(fdef, **kw))
    return np.asarray(out["result"][0]), out["result"][1]


a, rep = run(FXN, bank=bank, defects=1.0, dust=1.0, scratches=1.0)
b, _ = run(FXN, bank=bank, defects=1.0, dust=0.0, scratches=0.0)
plain, _ = run(FXN)
_need(np.array_equal(a, b), "S1 with a profile dust 1 / scratches 1 = dust 0 / scratches 0")
_need(not np.array_equal(a, plain) and "the one source of dirt" in rep, "S2 the profile acts and the report names it the one source")
d1, _ = run(FXN, dust=1.0)
m0, _ = run(FXN, defect_bank="profile: missing", dust=1.0)
_need(not np.array_equal(d1, plain) and np.array_equal(m0, plain), "S3 no profile: dust acts; a profile chosen: dust off")
js = open(os.path.join(ROOT, "web", "js", "ph_fx.js"), encoding="utf-8").read()
_need("export function damageSource(node)" in js and "export function syncSource(node)" in js
      and 'lockOne(W(node, f), true, "off with a profile")' in js and 'lockOne(W(node, f), true, "profiles only")' in js
      and 'lockOne(W(node, f), true, "needs a bank or profile")' in js
      and '(damageSource(node) === "profile" || damageSource(node) === "recipe")) { st.dust = 0; st.scratches = 0; }' in js,
      "S4 the pane knows the source, greys the three field sets, zeroes dust and scratches in the preview")
M1 = pack("plsn1614m1", [('off = {"dust": 0.0, "scratches": 0.0} if prof_src or recipe is not None else {}', "off = {}")])[0]
ma, _ = run(M1, bank=bank, defects=1.0, dust=1.0, scratches=1.0)
_need(not np.array_equal(ma, b), "M1 zeroing out -> dust and scratches double the profile (S1 would fail)")
print("[test_v1614_one_dirt_source] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)

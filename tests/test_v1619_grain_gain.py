"""v1619: grain_gain in Film Emulsion. A preset or grain profile takes the `grain` field, so with one the strength
could only be moved through the development -- contrast and grain size with it. Field run r23: `grain` x1.5 with
the profile Kodak_TriX_pack rendered the same grain to the fourth decimal.

  G1  the widget is appended (WIDGET_ORDER, INPUT_TYPES, baseline line), default 1, 0 .. GAIN_MAX
  G2  gain 1 changes nothing: the same picture as without the widget (old workflows)
  G3  the node renders gain 1.5 half as strong again, gain 0 without grain; the report says what was done
  G4  it works on top of profile and development: fitted strength x development x gain squared (the picture's
      grain goes with the root of the strength, so gain 1.5 is half as strong again on the picture)
  G5  the result stays inside the strength range (0.6)
  M1  the gain step taken out of apply -> G3 red
"""
import os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
import torch                             # noqa: E402
import ph_film_emulsion as E             # noqa: E402

torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


print("G1 the widget")
it = E.ULSFilmEmulsion.INPUT_TYPES()["required"]
base = [l for l in open([os.path.join(ROOT, f) for f in os.listdir(ROOT) if f.startswith("WIDGET_ORDER_baseline_v")][0],
                        encoding="utf-8").read().splitlines() if l.startswith("ULSFilmEmulsion\t")]
_need(E.WIDGET_ORDER[-1] == "grain_gain" and list(it)[-1] == "grain_gain" and base and base[0].endswith(",grain_profile,grain_gain"),
      "appended last, in the baseline line")
o = it["grain_gain"][1]
_need(it["grain_gain"][0] == "FLOAT" and o["default"] == 1.0 and o["min"] == 0.0 and o["max"] == E.GAIN_MAX
      and "display" not in o, "a number field like the others: default 1, 0 .. %g" % E.GAIN_MAX)

grey = torch.full((1, 160, 240, 3), 0.5)
W0 = {k: v for k, v in dict(E.DEFAULTS, grain=0.05, resolution_lpmm=0.0, halation=0.0, film=E.FILMS[1] if len(E.FILMS) > 1 else E.FILMS[0],
                            seed=2094697661).items() if k != "preset"}


def run(mod, **kw):
    out = mod.ULSFilmEmulsion().apply(grey, mod.P_CUSTOM, **dict(W0, **kw))
    res = out["result"] if isinstance(out, dict) else out
    return res[0], res[1]


def sd(img):
    return float((img - img.mean()).std())


print("G2 gain 1 = as before")
a, _ = run(E)
b, _ = run(E, grain_gain=1.0)
wo = dict(W0)
wo.pop("grain_gain", None)
c = E.ULSFilmEmulsion().apply(grey, E.P_CUSTOM, **wo)
c = (c["result"] if isinstance(c, dict) else c)[0]
_need(torch.equal(a, b) and torch.equal(a, c), "the same picture with gain 1 and without the widget")

print("G3 the node renders it")
h, rep = run(E, grain_gain=1.5)
z, _ = run(E, grain_gain=0.0)
r = sd(h) / max(sd(a), 1e-9)
_need(1.4 < r < 1.6, "gain 1.5 -> grain x%.2f on the picture" % r)
h2, _ = run(E, grain_gain=2.0)
r2 = sd(h2) / max(sd(a), 1e-9)
_need(1.85 < r2 < 2.15, "gain 2 -> grain x%.2f on the picture" % r2)
_need(sd(z) < 0.05 * sd(a), "gain 0 -> no grain (%.5f against %.5f)" % (sd(z), sd(a)))
_need("grain_gain x1.50" in rep, "the report names it")

print("G4 on top of profile and development")
st = E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS, grain=0.3, development="push +1 stop", grain_gain=1.5))
st = E.apply_profile(st, {"grain": 0.02, "grain_um": 6.0})
st = E.apply_gain(E.apply_development(st))
_need(abs(st["grain"] - 0.02 * E.DEVELOPMENTS["push +1 stop"]["grain"] * 1.5 ** 2) < 1e-9 and abs(st["grain_um"] - 6.0 * 1.12) < 1e-9,
      "strength %.4f = fitted 0.02 x push 1.25 x gain 1.5 squared, the size untouched by the gain" % st["grain"])

print("G5 inside the range")
st = E.apply_gain(dict(E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS, grain=0.5, grain_gain=4.0))))
_need(st["grain"] == 0.6, "0.5 with gain 4 -> %.2f" % st["grain"])
_need(E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS, grain_gain=99))["grain_gain"] == E.GAIN_MAX, "the widget value is held at GAIN_MAX")

print("M1 the gain step out -> G3 red")
src = open(os.path.join(NODES, "ph_film_emulsion.py"), encoding="utf-8").read()
old = "        st = apply_gain(st, prof_log)\n"
assert src.count(old) == 1
M = types.ModuleType("ph_film_emulsion_m1")
M.__file__ = os.path.join(NODES, "ph_film_emulsion.py")
exec(compile(src.replace(old, ""), M.__file__, "exec"), M.__dict__)
hm, _ = run(M, grain_gain=1.5)
am, _ = run(M)
rm = sd(hm) / max(sd(am), 1e-9)
_need(not (1.4 < rm < 1.6), "without the step gain 1.5 renders x%.2f" % rm)

print("[test_v1619_grain_gain] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)

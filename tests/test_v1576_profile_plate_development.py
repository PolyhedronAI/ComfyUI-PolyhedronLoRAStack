#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1576 -- Film Emulsion reads grain profiles, lays scanned plates, knows the development.

THE ASK (Frank, 12.12.): scanned grain as data AND as picture input; film stock x developer; "decide the best way
for everything". Line K stages K2 (profile drives the model), K4 (scanned plate build), K5 (development, acutance).

  F1  widgets appended: development, acutance, grain_profile (WIDGET_ORDER, baseline line, INPUT_TYPES); optional
      inputs profile + grain_plate; BUILDS[2] = scanned plate; defaults standard / 0 / none; with them the render is
      v1574's bit for bit (the emulsion_frame fingerprint of test_v1575 C1)
  F2  fit: a profile measured from the model's own render (known settings) is fitted back -- the fit reproduces the
      grain: its shape at least as close as the known settings rendered again, its strength within 6 % (AMENDED
      v1680: cloud size and scan blur trade against each other, grain_um alone is not asked back within 1.4)
  F3  fitted() caches: the fit is written into the profile file and read back without a new fit
  F4  scanned plate: the mean of the picture stays (< 0.004), every frame its own placement (grain correlation
      between frames < 0.3), grain 0.2 = twice grain 0.1 (+-10 %), the grain thins out in the deep shadow
      (std at L 0.05 < 0.45 x at L 0.5), a profile alone lays its synthetic plate (strength within 12 %), neither
      -> three dye layers with a report line
      the plate build takes a profile without a fit; the synthetic plate's strength follows the picture's scale
  F5  development: push +2 = grain_um x1.25, grain x1.5, clumping +0.3, contrast +0.25; the tone bend keeps 0 and
      1 and steepens the mid tones; acutance makes a seam at an edge (overshoot); standard = identity
  F6  a connected profile takes the grain fields over the preset's (the report names its values)
  F7  the route /uls/grain/profile is registered; JS PROFILE_FIELDS == Python; JS re-applies on preset,
      development and grain_profile; grain_profile always validates (a profile saved after the node list)

MUTATIONS (must turn the run red), run 12.12. on v1576:
  Y1 development ignores the grain multiplier       -> F5
  Y2 scanned plate: the same placement every frame  -> F4
  Y3 no grain curve in the scanned plate            -> F4
  Y4 fitted() does not write the cache              -> F3

Script-style: exit 0 = pass.
"""
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "nodes"))
import numpy as np                       # noqa: E402
import torch                             # noqa: E402
import ph_film_emulsion as E             # noqa: E402
import ph_grain_profile as G             # noqa: E402

torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
CPU = torch.device("cpu")
_fails = []


def _need(cond, msg):
    if not cond:
        _fails.append(msg)
    print(("  ok    " if cond else "  FAIL  ") + msg)


# F1
base_line = [l for l in open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v415.txt"), encoding="utf-8")
             if l.startswith("ULSFilmEmulsion\t")]
it = E.ULSFilmEmulsion.INPUT_TYPES()
# AMENDED v1619: grain_gain appended after them
_need(E.WIDGET_ORDER[-4:-1] == ["development", "acutance", "grain_profile"] and base_line
      and ",clumping,development,acutance,grain_profile" in base_line[0]
      and list(it["required"].keys())[1:] == E.WIDGET_ORDER
      and "profile" in it["optional"] and "grain_plate" in it["optional"] and "scanned plate" in E.BUILDS[2]
      and E.DEFAULTS["development"] == E.DEVELOPMENT_NAMES[0] and E.DEFAULTS["acutance"] == 0.0
      and E.DEFAULTS["grain_profile"] == E.P_NONE, "F1 three widgets appended, two optional inputs, third build")
y = torch.linspace(0.02, 0.98, 96).view(-1, 1).repeat(1, 80)
pic = torch.stack([y, y * 0.7 + 0.1, 1 - y], -1)
st = E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS, grain_um=4.0, grain=0.1, resolution_lpmm=20.0, scan_um=6.0))
fp = float(E.emulsion_frame(pic, E.apply_development(st), 31, CPU).double().sum())
_need(abs(fp - 11136.082174398) < 1e-4, "F1 standard development + acutance 0 = v1574 (fingerprint %.6f)" % fp)

# F2 fit
ppm = 100.0
known = {"grain_um": 4.0, "grain": 0.08, "size_variation": 0.4, "clumping": 0.0, "scan_um": 3.0, "colour_grain": 0.0}
src = G.render_patch(known, ppm, 0.5, side=512, seed=5, bw=True)
prof = G.extract_plate(src, ppm, {"format": "test"})
fit = G.fit_model(prof)
chk = G.extract_plate(G.render_patch(fit, ppm, 0.5, side=512, seed=77, bw=True), ppm, {})
s_err = abs(chk["strength"] / prof["strength"] - 1.0)
# AMENDED v1680: F2 asked for grain_um within 1.4 of the known 4.0 and was red since the shape grid of v1621 (found at
# the cold start of v1622). Measured 23.12.2026: cloud size and scan blur trade against each other -- the KNOWN settings
# themselves, rendered again, stand 0.124 off the profile (another seed, the patch's own noise), the fit's 6.6 um / 1.8 um
# stand 0.114 off: it reproduces the spectrum better than the truth does. grain_um alone cannot be told from the
# spectrum at that precision; what a fit must do is reproduce the grain: shape as close as the known settings, strength.
e_true = G._shape_err(prof, G.extract_plate(G.render_patch(known, ppm, 0.5, bw=True), ppm, {}))
_need(0.5 <= fit["grain_um"] / 4.0 <= 2.0 and s_err < 0.06 and fit["shape_error"] <= e_true + 0.02 and fit["shape_error"] < 0.25,
      "F2 the fit reproduces the grain as well as the known settings do (shape %.3f, known %.3f; strength %.1f %% off; grain_um %.2f for 4.0, %d renders)"
      % (fit["shape_error"], e_true, 100 * s_err, fit["grain_um"], fit["evals"]))

# F3 cache
prof["kind"] = G.PROFILE_KIND
prof["version"] = 1
td = tempfile.mkdtemp()
pj = G.save(prof, td, "cache_test")
p2 = G.load(pj)
p2["fit"] = dict(fit)
calls = [0]
_orig = G.fit_model
def _count(p, log=None):
    calls[0] += 1
    return _orig(p, log)
G.fit_model = _count
p3 = G.load(pj)
p3.pop("fit", None)
G.fitted(p3, pj)
first = calls[0]
G.fitted(G.load(pj), pj)
G.fit_model = _orig
_need(first == 1 and calls[0] == 1 and isinstance(G.load(pj).get("fit"), dict),
      "F3 the fit is cached in the profile file (fits run: %d)" % calls[0])

node = E.ULSFilmEmulsion()
# F4 scanned plate
plate_prof = {"kind": G.PROFILE_KIND, "version": 1, "source": {"px_per_mm": 50.0}, "bw": True, "strength": 0.04,
              "ref_level": 0.5, "spectrum": prof["spectrum"], "colour": {"cov": np.eye(3).tolist()}, "curve": None}
plate_img = (0.5 + G.synth(plate_prof, 600, 900, 50.0, seed=3)[0]).clamp(0, 1)
grey = torch.full((240, 360, 3), 0.5)
s4 = E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS, build=E.BUILDS[2], grain=0.1, resolution_lpmm=0.0, halation=0.0))
s4 = E.apply_development(s4)
s4["_plate"] = plate_img
f1 = E.emulsion_frame(grey, s4, 1, CPU)
f2 = E.emulsion_frame(grey, s4, 2, CPU)
g1, g2 = (f1 - 0.5)[..., 1].flatten(), (f2 - 0.5)[..., 1].flatten()
corr = float(torch.corrcoef(torch.stack([g1, g2]))[0, 1])
mean_d = abs(float(f1.mean()) - 0.5)
f3 = E.emulsion_frame(grey, dict(s4, grain=0.2), 1, CPU)
ratio = float((f3 - 0.5).std() / (f1 - 0.5).std())
dark = torch.full((240, 360, 3), 0.05)
fd = E.emulsion_frame(dark, s4, 1, CPU)
shadow = float((fd - fd.mean()).std() / (f1 - 0.5).std())
_need(mean_d < 0.004 and corr < 0.3 and 1.8 <= ratio <= 2.2 and shadow < 0.45,
      "F4 plate: mean %.4f, frame-to-frame corr %.2f, grain 0.2/0.1 = %.2f, shadow %.2f" % (mean_d, corr, ratio, shadow))
s5 = dict(s4)
s5.pop("_plate")
s5["_profile"] = plate_prof
ppm5 = E.px_per_mm(240, 360, s5["format"])
f5 = E.emulsion_frame(grey, s5, 4, CPU)
want = float(G.synth(plate_prof, 240, 360, ppm5, seed=4, match_scale=True)[0][..., 1].std())
got = float((f5 - 0.5)[..., 1].std())
sk = G.scale_factor(plate_prof, ppm5)
_need(abs(got / want - 1.0) < 0.12 and sk < 1.0 and G.scale_factor(plate_prof, 200.0) == 1.0,
      "F4 a profile alone lays its synthetic plate (std %.4f vs %.4f), scaled to the picture (x%.2f)" % (got, want, sk))
_, rep5 = node.apply(grey[None], E.P_CUSTOM, profile=dict(plate_prof, name="plate_only"),
                     **{k: v for k, v in dict(E.DEFAULTS, build=E.BUILDS[2]).items() if k != "preset"})
_need("synthetic plate" in rep5 and "fitted" not in rep5, "F4 the plate build takes the profile without a fit")
node = E.ULSFilmEmulsion()
w = dict(E.DEFAULTS, build=E.BUILDS[2])
w.pop("preset", None)
_, rep = node.apply(grey[None], E.P_CUSTOM, **{k: v for k, v in w.items()})
_need("no grain_plate and no profile" in rep, "F4 neither plate nor profile -> three dye layers, said in the report")

# F5 development
sp = E.apply_development(dict(E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS, grain_um=4.0, grain=0.1, clumping=0.1)),
                              development="push +2 stops"))
_need(abs(sp["grain_um"] - 5.0) < 1e-6 and abs(sp["grain"] - 0.15) < 1e-6 and abs(sp["clumping"] - 0.4) < 1e-6
      and abs(sp["_contrast"] - 0.25) < 1e-6, "F5 push +2: grain_um x1.25, grain x1.5, clumping +0.3, contrast +0.25")
ramp = torch.linspace(0, 1, 101).view(1, -1, 1).repeat(4, 1, 3)
tb = E.tone_and_edges(ramp, {"_contrast": 0.25, "acutance": 0.0}, 50.0)
slope = float((tb[0, 55, 0] - tb[0, 45, 0]) / 0.1)
_need(abs(float(tb[0, 0, 0])) < 1e-6 and abs(float(tb[0, -1, 0]) - 1.0) < 1e-6 and slope > 1.15,
      "F5 the tone bend keeps 0 and 1, mid slope %.2f" % slope)
step = torch.zeros((40, 200, 3)) + 0.3
step[:, 100:] = 0.7
ac = E.tone_and_edges(step, {"_contrast": 0.0, "acutance": 0.8}, 100.0)
_need(float(ac[20, 100:110, 0].max()) > 0.72 and float(ac[20, 90:100, 0].min()) < 0.28,
      "F5 acutance: a seam at the edge (%.3f / %.3f)" % (float(ac[20, 100:110, 0].max()), float(ac[20, 90:100, 0].min())))
ss = E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS))
_need({k: v for k, v in E.apply_development(ss).items() if k != "_contrast"} == ss
      and E.apply_development(ss)["_contrast"] == 0.0, "F5 standard development = identity")

# F6 profile over preset
pp = dict(plate_prof, fit=dict(grain_um=7.7, grain=0.21, size_variation=0.3, clumping=0.4, colour_grain=0.0,
                                scan_um=2.2, film="black and white", fit_version=G.FIT_VERSION, px_per_mm=50.0))
w = dict(E.DEFAULTS)
w.pop("preset", None)
_, rep6 = node.apply(torch.full((1, 120, 180, 3), 0.5), E.PRESET_NAMES[1], profile=pp, **w)
_need("grain_um 7.70" in rep6 and "clumping 0.40" in rep6, "F6 a connected profile takes the grain fields")

# F7 route, JS, validation
routes = open(os.path.join(ROOT, "nodes", "ph_film_routes.py"), encoding="utf-8").read()   # public build: the film routes live in ph_film_routes.py
js = open(os.path.join(ROOT, "web", "js", "ph_film_emulsion.js"), encoding="utf-8").read()
m = re.search(r"export const PROFILE_FIELDS = (\[.*?\]);", js)
_need('"/uls/grain/profile", handle_grain_profile_get' in routes and bool(m)
      and json.loads(m.group(1)) == E.PROFILE_FIELDS
      and '["preset", "development", "grain_profile"]' in js,
      "F7 route registered, JS PROFILE_FIELDS == Python, JS follows preset / development / grain_profile")
_need(E.ULSFilmEmulsion.VALIDATE_INPUTS(grain_profile="saved_later") is True
      and E.ULSFilmEmulsion._profile_names()[0] == E.P_NONE, "F7 grain_profile validates, 'none' first")

print("FAIL" if _fails else "PASS", "test_v1576_profile_plate_development")
sys.exit(1 if _fails else 0)

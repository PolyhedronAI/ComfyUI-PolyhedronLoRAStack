#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1575 -- Film Emulsion clumping (fine grain to big clumps) + grain profiles (Grain Extract).

THE ASK (Frank, 12.12.): a control from very fine grain to big grain clumps; grain taken from scanned plates,
analogue photos and videos and kept locally as a profile. THE TRAP (v1573, measured): Cox clumps came out
lighter and blotchy -- clustered clouds overlap more, cover less.

  C1  clumping 0 is v1574 bit for bit (fingerprints of render_layer, the dye path and emulsion_frame, taken
      from the v1574 module on 12.12.)
  C2  clumped clouds keep the mean: flat fields 0.03 / 0.15 / 0.4 / 0.92, clump 0.5 and 1, 6 seeds each,
      |bias| < 0.001 + 3 standard errors; the same for every layer of the dye path
  C3  clumping changes the structure, not the strength: grain std at clump 1 within 0.85..1.3 x clump 0
  C4  the structure grows with clumping: the coarse share of the grain (std after a 4 px blur) 0 < 0.5 < 1
  C3b/C4b (AMENDED v1576) the same at the field scale: 0.26 px clouds (Frank's PH_100805), strength within
      0.85..1.2, the coarse share (2 px blur) grows by > 0.12
  C5  no light rim: the outer 6 px and the interior differ by < 0.03 at clump 1 (without the fix: +0.138)
  C6  `clumping` appended after `build` (WIDGET_ORDER, baseline line, INPUT_TYPES), every preset carries it,
      JS FIELDS / PRESETS == Python
  P1  plate: a synthetic plate with a known spectrum, strength and colour comes back -- spectrum log-RMS
      < 0.25 over the band, strength within 5 %, colour correlation within 0.05; the frequency axis is in
      cycles per mm (the same plate read as another format shifts it by the scale ratio)
  P2  photo: a picture with flat areas at several levels and a known grain-over-brightness curve -- the curve
      comes back within 15 % at every measured level
  P3  video: 6 frames, new grain each, a 3 px global shift and a moving square -- strength within 5 %, the
      square masked out, the shift found
  P4  files: save -> load round trip, names reduced to [A-Za-z0-9_-], validate() refuses foreign / broken
      JSON; profiles go to user/polyhedron/grain_profiles, never into the pack
  P5  ULSGrainExtract registered (__init__, NODE_IDS baseline), auto mode picks plate / photo / video

MUTATIONS (must turn the run red), run 12.12. on v1575:
  X1 no clouds beyond the edge for clumps        -> C5 (C2)
  X2 no strength compensation for clumps         -> C3
  X3 dye path takes the Poisson strengths         -> C2
  X4 spectrum axis in cycles per px               -> P1
  X5 video residual without the n/(n-1) correction -> P3

Script-style: exit 0 = pass.
"""
import json
import math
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
import ph_userdata as U                  # noqa: E402

torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
CPU = torch.device("cpu")
_fails = []


def _need(cond, msg):
    if not cond:
        _fails.append(msg)
    print(("  ok    " if cond else "  FAIL  ") + msg)


# C1 -- clump 0 == v1574
y = torch.linspace(0.02, 0.98, 96).view(-1, 1).repeat(1, 80)
o = E.render_layer(y, 1.7, 0.12, 0.4, 0.8, 31, 0)
d = torch.stack([y * 0.9 + 0.05, y, (1 - y) * 0.8 + 0.1], -1)
od = E.render_layer(d.min(-1).values.contiguous(), 1.7, 0.12, 0.4, 0.8, 31, 0, dyes=d)
pic = torch.stack([y, y * 0.7 + 0.1, 1 - y], -1)
st = E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS, grain_um=4.0, grain=0.1, resolution_lpmm=20.0, scan_um=6.0))
of = E.emulsion_frame(pic, st, 31, CPU)
fp = (float(o.double().sum()), float(od.double().sum()), float(of.double().sum()))
ref = (3841.443273354, 11590.239917144, 11136.082174398)
_need(all(abs(a - b) < 1e-5 * max(1.0, abs(b)) for a, b in zip(fp, ref)),
      "C1 clumping 0 is v1574 (fingerprints %.6f %.6f %.6f)" % fp)

# C2 -- mean kept (a test on the standard error: clusters leave few independent samples)
H = W = 320
def _bias(fn, n=6):
    ms = [fn(s_) for s_ in range(n)]
    m = sum(ms) / n
    se = (sum((x - m) ** 2 for x in ms) / (n - 1)) ** 0.5 / math.sqrt(n)
    return m, se
worst, worst_d = 0.0, 0.0
for clump in (0.5, 1.0):
    for u in (0.03, 0.15, 0.4, 0.92):
        m, se = _bias(lambda s_: float(E.render_layer(torch.full((H, W), u), 2.2, 0.11, 0.4, 1.0, s_ * 7919 + 3, 0,
                                                       clump=clump).mean()) - u)
        worst = max(worst, abs(m) - 3.0 * se)
    dd = torch.stack([torch.full((H, W), 0.2), torch.full((H, W), 0.45), torch.full((H, W), 0.8)], -1)
    per = [E.render_layer(dd.min(-1).values.contiguous(), 2.2, 0.11, 0.4, 1.0, s_ * 104729 + 5, 0, dyes=dd,
                          clump=clump).mean((0, 1)) - dd[0, 0] for s_ in range(6)]
    for c in range(3):
        m, se = _bias(lambda s_: float(per[s_][c]))
        worst_d = max(worst_d, abs(m) - 3.0 * se)
_need(worst < 0.001, "C2 clumped clouds keep the mean (worst |bias| - 3 se = %.4f)" % worst)
_need(worst_d < 0.001, "C2 the dye path keeps every layer's mean with clumps (worst |bias| - 3 se = %.4f)" % worst_d)

# C3 / C4 -- strength vs structure
def _band_fine(x):
    return float(E.blur(x[None, None], 4.0)[0, 0].std() / x.std())      # the coarse share of the grain


sds, bfs = [], []
for clump in (0.0, 0.5, 1.0):
    r = E.render_layer(torch.full((320, 320), 0.4), 2.2, 0.11, 0.4, 1.0, 77, 0, clump=clump)
    sds.append(float(r.std()))
    bfs.append(_band_fine(r))
ratio = sds[2] / sds[0]
_need(0.85 <= ratio <= 1.3, "C3 clumping keeps the strength (std clump 1 / clump 0 = %.2f)" % ratio)
_need(bfs[0] < bfs[1] < bfs[2], "C4 the structure grows with clumping (coarse share %.3f %.3f %.3f)" % tuple(bfs))

# C3b / C4b -- AMENDED v1576: the same at the FIELD scale (Frank's PH_100805: 3.8 um clouds on a 2496 px 35 mm frame =
# 0.26 px, supersampled x5, scan 0.55 px) -- the bare-cloud formula let the strength grow +77 % there
fs, fc = [], []
for clump in (0.0, 0.5, 1.0):
    r = E.render_layer(torch.full((400, 400), 0.4), 0.26, 0.11, 0.4, 0.55, 77, 0, clump=clump)
    fs.append(float(r.std()))
    fc.append(float(E.blur(r[None, None] - r.mean(), 2.0)[0, 0].std() / (r - r.mean()).std()))
_need(0.85 <= fs[2] / fs[0] <= 1.2, "C3b field scale: the strength stays (std clump 1 / clump 0 = %.2f)" % (fs[2] / fs[0]))
_need(fc[2] > fc[0] + 0.12 and fc[0] < fc[1] < fc[2], "C4b field scale: clumps show (coarse share %.2f %.2f %.2f)" % tuple(fc))

# C5 -- no light rim (without the clouds beyond the edge the rim measured +0.138)
gaps = []
for s_ in range(8):
    r = E.render_layer(torch.full((160, 160), 0.3), 2.2, 0.11, 0.4, 1.0, 900 + s_, 0, clump=1.0)
    rim = torch.cat([r[:6].flatten(), r[-6:].flatten(), r[6:-6, :6].flatten(), r[6:-6, -6:].flatten()])
    gaps.append(float(rim.mean() - r[20:-20, 20:-20].mean()))
gap = abs(sum(gaps) / len(gaps))
_need(gap < 0.03, "C5 no light rim with clumps (rim - interior %.4f)" % gap)

# C6 -- widget, presets, JS
base_line = [l for l in open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v413.txt"), encoding="utf-8")
             if l.startswith("ULSFilmEmulsion\t")]
req = E.ULSFilmEmulsion.INPUT_TYPES()["required"]
_i = E.WIDGET_ORDER.index("clumping") if "clumping" in E.WIDGET_ORDER else -1     # AMENDED v1576: 3 more follow
_need(_i > 0 and E.WIDGET_ORDER[_i - 1] == "build" and base_line
      and ",build,clumping" in base_line[0] and list(req.keys())[1:] == E.WIDGET_ORDER
      and E.DEFAULTS["clumping"] == 0.0 and "clumping" in E.PRESET_FIELDS
      and all("clumping" in p for p in E.PRESETS.values()),
      "C6 clumping appended after build, baseline line, every preset carries it")
js = open(os.path.join(ROOT, "web", "js", "ph_film_emulsion.js"), encoding="utf-8").read()
mF = re.search(r"export const FIELDS = (\[.*?\]);", js)
mP = re.search(r"export const PRESETS = (\{.*?\});\n", js, re.S)
_need(bool(mF and mP) and json.loads(mF.group(1)) == E.PRESET_FIELDS and json.loads(mP.group(1)) == E.PRESETS,
      "C6 JS FIELDS / PRESETS == Python")

# P1 -- plate round trip
fmt = "35 mm (36 x 24)"
side = 768
ppm = E.px_per_mm(side, side, fmt)
f_c = np.exp(np.linspace(math.log(0.5), math.log(0.5 * ppm), 64))
true_p = 1.0 / (1.0 + (f_c / 4.0) ** 2) ** 2                       # a known spectrum (cycles/mm)
cov = np.array([[1.3, 0.9, 0.7], [0.9, 1.0, 0.8], [0.7, 0.8, 1.4]])
known = {"kind": G.PROFILE_KIND, "version": 1, "source": {"px_per_mm": ppm}, "bw": False, "strength": 0.035,
         "ref_level": 0.5, "spectrum": {"f_cmm": list(map(float, f_c)), "p": list(map(float, true_p))},
         "colour": {"cov": cov.tolist()}, "curve": None}
plate_img = (0.5 + G.synth(known, side, side, ppm, seed=4)[0]).clamp(0, 1)
pr = G.extract(plate_img, fmt, "plate")
nyq = 0.5 * ppm
band = [(f, p) for f, p in zip(pr["spectrum"]["f_cmm"], pr["spectrum"]["p"]) if 0.08 * ppm <= f <= 0.45 * ppm]
fs = np.array([b[0] for b in band])
got = np.array([b[1] for b in band])
want = G.psd_at(known, fs)
lr = float(np.sqrt(np.mean((np.log(got / got[:6].mean()) - np.log(want / want[:6].mean())) ** 2)))
s_err = abs(pr["strength"] - 0.035) / 0.035
true_corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
c_err = float(np.abs(np.array(pr["colour"]["corr"]) - true_corr).max())
_need(lr < 0.25 and s_err < 0.05 and c_err < 0.05 and not pr["bw"],
      "P1 plate comes back (spectrum log-RMS %.3f, strength %.1f %%, colour corr %.3f)" % (lr, s_err * 100, c_err))
pr2 = G.extract(plate_img, "16 mm (10.3 x 7.5)", "plate")
sc = pr2["source"]["px_per_mm"] / pr["source"]["px_per_mm"]
fr = pr2["spectrum"]["f_cmm"][10] / pr["spectrum"]["f_cmm"][10]
_need(abs(fr / sc - 1.0) < 1e-6 and abs(sc - 1.0) > 0.5, "P1 frequency axis in cycles per mm (ratio %.3f = scale %.3f)"
      % (fr, sc))

# P2 -- photo curve
rs = np.random.RandomState(7)
Hh, Ww = 512, 768
levels = [0.15, 0.35, 0.55, 0.75, 0.9]
base = np.zeros((Hh, Ww), np.float32)
cw = Ww // len(levels)
for i, lv in enumerate(levels):
    base[:, i * cw:(i + 1) * cw] = lv
def sd_of(l):
    return 0.01 + 0.08 * l * (1 - l)
gk = G.synth(dict(known, bw=True, strength=1.0), Hh, Ww, E.px_per_mm(Hh, Ww, fmt), seed=9)[0][..., 0].numpy()
gk = gk / gk.std()
img = base + gk * np.vectorize(sd_of)(base)
img[::64, :] = 0.05                                                    # some structure (lines) that must not count
photo = torch.from_numpy(np.repeat(img[..., None], 3, -1)).clamp(0, 1)
pp = G.extract(photo, fmt, "photo")
cv = pp.get("curve") or {"level": [], "sd": []}
errs = [abs(s_ - sd_of(l)) / sd_of(l) for l, s_ in zip(cv["level"], cv["sd"])]
_need(len(errs) >= 4 and max(errs) < 0.15, "P2 photo curve comes back (%d levels, worst %.1f %%)"
      % (len(errs), 100 * max(errs) if errs else 99))

# P3 -- video
Hv, Wv, n = 256, 320, 6
yy, xx = np.mgrid[0:Hv + 16, 0:Wv + 16]
scene = (0.3 + 0.4 * np.sin(xx / 37.0) * np.cos(yy / 53.0) ** 2 + 0.1).astype(np.float32)
frames = []
for i in range(n):
    sh = 3 if i % 2 else 0
    fr_ = scene[8 + sh:8 + sh + Hv, 8:8 + Wv].copy()
    fr_[100:150, 20 + 30 * i:70 + 30 * i] = 0.9                         # a moving square
    gi = G.synth(dict(known, bw=True, strength=0.03), Hv, Wv, E.px_per_mm(Hv, Wv, fmt), seed=100 + i)[0][..., 0].numpy()
    frames.append(np.repeat((fr_ + gi)[..., None], 3, -1))
vid = torch.from_numpy(np.stack(frames)).clamp(0, 1)
pv = G.extract(vid, fmt, "video")
v_err = abs(pv["strength"] - 0.03) / 0.03
_need(v_err < 0.05 and pv["max_shift_px"][0] == 3 and pv["still_area"] < 0.97,
      "P3 video: strength %.1f %% off, shift %s found, still area %.2f" % (v_err * 100, pv["max_shift_px"], pv["still_area"]))

# P4 -- files
td = tempfile.mkdtemp()
pj = G.save(pr, td, "my plate/../x?!")
_need(os.path.basename(pj) == "my_plate_x.json" and os.path.isfile(os.path.join(td, "my_plate_x_plate.png")),
      "P4 save writes <stem>.json + <stem>_plate.png with a safe stem (%s)" % os.path.basename(pj))
back = G.load(pj)
_need(back["spectrum"] == json.loads(json.dumps(pr["spectrum"])) and back["name"] == "my_plate_x", "P4 load round trip")
bad = 0
for junk in ({"kind": "x"}, dict(pr, spectrum={"f_cmm": [1], "p": [1]}), dict(pr, strength=4.0),
             dict(pr, colour={"cov": [[1]]})):
    try:
        G.validate(json.loads(json.dumps(junk)))
    except ValueError:
        bad += 1
_need(bad == 4, "P4 validate refuses foreign / broken profiles (%d/4)" % bad)
ud = U.grain_profile_save_dir()
_need(os.path.normpath(ud).endswith(os.path.join("polyhedron", "grain_profiles"))
      and not os.path.normpath(ud).startswith(os.path.normpath(ROOT)),
      "P4 profiles live in user/polyhedron/grain_profiles, not in the pack")

# P5 -- registration, auto mode
init = open(os.path.join(ROOT, "__init__.py"), encoding="utf-8").read()
ids = open(os.path.join(ROOT, "NODE_IDS_baseline_v413.txt"), encoding="utf-8").read().split()
_need('NODE_CLASS_MAPPINGS["ULSGrainExtract"]' in init and "ULSGrainExtract" in ids,
      "P5 ULSGrainExtract registered and in the NODE_IDS baseline")
_need(G.guess_mode(plate_img) == "plate" and G.guess_mode(photo) == "photo" and G.guess_mode(vid) == "video",
      "P5 auto mode: plate / photo / video")

print("FAIL" if _fails else "PASS", "test_v1575_grain_clumping_profile")
sys.exit(1 if _fails else 0)

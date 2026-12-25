#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1570 -- Film Emulsion stages E3 (light), E4 (fit to a reference), E2 rest (black and white), E5 (timing).

  H1  halation is a RING, not a glow: the kernel peaks at the critical radius r_c = 2d / sqrt(n^2 - 1) (+-1 px),
      its centre stays below a fifth of the peak; sum 1
  H2  a bright disc on dark: with halation the ring zone gains red > green > blue; halation 0 adds nothing
  L1  the film blur runs in linear light: a 1-px specular keeps its linear energy (+-2 %) and stays brighter
      than the same blur done on display values
  B1  black and white: R == G == B, grain present, colour_grain has no effect
  F1  fit_to_reference: from a wrong start (grain x0.4, clouds x1.6, resolution x0.5) towards a known truth --
      the error drops by more than 40 %, grain and resolution move up, the cloud size down
  F2  the node: fit with a reference names the fitted values in the report; without a reference it says so
  W1  the three new widgets are APPENDED (v1569's order is the prefix -- its saved workflows keep their values)
  T1  the report gives the seconds per frame
  P1  presets carry halation and film; JS copies equal (guard v1569 N2 checks the copies)

MUTATIONS (each must turn the run red), run 11.12. on v1570:
  X1 halation as a glow (kernel without the Fresnel / TIR term: peak at the centre)   -> H1
  X2 the film blur on display values (no to_linear / to_srgb)                         -> L1
  X3 the fit's grain step inverted (grain * measured / reference)                     -> F1
  X4 black and white keeps the colour                                                  -> B1

Script-style: exit 0 = pass.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "nodes"))
import torch                            # noqa: E402
import ph_film_emulsion as E            # noqa: E402

torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
CPU = torch.device("cpu")
_fails = []


def _need(cond, msg):
    if not cond:
        _fails.append(msg)
    print(("  ok    " if cond else "  FAIL  ") + msg)


# H1
ppu = 0.06
k = E.halation_kernel(ppu, CPU)
R = k.shape[0] // 2
prof = k[R, R:]
rc = 2.0 * E.BASE_UM / math.sqrt(E.BASE_N ** 2 - 1.0) * ppu
_need(abs(int(prof.argmax()) - rc) <= 1.0 and float(prof[0]) < 0.2 * float(prof.max())
      and abs(float(k.sum()) - 1.0) < 1e-4,
      "H1 ring at r_c %.1f px (peak at %d), centre %.5f < 0.2 x peak %.5f" % (rc, int(prof.argmax()), float(prof[0]),
                                                                          float(prof.max())))
# H2
img = torch.full((160, 240, 3), 0.05)
yy, xx = torch.meshgrid(torch.arange(160), torch.arange(240), indexing="ij")
img[((yy - 80) ** 2 + (xx - 120) ** 2) < 16] = 1.0
base = dict(E.DEFAULTS, grain=0.0, resolution_lpmm=0.0, format="35 mm (36 x 24)")
st0 = E.settings_for(E.P_CUSTOM, dict(base, halation=0.0))
st1 = E.settings_for(E.P_CUSTOM, dict(base, halation=1.0))
o0 = E.emulsion_frame(img, st0, 1, CPU)
o1 = E.emulsion_frame(img, st1, 1, CPU)
ppm = E.px_per_mm(160, 240, st1["format"])
rcp = 2.0 * E.BASE_UM / math.sqrt(E.BASE_N ** 2 - 1.0) / 1000.0 * ppm
d = ((yy - 80) ** 2 + (xx - 120) ** 2).float().sqrt()
zone = (d > 6) & (d < rcp * 1.5 + 6)
gain = [(o1[..., c][zone] - o0[..., c][zone]).mean().item() for c in range(3)]
_need(gain[0] > gain[1] > gain[2] >= 0.0 and gain[0] > 0.002, "H2 the ring zone gains red %.4f > green %.4f > blue %.4f"
      % tuple(gain))
_need(float((o0 - img).abs().max()) < 1e-5, "H2 halation 0 (and no blur, no grain) leaves the picture as it was")
# L1
sp = torch.full((61, 61, 3), 0.0)
sp[30, 30] = 1.0
stb = E.settings_for(E.P_CUSTOM, dict(base, resolution_lpmm=3.0, format="super 8 (5.8 x 4.0)"))
ob = E.emulsion_frame(sp, stb, 1, CPU)
lin_sum = float(E.to_linear(ob)[..., 0].sum())
sig = 0.5887 / (math.pi * 3.0) * E.px_per_mm(61, 61, stb["format"])
disp = E.blur(sp.permute(2, 0, 1)[None], sig)[0, 0]
_need(abs(lin_sum - 1.0) < 0.02 and float(ob[30, 30, 0]) > float(disp[30, 30]) * 1.5,
      "L1 linear energy %.3f (1.0), peak %.3f > display-blur peak %.3f" % (lin_sum, float(ob[30, 30, 0]),
                                                                       float(disp[30, 30])))
# B1
pic = torch.rand(64, 96, 3)
stw = E.settings_for(E.PRESET_NAMES[1], {})
stw = dict(stw, film="black and white", format="super 8 (5.8 x 4.0)", grain_um=15.0)
ow = E.emulsion_frame(pic, stw, 3, CPU)
ow2 = E.emulsion_frame(pic, dict(stw, colour_grain=0.9), 3, CPU)
_need(torch.equal(ow[..., 0], ow[..., 1]) and torch.equal(ow[..., 1], ow[..., 2]) and torch.equal(ow, ow2)
      and float((ow - E.emulsion_frame(pic, dict(stw, grain=0.0), 3, CPU)).std()) > 0.01,
      "B1 black and white: grey, grained, colour_grain without effect")
# F1
g = torch.Generator().manual_seed(1570)
small = torch.rand(1, 3, 8, 12, generator=g) * 0.6 + 0.2
p = torch.nn.functional.interpolate(small, size=(128, 192), mode="bicubic", align_corners=False)[0].permute(1, 2, 0)
p = p.clamp(0, 1)
truth = E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS, format="super 8 (5.8 x 4.0)", grain_um=12.0, grain=0.12,
                                        colour_grain=0.1, resolution_lpmm=8.0, scan_um=15.0))
ref = E.measure(E.emulsion_frame(p, truth, 5, CPU), width=192)
start = dict(truth, grain=truth["grain"] * 0.4, grain_um=truth["grain_um"] * 1.6,
             resolution_lpmm=truth["resolution_lpmm"] * 0.5)
e0 = E.fit_error(E.measure(E.emulsion_frame(p, start, 5, CPU), width=192), ref)
fst, log = E.fit_to(p, ref, start, 5, CPU, rounds=3)
e1 = E.fit_error(E.measure(E.emulsion_frame(p, fst, 5, CPU), width=192), ref)
_need(e1 < 0.6 * e0 and fst["grain"] > start["grain"] and fst["resolution_lpmm"] > start["resolution_lpmm"]
      and fst["grain_um"] < start["grain_um"], "F1 fit: error %.3f -> %.3f; grain %.3f -> %.3f, clouds %.1f -> %.1f um, "
      "resolution %.1f -> %.1f" % (e0, e1, start["grain"], fst["grain"], start["grain_um"], fst["grain_um"],
                                   start["resolution_lpmm"], fst["resolution_lpmm"]))
# F2 / T1
E._device = lambda: CPU
node = E.ULSFilmEmulsion()
w = {kk: E.DEFAULTS[kk] for kk in E.WIDGET_ORDER if kk != "preset"}
w.update(format="super 8 (5.8 x 4.0)", grain_um=12.0, fit_to_reference="fit grain + sharpness")
_, rep = node.apply(p[None], E.P_CUSTOM, reference=E.emulsion_frame(p, truth, 5, CPU)[None], **w)
_need("fitted to the reference" in rep and "-> grain_um" in rep, "F2 the report names the fitted values")
_, rep2 = node.apply(p[None], E.P_CUSTOM, **w)
_need("no reference connected" in rep2, "F2 without a reference the report says so")
_need("s per frame on" in rep2, "T1 the report gives the seconds per frame")
# W1 / P1
V1569 = ["preset", "format", "grain_um", "grain", "size_variation", "colour_grain", "resolution_lpmm", "scan_um",
         "per_frame", "loop_frames", "seed"]
_need(E.WIDGET_ORDER[:len(V1569)] == V1569 and E.WIDGET_ORDER[len(V1569):len(V1569) + 3] == ["halation", "film", "fit_to_reference"]   # AMENDED v1573: "build" appended after them
      and list(E.ULSFilmEmulsion.INPUT_TYPES()["required"])[1:] == E.WIDGET_ORDER,
      "W1 halation, film, fit_to_reference appended after v1569's widgets")
_need(all("halation" in r and r["film"] in E.FILMS for r in E.PRESETS.values())
      and any(r["film"] == "black and white" for r in E.PRESETS.values()), "P1 presets carry halation and film; B&W stocks")

print("[test_v1570] %s (%d failure(s))" % ("PASS" if not _fails else "FAIL", len(_fails)))
sys.exit(1 if _fails else 0)

#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1573 -- Film Emulsion: the picture IS three dye layers; both builds side by side.

THE WOUND (Frank's field run PH_172945, 11.12., v1572, 16 mm reversal): "VHS grain -- I want the grain to BE the
pictures, not an overlay". Source: emulsion_frame returned m + (vL - L): the softened picture stayed and only the
luminance deviation was added; the colour never came from grain. 16 mm stood at 25 lp/mm (~260 line pairs over a
10.3 mm frame = VHS) with 4.3 um clouds under one pixel.

  D1  "build" follows fit_to_reference (appended; AMENDED v1575: clumping follows it), baseline line, BUILDS[0] = three dye layers is the default
  D2  dye build: every channel's mean on a coloured patch equals the softened picture (tone kept, |d| < 0.01)
  D3  dye build, colour_grain 0: one grain in all three colours -- R/G/B deviations correlate > 0.8 and the
      colour part of the deviation stays < 0.3 x its light-and-dark part
  D4  dye build: nothing of the smooth picture is added back -- with grain the output differs from
      "picture + luminance deviation" of the same seed (the v1572 formula) by more than the clamp noise
  D5  'grain on the picture (v1572)' reproduces the v1572 formula exactly (side by side, the old look stays)
  D6  colour_grain raises the colour part of the grain in the dye build
  D7  16 mm reversal: 45 lp/mm, 8 um, colour 0.08; super 8: 35 lp/mm, 9 um

MUTATIONS (must turn the run red), run 11.12. on v1573:
  X1 dye branch back to m + (vL - L)          -> D3/D4
  X2 dye strength not clamped per layer (a_c = alpha)  -> D2
  X3 16 mm back to 25 lp/mm                   -> D7

Script-style: exit 0 = pass.
"""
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


base_line = [l for l in open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v413.txt"), encoding="utf-8")
             if l.startswith("ULSFilmEmulsion\t")]
# AMENDED v1575: `clumping` is appended after `build` -- build stays right after fit_to_reference
_need("build" in E.WIDGET_ORDER and E.WIDGET_ORDER[E.WIDGET_ORDER.index("build") - 1] == "fit_to_reference"
      and base_line and ",fit_to_reference,build" in base_line[0]
      and E.DEFAULTS["build"] == E.BUILDS[0] and "dye layers" in E.BUILDS[0]
      and E.ULSFilmEmulsion.INPUT_TYPES()["required"]["build"][1]["default"] == E.BUILDS[0],
      "D1 build appended last, baseline line, dye layers by default")

st = E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS, format="super 8 (5.8 x 4.0)", grain_um=20.0, grain=0.08,
                                     colour_grain=0.0, resolution_lpmm=0.0, scan_um=4.0, halation=0.0))
patch = torch.tensor([0.80, 0.42, 0.22]).view(1, 1, 3).repeat(160, 160, 1)
o = E.emulsion_frame(patch, st, 9, CPU)
d = (o.mean((0, 1)) - patch[0, 0]).abs().max().item()
_need(d < 0.01, "D2 dye build keeps every channel's mean (max |d| %.4f)" % d)

g = torch.Generator().manual_seed(1573)
pic = torch.nn.functional.interpolate(torch.rand(1, 3, 6, 6, generator=g) * 0.6 + 0.2, size=(160, 160),
                                      mode="bicubic", align_corners=False)[0].permute(1, 2, 0).clamp(0, 1)
smooth = E.emulsion_frame(pic, dict(st, grain=0.0), 9, CPU)
dev = E.emulsion_frame(pic, st, 9, CPU) - smooth
Y = dev[..., 0] * E.LUMA[0] + dev[..., 1] * E.LUMA[1] + dev[..., 2] * E.LUMA[2]
corr = min(float(torch.corrcoef(torch.stack([dev[..., a].flatten(), dev[..., b].flatten()]))[0, 1])
           for a, b in ((0, 1), (1, 2), (0, 2)))
ratio0 = float((dev - Y[..., None]).std() / Y.std())
_need(corr > 0.8 and ratio0 < 0.3, "D3 one grain in all colours (corr %.2f, colour/light %.2f)" % (corr, ratio0))

r_px = st["grain_um"] / 1000.0 * E.px_per_mm(160, 160, st["format"])
s_px = st["scan_um"] / 1000.0 * E.px_per_mm(160, 160, st["format"])
L = smooth[..., 0] * E.LUMA[0] + smooth[..., 1] * E.LUMA[1] + smooth[..., 2] * E.LUMA[2]
vL = E.render_layer(L.contiguous(), r_px, st["grain"], st["size_variation"], s_px, 9, 0)
old = (smooth + (vL - L)[..., None]).clamp(0, 1)
gap = float((E.emulsion_frame(pic, st, 9, CPU) - old).abs().mean())
_need(gap > 0.005, "D4 dye build is not picture + luminance deviation (mean gap %.4f)" % gap)

so = dict(st, build=E.BUILDS[1], colour_grain=0.1)
ref = smooth + (vL - L)[..., None]
for c in range(3):
    vc = E.render_layer(smooth[..., c].contiguous(), r_px * E.LAYER_SIZE, st["grain"], st["size_variation"], s_px, 9, 1 + c)
    ref[..., c] = ref[..., c] + 0.1 * (vc - smooth[..., c])
dd = float((E.emulsion_frame(pic, so, 9, CPU) - ref.clamp(0, 1)).abs().max())
_need(dd < 1e-5, "D5 'grain on the picture (v1572)' is the v1572 formula (max |d| %.1e)" % dd)

dev2 = E.emulsion_frame(pic, dict(st, colour_grain=0.5), 9, CPU) - smooth
Y2 = dev2[..., 0] * E.LUMA[0] + dev2[..., 1] * E.LUMA[1] + dev2[..., 2] * E.LUMA[2]
ratio5 = float((dev2 - Y2[..., None]).std() / Y2.std())
_need(ratio5 > ratio0 + 0.1, "D6 colour_grain adds colour to the grain (%.2f -> %.2f)" % (ratio0, ratio5))

p16, p8 = E.PRESETS["16 mm reversal"], E.PRESETS["super 8 home movie"]
_need(p16["resolution_lpmm"] == 45.0 and p16["grain_um"] == 8.0 and p16["colour_grain"] == 0.08
      and p8["resolution_lpmm"] == 35.0 and p8["grain_um"] == 9.0, "D7 motion-picture stocks: 16 mm 45 lp/mm 8 um, super 8 35 lp/mm 9 um")

print("FAIL" if _fails else "PASS", "test_v1573_dye_layers_build")
sys.exit(1 if _fails else 0)

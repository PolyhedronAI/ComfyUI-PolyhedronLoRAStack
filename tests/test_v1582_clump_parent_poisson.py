#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1582 -- Film Emulsion: clumped fine stocks keep the picture (the parents' Poisson draw).

THE FIELD FIND (Frank, 12.12., noir run): Kodak Double-X 5222 on a low-key frame came out as an almost blank grey
sheet -- mean 29 -> 164, std 43 -> 6 (8-bit). "push +2 stops" looked right.
THE CAUSE: the clumped path (v1575) draws its cluster parents with _poisson(mean, u) WITHOUT the second uniform.
Above POISSON_NORMAL (8) _poisson needs that second uniform for its normal branch; without it every mean was
capped at the inverse CDF of 8. The datasheet stocks (v1577) carry a tiny cloud strength (Double-X 0.0065), so
a shadow needs ~100 parents per fine pixel -- it got ~8, the shadows went clear, the frame went grey. Pushing
raised the clumping (larger I(alpha), fewer parents) and hid it.

  K1  every preset with clumping > 0 keeps the mean of a low-key ramp within 0.004 and its std within 3 %
      (v1581: Tri-X 0.188 -> 0.948, P3200 -> 0.980, Double-X -> 0.953, APX 100 -> 0.945)
  K2  flat dense fields at the datasheet strength keep their mean: Double-X alpha, clump 0.15, u 0.02 / 0.08 /
      0.3, |bias| < 0.004
  K3  means <= 8 are untouched: a clumped render at the v1575 field values gives the v1581 fingerprint
      (16167.229459867), and the v1575 C1 fingerprints stay (checked there)
  K4  the parents' second uniform is its own stream (not the first one again, not a daughter stream)

MUTATIONS (must turn the run red), run 12.12. on v1582:
  M1 parents without the second uniform (the v1581 line)   -> K1, K2
  M2 second uniform == the first                            -> K4 (K1: the normal draw degenerates)

Script-style: exit 0 = pass.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "nodes"))
import torch                             # noqa: E402
import ph_film_emulsion as E             # noqa: E402

torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
CPU = torch.device("cpu")
_fails = []


def _need(cond, msg):
    if not cond:
        _fails.append(msg)
    print(("  ok    " if cond else "  FAIL  ") + msg)


# K1 -- every clumped preset on a low-key ramp
y = torch.linspace(0.0, 1.0, 192).view(1, -1).repeat(144, 1)
pic = (y ** 2.2 * 0.6).unsqueeze(-1).repeat(1, 1, 3)
m_in, s_in = float(pic.mean()), float(pic.std())
clumped = [n for n, r in E.PRESETS.items() if float(r.get("clumping", 0.0)) > 0.0]
_need(len(clumped) >= 5, "K1 at least five presets are clumped (%d)" % len(clumped))
for name in clumped:
    st = E.apply_development(E.settings_for(name, dict(E.DEFAULTS)))
    o = E.emulsion_frame(pic, st, 31, CPU)
    dm, rs = abs(float(o.mean()) - m_in), float(o.std()) / s_in
    _need(dm < 0.004 and 0.97 < rs < 1.03,
          "K1 %s keeps the low-key picture (mean %+.4f, std x %.3f)" % (name, float(o.mean()) - m_in, rs))

# K2 -- flat dense fields at the Double-X strength
dx = E.apply_development(E.settings_for("Kodak Double-X 5222 (B&W cine, rms 14)", dict(E.DEFAULTS)))
for u in (0.02, 0.08, 0.3):
    r = E.render_layer(torch.full((160, 160), u), 2.2, float(dx["grain"]), 0.5, 1.0, 4711, 0, clump=0.15)
    _need(abs(float(r.mean()) - u) < 0.004, "K2 Double-X strength, clump 0.15, u %.2f: mean %.4f" % (u, float(r.mean())))

# K3 -- means <= 8 bit for bit
fp = float(E.render_layer(torch.full((200, 200), 0.4), 2.2, 0.11, 0.4, 1.0, 77, 0, clump=0.5).double().sum())
_need(abs(fp - 16167.229459867) < 1e-5 * 16167.0, "K3 clumped render at v1575 values is v1581 (%.9f)" % fp)

# K4 -- the source line
src = open(os.path.join(ROOT, "nodes", "ph_film_emulsion.py"), encoding="utf-8").read()
m = re.search(r"par = _poisson\(lam_p, (_uniform\([^)]*\)),\s*(_uniform\([^)]*\))\)", src)
_need(m is not None, "K4 the parents' _poisson gets a second uniform")
if m:
    a, b = m.group(1), m.group(2)
    _need(a != b, "K4 the second uniform differs from the first")
    _need("ci" not in b, "K4 the second uniform is not a daughter stream")

print("PASS" if not _fails else "FAIL (%d)" % len(_fails))
sys.exit(0 if not _fails else 1)

#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1572 -- fit_to_reference: five rounds.

THE WOUND (field run PH_154803, 11.12., v1571): the FIT variant ended at error 0.117 (grain structure x1.19) while
the hand-matched preset stood at 0.083 -- three rounds with a linear cloud-size step moved too little.

  R1  FIT_ROUNDS == 5 and fit_to uses it by default; the tooltip says six renders (five rounds + the start)
  R2  from a start far off in cloud size (x2.2), the default fit brings the grain structure within +-15 % of the
      truth and the total error below 0.4 x the start's (measured 0.251 -> 0.077; grain and edge hardness pull on
      each other, so resolution wanders first and comes back)

A squared cloud-size step was tried and measured on R2's case: 0.077 against 0.071 with the linear step -- not
better, so it stayed out (the mutant "linear step" did NOT turn this guard red; that was the finding).
Round by round on R2 (linear): 0.251, 0.162, 0.137, 0.091, 0.112, 0.071 -- the best of three rounds would stop at 0.091.

MUTATION (must turn the run red), run 11.12. on v1572:
  X1 FIT_ROUNDS back to 3   -> R1

Script-style: exit 0 = pass.
"""
import inspect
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


_need(E.FIT_ROUNDS == 5 and inspect.signature(E.fit_to).parameters["rounds"].default == 5
      and "six test renders" in str(E.ULSFilmEmulsion.INPUT_TYPES()["required"]["fit_to_reference"]),
      "R1 five rounds by default, the tooltip says six renders")
g = torch.Generator().manual_seed(1572)
small = torch.rand(1, 3, 8, 12, generator=g) * 0.6 + 0.2
p = torch.nn.functional.interpolate(small, size=(128, 192), mode="bicubic", align_corners=False)[0].permute(1, 2, 0)
p = p.clamp(0, 1)
truth = E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS, format="super 8 (5.8 x 4.0)", grain_um=8.0, grain=0.12,
                                        colour_grain=0.1, resolution_lpmm=8.0, scan_um=10.0))
ref = E.measure(E.emulsion_frame(p, truth, 5, CPU), width=192)
start = dict(truth, grain_um=truth["grain_um"] * 2.2, grain=truth["grain"] * 0.7)
fst, log = E.fit_to(p, ref, start, 5, CPU)
m = E.measure(E.emulsion_frame(p, fst, 5, CPU), width=192)
err = E.fit_error(m, ref)
sr = m["structure"] / ref["structure"]
print("\n".join(log))
e0 = float(log[0].rsplit(" ", 1)[1])
_need(abs(sr - 1.0) < 0.15 and err < 0.4 * e0, "R2 five rounds: structure x%.2f, error %.3f -> %.3f (cloud %.1f um, truth %.1f)"
      % (sr, e0, err, fst["grain_um"], truth["grain_um"]))
print("[test_v1572] %s (%d failure(s))" % ("PASS" if not _fails else "FAIL", len(_fails)))
sys.exit(1 if _fails else 0)

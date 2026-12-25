#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1577 -- Film Emulsion stocks after their datasheets; rms granularity as the microdensitometer reads it.

THE ASK (Frank, 12.12.): "die offenen Punkte fertig bauen" -- line K: stock presets from datasheet granularity.

  S1  rms_granularity(): stable over seeds (+-5 %), grows with grain, a 48 um aperture at net density 1.0
  S2  every datasheet stock reproduces its published diffuse rms granularity within 8 % (seed other than the
      calibration's): Tri-X 400 17, T-Max 100 8, T-Max 400 10, T-Max P3200 18, Double-X 14, APX 100 9,
      Kodachrome 64 10, Ektachrome 100 11, Velvia 50 9, Provia 100F 9, Provia 400F 13 -- the number is in the name
  S3  the look presets stay (names, values of v1576) and the default preset is unchanged; JS PRESETS == Python
  S4  the report names the datasheet equivalent

MUTATIONS (must turn the run red), run 12.12. on v1577:
  Z1 aperture 24 um instead of 48 um   -> S2
  Z2 density read without the aperture mean (log first) -> S2

Script-style: exit 0 = pass.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "nodes"))
import torch                             # noqa: E402
import ph_film_emulsion as E             # noqa: E402

torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
_fails = []


def _need(cond, msg):
    if not cond:
        _fails.append(msg)
    print(("  ok    " if cond else "  FAIL  ") + msg)


st = E.settings_for(E.P_CUSTOM, dict(E.DEFAULTS, grain_um=3.0, grain=0.02, scan_um=0.0))
a, b = E.rms_granularity(st, 3), E.rms_granularity(st, 29)
c = E.rms_granularity(dict(st, grain=0.04), 3)
_need(abs(a / b - 1) < 0.05 and c > a * 1.2, "S1 yardstick stable (%.2f / %.2f) and grows with grain (%.2f)" % (a, b, c))

worst = 0.0
names = [n for n in E.PRESETS if "rms " in n]
for n in names:
    want = float(re.search(r"rms (\d+)", n).group(1))
    got = E.rms_granularity(E.settings_for(n, {}), seed=41)
    worst = max(worst, abs(got / want - 1.0))
    print("        %-42s %.1f / %.0f" % (n, got, want))
_need(len(names) == 12 and worst < 0.08,   # AMENDED v1676: Kodachrome 40 super 8 joins
      "S2 %d datasheet stocks within 8 %% (worst %.1f %%)" % (len(names), 100 * worst))

old = {"slide 400 - 1982 press print (matched)": (3.8, 0.11), "B&W 400 - press": (5.0, 0.12), "16 mm reversal": (8.0, 0.06)}
_need(all(E.PRESETS[k]["grain_um"] == v[0] and E.PRESETS[k]["grain"] == v[1] for k, v in old.items())
      and E.PRESET_NAMES[1] == "slide 400 - 1982 press print (matched)", "S3 look presets and default unchanged")
js = open(os.path.join(ROOT, "web", "js", "ph_film_emulsion.js"), encoding="utf-8").read()
m = re.search(r"export const PRESETS = (\{.*?\});\n", js, re.S)
_need(bool(m) and json.loads(m.group(1)) == E.PRESETS, "S3 JS PRESETS == Python")

node = E.ULSFilmEmulsion()
w = dict(E.DEFAULTS)
w.pop("preset", None)
_, rep = node.apply(torch.full((1, 96, 144, 3), 0.5), names[0], **w)
_need("diffuse rms granularity" in rep, "S4 the report names the datasheet equivalent")

print("FAIL" if _fails else "PASS", "test_v1577_datasheet_stocks")
sys.exit(1 if _fails else 0)

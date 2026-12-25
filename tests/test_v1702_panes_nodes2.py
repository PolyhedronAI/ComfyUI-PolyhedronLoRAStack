# -*- coding: utf-8 -*-
"""v1702: the film line's panes under Nodes 2.0 (measured in the frontend 1.58.5, 25.12.2026).

  D  a pane is not dimmed as a disabled field is: the dim rule leaves rows that hold a pane alone
  H  a pane's long content does not make its node taller: the body is contained (Film Composer, Defect Generator)
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda n: open(os.path.join(ROOT, "web", "js", n), encoding="utf-8").read()
VP, MO, GN, DB = J("uls_vue_parity.js"), J("ph_film_monitor.js"), J("ph_defect_generator.js"), J("ph_defect_browser.js")
fails = []


def ok(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


ok("D1 the dim rule: a row with a disabled field, but not a row that holds a pane", '[data-testid="node-widget"]:not(:has([data-pls-pane])):has(input:disabled,select:disabled,textarea:disabled,[role="switch"]:disabled,[role="combobox"]:disabled){opacity:.45}' in VP
   and VP.count("{opacity:.45}") == 1)
ok("D2 the three panes of the film line say that they are panes", 'root.setAttribute("data-pls-pane", "film composer")' in MO and 'this.root.setAttribute("data-pls-pane", "defect generator")' in GN
   and 'root.setAttribute("data-pls-pane", "defect bank")' in DB)
ok("H1 the Film Composer's body is contained and keeps a least height", re.search(r"\.ph-fmo-body \{[^}]*min-height:160px;[^}]*contain:size;", MO) is not None)
ok("H2 the Defect Generator's body is contained and keeps its least height", re.search(r"\.ph-dgn-body \{[^}]*min-height:180px;[^}]*contain:size;", GN) is not None)
ok("H3 the Defect Bank's tiles lie in a box of their own (never made a node taller)", re.search(r"\.ph-dfb-grid \{ position:absolute; inset:0;", DB) is not None)
print("FAILED: %s" % fails if fails else "PASS")

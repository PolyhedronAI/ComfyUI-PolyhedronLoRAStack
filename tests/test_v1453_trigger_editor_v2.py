# -*- coding: ascii -*-
"""Guard v1453 -- GitHub issues #7 and #6 (02.12.2026).

#7 'with Nodes 2.0 on, the Polyhedron LoRA Stack cannot take trigger words': the row's preview badge opened
   the bare preview under Nodes 2.0; the painted badge opens the card with the editable trigger field and
   "Save triggers". Now both open the same card, and the 2.0 panel repaints when the card closes (it can
   change the row's group).
#6 'trigger_words should be empty when no trigger is filled in, not the LoRA's name': the output takes a
   typed / shipped / header trigger, and from a file name only a coined token (letters, digits inside,
   letters: bla8me, cat8s, fo8g, r8ing). Other name guesses stay for the Inspector only.
Script-style: exit 0 = pass.
"""
import ast
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAILS = []


def need(c, m):
    print(("  ok    " if c else "  FAIL  ") + m)
    if not c:
        FAILS.append(m)


# --- T: the trigger output ------------------------------------------------------------------------------------
src = (ROOT / "nodes" / "uls_stack_node.py").read_text("utf-8")
tree = ast.parse(src)
ns = {"os": os, "re": re}
for n in tree.body:
    if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("_COINED_INSIDE_RE", "_NAME_HELD_SEEN")
                                         for t in n.targets):
        exec(compile(ast.Module([n], []), "uls_stack_node", "exec"), ns)
    if isinstance(n, ast.FunctionDef) and n.name == "_trigger_for_output":
        exec(compile(ast.Module([n], []), "uls_stack_node", "exec"), ns)
f = ns.get("_trigger_for_output")
need(f is not None, "T0 _trigger_for_output exists")
if f:
    need(f("a/polyhedron_minimax_h3_image_lora__cat8s_h3video_cat8s.safetensors", "cat8s", "name"),
         "T1 a coined token from the name stays (cat8s)")
    need(all(f("x", t, "name") for t in ("bla8me", "fo8g", "r8ing", "lac8e", "oxyge8n", "gold8en")),
         "T2 every coined spelling stays")
    need(not f("refcontrol_v2_poses.safetensors", "v2", "name"), "T3 'v2' from refcontrol_v2_poses goes out")
    need(not f("polyhedron_wan2.2_golden_hour", "golden hour", "name"), "T4 a phrase guess goes out")
    need(not f("krea2filterbypass3-x", "krea2filterbypass3-x", "name"), "T5 a whole title goes out")
    need(not f("x", "krea2", "name") and not f("x", "v10", "name"), "T6 letters+trailing digits is no coined token")
    need(all(f("x", "golden hour", s) for s in ("meta", "txt", "header")), "T7 typed / .txt / header always ship")
    need(not f("x", "", "meta") and not f("x", "", ""), "T8 nothing stays nothing")
call = src.split("tw, src = _get_trigger(name)")[1][:200] if "tw, src = _get_trigger(name)" in src else ""
need("_trigger_for_output(name, tw, src)" in call and "triggers.append(tw)" in call,
     "T9 the output loop asks _trigger_for_output before appending")
need("def _trigger_from_filename" in src and '"name" if guess else ""' in src,
     "T10 stage 4 and its 'name' tag are untouched (Inspector keeps the guess)")

# --- V: the Nodes 2.0 badge -----------------------------------------------------------------------------------
js = (ROOT / "web" / "js" / "uls_stack_dom.js").read_text("utf-8")
b = js[js.index("badge.onclick"):js.index("badge.onclick") + 700]
need("openGroupPreviewOverlay(row, e, node)" in b, "V1 the 2.0 badge opens the card with the trigger editor")
need("openPreviewOverlay(row.name" not in js, "V2 ... not the bare preview")
need(re.search(r"import \{[^}]*openGroupPreviewOverlay[^}]*\} from \"\./uls_node\.js\"", js, re.S) is not None,
     "V3 imported from uls_node.js (one card for both renderers)")
need("MutationObserver" in b and "render(node, root)" in b, "V4 the panel repaints when the card closes")
node_js = (ROOT / "web" / "js" / "uls_node.js").read_text("utf-8")
exp = node_js[node_js.rindex("export {"):]
need("openGroupPreviewOverlay" in exp, "V5 uls_node.js exports the card")
need('saveBtn.textContent = "\U0001f4be Save triggers"' in node_js or "Save triggers" in node_js,
     "V6 the card carries 'Save triggers'")

# --- S --------------------------------------------------------------------------------------------------------
for p in ("tests/test_v1453_trigger_editor_v2.py",):
    try:
        (ROOT / p).read_text("ascii"); ok = True
    except UnicodeDecodeError:
        ok = False
    need(ok, "S1 ASCII: " + p)
_pv = re.search(r'const PLUGIN_VERSION = "v(\d+)";', (ROOT / "web" / "js" / "uls_compat.js").read_text("utf-8"))
_pp = re.search(r'version\s*=\s*"4\.(\d+)\.0"', (ROOT / "pyproject.toml").read_text("utf-8"))
need(_pv is not None and _pp is not None and int(_pv.group(1)) - 400 == int(_pp.group(1)),
     "S2 PLUGIN_VERSION and pyproject agree")
print("[test_v1453_trigger_editor_v2] %s" % ("PASS" if not FAILS else "FAIL (%d)" % len(FAILS)))
sys.exit(1 if FAILS else 0)

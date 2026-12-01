# -*- coding: ascii -*-
"""Guard v1445 -- Save: alpha_ground lays transparent areas onto a colour.

(Frank, 30.11., run PH_141255: 'Fehlt noch eine Version mit weissem Hintergrund, sonst kann ich die Outline nicht
sauber sehen; transparent wird schwarz'.)

  G  ground_rgb: empty / keep words -> None; white, black, #rrggbb, #rgb -> the colour; junk -> None
  N  the widget is appended last, a STRING, default empty; save() takes it after mask_polarity
  C  the composite: uses the mask as white = transparent after the polarity turn, or the image's 4th channel;
     drops the alpha; a mask of another size is refused by name
  S  ASCII (new lines), stamps
Script-style: exit 0 = pass. (The node itself needs the Core; it was run in the sandbox -- see the changelog.)
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAILS = []


def _need(c, m):
    print(("  ok    " if c else "  FAIL  ") + m)
    if not c:
        FAILS.append(m)


src = (ROOT / "nodes/ph_save.py").read_text(encoding="utf-8")
tree = ast.parse(src)
fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ground_rgb"]
_need(len(fn) == 1, "G ground_rgb is there")
ns = {}
exec(compile(ast.Module(body=fn, type_ignores=[]), "ground_rgb", "exec"), ns)
g = ns["ground_rgb"]
_need(g("") is None and g(None) is None and g("  ") is None and g("transparent") is None and g("keep") is None, "G empty and keep words: None")
_need(g("white") == (1.0, 1.0, 1.0) and g("Black") == (0.0, 0.0, 0.0), "G white, black")
_need(g("#ff8000") == (1.0, 128 / 255.0, 0.0) and g("fff") == (1.0, 1.0, 1.0) and g(" #0F0 ") == (0.0, 1.0, 0.0), "G hex, short hex, spaces")
_need(g("greenish") is None and g("#12345") is None, "G junk: None (transparency kept)")

i_pol = src.index('"mask_polarity": (MASK_POLARITIES')
i_gr = src.index('"alpha_ground": ("STRING"')
i_opt = src.index('"optional": {', i_pol)
_need(i_pol < i_gr < i_opt and '"default": ""' in src[i_gr:i_opt], "N alpha_ground is appended after mask_polarity, a STRING, default empty")
_need('mask_polarity=None, alpha_ground="",' in src, "N save() takes it after mask_polarity")
i_turn = src.index("mask = 1.0 - mask\n")
i_comp = src.index("ground = ground_rgb(alpha_ground)")
_need(i_turn < i_comp, "C the composite comes after the polarity turn")
blk = src[i_comp:src.index("elif (mask is None and image is not None", i_comp)]
_need("vis = (1.0 - mask) if mask is not None else image[..., 3]" in blk and "image = image[..., :3] * v + g * (1.0 - v)" in blk
      and "mask = None" in blk, "C mask or 4th channel; the image comes out RGB, the mask is dropped")
_need("alpha_ground not used" in blk and 'kind != "mask"' in blk, "C a mask of another size is refused by name; a mask saved alone is not touched")
new = src[src.index("def ground_rgb"):src.index("def gif_frames")] + blk
_need(all(ord(c) < 128 for c in new), "S ASCII (the new lines)")
_pv = re.search(r'const PLUGIN_VERSION = "v(\d+)";', (ROOT / "web/js/uls_compat.js").read_text(encoding="utf-8"))
# PUBLIC CUT (v410, declared): the public build counts its own way -- vNNN = Major x 100 + Minor (test_v365 V).
_need(_pv is not None and int(_pv.group(1)) >= 410, "S PLUGIN_VERSION v410 or newer (public)")
_need(len(list(ROOT.glob("CHANGELOG_v*.md"))) == 1, "S one changelog at the root (public: the cut's own)")
print("\n%s -- %d failure(s)" % ("PASS" if not FAILS else "FAIL", len(FAILS)))
sys.exit(1 if FAILS else 0)

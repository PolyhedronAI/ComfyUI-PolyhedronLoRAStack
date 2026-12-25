#!/usr/bin/env python3
"""
test_v1715_switch_by_number -- the Group Switch lists numbered groups by their number (web/js/ph_group_switch.js).

Frank, 25.12.: the fox's rows stood 0, 4, 10, 11, 1, 5 ... (by their place in the graph) -- "please sort".

  N  what counts as a number at the start of a title, and what does not
  O  numbered rows by number, the others after them in reading order; nested groups stay with their parent
  K  no numbers: the reading order as before; hidden rows follow the same order
  M  mutations
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _groups_js as GJ  # noqa: E402

TAG = "[test_v1715_switch_by_number]"
CORE, SWITCH = GJ.read("ph_groups_core.js"), GJ.read("ph_group_switch.js")
DRIVER = r"""
globalThis.LiteGraph = { NODE_TITLE_HEIGHT: 30 };
const { numberOf, rowsOf, hiddenRowsOf } = await import("./ph_group_switch.js");
const G = (id, title, x, y, w = 100, h = 100) => ({ id, _bounding: [x, y, w, h], title, color: "#335", flags: { ph_group: true } });
const out = {};
out.num = ["\u24EA READ ME", "\u2460 MODELS", "\u2469 GRAIN", "\u246A HARVEST", "\u3251 x", "\u2776 a", "01_load", "2. b", "3) c", "4 \u00B7 d", "05 Load", "7 - e", "12"].map(numberOf);
out.none = ["3D view", "16 mm film", "8 steps", "3.5 steps", "PROMPT", "", "-1 a", "2026-12-25"].map(numberOf);
const fox = [G(1, "\u24EA READ ME", 0, 0), G(2, "\u2463 TIMELINE", 0, 200), G(3, "\u2469 GRAIN", 0, 400), G(4, "\u2460 MODELS", 200, 0), G(5, "TOKENS", 200, 400), G(6, "NO NEGATIVE", 200, 200), G(7, "\u2461 LORA", 400, 0)];
out.fox = rowsOf(fox, []).map((r) => r.group.id);
out.hid = hiddenRowsOf(fox, [2, 4, 5]).map((r) => r.group.id);
const nest = [G(1, "2. outer", 0, 0, 500, 500), G(2, "9. in", 10, 10), G(3, "1. in", 200, 10), G(4, "1. other", 900, 0)];
out.nest = rowsOf(nest, []).map((r) => [r.group.id, r.depth]);
out.plain = rowsOf([G(1, "b", 300, 0), G(2, "a", 0, 0), G(3, "c", 600, 0)], []).map((r) => r.group.id);
console.log(JSON.stringify(out));
"""


def evaluate(core, switch):
    o, err = GJ.run({"ph_groups_core.js": core, "ph_group_switch.js": switch}, DRIVER)
    if o is None:
        return ["node driver failed: " + str(err)]
    want = {"num": [0, 1, 10, 11, 21, 1, 1, 2, 3, 4, 5, 7, 12], "none": [None] * 8, "fox": [1, 4, 7, 2, 3, 6, 5], "hid": [4, 2, 5],
            "nest": [[4, 0], [1, 0], [3, 1], [2, 1]], "plain": [2, 1, 3]}
    return ["%s %r, wanted %r" % (k, o.get(k), v) for k, v in want.items() if o.get(k) != v]


errs = evaluate(CORE, SWITCH)
MUT = [("reading order only", "return byNumber(readingOrder(phOnly(groups))).filter((r) => !skip", "return readingOrder(phOnly(groups)).filter((r) => !skip"),
       ("nesting lost", "open.push(it);", ""),
       ("groups without a number first", "(a[0] === null) - (b[0] === null)", "(b[0] === null) - (a[0] === null)")]
caught = 0
for what, a, b in MUT:
    assert SWITCH.count(a) == 1, a
    if evaluate(CORE, SWITCH.replace(a, b)):
        caught += 1
    else:
        errs.append("mutation not caught: " + what)
print("%s %s" % (TAG, "FAIL: " + "; ".join(errs) if errs else "OK -- number + order + nesting, %d/%d mutations caught" % (caught, len(MUT))))
sys.exit(1 if errs else 0)

#!/usr/bin/env python3
"""
test_v1711_switch_hide_again -- the Group Switch: "show all" has a way back (web/js/ph_group_switch.js).

Frank, 25.12.: "show all" was pressed and nothing brought the short list back but thirteen single clicks.

  A  after "show all" the same place reads "Hide" (v1712; v1711: "hide N again"); one click hides exactly those groups, "show all" is back
  B  it is kept with the workflow (a property), counts only groups that still exist, and goes once the list is
     changed by hand (x, or a grey row)
  C  a fresh switch lists every group and offers nothing to hide again
  D  the painted marks say what they do (tooltip), the graph's own modes are not touched by any of it
  M  mutations
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _groups_js as GJ  # noqa: E402

TAG = "[test_v1711_switch_hide_again]"
CORE, SWITCH, FAILS = GJ.read("ph_groups_core.js"), GJ.read("ph_group_switch.js"), []

DRIVER = r"""
globalThis.LiteGraph = { NODE_TITLE_HEIGHT: 30 };
const sw = await import("./ph_group_switch.js");
const { hiddenRowsOf, hiddenLabel, heightFor, makeClass } = sw;
const G = (id, x, y, w, h) => ({ id, _bounding: [x, y, w, h], title: "group " + id, color: "#335", flags: { ph_group: true } });
const groups = [G(3, 600, 0, 200, 200), G(1, 0, 0, 200, 200), G(2, 300, 0, 200, 200), G(4, 900, 0, 200, 200)];
const out = {};
out.hidden = hiddenRowsOf(groups, ["2", 4, "99"]).map((r) => r.group.id);
out.labels = [hiddenLabel(0), hiddenLabel(3)];
out.h = [heightFor(3), heightFor(3, 0), heightFor(2, 2)];
class LGraphNode { constructor(title) { this.title = title; this.properties = {}; this.size = [0, 0]; }
    setDirtyCanvas() {} }
const Cls = makeClass({ LGraphNode });
const node = new Cls();
node.graph = { _groups: groups, _nodes: [] };
node.properties.ph_hidden = ["2", "4", "99"];
node.size = [320, 10];
const texts = [];
const ctx = { save() {}, restore() {}, fillRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {},
    arc() {}, fill() {}, measureText: (s) => ({ width: String(s).length * 6 }),
    fillText(t) { texts.push(String(t)); }, set font(v) {}, set fillStyle(v) {}, set strokeStyle(v) {},
    set lineWidth(v) {}, set textAlign(v) {}, set textBaseline(v) {} };
const draw = () => { texts.length = 0; node.onDrawForeground(ctx); };
const chip = (k) => (node._phHits || []).find((h) => h.kind === k);
const hit = (h) => { node.onMouseDown({}, [h.x + 2, h.y + 2]); draw(); };
const fresh = new Cls(); fresh.graph = node.graph; fresh.onDrawForeground(ctx);
out.fresh = [fresh._phHits.some((h) => h.kind === "again" || h.kind === "all"), fresh._phHits.filter((h) => h.kind === "hide").length];
draw(); hit(chip("all"));
out.shown = [node.properties.ph_hidden.slice(), !!chip("all"), texts.includes("Hide"), node.size[1]];
const kept = JSON.parse(JSON.stringify(node.properties));
const again = new Cls(); again.graph = node.graph; again.properties = kept; again.onDrawForeground(ctx);
out.kept = again._phHits.some((h) => h.kind === "again");
hit(chip("again"));
out.back = [node.properties.ph_hidden.slice(), !!chip("again"), !!chip("all"), node.size[1]];
hit(chip("all")); hit(node._phHits.find((h) => h.kind === "hide" && h.group.id === 1));
out.byHand = [node.properties.ph_hidden.slice(), node.properties.ph_hidden_last.slice()];
hit(node._phHits.find((h) => h.kind === "unhide")); out.gone = !!chip("again");
globalThis.__cv = { title: "" };
const H = sw.hintOf;
out.hints = [H({ kind: "again" }), H({ kind: "hide", group: groups[0] }), H({ kind: "state", group: groups[0] }, "bypass"), H(undefined)];
console.log(JSON.stringify(out));
"""


def evaluate(core, switch):
    e = []
    o, err = GJ.run({"ph_groups_core.js": core, "ph_group_switch.js": switch}, DRIVER)
    if o is None:
        return ["node driver failed: " + str(err)]
    need = lambda c, m: None if c else e.append(m)
    need(o["fresh"] == [False, 4], "C a fresh switch lists all four and offers nothing %r" % o["fresh"])
    need(o["shown"] == [[], False, True, 24 + 4 * 22 + 8], "A after show all: %r" % o["shown"])
    need(o["kept"] is True, "B kept with the workflow")
    need(o["back"] == [["2", "4"], False, True, 24 + 44 + 8 + 36 + 8], "A hidden again, the gone group 99 is not counted: %r" % o["back"])
    need(o["byHand"] == [["1"], []] and o["gone"] is False, "B a change by hand ends the offer: %r %r" % (o["byHand"], o["gone"]))
    need("same groups" in o["hints"][0] and "\u201cgroup 3\u201d" in o["hints"][1] and "off = bypass" in o["hints"][2] and o["hints"][3] == "", "D hints %r" % o["hints"])
    return e


FAILS.extend(evaluate(CORE, SWITCH))
MUT = [("show all forgets", "ph_hidden_last: (p.ph_hidden || []).slice()", "ph_hidden_last: []"),
       ("counts gone groups", "return hiddenRowsOf(groups, last).map((r) => String(r.group.id));", "return (last || []).slice();"),
       ("offer stays after x", ".concat([String(id)]), ph_hidden_last: []", ".concat([String(id)])")]
for name, a, b in MUT:
    if SWITCH.count(a) != 1:
        FAILS.append("M anchor not unique: " + name)
    elif not evaluate(CORE, SWITCH.replace(a, b)):
        FAILS.append("M survived: " + name)
if "onMouseMove(e, pos)" not in SWITCH or "hintOf(h, this.properties.ph_off)" not in SWITCH:
    FAILS.append("D the tooltip is not wired")
for f in FAILS:
    print(TAG + " FAIL: " + f)
if FAILS:
    sys.exit(1)
print(TAG + " PASS -- 4 promises, 3/3 mutations caught")

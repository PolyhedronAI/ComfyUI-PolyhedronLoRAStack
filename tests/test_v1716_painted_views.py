#!/usr/bin/env python3
"""
test_v1716_painted_views -- Group Switch and Align are not empty under Nodes 2.0 (web/js/ph_painted_view.js).

Found 25.12. in the fox workflow: the Vue renderer never calls onDrawForeground, both nodes stood there as empty boxes.

  R  both nodes register a view with the one switch point (uls_vue_views.js)
  P  the view is painted by the node's own painter, for the view's width, and leaves the node's size alone
  C  a click on the shown canvas reaches the node's own mark, whatever the zoom; the tooltip speaks
  S  what the view shows is in its signature: state, title, hidden groups
  M  mutations
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _groups_js as GJ  # noqa: E402

TAG = "[test_v1716_painted_views]"
SRC = {n: GJ.read(n) for n in ("ph_groups_core.js", "ph_group_switch.js", "ph_align.js", "ph_painted_view.js")}
DRIVER = r"""
globalThis.LiteGraph = { NODE_TITLE_HEIGHT: 30 };
const texts = [], log = {};
const ctx = new Proxy({}, { get: (t, k) => k === "measureText" ? (s) => ({ width: String(s).length * 6 }) : k === "fillText" ? (s) => texts.push(String(s)) : (k in t ? t[k] : () => {}), set: (t, k, v) => { t[k] = v; return true; } });
globalThis.document = { createElement: () => ({ style: {}, on: {}, getContext: () => ctx, addEventListener(k, f) { this.on[k] = f; }, getBoundingClientRect() { return { left: 100, top: 50, width: this._phW * 0.5, height: this._phH * 0.5 }; } }) };
const sw = await import("./ph_group_switch.js");
await import("./ph_align.js");
const { views } = await import("./uls_vue_views.js");
const out = { views: Object.keys(views).sort() };
const v = views.PolyhedronGroupSwitch;
class LGraphNode { constructor(t) { this.title = t; this.properties = {}; this.size = [0, 0]; } setDirtyCanvas() {} }
const node = new (sw.makeClass({ LGraphNode }))();
const G = (id, x) => ({ id, _bounding: [x, 0, 200, 200], title: "group " + id, color: "#335", flags: { ph_group: true } });
const member = { id: 9, pos: [20, 40], size: [50, 50], mode: 0, boundingRect: [20, 10, 50, 80], getBounding() { return [20, 10, 50, 80]; } };
node.graph = { _groups: [G(1, 0), G(2, 300)], _nodes: [member] };
node.size = [800, 340];
const root = { clientWidth: 640, style: {}, kids: [], querySelector() { return this.kids[0] || null; }, replaceChildren(c) { this.kids = [c]; } };
v.render(node, root);
const c = root.kids[0];
out.size = [...node.size]; out.paint = [c.width, c.height, texts.includes("group 1"), root.style.height]; out.left = node._phViewW;
const mark = (kind, id) => node._phHits.find((h) => h.kind === kind && (!id || h.group.id === id));
out.right = mark("hide", 1).x;
const at = (h) => ({ button: 0, clientX: 100 + (h.x + h.w / 2) * 0.5, clientY: 50 + (h.y + h.h / 2) * 0.5, stopPropagation() { log.stop = true; }, preventDefault() {} });
c.on.pointermove(at(mark("hide", 2))); out.hint = c.title.includes("group 2");
const s0 = v.signature(node);
c.on.pointerdown(at(mark("hide", 2))); out.hid = [...node.properties.ph_hidden]; out.stop = !!log.stop;
const s1 = v.signature(node); node.graph._groups[0].title = "renamed"; const s2 = v.signature(node); member.mode = 4; const s3 = v.signature(node);
out.sig = [s0 !== s1, s1 !== s2, s2 !== s3];
console.log(JSON.stringify(out));
"""
WANT = {"views": ["PolyhedronAlign", "PolyhedronGroupSwitch"], "size": [800, 340], "left": None, "right": 640 - 8 - 18, "hint": True, "hid": ["2"], "stop": True, "sig": [True] * 3,
        "paint": [1280, 2 * (24 + 2 * 22 + 8), True, "%dpx" % (24 + 2 * 22 + 8)]}


def evaluate(src):
    o, err = GJ.run(src, DRIVER)
    if o is None:
        return ["node driver failed: " + str(err)[-300:]]
    return ["%s %r, wanted %r" % (k, o.get(k), v) for k, v in WANT.items() if o.get(k) != v]


errs = evaluate(SRC)
MUT = [("ph_painted_view.js", "node._phViewW = w;", "", "painted for the node's old width"),
       ("ph_group_switch.js", "!this._phViewW && this.size[1] !== need", "this.size[1] !== need", "the painter sets the node's height"),
       ("ph_painted_view.js", "(clientX - rect.left) * w / Math.max(rect.width, 1e-6)", "clientX - rect.left", "the zoom forgotten"),
       ("ph_align.js", "registerPaintedView(ALIGN_TYPE", "(() => {})(ALIGN_TYPE", "Align left empty")]
for f, a, b, what in MUT:
    assert SRC[f].count(a) == 1, a
    if not evaluate(dict(SRC, **{f: SRC[f].replace(a, b)})):
        errs.append("mutation not caught: " + what)
print("%s %s" % (TAG, "FAIL: " + "; ".join(errs) if errs else "OK -- views + painting + clicks + signature, %d/%d mutations caught" % (len(MUT), len(MUT))))
sys.exit(1 if errs else 0)

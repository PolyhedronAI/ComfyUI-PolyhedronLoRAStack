/**
 * ph_group_switch.js -- v1331
 *
 * Polyhedron Group Switch: a node that switches whole groups on and off from
 * anywhere in the graph (Frank 15.11.: "Gruppen ueber weite Nodes an und
 * ausschalten"). A frontend-only node (isVirtualNode): it never reaches the
 * backend and never runs.
 *
 * THE ASSIGNMENT RULE -- because matching groups by title or colour (the old
 * group bypasser nodes) breaks the moment a group is renamed or recoloured:
 *  - a group is known by its ID, which the workflow keeps through renaming,
 *    moving and recolouring;
 *  - by default the switch lists EVERY group, nested groups indented under
 *    their parent; v1715: groups whose title starts with a number stand by that
 *    number, the others after them in reading order (left to right, then top to
 *    bottom) -- without any number it is the reading order alone;
 *  - x takes a group off THIS switch (its id goes into ph_hidden), "+ all"
 *    (v1332: "N hidden - show all", v1712: "Show") brings every group back; the hidden
 *    groups stay listed in grey under the switch's rows, a click on one brings
 *    that group back alone (v1332, Frank 15.11.: a preset switch showed three
 *    rows and nothing said that ten were hidden);
 *    v1711: after it the same place says "Hide" (v1712) -- the way
 *    back; several switches can each carry their own set;
 *  - which nodes a group holds is measured at the click, never stored.
 *
 * Per switch: off = bypass or mute; rule = free, or one at a time (switching
 * a group on switches the other listed groups off; nested groups are not
 * rivals). The row shows on / off / mixed -- read from the nodes' own modes,
 * so the row and the group's own bar button can never disagree. A click on
 * "mixed" brings the whole group back on.
 *
 * v1333 (Frank 15.11.): the switch lists only POLYHEDRON groups (flag
 * ph_group, ph_groups_core.js) -- the frontend's own groups are not its
 * business. Its title carries the Suite's hexagon, and its badge names the
 * Suite: the frontend builds a frontend-only node's def with python_module
 * "custom_nodes.frontend_only" (badge "frontend_only"); the hook
 * beforeRegisterVueAppNodeDefs hands it the module of a Suite node instead.
 * The canvas badge itself is pushed by the frontend's NodeBadge extension in
 * nodeCreated -- which never runs for a class registered straight with
 * LiteGraph (measured in 1.49.6: node.badges stays empty). So the switch
 * carries its own badge, drawn like the frontend's LGraphBadge (12px
 * sans-serif, padding 6, height 20, radius 5, #FFF on #0F1F0F); it steps
 * aside the moment the frontend adds one of its own, and hides when the
 * source badge setting is "None".
 */
import { app } from "../../scripts/app.js";
import {
    memberNodes, stateOf, nextOn, setNodes, readingOrder, rivalsOf, boundsOf,
    MODE_BYPASS, MODE_MUTE, SWITCH_TYPE, isPhGroup,
} from "./ph_groups_core.js";
import { registerPaintedView } from "./ph_painted_view.js";

export const TITLE = "\u2B21 Polyhedron Group Switch";
const HEAD_H = 24;
const ROW_H = 22;
const PAD = 8;
const INDENT = 12;
const HID_SEP = 8;         // v1332: the gap and line above the hidden groups
const HID_H = 18;          // v1332: one hidden group
const BODY = "#1a1a2a";    // ph_palette.js: the Suite's node colours
const HEAD = "#333";

// Pure (v1333): only our groups; nesting depth counts among them alone.
export function phOnly(groups) {
    return (groups || []).filter(isPhGroup);
}

// Pure (v1333): the def the frontend built for the switch gets the Suite's
// module (badge) and the hexagon title; true when a def was patched.
export function patchSwitchDef(defs) {
    return patchFrontendDef(defs, SWITCH_TYPE, TITLE);
}

// v1334: the same for every frontend-only Suite node (Polyhedron Align too).
export function patchFrontendDef(defs, name, title) {
    const list = Array.isArray(defs) ? defs : Object.values(defs || {});
    const mine = list.find((d) => d && d.name === name);
    if (!mine) return false;
    const suite = list.find((d) => d && d !== mine && typeof d.python_module === "string"
        && /PolyhedronLoRAStack/i.test(d.python_module));
    mine.python_module = suite ? suite.python_module : "custom_nodes.ComfyUI-PolyhedronLoRAStack";
    mine.display_name = title;
    mine.category = "Polyhedron/Utility";
    return true;
}

// v1334: the Suite badge on a frontend-only node (see SuiteBadge).
export function addSuiteBadge(node) {
    if (!node || !Array.isArray(node.badges)) return false;
    const mine = () => badgeFor(node.badges, mine, sourceBadgeMode(), frontendModeOf(node));
    node.badges.push(mine);
    node.badgePosition = "top-right";
    return true;
}

export const BADGE_TEXT = "PolyhedronLoRAStack";

// The badge, drawn as the frontend's LGraphBadge draws its own.
export class SuiteBadge {
    constructor(text) {
        this.text = text; this.fgColor = "#FFF"; this.bgColor = "#0F1F0F";
        this.fontSize = 12; this.padding = 6; this.height = 20; this.cornerRadius = 5;
    }
    get visible() { return (this.text || "").length > 0; }
    getWidth(ctx) {
        if (!this.visible) return 0;
        const f = ctx.font;
        ctx.font = this.fontSize + "px sans-serif";
        const w = ctx.measureText(this.text).width;
        ctx.font = f;
        return w + this.padding * 2;
    }
    draw(ctx, x, y) {
        if (!this.visible) return;
        const { font, fillStyle, textBaseline, textAlign } = ctx;
        const w = this.getWidth(ctx);
        ctx.font = this.fontSize + "px sans-serif";
        ctx.fillStyle = this.bgColor;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(x, y, w, this.height, this.cornerRadius); else ctx.rect(x, y, w, this.height);
        ctx.fill();
        ctx.fillStyle = this.fgColor;
        ctx.textBaseline = "middle";
        ctx.textAlign = "left";
        ctx.fillText(this.text, x + this.padding, y + this.height / 2 + 1);
        Object.assign(ctx, { font, fillStyle, textBaseline, textAlign });
    }
}

// Pure: our badge, or none when the frontend already gave the node one or the
// source badge is switched off.
export function badgeFor(badges, mine, mode, frontend = "array") {
    const others = (badges || []).filter((b) => b !== mine);
    return others.length || mode === "None" || frontend !== "array"
        ? new SuiteBadge("") : new SuiteBadge(BADGE_TEXT);
}

// v1335 (Frank 15.11., frontend newer than 1.49.6: "PolyhedronLoRAStack" twice).
// Pure: how the running frontend gives its nodes their source badge, read off
// the OTHER nodes of the graph -- node definitions with nodeData:
//   "array"    -- pushed into node.badges in nodeCreated (1.49.6): such a node
//                 carries entries, and our frontend-only nodes get none, so
//                 they draw their own;
//   "provider" -- drawn from the node def store for every node (1.53.10):
//                 those nodes carry no entries, and the frontend draws our
//                 badge itself, so ours stays empty;
//   null       -- no such node in the graph yet: undecided, ours stays empty.
export function frontendBadgeMode(nodes) {
    let seen = false;
    for (const n of nodes || []) {
        if (!n || n.isVirtualNode || !n.constructor || !n.constructor.nodeData) continue;
        seen = true;
        if (Array.isArray(n.badges) && n.badges.length > 0) return "array";
    }
    return seen ? "provider" : null;
}

let _frontendMode = null;     // decided once per page, from the first graph that tells

function frontendModeOf(node) {
    if (_frontendMode) return _frontendMode;
    const g = node && (node.graph || app.graph);
    _frontendMode = frontendBadgeMode(g ? g._nodes : []);
    return _frontendMode;
}

function sourceBadgeMode() {
    try {
        const s = app.extensionManager && app.extensionManager.setting;
        return s && s.get ? s.get("Comfy.NodeBadge.NodeSourceBadgeMode") : null;
    } catch (e) {
        return null;
    }
}

// Pure (v1715): the number a group's title starts with -- a circled or bracketed one (\u24EA \u2460 \u2776 \u2474 ...), or digits
// set off as a number ("01_", "2.", "3)", "4 \u00B7", "05 Load"); null for none ("3D view", "16 mm film", "8 steps").
export function numberOf(title) {
    const t = String(title || "").trim();
    const c = t.codePointAt(0) || 0;
    if (c === 0x24EA || c === 0x24FF) return 0;
    for (const [from, to, first] of [[0x2460, 0x2473, 1], [0x2474, 0x2487, 1], [0x2488, 0x249B, 1], [0x24EB, 0x24F4, 11], [0x24F5, 0x24FE, 1],
        [0x2776, 0x277F, 1], [0x2780, 0x2789, 1], [0x278A, 0x2793, 1], [0x3251, 0x325F, 21], [0x32B1, 0x32BF, 36]]) {
        if (c >= from && c <= to) return first + c - from;
    }
    const m = /^[([]?(\d{1,3})(?:\s*[._:)\]|\u00B7\u2013\u2014](?!\d)|\s+-\s|$)/.exec(t) || /^(0\d{1,2})(?![\d.,])/.exec(t);
    return m ? Number(m[1]) : null;
}

// Pure (v1715): the rows by their numbers, each group with what is nested in it; siblings are ordered among themselves.
export function byNumber(rows) {
    const root = { kids: [] }, open = [root];
    for (const row of rows || []) {
        const it = { row, kids: [] };
        open.length = Math.min(open.length, row.depth + 1);
        open[open.length - 1].kids.push(it);
        open.push(it);
    }
    const out = [];
    (function walk(n) {
        const keyed = n.kids.map((it, i) => [numberOf(it.row.group.title), i, it]);
        keyed.sort((a, b) => (a[0] === null) - (b[0] === null) || (a[0] || 0) - (b[0] || 0) || a[1] - b[1]);
        for (const [, , it] of keyed) { out.push(it.row); walk(it); }
    })(root);
    return out;
}

// Pure: the rows this switch shows.
export function rowsOf(groups, hidden) {
    const skip = new Set((hidden || []).map(String));
    return byNumber(readingOrder(phOnly(groups))).filter((r) => !skip.has(String(r.group.id)));
}

// Pure: the groups this switch hides -- only groups that still exist (the id
// of a deleted group is not counted), in the same order.
export function hiddenRowsOf(groups, hidden) {
    const want = new Set((hidden || []).map(String));
    return byNumber(readingOrder(phOnly(groups))).filter((r) => want.has(String(r.group.id)));
}

// Pure: the label of the chip that lists the hidden groups again, null when nothing is hidden (v1712: plainly "Show";
// how many there are stands in the tooltip, and the grey rows name them).
export function hiddenLabel(k) {
    return k > 0 ? "Show" : null;
}

// Pure (v1711): the way back from "show all". `last` = what that click brought back; the ids whose group is still
// there, as long as nothing is hidden now -- one click hides exactly these again.
export function againOf(groups, hidden, last) {
    if ((hidden || []).length && hiddenRowsOf(groups, hidden).length) return [];
    return hiddenRowsOf(groups, last).map((r) => String(r.group.id));
}

// Pure (v1711): what a click on one of the switch's own marks does to its properties (never to the graph).
export function clickHidden(p, kind, id, groups) {
    if (kind === "all") return { ph_hidden: [], ph_hidden_last: (p.ph_hidden || []).slice() };
    if (kind === "again") return { ph_hidden: againOf(groups, p.ph_hidden, p.ph_hidden_last), ph_hidden_last: [] };
    if (kind === "hide") return { ph_hidden: (p.ph_hidden || []).concat([String(id)]), ph_hidden_last: [] };
    if (kind === "unhide") return { ph_hidden: (p.ph_hidden || []).filter((h) => String(h) !== String(id)), ph_hidden_last: [] };
    return {};
}

// Pure (v1711): what a click does, in words -- the switch is painted, so its marks need a tooltip of their own.
export function hintOf(hit, off) {
    const name = hit && hit.group ? "\u201c" + String(hit.group.title || "untitled") + "\u201d" : "";
    switch (hit && hit.kind) {
        case "off": return "what 'off' means here: bypass (the nodes are passed by) or mute (they do not run) -- click to change";
        case "rule": return "free: every group for itself; one at a time: switching one on switches the others off -- click to change";
        case "all": return "show the hidden groups too -- 'Hide' then takes the same ones off again";
        case "again": return "take the same groups off this list again, as before 'Show' -- the groups themselves stay as they are";
        case "hide": return "take " + name + " off this list -- the group itself stays as it is";
        case "unhide": return "list " + name + " again";
        case "state": return "switch " + name + " on or off" + (off ? " (off = " + off + ")" : "");
        default: return "";
    }
}

// Pure: the height the node needs for n rows and k hidden groups.
export function heightFor(n, k = 0) {
    return HEAD_H + Math.max(1, n) * ROW_H + (k > 0 ? HID_SEP + k * HID_H : 0) + PAD;
}

function titleH() {
    return Number((globalThis.LiteGraph || {}).NODE_TITLE_HEIGHT) || 30;
}

function nodesOf(graph, group) {
    return memberNodes(graph ? graph._nodes : [], boundsOf(group), titleH());
}

function offModeOf(node) {
    return node.properties && node.properties.ph_off === "mute" ? MODE_MUTE : MODE_BYPASS;
}

function changed(node) {
    try { node.setDirtyCanvas(true, true); } catch (e) { /* ignore */ }
    try { if (app.graph.change) app.graph.change(); } catch (e) { /* ignore */ }
    try {
        const t = app.extensionManager && app.extensionManager.workflow
            && app.extensionManager.workflow.activeWorkflow
            && app.extensionManager.workflow.activeWorkflow.changeTracker;
        if (t && t.checkState) t.checkState();
    } catch (e) { /* ignore */ }
}

// Pure-ish: what a click on a row's state does (graph = { _nodes, _groups }).
export function switchGroup(graph, group, listedGroups, offMode, oneAtATime) {
    const nodes = nodesOf(graph, group);
    const on = nextOn(stateOf(nodes));
    if (on && oneAtATime) {
        for (const g of rivalsOf(group, listedGroups)) setNodes(nodesOf(graph, g), false, offMode);
    }
    setNodes(nodes, on, offMode);
    return on;
}

export function makeClass(LG) {
    class GroupSwitch extends LG.LGraphNode {
        constructor(title) {
            super(title || TITLE);
            this.isVirtualNode = true;
            this.serialize_widgets = false;
            this.properties = Object.assign({ ph_hidden: [], ph_off: "bypass", ph_rule: "free" }, this.properties || {});
            this.color = HEAD;
            this.bgcolor = BODY;
            this.size = [320, heightFor(3)];
            this._phHits = [];
            addSuiteBadge(this);     // top right, as the frontend places its own badge
        }

        computeSize() {
            const graph = this.graph || app.graph;
            const gs = graph ? graph._groups || [] : [];
            const n = graph ? rowsOf(gs, this.properties.ph_hidden).length : 1;
            const k = hiddenRowsOf(gs, this.properties.ph_hidden).length;
            return [Math.max(this.size ? this.size[0] : 320, 240), heightFor(n, k)];
        }

        onDrawForeground(ctx) {
            if (this.flags && this.flags.collapsed) return;
            const graph = this.graph || app.graph;
            if (!graph) return;
            const rows = rowsOf(graph._groups || [], this.properties.ph_hidden);
            const hiddenRows = hiddenRowsOf(graph._groups || [], this.properties.ph_hidden);
            const need = heightFor(rows.length, hiddenRows.length);
            if (!this._phViewW && this.size[1] !== need) this.size[1] = need;
            const w = this._phViewW || this.size[0];          // v1716: under Nodes 2.0 the width of its view (ph_painted_view.js)
            const hits = [];
            ctx.save();
            ctx.font = "12px Arial";
            ctx.textBaseline = "middle";

            // header: off mode, rule, "+ all"
            const chips = [
                { kind: "off", label: this.properties.ph_off === "mute" ? "off = mute" : "off = bypass" },
                { kind: "rule", label: this.properties.ph_rule === "one" ? "one at a time" : "free" },
            ];
            const hl = hiddenLabel(hiddenRows.length);
            if (hl) chips.push({ kind: "all", label: hl });
            else {                                             // v1711: and the way back
                const k = againOf(graph._groups || [], this.properties.ph_hidden, this.properties.ph_hidden_last).length;
                if (k) chips.push({ kind: "again", label: "Hide" });
            }
            let cx = PAD;
            for (const c of chips) {
                const tw = ctx.measureText(c.label).width + 14;
                ctx.fillStyle = "#2c3e5a";
                ctx.fillRect(cx, 4, tw, HEAD_H - 8);
                ctx.fillStyle = "#dddddd";
                ctx.textAlign = "left";
                ctx.fillText(c.label, cx + 7, HEAD_H / 2);
                hits.push({ kind: c.kind, x: cx, y: 4, w: tw, h: HEAD_H - 8 });
                cx += tw + 6;
            }

            if (!rows.length) {
                ctx.fillStyle = "#888888";
                ctx.fillText(hiddenRows.length ? "every Polyhedron group is hidden" : "no Polyhedron groups -- group menu or Align bar", PAD, HEAD_H + ROW_H / 2);
            }
            rows.forEach((r, i) => {
                const y = HEAD_H + i * ROW_H;
                const g = r.group;
                const state = stateOf(nodesOf(graph, g));
                const x0 = PAD + r.depth * INDENT;
                ctx.fillStyle = g.color || "#335";
                ctx.fillRect(x0, y + 5, 10, ROW_H - 10);
                // state button
                const bx = w - PAD - 18 - 6 - 64;
                const dot = state === "on" ? "#5ad25a" : (state === "mixed" ? "#e8b44a" : "#777777");
                ctx.fillStyle = "rgba(0,0,0,0.35)";
                ctx.fillRect(bx, y + 3, 64, ROW_H - 6);
                ctx.fillStyle = dot;
                ctx.beginPath();
                ctx.arc(bx + 10, y + ROW_H / 2, 4, 0, Math.PI * 2);
                ctx.fill();
                ctx.fillStyle = "#dddddd";
                ctx.textAlign = "left";
                ctx.fillText(state === "empty" ? "--" : state, bx + 19, y + ROW_H / 2);
                hits.push({ kind: "state", group: g, x: bx, y: y + 3, w: 64, h: ROW_H - 6 });
                // remove from this switch
                const xx = w - PAD - 18;
                ctx.fillStyle = "#999999";
                ctx.textAlign = "center";
                ctx.fillText("\u00d7", xx + 9, y + ROW_H / 2);
                hits.push({ kind: "hide", group: g, x: xx, y: y + 3, w: 18, h: ROW_H - 6 });
                // title, cut to the room left
                let t = String(g.title || "(untitled)");
                const room = bx - 6 - (x0 + 16);
                ctx.textAlign = "left";
                ctx.fillStyle = state === "on" ? "#e8e8e8" : "#9a9a9a";
                if (ctx.measureText(t).width > room) {
                    while (t.length > 1 && ctx.measureText(t + "\u2026").width > room) t = t.slice(0, -1);
                    t += "\u2026";
                }
                ctx.fillText(t, x0 + 16, y + ROW_H / 2);
                // the whole row (title) also switches
                hits.push({ kind: "state", group: g, x: x0, y, w: bx - x0, h: ROW_H });
            });
            // v1332: the hidden groups, grey, under a thin line; a click brings one back
            if (hiddenRows.length) {
                const top = HEAD_H + Math.max(1, rows.length) * ROW_H;
                ctx.strokeStyle = "#3a3a4a";
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(PAD, top + HID_SEP / 2 + 0.5);
                ctx.lineTo(w - PAD, top + HID_SEP / 2 + 0.5);
                ctx.stroke();
                ctx.font = "11px Arial";
                hiddenRows.forEach((r, i) => {
                    const y = top + HID_SEP + i * HID_H;
                    let t = "+ " + String(r.group.title || "(untitled)");
                    const room = w - 2 * PAD - r.depth * INDENT;
                    if (ctx.measureText(t).width > room) {
                        while (t.length > 1 && ctx.measureText(t + "\u2026").width > room) t = t.slice(0, -1);
                        t += "\u2026";
                    }
                    ctx.fillStyle = "#6f6f7f";
                    ctx.textAlign = "left";
                    ctx.fillText(t, PAD + r.depth * INDENT, y + HID_H / 2);
                    hits.push({ kind: "unhide", group: r.group, x: PAD, y, w: w - 2 * PAD, h: HID_H });
                });
            }
            ctx.restore();
            this._phHits = hits;
        }

        // v1711: the painted marks say what they do
        hintAt(pos) {
            const h = (this._phHits || []).find((q) => pos[0] >= q.x && pos[0] <= q.x + q.w && pos[1] >= q.y && pos[1] <= q.y + q.h);
            return hintOf(h, this.properties.ph_off);
        }

        onMouseMove(e, pos) {
            const cv = app.canvas && app.canvas.canvas, t = this.hintAt(pos);
            if (cv && cv.title !== t) cv.title = t;
        }

        onMouseLeave() {
            const cv = app.canvas && app.canvas.canvas;
            if (cv) cv.title = "";
        }

        onMouseDown(e, pos) {
            const graph = this.graph || app.graph;
            for (const h of this._phHits || []) {
                if (pos[0] < h.x || pos[0] > h.x + h.w || pos[1] < h.y || pos[1] > h.y + h.h) continue;
                const p = this.properties;
                if (h.kind === "off") p.ph_off = p.ph_off === "mute" ? "bypass" : "mute";
                else if (h.kind === "rule") p.ph_rule = p.ph_rule === "one" ? "free" : "one";
                else if (["all", "again", "hide", "unhide"].includes(h.kind)) Object.assign(p, clickHidden(p, h.kind, h.group && h.group.id, graph._groups || []));
                else if (h.kind === "state") {
                    const listed = rowsOf(graph._groups || [], p.ph_hidden).map((r) => r.group);
                    switchGroup(graph, h.group, listed, offModeOf(this), p.ph_rule === "one");
                }
                changed(this);
                return true;
            }
            return false;
        }
    }
    GroupSwitch.title = TITLE;
    GroupSwitch.category = "Polyhedron/Utility";
    GroupSwitch.description = "Switches whole groups on and off from anywhere: one row per group, "
        + "known by its id (renaming, moving and recolouring break nothing). x takes a group off this "
        + "switch; the hidden groups stay listed in grey below, a click brings one back, 'Show' brings every one and 'Hide' takes the same ones off again. Off = bypass or mute; free or one at a time. "
        + "Frontend only, never runs.";
    return GroupSwitch;
}

// Pure (v1716): all the switch shows, in one string -- its view under Nodes 2.0 is painted anew when this changes.
export function signatureOf(node, graph) {
    const gs = (graph && graph._groups) || [], p = node.properties;
    return JSON.stringify([p.ph_off, p.ph_rule, p.ph_hidden, p.ph_hidden_last,
        rowsOf(gs, p.ph_hidden).map((r) => [r.group.id, r.depth, r.group.title, r.group.color, stateOf(nodesOf(graph, r.group))]),
        hiddenRowsOf(gs, p.ph_hidden).map((r) => [r.group.id, r.group.title])]);
}

registerPaintedView(SWITCH_TYPE, "ph_switch_view", (node) => node.computeSize()[1], (node) => signatureOf(node, node.graph || app.graph));

app.registerExtension({
    name: "polyhedron.group_switch",
    beforeRegisterVueAppNodeDefs(defs) {
        try { patchSwitchDef(defs); } catch (e) { /* the badge stays the frontend's */ }
    },
    registerCustomNodes() {
        const LG = globalThis.LiteGraph;
        if (!LG || !LG.LGraphNode || !LG.registerNodeType) {
            console.warn("[PLS] ph_group_switch: LiteGraph not reachable, node not registered");
            return;
        }
        if (LG.registered_node_types && LG.registered_node_types[SWITCH_TYPE]) return;
        LG.registerNodeType(SWITCH_TYPE, makeClass(LG));
    },
});

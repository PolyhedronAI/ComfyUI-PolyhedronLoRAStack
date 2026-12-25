// Polyhedron Defect Generator -- the pane of the node.
//  - v1692: the marks of the seed as running tiles (the server makes them: nodes/ph_film_generator.py tiles(), POST
//    /pls/film/generator; the thumbnails are the Defect Bank's, /uls/defects/thumb?made=1). A tile stands still and
//    runs while the pointer is on it. A CLICK puts a mark into a selection of one's own or takes it out again; the
//    selection is kept in the widget `picks` as names of marks (kind, seed, try, capped) and plays instead of the seed's
//    stock. Another seed shows other marks; the selection stays. `random_seed` wired: that seed's marks are shown and
//    play, the selection rests.
//  - Below: per kind its size (a number field) and the varieties that are made (buttons). Kept in the widget `shape`.
//  - The plain logic (shapeOf, setShape, refKey, togglePick, requestOf) is exported and run by the guard in node.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { VARIETIES, SIZE, KINDS } from "./ph_film_monitor.js";
import { showWidget, freezeTile, hoverTile } from "./ph_defect_browser.js";
import { wiredNumber, isWired } from "./ph_fx_core.js";

const W = (node, name) => (node.widgets || []).find((w) => w.name === name);
export function shapeOf(text) {
    let v = null;
    try { v = JSON.parse(String(text || "").trim() || "{}"); } catch (e) { v = null; }
    return v && typeof v === "object" && !Array.isArray(v) ? v : {};
}
/** what: "size" (a number, held to SIZE; 1 = as measured) | "var:<variety>" (made or not; the last one of a kind stays) -> the new text, or null */
export function setShape(text, kind, what, value) {
    if (!KINDS.includes(kind)) return null;
    const shape = shapeOf(text), o = Object.assign({}, shape[kind] || {});
    if (what === "size") {
        const v = Math.min(Math.max(Number(value) || 1, SIZE[0]), SIZE[1]);
        if (Math.abs(v - 1) < 1e-6) delete o.size; else o.size = Math.round(v * 1000) / 1000;
    } else if (what.startsWith("var:")) {
        const name = what.slice(4), no = new Set(o.no || []);
        if (!VARIETIES[kind].includes(name)) return null;
        if (value) no.delete(name); else no.add(name);
        if (no.size >= VARIETIES[kind].length) return null;
        if (no.size) o.no = VARIETIES[kind].filter((n) => no.has(n)); else delete o.no;
    } else return null;
    if (Object.keys(o).length) shape[kind] = o; else delete shape[kind];
    return Object.keys(shape).length ? JSON.stringify(shape) : "";
}
// ---- the selection: names of marks (= ph_film_synth.ref_of)
export const refKey = (r) => [r.k, r.s, r.t, r.c ? 1 : 0, (r.no || []).join("|")].join("/");
export function picksOf(text) {
    let v = null;
    try { v = JSON.parse(String(text || "").trim() || "[]"); } catch (e) { v = null; }
    return Array.isArray(v) ? v.filter((r) => r && typeof r === "object" && KINDS.includes(r.k) && Number.isFinite(Number(r.s)) && Number(r.t) > 0) : [];
}
/** a tile clicked: its mark goes into the selection, or out of it -> the new list */
export function togglePick(picks, ref) {
    const k = refKey(ref);
    return picks.some((r) => refKey(r) === k) ? picks.filter((r) => refKey(r) !== k) : picks.concat([ref]);
}
export const picksText = (picks) => (picks.length ? JSON.stringify(picks) : "");
/** what the server is asked: the seed shown (a wired random_seed before the field), variety, cap, the varieties left out,
 *  and of the selection only the marks whose tiles are not known yet (known: a set of refKey) -- a click asks nothing */
export function requestOf(v, known) {
    const shape = shapeOf(v.shape), no = {};
    for (const k of KINDS) if (shape[k] && Array.isArray(shape[k].no) && shape[k].no.length) no[k] = { no: shape[k].no };
    return { seed: Math.floor(Number(v.random === undefined ? v.seed : v.random) || 0) % 2147483647, variety: String(v.variety || "normal"), cap: !!v.cap, shape: no,
             picks: picksOf(v.picks).filter((r) => !(known && known.has(refKey(r)))) };
}

export const PANE_MIN = 640, MIN_W = 760;
const CSS = `
.ph-dgn { display:flex; flex-direction:column; gap:6px; width:100%; height:100%; min-height:0; box-sizing:border-box; color:#cfd9e6; font:11px/1.3 system-ui,sans-serif; }
.ph-dgn button { background:linear-gradient(#34476a,#2a3a57); color:#e8eefb; border:1px solid #4d6898; border-radius:4px; font:11px/1 system-ui,sans-serif; padding:4px 8px; cursor:pointer; white-space:nowrap; }
.ph-dgn button:hover { border-color:#7f9cd0; }
.ph-dgn button.on { background:#2f5d8f; border-color:#8cc8ff; color:#fff; }
.ph-dgn button.off { background:#1a2230; border-color:#33445c; color:#7f93ab; text-decoration:line-through; }
.ph-dgn-bar { display:flex; flex-wrap:wrap; gap:5px; align-items:center; flex:none; }
.ph-dgn-bar span { color:#9fb2c8; }
.ph-dgn-say { flex:none; color:#cfe3ff; background:#12202f; border:1px solid #2f5d8f; border-radius:4px; padding:4px 7px; line-height:1.35; }
.ph-dgn-say.rest { background:#2a2313; border-color:#8a6d2a; color:#f1dca6; }
.ph-dgn-body { flex:1 1 auto; display:flex; gap:6px; min-height:180px; contain:size; }   /* v1702: the tiles do not make the node taller (Nodes 2.0) */
.ph-dgn-grid { flex:1 1 auto; min-width:0; overflow:hidden auto; display:grid; grid-template-columns:repeat(auto-fill,minmax(92px,1fr)); grid-auto-rows:92px; gap:5px; align-content:start; background:#0b1017; border:1px solid #2b3a4d; border-radius:6px; padding:5px; overscroll-behavior:contain; }
.ph-dgn-mine { flex:0 0 212px; overflow:hidden auto; background:#12181f; border:1px solid #2b3a4d; border-radius:6px; padding:5px; display:grid; grid-template-columns:repeat(2,1fr); grid-auto-rows:92px; gap:5px; align-content:start; overscroll-behavior:contain; }
.ph-dgn-mine .head { grid-column:1 / -1; height:auto; color:#cfe3ff; font-weight:600; align-self:start; }
.ph-dgn-mine .head small { display:block; color:#7f93ab; font-weight:400; margin-top:2px; }
.ph-dgn-tile { position:relative; background:#16365c; border:2px solid #24476f; border-radius:5px; overflow:hidden; cursor:pointer; }
.ph-dgn-tile.dark { background:#b9c7d6; }
.ph-dgn-tile.in { border-color:#ffd166; box-shadow:0 0 0 1px #ffd166 inset; }
.ph-dgn-tile img, .ph-dgn-tile canvas { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; display:block; }
.ph-dgn-tile .cap { position:absolute; left:0; right:0; bottom:0; background:#0b1017cc; color:#cfe3ff; font-size:9px; padding:1px 4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; pointer-events:none; }
.ph-dgn-tile .mark { position:absolute; right:2px; top:2px; background:#ffd166; color:#1a1300; font-weight:700; font-size:10px; border-radius:3px; padding:0 4px; pointer-events:none; }
.ph-dgn-msg { grid-column:1 / -1; color:#9fb2c8; padding:14px; line-height:1.5; }
.ph-dgn-kinds { flex:none; background:#12181f; border:1px solid #2b3a4d; border-radius:6px; padding:4px 8px; }
.ph-dgn-kind { display:flex; flex-wrap:wrap; align-items:center; gap:4px 6px; border-top:1px solid #2b3a4d; padding:4px 0; }
.ph-dgn-kind:first-child { border-top:none; }
.ph-dgn-kind b { flex:0 0 64px; color:#cfe3ff; }
.ph-dgn-kind small { color:#7f93ab; }
.ph-dgn-kind small.what { flex:0 0 46px; text-align:right; }   /* v1697: "width x" and "size x" take the same room -- the rows stand in line */
.ph-dgn-kind button { font-size:10px; padding:3px 6px; }
.ph-dgn input[type=number] { width:60px; background:#1c2634; color:#e8eefb; border:1px solid #4d6898; border-radius:4px; font:11px/1 system-ui,sans-serif; padding:3px 4px; }
`;
function style() {
    if (document.getElementById("ph-dgn-css")) return;
    const s = document.createElement("style");
    s.id = "ph-dgn-css"; s.textContent = CSS; document.head.append(s);
}
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const quiet = (e) => { for (const ev of ["pointerdown", "click", "dblclick", "keydown", "wheel"]) e.addEventListener(ev, (x) => x.stopPropagation(), ev === "wheel" ? { passive: true } : undefined); return e; };
function button(text, title, fn, cls) {
    const b = el("button", cls || "", text);
    b.title = title;
    b.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    b.addEventListener("click", (ev) => { ev.stopPropagation(); fn(ev); });
    return b;
}

class Generator {
    constructor(node) {
        style();
        this.node = node; this.kind = "all"; this.key = ""; this.data = null; this.error = ""; this.busy = false; this.sideKey = "";
        this.known = new Map(); this.gridKey = ""; this.stamp = 0;      // tiles by the name of their mark; what the grid shows
        this.root = el("div", "ph-dgn");
        this.root.setAttribute("data-pls-pane", "defect generator");   // v1702
        this.bar = el("div", "ph-dgn-bar"); this.say = el("div", "ph-dgn-say");
        this.grid = quiet(el("div", "ph-dgn-grid")); this.mine = quiet(el("div", "ph-dgn-mine"));
        const body = el("div", "ph-dgn-body"); body.append(this.grid, this.mine);
        this.kinds = el("div", "ph-dgn-kinds");
        this.root.append(this.bar, this.say, body, this.kinds);
        this.timer = setInterval(() => { try { this.watch(); } catch (e) { /* view only */ } }, 400);
        this.watch();
    }
    values() {
        const v = (n, d) => { const w = W(this.node, n); return w ? w.value : d; };
        return { seed: v("seed", 0), variety: v("variety", "normal"), cap: v("cap", true), shape: v("shape", ""), picks: v("picks", ""),
                 random: isWired(this.node, "random_seed") ? (wiredNumber(this.node, "random_seed") ?? 0) : undefined };
    }
    watch() {
        if (!this.root.isConnected) return;
        const v = this.values(), req = requestOf(v, this.known), key = JSON.stringify(req);
        const side = key + "|" + v.shape + "|" + v.picks + "|" + this.kind + "|" + (v.random !== undefined);
        if (key !== this.key && !this.busy) {
            this.key = key; this.busy = true; this.error = "";
            this.draw(v, true);
            api.fetchApi("/pls/film/generator", { method: "POST", headers: { "Content-Type": "application/json" }, body: key })
                .then((r) => r.json()).then((j) => { if (!j.ok) throw new Error(j.error || "no answer"); this.data = j; this.stamp++;
                    for (const q of (j.items || []).concat(j.picked || [])) this.known.set(refKey(q.ref), q);
                    this.lost = (this.lost | 0) + (j.lost | 0); })
                .catch((e) => { this.error = String(e && e.message || e); })
                .finally(() => { this.busy = false; this.sideKey = ""; });
        }
        if (side !== this.sideKey && !this.busy) { this.sideKey = side; this.draw(v, false); }
    }
    setPicks(list) { const w = W(this.node, "picks"); if (!w) return; w.value = picksText(list); this.node.setDirtyCanvas?.(true, true); this.sideKey = ""; this.watch(); }
    tile(q, inSel, title, fn) {
        const t = el("div", "ph-dgn-tile" + (q.light ? "" : " dark") + (inSel ? " in" : "")), img = el("img");
        img.alt = "";
        img.addEventListener("load", () => { if (!img.dataset.hover && img.dataset.still !== "held" && freezeTile(img) === "held") img.dataset.still = "held"; });
        img.dataset.src = api.apiURL("/uls/defects/thumb?made=1&id=" + q.id);
        img.src = img.dataset.src;
        t.title = q.type + " \u00b7 " + (q.light ? "light" : "dark") + " \u00b7 " + q.size + " % of the picture's width \u00b7 seed " + q.ref.s + "\n" + title;
        t.dataset.ref = refKey(q.ref);
        t.append(img, el("div", "cap", q.type + " \u00b7 " + q.size + " %"));
        if (inSel) t.append(el("div", "mark", "\u2713"));
        t.addEventListener("pointerdown", (ev) => ev.stopPropagation());
        t.addEventListener("pointerenter", () => hoverTile(img, true, true));
        t.addEventListener("pointerleave", () => hoverTile(img, false, true));
        t.addEventListener("click", (ev) => { ev.stopPropagation(); fn(); });
        return t;
    }
    draw(v, loading) {
        const d = this.data, picks = picksOf(v.picks), have = new Set(picks.map(refKey)), random = v.random !== undefined;
        const items = (d && d.items) || [], shown = items.filter((q) => this.kind === "all" || q.type === this.kind);
        // the bar: kinds, another seed, the whole view into the selection
        const bar = [el("span", "", "show")];
        for (const k of ["all"].concat(KINDS)) {
            const n = k === "all" ? items.length : items.filter((q) => q.type === k).length;
            bar.push(button(k + " " + n, k === "all" ? "every kind" : "only " + k, () => { this.kind = k; this.sideKey = ""; this.watch(); }, this.kind === k ? "on" : ""));
        }
        if (!random) {
            bar.push(button("another seed", "other marks to choose from: a new seed in the field above (your selection stays)", () => {
                const w = W(this.node, "seed"); if (w) { w.value = Math.floor(Math.random() * 2147483647); this.node.setDirtyCanvas?.(true, true); } }),
                button("take these " + shown.length, "all marks shown now go into your selection", () => { let p = picksOf((W(this.node, "picks") || {}).value); for (const q of shown) if (!p.some((r) => refKey(r) === refKey(q.ref))) p = p.concat([q.ref]); this.setPicks(p); }));
            if (picks.length) bar.push(button("clear selection", "empty your selection: all marks of the seed play again", () => this.setPicks([])));
        }
        this.bar.replaceChildren(...bar);
        // what plays
        this.say.className = "ph-dgn-say" + (random && picks.length ? " rest" : "");
        this.say.textContent = random ? "random_seed is wired (seed " + (d ? d.seed : "...") + "): its marks play, every run its own" + (picks.length ? " -- your selection of " + picks.length + " rests." : ".")
            : picks.length ? "By hand: the " + picks.length + " mark(s) of your selection play, whatever the seed stands on. Click a tile to add or remove it."
            : "All " + items.length + " marks of seed " + (d ? d.seed : "...") + " play. Click tiles to put a selection together by hand -- then only those play.";
        // the seed's marks
        if (this.error) this.grid.replaceChildren(el("div", "ph-dgn-msg", "not drawn: " + this.error));
        else if (!d || (loading && !items.length)) this.grid.replaceChildren(el("div", "ph-dgn-msg", "making the marks of this seed ... (some seconds, once)"));
        else if (!loading && this.gridKey === this.stamp + "|" + this.kind + "|" + random) {      // only the selection changed: the tiles stay, their frames change
            for (const t of this.grid.querySelectorAll(".ph-dgn-tile")) { const on = !random && have.has(t.dataset.ref); t.classList.toggle("in", on); const m = t.querySelector(".mark"); if (on && !m) t.append(el("div", "mark", "\u2713")); if (!on && m) m.remove(); }
        } else if (!loading && ((this.gridKey = this.stamp + "|" + this.kind + "|" + random) || true)) this.grid.replaceChildren(...(shown.length ? shown.map((q) => this.tile(q, !random && have.has(refKey(q.ref)), random ? "the pointer on it: its loop runs" : "the pointer on it: its loop runs \u00b7 click: into your selection, or out of it",
            () => { if (!random) this.setPicks(togglePick(picksOf((W(this.node, "picks") || {}).value), q.ref)); })) : [el("div", "ph-dgn-msg", "No mark of this kind at this seed.")]));
        // the selection
        if (!loading || !this.mine.children.length) {
            const mine = picks.map((r) => this.known.get(refKey(r))).filter(Boolean), head = el("div", "head", "Your selection: " + picks.length);
            head.append(el("small", "", !picks.length ? "empty -- the seed's marks play" : KINDS.filter((k) => picks.some((r) => r.k === k)).map((k) => k + " " + picks.filter((r) => r.k === k).length).join(" \u00b7 ") + (picks.length > mine.length && !this.busy ? " \u00b7 " + (picks.length - mine.length) + " could not be made again" : "")));
            this.mine.replaceChildren(head, ...mine.map((q) => this.tile(q, true, "click: out of your selection", () => this.setPicks(picksOf((W(this.node, "picks") || {}).value).filter((r) => refKey(r) !== refKey(q.ref))))));
        }
        // per kind: size and varieties
        if (!loading) {
            const w = W(this.node, "shape"), shape = shapeOf(v.shape), out = [];
            const set = (kind, what, value) => { const t = setShape(w.value, kind, what, value); if (t === null) return; w.value = t; this.node.setDirtyCanvas?.(true, true); this.sideKey = ""; this.watch(); };
            for (const k of KINDS) {
                const sh = shape[k] || {}, row = el("div", "ph-dgn-kind"), num = quiet(el("input"));
                num.type = "number"; num.min = SIZE[0]; num.max = SIZE[1]; num.step = 0.05; num.value = String(sh.size || 1);
                num.title = k === "line" ? "how wide the running lines are: 1 = as measured" : "how large the " + k + " marks are: 1 = as measured (the generator's own marks; picked defects of the Defect Bank keep their size)";
                num.addEventListener("change", () => set(k, "size", num.value));
                row.append(el("b", "", k), el("small", "what", k === "line" ? "width \u00d7" : "size \u00d7"), num, el("small", "", "makes"));
                for (const name of VARIETIES[k]) {
                    const on = !(sh.no || []).includes(name);
                    row.append(button(name, on ? "the generator makes this variety -- click: leave it out (the others take its place; the last one stays)" : "left out -- click: make it again", () => set(k, "var:" + name, !on), on ? "on" : "off"));
                }
                out.push(row);
            }
            this.kinds.replaceChildren(...out);
        }
    }
    kill() { clearInterval(this.timer); }
}

app.registerExtension({
    name: "polyhedron.defect_generator",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "ULSDefectGenerator") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            const node = this;
            for (const n of ["shape", "picks"]) showWidget(W(node, n), false);
            const g = node._dgn = new Generator(node);
            const pw = node.addDOMWidget("ph_defect_generator", "div", g.root, { serialize: false, hideOnZoom: false, getMinHeight: () => PANE_MIN });
            if (pw) pw.serialize = false;
            if (!node.size || node.size[0] < MIN_W) node.setSize([Math.max(MIN_W, 980), Math.max(node.size ? node.size[1] : 0, 860)]);
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            onConfigure?.apply(this, arguments);
            setTimeout(() => { try { for (const n of ["shape", "picks"]) showWidget(W(this, n), false); if (this._dgn) { this._dgn.sideKey = ""; this._dgn.watch(); } } catch (e) { /* view only */ } }, 0);
        };
        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () { if (this._dgn) this._dgn.kill(); onRemoved?.apply(this, arguments); };
    },
});

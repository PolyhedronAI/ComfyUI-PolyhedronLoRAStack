// Polyhedron Defect Bank -- the film defect browser (v1628), the recipe (v1629).
//  - kind "library (pick in the browser)": the node shows every harvested defect as a running tile. Filters on top
//    (kinds, set, light or dark, order), the tiles below. The cross on a tile hides a defect for good (defects/hidden.json -- no file is deleted),
//    "hidden" shows those and brings them back.
//  - the selection lives in the widget `picks` (JSON: the picks and the numbers per kind), so it is saved with the
//    workflow and goes into the prompt as it is. The filters live in node.properties.
//  - the recipe: under the tiles one row per picked kind -- how often it comes in 240 frames and how strong, lines also
//    how long they stay; in "picked only" every tile has its own two numbers against the others of its kind. Saved by
//    name on the server, loaded again in any workflow. Every change is told to the page ("pls-defect-recipe"), so an
//    FX Film that hangs on `bank` shows it at once.
//  - the other fields belong to the other kinds: they are hidden here and come back with them, the pane the other way
//    round. Every mode keeps its own node size.
//  - a tile's picture is loaded when it comes into view and let go when it leaves (a few hundred running pictures at
//    once would fill the browser's memory).
//  - v1638: "pause" stops every tile on the picture it shows (drawn once into a canvas, the running picture let go);
//    "play" lets them run again. Kept in node.properties with the filters. v1640: paused is the default.
//  - v1681: a double click on a tile puts the defect into the list beside the tiles ("in the film"); every entry has
//    its tick, its two numbers against the others of its kind and a cross that takes it out again. A single click
//    changes nothing. The list IS the recipe's `picks`: starter mix, random draw and a loaded recipe fill it too.
//  - v1684: "generator" shows the marks a film made fresh will play as tiles (made by the server, kept nowhere). A
//    double click puts one into the library, set "from_generator", and into the list.
//  - v1671: a held tile runs its loop while the pointer is on it.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

export const KIND_LIBRARY = "library (pick in the browser)";
export const OTHER_FIELDS = ["threshold", "save_as", "scan_folder", "colour"];
export const MIN_W = 760, MIN_H = 960, PANE_MIN = 560;
const PROP = "ph_defects", HID = "pls-hidden:";
const W = (node, name) => (node.widgets || []).find((w) => w.name === name);
export const ORDERS = [["kind", "by kind"], ["large", "largest first"], ["small", "smallest first"], ["strong", "strongest first"], ["set", "by set"]];

// ---------------------------------------------------------------------------------------------- plain logic
// = KINDS, LIMITS and EACH of nodes/ph_film_recipe.py (guard test_v1629 holds them equal)
export const RECIPE = {"line": {"often": 2, "strong": 0.45, "stay": 1}, "scratch": {"often": 3, "strong": 1}, "hair": {"often": 2, "strong": 1}, "dust": {"often": 14, "strong": 1}, "dirt": {"often": 8, "strong": 1}, "abrasion": {"often": 1, "strong": 1}};
export const LIMITS = {"often": [0, 400], "strong": [0, 3], "stay": [0.05, 10]};
export const EACH = {"often": [0, 20], "strong": [0, 3]};
export const STARTER = { line: 3, scratch: 4, hair: 6, dust: 14, dirt: 10, abrasion: 2 };   // the starter mix
// v1641: the wear levels of ph_film_recipe.WEAR, weakest first; "random draw" asks the server for one
export const WEAR = ["faint (barely visible)", "light wear", "worn print", "heavily worn", "badly scratched"];
// v1661: the numbers per kind of every wear level (= ph_film_recipe.wear_kinds, guard test_v1661 holds them equal). A film
// made fresh shows them as rows and takes numbers of one's own on top of its level (the recipe's "kinds").
export const WEAR_KINDS = {"faint (barely visible)": {"line": {"often": 0.6, "strong": 0.3, "stay": 0.6}, "scratch": {"often": 1.0, "strong": 0.7}, "hair": {"often": 0.7, "strong": 0.7}, "dust": {"often": 4.0, "strong": 0.7}, "dirt": {"often": 2.5, "strong": 0.7}, "abrasion": {"often": 0.0, "strong": 0.7}}, "light wear": {"line": {"often": 1.2, "strong": 0.38, "stay": 0.8}, "scratch": {"often": 2.0, "strong": 0.9}, "hair": {"often": 1.2, "strong": 0.9}, "dust": {"often": 8.0, "strong": 0.9}, "dirt": {"often": 5.0, "strong": 0.9}, "abrasion": {"often": 0.5, "strong": 0.9}}, "worn print": {"line": {"often": 2.0, "strong": 0.45, "stay": 1.0}, "scratch": {"often": 3.0, "strong": 1.0}, "hair": {"often": 2.0, "strong": 1.0}, "dust": {"often": 14.0, "strong": 1.0}, "dirt": {"often": 8.0, "strong": 1.0}, "abrasion": {"often": 1.0, "strong": 1.0}}, "heavily worn": {"line": {"often": 5.0, "strong": 0.55, "stay": 1.5}, "scratch": {"often": 40.0, "strong": 2.0}, "hair": {"often": 10.0, "strong": 1.6}, "dust": {"often": 45.0, "strong": 1.2}, "dirt": {"often": 20.0, "strong": 1.2}, "abrasion": {"often": 4.0, "strong": 1.4}}, "badly scratched": {"line": {"often": 12.0, "strong": 0.7, "stay": 2.0}, "scratch": {"often": 140.0, "strong": 2.6}, "hair": {"often": 24.0, "strong": 2.0}, "dust": {"often": 110.0, "strong": 1.4}, "dirt": {"often": 40.0, "strong": 1.3}, "abrasion": {"often": 10.0, "strong": 1.6}}};
const sameKinds = (a, b) => JSON.stringify(a) === JSON.stringify(b);
export function freshKinds(level, given) {
    const base = WEAR_KINDS[level] || RECIPE, out = {};
    for (const k in base) { out[k] = {}; for (const f in base[k]) out[k][f] = given && given[k] && given[k][f] !== undefined ? hold(given[k][f], LIMITS[f], base[k][f]) : base[k][f]; }
    return out;
}
const hold = (v, lim, d) => { v = Number(v); return Number.isFinite(v) ? Math.min(lim[1], Math.max(lim[0], v)) : d; };

export function parseKinds(text) {
    let v = null;
    try { v = JSON.parse(String(text || "")); } catch (e) { /* none: the defaults */ }
    const given = (v && !Array.isArray(v) && v.kinds) || {}, out = {};
    for (const k in RECIPE) { out[k] = {}; for (const f in RECIPE[k]) out[k][f] = given[k] && given[k][f] !== undefined ? hold(given[k][f], LIMITS[f], RECIPE[k][f]) : RECIPE[k][f]; }
    return out;
}
// v1645: nothing picked and a wear level "made fresh": the recipe names only the level and a seed -- the marks are made when the workflow runs
// v1654: the switches of a film made fresh -- what the recipe may hold besides the level and the seed; the first
// choice is the default and is not written (= FRESH of nodes/ph_film_recipe.py, guard test_v1654 holds them equal)
// v1677: a film made fresh may play WITH picked defects -- "play": "both" | "made" | "picked" (= PLAYS of
// nodes/ph_film_recipe.py); "off": the kinds the generator leaves out; a pick with "on": false is left out. Without
// picks there is no "play" (the recipe reads as before v1677).
export const recipeText = (picks, kinds, fresh) => (fresh && fresh.level && (fresh.play || !picks.length) ? JSON.stringify(freshOut(fresh, picks))
    : (picks.length ? JSON.stringify({ v: 2, picks, kinds }) : ""));
export const PLAYS = ["both", "made", "picked"];
const KIND_ORDER = ["line", "scratch", "hair", "dust", "dirt", "abrasion"];
export const FRESH = {"gate": ["auto", "none", "clean gate", "worn gate", "rounded gate", "curved sides", "perforated strip", "super 8", "16 mm one side", "35 mm strip", "projected"], "leak": ["auto", "none", 0.5, 1, 2, 3, 6, 12, 30], "leak_tone": ["auto", "warm", "white", "red", "burn", "amber", "violet", "cyan"], "slip": ["auto", "none", 0.5, 1, 2, 4, 12, 30, "hopping"], "time": ["episodes", "even", "steady", "slow drift", "leader", "bursts", "running lines"], "film": ["auto", "black and white", "colour"], "cadence": ["as the clip", 18, 16, 12], "leak_as": ["auto", "flashes", "glow", "standing glow"], "screen": ["auto", "none", "projected"], "hole": ["light", "dark"], "lamp": ["auto", "none", "hot spot"], "floor": ["auto", "none", "some", "much"]};
// v1663: named looks (= ph_film_recipe.LOOKS, guard test_v1663 holds them equal) -- the wear level and every switch at once
export const LOOKS = {"home movie on the wall": {"level": "worn print", "film": "colour", "gate": "projected", "leak": "none", "leak_tone": "amber", "floor": "auto", "leak_as": "auto", "slip": "none", "time": "slow drift", "cadence": 16, "screen": "projected", "lamp": "auto", "hole": "light"}, "super 8 home movie": {"level": "worn print", "film": "colour", "gate": "super 8", "leak": "none", "leak_tone": "amber", "floor": "auto", "leak_as": "standing glow", "slip": "hopping", "screen": "auto", "lamp": "auto", "hole": "light", "time": "slow drift", "cadence": 18}, "super 8 violet": {"level": "heavily worn", "film": "colour", "gate": "super 8", "leak": 12, "leak_tone": "violet", "floor": "auto", "leak_as": "flashes", "slip": "hopping", "screen": "auto", "lamp": "auto", "hole": "light", "time": "steady", "cadence": "as the clip"}, "burnt leader": {"level": "heavily worn", "film": "colour", "gate": "rounded gate", "leak": 20, "leak_tone": "burn", "floor": "auto", "leak_as": "flashes", "slip": "auto", "screen": "auto", "lamp": "auto", "hole": "light", "time": "bursts", "cadence": "as the clip"}, "orange dust": {"level": "badly scratched", "film": "colour", "gate": "none", "leak": 12, "leak_tone": "amber", "floor": "much", "leak_as": "flashes", "slip": "none", "screen": "auto", "lamp": "auto", "hole": "light", "time": "steady", "cadence": 12}, "cyan burn": {"level": "worn print", "film": "colour", "gate": "none", "leak": 20, "leak_tone": "cyan", "floor": "auto", "leak_as": "auto", "slip": "none", "screen": "auto", "lamp": "auto", "hole": "light", "time": "steady", "cadence": "as the clip"}, "worn black-and-white leader": {"level": "badly scratched", "film": "black and white", "gate": "16 mm one side", "leak": 12, "leak_tone": "white", "floor": "auto", "leak_as": "flashes", "slip": "auto", "screen": "auto", "lamp": "auto", "hole": "light", "time": "leader", "cadence": 12}, "hollywood studio print": {"level": "heavily worn", "film": "black and white", "gate": "rounded gate", "leak": "none", "leak_tone": "auto", "floor": "auto", "leak_as": "auto", "slip": "none", "screen": "auto", "lamp": "auto", "hole": "light", "time": "running lines", "cadence": "as the clip", "kinds": {"line": {"often": 12.0, "strong": 0.8, "stay": 4.0}}}, "hollywood studio print, light": {"level": "light wear", "film": "black and white", "gate": "rounded gate", "leak": "none", "leak_tone": "auto", "floor": "auto", "leak_as": "auto", "slip": "none", "screen": "auto", "lamp": "auto", "hole": "light", "time": "running lines", "cadence": "as the clip", "kinds": {"line": {"often": 2.5, "strong": 0.55, "stay": 2.0}}}};
function freshOut(f, picks) {
    const o = { v: 2, picks: [], level: f.level, seed: f.seed, fresh: true };
    if (picks && picks.length && PLAYS.includes(f.play)) { o.picks = picks; o.play = f.play; }   // v1677
    if (f.look && LOOKS[f.look]) { o.level = LOOKS[f.look].level; o.look = f.look; return o; }   // v1663: a look carries everything
    if (Array.isArray(f.off) && f.off.length) { const off = KIND_ORDER.filter((k) => f.off.includes(k)); if (off.length) o.off = off; }
    if (f.shape && typeof f.shape === "object" && Object.keys(f.shape).length) o.shape = f.shape;      // v1679: kept as it is (the film monitor sets it)
    for (const k in FRESH) { const v = freshVal(k, f[k]); if (v !== FRESH[k][0]) o[k] = v; }
    if (f.kinds) { const kk = freshKinds(f.level, f.kinds); if (!sameKinds(kk, freshKinds(f.level))) o.kinds = kk; }   // v1661: numbers of one's own
    return o;
}
// v1658: a number of one's own for leaks and slips (the console and the recipe text take any, 0 to 60 a minute) stays
const freshVal = (k, v) => {
    const o = FRESH[k].find((c) => String(c) === String(v));
    if (o !== undefined) return o;
    if ((k === "leak" || k === "slip") && v !== null && v !== "" && typeof v !== "boolean" && isFinite(Number(v))) return Math.min(Math.max(Number(v), 0), 60);
    return FRESH[k][0];
};
export function parseFresh(text) {
    let v = null;
    try { v = JSON.parse(String(text || "")); } catch (e) { return null; }
    if (!(v && !Array.isArray(v) && v.fresh && v.level && (!(v.picks || []).length || PLAYS.includes(v.play)))) return null;
    const o = { level: String(v.level), seed: Number(v.seed) || 0 };
    if ((v.picks || []).length && PLAYS.includes(v.play)) o.play = v.play;      // v1677
    if (v.shape && typeof v.shape === "object" && !Array.isArray(v.shape) && !(v.look && LOOKS[String(v.look)])) o.shape = v.shape;   // v1679
    if (Array.isArray(v.off) && !(v.look && LOOKS[String(v.look)])) { const off = KIND_ORDER.filter((k) => v.off.includes(k)); if (off.length) o.off = off; }
    if (v.look && LOOKS[String(v.look)]) {                   // v1663: the look's level and switches, nothing else
        const L = LOOKS[String(v.look)];
        o.level = L.level; o.look = String(v.look);
        for (const k in FRESH) if (L[k] !== undefined && freshVal(k, L[k]) !== FRESH[k][0]) o[k] = freshVal(k, L[k]);
        if (L.kinds) o.kinds = freshKinds(o.level, L.kinds);     // v1687: a look may bring numbers per kind; custom keeps them
        return o;
    }
    for (const k in FRESH) if (v[k] !== undefined && freshVal(k, v[k]) !== FRESH[k][0]) o[k] = freshVal(k, v[k]);
    if (v.kinds && typeof v.kinds === "object" && !Array.isArray(v.kinds)) { const kk = freshKinds(o.level, v.kinds); if (!sameKinds(kk, freshKinds(o.level))) o.kinds = kk; }
    return o;
}

// a balanced first selection: of every kind the best drawn ones, lines that stay a while first, a little chance in it
export function starterMix(items, rnd = Math.random) {
    const out = [];
    for (const k in STARTER) {
        let c = items.filter((q) => q.type === k && !q.hidden);
        if (k === "line") { const l = c.filter((q) => (q.stay || 0) >= 8); if (l.length >= STARTER[k]) c = l; }
        if (k === "hair" || k === "scratch") { const l = c.filter((q) => q.stroke); if (l.length >= STARTER[k]) c = l; }   // whole ones, no fragments
        const ids = new Set();
        c = c.filter((q) => !ids.has(q.id) && ids.add(q.id));
        c = c.sort((a, b) => b.fit + 0.3 * b.peak - a.fit - 0.3 * a.peak).slice(0, STARTER[k] * 3);
        for (let n = 0; n < STARTER[k] && c.length; n++) { const q = c.splice(Math.floor(rnd() * c.length), 1)[0]; out.push({ set: q.set, id: q.id }); }
    }
    return out;
}

export function parsePicks(text) {
    let v;
    try { v = JSON.parse(String(text || "").trim() || "[]"); } catch (e) { return []; }
    if (v && !Array.isArray(v)) v = v.picks;                    // v1629: with its numbers; a plain list is v1628's
    const out = [], seen = new Set();
    for (const e of Array.isArray(v) ? v : []) {
        if (!e || typeof e.id !== "string") continue;
        const k = (e.set || "") + "/" + e.id;
        if (seen.has(k)) continue;
        seen.add(k);
        out.push(Object.assign({}, e, { set: e.set || "" }));
    }
    return out;
}

// the entry of an id in the selection: the same shape from another set counts as the same defect
export const pickOf = (picks, item) => picks.findIndex((p) => p.id === item.id);

export function togglePick(picks, item) {
    const i = pickOf(picks, item);
    if (i >= 0) return picks.filter((_, k) => k !== i);
    return picks.concat([{ set: item.set, id: item.id }]);
}

// v1684: what the generator's marks depend on -- the level, the seed, the kinds and varieties left out
export const madeKey = (text) => { const f = parseFresh(text); if (!f) return ""; const no = {}; for (const k in f.shape || {}) if (f.shape[k] && f.shape[k].no) no[k] = f.shape[k].no;
    return JSON.stringify([f.level, f.seed, f.off || [], no]); };

// v1681: a double click -> the selection with this defect in it (one that is there stays as it is), and an entry's cross
export const addPick = (picks, item) => (pickOf(picks, item) >= 0 ? picks : picks.concat([{ set: item.set, id: item.id }]));
export const dropPick = (picks, id) => picks.filter((p) => p.id !== id);

export function filterItems(items, f, picks) {
    const kinds = new Set(f.kinds || []);
    const ids = new Set(picks.map((p) => p.id));
    const out = items.filter((q) => (f.hid ? q.hidden : (!q.hidden || (f.only && ids.has(q.id)))) &&
        (!kinds.size || kinds.has(q.type)) && (!f.set || q.set === f.set) &&
        (!f.tone || (f.tone === "light") === q.light) && (!f.only || ids.has(q.id)));
    const by = { large: (a, b) => b.size - a.size, small: (a, b) => a.size - b.size, strong: (a, b) => b.peak - a.peak,
                 set: (a, b) => (a.set < b.set ? -1 : a.set > b.set ? 1 : 0) }[f.order];
    return by ? out.slice().sort(by) : out;
}

// how many each kind would show with the other filters as they are
export function countKinds(items, f, picks) {
    const n = {};
    for (const q of filterItems(items, Object.assign({}, f, { kinds: [], order: "" }), picks)) n[q.type] = (n[q.type] | 0) + 1;
    return n;
}

export function tileText(q) {
    return (q.size >= 10 ? q.size.toFixed(0) : q.size.toFixed(1)) + " %" + (q.stay ? " \xb7 " + (q.more ? ">" : "") + q.stay + " f" : "");
}

export function tileTitle(q) {
    return q.type + " \xb7 " + (q.light ? "light" : "dark") + " \xb7 " + q.size + " % of the picture's width" +
        (q.stay ? " \xb7 stays " + (q.more ? "at least " : "") + q.stay + " frames" : "") + "\nstrength " + Math.round(q.peak * 100) +
        " % \xb7 drawn back to " + q.fit.toFixed(2) + "\nset " + q.set + " \xb7 from " + q.file + (q.frame !== undefined ? ", frame " + q.frame : "") +
        "\n" + q.id + "\n\npointer on it: its loop runs \xb7 double click: into the list, in the film";
}

// columns and the row height in px, worked out (an aspect-ratio or a percentage let the rows collapse to the pane's height)
// v1638: a tile held still -- the picture it shows now, drawn once into a canvas that takes the picture's place; the
// running picture is let go. A picture not loaded yet is held when it comes. -> "held" | "later"
export function freezeTile(img, doc = document) {
    img.dataset.still = "1";
    if (!img.complete || !img.naturalWidth) return "later";
    const c = doc.createElement("canvas");
    c.width = img.naturalWidth; c.height = img.naturalHeight;
    c.className = "ph-dfb-still";
    c.getContext("2d").drawImage(img, 0, 0);
    const old = img.parentNode && img.parentNode.querySelector && img.parentNode.querySelector(".ph-dfb-still");
    if (old) old.remove();
    img.parentNode && img.parentNode.insertBefore(c, img);
    img.removeAttribute("src");
    img.style.display = "none";
    return "held";
}
// running again: the canvas goes, the picture comes back
export function thawTile(img) {
    delete img.dataset.still;
    const old = img.parentNode && img.parentNode.querySelector && img.parentNode.querySelector(".ph-dfb-still");
    if (old) old.remove();
    img.style.display = "";
    if (!img.getAttribute("src") && img.dataset.src) img.src = img.dataset.src;
}

// v1671: a held tile runs while the pointer is on it and is held again when the pointer leaves -> what it does now:
// "runs" (nothing is held, nothing to do) | "plays" | "held" | "later" (its picture is not there yet) | "still"
export function hoverTile(img, on, held, doc = document) {
    if (!held) return "runs";
    if (on) { img.dataset.hover = "1"; thawTile(img); return "plays"; }
    if (!img.dataset.hover) return "still";
    delete img.dataset.hover;
    if (freezeTile(img, doc) !== "held") return "later";
    img.dataset.still = "held";
    return "held";
}

// v1640: the tiles stand still unless "play" was pressed on this node (still === false)
export const stillByDefault = (f) => !(f && f.still === false);

export function gridOf(width, tile = 124, gap = 6) {
    const cols = Math.max(2, Math.floor((width + gap) / (tile + gap)));
    return { cols, row: Math.max(40, Math.round((width - (cols - 1) * gap) / cols * 0.75)) };
}

// ---------------------------------------------------------------------------------------------- the library, once for all nodes
const lib = { data: null, busy: null, gen: 0 };
export async function loadLibrary(force) {
    if (lib.data && !force) return lib.data;
    if (lib.busy) return lib.busy;
    lib.busy = (async () => {
        try {
            const r = await api.fetchApi("/uls/defects/list");
            const j = await r.json();
            if (!j.ok) throw new Error(j.error || "HTTP " + r.status);
            lib.data = j;
            lib.gen++;
            return j;
        } finally { lib.busy = null; }
    })();
    return lib.busy;
}

function toast(severity, summary, detail) {
    try { app.extensionManager.toast.add({ severity, summary, detail, life: severity === "error" ? 9000 : 4000 }); } catch (e) { /* headless */ }
}

// ---------------------------------------------------------------------------------------------- widgets shown and hidden
export function showWidget(w, on) {
    if (!w) return;
    const off = String(w.type || "").startsWith(HID);
    if (on === !off) return;
    if (!on) {
        w._pls_type = w.type;
        w._pls_hadCS = Object.prototype.hasOwnProperty.call(w, "computeSize");
        w._pls_cs = w.computeSize;
        w.type = HID + w.type;
        w.computeSize = () => [0, -4];
        w.hidden = true;
        if (w.element) { w.element.style.display = "none"; w.element.hidden = true; }
    } else {
        w.type = w._pls_type !== undefined ? w._pls_type : String(w.type).slice(HID.length);
        if (w._pls_hadCS) w.computeSize = w._pls_cs; else delete w.computeSize;
        w.hidden = false;
        if (w.element) { w.element.style.display = ""; w.element.hidden = false; }
    }
}

const CSS = `
.ph-dfb { display:flex; flex-direction:column; gap:6px; width:100%; height:100%; min-height:0; box-sizing:border-box; color:#cfd9e6; font:11px/1.3 system-ui,sans-serif; user-select:none; }
.ph-dfb input { user-select:auto; }
.ph-dfb-row { display:flex; flex-wrap:wrap; gap:4px; align-items:center; flex:none; }
.ph-dfb-fresh span { color:#9fb2c8; font:11px/1 system-ui,sans-serif; margin-left:4px; }
.ph-dfb button { background:linear-gradient(#34476a,#2a3a57); color:#e8eefb; border:1px solid #4d6898; border-radius:4px; font:11px/1 system-ui,sans-serif; padding:4px 8px; cursor:pointer; white-space:nowrap; }
.ph-dfb button:hover { border-color:#7f9cd0; background:linear-gradient(#3e5480,#314466); }
.ph-dfb button.on { background:#2f5d8f; border-color:#8cc8ff; color:#fff; }
.ph-dfb button.none { opacity:.45; }
.ph-dfb select { background:#1c2634; color:#e8eefb; border:1px solid #4d6898; border-radius:4px; font:11px/1 system-ui,sans-serif; padding:3px 4px; max-width:190px; }
.ph-dfb-gap { flex:1 1 auto; }
.ph-dfb-hold { flex:1 1 auto; position:relative; min-height:300px; }   /* the tiles never count into the node's height: the DOM renderer would make it as long as the library */
.ph-dfb-grid { position:absolute; inset:0; overflow:hidden auto; display:grid; gap:6px; align-content:start; background:#12181f; border:1px solid #2b3a4d; border-radius:6px; padding:6px; box-sizing:border-box; overscroll-behavior:contain; }
.ph-dfb-mid { flex:1 1 auto; display:flex; gap:6px; min-height:300px; }
.ph-dfb-mid .ph-dfb-hold { min-width:0; }
.ph-dfb-list { flex:0 0 256px; position:relative; display:flex; flex-direction:column; background:#12181f; border:1px solid #2b3a4d; border-radius:6px; overflow:hidden; box-sizing:border-box; }
.ph-dfb-lhead { flex:none; padding:5px 7px; color:#cfe3ff; font-weight:600; border-bottom:1px solid #2b3a4d; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ph-dfb-lbody { flex:1 1 0; min-height:0; overflow:hidden auto; padding:4px; display:flex; flex-direction:column; gap:4px; overscroll-behavior:contain; outline:none; }
.ph-dfb-lempty { color:#9fb2c8; line-height:1.5; padding:10px 6px; }
.ph-dfb-entry { flex:none; display:flex; align-items:center; gap:5px; background:#1a222d; border:1px solid #2b3a4d; border-radius:5px; padding:3px 4px; }
.ph-dfb-entry.off { opacity:.5; }
.ph-dfb-entry.flash { border-color:#f0a030; }
.ph-dfb-entry input[type=checkbox] { flex:0 0 14px; width:14px; height:14px; margin:0; accent-color:#f0a030; }
.ph-dfb-thumb { flex:0 0 48px; height:36px; position:relative; border-radius:3px; overflow:hidden; background:#1b3a5c; }
.ph-dfb-thumb.dark { background:#8fb4d0; }
.ph-dfb-thumb img, .ph-dfb-thumb canvas { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; display:block; pointer-events:none; }
.ph-dfb-etext { flex:1 1 auto; min-width:0; display:flex; flex-direction:column; gap:3px; }
.ph-dfb-ename { color:#cfe3ff; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ph-dfb-enum { display:flex; align-items:center; gap:3px; color:#9fb2c8; font-size:10px; }
.ph-dfb .ph-dfb-enum input[type=number] { width:42px; padding:1px 2px; font-size:10px; }
.ph-dfb .ph-dfb-ex { flex:0 0 20px; width:20px; height:20px; padding:0; text-align:center; }
.ph-dfb-tile { position:relative; border:2px solid transparent; border-radius:5px; overflow:hidden; cursor:pointer; background:#1b3a5c; }
.ph-dfb-tile.dark { background:#8fb4d0; }
.ph-dfb-tile:hover { border-color:#7f9cd0; }
.ph-dfb-tile.on { border-color:#f0a030; }
.ph-dfb-tile canvas.ph-dfb-still { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; display:block; pointer-events:none; }
.ph-dfb-tile img { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; display:block; pointer-events:none; }
.ph-dfb-tile.on::after { content:"\\2713"; position:absolute; top:3px; left:3px; width:17px; height:17px; border-radius:50%; background:#f0a030; color:#111; font:bold 12px/17px system-ui,sans-serif; text-align:center; }
.ph-dfb-cap { position:absolute; left:0; right:0; bottom:0; padding:2px 5px; font-size:10px; color:#eef5ff; background:linear-gradient(transparent,#0009); pointer-events:none; white-space:nowrap; overflow:hidden; }
.ph-dfb .ph-dfb-x { position:absolute; top:3px; right:3px; display:none; padding:0 5px; height:17px; line-height:15px; font-size:10px; }
.ph-dfb-tile:hover .ph-dfb-x { display:block; }
.ph-dfb-msg { grid-column:1/-1; grid-row:span 3; padding:18px 10px; color:#9fb2c8; line-height:1.5; white-space:pre-line; }
.ph-dfb input[type=number], .ph-dfb input[type=text] { background:#1c2634; color:#e8eefb; border:1px solid #4d6898; border-radius:4px; font:11px/1 system-ui,sans-serif; padding:3px 4px; box-sizing:border-box; }
.ph-dfb input[type=number] { width:56px; }
.ph-dfb input[type=range] { flex:1 1 60px; min-width:50px; height:14px; accent-color:#ff8c00; }
.ph-dfb-rec { flex:none; display:flex; flex-direction:column; gap:3px; background:#12181f; border:1px solid #2b3a4d; border-radius:6px; padding:5px 7px; }
.ph-dfb-rec:empty { display:none; }
.ph-dfb-rec .ph-dfb-row { flex-wrap:nowrap; gap:6px; color:#9fb2c8; }
.ph-dfb-rec b { flex:0 0 92px; font-weight:600; color:#cfe3ff; white-space:nowrap; }
.ph-dfb-mini { position:absolute; left:2px; right:2px; bottom:2px; display:flex; gap:3px; align-items:center; justify-content:center; background:#0b1017cc; border-radius:4px; padding:2px; color:#cfe3ff; font-size:10px; white-space:nowrap; }
.ph-dfb .ph-dfb-mini input { width:38px; flex:0 1 38px; min-width:26px; padding:2px 3px; }
.ph-dfb-sum { flex:1 1 200px; min-width:0; color:#9fb2c8; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
`;
function style() {
    if (document.getElementById("ph-dfb-css")) return;
    const s = document.createElement("style");
    s.id = "ph-dfb-css";
    s.textContent = CSS;
    document.head.appendChild(s);
}

const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
// v1654: the switch row of a film made fresh -- label and help per key of FRESH
export const FRESH_UI = [
    ["film", "film", "black and white or colour film: auto = by the picture. On colour film a light leak comes in short flashes or as a slow glow from the perforation side, and its colour runs with its strength (a deep rim, a bright core)"],
    ["gate", "window", "the frame window the film is seen through: auto = one by the seed (clean, worn or rounded edge), none = no window; curved sides, perforated strip (a 16 mm strip as scanned, a hole each side at the frame line), super 8 (a hole beside the middle of the frame, round corners) 16 mm one side and 35 mm strip (four holes a picture on both sides, the print on the film's edge) only when chosen. FX Film lays it by its gate slider (0 = not laid)"],
    ["leak", "light leaks", "light that got to the film, as episodes: auto = as often as the wear level says, none = never, or so many a minute (FX Film's damage scales it)"],
    ["leak_tone", "leak colour", "the colour of the light: auto = white on a black and white picture, burn on a colour picture. One tone: warm, white, red. A run of colours as measured on colour film: burn (red rim, orange, yellow, white core), amber (a tungsten glow), violet (violet to magenta), cyan (blue rim, cyan, green)"],
    ["floor", "fine dust", "the fine dust and short thin strokes that are on EVERY picture, new in each: auto = the timing recipe's own (episodes and even have none); none; some = 44 light and 47 dark marks a picture; much = 369 and 360 (as counted on colour clips, at the wear level 'heavily worn' -- fewer below, more above; the dust row's numbers steer it too)"],
    ["screen", "shown", "auto = as scanned, or on a wall when the window is 'projected'; none = as scanned; projected = thrown on a wall and filmed off it: the room's stray light lifts the blacks and warms them, every other picture is a little darker (the shutter against the camera), the wall around the window glows with the picture (measured on a home movie filmed off the wall)"],
    ["hole", "holes", "what the perforation shows, for a window that has one: light = lit from behind, the holes full of light that spills over their edge; dark = the strip on black or masked, the holes black"],
    ["lamp", "lamp", "the projector's light on the wall: auto = a hot spot when the film is shown on a wall -- brightest near the middle, an edge at 70 to 85 % of it, its middle a little off by the seed; none = even light. Without a wall it does nothing"],
    ["leak_as", "light comes", "how the light comes: auto = on colour film in flashes or (one time in four) as a slow glow, on black and white as a soft episode; flashes or glow = that, on either film; standing glow = one glow from the perforation side that is always there and breathes slowly, in one colour, whatever 'light leaks' says"],
    ["slip", "slips", "the picture slips in the window and the frame line shows: auto = by the wear level, none = never, or so many a minute; hopping = the perforation hops away for one or two pictures and is back, in busy stretches with calm ones between (as on a Super 8 clip) -- the picture stands; it needs a window with a perforation"],
    ["time", "time", "how the wear runs along the reel (a timing recipe): episodes = it swells and ebbs slowly, as measured on black and white film; even = spread evenly over the frames; measured on colour overlay clips: steady = nearly the same from picture to picture, new every 2 to 3 pictures; slow drift = steady, changing over a second; leader = between the two, calm and bad stretches further apart; bursts = short bad stretches, calm between"],
    ["cadence", "pictures", "how many pictures the film shows in 24 frames: as the clip, or 18, 16, 12 -- narrow film runs slower, each picture (and its marks) is held. FX Film does it when it runs"],
];
export const freshLabel = (k, c) => (typeof c === "number" ? (k === "cadence" ? c + " in 24 frames" : c + " a minute") : c === "auto" ? (k === "leak_tone" || k === "film" ? "auto (picture)" : k === "leak_as" ? "auto (by chance)" : k === "floor" ? "auto (time)" : k === "lamp" ? "auto (with a wall)" : k === "screen" ? "auto (window)" : k === "gate" ? "auto (by the seed)" : "auto (wear level)") : String(c));

function button(text, title, fn) {
    const b = el("button", "", text);
    b.title = title;
    b.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    b.addEventListener("click", (ev) => { ev.stopPropagation(); fn(ev); });
    return b;
}
// a typed number: taken on change (Enter, leaving the field, the arrows), never while it is being typed
function number(value, lim, step, title, fn) {
    const i = el("input");
    i.type = "number"; i.min = lim[0]; i.max = lim[1]; i.step = step; i.value = String(value); i.title = title;
    for (const ev of ["pointerdown", "click", "keydown", "wheel"]) i.addEventListener(ev, (e) => e.stopPropagation(), ev === "wheel" ? { passive: true } : undefined);
    i.addEventListener("change", () => { const v = hold(i.value, lim, value); i.value = String(v); fn(v); });
    return i;
}
// a slider and its number, kept together; the slider runs on a curve so that the small values have room
function slider(value, lim, top, step, title, fn) {
    const r = el("input"), to = (x) => Math.sqrt(Math.min(x, top) / top) * 1000, from = (p) => { const x = (p / 1000) ** 2 * top; return x < 10 * step ? Math.round(x / step) * step : Number(x.toPrecision(2)); };
    r.type = "range"; r.min = 0; r.max = 1000; r.step = 1; r.value = String(to(value)); r.title = title;
    r.addEventListener("pointerdown", (e) => e.stopPropagation());
    const n = number(value, lim, step, title, (v) => { r.value = String(to(v)); fn(v); });
    r.addEventListener("input", () => { n.value = String(Number(hold(from(Number(r.value)), lim, value).toFixed(2))); });
    r.addEventListener("change", () => fn(Number(n.value)));
    return [r, n];
}
function select(options, title, fn) {
    const s = el("select");
    s.title = title;
    s.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    s.addEventListener("change", () => fn(s.value));
    s._fill = (opts, value) => {
        s.replaceChildren(...opts.map(([v, t]) => { const o = el("option", "", t); o.value = v; return o; }));
        s.value = opts.some(([v]) => v === value) ? value : opts[0][0];
    };
    s._fill(options, options[0][0]);
    return s;
}

// ---------------------------------------------------------------------------------------------- the pane
class Browser {
    constructor(node) {
        this.node = node;
        this.gen = -1;
        this.tiles = new Map();
        style();
        const root = this.root = el("div", "ph-dfb");
        root.setAttribute("data-pls-pane", "defect bank");   // v1702
        this.kindRow = el("div", "ph-dfb-row");
        const row = el("div", "ph-dfb-row");
        this.setSel = select([["", "all sets"]], "show the defects of one set", (v) => this.change({ set: v }));
        this.toneSel = select([["", "light + dark"], ["light", "light only"], ["dark", "dark only"]], "light marks lie on deep blue, dark ones on pale blue", (v) => this.change({ tone: v }));
        this.orderSel = select(ORDERS, "the order of the tiles", (v) => this.change({ order: v }));
        this.hidBtn = button("hidden", "show what you took out of the library with the cross, and bring it back", () => this.change({ hid: !this.f.hid }));
        this.stillBtn = button("pause", "stop the running tiles on the picture they show (press again to let them run) -- a stopped tile runs while the pointer is on it", () => this.still(!this.held));
        this.madeBtn = button("generator", "show the marks the generator makes for this recipe (its wear level and seed) as tiles -- a double click keeps one in the library (set from_generator) and puts it into the list. Press again for the library", () => this.change({ made: !this.f.made }));
        row.append(this.setSel, this.toneSel, this.orderSel, this.madeBtn, el("div", "ph-dfb-gap"), this.stillBtn, this.hidBtn,
            button("\u21bb", "read the library again", () => this.refresh(true)));
        this.grid = el("div", "ph-dfb-grid");
        this.grid.addEventListener("wheel", (ev) => ev.stopPropagation(), { passive: true });
        // the DOM renderer gives the wheel to a widget only while the focus is inside it: take it when the pointer comes in,
        // unless something is being typed elsewhere
        this.grid.dataset.captureWheel = "true";
        this.grid.tabIndex = -1;
        this.grid.style.outline = "none";
        this.grid.addEventListener("pointerenter", () => {
            const a = document.activeElement;
            if (!a || a === document.body || a.tagName === "CANVAS" || a.tagName === "BUTTON") this.grid.focus({ preventScroll: true });
        });
        const foot = el("div", "ph-dfb-row");
        this.sum = el("div", "ph-dfb-sum");
        this.onlyBtn = button("picked only", "show only what is picked", () => this.change({ only: !this.f.only }));
        this.clearBtn = button("clear", "empty the list (the library keeps all defects)", () => this.setPicks([]));
        this.wearSel = select(WEAR.map((w) => [w, w]), "how worn the film looks: the numbers per kind and how many different defects a random draw takes (calibrated from barely visible to badly scratched)", () => {});
        this.wearSel.value = "worn print";
        foot.append(this.sum, button("starter mix", "a balanced selection to begin with: a few lines, scratches and hairs, some dust and dirt, two rub marks -- press again for another one",
            () => this.starter()), this.wearSel, button("random draw", "draw defects for the chosen wear level at random from the library (the set chosen above, or all), with its numbers -- press again for another draw",
            () => this.wear()), button("made fresh", "no set at all: the marks of the chosen wear level are made new from numbers when the workflow runs, in every variety -- the recipe keeps only the level and a seed; press again for other marks",
            () => this.fresh()), this.onlyBtn, this.clearBtn);
        this.rec = el("div", "ph-dfb-rec");
        this.freshRow = el("div", "ph-dfb-row ph-dfb-fresh");        // v1654: the switches of a film made fresh
        this.freshSel = {};
        // v1663: a look sets the wear level and every switch; they grey out until "custom" frees them
        this.lookSel = select([["", "custom"]].concat(Object.keys(LOOKS).map((n) => [n, n])), "a named look: the wear level and every switch at once, put together from measured colour overlay clips. It overrides everything below; custom frees the switches again (they keep the look's values). Pair it with a matching stock in Film Emulsion", (v) => this.lookSet(v));
        this.playSel = select([["both", "generator + picked"], ["made", "generator only"], ["picked", "picked only"]],
            "which marks play: the generator's and the picked defects of the library together (kind by kind, as often as the kind's row says), the generator alone (the picked ones stay in the recipe), or the picked defects alone", (v) => this.playSet(v));
        this.playLab = el("span", "", "plays");
        this.freshRow.append(this.playLab, this.playSel, el("span", "", "look"), this.lookSel);
        for (const [k, label, tip] of FRESH_UI) {
            const s = select(FRESH[k].map((c) => [String(c), freshLabel(k, c)]), tip, (v) => this.freshSet(k, v));
            this.freshSel[k] = s;
            this.freshRow.append(el("span", "", label), s);
        }
        const store = el("div", "ph-dfb-row");
        this.recSel = select([["", "load a recipe ..."]], "a saved recipe: its defects and its numbers replace the selection", (v) => v && this.loadRecipe(v));
        this.recName = el("input");
        this.recName.type = "text"; this.recName.placeholder = "name of the recipe"; this.recName.style.flex = "1 1 120px"; this.recName.maxLength = 60;
        for (const ev of ["pointerdown", "keydown"]) this.recName.addEventListener(ev, (e) => e.stopPropagation());
        store.append(this.recSel, this.recName, button("save recipe", "keep the selection and its numbers by this name (ComfyUI/user/polyhedron/defect_recipes); the same name is replaced. FX Film lists it in defect_bank after a reload of the node list",
            () => this.saveRecipe()));
        const hold = el("div", "ph-dfb-hold");
        hold.append(this.grid);
        // v1681: the list a double click fills -- what is in the film, each entry with its cross
        const mid = el("div", "ph-dfb-mid"), list = el("div", "ph-dfb-list");
        this.listHead = el("div", "ph-dfb-lhead", "in the film");
        this.listBody = el("div", "ph-dfb-lbody");
        this.listBody.dataset.captureWheel = "true";
        this.listBody.tabIndex = -1;
        this.listBody.addEventListener("wheel", (ev) => ev.stopPropagation(), { passive: true });
        for (const ev of ["pointerdown", "dblclick"]) list.addEventListener(ev, (e) => e.stopPropagation());
        list.append(this.listHead, this.listBody);
        this.entries = new Map();
        mid.append(hold, list);
        root.append(this.kindRow, row, mid, foot, this.freshRow, this.rec, store);
        this.obs = typeof IntersectionObserver === "function" ? new IntersectionObserver((es) => {
            for (const e of es) {
                const img = e.target;
                if (img.dataset.still && img.parentNode && img.parentNode.querySelector(".ph-dfb-still")) continue;   // v1638: held
                if (e.isIntersecting) { if (!img.getAttribute("src")) img.src = img.dataset.src; }
                else if (img.getAttribute("src")) img.removeAttribute("src");
            }
        }, { root: this.grid, rootMargin: "160px" }) : null;
        this.ro = typeof ResizeObserver === "function" ? new ResizeObserver(() => this.layout()) : null;
        this.ro?.observe(this.grid);
    }
    // v1640: held still unless the user let it run -- a new node, and one saved before v1638, start paused
    get held() { return stillByDefault(this.f); }
    get f() {
        const p = this.node.properties = this.node.properties || {};
        return p[PROP] || (p[PROP] = { kinds: [], set: "", tone: "", order: "kind", only: false, hid: false });
    }
    get picks() { return parsePicks((W(this.node, "picks") || {}).value); }
    get kinds() { return parseKinds((W(this.node, "picks") || {}).value || JSON.stringify({ kinds: this.f.kinds_ })); }
    setPicks(list, kinds, fresh) {
        const w = W(this.node, "picks");
        if (!w) return;
        // v1677: fresh undefined = the film made fresh of the recipe stays (a picked tile joins it: "both");
        // null = no generator (starter mix, random draw, a picked recipe loaded)
        if (fresh === undefined) fresh = parseFresh(w.value);
        if (fresh) { fresh = Object.assign({}, fresh); if (!list.length) delete fresh.play; else if (!PLAYS.includes(fresh.play)) fresh.play = "both"; }
        this.f.kinds_ = kinds || this.kinds;                   // kept when the last pick goes, so clear does not lose the numbers
        w.value = recipeText(list, this.f.kinds_, fresh);
        w.callback?.(w.value);
        this.marks();
        try { window.dispatchEvent(new CustomEvent("pls-defect-recipe", { detail: { node: this.node.id } })); } catch (e) { /* headless */ }
        this.node.graph?.change?.();
        this.node.setDirtyCanvas?.(true, true);
    }
    change(d) {
        Object.assign(this.f, d);
        this.node.graph?.change?.();
        this.draw();
    }
    async refresh(force) {
        try {
            if (!lib.data) this.say("reading the library ...");
            await loadLibrary(force);
            if (force) for (const b of live) if (b !== this && b.shown) b.draw();
            this.draw();
        } catch (e) { this.say("The library could not be read: " + (e && e.message ? e.message : e)); }
    }
    layout() {
        const w = this.grid.clientWidth - 12;                  // its padding
        if (w < 50) return;                                    // not on the screen
        const g = gridOf(w), key = g.cols + "/" + g.row;
        if (key === this._grid) return;
        this._grid = key;
        this.grid.style.gridTemplateColumns = "repeat(" + g.cols + ", minmax(0, 1fr))";
        this.grid.style.gridAutoRows = g.row + "px";
    }
    say(t) { this.drop(); this.grid.replaceChildren(el("div", "ph-dfb-msg", t)); }
    drop() { this.obs?.disconnect(); this.tiles.clear(); }
    draw() {
        const d = lib.data;
        if (!d) return;
        const f = this.f, picks = this.picks;
        this.setSel._fill([["", "all sets (" + d.items.filter((q) => !q.hidden).length + ")"]].concat(d.sets.map((s) => [s, s])), f.set);
        if (f.set && this.setSel.value !== f.set) f.set = "";
        this.toneSel.value = f.tone || "";
        this.orderSel.value = f.order || "kind";
        const text = (W(this.node, "picks") || {}).value, mk = madeKey(text);
        this.madeBtn.classList.toggle("on", !!f.made);
        this.setSel.disabled = this.hidBtn.disabled = !!f.made;
        const mine = f.made ? (this.madeFor === mk ? this.madeItems || [] : []) : d.items;      // v1684: the generator's marks, or the library's
        const F = f.made ? Object.assign({}, f, { set: "", hid: false }) : f;
        const n = countKinds(mine, F, picks), all = Object.values(n).reduce((a, b) => a + b, 0);
        this.kindRow.replaceChildren(button("all  " + all, "every kind", () => this.change({ kinds: [] })), ...d.kinds.map((k) => {
            const b = button(k + "  " + (n[k] | 0), "show " + k + " (several kinds can be on)", () => {
                const on = new Set(this.f.kinds);
                if (!on.delete(k)) on.add(k);
                this.change({ kinds: d.kinds.filter((q) => on.has(q)) });
            });
            b.classList.toggle("on", f.kinds.includes(k));
            b.classList.toggle("none", !n[k]);
            return b;
        }));
        this.kindRow.firstChild.classList.toggle("on", !f.kinds.length);
        const gone = d.items.filter((q) => q.hidden).length;
        this.hidBtn.textContent = "hidden  " + gone;
        this.hidBtn.classList.toggle("on", !!f.hid);
        this.onlyBtn.classList.toggle("on", !!f.only);
        this.stillBtn.textContent = this.held ? "\u25b6 play" : "\u275a\u275a pause";
        this.stillBtn.classList.toggle("on", this.held);
        const items = filterItems(mine, F, picks), top = this.grid.scrollTop;
        this.drop();
        this.layout();
        if (!items.length) {
            if (f.made && mk && this.madeFor !== mk) this.loadMade(text, mk);
            this.say(f.made ? (!mk ? "This recipe has no generator.\nPress \"made fresh\" below, or \"generator\" again for the library." : this.madeErr && this.madeErrFor === mk ? "The marks could not be made: " + this.madeErr
                : this.madeFor !== mk ? "making the marks of this wear level and seed ... (some seconds, once)" : "No mark of the generator fits these filters.") : !d.items.length ? "The library is empty.\nSet kind to \"harvest -> single defects\", name a clip or a folder of scans and run it once." :
                f.hid ? "Nothing is hidden here." : f.only ? "Nothing is picked yet (or the filters above leave it out)." : "No defect fits these filters.");
        } else this.grid.replaceChildren(...items.map((q) => this.tile(q)));
        this.grid.scrollTop = top;
        this.gen = lib.gen;
        this.marks();
    }
    async loadMade(text, mk) {                               // v1684
        if (this.madeBusy === mk || (this.madeErr && this.madeErrFor === mk)) return;
        this.madeBusy = mk;
        try {
            const j = await (await api.fetchApi("/uls/defects/made", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ picks: text }) })).json();
            if (!j.ok) throw new Error(j.error || "no marks");
            this.madeItems = j.items.map((q) => Object.assign(q, { made: true }));
            this.madeFor = mk; this.madeErr = "";
        } catch (e) { this.madeErr = String(e && e.message ? e.message : e); this.madeErrFor = mk; }
        this.madeBusy = "";
        if (this.f.made && this.shown) this.draw();          // another seed meanwhile: draw() asks again
    }
    async keepMade(q) {                                      // v1684: into the library, then into the list
        try {
            const j = await (await api.fetchApi("/uls/defects/keep", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: q.id, picks: (W(this.node, "picks") || {}).value }) })).json();
            if (!j.ok) throw new Error(j.error || "not kept");
            const d = lib.data;
            if (d && !d.items.some((i) => i.id === j.item.id && i.set === j.item.set)) d.items.push(j.item);
            if (d && !d.sets.includes(j.item.set)) d.sets = d.sets.concat([j.item.set]).sort();
            this.enlist(j.item);
        } catch (e) { toast("error", "Defect browser", "Not kept: " + (e && e.message ? e.message : e)); }
    }
    tile(q) {
        const t = el("div", "ph-dfb-tile" + (q.light ? "" : " dark"));
        t.title = tileTitle(q);
        const img = el("img");
        img.alt = "";
        img.addEventListener("load", () => { if (img.dataset.hover) return;   // v1671: it runs while the pointer is on it
            if (this.held && img.dataset.still !== "held") { if (freezeTile(img) === "held") img.dataset.still = "held"; } });
        img.dataset.src = api.apiURL("/uls/defects/thumb?" + (q.made ? "made=1" : "set=" + encodeURIComponent(q.set)) + "&id=" + q.id);
        if (this.obs) this.obs.observe(img); else img.src = img.dataset.src;
        const x = button(q.hidden ? "back" : "\u2715", q.hidden ? "bring it back into the library" :
            "take it out of the library for good -- also after a new harvest; \"hidden\" brings it back", () => this.hide(q, !q.hidden));
        x.className = "ph-dfb-x";
        t.append(img, el("div", "ph-dfb-cap", tileText(q)));
        if (!q.made) t.append(x);                             // v1684: a mark of the generator is in no library yet
        const p = this.f.only && this.picks.find((e) => e.id === q.id);
        if (p) {                                                // "picked only": this one against the others of its kind
            const m = el("div", "ph-dfb-mini");
            t.querySelector(".ph-dfb-cap").remove();
            m.append("often", number(p.often ?? 1, EACH.often, 0.5, "how often this one comes against the other picked ones of its kind", (v) => this.each(q, "often", v)),
                "strong", number(p.strong ?? 1, EACH.strong, 0.1, "how strong this one is, on top of its kind's strength", (v) => this.each(q, "strong", v)));
            const c = el("input");                             // v1677: this one plays, or stays in the recipe unplayed
            c.type = "checkbox"; c.checked = p.on !== false; c.title = "in the film: unticked this defect stays picked and is left out";
            for (const ev of ["pointerdown", "click"]) c.addEventListener(ev, (e) => e.stopPropagation());
            c.addEventListener("change", () => this.each(q, "on", c.checked ? 1 : false));
            m.prepend(c);
            t.append(m);
        }
        t.addEventListener("pointerdown", (ev) => ev.stopPropagation());
        t.addEventListener("pointerenter", () => hoverTile(img, true, this.held));    // v1671: the loop under the pointer
        t.addEventListener("pointerleave", () => hoverTile(img, false, this.held));
        t.addEventListener("click", (ev) => ev.stopPropagation());
        t.addEventListener("dblclick", (ev) => {              // v1681: into the list; its cross takes it out again
            ev.stopPropagation(); ev.preventDefault();
            if (ev.target && ev.target.closest && ev.target.closest("button, input")) return;
            if (q.made) this.keepMade(q); else this.enlist(q);
        });
        this.tiles.set(q.set + "/" + q.id, [t, q]);
        return t;
    }
    enlist(q) {
        if (q.hidden) { toast("info", "Defect browser", "This one is taken out of the library -- bring it back first."); return; }
        const was = this.picks, now = addPick(was, q);
        if (now !== was) this.setPicks(now);
        const e = this.entries.get(q.id);                      // new or there already: show where it is
        if (!e) return;
        e.row.scrollIntoView?.({ block: "nearest" });
        e.row.classList.add("flash");
        setTimeout(() => e.row.classList.remove("flash"), 900);
    }
    // v1681: the list beside the tiles, one entry per pick, the last one put in at the bottom. Entries that stay keep
    // their element (a number being typed, a loop under the pointer); known: the library by id
    list(picks, known, idle) {
        const want = picks.map((p) => {
            const q = known.get(p.id), sig = (q ? q.set + (q.hidden ? "h" : "") : "gone") + "|" + (p.often ?? 1) + "|" + (p.strong ?? 1) + "|" + (p.on !== false);
            let e = this.entries.get(p.id);
            if (!e || e.sig !== sig) { e = { sig, row: this.entry(p, q) }; this.entries.set(p.id, e); }
            return e.row;
        });
        const ids = new Set(picks.map((p) => p.id));
        for (const id of [...this.entries.keys()]) if (!ids.has(id)) this.entries.delete(id);
        const on = picks.filter((p) => p.on !== false).length;
        this.listHead.textContent = !picks.length ? "in the film" : idle ? picks.length + " in the list -- not played" : "in the film: " + on + (on < picks.length ? " of " + picks.length : "");
        this.listHead.title = idle ? "\u201cplays\u201d stands on generator only: the list waits" : "the defects of the library that play in the film";
        const top = this.listBody.scrollTop;
        const next = want.length ? want : [el("div", "ph-dfb-lempty", "Double-click a tile to put it into the film. The cross takes it out again.")];
        const have = [...this.listBody.children];
        if (have.length !== next.length || have.some((c, i) => c !== next[i])) this.listBody.replaceChildren(...next);
        this.listBody.scrollTop = top;
    }
    entry(p, q) {
        const r = el("div", "ph-dfb-entry" + (p.on === false ? " off" : "")), it = { id: p.id };
        const c = el("input");
        c.type = "checkbox"; c.checked = p.on !== false; c.title = "in the film: unticked it stays in the list and is left out";
        for (const ev of ["pointerdown", "click"]) c.addEventListener(ev, (e) => e.stopPropagation());
        c.addEventListener("change", () => this.each(it, "on", c.checked ? 1 : false));
        const th = el("div", "ph-dfb-thumb" + (q && !q.light ? " dark" : ""));
        if (q) {
            const img = el("img");
            img.alt = ""; img.loading = "lazy";
            img.dataset.src = api.apiURL("/uls/defects/thumb?set=" + encodeURIComponent(q.set) + "&id=" + q.id);
            img.addEventListener("load", () => { if (!img.dataset.hover && img.dataset.still !== "held" && freezeTile(img) === "held") img.dataset.still = "held"; });
            th.append(img);
            img.src = img.dataset.src;
            r.addEventListener("pointerenter", () => hoverTile(img, true, true));
            r.addEventListener("pointerleave", () => hoverTile(img, false, true));
        }
        const t = el("div", "ph-dfb-etext"), name = el("div", "ph-dfb-ename", q ? q.type + " \xb7 " + tileText(q) : "no longer in the library"), num = el("div", "ph-dfb-enum");
        name.title = q ? q.type + " \xb7 " + (q.light ? "light" : "dark") + " \xb7 set " + q.set + "\n" + q.id : p.id;
        num.append("often", number(p.often ?? 1, EACH.often, 0.5, "how often this one comes against the others of its kind in the list (how often the kind comes is set in the rows below)", (v) => this.each(it, "often", v)),
            "str.", number(p.strong ?? 1, EACH.strong, 0.1, "how strong this one is, on top of its kind's strength", (v) => this.each(it, "strong", v)));
        t.append(name, num);
        const x = button("\u2715", "take it out of the film (it stays in the library)", () => this.setPicks(dropPick(this.picks, p.id)));
        x.className = "ph-dfb-ex";
        r.append(c, th, t, x);
        return r;
    }
    // the numbers of the recipe: one row per picked kind
    rows(n, fr) {
        if (fr) return this.freshRows(fr);   // (a look: its level's numbers, greyed -- see freshRows)   // v1661: a film made fresh -- its level's numbers, or one's own
        const kinds = this.kinds, set = (k, f) => (v) => { const all = this.kinds; all[k][f] = v; this.setPicks(this.picks, all); };
        const key = Object.keys(n).join() + JSON.stringify(kinds);
        if (key === this._rows) return;
        this._rows = key;
        this.rec.replaceChildren(...Object.keys(RECIPE).filter((k) => n[k]).map((k) => {
            const r = el("div", "ph-dfb-row"), q = kinds[k];
            r.append(el("b", "", k), el("span", "", "often"), ...slider(q.often, LIMITS.often, 60, 0.5, "how many of these come in 240 frames (10 s at 24 a second) -- picking more of them makes them more varied, not more frequent", set(k, "often")),
                el("span", "", "strength"), ...slider(q.strong, LIMITS.strong, 2, 0.05, "1 = as strong as where it was found", set(k, "strong")));
            if (q.stay !== undefined) r.append(el("span", "", "stays"), number(q.stay, LIMITS.stay, 0.1, "1 = as long as in the clip it came from, 60 frames at most; 0.5 = half as long", set(k, "stay")));
            return r;
        }));
    }
    freshRows(fr) {                                          // v1661: the numbers of a film made fresh, all six kinds
        const kinds = freshKinds(fr.level, fr.kinds), own = !!fr.kinds;
        const off = new Set(fr.off || []), gen = fr.play !== "picked";
        const key = "fresh" + fr.level + (fr.look || "") + JSON.stringify(kinds) + [...off].join() + (fr.play || "");
        if (key === this._rows) return;
        this._rows = key;
        const set = (k, f) => (v) => {
            const cur = parseFresh((W(this.node, "picks") || {}).value);
            if (!cur) return;
            const all = freshKinds(cur.level, cur.kinds); all[k][f] = v;
            this.setPicks(this.picks, undefined, Object.assign({}, cur, { kinds: all }));
        };
        const head = el("div", "ph-dfb-row");
        if (fr.look) { this.rec.replaceChildren(el("div", "ph-dfb-row", "look \u201c" + fr.look + "\u201d sets the wear level (" + fr.level + "), its numbers and every switch -- choose custom to change them")); return; }
        head.append(el("span", "", own ? "numbers of your own on top of \u201c" + fr.level + "\u201d" : "the numbers of \u201c" + fr.level + "\u201d -- change any of them"));
        if (own) {
            head.append(button("level's numbers", "drop your own numbers: the wear level's numbers again (the switches and the seed stay)", () => {
                const cur = parseFresh((W(this.node, "picks") || {}).value);
                if (cur) { delete cur.kinds; this.setPicks(this.picks, undefined, cur); }
            }));
        }
        this.rec.replaceChildren(head, ...Object.keys(kinds).map((k) => {
            const r = el("div", "ph-dfb-row"), q = kinds[k];
            const c = el("input");                             // v1677: the generator makes this kind, or leaves it out
            c.type = "checkbox"; c.checked = gen && !off.has(k); c.disabled = !gen;
            c.title = gen ? "in the film: the generator makes " + k + " -- unticked it leaves this kind out (its numbers stay; picked defects of this kind still play)" : "the generator is switched off (picked only)";
            for (const ev of ["pointerdown", "click"]) c.addEventListener(ev, (e) => e.stopPropagation());
            c.addEventListener("change", () => this.kindOn(k, c.checked));
            r.append(c);
            r.append(el("b", "", k), el("span", "", "often"), ...slider(q.often, LIMITS.often, 60, 0.5, "how many of these come in 240 frames (10 s at 24 a second), made fresh in all their varieties", set(k, "often")),
                el("span", "", "strength"), ...slider(q.strong, LIMITS.strong, 2, 0.05, "how strong they are -- 1 = as strong as measured on film", set(k, "strong")));
            if (q.stay !== undefined) r.append(el("span", "", "stays"), number(q.stay, LIMITS.stay, 0.1, "how long a running line stays at its place: 1 = as measured, 0.5 = half as long", set(k, "stay")));
            return r;
        }));
    }
    each(q, f, v) {
        this.setPicks(this.picks.map((p) => {
            if (p.id !== q.id) return p;
            const o = Object.assign({}, p);
            if (v === 1) delete o[f]; else o[f] = v;
            return o;
        }));
    }
    still(on) {
        this.f.still = !!on;
        this.node.graph?.change?.();
        if (!on) { this.draw(); return; }                     // v1640: play draws the tiles anew -- only the ones in view load
        for (const [t] of this.tiles.values()) {
            const img = t.querySelector("img");
            if (img && freezeTile(img) === "held") img.dataset.still = "held";
        }
        this.stillBtn.textContent = on ? "\u25b6 play" : "\u275a\u275a pause";
        this.stillBtn.classList.toggle("on", !!on);
    }
    async wear() {                                           // v1641: a wear level drawn by the server's rules
        const lv = this.wearSel.value, seed = Math.floor(Math.random() * 2147483647);
        try {
            const q = "/uls/defects/mix?level=" + encodeURIComponent(lv) + "&seed=" + seed + "&set=" + encodeURIComponent(this.f.set || "");
            const j = await (await api.fetchApi(q)).json();
            if (!j.ok) throw new Error(j.error || "no draw");
            this.setPicks(j.picks, j.kinds, null);
            if (this.f.only) this.draw();
        } catch (e) { this.sum.textContent = "random draw failed: " + e.message; }
    }
    fresh() {                                                // v1645: a wear level made at run time, from a seed
        const was = parseFresh((W(this.node, "picks") || {}).value) || {};      // v1654: the switches stay, only the marks change
        const nu = Object.assign({}, was, { level: was.look ? was.level : this.wearSel.value, seed: Math.floor(Math.random() * 2147483647) });   // v1663: a look keeps its level
        if (was.level !== nu.level) delete nu.kinds;          // v1661: another level starts from its own numbers
        this.setPicks(this.picks, undefined, nu);             // v1677: picked defects stay and play with it
        if (this.f.only) this.draw();
    }
    lookSet(name) {                                          // v1663: a look, or "custom" (the switches keep their values, freed)
        const fr = parseFresh((W(this.node, "picks") || {}).value);
        if (!fr) return;
        const nu = Object.assign({}, fr);
        delete nu.look;
        if (name && LOOKS[name]) { delete nu.kinds; delete nu.off; nu.look = name; }
        this.setPicks(this.picks, undefined, nu);
    }
    freshSet(k, v) {                                         // v1654: one switch of a film made fresh
        const fr = parseFresh((W(this.node, "picks") || {}).value);
        if (!fr) return;
        this.setPicks(this.picks, undefined, Object.assign({}, fr, { [k]: v }));
    }
    playSet(v) {                                             // v1677: which group plays
        const fr = parseFresh((W(this.node, "picks") || {}).value);
        if (fr && this.picks.length) this.setPicks(this.picks, undefined, Object.assign({}, fr, { play: v }));
    }
    kindOn(k, on) {                                          // v1677: the generator makes this kind, or leaves it out
        const fr = parseFresh((W(this.node, "picks") || {}).value);
        if (!fr) return;
        const off = new Set(fr.off || []);
        if (on) off.delete(k); else off.add(k);
        this.setPicks(this.picks, undefined, Object.assign({}, fr, { off: [...off] }));
    }
    starter() {
        if (!lib.data || !lib.data.items.length) return;
        this.setPicks(starterMix(lib.data.items), undefined, null);
        if (this.f.only) this.draw();
    }
    async names() {
        try {
            const j = await (await api.fetchApi("/uls/defects/recipe")).json();
            if (j.ok) this.recSel._fill([["", "load a recipe ..."]].concat(j.names.map((n) => [n, n])), "");
        } catch (e) { /* the list stays as it is */ }
    }
    async loadRecipe(name) {
        try {
            const j = await (await api.fetchApi("/uls/defects/recipe?name=" + encodeURIComponent(name))).json();
            if (!j.ok) throw new Error(j.error);
            const t = JSON.stringify(j.picks);
            this.recName.value = name;
            const fr = parseFresh(t);                         // v1654: a film made fresh, by name
            if (fr) { this.wearSel.value = fr.level; this.setPicks(fr.play ? parsePicks(t) : [], undefined, fr); }
            else this.setPicks(parsePicks(t), parseKinds(t), null);
            this.draw();
        } catch (e) { toast("error", "Defect browser", "Not loaded: " + (e && e.message ? e.message : e)); }
        this.recSel.value = "";
    }
    async saveRecipe() {
        const name = this.recName.value.trim();
        const made = !this.picks.length && parseFresh((W(this.node, "picks") || {}).value);   // v1654: a film made fresh can be kept too
        if (!name || (!this.picks.length && !made)) { toast("warn", "Defect browser", name ? "Nothing is picked." : "Give the recipe a name first."); return; }
        try {
            const j = await (await api.fetchApi("/uls/defects/recipe", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name, picks: W(this.node, "picks").value }) })).json();
            if (!j.ok) throw new Error(j.error);
            this.recName.value = j.name;
            toast("success", "Recipe saved: " + j.name, (made ? "made fresh, " : "") + j.defects + " defects" + (j.missing ? ", " + j.missing + " were no longer in the library" : "") + ". In FX Film: defect_bank, after a reload of the node list (R).");
            this.names();
        } catch (e) { toast("error", "Defect browser", "Not saved: " + (e && e.message ? e.message : e)); }
    }
    marks() {
        const picks = this.picks, ids = new Set(picks.map((p) => p.id));
        for (const [t, q] of this.tiles.values()) t.classList.toggle("on", ids.has(q.id));
        const d = lib.data;
        if (!d) return;
        const known = new Map(d.items.map((q) => [q.id, q])), n = {};
        let lost = 0;
        for (const p of picks) { const q = known.get(p.id); if (q) n[q.type] = (n[q.type] | 0) + 1; else lost++; }
        const fr = parseFresh((W(this.node, "picks") || {}).value);
        this.sum.textContent = fr && picks.length ? ({ both: "generator (" + fr.level + ", seed " + fr.seed + ") + " + picks.length + " picked, together", made: "generator only (" + fr.level + ", seed " + fr.seed + ") -- " + picks.length + " picked stay unplayed",
            picked: picks.length + " picked only -- the generator is switched off" }[fr.play || "both"]) : !picks.length ? (fr ? "made fresh when it runs: " + fr.level + ", seed " + fr.seed + " -- no set is used" : "nothing picked -- double-click a tile") : picks.length + " picked: " +
            d.kinds.filter((k) => n[k]).map((k) => k + " " + n[k]).join(", ") + (lost ? " \xb7 " + lost + " no longer in the library" : "");
        this.sum.title = this.sum.textContent;
        this.freshRow.style.display = fr ? "" : "none";             // v1654: only for a film made fresh
        if (fr) {
            for (const k in this.freshSel) {                     // v1658: a value of one's own shows as itself, not as auto
                const cur = fr[k] !== undefined ? fr[k] : FRESH[k][0], opts = FRESH[k].slice();
                if (!opts.some((c) => String(c) === String(cur))) opts.push(cur);
                this.freshSel[k]._fill(opts.map((c) => [String(c), freshLabel(k, c)]), String(cur));
            }
            if (WEAR.includes(fr.level)) this.wearSel.value = fr.level;   // v1658: the wear level of the recipe, also after loading
            this.playSel.value = fr.play || "both";           // v1677: only with picked defects
            this.playSel.style.display = this.playLab.style.display = picks.length ? "" : "none";
            this.lookSel.value = fr.look || "";               // v1663: a look greys the switches out
            for (const k in this.freshSel) this.freshSel[k].disabled = !!fr.look;
        }
        if (this.f.made && this.madeSeen !== madeKey((W(this.node, "picks") || {}).value)) {    // v1684: another seed or level: other marks
            this.madeSeen = madeKey((W(this.node, "picks") || {}).value);
            if (this.madeFor !== this.madeSeen) setTimeout(() => { if (this.f.made && this.shown) this.draw(); }, 0);
        }
        this.list(picks, known, !!fr && fr.play === "made");
        this.rows(n, fr);
        this.clearBtn.classList.toggle("none", !picks.length);
    }
    async hide(q, on) {
        try {
            const r = await api.fetchApi("/uls/defects/hide", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ids: [q.id], hidden: on }) });
            const j = await r.json();
            if (!j.ok) throw new Error(j.error || "HTTP " + r.status);
            for (const i of lib.data.items) if (i.id === q.id) i.hidden = on;
            if (on && pickOf(this.picks, q) >= 0) this.setPicks(togglePick(this.picks, q));
            for (const b of live) if (b.shown) b.draw();
        } catch (e) { toast("error", "Defect browser", "Not saved: " + (e && e.message ? e.message : e)); }
    }
    get shown() { return (W(this.node, "kind") || {}).value === KIND_LIBRARY; }
}
const live = new Set();

// the pane and the other kinds' fields take turns; each mode remembers its node size
export function syncKind(node, resize) {
    const b = node._dfb, on = (W(node, "kind") || {}).value === KIND_LIBRARY;
    if (!b) return;
    showWidget(W(node, "picks"), false);
    for (const f of OTHER_FIELDS) showWidget(W(node, f), !on);
    showWidget(node._dfbWidget, on);
    if (resize && node._dfbOn !== on) {
        const p = node.properties = node.properties || {}, s = p.ph_defects_size || (p.ph_defects_size = {});
        if (node._dfbOn !== undefined) s[node._dfbOn ? "library" : "other"] = [node.size[0], node.size[1]];
        const want = s[on ? "library" : "other"];
        node.setSize(on ? [Math.max(MIN_W, want ? want[0] : node.size[0]), Math.max(MIN_H, want ? want[1] : 0)] :
            want || [node.size[0], node.computeSize()[1]]);
    }
    node._dfbOn = on;
    if (on) { b.refresh(false); b.names(); }
    if (resize) { try { window.dispatchEvent(new CustomEvent("pls-defect-recipe", { detail: { node: node.id } })); } catch (e) { /* headless */ } }
    node.setDirtyCanvas?.(true, true);
}

app.phFilmLooks = LOOKS;                                    // v1687: FX Film reads which film a look is
app.registerExtension({
    name: "polyhedron.defect.browser",
    setup() {
        // a run can have harvested: read the library again when one is through and a browser is open
        api.addEventListener?.("execution_success", () => {
            const open = [...live].find((b) => b.shown);
            if (open) open.refresh(true); else lib.data = null;
        });
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "ULSDefectBank") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            const node = this;
            const b = node._dfb = new Browser(node);
            live.add(b);
            const pw = node._dfbWidget = node.addDOMWidget("ph_defect_browser", "div", b.root, { serialize: false, hideOnZoom: false, getMinHeight: () => (b.shown ? PANE_MIN : 0) });
            if (pw) pw.serialize = false;
            const k = W(node, "kind");
            if (k) {
                const prev = k.callback;
                k.callback = function () {
                    const ret = prev ? prev.apply(this, arguments) : undefined;
                    try { syncKind(node, true); } catch (e) { console.error("[PLS] defect browser", e); }
                    return ret;
                };
            }
            setTimeout(() => { try { syncKind(node, false); } catch (e) { /* view only */ } }, 0);
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            onConfigure?.apply(this, arguments);
            const node = this;
            setTimeout(() => { try { syncKind(node, false); } catch (e) { /* view only */ } }, 0);
        };
        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this._dfb) { this._dfb.drop(); this._dfb.ro?.disconnect(); live.delete(this._dfb); }
            onRemoved?.apply(this, arguments);
        };
    },
});

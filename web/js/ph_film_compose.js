// Polyhedron film sources (v1691) -- two sources and a composer, read from the graph as it stands.
//   Defect Bank (kind library)   the picked defects                      } what the marks LOOK like
//   Defect Generator             marks made from a seed                  }
//   Film Composer (ULSFilmMonitor) wear, damage, numbers per kind, which kinds play, the switches -- how OFTEN, which CONSTELLATION
// composeText writes all of it as ONE recipe text, the one nodes/ph_film_recipe.py parse() reads -- value for value what
// compose() writes there (guard tests/test_v1691_split.py). sourceOf reads what a node on a `bank` socket hands on.
import { app } from "../../scripts/app.js";
import { FRESH, LOOKS, WEAR } from "./ph_defect_browser.js";
import { varyOf, wiredNumber, isWired } from "./ph_fx_core.js";

export const KINDS = ["line", "scratch", "hair", "dust", "dirt", "abrasion"];
export const GEN_VARIETY = { "few": "faint (barely visible)", "some": "light wear", "normal": "worn print", "many": "heavily worn", "very many": "badly scratched" };
export const WEAR_DEFAULT = "worn print";
const W = (node, name) => (node && node.widgets || []).find((w) => w.name === name);
const json = (t) => { try { return JSON.parse(String(t || "").trim() || "null"); } catch (e) { return null; } };
const isA = (n, type) => !!n && (n.type === type || n.comfyClass === type);

// v1700: blocks on the timeline. = TRACKS, TL_STRONG, timeline_set of nodes/ph_film_recipe.py (guard)
export const TRACKS = ["line", "scratch", "hair", "dust", "dirt", "abrasion", "leak", "slip"];
export const TL_STRONG = [0, 4];
const r4 = (x, d) => Math.round(x * d) / d;
export function timelineSet(v) {
    const out = {};
    if (!v || typeof v !== "object" || Array.isArray(v)) return out;
    for (const k of TRACKS) {
        if (!Array.isArray(v[k])) continue;
        const bl = [];
        for (const b of v[k]) {
            if (!Array.isArray(b) || b.length < 2 || typeof b[0] !== "number" || typeof b[1] !== "number" || (b.length > 2 && typeof b[2] !== "number")) continue;
            const a = Math.min(Math.max(b[0], 0), 1), e = Math.min(Math.max(b[1], 0), 1), st = b.length > 2 ? b[2] : 1;
            if (!Number.isFinite(a) || !Number.isFinite(e) || !Number.isFinite(st)) continue;
            if (e > a) bl.push([r4(a, 1e4), r4(e, 1e4), r4(Math.min(Math.max(st, TL_STRONG[0]), TL_STRONG[1]), 1e3)]);
        }
        out[k] = bl.sort((x, y) => x[0] - y[0] || x[1] - y[1] || x[2] - y[2]);
    }
    return out;
}

// v1709: marks set by hand -- every mark of a track as it is written. = marks_set of nodes/ph_film_recipe.py (guard)
export const MARKS_MOST = 4000;
export function marksSet(v) {
    const out = {}, num = (q) => typeof q === "number" && Number.isFinite(q), obj = (q) => !!q && typeof q === "object" && !Array.isArray(q);
    if (!obj(v)) return out;
    for (const k of TRACKS) {
        if (!Array.isArray(v[k])) continue;
        const kind = KINDS.includes(k), need = kind ? ["x", "y", "a", "q", "turn", "k"] : [];
        out[k] = v[k].filter((m) => obj(m) && num(m.t) && num(m.n) && m.n >= 1 && obj(m[kind ? "p" : "e"]) && need.every((q) => num(m[q]))).slice(0, MARKS_MOST);
    }
    return out;
}

export const parseFilm = (text) => { const v = json(text); return v && typeof v === "object" && !Array.isArray(v) ? v : {}; };
export const filmText = (f) => JSON.stringify(Object.assign({ v: 1 }, f, { v: 1 }));

/** what a Defect Generator node hands on (= gen_spec of ph_film_recipe.py) */
export function genSpec(node) {
    const lv = GEN_VARIETY[String((W(node, "variety") || {}).value)] || WEAR_DEFAULT;
    const shape = json((W(node, "shape") || {}).value);
    const cap = W(node, "cap");
    // v1692: random_seed wired -- its marks play and the selection rests; else the selection, else the seed's marks
    const random = isWired(node, "random_seed"), rs = random ? wiredNumber(node, "random_seed") : undefined;
    const picks = random ? null : json((W(node, "picks") || {}).value);
    const o = { level: lv, seed: Math.floor(Number(rs === undefined ? (W(node, "seed") || {}).value : rs) || 0) % 2147483647,
                shape: shape && typeof shape === "object" && !Array.isArray(shape) ? shape : {}, cap: cap ? !!cap.value : true };
    if (Array.isArray(picks) && picks.length) o.made = picks;
    if (random) o.random = true;
    return o;
}

/** = compose() of ph_film_recipe.py: null when there is nothing to put together */
export function composeText(bankText, gen, film, wear, damage) {
    const v = json(bankText);
    let picks = v && !Array.isArray(v) ? v.picks : v;
    picks = Array.isArray(picks) ? picks.filter((p) => p && typeof p === "object" && typeof p.id === "string") : [];
    if (!gen && !picks.length) return null;
    const f = parseFilm(film);
    wear = WEAR.includes(wear) ? wear : WEAR_DEFAULT;
    const d = Number(damage);
    const o = { v: 2, picks, level: gen ? gen.level : wear, wear, seed: gen ? gen.seed : 0, fresh: true, damage: Number.isFinite(d) ? Math.min(Math.max(d, 0), 3) : 1 };
    if (gen && picks.length) o.play = f.play === "made" || f.play === "picked" ? f.play : "both";
    else if (picks.length) o.play = "picked";
    if (gen && gen.cap) o.cap = true;
    if (gen && gen.shape && Object.keys(gen.shape).length) o.shape = gen.shape;
    if (gen && Array.isArray(gen.made) && gen.made.length) o.made = gen.made;
    const tl = timelineSet(f.timeline);                    // v1700
    if (Object.keys(tl).length) o.timeline = tl;
    const mk = marksSet(f.marks);                          // v1709
    if (Object.keys(mk).length) o.marks = mk;
    const look = String(f.look || "").trim().toLowerCase();
    if (LOOKS[look]) { o.look = look; o.wear = LOOKS[look].level; if (!gen) o.level = o.wear; return JSON.stringify(o); }
    const off = Array.isArray(f.off) ? KINDS.filter((k) => f.off.map((x) => String(x).trim().toLowerCase()).includes(k)) : [];
    if (off.length) o.off = off;
    for (const k in FRESH) if (f[k] !== undefined && f[k] !== null) o[k] = f[k];
    if (f.kinds && typeof f.kinds === "object" && !Array.isArray(f.kinds)) o.kinds = f.kinds;
    if (typeof f.main === "number" && Number.isFinite(f.main)) { const m = f.main % 180; o.main = m < 0 ? m + 180 : m; }   // v1694: as recipe.main_of
    return JSON.stringify(o);
}

/** v1694: the settings a measured clip gave (POST /pls/film/match) laid into the composer's film settings F. The
 *  window, light leaks, slips and the film stock stay as they are: a profile does not know them. */
export function applyMeasured(F, m) {
    const f = (m && m.film) || {};
    if (!f.kinds || typeof f.kinds !== "object") return false;
    delete F.look;
    F.kinds = JSON.parse(JSON.stringify(f.kinds));
    for (const k of ["time", "floor"]) if (f[k] !== undefined) F[k] = f[k];
    if (Array.isArray(f.off) && f.off.length) F.off = f.off.slice(); else delete F.off;
    if (typeof f.main === "number") F.main = f.main; else delete F.main;
    return true;
}
/** v1694: the generator's shape text with the measured clip's scratch size */
export function shapeWith(text, m) {
    let o = {};
    try { const v = JSON.parse(String(text || "").trim() || "{}"); if (v && typeof v === "object" && !Array.isArray(v)) o = v; } catch (e) { /* empty */ }
    const size = m && m.shape && m.shape.scratch && Number(m.shape.scratch.size);
    if (!Number.isFinite(size) || size <= 0) return null;
    o.scratch = Object.assign({}, o.scratch, { size });
    if (Math.abs(size - 1) < 1e-6) delete o.scratch.size;
    if (!Object.keys(o.scratch).length) delete o.scratch;
    return Object.keys(o).length ? JSON.stringify(o) : "";
}
/** v1694: one line of what the clip has against what the composed film measures */
export function measuredLine(m) {
    const t = (m && m.table) || [], g = (i) => (t[i] ? [t[i][1], t[i][2]] : [0, 0]), r = (v) => (v >= 10 ? Math.round(v) : Math.round(v * 100) / 100);
    const [l0, l1] = g(0), [s0, s1] = g(1), [a0, a1] = g(2), [b0, b1] = g(3);
    return "clip / composed a picture: lines " + r(l0) + " / " + r(l1) + " \u00b7 scratches " + r(s0) + " / " + r(s1) + " \u00b7 specks " + r(a0 + b0) + " / " + r(a1 + b1)
        + (m.stops && m.stops.length ? " \u00b7 at the stop: " + m.stops.join(", ") : "");
}

/** v1695: the pane's line while the search runs (say: the server's last round) */
export function busyNote(name, say) {
    const t = String(say || "").replace(/ -- \d+ s$/, "");
    return "measuring \u201c" + name + "\u201d \u2026 " + (t && t !== "starting" ? t : "the first round takes half a minute");
}
/** v1695: what a film with a picture showed of the gate's weave and the flicker -- FX Film's, said, not set */
export function fxLine(m) {
    const p = m && m.picture;
    if (!p || !Array.isArray(p.weave_px_of_960)) return "";
    const r = (v) => Math.round(v * 100) / 100;
    return " \u00b7 the clip's weave " + r(p.weave_px_of_960[0]) + " / " + r(p.weave_px_of_960[1]) + " px of 960, flicker " + Math.round((p.flicker || 0) * 1000) / 10 + " % a picture (FX Film's own)";
}

export function inputNode(node, name) {
    const i = (node.inputs || []).findIndex((s) => s.name === name);
    if (i < 0 || node.inputs[i].link == null) return null;
    try { return node.getInputNode ? node.getInputNode(i) : null; } catch (e) { return null; }
}
const bankText = (n) => { const kind = W(n, "kind"), picks = W(n, "picks"); return kind && picks && String(kind.value).startsWith("library") ? String(picks.value || "") : null; };

/** what a Film Composer puts together -> { text, damage, legacy, bankNode, genNode, vary } | null (nothing usable wired).
 *  legacy: nothing is set here and no generator is wired -- the Defect Bank's own recipe plays (a workflow from before v1691). */
export function composerSource(node) {
    const ins = [inputNode(node, "bank"), inputNode(node, "generator")];
    const genNode = ins.find((n) => isA(n, "ULSDefectGenerator")) || null;
    const bankNode = ins.find((n) => isA(n, "ULSDefectBank") && bankText(n) !== null) || null;
    if (!genNode && !bankNode) return null;
    const film = String((W(node, "film") || {}).value || ""), wear = String((W(node, "wear") || {}).value || WEAR_DEFAULT);
    const dw = W(node, "damage"), damage = dw ? Number(dw.value) : 1;
    const t = genNode || film.trim() ? composeText(bankNode ? bankText(bankNode) : null, genNode ? genSpec(genNode) : null, film, wear, damage) : null;
    return { text: t === null ? bankText(bankNode) : t, damage: Number.isFinite(damage) ? damage : 1, legacy: t === null, bankNode, genNode, node, vary: varyOf(node) };
}

/** what the node on a `bank` socket hands on -> { text, damage, vary } | null */
export function sourceOf(from) {
    if (isA(from, "ULSFilmMonitor")) return composerSource(from);
    if (isA(from, "ULSDefectGenerator")) { const g = genSpec(from); return { text: composeText(null, g, "", g.level, 1), damage: 1, vary: null, genNode: from }; }
    if (isA(from, "ULSDefectBank")) { const t = bankText(from); return t === null ? null : { text: t, damage: 1, vary: null, bankNode: from }; }
    return null;
}
app.phFilmSource = sourceOf;   // FX Film's pane asks here (it does not import this module)

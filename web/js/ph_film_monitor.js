// Polyhedron Film Monitor (v1678) -- a large pane that plays, in a loop, what a Defect Bank's recipe lays on a picture.
//  - The pane draws nothing of the film itself: the server makes every frame with the functions the run uses
//    (nodes/ph_film_monitor.py -> ph_film_recipe.frame) and sends them in blocks of 12 as one JPEG sheet. The pane
//    plays what is there and asks for the next block; a change asks anew and keeps the old pictures until the first
//    new block is there.
//  - The recipe is read from the Defect Bank wired to `bank` (kind "library"), as it stands -- nothing has to run.
//    Seed, damage, gate, size, line width, blend and loop come from the FX Film on the same Defect Bank.
//  - Two columns per row: the TICK is "in the film" -- it changes the recipe in the Defect Bank (which group plays,
//    which kinds the generator makes, leaks, slips, window, shown). The EYE is "look at" -- a view only, kept in
//    node.properties; a part looked at alone is exactly its share of the full film.
//  - v1681: the pane always begins on pause -- a new node, a loaded workflow; "play" runs it until the page is loaded
//    again (the state is not saved). The pictures are drawn meanwhile, so the strip shows where marks are.
//  - v1686: FX Film's own flicker and weave are laid too. Their tick sets the widget in FX Film (0, or as it was).
//  - v1698: the timeline (stage T0, to look at): one track a kind, light leaks and slips on tracks of their own, the
//    reel's wear above them, a ruler in seconds. Read on the server from the plans the run draws from
//    (/pls/film/timeline -> ph_film_recipe.timeline); the pane only paints it. A click goes to the frame.
//  - v1701 (stage T2, to set): drag on a track sets a block, drag a block moves it, drag one of its ends changes its
//    length; a click chooses it. The row under the tracks holds the chosen block's start, end and strength as numbers
//    to type, and buttons: delete, silence the track, let it run free, clear all. Everything is written into the
//    composer's settings (film.timeline); blocks of one track never overlap. Nothing is done by a key alone.
//  - The plain logic below is exported and run by the guard (tests/test_v1678_film_monitor.py) in node.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { parseFresh, parsePicks, KIND_LIBRARY, freshKinds, FRESH, FRESH_UI, freshLabel, LOOKS, WEAR, LIMITS, showWidget } from "./ph_defect_browser.js";
import { timelineSet, marksSet, composerSource, parseFilm, filmText, genSpec, applyMeasured, shapeWith, measuredLine, busyNote, fxLine, inputNode } from "./ph_film_compose.js";
import { varyOf } from "./ph_fx_core.js";

// = KINDS, PARTS, GROUPS of nodes/ph_film_recipe.py and BLOCK, COLS, BACKS of nodes/ph_film_monitor.py (guard)
export const KINDS = ["line", "scratch", "hair", "dust", "dirt", "abrasion"];
export const PARTS = ["leak", "slip", "screen", "window"];
export const GROUPS = ["made", "picked"];
export const OWN = { flicker: 0.25, weave: 0.3 };      // v1686: FX Film's own two, with what a tick sets when nothing is remembered
export const BLOCK = 12, COLS = 4;
export const BACKS = ["sample clip", "grey", "black", "white", "picture"];
export const SAMPLES = ["auto", "film test, black and white", "film test, colour", "noir", "clouds", "test card", "synthwave", "portrait", "pixel sprite"];   // v1685: auto = the film test picture that goes with the recipe's film
export const SPEEDS = [["1", "1x"], ["0.5", "1/2"], ["0.25", "1/4"], ["0.125", "1/8"]];
export const TOTALS = [["48", "2 s"], ["120", "5 s"], ["240", "10 s"], ["480", "20 s"]];
export const DETAILS = [["480", "480 px"], ["640", "640 px"], ["960", "960 px"]];
export const FORMATS = [["4:3", "4:3"], ["16:9", "16:9"], ["9:16", "9:16"], ["1:1", "1:1"], ["picture", "as the picture"]];
// v1679: the varieties the generator makes of a kind (= ph_film_recipe.varieties_of, guard) and the limits of a kind's size
export const VARIETIES = {"line": ["clean and even", "broken in 3-7 runs", "beaded (8+ pieces)", "one run, swelling width"], "scratch": ["straight hairline", "straight, uneven width or blob end", "dashed (3+ pieces)", "trail of fragments", "thick gouge or fibre clump", "thick or soft-edged", "wavy or S-shaped", "single arc"], "hair": ["straight hairline", "straight, uneven width or blob end", "dashed (3+ pieces)", "trail of fragments", "thick gouge or fibre clump", "thick or soft-edged", "kinked (sharp corner)", "wavy or S-shaped", "single arc", "loop, curl or knot"], "dust": ["compact, hard edge", "cluster with satellites", "elongated flake", "lumpy, lobed", "soft halo spot", "ring or hollow"], "dirt": ["compact, hard edge", "cluster with satellites", "elongated flake", "lumpy, lobed", "soft halo spot", "ring or hollow"], "abrasion": ["irregular trail along a line", "one solid mark", "scatter field", "regular chain along a line", "patch with a few fragments"]};
export const SIZE = [0.25, 4];
export const PART_LABEL = { leak: "light leaks", slip: "slips", screen: "shown on a wall", window: "frame window" };
const PART_KEY = { leak: "leak", slip: "slip", screen: "screen", window: "gate" };
const PROP = "ph_film_monitor";
export const MIN_W = 760, MIN_H = 520, PANE_MIN = 420;
const W = (node, name) => (node.widgets || []).find((w) => w.name === name);

// ---------------------------------------------------------------------------------------------- plain logic
/** what a recipe text plays -> the rows of the pane.
 *  hasGen: a film made fresh is in the recipe; gen: it plays. hasPicks: defects are picked; bank: they play.
 *  off: kinds the generator leaves out. parts: which of leaks / slips / shown / window are on. look: a named look
 *  (it sets every switch -- the ticks of kinds and parts are held then). picked: {kind: how many are picked and on}. */
export function stateOf(text) {
    const fr = parseFresh(text), picks = parsePicks(text);
    const hasGen = !!fr, hasPicks = picks.length > 0;
    const play = fr ? (hasPicks ? fr.play || "both" : "made") : "picked";
    const picked = {};
    for (const p of picks) { const k = String(p.id).split("_")[0]; if (KINDS.includes(k) && p.on !== false) picked[k] = (picked[k] | 0) + 1; }
    const g = fr || {};
    const parts = { leak: hasGen && g.leak !== "none", slip: hasGen && g.slip !== "none", window: hasGen && g.gate !== "none",
                    screen: hasGen && (g.screen === "projected" || (g.screen !== "none" && g.gate === "projected")) };
    return { fr, picks, hasGen, hasPicks, play, gen: hasGen && play !== "picked", bank: hasPicks && play !== "made", off: new Set(g.off || []),
             parts, look: g.look || "", picked, level: g.level || "", seed: g.seed | 0, shape: (g.shape && typeof g.shape === "object" && g.shape) || {} };
}

/** v1679: the shape of a kind -> the film made fresh to write, or null (no generator, a look, or no variety left).
 *  what: "size" (value: a number, held to SIZE; 1 = as measured) | "var:<variety>" (value: made or not). */
export function shapeSet(text, kind, what, value) {
    const s = stateOf(text);
    if (!s.fr || s.look || !KINDS.includes(kind)) return null;
    const shape = JSON.parse(JSON.stringify(s.shape)), o = Object.assign({}, shape[kind] || {});
    if (what === "size") {
        const v = Math.min(Math.max(Number(value) || 1, SIZE[0]), SIZE[1]);
        if (Math.abs(v - 1) < 1e-6) delete o.size; else o.size = Math.round(v * 1000) / 1000;
    } else if (what.startsWith("var:")) {
        const name = what.slice(4), no = new Set(o.no || []);
        if (!VARIETIES[kind].includes(name)) return null;
        if (value) no.delete(name); else no.add(name);
        if (no.size >= VARIETIES[kind].length) return null;    // the last variety stays: the kind's own tick switches it off
        if (no.size) o.no = VARIETIES[kind].filter((n) => no.has(n)); else delete o.no;
    } else return null;
    if (Object.keys(o).length) shape[kind] = o; else delete shape[kind];
    const fr = Object.assign({}, s.fr);
    if (Object.keys(shape).length) fr.shape = shape; else delete fr.shape;
    return { fresh: fr, picks: s.picks };
}

/** a tick of the pane -> the film made fresh to write (null: no generator) and the picks, or null when the tick
 *  would leave nothing to play. what: "gen" | "bank" | "kind:<kind>" | "part:<part>"; last: the values a part had
 *  before it was switched off ({leak, slip, gate, screen}); seed: for a generator that is added. */
export function tick(text, what, on, last = {}, seed = 1) {
    const s = stateOf(text);
    let fr = s.fr ? Object.assign({}, s.fr) : null;
    if (what === "gen") {
        if (on) { fr = fr || { level: "worn print", seed }; if (s.hasPicks) fr.play = s.bank || !s.hasGen ? "both" : "made"; }
        else { if (!s.hasPicks || !fr) return null; fr.play = "picked"; }
    } else if (what === "bank") {
        if (!s.hasPicks) return null;
        if (!fr) return on ? { fresh: null, picks: s.picks } : null;
        if (!on && !s.gen) return null;
        fr.play = on ? (s.gen ? "both" : "picked") : "made";
    } else if (what.startsWith("kind:")) {
        const k = what.slice(5);
        if (!fr || s.look || !KINDS.includes(k)) return null;
        const off = new Set(fr.off || []);
        if (on) off.delete(k); else off.add(k);
        fr.off = KINDS.filter((x) => off.has(x));
    } else if (what.startsWith("part:")) {
        const p = what.slice(5), key = PART_KEY[p];
        if (!fr || s.look || !key) return null;
        if (on) {
            const was = last[key];
            if (p === "screen") fr.screen = "projected";
            else if (was !== undefined && was !== "none") fr[key] = was; else delete fr[key];     // absent = auto
        } else fr[key] = "none";
    } else return null;
    return { fresh: fr, picks: s.picks };
}

/** the eyes -> what the server is asked to show: null = everything, else {marks: ["made:dust", ...], parts: [...]}. */
export function viewOf(hide) {
    const h = new Set(Array.isArray(hide) ? hide : []);
    const marks = [], parts = PARTS.filter((p) => !h.has("part:" + p));
    for (const g of GROUPS) for (const k of KINDS) if (!h.has(g + ":" + k) && !h.has(g)) marks.push(g + ":" + k);
    return marks.length === GROUPS.length * KINDS.length && parts.length === PARTS.length ? null : { marks, parts };
}
/** "only this row": everything else hidden. key: "made" | "picked" | "made:<kind>" | "picked:<kind>" | "part:<part>" */
export function onlyOf(key) {
    const all = [];
    for (const g of GROUPS) for (const k of KINDS) all.push(g + ":" + k);
    for (const p of PARTS) all.push("part:" + p);
    for (const k in OWN) all.push("own:" + k);
    return all.filter((x) => !(x === key || x.startsWith(key + ":")));
}
/** an eye clicked: the row's keys go into or out of the hidden ones. */
export function eye(hide, key) {
    const h = new Set((Array.isArray(hide) ? hide : []).filter((x) => x !== "made" && x !== "picked"));
    const mine = GROUPS.includes(key) ? KINDS.map((k) => key + ":" + k) : [key];
    const shown = mine.some((x) => !h.has(x));
    for (const x of mine) { if (shown) h.add(x); else h.delete(x); }
    return [...h].sort();
}
/** v1686: what is asked for of FX Film's own flicker and weave: its value, or 0 when the eye leaves it out. */
export const ownOf = (fx, hide) => { const h = new Set(hide || []), o = {}; for (const k in OWN) o[k] = h.has("own:" + k) ? 0 : Number(fx[k]) || 0; return o; };
export const seen = (hide, key) => { const h = new Set(hide || []); return GROUPS.includes(key) ? KINDS.some((k) => !h.has(key + ":" + k)) : !h.has(key); };

/** the size of a frame: `detail` px on the long edge, even numbers, in the format's shape. */
export function frameSize(detail, format, run) {
    let a = { "4:3": 4 / 3, "16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1 }[format];
    if (!a) a = run && run.w > 0 && run.h > 0 ? run.w / run.h : 4 / 3;
    const d = Math.min(Math.max(Number(detail) || 640, 160), 960);
    const w = a >= 1 ? d : d * a, h = a >= 1 ? d / a : d;
    return [Math.max(160, Math.round(w / 2) * 2), Math.max(160, Math.round(h / 2) * 2)];
}
export const blockOf = (frame) => Math.floor(frame / BLOCK);
export const blocksOf = (total) => Math.ceil(total / BLOCK);
/** where frame f sits in its block's sheet -> [sx, sy] in frames */
export const cellOf = (frame) => { const i = frame % BLOCK; return [i % COLS, Math.floor(i / COLS)]; };
/** the block to ask for next: the play head's own, then the ones after it, then from the start. -1: all are there. */
export function nextBlock(have, total, frame) {
    const n = blocksOf(total), b0 = Math.min(blockOf(frame), n - 1);
    for (let i = 0; i < n; i++) { const b = (b0 + i) % n; if (!have.has(b)) return b; }
    return -1;
}
/** the frame after `frame` when playing: on through what is there, back to the start where it ends. */
export function advance(have, total, frame) {
    const nx = (frame + 1) % total;
    return have.has(blockOf(nx)) ? nx : (have.has(0) ? 0 : frame);
}

// v1698: the timeline. = TRACKS of nodes/ph_film_recipe.py (guard)
export const TRACKS = ["line", "scratch", "hair", "dust", "dirt", "abrasion", "leak", "slip"];
export const TRACK_LABEL = { leak: "light leaks", slip: "slips" };
export const TL = { ruler: 14, row: 12, names: 74, fps: 24 };
export const tlHeight = () => TL.ruler + TL.row * (TRACKS.length + 1);
/** what the timeline is asked with: the film of the frames' request, nothing of the view (eyes, background) */
export function tlBody(body) {
    const o = {};
    for (const k of ["picks", "w", "h", "seed", "damage", "size", "lw", "loop", "blend", "vary", "vary_base", "total", "clip"]) if (body[k] !== undefined) o[k] = body[k];
    return o;
}
/** how bright a frame of a track is drawn: 0 nothing, then by how many marks are on it */
export const tlLevel = (n) => (n > 0 ? Math.min(1, 0.35 + 0.65 * Math.min(n, 4) / 4) : 0);
/** the ruler's marks: [[frame, label or ""]] -- every half second a mark, a label every second (every 2 or 5 s on a long loop) */
export function tlTicks(total, fps = TL.fps) {
    const out = [], secs = total / fps, each = secs > 12 ? 5 : secs > 6 ? 2 : 1;
    for (let k = 0; k * fps / 2 < total; k++) { const f = Math.round(k * fps / 2); out.push([f, k % 2 === 0 && (k / 2) % each === 0 ? (k / 2) + " s" : ""]); }
    return out;
}
/** the frame under a point x of a track width wide */
export const tlFrameAt = (x, width, total, view) => { const [a, b] = view || [0, total]; return Math.min(total - 1, Math.max(0, Math.floor(a + x / Math.max(width, 1) * (b - a)))); };
// v1707: the stretch looked at -- [first frame, after the last], fractions allowed; null = the whole film
export const TL_MIN = 8;                                   // frames: closer the zoom does not go
export const TL_GAP = 12;                                  // px: marks that begin nearer to each other than this are drawn and taken as one group
/** the stretch a view means, inside 0..total */
export function tlView(view, total) {
    if (!view || !(view[1] > view[0])) return [0, total];
    const span = Math.min(Math.max(view[1] - view[0], Math.min(TL_MIN, total)), total), a = Math.min(Math.max(view[0], 0), total - span);
    return [a, a + span];
}
/** zoom by `factor` (> 1: closer) so that frame `at` stays where it is; the whole film again -> null */
export function tlZoom(view, total, at, factor) {
    const [a, b] = tlView(view, total), span = Math.min(Math.max((b - a) / factor, Math.min(TL_MIN, total)), total);
    if (span >= total) return null;
    const k = (at - a) / (b - a);
    return tlView([at - k * span, at - k * span + span], total);
}
/** the view moved by so many frames */
export const tlPan = (view, total, by) => { const [a, b] = tlView(view, total); return b - a >= total ? null : tlView([a + by, b + by], total); };
/** v1707: what a track shows at a zoom. marks: [[id, first, frames, strength, made]] sorted by first; pxPerFrame: CSS px a frame is wide.
 *  Marks that begin nearer than TL_GAP px after the one before are one group -> [{a, b: frames [a, b), n: marks in it, ids, strong: the strongest, made: of them made}].
 *  So a track never falls into splinters (what can be chosen lies TL_GAP px apart at least): far out a dense stretch is one bar,
 *  closer in it parts into its marks -- also marks that touch or lie over each other, each by its beginning. */
export function tlGroups(marks, pxPerFrame, gap = TL_GAP) {
    const out = [];
    for (const [id, f, n, st, made] of marks || []) {
        const g = out[out.length - 1];
        if (g && ((f - g.s) * pxPerFrame < gap || (g.ids.includes(id) && f <= g.b))) { g.s = f; g.b = Math.max(g.b, f + n); if (!g.ids.includes(id)) { g.ids.push(id); g.n++; g.made += made ? 1 : 0; } g.strong = Math.max(g.strong, st); }
        else out.push({ a: f, b: f + n, s: f, n: 1, ids: [id], strong: st, made: made ? 1 : 0 });
    }
    return out;
}
/** the group under a frame position (fractions allowed), with `tol` frames of reach -> its index or -1; of groups that lie over each other the one that begins last (it is drawn on top) */
export function tlGroupAt(groups, at, tol = 0) { for (let i = (groups || []).length - 1; i >= 0; i--) if (at >= groups[i].a - tol && at < groups[i].b + tol) return i; return -1; }
// v1709: marks set by hand. = MARK_ID, MARK_GAIN of nodes/ph_film_recipe.py (guard)
export const MARK_ID = 1000000;
export const MARK_GAIN = [0.05, 4];
export const TL_LONG = ["line", "hair", "leak", "slip"];   // tracks whose marks stand for a while: a mark's end can be dragged
/** the marks of a track while some of them are dragged: ids moved by so many frames, or the one given so many frames */
export function tlShift(marks, ids, by, frames) {
    return (marks || []).map((m) => ids.includes(m[0]) ? [m[0], m[1] + (by || 0), frames > 0 ? frames : m[2], m[3], m[4]] : m).sort((a, b) => a[1] - b[1] || a[0] - b[0]);
}
/** how far marks may be moved by a drag of `by` frames: together, one frame of each stays in the clip */
export function tlBy(marks, ids, by, clip) {
    const on = (marks || []).filter((m) => ids.includes(m[0]));
    if (!on.length) return 0;
    const lo = Math.max(...on.map((m) => 1 - (m[1] + m[2]))), hi = Math.min(...on.map((m) => clip - 1 - m[1]));
    return Math.min(Math.max(Math.round(by), Math.min(lo, 0)), Math.max(hi, 0));
}
/** the ids of the marks that show between two frame positions */
export function tlBetween(marks, a, b) { const lo = Math.min(a, b), hi = Math.max(a, b), out = []; for (const m of marks || []) if (m[1] < hi && m[1] + m[2] > lo && !out.includes(m[0])) out.push(m[0]); return out; }
/** a group in words */
export function tlGroupSay(track, g, both, fps = TL.fps) {
    const name = TRACK_LABEL[track] || track, kind = TRACKS.indexOf(track) < 6;
    return name + ": " + (g.n > 1 ? g.n + " marks" : "one mark") + ", frame " + (g.a + 1) + (g.b - g.a > 1 ? " to " + g.b : "") + " (" + (g.a / fps).toFixed(2) + " s, " + (g.b - g.a) + " frame" + (g.b - g.a > 1 ? "s" : "") + ")"
        + " \u00b7 strength " + (g.n > 1 ? "up to " : "") + Number(g.strong).toFixed(2) + (both && kind ? " \u00b7 " + (g.made === g.n ? "made" : g.made ? g.made + " made + " + (g.n - g.made) + " picked" : "picked") : "");
}
/** v1700: frames after a chain of steps, upstream first: {frames: n} sets, {times: m} is an interpolation (m * (n - 1) + 1) */
export function clipCount(steps) {
    let n = 0;
    for (const s of steps) { if (s.frames > 0) n = Math.round(s.frames); else if (s.times > 1 && n > 0) n = Math.round(s.times) * (n - 1) + 1; }
    return n;
}
/** v1700: what one node on the way says about the clip's length -- by its widgets, whatever node it is:
 *  a number of frames (`frames`, or `length` where it is not wired over), a timeline's seconds with its cuts, or a multiplier.
 *  w: name -> value of its widgets; wired: names of its inputs that are wired; fps: 24 */
export function clipStep(w, wired = [], fps = TL.fps) {
    if (typeof w.timeline === "string" && w.timeline.trim().startsWith("{")) {
        try { const t = JSON.parse(w.timeline); if (t && Number(t.seconds) > 0) return { frames: Math.round(Number(t.seconds) * fps), cuts: (Array.isArray(t.shots) ? t.shots : []).map((s) => Math.round(Number(s && s.at) * fps)).filter((f) => f > 0) }; } catch (e) { /* not a timeline */ }
    }
    for (const k of ["frames", "length", "frame_load_cap"]) if (Number(w[k]) > 1 && !wired.includes(k) && !(k === "length" && wired.includes("duration_seconds"))) return { frames: Number(w[k]) };
    if (Number(w.multiplier) > 1 && (w.rate_mode === undefined || String(w.rate_mode).includes("multipl"))) return { times: Number(w.multiplier) };
    return null;
}
/** v1700: the cuts of a clip after the steps that follow them (an interpolation moves them) */
export function clipCuts(steps) {
    let cuts = [];
    for (const s of steps) { if (s.frames > 0) cuts = (s.cuts || []).slice(); else if (s.times > 1) cuts = cuts.map((c) => c * Math.round(s.times)); }
    return cuts;
}
// v1701: setting blocks. Blocks are [start, end, strength] in shares of the clip, sorted, never overlapping.
export const TL_EDGE = 5;                                  // px: so near a block's end the drag changes its length
/** the track under a height y (CSS px from the canvas' top), null on the ruler and the reel's row */
export const tlTrackAt = (y) => { const i = Math.floor((y - TL.ruler) / TL.row) - 1; return i >= 0 && i < TRACKS.length ? TRACKS[i] : null; };
/** the block of a track under a share of the clip -> {i, part: "start" | "end" | "body"} or null; tol: the edge's reach as a share */
export function tlHit(blocks, share, tol) {
    for (let i = 0; i < (blocks || []).length; i++) {
        const [a, b] = blocks[i];
        if (share < a - tol || share > b + tol) continue;
        const near = Math.min(tol, (b - a) / 3);
        return { i, part: share <= a + near ? "start" : share >= b - near ? "end" : "body" };
    }
    return null;
}
const snap = (x, step) => Math.round(Math.round(x / step) * step * 1e4) / 1e4;
/** the room a block has between its neighbours: [the end of the one before, the start of the one after] */
export function tlRoom(blocks, i) {
    let lo = 0, hi = 1;
    blocks.forEach((b, j) => { if (j === i) return; if (b[1] <= blocks[i][0] + 1e-9) lo = Math.max(lo, b[1]); if (b[0] >= blocks[i][1] - 1e-9) hi = Math.min(hi, b[0]); });
    return [lo, hi];
}
/** a block dragged from share s0 to s1 (its body: moved; an end: its length) -> the track's blocks anew. step: one frame as a share */
export function tlDrag(blocks, i, part, s0, s1, step) {
    const out = blocks.map((b) => b.slice()), [lo, hi] = tlRoom(blocks, i), [a, b] = blocks[i];
    if (part === "body") { const d = Math.min(Math.max(snap(s1 - s0, step), lo - a), hi - b); out[i][0] = snap(a + d, 1e-4); out[i][1] = snap(b + d, 1e-4); }
    else if (part === "start") out[i][0] = Math.min(Math.max(snap(s1, step), lo), snap(b - step, 1e-4));
    else out[i][1] = Math.max(Math.min(snap(s1, step), hi), snap(a + step, 1e-4));
    return out;
}
/** a new block drawn from share s0 to s1, kept to the free room around s0 -> the track's blocks with it, null when s0 lies in a block or nothing is left */
export function tlNew(blocks, s0, s1, step, strength = 1) {
    blocks = blocks || [];
    if (blocks.some((b) => s0 >= b[0] && s0 < b[1])) return null;
    let lo = 0, hi = 1;
    for (const b of blocks) { if (b[1] <= s0) lo = Math.max(lo, b[1]); if (b[0] > s0) hi = Math.min(hi, b[0]); }
    const a = Math.max(lo, snap(Math.min(s0, s1), step)), e = Math.min(hi, snap(Math.max(s0, s1), step));
    if (e - a < step - 1e-9) return null;
    return blocks.map((b) => b.slice()).concat([[a, e, strength]]).sort((x, y) => x[0] - y[0]);
}
/** the timeline with a track's blocks set (an empty list silences it); blocks null: the track runs free again */
export function tlWith(set, track, blocks) {
    const o = {};
    for (const k of TRACKS) { if (k === track) { if (blocks) o[k] = blocks.map((b) => b.slice()); } else if (set && set[k]) o[k] = set[k].map((b) => b.slice()); }
    return o;
}
// v1704: presets. = PRESETS_BUILT of nodes/ph_film_recipe.py (guard): the six timing recipes ARE presets
export const PRESETS_BUILT = ["episodes", "steady", "slow drift", "leader", "bursts", "running lines"];
/** which preset the composer's settings F are: a timing recipe's name when no block and no mark is set by hand and that recipe runs, else "" (or "even") */
export function presetOf(F) {
    const t = F && F.time !== undefined && F.time !== null ? String(F.time) : PRESETS_BUILT[0];
    return F && ((F.timeline && Object.keys(F.timeline).length) || (F.marks && Object.keys(F.marks).length)) ? "" : (PRESETS_BUILT.includes(t) ? t : "");
}
/** a preset {time, timeline} laid into the settings F: its timing recipe and its blocks take the place of what was there */
export function presetInto(F, p) {
    const t = String((p && p.time) || PRESETS_BUILT[0]);
    if (t === PRESETS_BUILT[0]) delete F.time; else F.time = t;
    const tl = p && p.timeline && typeof p.timeline === "object" ? p.timeline : {};
    if (Object.keys(tl).length) F.timeline = JSON.parse(JSON.stringify(tl)); else delete F.timeline;
    const mk = p && p.marks && typeof p.marks === "object" ? p.marks : {};      // v1709
    if (Object.keys(mk).length) F.marks = JSON.parse(JSON.stringify(mk)); else delete F.marks;
    return F;
}
/** v1705: does the film hold both sources -- marks the Defect Generator made AND picked defects of a Defect Bank? */
export function tlBoth(tl) {
    if (!tl || !tl.tracks) return false;
    if (tl._both === undefined) {
        let made = 0, picked = 0;
        // the six kinds only: a leak or a slip is no one's mark
        for (const k of TRACKS.slice(0, 6)) { const t = tl.tracks[k]; if (!t || !t.made) continue; for (let f = 0; f < t.count.length; f++) { made += t.made[f]; picked += t.count[f] - t.made[f]; } }
        Object.defineProperty(tl, "_both", { value: made > 0 && picked > 0, enumerable: false });
    }
    return tl._both;
}
/** what is on a frame, in words. v1703/v1705: in a film of both sources every kind says whose marks they are */
export function tlSay(tl, f, fps = TL.fps) {
    if (!tl || !tl.tracks) return "";
    const both = tlBoth(tl), KIND = TRACKS.slice(0, 6);
    const on = TRACKS.filter((k) => tl.tracks[k] && tl.tracks[k].count[f] > 0).map((k) => { const c = tl.tracks[k].count[f], m = tl.tracks[k].made ? tl.tracks[k].made[f] : 0;
        return (TRACK_LABEL[k] || k) + " " + c + (both && KIND.includes(k) ? (m > 0 && m < c ? " (" + m + " made + " + (c - m) + " picked)" : m > 0 ? " (made)" : " (picked)") : ""); });
    return "frame " + (f + 1) + " (" + (f / fps).toFixed(2) + " s): " + (on.length ? on.join(", ") : "clean") + (tl.reel ? " \u00b7 reel wear " + Number(tl.reel[f]).toFixed(2) : "");
}

// ---------------------------------------------------------------------------------------------- the graph
function bankNodeOf(node) {
    const i = (node.inputs || []).findIndex((s) => s.name === "bank");
    if (i < 0 || node.inputs[i].link == null) return null;
    try { return node.getInputNode ? node.getInputNode(i) : null; } catch (e) { return null; }
}
function filmNodeOf(node, bank) {
    const out = [];
    for (const n of node.graph?._nodes || app.graph?._nodes || []) {
        if (n.type !== "ULSFXFilm" && n.comfyClass !== "ULSFXFilm") continue;
        const i = (n.inputs || []).findIndex((s) => s.name === "bank");
        if (i < 0 || n.inputs[i].link == null) continue;
        let from = null;
        try { from = n.getInputNode(i); } catch (e) { /* none */ }
        if (from === node) out.unshift(n);                   // v1691: the composer's own film goes into it
        else if (bank && from === bank) out.push(n);         // before v1691: beside FX Film, on the same Defect Bank
    }
    return out[0] || null;
}
/** v1700: the clip's length from the wiring -- from FX Film's picture upstream, node by node (clipStep), up to the node that
 *  says how many frames there are. -> {frames, cuts, from} or null when the wiring does not say. */
function clipOf(film) {
    const steps = [], seen = new Set();
    let n = film, from = "";
    for (let hop = 0; hop < 40 && n && !seen.has(n.id); hop++) {
        seen.add(n.id);
        if (n !== film) {
            const w = {}, wired = (n.inputs || []).filter((s) => s.link != null).map((s) => s.name);
            for (const x of n.widgets || []) w[x.name] = x.value;
            let st = clipStep(w, wired);
            if (!st && wired.includes("duration_seconds")) {     // a length wired in from a timeline
                const i = n.inputs.findIndex((s) => s.name === "duration_seconds"); let up = null;
                try { up = n.getInputNode(i); } catch (e) { /* none */ }
                const uw = {}; for (const x of (up && up.widgets) || []) uw[x.name] = x.value;
                st = up ? clipStep(uw, []) : null;
                if (st) from = up.title || up.type;
            }
            if (st) { steps.unshift(st); if (st.frames > 0) { from = from || n.title || n.type; break; } }
        }
        const ins = n.inputs || [];
        let i = -1;
        for (const name of ["image", "images", "samples", "latent", "latent_image", "video"]) { i = ins.findIndex((s) => s.name === name && s.link != null); if (i >= 0) break; }
        if (i < 0) i = ins.findIndex((s) => s.link != null && (s.type === "IMAGE" || s.type === "LATENT" || s.type === "VIDEO"));
        if (i < 0) break;
        try { n = n.getInputNode(i); } catch (e) { n = null; }
    }
    const frames = clipCount(steps);
    return frames > 1 ? { frames, cuts: clipCuts(steps), from } : null;
}
function sourceOf(node) {
    const s = composerSource(node);
    if (!s) return { why: "Wire a Defect Bank (kind \u201c" + KIND_LIBRARY + "\u201d) to bank, a Defect Generator to generator, or both -- the pane plays the film they make." };
    const film = filmNodeOf(node, s.bankNode), v = (n, d) => { const w = film && W(film, n); return w ? w.value : d; };
    const seed = Number(v("pattern_seed", 0)) || 0, fv = film ? varyOf(film) : null;
    return { bank: s.bankNode, gen: s.genNode, legacy: s.legacy, film, text: String(s.text || ""), clip: film ? clipOf(film) : null,
             fx: { seed, damage: Number(v("damage", 1)) * s.damage, size: Number(v("defect_size", 1)), lw: Number(v("clip_line_width", 1)),
                   loop: Number(v("loop_frames", 0)) | 0, gate: film ? Number(v("gate", 0)) || 0 : 1, blend: String(v("wear_blend", "")),
                   flicker: Number(v("flicker", 0)) || 0, weave: Number(v("weave", 0)) || 0, custom: !film || String(v("preset", "custom")).startsWith("custom"),
                   vary: s.vary || fv, vary_base: s.vary ? 0 : seed, vary_fx: fv } };   // v1691: the composer's own seed, else FX Film's
}

// ---------------------------------------------------------------------------------------------- the pane
const CSS = `
.ph-fmo { display:flex; flex-direction:column; gap:6px; width:100%; height:100%; min-height:0; box-sizing:border-box; color:#cfd9e6; font:11px/1.3 system-ui,sans-serif; }
.ph-fmo-bar { display:flex; flex-wrap:wrap; gap:5px; align-items:center; flex:none; }
.ph-fmo-bar span { color:#9fb2c8; white-space:nowrap; }
.ph-fmo button { background:linear-gradient(#34476a,#2a3a57); color:#e8eefb; border:1px solid #4d6898; border-radius:4px; font:11px/1 system-ui,sans-serif; padding:4px 8px; cursor:pointer; white-space:nowrap; }
.ph-fmo button:hover { border-color:#7f9cd0; background:linear-gradient(#3e5480,#314466); }
.ph-fmo button.on { background:#2f5d8f; border-color:#8cc8ff; color:#fff; }
.ph-fmo button:disabled { opacity:.4; cursor:default; }
.ph-fmo select { background:#1c2634; color:#e8eefb; border:1px solid #4d6898; border-radius:4px; font:11px/1 system-ui,sans-serif; padding:3px 4px; }
.ph-fmo input[type=range] { flex:1 1 120px; min-width:80px; height:14px; accent-color:#8cc8ff; }
.ph-fmo-strip { flex:none; width:100%; height:10px; display:block; border-radius:3px; cursor:pointer; }
.ph-fmo-tl-row { display:flex; }
.ph-fmo-tl-edit { display:flex; flex-wrap:wrap; align-items:center; gap:5px; padding:3px 5px; border-top:1px solid #2b3a4d; background:#12181f; color:#9fb2c8; font-size:10px; min-height:22px; }
.ph-fmo-tl-edit b { color:#f0c890; font-weight:600; }
.ph-fmo-tl-edit input[type=number] { width:56px; background:#1c2634; color:#e8eefb; border:1px solid #4d6898; border-radius:4px; font:11px/1 system-ui,sans-serif; padding:2px 4px; }
.ph-fmo-tl-edit button { padding:2px 7px; font-size:10px; }
.ph-fmo-tl-edit .sp { flex:1 1 auto; }
.ph-fmo-tl-edit input[type=text] { width:110px; background:#1c2634; color:#e8eefb; border:1px solid #4d6898; border-radius:4px; font:11px/1 system-ui,sans-serif; padding:2px 4px; }
.ph-fmo-tl-edit .pre { display:flex; align-items:center; gap:5px; padding-left:8px; border-left:1px solid #2b3a4d; }
.ph-fmo-tl { flex:none; display:flex; flex-direction:column; background:#0b1017; border:1px solid #2b3a4d; border-radius:6px; overflow:hidden; }
.ph-fmo-tl.off { display:none; }
.ph-fmo-tl-names { flex:0 0 74px; display:flex; flex-direction:column; background:#12181f; border-right:1px solid #2b3a4d; color:#9fb2c8; font-size:10px; }
.ph-fmo-tl-names div { height:12px; line-height:12px; padding:0 5px; white-space:nowrap; overflow:hidden; }
.ph-fmo-tl-names div.r { height:14px; line-height:14px; color:#7f93ab; }
.ph-fmo-tl-names div.t { cursor:pointer; }
.ph-fmo-tl-names div.t:hover { color:#e8eefb; background:#1c2634; }
.ph-fmo-tl-names div.t.on { color:#0b1017; background:#8cc8ff; font-weight:600; }
.ph-fmo-tl canvas { flex:1 1 auto; min-width:0; display:block; cursor:pointer; }
.ph-fmo-body { flex:1 1 auto; display:flex; gap:6px; min-height:160px; contain:size; }   /* v1702: contain -- the long list at the side does not make the node taller (Nodes 2.0 sizes a node by what is in it) */
.ph-fmo-view { flex:1 1 auto; position:relative; min-width:0; min-height:0; background:#0b1017; border:1px solid #2b3a4d; border-radius:6px; overflow:hidden; }
.ph-fmo-view canvas { position:absolute; inset:0; width:100%; height:100%; display:block; }
.ph-fmo-note { position:absolute; left:6px; bottom:6px; right:6px; color:#cfe3ff; background:#0b1017cc; border-radius:4px; padding:3px 6px; font-size:10px; pointer-events:none; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ph-fmo-note:empty { display:none; }
.ph-fmo-msg { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; padding:24px; text-align:center; color:#9fb2c8; line-height:1.5; }
.ph-fmo-msg:empty { display:none; }
.ph-fmo-side { flex:0 0 232px; display:flex; flex-direction:column; gap:2px; overflow:hidden auto; background:#12181f; border:1px solid #2b3a4d; border-radius:6px; padding:6px 7px; box-sizing:border-box; overscroll-behavior:contain; }
.ph-fmo-row { display:flex; align-items:center; gap:5px; min-height:20px; color:#9fb2c8; }
.ph-fmo-row.head { color:#cfe3ff; font-weight:600; margin-top:5px; border-top:1px solid #2b3a4d; padding-top:5px; }
.ph-fmo-row.head:first-child { margin-top:0; border-top:none; padding-top:0; }
.ph-fmo-row.sub { padding-left:10px; }
.ph-fmo-row.cols { color:#7f93ab; font-size:10px; }
.ph-fmo-row .name { flex:1 1 auto; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.ph-fmo-row .name small { color:#7f93ab; font-weight:400; }
.ph-fmo-row input[type=checkbox] { flex:0 0 14px; width:14px; height:14px; margin:0; accent-color:#f0a030; }
.ph-fmo-row .gap { flex:0 0 14px; }
.ph-fmo .eye { flex:0 0 26px; padding:2px 0; text-align:center; }
.ph-fmo .eye.off { opacity:.45; background:#1c2634; }
.ph-fmo .only { flex:0 0 auto; padding:2px 5px; font-size:10px; }
.ph-fmo-shape { margin:1px 0 4px 24px; padding:3px 6px; border-left:2px solid #2f5d8f; background:#0f151c; border-radius:0 4px 4px 0; }
.ph-fmo-shape .ph-fmo-row { min-height:17px; font-size:10px; }
.ph-fmo-shape input[type=number] { width:58px; background:#1c2634; color:#e8eefb; border:1px solid #4d6898; border-radius:4px; font:11px/1 system-ui,sans-serif; padding:2px 4px; }
.ph-fmo-hint { color:#7f93ab; font-size:10px; line-height:1.35; margin-top:6px; white-space:normal; }
.ph-fmo-status { flex:none; color:#9fb2c8; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
`;
function style() {
    if (document.getElementById("ph-fmo-css")) return;
    const s = document.createElement("style");
    s.id = "ph-fmo-css"; s.textContent = CSS;
    document.head.appendChild(s);
}
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
function button(text, title, fn, cls) {
    const b = el("button", cls || "", text);
    b.title = title;
    b.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    b.addEventListener("click", (ev) => { ev.stopPropagation(); fn(ev); });
    return b;
}
function select(options, title, value, fn) {
    const s = el("select");
    s.title = title;
    for (const [v, t] of options) { const o = el("option", "", t); o.value = v; s.append(o); }
    s.value = value;
    for (const ev of ["pointerdown", "click", "keydown", "wheel"]) s.addEventListener(ev, (e) => e.stopPropagation(), ev === "wheel" ? { passive: true } : undefined);
    s.addEventListener("change", () => fn(s.value));
    return s;
}

class Monitor {
    constructor(node) {
        this.node = node;
        this.playing = false;                                  // v1681: always on pause first
        this.frame = 0; this.cur = null; this.old = null; this.busy = false; this.bmps = new Map(); this.sideKey = ""; this.keyAt = 0; this.wantKey = "";
        style();
        const root = this.root = el("div", "ph-fmo");
        root.setAttribute("data-pls-pane", "film composer");   // v1702: a pane, not a field (uls_vue_parity: not dimmed as one)
        const p = this.p;
        this.playBtn = button("", "play the loop / hold the picture", () => this.run(!this.playing));
        this.slider = el("input");
        this.slider.type = "range"; this.slider.min = "0"; this.slider.max = "119"; this.slider.step = "1"; this.slider.value = "0";
        this.slider.title = "the frame shown -- drag to look at single pictures";
        this.slider.addEventListener("pointerdown", (e) => e.stopPropagation());
        this.slider.addEventListener("input", (e) => { this.frame = Number(this.slider.value) | 0; this.pump(); this.paint(); e.stopPropagation(); });
        this.label = el("span", "", "0 / 120");
        const step = (d) => () => { const t = this.total(); this.run(false); this.frame = ((this.frame + d) % t + t) % t; this.pump(); this.paint(); };
        const bar = el("div", "ph-fmo-bar");
        bar.append(this.playBtn, button("\u25C0", "one picture back", step(-1)), button("\u25B6", "one picture on", step(1)),
            this.speedSel = select(SPEEDS, "how fast the loop plays: 1x = 24 pictures a second, slower to see single marks come and go", String(p.speed), (v) => this.set({ speed: Number(v) })),
            this.slider, this.label,
            el("span", "", "loop"), this.totalSel = select(TOTALS, "how much of the film's start the loop plays (FX Film's loop_frames, when set, is the film's own length and the limit)", String(p.total), (v) => this.set({ total: Number(v) })),
            el("span", "", "on"), this.backSel = select(BACKS.map((b) => [b, b === "picture" ? "your picture (after a run)" : b]),
                "what the film lies on: the sample clip, plain grey (light and dark marks both show), black (light marks, leaks), white (dark marks), or the picture wired to image after a run", p.back, (v) => this.set({ back: v })),
            this.sampleSel = select(SAMPLES.map((s) => [s, s === "auto" ? "film test (auto)" : s]), "which sample clip. film test (auto): a quiet picture with hardly an outline, so that the marks are what is seen -- grey for black and white film, a sunrise over hills for the rest", p.sample, (v) => this.set({ sample: v })),
            el("span", "", "size"), this.detailSel = select(DETAILS, "the long edge the frames are made at -- larger shows fine dust truer and takes longer", String(p.detail), (v) => this.set({ detail: Number(v) })),
            this.formatSel = select(FORMATS, "the shape of the frame", p.format, (v) => this.set({ format: v })),
            this.tlBtn = button("timeline", "show or hide the timeline: when each kind of mark, the light leaks and the slips come over the loop", () => this.set({ timeline: !this.p.timeline })));
        // v1698: the timeline -- to look at; the film is not changed here
        this.tl = el("div", "ph-fmo-tl");
        const names = el("div", "ph-fmo-tl-names");
        // v1707: a click on a name chooses that track -- it stands bright, the others step back; a click again lets go
        this.tlNames = TRACKS.map((k) => { const d = el("div", "t", TRACK_LABEL[k] || k); d.title = "choose this track: its marks stand bright, the others step back \u2013 click again to let go";
            d.addEventListener("pointerdown", (e) => { e.stopPropagation(); this.sel = this.sel && this.sel.track === k ? null : { track: k, i: -1 }; this.pick = null; this.tlBar(); this.paint(); }); return d; });
        names.append(el("div", "r", "seconds"), el("div", "", "reel wear"), ...this.tlNames);
        this.view = null; this.pick = null;
        this.tlCv = el("canvas");
        this.tlCv.style.height = tlHeight() + "px";
        const tlAt = (e) => { const r = this.tlCv.getBoundingClientRect(); return tlFrameAt(e.clientX - r.left, r.width, this.total(), this.viewOf()); };
        // v1707: the frame position under the mouse (fractions), and the group of marks there
        const tlPos = (e) => { const r = this.tlCv.getBoundingClientRect(), [a, b] = this.viewOf(); return { at: a + (e.clientX - r.left) / Math.max(r.width, 1) * (b - a), ppf: Math.max(r.width, 1) / (b - a), ruler: e.clientY - r.top < TL.ruler }; };
        const tlGroup = (e, track) => { const ms = track ? this.marksOn(track) : null; if (!ms) return null;
            const q = tlPos(e), gs = tlGroups(ms, q.ppf), i = tlGroupAt(gs, q.at, 2 / q.ppf); return i < 0 ? null : gs[i]; };
        // v1708: Nodes 2.0 hands a wheel over a node to the graph unless it is over an element marked so that holds the focus --
        // the timeline takes the focus while the mouse is on it (never away from a field being typed in) and gives it back
        this.tlCv.tabIndex = -1; this.tlCv.dataset.captureWheel = "true"; this.tlCv.style.outline = "none";
        this.tlCv.addEventListener("pointerenter", () => { const a = document.activeElement; if (!a || !/^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName) && !a.isContentEditable) { try { this.tlCv.focus({ preventScroll: true }); } catch (x) { /* none */ } } });
        this.tlCv.addEventListener("pointerleave", () => { if (document.activeElement === this.tlCv) this.tlCv.blur(); });
        this.tlCv.addEventListener("wheel", (e) => {          // the wheel zooms the time about the mouse
            e.preventDefault(); e.stopPropagation();
            this.view = tlZoom(this.view, this.total(), tlPos(e).at, e.deltaY < 0 ? 1.25 : 0.8); this.tlBar(); this.paint();
        }, { passive: false });
        // v1701: where the mouse is on the timeline -> {track, share of the clip, tol: an edge's reach, step: one frame}
        const tlPoint = (e) => { const r = this.tlCv.getBoundingClientRect(), clip = Math.max(this.clipN || this.total(), 1), [va, vb] = this.viewOf(), perPx = (vb - va) / Math.max(r.width, 1) / clip;
            return { track: tlTrackAt(e.clientY - r.top), share: Math.min(Math.max(va / clip + (e.clientX - r.left) * perPx, 0), 1), tol: TL_EDGE * perPx, step: 1 / clip }; };
        this.sel = null; this.drag = null; this.draft = null;
        this.tlCv.addEventListener("pointerdown", (e) => {
            e.stopPropagation(); this.run(false);
            const pt = tlPoint(e), can = this.canSet() && pt.track;
            this.drag = { x: e.clientX, frame: tlAt(e), pt, can, moved: false, hit: can ? tlHit(this.blocksOf(pt.track), pt.share, pt.tol) : null, group: tlGroup(e, pt.track), at: tlPos(e).at, pan: tlPos(e).ruler ? { at: tlPos(e).at, view: this.viewOf() } : null };
            // v1709: what a drag from here does. The ends of a block come first; then a mark or a group of marks (all that are
            // chosen, when it is one of them) -- its end where its kind stands for a while; on a track set by hand the free
            // room draws a range that chooses marks; on any other track it sets a block
            const d = this.drag, g = d.group;
            if (can && g && !(d.hit && d.hit.part !== "body")) {
                const mine = this.pickIds(pt.track), ids = g.ids.some((i) => mine.includes(i)) ? mine : g.ids;
                d.mark = { ids, end: g.n === 1 && ids.length === 1 && tlEndOf(e, pt.track, g) };
                d.hit = null;
            } else if (can && this.handOf(pt.track)) d.range = true;
            try { this.tlCv.setPointerCapture(e.pointerId); } catch (x) { /* no capture */ }
        });
        const tlEndOf = (e, track, g) => { const q = tlPos(e), px = (g.b - q.at) * q.ppf; return TL_LONG.includes(track) && (g.b - g.a) * q.ppf >= 3 * TL_EDGE && px <= TL_EDGE; };
        this.tlCv.addEventListener("pointermove", (e) => {
            const d = this.drag, pt = tlPoint(e);
            if (!d) {                                          // looking: what is on the frame, and what a drag here would do
                const film = this.shown(), hit = this.canSet() && pt.track ? tlHit(this.blocksOf(pt.track), pt.share, pt.tol) : null;
                const grp = tlGroup(e, pt.track), zoomed = !!this.view, set = this.canSet() && pt.track, edge = hit && hit.part !== "body", end = set && grp && grp.n === 1 && tlEndOf(e, pt.track, grp), hand = set && this.handOf(pt.track);
                this.tlCv.style.cursor = tlPos(e).ruler && zoomed ? "ew-resize" : edge || end ? "ew-resize" : grp ? (set ? "grab" : "pointer") : hit ? "grab" : (set ? "crosshair" : "pointer");
                this.tlCv.title = (tlSay(film && film.tl, tlAt(e)) || "the timeline is being read ...") + (grp ? "\n" + tlGroupSay(pt.track, grp, tlBoth(film.tl)) + " \u00b7 click: choose" + (grp.n > 1 ? " the group (closer in it parts into its marks)" : " it") : "")
                    + (set ? "\n" + (grp && !edge ? (end ? "drag: how long it stands" : "drag: move " + (grp.n > 1 ? "them" : "it")) + (hand ? "" : " \u2013 the track is then set by hand: it stays as it is now, whatever the seed is") : hand && !hit ? "drag: choose the marks in a range" : hit ? "drag: " + (hit.part === "body" ? "move this block" : "change its length") + " \u00b7 click: choose it" : "drag: set a block on \u201c" + (TRACK_LABEL[pt.track] || pt.track) + "\u201d (the track then shows inside its blocks only)") : "")
                    + (tlPos(e).ruler ? "\nwheel: zoom" + (zoomed ? " \u00b7 drag the ruler: move the stretch" : "") : "");
                return;
            }
            if (d.pan) {                                       // the ruler dragged: the stretch moves under the mouse
                if (Math.abs(e.clientX - d.x) > 3) d.moved = true;
                if (d.moved && this.view) { const r = this.tlCv.getBoundingClientRect(); this.view = tlPan(d.pan.view, this.total(), -(e.clientX - d.x) / Math.max(r.width, 1) * (d.pan.view[1] - d.pan.view[0])); this.paint(); }
                return;
            }
            if (!d.can) return;
            if (Math.abs(e.clientX - d.x) > 3) d.moved = true;
            if (!d.moved) return;
            if (d.mark) {                                      // v1709: marks moved, or one made longer or shorter
                const g = d.group, by = tlPos(e).at - d.at, ms = this.marksOn(d.pt.track);
                this.moved = d.mark.end ? { track: d.pt.track, ids: d.mark.ids, by: 0, frames: Math.max(1, Math.round(g.b - g.a + by)) } : { track: d.pt.track, ids: d.mark.ids, by: tlBy(ms, d.mark.ids, by, Math.max(this.clipN || this.total(), 1)) };
                this.paint(); return;
            }
            if (d.range) { this.range = { track: d.pt.track, a: d.at, b: tlPos(e).at }; this.paint(); return; }
            const bl = this.blocksOf(d.pt.track);
            const nb = d.hit ? tlDrag(bl, d.hit.i, d.hit.part, d.pt.share, pt.share, pt.step) : tlNew(bl, d.pt.share, pt.share, pt.step);
            this.draft = nb ? { track: d.pt.track, blocks: nb } : null;
            this.paint();
        });
        const tlEnd = (e) => {
            const d = this.drag;
            this.drag = null;
            try { this.tlCv.releasePointerCapture(e.pointerId); } catch (x) { /* none */ }
            if (!d) return;
            if (d.mark && d.moved && this.moved) {             // v1709
                const m = this.moved;
                this.sel = { track: m.track, i: -1 };
                if (m.frames > 0) this.editMarks(m.track, "length", { ids: m.ids, value: m.frames });
                else if (m.by) this.editMarks(m.track, "move", { ids: m.ids, by: m.by });
                else { this.moved = null; this.paint(); }
                return;
            }
            if (d.range && d.moved && this.range) {
                const ids = tlBetween(this.marksOn(d.pt.track), this.range.a, this.range.b);
                this.range = null; this.sel = { track: d.pt.track, i: -1 }; this.pick = ids.length ? { track: d.pt.track, ids: ids.join(",") } : null;
                this.tlBar(); this.paint(); return;
            }
            this.moved = null; this.range = null;
            if (d.can && d.moved && this.draft) {              // a drag: the block is set, moved or made longer or shorter
                const dr = this.draft, old = this.blocksOf(dr.track), was = d.hit ? old[d.hit.i] : null;
                const mine = d.hit ? dr.blocks[d.hit.i] : dr.blocks.find((b) => !old.some((o) => o[0] === b[0] && o[1] === b[1]));
                this.draft = null;
                this.setBlocks(dr.track, dr.blocks, mine || was);
                return;
            }
            this.draft = null;
            if (d.pan && d.moved) { this.tlBar(); this.paint(); return; }
            this.frame = d.frame;                              // a click: go there, and choose what is under it
            if (d.can) this.sel = { track: d.pt.track, i: d.hit ? d.hit.i : -1 };
            else if (d.pt.track && d.group) this.sel = { track: d.pt.track, i: -1 };
            this.pick = d.pt.track && d.group && (!d.hit || d.mark) ? { track: d.pt.track, ids: d.group.ids.join(",") } : null;      // v1707: the mark or group of marks under the click
            this.pump(); this.paint(); this.tlBar();
        };
        this.tlCv.addEventListener("pointerup", tlEnd);
        this.tlCv.addEventListener("pointercancel", (e) => { this.draft = null; this.drag = null; this.moved = null; this.range = null; this.paint(); try { this.tlCv.releasePointerCapture(e.pointerId); } catch (x) { /* none */ } });
        const tlRow = el("div", "ph-fmo-tl-row");
        tlRow.append(names, this.tlCv);
        this.tlEdit = el("div", "ph-fmo-tl-edit");
        for (const ev of ["pointerdown", "wheel", "keydown"]) this.tlEdit.addEventListener(ev, (e) => e.stopPropagation(), ev === "wheel" ? { passive: true } : undefined);
        this.tl.append(tlRow, this.tlEdit);
        // v1678: where in the loop the marks looked at are -- a rare kind (a scratch shows for a picture or two) is found at a glance
        this.strip = el("canvas", "ph-fmo-strip");
        this.strip.title = "where in the loop marks are (of what is looked at): the brighter, the more -- click to go there";
        this.strip.addEventListener("pointerdown", (e) => { const r = this.strip.getBoundingClientRect(), t = this.total(); this.frame = Math.min(t - 1, Math.max(0, Math.floor((e.clientX - r.left) / Math.max(r.width, 1) * t))); this.pump(); this.paint(); e.stopPropagation(); });
        const body = el("div", "ph-fmo-body"), view = el("div", "ph-fmo-view");
        this.cv = el("canvas");
        this.msg = el("div", "ph-fmo-msg");
        this.note = el("div", "ph-fmo-note");
        view.append(this.cv, this.msg, this.note);
        this.side = el("div", "ph-fmo-side");
        for (const ev of ["pointerdown", "wheel"]) this.side.addEventListener(ev, (e) => e.stopPropagation(), ev === "wheel" ? { passive: true } : undefined);
        body.append(view, this.side);
        this.status = el("div", "ph-fmo-status");
        root.append(bar, this.strip, this.tl, body, this.status);
        this.ro = typeof ResizeObserver === "function" ? new ResizeObserver(() => this.paint()) : null;
        this.ro?.observe(view);
        this.ro?.observe(this.tl);
        this.timer = setInterval(() => { try { this.watch(); } catch (e) { /* view only */ } }, 300);
        this.last = 0;
        const loop = (t) => { if (this.dead) return; try { this.play(t); } catch (e) { /* view only */ } this.raf = requestAnimationFrame(loop); };
        this.raf = requestAnimationFrame(loop);
        this.sync();
    }
    get p() {
        const q = this.node.properties = this.node.properties || {};
        const d = { open: [], hide: [], back: "sample clip", sample: "auto", speed: 1, total: 120, detail: 640, format: "4:3", last: {}, timeline: true };
        const o = q[PROP] || (q[PROP] = {});
        for (const k in d) if (o[k] === undefined) o[k] = d[k];
        if (!o.v) { if (o.sample === "portrait") o.sample = "auto"; o.v = 2; }      // v1685: the old start picture gives way to the film test
        delete o.playing;                                      // v1681: kept by v1678-v1680, not any more
        return o;
    }
    set(d) {
        Object.assign(this.p, d);
        this.node.graph?.change?.();
        this.sync(); this.sideKey = ""; this.watch(true); this.paint();
    }
    run(on) { this.playing = !!on; this.sync(); }
    sync() {
        const p = this.p;
        this.playBtn.textContent = this.playing ? "\u275A\u275A pause" : "\u25B6 play";
        this.playBtn.classList.toggle("on", this.playing);
        for (const [s, v] of [[this.speedSel, p.speed], [this.totalSel, p.total], [this.backSel, p.back], [this.sampleSel, p.sample], [this.detailSel, p.detail], [this.formatSel, p.format]]) if (s && s.value !== String(v)) s.value = String(v);
        this.tlBtn.classList.toggle("on", !!p.timeline);
        this.tlBar();
        this.tl.classList.toggle("off", !p.timeline);
        this.sampleSel.style.display = p.back === "sample clip" || (p.back === "picture" && !(this.node._fmoRun && this.node._fmoRun.frames)) ? "" : "none";
    }
    /** v1707: the stretch of the film the timeline shows: [first frame, after the last] */
    viewOf() { return tlView(this.view, this.total()); }
    total() { return (this.cur && this.cur.info && this.cur.info.total) || (this.old && this.old.info && this.old.info.total) || this.p.total; }
    // ---- what to ask for
    request() {
        const src = sourceOf(this.node);
        if (src.why) return { why: src.why };
        const p = this.p, run = this.node._fmoRun || null;
        const [w, h] = frameSize(p.detail, p.format, p.back === "picture" || p.format === "picture" ? run : null);
        const own = ownOf(src.fx, p.hide);
        // v1700: the clip's frames -- the wiring says it, else the last run's picture, else the loop the pane plays
        const clip = src.clip ? src.clip.frames : (run && run.clip > 1 ? run.clip : p.total);
        const short = (t) => { t = String(t || "").replace(/^[^A-Za-z0-9]+/, ""); return t.length > 26 ? t.slice(0, 25) + "\u2026" : t; };
        this.clipN = clip;
        this.clipSays = src.clip ? "clip " + clip + " frames (" + short(src.clip.from) + ")" : (run && run.clip > 1 ? "clip " + clip + " frames (the last run)" : "clip length not in the wiring: the loop's " + clip + " frames");
        this.cuts = src.clip ? src.clip.cuts : [];
        const body = { picks: src.text, w, h, seed: src.fx.seed, damage: src.fx.damage, size: src.fx.size, lw: src.fx.lw, loop: src.fx.loop, gate: src.fx.gate, flicker: own.flicker, weave: own.weave,
                       blend: src.fx.blend, vary: src.fx.vary || undefined, vary_base: src.fx.vary_base, vary_fx: src.fx.vary_fx || undefined, view: viewOf(p.hide), back: p.back, sample: p.sample, total: p.total, clip, node: String(this.node.id) };
        return { src, body, key: JSON.stringify(body) + "|" + (run ? run.stamp : 0) };
    }
    watch(now) {
        if (!this.root.isConnected) return;
        const r = this.request();
        this.req = r;
        if (r.why) { this.cur = null; this.old = null; this.drop(); this.msg.textContent = r.why; this.rows(null); this.say(); return; }
        this.msg.textContent = "";
        this.rows(r.src);
        const bk = this.canSet() + "|" + JSON.stringify(this.setOf()) + "|" + Object.entries(this.handSet() || {}).map(([k, v]) => k + v.length).join() + "|" + this.clipN;      // v1701: the row under the tracks follows the settings
        if (bk !== this.barKey) { this.barKey = bk; this.tlBar(); }
        if (r.key !== this.wantKey) { this.wantKey = r.key; this.keyAt = performance.now(); }
        // a slider being dragged in FX Film changes the key many times a second: ask when it has stood still a moment
        if ((!this.cur || this.cur.key !== r.key) && (now || performance.now() - this.keyAt >= 250)) {
            if (this.cur && this.cur.have.size) { this.old = this.cur; }
            this.cur = { key: r.key, body: r.body, have: new Map(), info: null, error: "" };
            this.dropBitmaps();
        }
        this.pump();
        this.readTimeline();
        this.say();
    }
    shown() { return this.cur && this.cur.have.size ? this.cur : this.old; }
    /** v1698: the timeline of the film being shown, asked once a film (after its first block: the marks are made by then) */
    async readTimeline() {
        const c = this.cur;
        if (!c || c.error || c.tl !== undefined || !c.have.size || !this.p.timeline) return;
        c.tl = null;
        try {
            const r = await api.fetchApi("/pls/film/timeline", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(tlBody(c.body)) });
            const j = await r.json();
            if (!j.ok) throw new Error(j.error || "HTTP " + r.status);
            c.tl = j;
            if (this.cur === c) {                              // v1709: the film's own timeline is there
                this.held = null;
                // marks of the plan are chosen by number: another seed or a block numbers them anew -- then nothing stays chosen
                const k = this.pick && this.pick.track, of = (tl) => JSON.stringify(((tl && tl.marks && tl.marks[k]) || []).filter((m) => this.pickIds(k).includes(m[0])).map((m) => m.slice(0, 3)));
                if (k && !this.handOf(k) && this.lastTl && of(this.lastTl) !== of(j)) this.pick = null;
                this.lastTl = j; this.tlBar();
            }
        } catch (e) { c.tl = { error: String(e && e.message ? e.message : e) }; }
        if (this.cur === c) this.paint();
    }
    async pump() {
        const c = this.cur;
        if (!c || this.busy || c.error) return;
        const tot = c.info ? c.info.total : c.body.total;
        const b = nextBlock(c.have, tot, Math.min(this.frame, tot - 1));
        if (b < 0) return;
        this.busy = true;
        try {
            const body = JSON.stringify(Object.assign({}, c.body, { start: b * BLOCK, count: BLOCK }));
            const r = await api.fetchApi("/pls/film/monitor", { method: "POST", headers: { "Content-Type": "application/json" }, body });
            if (!r.ok) { let e = "HTTP " + r.status; try { e = (await r.json()).error || e; } catch (x) { /* keep */ } throw new Error(e); }
            const info = JSON.parse(r.headers.get("X-PLS-Monitor") || "{}"), blob = await r.blob();
            if (this.cur === c) {
                c.info = info; c.have.set(b, blob);
                c.events = c.events || {};
                (info.events || []).forEach((n, k) => { c.events[info.start + k] = n; });
                if (this.old) { this.old = null; this.dropBitmaps(); }      // the first new block is there: the old film goes
                if (this.frame >= info.total) this.frame = 0;
                this.slider.max = String(Math.max(info.total - 1, 0));
            }
        } catch (e) { if (this.cur === c) c.error = String(e && e.message ? e.message : e); }
        this.busy = false;
        this.readTimeline();
        this.say(); this.paint();
        if (this.cur && !this.cur.error) this.pump();
    }
    // ---- the pictures
    dropBitmaps() { for (const b of this.bmps.values()) { try { b.bmp && b.bmp.close(); } catch (e) { /* gone */ } } this.bmps.clear(); }
    drop() { this.dropBitmaps(); }
    bitmap(film, b) {
        const k = film.key + "#" + b, hit = this.bmps.get(k);
        if (hit) return hit.bmp || null;
        const blob = film.have.get(b);
        if (!blob) return null;
        const slot = { bmp: null };
        this.bmps.set(k, slot);
        while (this.bmps.size > 4) { const first = this.bmps.keys().next().value; const o = this.bmps.get(first); try { o.bmp && o.bmp.close(); } catch (e) { /* gone */ } this.bmps.delete(first); }
        createImageBitmap(blob).then((bmp) => { if (this.bmps.get(k) === slot) { slot.bmp = bmp; this.paint(); } else { try { bmp.close(); } catch (e) { /* gone */ } } }).catch(() => { this.bmps.delete(k); });
        return null;
    }
    play(t) {
        const p = this.p, film = this.cur && this.cur.have.size ? this.cur : this.old;
        if (!this.playing || !film || !film.info || !this.root.isConnected) { this.last = t; return; }
        const stepMs = 1000 / (24 * (Number(p.speed) || 1));
        if (t - this.last < stepMs) return;
        this.last = t - Math.min((t - this.last) - stepMs, stepMs);     // keeps the beat, never runs after a long pause
        const nx = advance(film.have, film.info.total, Math.min(this.frame, film.info.total - 1));
        if (nx !== this.frame) { this.frame = nx; this.paint(); }
        const ahead = blockOf((nx + BLOCK) % film.info.total);          // the next sheet is unpacked before it is needed
        if (film.have.has(ahead)) this.bitmap(film, ahead);
    }
    paint() {
        const cv = this.cv, box = cv.parentNode;
        if (!box || !this.root.isConnected) return;
        const cw = Math.max(1, Math.round(box.clientWidth * (window.devicePixelRatio || 1))), ch = Math.max(1, Math.round(box.clientHeight * (window.devicePixelRatio || 1)));
        if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; this.drawn = null; }
        const film = this.cur && this.cur.have.size ? this.cur : this.old;
        const g = cv.getContext("2d");
        if (!film || !film.info) { g.fillStyle = "#0b1017"; g.fillRect(0, 0, cw, ch); this.drawn = null; this.say(); return; }
        const i = film.info, f = Math.min(this.frame, i.total - 1), bmp = this.bitmap(film, blockOf(f));
        this.slider.value = String(f);
        this.label.textContent = (f + 1) + " / " + i.total;
        this.marksStrip(film, f);
        this.timelinePaint(film, f);
        if (!bmp) return;                                     // being unpacked: the picture before stays
        const [cx, cy] = cellOf(f), s = Math.min(cw / i.w, ch / i.h), dw = Math.round(i.w * s), dh = Math.round(i.h * s);
        g.fillStyle = "#0b1017"; g.fillRect(0, 0, cw, ch);
        g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
        g.drawImage(bmp, cx * i.w, cy * i.h, i.w, i.h, Math.floor((cw - dw) / 2), Math.floor((ch - dh) / 2), dw, dh);
    }
    timelinePaint(film, f) {
        if (!this.p.timeline) return;
        const cv = this.tlCv, dpr = window.devicePixelRatio || 1, wpx = Math.max(1, Math.round(cv.clientWidth * dpr)), hpx = Math.max(1, Math.round(tlHeight() * dpr));
        if (cv.width !== wpx || cv.height !== hpx) { cv.width = wpx; cv.height = hpx; }
        const g = cv.getContext("2d"), t = film.info.total, tl = film.tl, RH = TL.row * dpr, R0 = TL.ruler * dpr;
        if (this.playing && this.view) { const [a, b] = tlView(this.view, t); if (f < a || f >= b) this.view = tlView([f, f + (b - a)], t); }      // v1707: playing, the stretch follows the picture
        const [V0, V1] = tlView(this.view, t), K0 = Math.max(0, Math.floor(V0)), K1 = Math.min(t, Math.ceil(V1)), PPF = wpx / (V1 - V0);
        const X = (k) => Math.floor((k - V0) * PPF);
        g.fillStyle = "#0b1017"; g.fillRect(0, 0, wpx, hpx);
        g.font = Math.round(9 * dpr) + "px system-ui,sans-serif"; g.textBaseline = "middle";
        if (PPF / dpr >= 8) { g.fillStyle = "#1c2634"; for (let k = K0; k <= K1; k++) g.fillRect(X(k), R0 * 0.75, 1, R0 * 0.25); }      // close in: every frame has its mark on the ruler
        for (const [k, label] of tlTicks(t)) {                // the ruler, and its seconds as faint lines through the tracks
            g.fillStyle = label ? "#4d6898" : "#2b3a4d"; g.fillRect(X(k), label ? 0 : R0 * 0.55, 1, label ? R0 : R0 * 0.45);
            if (label) { g.fillStyle = "#151d28"; g.fillRect(X(k), R0, 1, hpx - R0); g.fillStyle = "#9fb2c8"; g.fillText(label, X(k) + 3 * dpr, R0 / 2); }
        }
        for (let i = 0; i <= TRACKS.length; i++) { g.fillStyle = "#1c2634"; g.fillRect(0, R0 + (i + 1) * RH - 1, wpx, 1); }
        if (!tl || tl.error || !tl.tracks) {
            g.fillStyle = "#7f93ab"; g.fillText(tl && tl.error ? "not read: " + tl.error : "reading the timeline ...", 8 * dpr, R0 + RH * 1.5);
        } else {
            if (tl.reel) {                                    // the reel's wear: bad stretches stand high
                g.fillStyle = "rgba(140,200,255,0.6)";            // v1699: 1 (the reel's mean) stands at half the row, twice the mean fills it
                for (let k = K0; k < K1; k++) { const v = Math.max(1, Math.min(1, Number(tl.reel[k]) / 2) * (RH - 2)); g.fillRect(X(k), R0 + RH - 1 - v, Math.max(1, X(k + 1) - X(k)), v); }
            }
            TRACKS.forEach((name, i) => {
                const c = tl.tracks[name].count, y = R0 + (i + 1) * RH, rgb = name === "leak" ? "159,240,224" : name === "slip" ? "185,168,255" : "140,200,255";
                const back = this.sel && this.sel.track !== name ? 0.4 : 1;      // v1707: a track is chosen -- the others step back
                if (!tl.marks) { for (let k = K0; k < K1; k++) { const a = tlLevel(c[k]) * back; if (a > 0) { g.fillStyle = "rgba(" + rgb + "," + a.toFixed(2) + ")"; g.fillRect(X(k), y + 1, Math.max(1, X(k + 1) - X(k)), RH - 3); } } return; }
                // v1707: the marks themselves, near ones as one group -- each a thing with an edge that can be chosen
                const picked = this.pickIds(name);
                g.font = Math.round(8 * dpr) + "px system-ui,sans-serif";
                const mv = this.moved && this.moved.track === name ? this.moved : null, base = this.marksOn(name, film) || [], own = base !== tl.marks[name];
                for (const m of tlGroups(mv ? tlShift(base, mv.ids, mv.by, mv.frames) : base, PPF / dpr)) {
                    if (m.b <= V0 || m.a >= V1) continue;
                    const x0 = X(m.a), x1 = Math.max(x0 + Math.round(3 * dpr), X(m.b)), wide = x1 - x0, on = picked.length > 0 && m.ids.some((i) => picked.includes(i));
                    let most = own || mv ? m.n : 0; for (let k = m.a; k < m.b; k++) most = Math.max(most, own || mv ? 0 : c[k] || 0);
                    g.fillStyle = "rgba(" + rgb + "," + (tlLevel(most) * back * (m.n > 1 ? 0.8 : 1)).toFixed(2) + ")"; g.fillRect(x0, y + 1, wide, RH - 3);
                    if (m.n > 1) { g.fillStyle = "rgba(11,16,23,0.35)"; for (let x = x0 + Math.round(3 * dpr); x < x1 - 1; x += Math.round(3 * dpr)) g.fillRect(x, y + 1, 1, RH - 3); }      // a group: ribbed
                    g.strokeStyle = on ? "#ffffff" : "rgba(" + rgb + "," + (0.9 * back).toFixed(2) + ")"; g.lineWidth = on ? Math.max(2, 2 * dpr) : Math.max(1, dpr); g.strokeRect(x0 + 0.5, y + 1.5, wide - 1, RH - 4);
                    if (m.n > 1 && wide > 22 * dpr) { g.fillStyle = "#0b1017"; g.fillText("\u00d7" + m.n, x0 + 3 * dpr, y + RH / 2); }
                }
            });
        }
        // v1709: a track set by hand has a bar at its left edge; one with no mark left is silent; the range being drawn
        const hand = this.handSet() || {};
        TRACKS.forEach((name, i) => {
            const y = R0 + (i + 1) * RH;
            if (!hand[name]) return;
            g.fillStyle = "#7fe0a8"; g.fillRect(0, y + 1, Math.max(2, 3 * dpr), RH - 3);
            if (!hand[name].length) { g.font = Math.round(8 * dpr) + "px system-ui,sans-serif"; g.fillStyle = "#7f93ab"; g.fillText("no mark", 7 * dpr, y + RH / 2); }
        });
        if (this.range) { const y = R0 + (TRACKS.indexOf(this.range.track) + 1) * RH, x0 = X(Math.min(this.range.a, this.range.b)), x1 = X(Math.max(this.range.a, this.range.b)); g.fillStyle = "rgba(255,255,255,0.14)"; g.fillRect(x0, y, x1 - x0, RH - 1); g.strokeStyle = "#e8eefb"; g.lineWidth = 1; g.strokeRect(x0 + 0.5, y + 0.5, Math.max(1, x1 - x0 - 1), RH - 2); }
        // v1701: the blocks as the settings hold them (at once, before the film is drawn anew), the one being dragged, the chosen one
        const mine = this.setOf(), SET = mine ? (this.draft ? tlWith(mine, this.draft.track, this.draft.blocks) : mine) : (tl && tl.set), CL = mine ? Math.max(this.clipN || t, 1) : (tl && tl.clip);
        if (SET && CL > 0) {                                   // v1700: the blocks set on the timeline, and where the clip ends
            g.lineWidth = Math.max(1, dpr); g.font = Math.round(8 * dpr) + "px system-ui,sans-serif";
            const tl = { set: SET, clip: CL }, sel = this.sel;
            TRACKS.forEach((name, i) => {
                const y = R0 + (i + 1) * RH;
                if (sel && sel.track === name) { g.fillStyle = "rgba(140,200,255,0.07)"; g.fillRect(0, y, wpx, RH - 1); }
                if (tl.set[name] && !tl.set[name].length) { g.fillStyle = "rgba(11,16,23,0.55)"; g.fillRect(0, y, wpx, RH - 1); g.fillStyle = "#7f93ab"; g.fillText("silent", 4 * dpr, y + RH / 2); }
                for (const [j, [a, b, st]] of (tl.set[name] || []).entries()) {
                    const x0 = X(a * tl.clip), x1 = Math.max(x0 + 3, X(b * tl.clip)), on = sel && sel.track === name && sel.i === j && !this.draft;
                    g.fillStyle = on ? "rgba(240,160,48,0.30)" : "rgba(240,160,48,0.10)"; g.fillRect(x0, y, x1 - x0, RH - 1);
                    g.strokeStyle = "#f0a030"; g.strokeRect(x0 + 0.5, y + 0.5, x1 - x0 - 1, RH - 2);
                    if (st !== 1 && x1 - x0 > 26 * dpr) { g.fillStyle = "#f0c890"; g.fillText("x" + st, x1 - 22 * dpr, y + RH / 2); }
                }
            });
            if (tl.clip < t) { g.fillStyle = "rgba(11,16,23,0.6)"; g.fillRect(X(tl.clip), 0, wpx - X(tl.clip), hpx); g.fillStyle = "#7f93ab"; g.fillRect(X(tl.clip), 0, 1, hpx); }
        }
        for (const c of this.cuts || []) if (c > 0 && c < t) { g.fillStyle = "#e8eefb"; g.fillRect(X(c), 0, Math.max(1, dpr), hpx); g.fillRect(X(c) - 2 * dpr, 0, 5 * dpr, 2 * dpr); }   // scene cuts
        g.fillStyle = "#f0a030"; g.fillRect(X(f + 0.5) - 1, 0, 2, hpx);
    }
    marksStrip(film, f) {
        const cv = this.strip, wpx = Math.max(1, Math.round(cv.clientWidth * (window.devicePixelRatio || 1))), hpx = Math.max(1, Math.round(cv.clientHeight * (window.devicePixelRatio || 1)));
        if (cv.width !== wpx || cv.height !== hpx) { cv.width = wpx; cv.height = hpx; }
        const g = cv.getContext("2d"), t = film.info.total, ev = film.events || {};
        g.fillStyle = "#12181f"; g.fillRect(0, 0, wpx, hpx);
        for (let k = 0; k < t; k++) {
            const n = ev[k], x0 = Math.floor(k * wpx / t), x1 = Math.max(x0 + 1, Math.floor((k + 1) * wpx / t));
            if (n === undefined) continue;                    // not drawn yet
            g.fillStyle = n > 0 ? "rgba(140,200,255," + Math.min(1, 0.25 + n / 8).toFixed(2) + ")" : "#1c2634";
            g.fillRect(x0, 0, x1 - x0, hpx);
        }
        if (this.view && this.p.timeline) { const [a, b] = tlView(this.view, t); g.strokeStyle = "#e8eefb"; g.lineWidth = 1; g.strokeRect(Math.floor(a * wpx / t) + 0.5, 0.5, Math.max(2, Math.floor((b - a) * wpx / t) - 1), hpx - 1); }      // v1707: the stretch the timeline shows
        g.fillStyle = "#f0a030"; g.fillRect(Math.floor((f + 0.5) * wpx / t) - 1, 0, 2, hpx);
    }
    say() {
        const c = this.cur, r = this.req;
        if (!r || r.why) { this.status.textContent = ""; this.note.textContent = ""; return; }
        const fx = r.src.fx, film = r.src.film;
        const head = film ? "FX Film #" + film.id + ": seed " + fx.seed + ", damage " + fx.damage + ", gate " + fx.gate + (fx.loop ? ", loop " + fx.loop : "") + (fx.vary ? ", varied by seed " + fx.vary[0] : "")
            : "no FX Film on this Defect Bank: seed 0, damage 1, gate 1";
        let t = "";
        if (c && c.error) t = "not drawn: " + c.error;
        else if (c && c.info) {
            const n = Math.min(c.have.size * BLOCK, c.info.total), m = c.info.marks || {};
            t = (n < c.info.total ? n + " of " + c.info.total + " pictures drawn \u00b7 " : "") + c.info.w + " \u00d7 " + c.info.h
                + " \u00b7 " + (m.made | 0) + " made + " + (m.picked | 0) + " picked marks" + (c.info.cadence ? " \u00b7 " + c.info.cadence + " pictures in 24 frames" : "")
                + (c.info.back !== r.body.back ? " \u00b7 no picture yet (run once with image wired): the sample clip" : "");
        } else t = "drawing ... (a new seed's marks are made once, that takes some seconds)";
        this.status.textContent = t + " \u00b7 " + (this.clipSays || "") + " \u00b7 " + head;
        this.status.title = this.status.textContent;
        const v = r.body.view;
        this.note.textContent = (this.old ? "drawing the new film ... (the one before is shown)  " : "") + (v ? "looked at: " + (v.marks.length ? v.marks.length + " of 12 mark rows" : "no marks") + ", " + (v.parts.length ? v.parts.map((x) => PART_LABEL[x]).join(", ") : "no leaks / slips / window") + " -- the film itself is unchanged" : "");
    }
    own(film, k, on) {                                       // v1686: a tick on flicker / weave: FX Film's widget
        const w = W(film, k), last = this.p.last;
        if (!w) return null;
        if (!on) { if (Number(w.value) > 0) last["own:" + k] = Number(w.value); w.value = 0; }
        else w.value = Number(last["own:" + k]) || OWN[k];
        try { w.callback?.(w.value, app.canvas, film); } catch (e) { /* the value stands */ }
        film.graph?.setDirtyCanvas?.(true, true); film.graph?.change?.();
        this.sideKey = ""; this.watch(true);
        return true;
    }
    // ---- the rows
    /** v1694: the saved profiles' names (Defect Bank, measure clip -> profile), asked once */
    clips() {
        if (this.clipNames !== undefined) return this.clipNames || [];
        this.clipNames = null;
        api.fetchApi("/pls/film/match").then((r) => r.json()).then((j) => { this.clipNames = (j && j.names) || []; if (this.clipNames.length) { this.sideKey = ""; this.watch(true); } }).catch(() => { this.clipNames = []; });
        return [];
    }
    /** v1694: a measured clip sets the film -- how often and how strong, the timing, the fine dust, the way scratches
     *  run, damage; and the scratch size of the Defect Generator that is wired in */
    async measuredFilm(name) {
        if (!name || this.matching) return;
        this.matching = name;
        this.matchNote = "measuring \u201c" + name + "\u201d against the composed film \u2026 about three minutes the first time";
        this.sideKey = ""; this.watch(true);
        try {
            let m = null;
            for (let i = 0; i < 400; i++) {                    // v1695: the search runs on the server; asked again every few seconds
                const r = await api.fetchApi("/pls/film/match", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) });
                m = await r.json();
                if (!m.ok) throw new Error(m.error || "HTTP " + r.status);
                if (!m.busy) break;
                const note = busyNote(name, m.say);
                if (note !== this.matchNote) { this.matchNote = note; this.sideKey = ""; this.watch(true); }
                await new Promise((res) => setTimeout(res, 4000));
            }
            if (!m || m.busy) throw new Error("the search did not come to an end -- see the console");
            const dw = W(this.node, "damage"), gen = inputNode(this.node, "generator"), sw = gen && W(gen, "shape");
            if (dw) dw.value = m.damage;
            let sized = "";
            if (sw) { const t = shapeWith(sw.value, m); if (t !== null) { sw.value = t; gen.setDirtyCanvas?.(true, true); sized = " \u00b7 generator: scratch size " + m.shape.scratch.size; } }
            this.matchNote = "\u201c" + name + "\u201d \u2014 " + measuredLine(m) + sized + fxLine(m);
            this.matching = "";
            this.film((F) => { applyMeasured(F, m); });
        } catch (e) {
            this.matching = "";
            this.matchNote = "measured film: " + (e && e.message ? e.message : e);
            this.sideKey = ""; this.watch(true);
        }
    }
    // ---- v1701: setting blocks on the timeline
    /** blocks can be set where this node puts the film together (its settings carry them) */
    canSet() { const src = this.req && this.req.src; return !!(src && !src.legacy && W(this.node, "film")); }
    /** the timeline as the composer's settings hold it */
    setOf() { const w = W(this.node, "film"); return this.canSet() && w ? timelineSet(parseFilm(w.value).timeline) : null; }
    blocksOf(track) { const s = this.setOf(); return (s && s[track]) || []; }
    /** a track's blocks written into the settings (null: the track runs free); pick: the block to stay chosen */
    setBlocks(track, blocks, pick) {
        this.film((F) => { const t = tlWith(timelineSet(F.timeline), track, blocks); if (Object.keys(t).length) F.timeline = t; else delete F.timeline; });
        const now = this.blocksOf(track);
        this.sel = { track, i: pick ? now.findIndex((b) => b[0] === pick[0] && b[1] === pick[1]) : -1 };
        this.node.graph?.change?.();
        this.tlBar(); this.paint();
    }
    // ---- v1709: marks set by hand
    /** the tracks set by hand, as the composer's settings hold them */
    handSet() { const w = W(this.node, "film"); return this.canSet() && w ? marksSet(parseFilm(w.value).marks) : null; }
    handOf(track) { const h = this.handSet(); return !!(h && h[track]); }
    /** a track's marks to show: right after an edit the new ones, until the timeline of the new film is read */
    marksOn(track, film = this.shown()) {
        const tl = film && film.tl, h = this.held;
        if (h && h.track === track && (!tl || tl === h.tl || !tl.marks)) return h.marks;
        return (tl && tl.marks && tl.marks[track]) || null;
    }
    pickIds(track) { return this.pick && this.pick.track === track ? this.pick.ids.split(",").map(Number) : []; }
    /** one step on a track (move, drop, gain, length, add): done by the library (the same the console calls), its new list goes into the settings */
    async editMarks(track, op, more) {
        const c = this.cur;
        if (!c || !c.body || this.editing || !this.canSet()) { this.moved = null; this.paint(); return; }
        this.editing = true; this.editSays = "";
        try {
            const r = await api.fetchApi("/pls/film/timeline/edit", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(Object.assign(tlBody(c.body), { clip: Math.max(this.clipN || this.total(), 1), track, op }, more)) });
            const j = await r.json();
            if (!j.ok) throw new Error(j.error || "HTTP " + r.status);
            const film = this.shown();
            this.held = { track, marks: j.view, tl: film && film.tl };
            this.pick = j.ids.length ? { track, ids: j.ids.join(",") } : null;
            this.sel = { track, i: -1 };
            this.film((F) => {
                F.marks = Object.assign(marksSet(F.marks), { [track]: j.marks });
                const t = timelineSet(F.timeline); delete t[track];      // its blocks are in the marks now, as they showed
                if (Object.keys(t).length) F.timeline = t; else delete F.timeline;
            });
            this.node.graph?.change?.();
        } catch (e) { this.editSays = "not done: " + (e && e.message ? e.message : e); }
        this.editing = false; this.moved = null;
        this.tlBar(); this.paint();
    }
    /** a track set by hand given back to the film's settings */
    freeTrack(track) {
        this.film((F) => { const m = marksSet(F.marks); delete m[track]; if (Object.keys(m).length) F.marks = m; else delete F.marks; });
        this.held = null; this.pick = null; this.editSays = ""; this.node.graph?.change?.(); this.tlBar(); this.paint();
    }
    /** the row under the tracks: the chosen block's numbers and what can be done with its track */
    tlBar() {
        const bar = this.tlEdit, out = [];
        if (!bar) return;
        (this.tlNames || []).forEach((d, i) => d.classList.toggle("on", !!this.sel && this.sel.track === TRACKS[i]));
        // v1707: the zoom, and what the chosen mark or group of marks is
        const t = this.total(), [va, vb] = this.viewOf(), mid = Math.min(Math.max(this.frame + 0.5, va), vb), zoom = (k) => { this.view = k ? tlZoom(this.view, t, mid, k) : null; this.tlBar(); this.paint(); };
        const zb = el("span", "pre"); zb.style.borderLeft = "0"; zb.style.paddingLeft = "0";
        zb.append(button("\u2212", "zoom out", () => zoom(0.5)), button("+", "zoom in on the time, about the picture shown (or turn the wheel over the timeline): marks that lie close part into single ones", () => zoom(2)),
            button("fit", "the whole film again", () => zoom(0)), el("span", "", this.view ? (t / (vb - va)).toFixed(1) + "\u00d7 \u00b7 " + (va / TL.fps).toFixed(2) + " to " + (vb / TL.fps).toFixed(2) + " s" : "whole film"));
        const head = [zb], film = this.shown(), ms = this.pick && film && film.tl ? this.marksOn(this.pick.track, film) : null;
        if (ms) { const ids = this.pick.ids.split(",").map(Number), mine = ms.filter((m) => ids.includes(m[0]));
            if (mine.length) { const gs = tlGroups(mine, 1e9, 1e12); head.push(el("b", "", "chosen"), el("span", "", tlGroupSay(this.pick.track, gs[0], tlBoth(film.tl)))); } }
        if (!this.canSet()) { bar.replaceChildren(...head, el("span", "", this.req && this.req.src && this.req.src.legacy ? "Blocks are set where a Film Composer puts the film together (wire a Defect Generator, or pick the film's settings here) -- this film is the Defect Bank's own recipe." : "")); return; }
        const set = this.setOf() || {}, sel = this.sel && TRACKS.includes(this.sel.track) ? this.sel : null, clip = Math.max(this.clipN || this.total(), 1), fps = TL.fps;
        out.push(...head);
        if (!sel && !this.pick) out.push(el("span", "", "Click a name: choose that track \u00b7 click a bar: what mark it is \u00b7 drag a bar: move it \u00b7 drag on a track: set a block (a window \u2013 the track then shows inside its blocks only)."));
        else if (!sel) { /* a mark of a film whose tracks cannot be set */ }
        else {
            const bl = set[sel.track], b = bl && sel.i >= 0 ? bl[sel.i] : null, name = TRACK_LABEL[sel.track] || sel.track;
            // v1709: what can be done with the chosen marks, and a new one at the picture shown
            const hand = (this.handSet() || {})[sel.track], ids = this.pickIds(sel.track), field = (title, value, min, max, step, fn) => { const n = el("input"); n.type = "number"; n.min = String(min); n.max = String(max); n.step = String(step); n.value = String(value); n.title = title;
                n.addEventListener("change", () => { const v = Number(n.value); if (n.value !== "" && Number.isFinite(v)) fn(Math.min(Math.max(v, min), max)); else this.tlBar(); }); return n; };
            const keep = hand ? "" : " \u2013 the track is then set by hand: it stays as it is now, whatever the seed is";
            if (ids.length && ms) {
                const mine = ms.filter((m) => ids.includes(m[0])), a = Math.min(...mine.map((m) => m[1])), long = Math.max(...mine.map((m) => m[2])), g = hand && ids[0] >= MARK_ID && hand[ids[0] - MARK_ID] ? Number(hand[ids[0] - MARK_ID].g) || 1 : 1;
                out.push(el("span", "", "frame"), field("the frame " + (ids.length > 1 ? "the first of them begins" : "it begins") + " on: type another to move " + (ids.length > 1 ? "them" : "it") + keep, a + 1, 1, clip, 1, (v) => this.editMarks(sel.track, "move", { ids, by: Math.round(v) - 1 - a })));
                if (ids.length === 1) out.push(el("span", "", "for"), field("how many frames it stands" + keep, long, 1, clip, 1, (v) => this.editMarks(sel.track, "length", { ids, value: Math.round(v) })), el("span", "", "frames"));
                out.push(el("span", "", "\u00b7 strength \u00d7"), field("how strong " + (ids.length > 1 ? "they are" : "it is") + ": 1 = as the film has " + (ids.length > 1 ? "them" : "it") + ", up to 4" + keep, g, MARK_GAIN[0], MARK_GAIN[1], 0.05, (v) => this.editMarks(sel.track, "gain", { ids, value: v })),
                    button(ids.length > 1 ? "remove " + ids.length : "remove", "take " + (ids.length > 1 ? "these marks" : "this mark") + " out of the film" + keep, () => this.editMarks(sel.track, "drop", { ids })));
            }
            out.push(button("add here", "a new mark on \u201c" + name + "\u201d at the picture shown (frame " + (this.frame + 1) + ") \u2013 its look is drawn from what the film has of this kind" + keep, () => this.editMarks(sel.track, "add", { at: this.frame })));
            if (this.editSays) out.push(el("span", "", this.editSays));
            if (hand) out.push(el("b", "", name), el("span", "", "set by hand (" + hand.length + ")"));
            else out.push(el("b", "", name), el("span", "", bl === undefined ? "no blocks: runs as the film's settings say" : bl.length ? bl.length + " block" + (bl.length > 1 ? "s" : "") + ": plays inside only" : "silent"));
            if (b) {
                const num = (title, value, min, max, step, fn) => { const n = el("input"); n.type = "number"; n.min = String(min); n.max = String(max); n.step = String(step); n.value = String(value); n.title = title;
                    n.addEventListener("change", () => { const v = Number(n.value); if (Number.isFinite(v)) fn(Math.min(Math.max(v, min), max)); else this.tlBar(); }); return n; };
                const secs = (x) => Math.round(x * clip / fps * 100) / 100, sh = (t) => Math.round(Math.min(Math.max(t * fps / clip, 0), 1) * 1e4) / 1e4, [lo, hi] = tlRoom(bl, sel.i), one = 1 / clip;
                const put = (nb) => { const c = bl.map((x) => x.slice()); c[sel.i] = nb; this.setBlocks(sel.track, c, nb); };
                out.push(el("span", "", "from"), num("where the block begins, in seconds of the clip", secs(b[0]), 0, secs(1), 0.01, (v) => put([Math.min(Math.max(sh(v), lo), b[1] - one), b[1], b[2]])), el("span", "", "s to"),
                    num("where the block ends, in seconds of the clip", secs(b[1]), 0, secs(1), 0.01, (v) => put([b[0], Math.max(Math.min(sh(v), hi), b[0] + one), b[2]])), el("span", "", "s \u00b7 strength"),
                    num("how strong this block is: 1 = the kind's own numbers, 2 = twice as often and stronger, up to 4; 0 = nothing in this block", b[2], 0, 4, 0.05, (v) => put([b[0], b[1], Math.round(v * 1000) / 1000])),
                    button("delete block", "take this block away", () => { const c = bl.filter((x, j) => j !== sel.i); this.setBlocks(sel.track, c.length ? c : null, null); }));
            }
            out.push(el("span", "sp"));
            if (hand) out.push(button("follow the recipe", "give \u201c" + name + "\u201d back to the film's settings: what was set by hand on it goes, it runs with the seed again", () => this.freeTrack(sel.track)));
            else if (bl === undefined || bl.length) out.push(button("silence track", "nothing of \u201c" + name + "\u201d plays in this film (its blocks go)", () => this.setBlocks(sel.track, [], null)));
            if (!hand && bl !== undefined) out.push(button("run free", "take the blocks of \u201c" + name + "\u201d away: it runs as the film's settings say, all through the clip", () => this.setBlocks(sel.track, null, null)));
        }
        if (!sel) out.push(el("span", "sp"));
        if (Object.keys(set).length || Object.keys(this.handSet() || {}).length) { out.push(button("clear all", "take every block, every silenced track and every mark set by hand away: the whole film runs as its settings say", () => { this.film((F) => { delete F.timeline; delete F.marks; }); this.sel = null; this.pick = null; this.held = null; this.node.graph?.change?.(); this.tlBar(); this.paint(); })); }
        out.push(this.presetBox());
        bar.replaceChildren(...out);
    }
    /** v1704: the saved presets' names, asked once and again after a save or a delete */
    presetNames(again) {
        if (this.preNames !== undefined && !again) return this.preNames || [];
        if (this.preNames === undefined) this.preNames = null;
        api.fetchApi("/pls/film/timeline/preset", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ op: "list" }) })
            .then((r) => r.json()).then((j) => { this.preNames = (j && j.saved) || []; this.tlBar(); }).catch(() => { this.preNames = []; });
        return this.preNames || [];
    }
    async presetDo(body) {
        const r = await api.fetchApi("/pls/film/timeline/preset", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        const j = await r.json();
        if (!j.ok) throw new Error(j.error || "HTTP " + r.status);
        return j;
    }
    /** v1704: presets -- the timing recipes (the recipe itself, no blocks) and the saved ones (a timing and blocks) */
    presetBox() {
        const box = el("span", "pre"), F = parseFilm((W(this.node, "film") || {}).value), look = String(F.look || ""), now = look ? "" : presetOf({ time: F.time, timeline: this.setOf(), marks: this.handSet() });     // v1706: under a look the timing is the look's, not the settings' own
        const saved = this.presetNames(), say = (t) => { this.preSays = t; this.tlBar(); };
        const opts = [["", look ? "preset: the look sets the timing" : (now ? "preset" : "preset: your own")]].concat(PRESETS_BUILT.map((n) => ["built:" + n, n + " (timing recipe)"]), saved.map((n) => ["saved:" + n, n]));
        const pick = select(opts, look ? "the look \u201c" + look + "\u201d sets the timing -- choose custom under Film settings to use presets"
            : "a preset sets the timing recipe and the blocks. A timing recipe is the recipe itself and takes the blocks and the marks set by hand away -- the film is the recipe's, frame for frame (to keep your blocks and change the timing only, use \u201ctime\u201d under Film settings). A saved preset brings its timing and its blocks.",
            this.preLast && saved.includes(this.preLast) && !now ? "saved:" + this.preLast : (now ? "built:" + now : ""), async (v) => {
                if (!v) return;
                try {
                    const p = await this.presetDo({ op: "load", name: v.slice(v.indexOf(":") + 1) });
                    this.preLast = p.built ? "" : p.name; this.preSays = ""; this.sel = null; this.pick = null; this.held = null;
                    this.film((G) => { presetInto(G, p); });
                    this.node.graph?.change?.(); this.tlBar(); this.paint();
                } catch (e) { say("not loaded: " + (e && e.message ? e.message : e)); }
            });
        pick.disabled = !!look;
        const name = el("input"); name.type = "text"; name.placeholder = "name"; name.value = this.preLast || ""; name.title = "the name a preset of your own is saved under (the timing recipe chosen and the blocks as they stand)";
        name.addEventListener("input", () => { this.preName = name.value; });
        if (this.preName !== undefined) name.value = this.preName;
        box.append(pick, name,
            button("save", "keep the timing recipe chosen and the blocks as they stand under this name -- for every workflow (ComfyUI/user/polyhedron/timeline_presets)", async () => {
                try { const j = await this.presetDo({ op: "save", name: name.value, time: F.time === undefined ? PRESETS_BUILT[0] : F.time, timeline: this.setOf() || {}, marks: this.handSet() || {} }); this.preLast = j.name; this.preName = undefined; this.preSays = "saved: " + j.name; this.presetNames(true); }
                catch (e) { say("not saved: " + (e && e.message ? e.message : e)); }
            }),
            button("delete", "take the saved preset of this name away (the film and its blocks stay as they are)", async () => {
                try { const j = await this.presetDo({ op: "delete", name: name.value }); this.preSays = j.gone ? "deleted: " + name.value : "no saved preset of that name"; if (j.gone) { this.preLast = ""; this.preName = undefined; } this.presetNames(true); }
                catch (e) { say("not deleted: " + (e && e.message ? e.message : e)); }
            }));
        if (this.preSays) box.append(el("span", "", this.preSays));
        return box;
    }
    /** v1691: the composer's own settings (widget film) changed by fn */
    film(fn) {
        const w = W(this.node, "film");
        if (!w) return;
        const f = parseFilm(w.value);
        fn(f);
        w.value = filmText(f);
        this.node.setDirtyCanvas?.(true, true);
        this.sideKey = ""; this.watch(true);
    }
    write(res) {
        if (!res) return;
        const src = this.req && this.req.src;
        if (src && !src.legacy) {                             // v1691: ticks are the composer's
            const fr = res.fresh || {};
            return this.film((f) => {
                for (const k in FRESH) { if (fr[k] !== undefined) f[k] = fr[k]; else delete f[k]; }
                if (fr.off && fr.off.length) f.off = fr.off; else delete f.off;
                if (fr.play === "made" || fr.play === "picked") f.play = fr.play; else delete f.play;
            });
        }
        const bank = src && src.bank;
        if (!bank) return;
        if (bank._dfb && typeof bank._dfb.setPicks === "function") bank._dfb.setPicks(res.picks, undefined, res.fresh);
        this.sideKey = ""; this.watch(true);
    }
    rows(src) {
        if (!src) { if (this.sideKey !== "none") { this.sideKey = "none"; this.side.replaceChildren(); } return; }
        const s = stateOf(src.text), p = this.p, NEW = !src.legacy;
        const fw = W(this.node, "film"), ww = W(this.node, "wear"), wear = String(ww ? ww.value : "worn print");
        if (NEW && fw && !String(fw.value || "").trim()) {     // v1691: a generator was wired to a composer of before: the Defect Bank's settings move here, once
            const fr = src.bank ? parseFresh(String((W(src.bank, "picks") || {}).value || "")) : null, f = {};
            if (fr) {
                for (const k in FRESH) if (fr[k] !== undefined) f[k] = fr[k];
                if (fr.off) f.off = fr.off;
                if (fr.look) f.look = fr.look; else if (fr.kinds) f.kinds = freshKinds(fr.level, fr.kinds);
                if (ww && WEAR.includes(fr.level)) ww.value = fr.level;
            }
            fw.value = filmText(f);
            return;
        }
        const mine = parseFilm(fw ? fw.value : "");
        const key = NEW + "|" + src.text + "|" + src.fx.flicker + "|" + src.fx.weave + "|" + src.fx.custom + "|" + (src.film ? src.film.id : "") + "|" + p.hide.join() + "|" + (p.open || []).join();
        if (key === this.sideKey) return;
        this.sideKey = key;
        const out = [];
        const row = (cls, name, small, tickOn, tickFn, tickTip, eyeKey, eyeTip) => {
            const r = el("div", "ph-fmo-row " + cls);
            if (tickFn === null) r.append(el("span", "gap"));
            else {
                const c = el("input");
                c.type = "checkbox"; c.checked = !!tickOn; c.disabled = tickFn === false; c.title = tickTip;
                for (const ev of ["pointerdown", "click"]) c.addEventListener(ev, (e) => e.stopPropagation());
                if (tickFn) c.addEventListener("change", () => { const res = tickFn(c.checked); if (!res) { c.checked = !c.checked; return; } if (res !== true) this.write(res); });
                r.append(c);
            }
            const n = el("span", "name", name);
            if (small) n.append(" ", el("small", "", small));
            n.title = name + (small ? " " + small : "");
            r.append(n);
            if (eyeKey) {
                const on = seen(p.hide, eyeKey);
                r.append(button("\uD83D\uDC41", eyeTip + (on ? " -- shown; click to leave it out of the view" : " -- left out of the view; click to show it") + " (a view only, the film is unchanged)",
                    () => this.set({ hide: eye(this.p.hide, eyeKey) }), "eye" + (on ? "" : " off")),
                    button("only", "look at this alone", () => this.set({ hide: onlyOf(eyeKey) }), "only"));
            }
            out.push(r);
        };
        const T = (what) => (on) => { const last = this.p.last; if (!on && what.startsWith("part:")) { const k = PART_KEY[what.slice(5)]; if (s.fr && s.fr[k] !== undefined && s.fr[k] !== "none") last[k] = s.fr[k]; }
            return tick(src.text, what, on, last, Math.floor(Math.random() * 2147483647)); };
        const head = el("div", "ph-fmo-row cols");
        head.append(el("span", "", "\u2713 in the film"), el("span", "name"), el("span", "", "look at"), button("all", "look at everything again", () => this.set({ hide: [] }), "only"));
        out.push(head);
        const held = s.look ? "the look \u201c" + s.look + "\u201d sets this -- choose custom " + (NEW ? "under Film settings" : "in the Defect Bank") + " to change it" : "";
        row("head", NEW ? "Defect Generator" : "Generator", NEW ? (src.gen ? ((genSpec(src.gen).made ? genSpec(src.gen).made.length + " picked by hand" : (genSpec(src.gen).random ? "random seed " : "seed ") + s.seed)) : "not wired") : s.hasGen ? s.level + " \u00b7 seed " + s.seed : "not in the recipe", s.gen, NEW && !src.gen ? false : T("gen"),
            s.hasGen ? "the marks the generator makes play" + (s.hasPicks ? "" : " (nothing is picked, so it cannot be switched off)") : "add a film made fresh (worn print, a new seed) to the picked defects", s.hasGen ? "made" : null, "the generator's marks");
        if (s.hasGen) for (const k of KINDS)
        {
            const sh = s.shape[k] || {}, nv = VARIETIES[k].length, open = (p.open || []).includes(k);
            const kk = NEW ? freshKinds(s.look && LOOKS[s.look] ? LOOKS[s.look].level : wear, s.look && LOOKS[s.look] ? LOOKS[s.look].kinds : mine.kinds)[k] : null;
            row("sub", k, NEW ? kk.often + " \u00d7 " + kk.strong : (sh.size ? "\u00d7" + sh.size + " " : "") + (sh.no ? (nv - sh.no.length) + " of " + nv : ""), s.gen && !s.off.has(k), !s.gen || s.look ? false : T("kind:" + k), held || (s.gen ? "the generator makes " + k + " -- unticked it leaves the kind out (its numbers stay)" : "the generator is switched off"), "made:" + k, "the generator's " + k);
            const r = out[out.length - 1];
            r.insertBefore(button(open ? "\u25BE" : "\u25B8", NEW ? "how often and how strong " + k + " comes (the generator's marks and the picked ones alike)" : "the shape of " + k + ": its size and which varieties the generator makes", () => { const o = new Set(this.p.open || []); if (open) o.delete(k); else o.add(k); this.set({ open: [...o] }); }, "only"), r.querySelector("button.eye"));
            if (open && NEW) {                                // v1691: the numbers of a kind -- how often, how strong, how long
                const box = el("div", "ph-fmo-shape");
                for (const f of Object.keys(kk)) {
                    const line = el("div", "ph-fmo-row"), num = el("input");
                    num.type = "number"; num.min = LIMITS[f][0]; num.max = LIMITS[f][1]; num.step = f === "often" ? 0.5 : 0.05; num.value = String(kk[f]); num.disabled = !!s.look;
                    num.title = held || { often: "how often " + k + " comes: so many in 240 frames (10 s at 24 a second) at damage 1", strong: "how strong: 1 = as the marks were made or found", stay: "how long a running line stands: 1 = as measured" }[f];
                    for (const ev of ["pointerdown", "click", "keydown", "wheel"]) num.addEventListener(ev, (e) => e.stopPropagation(), ev === "wheel" ? { passive: true } : undefined);
                    num.addEventListener("change", () => this.film((F) => { F.kinds = F.kinds || {}; F.kinds[k] = Object.assign({}, F.kinds[k], { [f]: Number(num.value) }); }));
                    line.append(el("span", "name", { often: "how often", strong: "how strong", stay: "stays \u00d7" }[f]), num);
                    box.append(line);
                }
                out.push(box);
                continue;
            }
            if (open) {
                const box = el("div", "ph-fmo-shape"), line = el("div", "ph-fmo-row"), num = el("input");
                num.type = "number"; num.min = SIZE[0]; num.max = SIZE[1]; num.step = 0.05; num.value = String(sh.size || 1); num.disabled = !!s.look;
                num.title = held || (k === "line" ? "how wide the running lines are: 1 = as measured" : "how large the " + k + " marks are: 1 = as measured -- the generator's and the picked ones alike");
                for (const ev of ["pointerdown", "click", "keydown", "wheel"]) num.addEventListener(ev, (e) => e.stopPropagation(), ev === "wheel" ? { passive: true } : undefined);
                num.addEventListener("change", () => { const res = shapeSet(src.text, k, "size", num.value); if (res) this.write(res); });
                line.append(el("span", "name", k === "line" ? "width \u00d7" : "size \u00d7"), num);
                box.append(line);
                for (const name of VARIETIES[k]) {
                    const l = el("label", "ph-fmo-row"), c = el("input");
                    c.type = "checkbox"; c.checked = !(sh.no || []).includes(name); c.disabled = !!s.look || !s.gen;
                    c.title = held || "the generator makes this variety -- unticked the others take its place, in their measured proportions";
                    for (const ev of ["pointerdown", "click"]) c.addEventListener(ev, (e) => e.stopPropagation());
                    c.addEventListener("change", () => { const res = shapeSet(src.text, k, "var:" + name, c.checked); if (!res) { c.checked = !c.checked; return; } this.write(res); });
                    l.append(c, el("span", "name", name));
                    box.append(l);
                }
                out.push(box);
            }
        }
        row("head", "Defect Bank", s.hasPicks ? s.picks.length + " picked" : "nothing picked", s.bank, s.hasPicks ? T("bank") : false,
            s.hasPicks ? "the picked defects of the library play" + (s.hasGen ? "" : " (they are all there is, so they cannot be switched off)") : "double-click defects in the Defect Bank's browser", s.hasPicks ? "picked" : null, "the picked defects");
        if (s.hasPicks) for (const k of KINDS) if (s.picked[k])
            row("sub", k, "\u00d7 " + s.picked[k], false, null, "", "picked:" + k, "the picked " + k);
        if (s.hasGen) {
            row("head", "Film", "", false, null, "", null, "");
            for (const part of PARTS)
                row("sub", PART_LABEL[part], "", s.parts[part], s.look ? false : T("part:" + part), held || { leak: "light leaks come (off: \u201cnone\u201d in the recipe; on again: as it was, or auto)", slip: "the picture slips in the window", screen: "shown on a wall and filmed off it (veil, the shutter's beat, the wall's glow)", window: "the film's frame window (FX Film's gate scales it)" }[part], "part:" + part, PART_LABEL[part]);
        }
        if (NEW) {                                            // v1691: the constellation -- every switch of the film
            row("head", "Film settings", "", false, null, "", null, "");
            const sel = (label, tip, options, value, fn, dis) => {
                if (!options.some((o) => o[0] === value)) options = options.concat([[value, value]]);
                const r = el("div", "ph-fmo-row sub"), n = el("span", "name", label), q = select(options, tip, value, fn);
                n.style.flex = "0 0 74px"; q.style.flex = "1 1 auto"; q.style.minWidth = "0"; q.disabled = !!dis; n.title = tip;
                r.append(n, q); out.push(r);
            };
            sel("look", "a named look sets the wear level, the numbers and every switch below at once; custom frees them", [["", "custom"]].concat(Object.keys(LOOKS).map((n) => [n, n])), s.look || "",
                (v) => this.film((F) => { if (v) F.look = v; else delete F.look; }));
            for (const [k, label, tip] of FRESH_UI)
                sel(label, held || tip, FRESH[k].map((c) => [String(c), freshLabel(k, c)]), String(s.fr && s.fr[k] !== undefined ? s.fr[k] : FRESH[k][0]),
                    (v) => this.film((F) => { const c = FRESH[k].find((x) => String(x) === v); if (c === undefined || c === FRESH[k][0]) delete F[k]; else F[k] = c; }), s.look);
            const clips = this.clips();
            if (clips.length || this.matchNote) {
                sel("measured", "a clip you measured (Defect Bank: measure clip -> profile, or measure film with a picture -> profile) or an original that comes with the pack sets the film: how often and how strong lines, scratches and specks come, the timing, the fine dust, the way scratches run, damage, and the wired Defect Generator's scratch size. The composed film is measured against the clip; the line below says how close it came. The window, light leaks and slips stay yours.",
                    [["", this.matching ? "measuring \u2026" : "choose a measured clip"]].concat(clips.map((n) => [n, n])), "", (v) => this.measuredFilm(v), !!this.matching);
                if (this.matchNote) { const r = el("div", "ph-fmo-row sub"), n = el("span", "name", this.matchNote); n.style.whiteSpace = "normal"; n.style.flex = "1 1 auto"; n.title = this.matchNote; r.append(n); out.push(r); }
            }
            if (mine.kinds && !s.look) out.push(button("the wear level's numbers", "drop the numbers of your own: how often and how strong each kind comes is the wear level's again", () => this.film((F) => { delete F.kinds; }), "only"));
        }
        if (src.film) {                                       // v1686
            row("head", "FX Film", "#" + src.film.id, false, null, "", null, "");
            for (const k in OWN)
                row("sub", k, src.fx[k] ? String(Math.round(src.fx[k] * 1000) / 1000) : "", src.fx[k] > 0, src.fx.custom ? (on) => this.own(src.film, k, on) : false,
                    src.fx.custom ? "FX Film's own " + k + (k === "flicker" ? " (the brightness changes from picture to picture)" : " (the picture trembles in the window)") + " -- the tick sets it to 0 in FX Film, or back to what it was" : "a preset in FX Film sets this -- choose custom there to change it",
                    "own:" + k, k);
        }
        const hint = el("div", "ph-fmo-hint", NEW ? "This node puts the film together: wear and damage (the fields on top) say how damaged it is, the rows here which kinds play, how often and how strong, and what else happens to the film. What the marks look like is the Defect Generator's and the Defect Bank's. Eyes and \u201conly\u201d choose what is looked at -- the film stays whole. vary_by_seed draws another constellation for every seed and leaves wear and damage alone. Seed, gate, size, blend, flicker and weave: FX Film." : "An older workflow: the film is still set in the Defect Bank. Wire a Defect Generator to generator and the settings move here. Ticks change the recipe in the Defect Bank (and the run). Eyes and \u201conly\u201d choose what is looked at -- the film stays whole. Numbers per kind, the wear level and the switches are set in the Defect Bank; seed, damage, gate, size, blend, flicker and weave in FX Film.");
        this.side.replaceChildren(...out, hint);
    }
    ran(item) {
        this.node._fmoRun = item && item.frames ? item : null;
        this.sync(); this.watch(true);
    }
    kill() { this.dead = true; clearInterval(this.timer); cancelAnimationFrame(this.raf); this.ro?.disconnect(); this.dropBitmaps(); }
}

app.registerExtension({
    name: "polyhedron.film.monitor",
    setup() {
        window.addEventListener("pls-defect-recipe", () => {
            for (const n of app.graph?._nodes || []) if (n._fmo) { try { n._fmo.sideKey = ""; n._fmo.watch(); } catch (e) { /* view only */ } }
        });
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "ULSFilmMonitor") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            const node = this;
            const m = node._fmo = new Monitor(node);
            const pw = node.addDOMWidget("ph_film_monitor", "div", m.root, { serialize: false, hideOnZoom: false, getMinHeight: () => PANE_MIN });
            if (pw) pw.serialize = false;
            showWidget(W(node, "film"), false);              // v1691: the pane's own settings, kept in the workflow
            setTimeout(() => { const fw = W(node, "film"); if (!node._fmoLoaded && fw && !String(fw.value || "").trim()) fw.value = filmText({}); }, 0);   // a NEW node composes
            if (!node.size || node.size[0] < MIN_W || node.size[1] < MIN_H) node.setSize([Math.max(MIN_W, node.size ? node.size[0] : 0, 980), Math.max(MIN_H, node.size ? node.size[1] : 0, 660)]);
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            onConfigure?.apply(this, arguments);
            const m = this._fmo;
            this._fmoLoaded = true;
            if (m) setTimeout(() => { try { m.run(false); m.sideKey = ""; m.watch(true); } catch (e) { /* view only */ } }, 0);
        };
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            const it = message && message.pls_film_monitor && message.pls_film_monitor[0];
            if (it && this._fmo) this._fmo.ran(it);
        };
        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this._fmo) this._fmo.kill();
            onRemoved?.apply(this, arguments);
        };
    },
});

/**
 * ph_snapshot.js -- v1464, v1465 (the camera floats and parks like Align), v1466 (default place), v1467 (matched to Align), v1468 (run previews), v1469 (run previews by our own hand, panels as laid out)
 *
 * Polyhedron Snapshot: the whole workflow (after a run: with its previews) as
 * one picture in high resolution. Frank 02.12.: "eine Node wie unsere Align,
 * die oben sitzt und die den gelaufenen Workflow als Ganzes(!) in hoher
 * Aufloesung screenshotten kann" -- and: frame the workflow, zoom in, walk it
 * tile by tile from top left to bottom right, keep the tiles or sew them into
 * one picture, save tile by tile ("immer ans OOM denken").
 *
 * HOW: like Align, a frontend-only node. While it is in the graph and runs
 * (not muted / bypassed) a small camera bar floats on the canvas (drag it by
 * the hexagon); its park button -- or dropping it onto the tab row -- parks
 * it in the top bar (v1465, kept as a setting); the node has the same button
 * and "reset bar position" (v1467: and Align's on/off switch). A shot:
 *   1. frame = everything (groups + nodes), each group on its own (loose
 *      nodes together as one more picture), or the selection; padded.
 *   2. scale = the chosen zoom, lowered if the long side would pass max_side.
 *   3. tiles row by row, top left to bottom right: the frontend's own canvas
 *      is drawn at tile size with the tile's offset and scale, copied out at
 *      once and the view put back in the same tick -- nothing on screen moves.
 *      DOM widgets (text fields, the Suite's panels, previews) are not on the
 *      canvas: they are painted into the copy from their layout (text fields
 *      as text, a panel's canvas / image / video as a picture).
 *   4. each tile goes to the server at once (/pls/snapshot/tile) and lands on
 *      disk; nothing piles up here. "finish" sews them strip by strip into
 *      one PNG with the workflow in it (loads back into ComfyUI), or keeps
 *      the tiles (tools/snapshot_stitch.py sews them later).
 * Nodes 2.0 draws the nodes as DOM, not on the canvas: for the shot the
 * renderer is switched to the classic one and back (measured: 44 nodes and
 * their sizes the same before and after).
 * after_run: a shot after every successful run of the graph.
 *
 * Saved to output/<day>/SNAPSHOT/PH_<hhmmss>_<name>/.
 * v1553: with a Polyhedron Run node in the graph the shot of the last run goes
 * INTO that run's folder as 00_WORKFLOW.png, beside the run's 01_..., 02_...
 * (the server knows the folder by the run's prompt id).
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { boundsOf, containsRect } from "./ph_groups_core.js";
import { addSuiteBadge, patchFrontendDef } from "./ph_group_switch.js";
import { parkHost, tabRow, dropParks, barPlace, freeTop } from "./ph_align.js";

export const SNAP_TYPE = "PolyhedronSnapshot";
export const SNAP_TITLE = "⬡ Polyhedron Snapshot";
export const WHAT = ["whole workflow", "each group", "selection"];
export const SCALES = ["1", "1.5", "2", "3", "4"];
export const OUTPUTS = ["one picture", "tiles only", "picture + tiles"];
export const TILE = 4096;      // under every browser's canvas limit
export const PAD = 40;
const NODE_BODY = "#1a1a2a";
const NODE_HEAD = "#333";

// ------------------------------------------------------------- pure parts

// The frame around nodes and groups: [x, y, w, h] in graph units, padded.
// A node's rect includes its title bar. null when there is nothing.
export function frameOf(nodes, groups, titleH = 30, pad = PAD) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    const add = (x, y, w, h) => { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x + w); y1 = Math.max(y1, y + h); };
    for (const n of nodes || []) {
        const h = n.flags && n.flags.collapsed ? 0 : n.size[1];
        const w = n.flags && n.flags.collapsed ? Math.min(n.size[0], 200) : n.size[0];
        add(n.pos[0], n.pos[1] - titleH, w, h + titleH);
    }
    for (const g of groups || []) { const b = boundsOf(g); add(b[0], b[1], b[2], b[3]); }
    if (!(x1 > x0 && y1 > y0)) return null;
    return [x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad];
}

// The tile plan: the zoom actually used (never past maxSide on the long side),
// the picture size and the tiles, row by row, top left first.
export function planTiles(frame, scale, maxSide = 16384, tile = TILE) {
    const [, , fw, fh] = frame;
    let s = Math.max(0.1, Number(scale) || 1);
    const longest = Math.max(fw, fh) * s;
    if (maxSide > 0 && longest > maxSide) s = maxSide / Math.max(fw, fh);
    const width = Math.max(1, Math.ceil(fw * s)), height = Math.max(1, Math.ceil(fh * s));
    const cols = Math.ceil(width / tile), rows = Math.ceil(height / tile);
    const tiles = [];
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
        tiles.push({ r, c, x: c * tile, y: r * tile, w: Math.min(tile, width - c * tile), h: Math.min(tile, height - r * tile) });
    }
    return { scale: s, width, height, rows, cols, tile, tiles, lowered: s < (Number(scale) || 1) };
}

// Which pictures one shot makes: [{name, frame}]. "each group" = the outer
// groups in reading order (top to bottom, then left to right), then the nodes
// that lie in no group as one more picture ("loose nodes").
export function targetsOf(nodes, groups, what, selected, titleH = 30) {
    nodes = nodes || []; groups = groups || [];
    if (what === "selection") {
        const sel = selected || [];
        const sn = sel.filter((o) => o && o.pos && o.size && !o._bounding);
        const sg = sel.filter((o) => o && o._bounding);
        const f = frameOf(sn, sg, titleH);
        return f ? [{ name: "selection", frame: f }] : [];
    }
    if (what === "each group") {
        const bs = groups.map((g) => ({ g, b: boundsOf(g) }));
        const outer = bs.filter((o) => !bs.some((p) => p !== o && containsRect(p.b, o.b)));
        outer.sort((a, c) => (a.b[1] - c.b[1]) || (a.b[0] - c.b[0]));
        const out = outer.map((o, i) => ({ name: "group_" + String(i + 1).padStart(2, "0") + "_" + (o.g.title || ""), frame: frameOf([], [o.g], titleH) }));
        const loose = nodes.filter((n) => {
            const cx = n.pos[0] + n.size[0] / 2, cy = n.pos[1] - titleH + (n.size[1] + titleH) / 2;
            return !bs.some(({ b }) => cx >= b[0] && cx <= b[0] + b[2] && cy >= b[1] && cy <= b[1] + b[3]);
        });
        const lf = frameOf(loose, [], titleH);
        if (lf) out.push({ name: "loose_nodes", frame: lf });
        return out;
    }
    const f = frameOf(nodes, groups, titleH);
    return f ? [{ name: "workflow", frame: f }] : [];
}

// A DOM widget's box in graph units, or null when it is hidden / has no size.
export function domRect(node, w) {
    if (!w || !w.element || !node || (node.flags && node.flags.collapsed)) return null;
    const y = Number(w.y), h = Number(w.computedHeight);
    if (!(y > -1000) || !(h > 0)) return null;
    const m = 10;
    return [node.pos[0] + m, node.pos[1] + y, Math.max(0, node.size[0] - 2 * m), h];
}

// Fit a w x h picture into box [x, y, bw, bh], keeping its shape, centred.
export function fitRect(w, h, box) {
    const [x, y, bw, bh] = box;
    if (!(w > 0 && h > 0 && bw > 0 && bh > 0)) return null;
    const k = Math.min(bw / w, bh / h);
    return [x + (bw - w * k) / 2, y + (bh - h * k) / 2, w * k, h * k];
}

export function overlaps(a, b) {
    return a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];
}

export function snapWanted(nodes) {
    return (nodes || []).some((n) => n && n.type === SNAP_TYPE && n.mode !== 2 && n.mode !== 4 && barOn(n));
}

// v1467, as Align's node switch (properties.ph_bar, saved with the workflow, default on)
export function barOn(node) {
    return !(node && node.properties && node.properties.ph_bar === false);
}

// ------------------------------------------------------------- drawing

function mediaOf(el) {
    let best = null, area = 0;
    for (const m of el.querySelectorAll ? el.querySelectorAll("canvas,img,video") : []) {
        const w = m.videoWidth || m.naturalWidth || m.width || 0, h = m.videoHeight || m.naturalHeight || m.height || 0;
        if (w * h > area && (m.tagName !== "IMG" || m.complete)) { best = { m, w, h }; area = w * h; }
    }
    return best;
}

function textOf(el, w) {
    const ta = el.tagName === "TEXTAREA" ? el : (el.querySelector && el.querySelector("textarea"));
    if (ta) return String(ta.value != null ? ta.value : "");
    if (typeof w.value === "string" && el.tagName === "TEXTAREA") return w.value;
    return null;
}

function paintText(ctx, text, box) {
    const [x, y, bw, bh] = box;
    ctx.fillStyle = "#222226";
    ctx.fillRect(x, y, bw, bh);
    ctx.save();
    ctx.beginPath(); ctx.rect(x, y, bw, bh); ctx.clip();
    ctx.fillStyle = "#d6d6d6";
    ctx.font = "12px Arial, sans-serif";
    ctx.textBaseline = "top";
    const lh = 15;
    let yy = y + 4;
    for (const para of String(text).split("\n")) {
        let line = "";
        for (const word of para.split(" ")) {
            const t = line ? line + " " + word : word;
            if (ctx.measureText(t).width > bw - 8 && line) { ctx.fillText(line, x + 4, yy); yy += lh; line = word; }
            else line = t;
            if (yy > y + bh) break;
        }
        ctx.fillText(line, x + 4, yy); yy += lh;
        if (yy > y + bh) break;
    }
    ctx.restore();
}

// v1469: a panel that is laid out on screen (its element has a size) is painted as it looks: every canvas /
// image / video at its own place inside the panel, scaled from the element's box to the widget's box. A panel
// off screen has no layout -- then the largest picture is fitted (mediaOf). Returns true when it painted.
export function laidOutRects(elRect, mediaRects, box) {
    if (!(elRect && elRect.width > 0 && elRect.height > 0)) return [];
    const kx = box[2] / elRect.width, ky = box[3] / elRect.height;
    const out = [];
    for (const m of mediaRects || []) {
        if (!(m.width > 1 && m.height > 1)) { out.push(null); continue; }
        out.push([box[0] + (m.left - elRect.left) * kx, box[1] + (m.top - elRect.top) * ky, m.width * kx, m.height * ky]);
    }
    return out;
}

// v1659 (Blatt 64: "Snapshot-Node nimmt Knopfzeilen der Defect Bank nicht auf"): a laid-out panel is painted with
// its controls too -- backgrounds and borders of its boxes, buttons, selects (the chosen option), text fields, every
// visible text at its place, in the panel's own colours and fonts -- before its pictures go on top. Pure helpers
// below; colourOf reads "rgb(...)" / "rgba(...)" and the first stop of a gradient.
export function colourOf(bg, img) {
    const pick = (t) => { const m = /rgba?\(([^)]+)\)/.exec(String(t || "")); if (!m) return null; const v = m[1].split(/[ ,/]+/).filter(Boolean).map(Number);
        return (v.length > 3 ? v[3] : 1) > 0.02 ? "rgba(" + v[0] + "," + v[1] + "," + v[2] + "," + (v.length > 3 ? v[3] : 1) + ")" : null; };
    return pick(bg) || (String(img || "").indexOf("gradient") >= 0 ? pick(img) : null);
}
export function scaleRect(r, er, box) {
    const kx = box[2] / er.width, ky = box[3] / er.height;
    return [box[0] + (r.left - er.left) * kx, box[1] + (r.top - er.top) * ky, r.width * kx, r.height * ky];
}
const SKIP_TEXT = new Set(["SELECT", "OPTION", "TEXTAREA", "STYLE", "SCRIPT", "CANVAS", "VIDEO", "IMG"]);
// Pure: [left, top, right, bottom] cut to every rect of the list (a scrolled list shows only what lies in its box).
export function cutTo(r, clips) {
    let [l, t, rr, b] = r;
    for (const c of clips || []) { l = Math.max(l, c[0]); t = Math.max(t, c[1]); rr = Math.min(rr, c[2]); b = Math.min(b, c[3]); }
    return rr > l && b > t ? [l, t, rr, b] : null;
}
// the boxes of e's ancestors (up to the panel) that cut what they hold: overflow other than visible
function clipsOf(e, el, memo) {
    if (!e || e === el) return [];
    if (memo.has(e)) return memo.get(e);
    const up = clipsOf(e.parentElement, el, memo);
    const pe = e.parentElement;
    let out = up;
    if (pe && pe !== el) {
        const st = getComputedStyle(pe);
        if (st.overflowX !== "visible" || st.overflowY !== "visible") { const r = pe.getBoundingClientRect(); out = up.concat([[r.left, r.top, r.right, r.bottom]]); }
    }
    memo.set(e, out);
    return out;
}
function clipCtx(ctx, e, el, er, box, memo) {           // clip ctx to what e's scrolled ancestors show -> false: nothing shows
    const c = cutTo([er.left, er.top, er.right, er.bottom], clipsOf(e, el, memo));
    if (!c) return false;
    const b = scaleRect({ left: c[0], top: c[1], width: c[2] - c[0], height: c[3] - c[1] }, er, box);
    ctx.beginPath(); ctx.rect(b[0], b[1], b[2], b[3]); ctx.clip();
    return true;
}
function paintControls(ctx, el, er, box, memo, texts) {
    if (typeof getComputedStyle !== "function" || !el.querySelectorAll) return 0;
    const ky = box[3] / er.height;
    let n = 0;
    const visible = (st, r) => st.display !== "none" && st.visibility !== "hidden" && Number(st.opacity) > 0.05 && r.width > 0.5 && r.height > 0.5
        && r.right > er.left && r.left < er.right && r.bottom > er.top && r.top < er.bottom;
    const font = (st) => (st.fontWeight || "400") + " " + Math.max(4, parseFloat(st.fontSize || "11") * ky).toFixed(2) + "px " + (st.fontFamily || "Arial, sans-serif");
    const els = [el].concat(Array.from(el.querySelectorAll("*")).slice(0, 6000));
    for (const e of els) {                                          // boxes, in document order: parents under children
        const st = getComputedStyle(e), r = e.getBoundingClientRect();
        if (!visible(st, r) || e.tagName === "CANVAS" || e.tagName === "IMG" || e.tagName === "VIDEO") continue;
        ctx.save();
        if (!clipCtx(ctx, e, el, er, box, memo)) { ctx.restore(); continue; }
        try { n += boxOf(ctx, e, el, st, r, er, box, ky, font); } finally { ctx.restore(); }
    }
    return n;
}
function boxOf(ctx, e, el, st, r, er, box, ky, font) {
        let n = 0;
        const b = scaleRect(r, er, box);
        const fill = colourOf(st.backgroundColor, st.backgroundImage);
        const rad = Math.min(parseFloat(st.borderTopLeftRadius || "0") * ky, b[2] / 2, b[3] / 2);
        const path = () => { ctx.beginPath(); if (rad > 0.5 && ctx.roundRect) ctx.roundRect(b[0], b[1], b[2], b[3], rad); else ctx.rect(b[0], b[1], b[2], b[3]); };
        if (fill) { ctx.fillStyle = fill; path(); ctx.fill(); n++; }
        const bw = parseFloat(st.borderTopWidth || "0"), bc = colourOf(st.borderTopColor);
        if (bw > 0 && bc && e !== el) { ctx.strokeStyle = bc; ctx.lineWidth = Math.max(0.5, bw * ky); path(); ctx.stroke(); }
        if (e.tagName === "TEXTAREA") { paintText(ctx, String(e.value != null ? e.value : ""), b); return n + 1; }   // its text, as a text field alone
        let t = null;
        if (e.tagName === "SELECT") t = e.selectedIndex >= 0 && e.options[e.selectedIndex] ? e.options[e.selectedIndex].text : "";
        else if (e.tagName === "INPUT" && /^(text|number|search|)$/.test(e.type || "")) t = e.value || "";
        if (t !== null) {
            ctx.save(); ctx.beginPath(); ctx.rect(b[0], b[1], b[2], b[3]); ctx.clip();
            ctx.fillStyle = colourOf(st.color) || "#ddd"; ctx.font = font(st); ctx.textBaseline = "middle";
            ctx.fillText(t || (e.placeholder || ""), b[0] + parseFloat(st.paddingLeft || "2") * (box[2] / er.width), b[1] + b[3] / 2);
            ctx.restore(); n++;
        }
        return n;
}
function paintTexts(ctx, el, er, box, memo) {
    const ky = box[3] / er.height;
    let n = 0;
    const font = (st) => (st.fontWeight || "400") + " " + Math.max(4, parseFloat(st.fontSize || "11") * ky).toFixed(2) + "px " + (st.fontFamily || "Arial, sans-serif");
    if (typeof document === "undefined" || !document.createTreeWalker) return n;
    const tw = document.createTreeWalker(el, 4);                     // every visible text where it stands
    const range = document.createRange();
    for (let tn = tw.nextNode(); tn; tn = tw.nextNode()) {
        const txt = String(tn.nodeValue || "").replace(/\s+/g, " ").trim();
        const pe = tn.parentElement;
        if (!txt || !pe) continue;
        let skip = false;
        for (let a = pe; a && a !== el; a = a.parentElement) if (SKIP_TEXT.has(a.tagName)) { skip = true; break; }
        if (skip) continue;
        const st = getComputedStyle(pe);
        if (st.display === "none" || st.visibility === "hidden" || Number(st.opacity) <= 0.05) continue;
        range.selectNodeContents(tn);
        const rs = Array.from(range.getClientRects()).filter((r) => r.width > 0.5 && r.height > 0.5);
        if (!rs.length) continue;
        ctx.save();
        if (!clipCtx(ctx, pe, el, er, box, memo) && pe !== el) { ctx.restore(); continue; }
        if (pe !== el && (st.overflowX !== "visible" || st.overflowY !== "visible")) {       // its own box cuts it too (an ellipsis line)
            const pb = scaleRect(pe.getBoundingClientRect(), er, box);
            ctx.beginPath(); ctx.rect(pb[0], pb[1], pb[2], pb[3]); ctx.clip();
        }
        ctx.fillStyle = colourOf(st.color) || "#ddd"; ctx.font = font(st); ctx.textBaseline = "middle";
        if (rs.length === 1) {
            const b = scaleRect(rs[0], er, box);
            ctx.fillText(txt, b[0], b[1] + b[3] / 2, Math.max(b[2] * 1.05, 4));
        } else {                                                    // wrapped: line by line into its rects
            const words = txt.split(" ");
            let wi = 0;
            for (const r of rs) {
                const b = scaleRect(r, er, box);
                let line = "";
                while (wi < words.length) { const t2 = line ? line + " " + words[wi] : words[wi]; if (line && ctx.measureText(t2).width > b[2] * 1.02) break; line = t2; wi++; }
                ctx.fillText(line, b[0], b[1] + b[3] / 2);
            }
        }
        ctx.restore(); n++;
    }
    return n;
}

function paintLaidOut(ctx, el, box) {
    if (!el.getBoundingClientRect || !el.querySelectorAll) return false;
    const er = el.getBoundingClientRect();
    const media = Array.from(el.querySelectorAll("canvas,img,video")).filter((m) => m.tagName !== "IMG" || (m.complete && m.naturalWidth > 0));
    let painted = 0;                                                // v1659: boxes and controls, then the pictures, then the texts
    const memo = new Map(), lay = er.width > 0 && er.height > 0 && el.tagName !== "TEXTAREA" && typeof getComputedStyle === "function";
    const texts = () => {
        if (!lay) return;
        ctx.save(); ctx.beginPath(); ctx.rect(box[0], box[1], box[2], box[3]); ctx.clip();
        try { painted += paintTexts(ctx, el, er, box, memo); } catch (e) { /* the pictures stay */ }
        ctx.restore();
    };
    if (lay) {
        ctx.save(); ctx.beginPath(); ctx.rect(box[0], box[1], box[2], box[3]); ctx.clip();
        try { painted = paintControls(ctx, el, er, box, memo); } catch (e) { painted = 0; }
        ctx.restore();
    }
    if (!media.length) { texts(); return painted > 0; }
    const rects = laidOutRects(er, media.map((m) => m.getBoundingClientRect()), box);
    let n = 0;
    ctx.save();
    ctx.beginPath(); ctx.rect(box[0], box[1], box[2], box[3]); ctx.clip();
    rects.forEach((r, i) => {
        if (!r) return;
        const m = media[i];
        const mw = m.videoWidth || m.naturalWidth || m.width || 0, mh = m.videoHeight || m.naturalHeight || m.height || 0;
        const f = m.tagName === "CANVAS" ? r : fitRect(mw, mh, r);      // img / video: object-fit contain
        if (!f) return;
        ctx.save();
        try { if (!lay || clipCtx(ctx, m, el, er, box, memo)) { ctx.drawImage(m, f[0], f[1], f[2], f[3]); n++; } } catch (e) { /* tainted / empty */ }
        ctx.restore();
    });
    ctx.restore();
    texts();
    return n + painted > 0;
}

// v1469 (Frank 02.12., second shot of the run: "Endergebnisse, die als Grafiken in der Node bzw. auf der Canvas
// liegen ... mitnehmen"): the run previews (node.imgs, the frontend's image preview widget) are painted HERE as
// well, at the place the frontend gives them -- the shot no longer depends on when the frontend paints them
// (it defers them; how, differs between frontends and browsers). Painted twice at the same place = no harm.
// Pure: the rects [x, y, w, h] relative to the node for images of the given sizes.
export function previewRects(sizes, width, y, height, sizeLine, index, gridFn) {
    const n = sizes.length;
    if (!n || !(width > 0)) return [];
    const p = Math.max(0, (height || 0) - (sizeLine ? 15 : 0));
    if (index == null && n === 1) index = 0;
    if (index != null) {
        const m = sizes[index];
        if (!m || !(m.w > 0 && m.h > 0)) return [];
        const k = Math.min(width / m.w, p / m.h, 1);
        const out = sizes.map(() => null);
        out[index] = [(width - m.w * k) / 2, (p - m.h * k) / 2 + y, m.w * k, m.h * k];
        return out;
    }
    const g = gridFn(sizes.map((m) => ({ naturalWidth: m.w, naturalHeight: m.h })), width, p);
    return sizes.map((m, i) => {
        if (!(m.w > 0 && m.h > 0)) return null;
        const row = Math.floor(i / g.cols), col = i % g.cols;
        const k = Math.min(g.cellWidth / m.w, g.cellHeight / m.h);
        return [col * g.cellWidth + g.shiftX + (g.cellWidth - m.w * k) / 2, row * g.cellHeight + y + (g.cellHeight - m.h * k) / 2, m.w * k, m.h * k];
    });
}

// Pure: the frontend's own grid (window.comfyAPI.imagePreview.calculateImageGrid), kept here for a frontend without it.
export function gridOf(imgs, w, h) {
    let best = 0, cw = 0, ch = 0, cols = 1, shiftX = 0;
    const iw = imgs[0].naturalWidth, ih = imgs[0].naturalHeight, n = imgs.length;
    for (let c = 1; c <= n; c++) {
        const rows = Math.ceil(n / c), cellW = w / c, cellH = h / rows;
        const k = Math.min(cellW / iw, cellH / ih, 1), pw = iw * k, ph = ih * k, area = pw * ph * n;
        if (area > best) { best = area; cw = pw; ch = ph; cols = c; shiftX = c * ((cellW - pw) / 2); }
    }
    return { cellWidth: cw, cellHeight: ch, cols, shiftX };
}

function previewWidget(node) {
    const ws = node.widgets || [];
    return ws.find((w) => String(w.name || "").startsWith("$$canvas-image-preview"))
        || ws.find((w) => w.type === "custom" && !w.element && w.serialize === false && typeof w.drawWidget === "function" && /preview/i.test(String(w.name || "")));
}

export function paintPreviews(ctx, nodes, view) {
    let sizeLine = true;
    try { const s = settingApi(); if (s && s.get("Comfy.Node.AllowImageSizeDraw") === false) sizeLine = false; } catch (e) { /* default */ }
    const api = globalThis.comfyAPI && globalThis.comfyAPI.imagePreview;
    const grid = (api && api.calculateImageGrid) || gridOf;
    for (const n of nodes || []) {
        const imgs = n.imgs;
        if (!imgs || !imgs.length || (n.flags && n.flags.collapsed)) continue;
        if (!overlaps([n.pos[0], n.pos[1], n.size[0], n.size[1]], view)) continue;
        const w = previewWidget(n);
        if (!w || !(Number(w.computedHeight) > 0) || !(Number(w.y) > -1000)) continue;
        try {
            const sizes = imgs.map((m) => ({ w: m.naturalWidth || m.videoWidth || m.width || 0, h: m.naturalHeight || m.videoHeight || m.height || 0 }));
            const rects = previewRects(sizes, n.size[0], Number(w.y), Number(w.computedHeight), sizeLine, n.imageIndex, grid);
            rects.forEach((r, i) => { if (r) ctx.drawImage(imgs[i], n.pos[0] + r[0], n.pos[1] + r[1], r[2], r[3]); });
        } catch (e) { /* a broken image: the frontend's own drawing stays */ }
    }
}

// Paint the DOM widgets that touch the tile into ctx (already in graph units).
export function paintDom(ctx, nodes, view) {
    for (const n of nodes || []) {
        for (const w of n.widgets || []) {
            const box = domRect(n, w);
            if (!box || !overlaps(box, view)) continue;
            try {
                const el = w.element;
                if (paintLaidOut(ctx, el, box)) continue;      // v1469: every picture of the panel at its own place
                const media = mediaOf(el);
                if (media) {
                    const r = fitRect(media.w, media.h, box);
                    if (r) ctx.drawImage(media.m, r[0], r[1], r[2], r[3]);
                    continue;
                }
                const t = textOf(el, w);
                if (t !== null) paintText(ctx, t, box);
            } catch (e) { /* a tainted or empty element: leave the node's own drawing */ }
        }
    }
}

// Draw one tile with the frontend's canvas and copy it out; the view is put
// back before this returns.
// v1468 (Frank 02.12.: "ich will den GELAUFENEN Workflow screenshotten"): the
// frontend draws a node's run previews (ImagePreviewWidget -> renderPreview)
// NOT inside draw(): it queues them and paints them in the next microtask
// (scheduleDeferredImageRender). The copy waits for that -- microtasks only,
// still the same task, so no frame is painted with the tile's view.
export const flushDeferred = () => new Promise((r) => queueMicrotask(r));

async function drawTile(c, frame, plan, t) {
    const el = c.canvas, ds = c.ds, bg = c.bgcanvas;
    const keep = { w: el.width, h: el.height, s: ds.scale, o: [ds.offset[0], ds.offset[1]], vp: c.viewport,
                   bw: bg ? bg.width : 0, bh: bg ? bg.height : 0, info: c.show_info };
    const S = plan.scale;
    const out = document.createElement("canvas");
    out.width = t.w; out.height = t.h;
    try {
        c.viewport = undefined;
        c.show_info = false;        // v1468: the canvas info (T / N / FPS) would sit in every tile
        el.width = t.w; el.height = t.h;
        if (bg && bg !== el) { bg.width = t.w; bg.height = t.h; }
        if (ds.invalidateViewportSize) ds.invalidateViewportSize();
        if (ds.setViewportSize) ds.setViewportSize(t.w, t.h);
        ds.scale = S;
        ds.offset[0] = -frame[0] - t.x / S;
        ds.offset[1] = -frame[1] - t.y / S;
        c.dirty_bgcanvas = true; c.dirty_canvas = true;
        c.draw(true, true);
        await flushDeferred();      // the run previews queued during draw() paint now
        await flushDeferred();
        const o = out.getContext("2d");
        o.drawImage(el, 0, 0);
        o.save();
        o.scale(S, S);
        o.translate(ds.offset[0], ds.offset[1]);
        const view = [frame[0] + t.x / S, frame[1] + t.y / S, t.w / S, t.h / S];
        paintPreviews(o, c.graph ? c.graph._nodes : [], view);      // v1469: the run previews, by our own hand
        paintDom(o, c.graph ? c.graph._nodes : [], view);
        o.restore();
    } finally {
        el.width = keep.w; el.height = keep.h;
        if (bg && bg !== el) { bg.width = keep.bw; bg.height = keep.bh; }
        c.viewport = keep.vp;
        c.show_info = keep.info;
        if (ds.invalidateViewportSize) ds.invalidateViewportSize();
        if (ds.setViewportSize) ds.setViewportSize(keep.w, keep.h);
        ds.scale = keep.s; ds.offset[0] = keep.o[0]; ds.offset[1] = keep.o[1];
        c.dirty_bgcanvas = true;
        try { c.draw(true, true); } catch (e) { /* next frame */ }
    }
    return out;
}

// ------------------------------------------------------------- the shot

function toast(severity, summary, detail, life = 6000) {
    try { app.extensionManager.toast.add({ severity, summary, detail, life }); return; } catch (e) { /* next */ }
    console.log("[PLS] " + summary + ": " + detail);
}

async function post(path, body, type) {
    const r = await api.fetchApi(path, { method: "POST", body, headers: type ? { "Content-Type": type } : undefined });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || ("HTTP " + r.status));
    return j;
}

function settingApi() {
    try { return (app.extensionManager && app.extensionManager.setting) || null; } catch (e) { return null; }
}

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
let BUSY = false;

export function optionsOf(node) {
    const v = (name, d) => { const w = (node && node.widgets || []).find((x) => x.name === name); return w ? w.value : d; };
    return { what: v("what", WHAT[0]), scale: Number(v("scale", "2")), maxSide: Number(v("max_side", 16384)),
             output: v("output", OUTPUTS[0]), afterRun: !!v("after_run", false) };
}

// v1553: the prompt id of the last successful run; a graph with a Run node sends it, the shot goes into its folder
let LAST_PID = null;
export function runPromptId(nodes, pid) {
    const has = (nodes || []).some((n) => n && n.type === "ULSRun" && n.mode !== 2 && n.mode !== 4);
    return has && pid ? String(pid) : null;
}

export async function takeSnapshot(opts) {
    if (BUSY) { toast("warn", "Snapshot", "A shot is still running."); return null; }
    BUSY = true;
    const s = settingApi();
    let vueBack = false;
    const results = [];
    try {
        const LG = globalThis.LiteGraph;
        if (LG && LG.vueNodesMode && s && typeof s.set === "function") {
            await s.set("Comfy.VueNodes.Enabled", false);
            vueBack = true;
            await wait(1500);
        }
        const c = app.canvas, g = app.graph;
        const TH = (LG && LG.NODE_TITLE_HEIGHT) || 30;
        const sel = Object.values(c.selected_nodes || {}).concat(c.selectedItems ? Array.from(c.selectedItems).filter((o) => o && o._bounding) : []);
        const targets = targetsOf(g._nodes, g._groups || g.groups, opts.what, sel, TH);
        if (!targets.length) { toast("warn", "Snapshot", opts.what === "selection" ? "Nothing selected." : "The graph is empty."); return null; }
        const workflow = JSON.stringify(g.serialize());
        const stitch = opts.output !== "tiles only";
        const keepTiles = opts.output !== "one picture";
        for (const tg of targets) {
            const plan = planTiles(tg.frame, opts.scale, opts.maxSide);
            const st = await post("/pls/snapshot/start", JSON.stringify({ name: tg.name, prompt_id: runPromptId(g._nodes, LAST_PID) }), "application/json");
            toast("info", "Snapshot", plan.width + " x " + plan.height + " px, " + plan.tiles.length + " tiles"
                  + (plan.lowered ? " (zoom lowered to " + plan.scale.toFixed(2) + " for max_side)" : "") + " ...", 3000);
            for (const t of plan.tiles) {
                const cv = await drawTile(c, tg.frame, plan, t);
                const blob = await new Promise((res) => cv.toBlob(res, "image/png"));
                cv.width = 0; cv.height = 0;
                await post("/pls/snapshot/tile?session=" + encodeURIComponent(st.session) + "&r=" + t.r + "&c=" + t.c, blob, "image/png");
            }
            const fin = await post("/pls/snapshot/finish", JSON.stringify({ session: st.session, rows: plan.rows, cols: plan.cols,
                tile: plan.tile, width: plan.width, height: plan.height, workflow, stitch, keep_tiles: keepTiles }), "application/json");
            results.push(fin);
        }
        const where = results.map((r) => "output/" + (r.file || r.tiles || r.folder)).join("\n");
        toast("success", "Snapshot saved", where, 9000);
        return results;
    } catch (e) {
        toast("error", "Snapshot failed", String(e && e.message || e), 9000);
        return null;
    } finally {
        if (vueBack) { try { await s.set("Comfy.VueNodes.Enabled", true); } catch (e) { /* the user can switch back */ } }
        BUSY = false;
    }
}

function snapNodes() {
    try { return (app.graph && app.graph._nodes || []).filter((n) => n.type === SNAP_TYPE && n.mode !== 2 && n.mode !== 4); } catch (e) { return []; }
}

// ------------------------------------------------------------- the node

const TOGGLE_H = 32;

export function barText(on, muted, parked) {
    if (!on) return "Snapshot bar: off";
    if (muted) return "Snapshot bar: off (node muted / bypassed)";
    return parked ? "Snapshot bar: on (top bar)" : "Snapshot bar: on";
}

export function makeSnapshotClass(LG) {
    class SnapshotNode extends LG.LGraphNode {
        constructor(title) {
            super(title || SNAP_TITLE);
            this.isVirtualNode = true;
            this.serialize_widgets = true;
            this.color = NODE_HEAD;
            this.bgcolor = NODE_BODY;
            this.addWidget("combo", "what", WHAT[0], () => {}, { values: WHAT });
            this.addWidget("combo", "scale", "2", () => {}, { values: SCALES });
            this.addWidget("number", "max_side", 16384, () => {}, { min: 1024, max: 60000, step: 10240, precision: 0 });
            this.addWidget("combo", "output", OUTPUTS[0], () => {}, { values: OUTPUTS });
            this.addWidget("toggle", "after_run", false, () => {}, {});
            this.addWidget("button", "take snapshot", null, () => { takeSnapshot(optionsOf(this)); });
            this.addWidget("button", "reset bar position", null, () => { resetButtonPosition(); });
            const tips = {
                what: "whole workflow: one picture of everything. each group: one picture per outer group (top to bottom), the nodes outside any group as one more. selection: the selected nodes and groups.",
                scale: "Zoom of the shot: 1 = one pixel per graph unit, 2 = sharp text. Lowered on its own when the long side would pass max_side.",
                max_side: "The longest side of a picture in pixels. Big workflows get a smaller zoom instead of an enormous file.",
                output: "one picture: the tiles are sewn into one PNG with the workflow inside (drag it back into ComfyUI). tiles only: the tiles stay in tiles/ (tools/snapshot_stitch.py sews them later). picture + tiles: both.",
                after_run: "Take a shot after every successful run of this graph -- with the previews the run left on the nodes.",
            };
            for (const w of this.widgets) if (tips[w.name]) w.tooltip = tips[w.name];
            this.properties = Object.assign({ ph_bar: true }, this.properties || {});
            this.widgets_start_y = TOGGLE_H;      // v1467: Align's switch line on top, the widgets below it
            this._phToggle = null;
            this.size = this.computeSize();
            this.size[0] = Math.max(this.size[0], 300);
            addSuiteBadge(this);
        }

        computeSize() {
            const s = super.computeSize ? super.computeSize() : [300, 200];
            const rows = (this.widgets || []).length;
            return [Math.max(s[0], 300), TOGGLE_H + rows * ((globalThis.LiteGraph && globalThis.LiteGraph.NODE_WIDGET_HEIGHT || 20) + 4) + 8];
        }

        // v1467: the same switch Align draws -- green on / grey off, the state as text
        onDrawForeground(ctx) {
            if (this.flags && this.flags.collapsed) return;
            const muted = this.mode === 2 || this.mode === 4;
            const on = barOn(this);
            ctx.save();
            ctx.font = "12px Arial";
            ctx.textBaseline = "middle";
            ctx.textAlign = "left";
            const tx = 10, ty = 8, tw = 30, th = 16;
            ctx.fillStyle = on ? "#3f8f4a" : "#4a4a52";
            ctx.beginPath();
            if (ctx.roundRect) ctx.roundRect(tx, ty, tw, th, th / 2); else ctx.rect(tx, ty, tw, th);
            ctx.fill();
            ctx.fillStyle = "#e8e8e8";
            ctx.beginPath();
            ctx.arc(on ? tx + tw - th / 2 : tx + th / 2, ty + th / 2, th / 2 - 2, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = muted || !on ? "#8a8a8a" : "#d6d9e2";
            ctx.fillText(barText(on, muted, readParked()), tx + tw + 8, ty + th / 2);
            ctx.restore();
            this._phToggle = { x: tx - 2, y: ty - 2, w: 220, h: th + 4 };
        }

        onMouseDown(e, pos) {
            const t = this._phToggle;
            if (t && pos[0] >= t.x && pos[0] <= t.x + t.w && pos[1] >= t.y && pos[1] <= t.y + t.h) {
                this.properties.ph_bar = !barOn(this);
                try { this.setDirtyCanvas(true, true); } catch (err) { /* next frame */ }
                try { if (app.graph && app.graph.change) app.graph.change(); } catch (err) { /* ignore */ }
                return true;
            }
            return false;
        }
    }
    SnapshotNode.title = SNAP_TITLE;
    SnapshotNode.category = "Polyhedron/Utility";
    SnapshotNode.description = "Takes the whole workflow (or each group, or the selection) as one picture in high resolution, "
        + "tile by tile, with the previews of the last run and the text fields. While this node is in the graph and runs, a camera "
        + "button floats on the canvas; its park button (or dropping it onto the tab row) parks it in the top bar, kept as a setting; "
        + "reset puts it back. Saved to output/<day>/SNAPSHOT/ -- with a Run node in the graph the shot of the last run goes into that run's folder as 00_WORKFLOW.png. Frontend only, never runs.";
    return SnapshotNode;
}

// ------------------------------------------------------------- the button bar (v1465)
// Frank 02.12.: like Align -- the camera floats on the canvas (drag it by the
// hexagon), and dragged onto the tab row, or by its park button, it sits in
// the top bar, off the canvas, kept as a setting (Polyhedron > Snapshot),
// also after a restart. The node's "reset bar position" puts it back.
// Align's own pure helpers are used as they are (ph_align.js is not touched).
// Parked, the camera sits right AFTER a parked Align bar (Align keeps the
// first place in the row -- both asking for first would swap every tick).
export const PARK_SETTING = "Polyhedron.Snapshot.ParkInTopBar";
const PARK_KEY = "ph_snap_parked";
const POS_KEY = "ph_snap_bar_pos_canvas";
const EDGE = 10;
const HEX_SVG = '<svg width="18" height="20" viewBox="0 0 18 20"><path d="M9 1.5l7 4v9l-7 4-7-4v-9z" fill="none" stroke="#9fb4ff" stroke-width="1.6"/></svg>';
// v1467: the icons drawn exactly as Align draws its own (18 px, stroke #d6d9e2, 1.3)
const svgIcon = (body) => '<svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="#d6d9e2" stroke-width="1.3">' + body + "</svg>";
const CAMERA_SVG = svgIcon('<rect x="2" y="5.5" width="16" height="11" rx="2"/><path d="M7 5.5l1.5-2h3l1.5 2"/><circle cx="10" cy="11" r="3"/>');
const ICON_PARK = svgIcon('<path d="M2 3h16"/><path d="M10 17V7M6 10.5L10 6.5l4 4"/>');
const ICON_UNPARK = svgIcon('<path d="M2 3h16"/><path d="M10 6.5v10M6 13l4 4 4-4"/>');
const TIP_PARK = "Park the camera in the top bar (it stays there, also after a restart)";
const TIP_UNPARK = "Take the camera back onto the canvas";
const TIP_SHOT = "Polyhedron Snapshot: the whole workflow as one high-resolution picture (settings on the node)";
const FLOAT_CSS = "position:fixed;z-index:1000;align-items:center;gap:3px;padding:4px 5px 4px 3px;"
    + "background:#202024;border:1px solid #3c3c44;border-radius:7px;box-shadow:0 3px 12px rgba(0,0,0,.45);"
    + "user-select:none;font:12px Arial,sans-serif";
const PARK_CSS = "position:static;align-items:center;gap:2px;padding:0 4px 0 0;height:32px;flex-shrink:0;"
    + "background:transparent;border:none;border-radius:0;box-shadow:none;user-select:none;font:12px Arial,sans-serif";
const BTN_CSS = "width:28px;height:28px;background:#33333a;border:1px solid #44444e;border-radius:4px;"
    + "padding:0;cursor:pointer;display:flex;align-items:center;justify-content:center";

// Pure: the floating bar's screen place. Default (nothing stored) = the top
// of the free canvas, centred on its first quarter (v1466: the top right lies
// under ComfyUI's own action bar and its toasts; Align's default is the top
// middle), else the stored offset, always pulled back inside the canvas.
export function snapPlace(canvas, bar, stored) {
    const c = canvas || { left: 0, top: 0, width: 800, height: 600 };
    return barPlace(c, bar, stored || { dx: Math.round(c.width / 4 - (bar.w || 0) / 2), dy: EDGE });
}

// Pure: where the parked bar goes in the host's parent -- {before} = the
// element to insert before (null = append), and whether it already sits right.
export function parkSlot(parent, bar, first) {
    const kids = Array.from(parent.children || []);
    const align = kids.find((k) => k !== bar && /(^|\s)ph-align-bar(\s|$)/.test(String(k.className || "")));
    if (align) {
        const next = align.nextElementSibling === bar ? bar.nextElementSibling : align.nextElementSibling;
        return { before: next || null, ok: bar.parentNode === parent && bar.previousElementSibling === align };
    }
    if (first) {
        const head = kids.find((k) => k !== bar) || null;
        return { before: head, ok: bar.parentNode === parent && parent.firstElementChild === bar };
    }
    return { before: null, ok: bar.parentNode === parent && parent.lastElementChild === bar };
}

function readParked() {
    const s = settingApi();
    try { if (s && typeof s.get === "function") { const v = s.get(PARK_SETTING); if (v === true || v === false) return v; } } catch (e) { /* next */ }
    try { return localStorage.getItem(PARK_KEY) === "1"; } catch (e) { return false; }
}

function writeParked(on) {
    on = !!on;
    try { if (on) localStorage.setItem(PARK_KEY, "1"); else localStorage.removeItem(PARK_KEY); } catch (e) { /* not kept */ }
    const s = settingApi();
    try { if (s && typeof s.set === "function") { const p = s.set(PARK_SETTING, on); if (p && p.catch) p.catch(() => {}); } } catch (e) { /* not kept */ }
}

function readPos() {
    try { const p = JSON.parse(localStorage.getItem(POS_KEY) || "null"); if (p && isFinite(p.dx) && isFinite(p.dy)) return p; } catch (e) { /* none */ }
    return null;
}

function writePos(p) {
    try { if (p) localStorage.setItem(POS_KEY, JSON.stringify(p)); else localStorage.removeItem(POS_KEY); } catch (e) { /* not kept */ }
}

// The free canvas box (below whatever menus lie over the canvas' top), as Align measures it.
function canvasBox(bar) {
    const el = app.canvas && app.canvas.canvas;
    if (!el || !el.getBoundingClientRect) return null;
    const r = el.getBoundingClientRect();
    if (!(r.width > 0 && r.height > 0)) return null;
    let top = 0;
    const pe = bar ? bar.style.pointerEvents : "";
    try {
        // v1466: our own bar is taken out of the hit test while measuring -- lying where it measures, it read as free
        if (bar) bar.style.pointerEvents = "none";
        const w = bar ? (bar.getBoundingClientRect().width || 90) : 90;
        const mid = r.left + r.width / 4;
        const xs = [mid - w / 2 + 4, mid, mid + w / 2 - 4];
        const hit = (x, y) => { const e = document.elementFromPoint(x, y); return !!e && e === el; };
        top = freeTop({ top: r.top, height: r.height }, xs, hit);
    } catch (e) { top = 0; } finally { if (bar) bar.style.pointerEvents = pe; }
    return { left: r.left, top: r.top + top, width: r.width, height: r.height - top };
}

let BAR = null;

function styleBar(bar, parked) {
    const disp = bar.style.display || "none";
    bar.style.cssText = parked ? PARK_CSS : FLOAT_CSS;
    bar.style.display = disp;
    bar.dataset.parked = parked ? "1" : "0";
    const size = parked ? "26px" : "28px";
    // v1467: a remount moves the bar under the pointer -- no mouseleave comes, the hover blue stuck; reset it here
    for (const b of bar.querySelectorAll("button")) { b.style.width = size; b.style.height = size; b.style.background = "#33333a"; }
    for (const sp of bar.querySelectorAll(".ph-snap-sep")) sp.style.height = parked ? "18px" : "20px";
    const h = bar.querySelector(".ph-snap-handle");
    if (h) { h.style.cursor = parked ? "default" : "grab"; h.title = parked ? "Polyhedron Snapshot -- parked in the top bar" : "Polyhedron Snapshot -- drag to move"; }
    const k = bar.querySelector(".ph-snap-park");
    if (k) { k.title = parked ? TIP_UNPARK : TIP_PARK; k.innerHTML = parked ? ICON_UNPARK : ICON_PARK; }
}

// Put the bar where the setting says; {mode, moved}. Cheap enough for every tick.
export function mountSnap(bar, root, body, parked) {
    const host = parked ? parkHost(root) : null;
    let moved = false;
    if (host) {
        const slot = parkSlot(host.parent, bar, host.first);
        if (!slot.ok) { host.parent.insertBefore(bar, slot.before); moved = true; }
        if (moved || bar.dataset.parked !== "1") styleBar(bar, true);
        return { mode: "parked", moved };
    }
    if (bar.parentNode !== body) { body.appendChild(bar); moved = true; }
    if (moved || bar.dataset.parked !== "0") styleBar(bar, false);
    return { mode: "floating", moved };
}

function place(bar) {
    if (bar.dataset.parked === "1") return;
    const r = bar.getBoundingClientRect();
    const p = snapPlace(canvasBox(bar), { w: r.width || 90, h: r.height || 38 }, readPos());
    bar.style.left = p.x + "px";
    bar.style.top = p.y + "px";
}

function remount(bar) {
    if (bar.dataset.dragging === "1") return { mode: "dragging", moved: false };
    const m = mountSnap(bar, document, document.body, readParked());
    if (m.mode === "floating" && m.moved && bar.style.display !== "none") place(bar);
    return m;
}

export function resetButtonPosition() {
    writePos(null);
    writeParked(false);
    if (BAR) { remount(BAR); place(BAR); }
}

function buildBar() {
    const bar = document.createElement("div");
    bar.className = "ph-snap-bar";
    bar.style.cssText = FLOAT_CSS;
    bar.style.display = "none";
    const handle = document.createElement("div");
    handle.className = "ph-snap-handle";
    handle.style.cssText = "cursor:grab;width:22px;height:28px;display:flex;align-items:center;justify-content:center;margin-right:2px";
    handle.innerHTML = HEX_SVG;
    bar.appendChild(handle);
    const mk = (cls, tip, html, fn) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = cls;
        b.title = tip;
        b.innerHTML = html;
        b.style.cssText = BTN_CSS;
        b.onmouseenter = () => { b.style.background = "#2c3e5a"; };
        b.onmouseleave = () => { b.style.background = "#33333a"; };
        b.onpointerdown = (e) => e.stopPropagation();
        b.onclick = (e) => { e.stopPropagation(); try { fn(); } catch (err) { console.warn("[PLS] ph_snapshot:", err); } };
        bar.appendChild(b);
        return b;
    };
    mk("ph-snapshot-btn", TIP_SHOT, CAMERA_SVG, () => { const n = snapNodes()[0]; if (n) takeSnapshot(optionsOf(n)); });
    const sep = document.createElement("div");     // v1467: as in Align, a separator before the park button
    sep.className = "ph-snap-sep";
    sep.style.cssText = "width:1px;height:20px;background:#4a4a55;margin:0 3px";
    bar.appendChild(sep);
    mk("ph-snap-park", TIP_PARK, ICON_PARK, () => { writeParked(!readParked()); remount(bar); });

    // the hexagon drags the bar (not while it is parked); released over the tab row = park
    handle.addEventListener("pointerdown", (e) => {
        if (bar.dataset.parked === "1") return;
        e.preventDefault();
        e.stopPropagation();
        const r = bar.getBoundingClientRect();
        const ox = e.clientX - r.left, oy = e.clientY - r.top;
        handle.style.cursor = "grabbing";
        bar.dataset.dragging = "1";
        const box = canvasBox(bar) || { left: 0, top: 0, width: window.innerWidth, height: window.innerHeight };
        const overRow = (ev) => { const row = tabRow(document); return !!row && dropParks(row.getBoundingClientRect(), ev.clientX, ev.clientY); };
        const mv = (ev) => {
            const p = barPlace(box, { w: r.width, h: r.height }, { dx: ev.clientX - ox - box.left, dy: ev.clientY - oy - box.top });
            bar.style.left = p.x + "px"; bar.style.top = p.y + "px";
            bar.style.outline = overRow(ev) ? "2px solid #4a8cff" : "";
        };
        const up = (ev) => {
            handle.style.cursor = "grab";
            window.removeEventListener("pointermove", mv);
            window.removeEventListener("pointerup", up);
            bar.style.outline = "";
            delete bar.dataset.dragging;
            if (overRow(ev)) { writeParked(true); remount(bar); return; }
            const rr = bar.getBoundingClientRect();
            writePos({ dx: rr.left - box.left, dy: rr.top - box.top });
        };
        window.addEventListener("pointermove", mv);
        window.addEventListener("pointerup", up);
    });
    return bar;
}

app.registerExtension({
    name: "polyhedron.snapshot",
    settings: [{
        id: PARK_SETTING,
        category: ["Polyhedron", "Snapshot", "Park in the top bar"],
        name: "Park the Snapshot camera in the top bar",
        tooltip: "The Polyhedron Snapshot camera sits in the tab row (after a parked Align bar) instead of floating on the canvas. "
            + "It still shows only while the graph holds a Polyhedron Snapshot node.",
        type: "boolean",
        defaultValue: false,
        onChange: () => { try { if (BAR) remount(BAR); } catch (e) { /* next tick */ } },
    }],
    beforeRegisterVueAppNodeDefs(defs) {
        try { patchFrontendDef(defs, SNAP_TYPE, SNAP_TITLE); } catch (e) { /* the badge stays the frontend's */ }
    },
    registerCustomNodes() {
        const LG = globalThis.LiteGraph;
        if (!LG || !LG.LGraphNode || !LG.registerNodeType) return;
        if (LG.registered_node_types && LG.registered_node_types[SNAP_TYPE]) return;
        LG.registerNodeType(SNAP_TYPE, makeSnapshotClass(LG));
    },
    async setup() {
        try {
            const bar = buildBar();
            BAR = bar;
            document.body.appendChild(bar);
            window.addEventListener("resize", () => { if (bar.style.display !== "none") place(bar); });
            let shown = false;
            setInterval(() => {
                let want = false;
                try { want = snapWanted(app.graph ? app.graph._nodes : []); } catch (e) { want = false; }
                if (want !== shown) {
                    shown = want;
                    if (want) { bar.style.display = "flex"; remount(bar); place(bar); } else bar.style.display = "none";
                }
                if (shown) {
                    try { remount(bar); } catch (e) { /* keep where it is */ }
                    const cam = bar.querySelector(".ph-snapshot-btn");
                    if (cam) cam.style.opacity = BUSY ? "0.5" : "1";
                }
            }, 300);
            api.addEventListener("execution_success", async (ev) => {
                try { if (ev && ev.detail && ev.detail.prompt_id) LAST_PID = ev.detail.prompt_id; } catch (e) { /* keep the last */ }
                const n = snapNodes().find((x) => optionsOf(x).afterRun);
                if (!n) return;
                await wait(800);     // the run's previews land on the nodes first
                takeSnapshot(optionsOf(n));
            });
        } catch (e) {
            console.warn("[PLS] ph_snapshot: not installed", e);
        }
    },
});

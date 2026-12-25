/**
 * ph_model_list.js -- \u2b21 Polyhedron Models (v1270; the list itself came in v1269 inside the Note).
 *
 * Frank, 03.11.: "Fuer die eigentlichen grossen Modelle ... einen Download-Button ... neben den Model-Loader ...
 * dynamisch getauscht mit allen Modellen, die fuer den gewaehlten Workflow relevant sind; hier darf auch
 * Singularity auftauchen" -- then: "dann wuerde ich die aber anders nennen als Note" and "editierbar fuer den User".
 *
 * WHAT IT IS. A node of its own. It lists every model FILE the workflow uses right now -- read from the active
 * nodes' own widgets (bypassed / muted nodes need nothing, the v1204 rule) -- plus the user's own lines, with the
 * state and the one action that fits:
 *     on disk                      -> "on disk"
 *     missing, pinned in the door  -> "Download 21.0 GB" (a second click within 5 s confirms anything above 1 GB)
 *     missing, a page only         -> "Open page" (Singularity & co, or a page the user wrote: never fetched)
 *     missing, unknown to the pack -> "place by hand"
 * It follows the graph: pick another model in a loader and the list changes within a few seconds.
 *
 * THE USER'S LINES (widget `models`, one per line):
 *     file.safetensors                 listed
 *     file.safetensors | https://page  listed with that page
 *     - file.safetensors               hidden from the workflow's list
 *     # text                           a comment
 * `source` = "my lines only" drops the workflow's list. A Download only ever comes from the pack's own pinned,
 * sha256-checked sources; an address the user writes is opened as a page (https only), never downloaded.
 *
 * COLOURS = the suite's model lines (ph_world_weights.js Line, the door notice): the Download button is the suite's
 * green (#8fff8f, dark text), "missing" is the amber status text (#e0a030), a failure the red (#ff6b6b), a page the
 * blue of the house's secondary buttons, the confirm step the notice amber. LoRAs are not listed (Frank's step 2/3).
 *
 * STATE: the three widgets are the user's (title, source, models); the list itself is never stored -- it is read
 * from the graph every time. The colour row is the Note's (one system with right-click > Colors).
 *
 * House style: English UI text, ASCII source.
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
    stripModelLabel, installModel, onProgress, onInstalled, isDownloading, nodeActive, fmtBytes,
    refreshModelLists,
} from "./ph_model_door.js";
import { makeBarWidget } from "./ph_note.js";

const NODE_TYPE = "ULSModels";
const NOTE_TYPE = "ULSNote";
export const PROP_V1269 = "ph_note_models";        // v1269 kept the list's switch on the Note -- removed on load
export const WIDGET_NAME = "$ph_model_list";
const WIDGET_TYPE = "uls_model_list";
export const SOURCE_MINE = "my lines only";

// the suite's model-line colours (ph_world_weights.js Line + ph_model_door.js notice)
export const C_GREEN = "#8fff8f";
export const C_GREEN_TEXT = "#123";
export const C_AMBER = "#e0a030";
export const C_RED = "#ff6b6b";
export const C_BLUE = "#34476a";
export const C_BLUE_TEXT = "#e8eefb";
export const C_CONFIRM = "#ff8c00";

export const MODEL_EXT = /\.(safetensors|sft|pth|pt|ckpt|bin|gguf)$/i;
// LoRAs are Frank's step 2/3 -- the list leaves every LoRA carrier out
export const LORA_NODES = new Set(["UltimateLoraStack", "ULSAccelerator", "LoraLoader", "LoraLoaderModelOnly"]);
const CONFIRM_BYTES = 1 << 30;
const CONFIRM_MS = 5000;
const POLL_MS = 2500;
const ASK_EVERY_MS = 15000;

const PAD = 8;
const HEAD_H = 20;
const ROW_H = 18;
const SUB_H = 14;
const BTN_W = 104;

/* ------------------------------------------------------------ what the list holds */

function widgetValue(node, name) {
    const w = (node.widgets || []).find((x) => x && x.name === name);
    return w ? w.value : undefined;
}

export function baseName(n) {
    return String(n || "").replace(/\\/g, "/").split("/").pop();
}

/** -> [{name, kind?, by}] : the model files the ACTIVE nodes of `graph` use now (LoRAs left out). */
export function collectModels(graph) {
    const out = [];
    const seen = new Set();
    const add = (name, kind, by) => {
        const key = (kind || "") + "|" + name;
        if (!name || seen.has(key)) return;
        seen.add(key);
        out.push(kind ? { name, kind, by } : { name, by });
    };
    const nodes = (graph && (graph._nodes || graph.nodes)) || [];
    for (const n of nodes) {
        if (!n || n.type === NODE_TYPE || n.type === NOTE_TYPE || !nodeActive(n)) continue;
        if (LORA_NODES.has(n.type) || /lora/i.test(String(n.type || ""))) continue;
        const by = n.title || n.type;
        for (const w of n.widgets || []) {
            if (!w || typeof w.value !== "string" || /lora/i.test(String(w.name || ""))) continue;
            if (n.type === "ULSAttention" && w.name === "veda_predictor"
                && !String(widgetValue(n, "sparse_layer") || "").startsWith("veda")) continue;
            if (w.name === "preview_mode") {
                const m = /TAE \(([^)]+)\)/.exec(w.value);
                if (m) add(m[1], "tae", by);
                continue;
            }
            const v = stripModelLabel(w.value);
            if (MODEL_EXT.test(v)) add(v, null, by);
        }
    }
    return out;
}

/** The user's lines -> {add: [{name, page?}], hide: Set(file name)}. A page is kept only when it is https. */
export function parseLines(text) {
    const add = [];
    const hide = new Set();
    for (const raw of String(text || "").split(/\r?\n/)) {
        const line = raw.trim();
        if (!line || line.startsWith("#")) continue;
        if (line.startsWith("-")) {
            const n = stripModelLabel(line.slice(1).trim());
            if (n) hide.add(baseName(n));
            continue;
        }
        const bar = line.indexOf("|");
        const name = stripModelLabel((bar >= 0 ? line.slice(0, bar) : line).trim());
        let page = bar >= 0 ? line.slice(bar + 1).trim() : "";
        if (!/^https:\/\/\S+$/i.test(page)) page = "";
        if (name) add.push(page ? { name, page } : { name });
    }
    return { add, hide };
}

/** One Models node's list: the workflow's files (unless "my lines only"), minus the hidden, plus the added. */
export function listFor(node, graph) {
    const lines = parseLines(widgetValue(node, "models"));
    const mine = String(widgetValue(node, "source") || "") === SOURCE_MINE;
    const out = [];
    const seen = new Set();
    for (const it of mine ? [] : collectModels(graph)) {
        const b = baseName(it.name);
        const key = (it.kind || "") + "|" + b;
        if (lines.hide.has(b) || seen.has(key)) continue;
        seen.add(key);
        out.push(it);
    }
    for (const it of lines.add) {
        const b = baseName(it.name);
        if (lines.hide.has(b)) continue;
        const known = out.find((x) => !x.kind && baseName(x.name) === b);
        if (known) {                     // the workflow has it already: a page of the user's still counts
            if (it.page && !known.page) known.page = it.page;
            continue;
        }
        seen.add("|" + b);
        out.push(Object.assign({ mine: true, by: "my line" }, it));
    }
    return { items: out, hidden: lines.hide.size };
}

async function lookup(items) {
    if (!items.length) return [];
    const r = await api.fetchApi("/pls/weights/workflow", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items: items.map((x) => {
            const o = { name: x.name };
            if (x.kind) o.kind = x.kind;
            if (x.page) o.page = x.page;
            return o;
        }) }),
    });
    const d = r && await r.json();
    return (d && d.ok && Array.isArray(d.models)) ? d.models : [];
}

async function installTae(name) {
    const r = await api.fetchApi("/pls/sampler/tae_install", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }),
    });
    const d = r && await r.json();
    if (!d || !d.ok) throw new Error((d && d.error) || "no answer from the server");
    return d.path;
}

/* ------------------------------------------------------------ the action a row offers */

/** One rule for the button, so the drawing and the click cannot disagree. */
export function actionFor(m, row) {
    if (!m) return { kind: "none", label: "" };
    if (row && row.busy) return { kind: "busy", label: row.pct != null ? Math.floor(row.pct) + " %" : "..." };
    if (m.installed) return { kind: "none", label: "on disk" };
    if (m.downloadable) {
        if (row && row.confirmUntil && Date.now() < row.confirmUntil) return { kind: "confirm", label: "Confirm " + (m.size || "") };
        return { kind: "download", label: "Download " + (m.size || "") };
    }
    if (m.page) return { kind: "page", label: "Open page" };
    return { kind: "none", label: "place by hand" };
}

/** Button colours of an action -- the suite's (the guard reads them here). */
export function buttonColours(kind) {
    if (kind === "download") return [C_GREEN, C_GREEN_TEXT];
    if (kind === "confirm") return [C_CONFIRM, C_GREEN_TEXT];
    if (kind === "page") return [C_BLUE, C_BLUE_TEXT];
    if (kind === "busy") return ["#444", "#eee"];
    return [null, null];
}

function fit(ctx, text, width) {
    let t = String(text || "");
    if (ctx.measureText(t).width <= width) return t;
    while (t.length > 3 && ctx.measureText(t + "\u2026").width > width) t = t.slice(0, -1);
    return t + "\u2026";
}

/* ------------------------------------------------------------ the widget */

export function makeListWidget() {
    const w = {
        type: WIDGET_TYPE,
        name: WIDGET_NAME,
        value: null,
        serialize: false,                 // never in widgets_values (#577)
        models: [],                       // the server's answer
        rows: {},                         // name -> {busy, pct, confirmUntil, error}
        sig: "",
        askedAt: 0,
        error: "",
        hiddenCount: 0,
        _hits: [],
        rowsHeight() {
            const missing = w.models.filter((m) => !m.installed).length;
            const errs = Object.values(w.rows).filter((r) => r && r.error).length;
            return HEAD_H + w.models.length * ROW_H + (missing + errs) * SUB_H + (w.models.length ? 4 : SUB_H);
        },
        computeSize(width) {
            return [width, w.rowsHeight()];
        },
        draw(ctx, node, width, y) {
            w._node = node;
            w._hits = [];
            ctx.save();
            try {
                const missing = w.models.filter((m) => !m.installed).length;
                ctx.fillStyle = "rgba(0,0,0,0.22)";
                ctx.fillRect(4, y, width - 8, w.rowsHeight() - 2);
                ctx.font = "bold 11px sans-serif";
                ctx.textBaseline = "middle";
                ctx.fillStyle = missing ? C_AMBER : C_GREEN;
                const head = w.models.length + " file" + (w.models.length === 1 ? "" : "s")
                    + (missing ? " \u00b7 " + missing + " missing" : (w.models.length ? " \u00b7 all on disk" : ""))
                    + (w.hiddenCount ? " \u00b7 " + w.hiddenCount + " hidden by a line" : "");
                ctx.fillText(fit(ctx, head, width - PAD * 2), PAD, y + HEAD_H / 2);
                let yy = y + HEAD_H;
                if (!w.models.length) {
                    ctx.font = "11px sans-serif";
                    ctx.fillStyle = "#888";
                    ctx.fillText(w.error || "no model files -- none in the active nodes and no line of yours",
                                 PAD, yy + SUB_H / 2);
                }
                for (const m of w.models) {
                    const row = w.rows[m.name] || {};
                    const a = actionFor(m, row);
                    ctx.font = "11px sans-serif";
                    ctx.fillStyle = m.installed ? C_GREEN : C_AMBER;
                    ctx.fillText(m.installed ? "\u2713" : "\u2717", PAD, yy + ROW_H / 2);
                    ctx.fillStyle = "#ddd";
                    ctx.fillText(fit(ctx, m.name, width - PAD * 3 - 14 - BTN_W), PAD + 14, yy + ROW_H / 2);
                    const bx = width - PAD - BTN_W;
                    const [bg, fg] = buttonColours(a.kind);
                    if (bg) {
                        ctx.fillStyle = bg;
                        ctx.fillRect(bx, yy + 2, BTN_W, ROW_H - 4);
                        if (a.kind === "busy" && row.pct != null) {
                            ctx.fillStyle = C_GREEN;
                            ctx.fillRect(bx, yy + 2, BTN_W * Math.min(1, row.pct / 100), ROW_H - 4);
                        }
                        ctx.fillStyle = fg;
                        ctx.textAlign = "center";
                        ctx.fillText(fit(ctx, a.label, BTN_W - 6), bx + BTN_W / 2, yy + ROW_H / 2);
                        ctx.textAlign = "left";
                        if (a.kind !== "busy") w._hits.push({ x: bx, y: yy, w: BTN_W, h: ROW_H, act: a.kind, m });
                    } else {
                        ctx.fillStyle = m.installed ? "#888" : C_AMBER;
                        ctx.textAlign = "right";
                        ctx.fillText(m.installed ? (m.size ? m.size + " \u00b7 " : "") + a.label : a.label,
                                     width - PAD, yy + ROW_H / 2);
                        ctx.textAlign = "left";
                    }
                    yy += ROW_H;
                    if (!m.installed || row.error) {
                        ctx.font = "10px sans-serif";
                        ctx.fillStyle = row.error ? C_RED : "#999";
                        const sub = row.error ? row.error
                            : [m.mine ? "my line" : "", m.title !== m.name ? m.title : "",
                               m.dir ? "-> " + m.dir : (m.folder ? "-> models/" + m.folder : ""),
                               m.license || "", m.kind === "unknown" ? (m.note || "") : ""]
                                .filter(Boolean).join(" \u00b7 ");
                        ctx.fillText(fit(ctx, sub, width - PAD * 2 - 14), PAD + 14, yy + SUB_H / 2);
                        yy += SUB_H;
                        if (row.error && !m.installed) {      // an error line comes on top of the normal sub line
                            ctx.fillStyle = "#999";
                            ctx.fillText(fit(ctx, m.dir ? "-> " + m.dir : "", width - PAD * 2 - 14), PAD + 14, yy + SUB_H / 2);
                            yy += SUB_H;
                        }
                    }
                }
            } catch (e) {
                /* a list must never break the canvas */
            }
            ctx.restore();
        },
        mouse(event, pos, node) {
            const et = event && event.type;
            if (et !== "pointerdown" && et !== "mousedown") return false;
            for (const h of w._hits || []) {
                if (pos[0] < h.x || pos[0] > h.x + h.w || pos[1] < h.y || pos[1] > h.y + h.h) continue;
                if (h.act === "page") { try { window.open(h.m.page, "_blank", "noopener"); } catch (e) { /* blocked */ } return true; }
                if (h.act === "download" && (h.m.bytes || 0) > CONFIRM_BYTES) {
                    const row = (w.rows[h.m.name] = w.rows[h.m.name] || {});
                    row.confirmUntil = Date.now() + CONFIRM_MS;
                    setTimeout(() => node.setDirtyCanvas(true, true), CONFIRM_MS + 50);
                    node.setDirtyCanvas(true, true);
                    return true;
                }
                if (h.act === "download" || h.act === "confirm") { startInstall(node, w, h.m); return true; }
            }
            return false;
        },
    };
    return w;
}

function startInstall(node, w, m) {
    const row = (w.rows[m.name] = w.rows[m.name] || {});
    row.confirmUntil = 0;
    row.busy = true;
    row.pct = 0;
    row.error = "";
    const off = m.kind === "tae" ? null : onProgress(m.name, (done, total, phase) => {
        if (phase === "verify" || phase === "convert") row.pct = 99.9;
        else if (total) row.pct = Math.min(99, done / total * 100);
        node.setDirtyCanvas(true, false);
    });
    const job = m.kind === "tae" ? installTae(m.tae || m.name) : installModel(m.name);
    job.then(() => {
        row.busy = false;
        refreshModelLists();
        refresh(node, true);
    }).catch((e) => {
        row.busy = false;
        row.error = "download failed: " + String((e && e.message) || e).split("\n")[0].slice(0, 160);
        relayout(node, w);
    }).finally(() => { if (off) off(); node.setDirtyCanvas(true, true); });
    node.setDirtyCanvas(true, true);
}

/* ------------------------------------------------------------ keeping it current */

function listWidget(node) {
    return (node.widgets || []).find((x) => x && x.name === WIDGET_NAME) || null;
}

function relayout(node, w) {
    // grow to what the node needs (a saved node already has its room: no double growth on load),
    // give back what a shorter list stops using -- never below the node's own minimum
    const h = w.rowsHeight();
    const old = w._h || 0;
    w._h = h;
    if (node.size && h !== old) {
        let need = 0;
        try { need = node.computeSize ? node.computeSize()[1] : 0; } catch (e) { need = 0; }
        if (h > old) node.size[1] = Math.max(node.size[1], need);
        else node.size[1] = Math.max(need, 80, node.size[1] - (old - h));
    }
    node.setDirtyCanvas(true, true);
}

async function refresh(node, force) {
    const w = listWidget(node);
    if (!w || !node.graph) return;
    const { items, hidden } = listFor(node, node.graph);
    const sig = JSON.stringify(items.map((x) => (x.kind || "") + "|" + x.name + "|" + (x.page || "")));
    const now = Date.now();
    w.hiddenCount = hidden;
    if (!force && sig === w.sig && now - w.askedAt < ASK_EVERY_MS) return;
    w.sig = sig;
    w.askedAt = now;
    try {
        const models = await lookup(items);
        const byName = new Map(items.map((x) => [baseName(x.name), x]));
        for (const m of models) {
            const it = byName.get(m.name);
            if (it) { m.by = it.by; m.mine = !!it.mine; }
            if (isDownloading(m.name)) (w.rows[m.name] = w.rows[m.name] || {}).busy = true;
        }
        w.models = models;
        w.error = "";
    } catch (e) {
        w.error = "the server did not answer the model lookup";
    }
    relayout(node, w);
}

const _live = new Set();
let _timer = null;
function watch(node) {
    _live.add(node);
    if (_timer) return;
    _timer = setInterval(() => {
        for (const n of Array.from(_live)) {
            if (!n.graph) { _live.delete(n); continue; }
            refresh(n, false);
        }
        if (!_live.size) { clearInterval(_timer); _timer = null; }
    }, POLL_MS);
}

/** The node's own custom widgets: the colour row (the Note's) and the list. Idempotent. */
export function ensureList(node) {
    if (typeof node.addCustomWidget !== "function") return null;
    if (!(node.widgets || []).some((x) => x && x.name === "$ph_note_bar")) {
        const bar = node.addCustomWidget(makeBarWidget());
        if (bar) bar._node = node;
    }
    let w = listWidget(node);
    if (!w) {
        w = node.addCustomWidget(makeListWidget());
        if (w) { w._node = node; w._h = 0; }
    }
    if (w) { relayout(node, w); refresh(node, true); watch(node); }
    return w;
}

onInstalled(() => { for (const n of _live) refresh(n, true); });

app.registerExtension({
    name: "polyhedron.model_list",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === NOTE_TYPE) {
            // v1269 kept the list on the Note behind a right-click; v1270 moved it into its own node -- a note
            // saved by v1269 drops the switch once (the note stays a note)
            const cfgNote = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const r = cfgNote ? cfgNote.apply(this, arguments) : undefined;
                if (this.properties && this.properties[PROP_V1269]) delete this.properties[PROP_V1269];
                return r;
            };
            return;
        }
        if (nodeData.name !== NODE_TYPE) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = created ? created.apply(this, arguments) : undefined;
            const node = this;
            if (!this.size || this.size[0] < 460) this.size = [520, Math.max(300, (this.size && this.size[1]) || 0)];
            setTimeout(() => { try { ensureList(node); } catch (e) { /* never break the canvas */ } }, 0);
            return r;
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            const node = this;
            setTimeout(() => { try { ensureList(node); } catch (e) { /* never break a load */ } }, 0);
            return r;
        };
    },
});

export { CONFIRM_BYTES, CONFIRM_MS, fmtBytes };

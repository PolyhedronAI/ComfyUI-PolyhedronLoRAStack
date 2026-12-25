// Polyhedron Film Emulsion (v1569, v1570, v1575 clumping, v1576 profile + development) -- the browser half: a preset carries the whole stock (format, grain size,
// grain, size variation, colour grain, resolution, scan, halation, film), so the fields JUMP to it and grey out with their values readable
// (Frank's rule); "custom" frees them. PRESETS / FIELDS are copies of nodes/ph_film_emulsion.py -- guard test_v1569
// holds them equal.
import { app } from "../../scripts/app.js";

export const P_CUSTOM = "custom (your settings)";
export const FIELDS = ["format", "grain_um", "grain", "size_variation", "colour_grain", "resolution_lpmm", "scan_um", "halation", "film", "clumping"];
export const PRESETS = {"slide 400 - 1982 press print (matched)": {"format": "35 mm (36 x 24)", "grain_um": 3.8, "grain": 0.11, "size_variation": 0.4, "colour_grain": 0.055, "resolution_lpmm": 17.0, "scan_um": 8.0, "halation": 0.3, "film": "colour", "clumping": 0.0}, "slide 100 - clean": {"format": "35 mm (36 x 24)", "grain_um": 3.0, "grain": 0.05, "size_variation": 0.35, "colour_grain": 0.05, "resolution_lpmm": 30.0, "scan_um": 8.0, "halation": 0.2, "film": "colour", "clumping": 0.0}, "slide 1600 - pushed": {"format": "35 mm (36 x 24)", "grain_um": 6.5, "grain": 0.14, "size_variation": 0.5, "colour_grain": 0.05, "resolution_lpmm": 9.0, "scan_um": 12.0, "halation": 0.4, "film": "colour", "clumping": 0.0}, "medium format 6 x 6 - slide 100": {"format": "6 x 6 (56 x 56)", "grain_um": 3.0, "grain": 0.05, "size_variation": 0.35, "colour_grain": 0.05, "resolution_lpmm": 35.0, "scan_um": 8.0, "halation": 0.2, "film": "colour", "clumping": 0.0}, "16 mm reversal": {"format": "16 mm (10.3 x 7.5)", "grain_um": 8.0, "grain": 0.06, "size_variation": 0.4, "colour_grain": 0.08, "resolution_lpmm": 45.0, "scan_um": 8.0, "halation": 0.3, "film": "colour", "clumping": 0.0}, "super 8 home movie": {"format": "super 8 (5.8 x 4.0)", "grain_um": 9.0, "grain": 0.07, "size_variation": 0.45, "colour_grain": 0.1, "resolution_lpmm": 35.0, "scan_um": 8.0, "halation": 0.35, "film": "colour", "clumping": 0.0}, "B&W 400 - press": {"format": "35 mm (36 x 24)", "grain_um": 5.0, "grain": 0.12, "size_variation": 0.5, "colour_grain": 0.0, "resolution_lpmm": 14.0, "scan_um": 9.0, "halation": 0.15, "film": "black and white", "clumping": 0.0}, "B&W 100 - fine": {"format": "35 mm (36 x 24)", "grain_um": 3.0, "grain": 0.06, "size_variation": 0.35, "colour_grain": 0.0, "resolution_lpmm": 35.0, "scan_um": 7.0, "halation": 0.1, "film": "black and white", "clumping": 0.0}, "Kodak Tri-X 400 (B&W, datasheet rms 17)": {"format": "35 mm (36 x 24)", "grain_um": 4.5, "grain": 0.0059, "size_variation": 0.5, "colour_grain": 0.0, "resolution_lpmm": 30.0, "scan_um": 6.0, "halation": 0.1, "film": "black and white", "clumping": 0.15}, "Kodak T-Max 100 (B&W, rms 8)": {"format": "35 mm (36 x 24)", "grain_um": 2.6, "grain": 0.0101, "size_variation": 0.3, "colour_grain": 0.0, "resolution_lpmm": 45.0, "scan_um": 6.0, "halation": 0.1, "film": "black and white", "clumping": 0.0}, "Kodak T-Max 400 (B&W, rms 10)": {"format": "35 mm (36 x 24)", "grain_um": 3.4, "grain": 0.0101, "size_variation": 0.3, "colour_grain": 0.0, "resolution_lpmm": 35.0, "scan_um": 6.0, "halation": 0.1, "film": "black and white", "clumping": 0.0}, "Kodak T-Max P3200 (B&W, rms 18)": {"format": "35 mm (36 x 24)", "grain_um": 5.5, "grain": 0.0026, "size_variation": 0.45, "colour_grain": 0.0, "resolution_lpmm": 22.0, "scan_um": 6.0, "halation": 0.1, "film": "black and white", "clumping": 0.3}, "Kodak Double-X 5222 (B&W cine, rms 14)": {"format": "super 35 (24.9 x 18.7)", "grain_um": 4.2, "grain": 0.0044, "size_variation": 0.5, "colour_grain": 0.0, "resolution_lpmm": 28.0, "scan_um": 6.0, "halation": 0.1, "film": "black and white", "clumping": 0.15}, "Agfa APX 100 (B&W, rms 9)": {"format": "35 mm (36 x 24)", "grain_um": 2.8, "grain": 0.0066, "size_variation": 0.45, "colour_grain": 0.0, "resolution_lpmm": 40.0, "scan_um": 6.0, "halation": 0.1, "film": "black and white", "clumping": 0.05}, "Kodachrome 64 (slide, rms 10)": {"format": "35 mm (36 x 24)", "grain_um": 3.0, "grain": 0.008, "size_variation": 0.4, "colour_grain": 0.05, "resolution_lpmm": 40.0, "scan_um": 6.0, "halation": 0.15, "film": "colour", "clumping": 0.05}, "Kodak Ektachrome 100 (slide, rms 11)": {"format": "35 mm (36 x 24)", "grain_um": 3.1, "grain": 0.011, "size_variation": 0.4, "colour_grain": 0.06, "resolution_lpmm": 38.0, "scan_um": 6.0, "halation": 0.25, "film": "colour", "clumping": 0.0}, "Fuji Velvia 50 (slide, rms 9)": {"format": "35 mm (36 x 24)", "grain_um": 2.6, "grain": 0.013, "size_variation": 0.35, "colour_grain": 0.05, "resolution_lpmm": 45.0, "scan_um": 6.0, "halation": 0.2, "film": "colour", "clumping": 0.0}, "Fuji Provia 100F (slide, rms 9)": {"format": "35 mm (36 x 24)", "grain_um": 2.6, "grain": 0.013, "size_variation": 0.35, "colour_grain": 0.05, "resolution_lpmm": 42.0, "scan_um": 6.0, "halation": 0.2, "film": "colour", "clumping": 0.0}, "Fuji Provia 400F (slide, rms 13)": {"format": "35 mm (36 x 24)", "grain_um": 3.6, "grain": 0.0097, "size_variation": 0.4, "colour_grain": 0.07, "resolution_lpmm": 32.0, "scan_um": 6.0, "halation": 0.25, "film": "colour", "clumping": 0.05}, "Kodachrome 40 super 8 (reversal, rms 9)": {"format": "super 8 (5.8 x 4.0)", "grain_um": 3.0, "grain": 0.0064, "size_variation": 0.4, "colour_grain": 0.05, "resolution_lpmm": 50.0, "scan_um": 6.0, "halation": 0.15, "film": "colour", "clumping": 0.05}};
const MARK = "  - ";
const W = (node, name) => (node.widgets || []).find((w) => w.name === name);

// v1279: a disabled widget is drawn WITHOUT its value by the frontend -- the same helper in every preset node
// (guard test_v1279 holds the copies byte-equal).
function plsShowLockedValue(w, locked) {
    if (locked) {
        Object.defineProperty(w, "_displayValue", { configurable: true, get() {
            const v = this.value;
            if (v == null) return "";
            if (typeof v !== "number") return String(v);
            let p = this.options && this.options.precision;
            if (p == null) { const st = String((this.options && (this.options.round ?? this.options.step2 ?? this.options.step)) ?? ""); p = st.includes(".") ? st.split(".")[1].length : (Number.isInteger(v) ? 0 : 2); }
            return Number(v).toFixed(Math.max(0, Math.min(6, p | 0)));
        } });
    } else if (Object.prototype.hasOwnProperty.call(w, "_displayValue")) delete w._displayValue;
}
export const PROFILE_FIELDS = ["grain_um", "grain", "size_variation", "clumping", "colour_grain", "scan_um", "film"];
export const DEV_STANDARD = "standard (as the stock)";

function lockList(node, list, locked, why) {
    for (const f of list) {
        const w = W(node, f);
        if (!w) continue;
        if (w._plsBase === undefined) w._plsBase = w.label != null ? w.label : w.name;
        w.disabled = !!locked;
        w.label = locked ? w._plsBase + MARK + why : w._plsBase;
        plsShowLockedValue(w, !!locked);
    }
}
export function lockFields(node, locked, why) {
    lockList(node, FIELDS, locked, why);
    node.setDirtyCanvas?.(true, true);
}

// v1576: a grain profile takes the grain fields (its fitted values, fetched from the backend); the development works
// ON TOP of what the fields show (the report lists the rendered values) -- the fields are never changed by it, so
// switching to custom never applies it twice.
async function fetchProfile(name) {
    try {
        const r = await fetch("/uls/grain/profile?name=" + encodeURIComponent(name));
        if (!r.ok) return null;
        return await r.json();
    } catch (e) { return null; }
}

export async function applyPreset(node) {
    const p = (W(node, "preset") || {}).value;
    const dev = (W(node, "development") || {}).value;
    const prof = (W(node, "grain_profile") || {}).value;
    const devNote = dev && dev !== DEV_STANDARD ? " \u00b7 " + dev.split(" (")[0] + " on top" : "";
    const rec = PRESETS[p];
    if (rec) {
        for (const f of FIELDS) {
            const w = W(node, f);
            if (w && Object.prototype.hasOwnProperty.call(rec, f)) w.value = rec[f];
        }
        lockList(node, FIELDS, true, "preset" + devNote);
    } else {
        lockList(node, FIELDS, false, "");
    }
    if (prof && prof !== "none") {
        const info = await fetchProfile(prof);
        const fit = info && info.fit;
        if (fit) {
            for (const f of PROFILE_FIELDS) {
                const w = W(node, f);
                if (w && Object.prototype.hasOwnProperty.call(fit, f)) w.value = fit[f];
            }
        }
        lockList(node, PROFILE_FIELDS, true, (fit ? "profile" : "profile (fitted at the first run)") + devNote);
    }
    node.setDirtyCanvas?.(true, true);
}

// v1621: a grain file -- a scanned plate, an analogue photo or a short film scan -- dropped on the node or picked
// with the button is measured into a grain profile (POST /uls/grain/import), saved in the user's grain_profiles
// and chosen at once. The format the measurement assumes is the node's `format`; the name is the file's.
const GRAIN_FILE_EXT = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp", ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"];
export const IMPORT_LABEL = "\u21e7 import grain file (whole frame, no crop -- or drop it here)";

function grainToast(severity, summary, detail) {
    try { app.extensionManager.toast.add({ severity, summary, detail, life: severity === "error" ? 9000 : 6000 }); }
    catch (e) { /* headless */ }
}

export function isGrainFile(name) {
    const n = String(name || "").toLowerCase();
    return GRAIN_FILE_EXT.some((e) => n.endsWith(e));
}

export async function importGrainFile(node, file) {
    if (!file || !isGrainFile(file.name)) {
        grainToast("warn", "Film Emulsion", "Not a picture or video: " + (file && file.name));
        return null;
    }
    const btn = node._plsImportBtn;
    const fmt = (W(node, "format") || {}).value || "";
    const fd = new FormData();
    fd.append("name", String(file.name).replace(/\.[^.]+$/, ""));
    fd.append("format", fmt);
    fd.append("mode", "auto");
    fd.append("file", file, file.name);
    if (btn) btn.label = "\u23f3 measuring " + file.name + " ...";
    grainToast("info", "Film Emulsion", "Measuring " + file.name + " as a whole " + fmt + " frame -- the console shows the progress.");
    node.setDirtyCanvas?.(true, true);
    try {
        const r = await fetch("/uls/grain/import", { method: "POST", body: fd });
        const j = await r.json().catch(() => ({ ok: false, error: "HTTP " + r.status }));
        if (!j.ok) { grainToast("error", "Grain import failed", j.error || "unknown"); return null; }
        const w = W(node, "grain_profile");
        if (w) {
            const vals = (w.options && w.options.values) || [];
            if (!vals.includes(j.name)) {
                const rest = vals.filter((v) => v !== "none").concat([j.name]).sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase()));
                w.options.values = ["none"].concat(rest);
            }
            w.value = j.name;
        }
        grainToast("success", "Grain profile " + j.name + (j.bw ? " (B&W)" : " (colour)"),
                   "Saved in ComfyUI/user/polyhedron/grain_profiles and chosen. " + String(j.report || "").split("\n").slice(1, 3).join(" / "));
        await applyPreset(node);
        return j.name;
    } catch (e) {
        grainToast("error", "Grain import failed", String(e));
        return null;
    } finally {
        if (btn) btn.label = IMPORT_LABEL;
        node.setDirtyCanvas?.(true, true);
    }
}

function pickGrainFile(node) {
    const inp = document.createElement("input");
    inp.type = "file";
    inp.accept = GRAIN_FILE_EXT.join(",");
    inp.style.display = "none";
    inp.onchange = () => { const f = inp.files && inp.files[0]; inp.remove(); if (f) importGrainFile(node, f); };
    document.body.appendChild(inp);
    inp.click();
}

app.registerExtension({
    name: "polyhedron.film.emulsion",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "ULSFilmEmulsion") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            const node = this;
            for (const name of ["preset", "development", "grain_profile"]) {
                const w = W(node, name);
                if (!w) continue;
                const prev = w.callback;
                w.callback = function () {
                    const ret = prev ? prev.apply(this, arguments) : undefined;
                    try { applyPreset(node); } catch (e) { /* view only */ }
                    return ret;
                };
            }
            const btn = node.addWidget("button", IMPORT_LABEL, null, () => pickGrainFile(node));
            btn.serialize = false;                        // a button: no value in the workflow (widget order kept)
            node._plsImportBtn = btn;
            setTimeout(() => { try { applyPreset(node); } catch (e) { /* view only */ } }, 0);
        };
        const onDragOver = nodeType.prototype.onDragOver;
        nodeType.prototype.onDragOver = function (e) {
            const items = e && e.dataTransfer && e.dataTransfer.items;
            if (items && items.length && items[0].kind === "file") return true;
            return onDragOver ? onDragOver.apply(this, arguments) : false;
        };
        const onDragDrop = nodeType.prototype.onDragDrop;
        nodeType.prototype.onDragDrop = function (e) {
            const f = e && e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
            if (f && isGrainFile(f.name)) { importGrainFile(this, f); return true; }
            return onDragDrop ? onDragDrop.apply(this, arguments) : false;
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            onConfigure?.apply(this, arguments);
            const node = this;
            setTimeout(() => { try { applyPreset(node); } catch (e) { /* view only */ } }, 0);
        };
    },
});

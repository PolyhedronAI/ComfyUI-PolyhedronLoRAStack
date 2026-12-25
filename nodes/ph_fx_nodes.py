"""
Polyhedron FX -- the nodes of the FX family (v1230 FX Dither; v1231 FX Temporal, FX Animate; v1232 FX Look; v1233 FX Glitch; v1234 FX Audio Tracks).

FX Dither: any picture or batch through 37 dithers (15 error diffusions, 12 ordered + 2 noise
threshold maps, 7 halftone screens incl. a custom shape) onto a palette, with an in-node live
preview (web/js/ph_fx.js mirrors nodes/ph_fx_core.py op for op) and presets that override every
setting (the widgets jump and grey out; "custom" frees them). Time is built in: with loop_frames
set, frame N equals frame 0 by construction.
"""
import os
import uuid

import numpy as np

from . import ph_fx_core as FX

USER_PREFIX = "my: "
PREVIEW_MAX_EDGE = 768
UI_KEY = "ph_fx"


# ----------------------------------------------------------------------------- your own presets

def user_dir():
    """ComfyUI's user directory (survives pack updates); <base>/user as the fallback."""
    try:
        import folder_paths
        fn = getattr(folder_paths, "get_user_directory", None)
        if callable(fn):
            return fn()
        return os.path.join(getattr(folder_paths, "base_path", "."), "user")
    except Exception:
        return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "user")


KINDS = {"dither": (FX.sanitize, "polyhedron_fx_presets.json"),
         "temporal": (FX.t_sanitize, "polyhedron_fx_temporal_presets.json"),
         "look": (FX.l_sanitize, "polyhedron_fx_look_presets.json"),
         "glitch": (FX.g_sanitize, "polyhedron_fx_glitch_presets.json"),
         "screen": (FX.s_sanitize, "polyhedron_fx_screen_presets.json"),
         "film": (FX.f_sanitize, "polyhedron_fx_film_presets.json")}


def _kind(kind):
    return KINDS.get(kind, KINDS["dither"])


def _read_all(kind):
    import json
    try:
        with open(os.path.join(user_dir(), _kind(kind)[1]), "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def load_user_presets(kind="dither"):
    san = _kind(kind)[0]
    out = {}
    for name, rec in _read_all(kind).items():
        if isinstance(name, str) and name.startswith(USER_PREFIX) and isinstance(rec, dict):
            out[name] = san(rec)
    return out


def user_preset_names(kind="dither"):
    return sorted(load_user_presets(kind).keys())


def safe_name(name, fallback="preset"):
    return "".join(ch for ch in str(name or "").strip() if ch.isalnum() or ch in "-_ ").strip()[:60] or fallback


def _write_user_presets(cur, kind="dither"):
    import json
    os.makedirs(user_dir(), exist_ok=True)
    with open(os.path.join(user_dir(), _kind(kind)[1]), "w", encoding="utf-8") as f:
        json.dump(cur, f, indent=1, sort_keys=True)


def save_user_preset(name, settings, kind="dither"):
    if not isinstance(settings, dict):
        raise ValueError("no settings")
    full = USER_PREFIX + safe_name(name)
    cur = load_user_presets(kind)
    cur[full] = _kind(kind)[0](settings)
    _write_user_presets(cur, kind)
    return full


def delete_user_preset(full, kind="dither"):
    cur = load_user_presets(kind)
    if full not in cur:
        return False
    del cur[full]
    _write_user_presets(cur, kind)
    return True


async def handle_presets(request):
    """GET ?kind=dither|temporal -> {presets}; POST {kind, action: save|delete, name, settings} -> the same."""
    from aiohttp import web
    try:
        if request.method == "POST":
            body = await request.json()
            act = (body or {}).get("action")
            kind = str((body or {}).get("kind") or "dither")
            if act == "save":
                full = save_user_preset(body.get("name"), body.get("settings"), kind)
                return web.json_response({"ok": True, "name": full, "presets": load_user_presets(kind)})
            if act == "delete":
                ok = delete_user_preset(str(body.get("name") or ""), kind)
                return web.json_response({"ok": ok, "presets": load_user_presets(kind)})
            return web.json_response({"ok": False, "error": "unknown action"})
        kind = str(request.query.get("kind") or "dither")
        return web.json_response({"ok": True, "presets": load_user_presets(kind)})
    except Exception as e:
        return web.json_response({"ok": False, "error": "%s" % e})


async def handle_profile_preview(request):
    """v1612: GET ?name=&w=&h=&seed=&lines=&scratches=&specks_light=&specks_dark=&mix=&wl=&ws=&wd=&freq=&lw= -> the first 121
    frames of a measured defect profile as one PNG (red = light marks, green = dark marks, 11 per row; header
    X-PLS-Columns). The FX Film pane lays them on its picture -- the same marks the run lays on."""
    import asyncio
    from aiohttp import web
    from . import ph_userdata as _UD
    from . import ph_film_defects as _FD
    q = request.query
    try:
        path = _UD.defect_profile_path(str(q.get("name") or ""))
        if not path:
            return web.json_response({"ok": False, "error": "profile not found"}, status=404)
        w = int(np.clip(int(q.get("w", 320)), 16, 640))
        h = int(np.clip(int(q.get("h", 240)), 16, 640))
        pol = {k: str(q.get(k, "auto")) for k in ("lines", "scratches", "specks_light", "specks_dark")}
        pol = {k: (v if v in _FD.PROFILE_POLARITIES else "auto") for k, v in pol.items()}
        w8 = {"lines": float(q.get("wl", 1.0)), "scratches": float(q.get("ws", 1.0)),
              "specks_light": float(q.get("wd", 1.0)), "specks_dark": float(q.get("wd", 1.0))}
        prof = _FD.load_profile(path)["profile"]
        png, cols = await asyncio.get_running_loop().run_in_executor(
            None, _FD.profile_preview_png, prof, int(q.get("seed", 0)), w, h, pol, float(q.get("mix", 0.5)), w8,
            float(q.get("freq", 1.0)), float(q.get("lw", 1.0)))
        return web.Response(body=png, content_type="image/png", headers={"X-PLS-Columns": str(cols),
                                                                         "X-PLS-Frames": str(_FD.PREVIEW_FRAMES)})
    except Exception as e:
        return web.json_response({"ok": False, "error": "%s" % e}, status=500)


async def handle_recipe_preview(request):
    """v1629: POST {picks: the Defect Bank's selection, or name: a saved recipe, w, h, seed, damage, size, lw, loop} -> the
    first frames of the recipe's damage as one PNG, as handle_profile_preview sends a profile's."""
    import asyncio
    import json
    from aiohttp import web
    from . import ph_film_recipe as _RC
    try:
        q = await request.json()
        w, h = (int(np.clip(int(q.get(k, d)), 16, 640)) for k, d in (("w", 320), ("h", 240)))

        def make():
            bank = _RC.bank_of(name=str(q["name"])) if q.get("name") else _RC.bank_of(text=q.get("picks"))
            if bank is None:
                raise ValueError("no recipe of that name")
            if not bank["pieces"]:
                raise ValueError("nothing is picked in the Defect Bank and the starter set is not in the library")
            if q.get("vary"):                                  # v1691: [seed, amount]
                bank = _RC.varied(bank, int(q["vary"][0]), int(q.get("vary_base", q.get("seed", 0))), float(q["vary"][1]))
            return _RC.preview_png(bank, int(q.get("seed", 0)), w, h, float(np.clip(float(q.get("damage", 1.0)), 0, 4)),
                                   float(np.clip(float(q.get("size", 1.0)), 0.1, 4)), float(np.clip(float(q.get("lw", 1.0)), 0.1, 2)),
                                   int(np.clip(int(q.get("loop", 0)), 0, 4096)), blend=str(q.get("blend") or _RC.AS_FOUND), extra=True)
        png, cols, n, info = await asyncio.get_running_loop().run_in_executor(None, make)
        # v1655: the second sheet (light leaks, frame window) and the slips -- the pane shows what the run lays after the marks
        return web.Response(body=png, content_type="image/png", headers={"X-PLS-Columns": str(cols), "X-PLS-Frames": str(n),
                                                                         "X-PLS-Extra": json.dumps(info, separators=(",", ":"))})
    except Exception as e:
        return web.json_response({"ok": False, "error": "%s" % e}, status=400)


def register_fx_routes():
    """/pls/fx/presets, bare and under /api, as every pack route."""
    try:
        from server import PromptServer
        app = PromptServer.instance.app
    except Exception as e:
        print("[PLS] fx routes not registered: %s" % e)
        return 0
    n = 0
    for method in ("GET", "POST"):
        for p in ("/pls/fx/presets", "/api/pls/fx/presets"):
            try:
                app.router.add_route(method, p, handle_presets)
                n += 1
            except Exception as e:
                print("[PLS] could not add route %s %s: %s" % (method, p, e))
    for p in ("/pls/fx/recipe_preview", "/api/pls/fx/recipe_preview"):      # v1629
        try:
            app.router.add_route("POST", p, handle_recipe_preview)
            n += 1
        except Exception as e:
            print("[PLS] could not add route POST %s: %s" % (p, e))
    for p in ("/pls/fx/profile_preview", "/api/pls/fx/profile_preview"):
        try:
            app.router.add_route("GET", p, handle_profile_preview)
            n += 1
        except Exception as e:
            print("[PLS] could not add route GET %s: %s" % (p, e))
    return n


def settings_for(preset, widgets, user=None, kind="dither"):
    """A preset overrides EVERY setting; 'custom' takes the widgets. -> (settings, label)."""
    table = {"dither": FX.PRESETS, "temporal": FX.T_PRESETS, "look": FX.L_PRESETS, "glitch": FX.G_PRESETS,
             "screen": FX.S_PRESETS, "film": FX.F_PRESETS}.get(kind, FX.PRESETS)
    san = _kind(kind)[0]
    if preset in table:
        return dict(table[preset]), "preset '%s'" % preset
    user = load_user_presets(kind) if user is None else user
    if preset in user:
        return dict(user[preset]), "your preset '%s'" % preset
    return san(widgets), "custom"


# ----------------------------------------------------------------------------- the node

def _preview_size(w, h, max_edge=PREVIEW_MAX_EDGE):
    m = max(w, h)
    if m <= max_edge:
        return w, h
    s = float(max_edge) / float(m)
    return max(1, int(w * s + 0.5)), max(1, int(h * s + 0.5))


def _to_np(image):
    return image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image, dtype=np.float32)


def mask_frames(mask, h, w):
    """MASK (k, H, W) or (H, W) -> float64 (k, h, w) at the picture's size (bilinear when it differs); None -> None."""
    if mask is None:
        return None
    m = _to_np(mask).astype(np.float64)
    if m.ndim == 2:
        m = m[None]
    if m.ndim == 4:
        m = m[..., 0]
    if m.shape[1] != h or m.shape[2] != w:
        try:
            import torch
            import torch.nn.functional as F
            t = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[:, None]
            m = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[:, 0].numpy().astype(np.float64)
        except Exception:
            ys = (np.arange(h) * m.shape[1] // h)
            xs = (np.arange(w) * m.shape[2] // w)
            m = m[:, ys][:, :, xs]
    return np.clip(m, 0.0, 1.0)


def masked(src, out, mk, i):
    """out inside the mask of frame i (a shorter batch cycles), src outside; no mask: out."""
    if mk is None:
        return out
    return FX.mask_mix(src, out, mk[i % mk.shape[0]])


def mask_preview_item(item, mk):
    """The pane mixes its live preview with the run's mask (frame 0) -- a grey PNG next to the picture."""
    if mk is None or not item.get("filename"):
        return
    m0 = mk[0]
    p = make_preview(np.repeat(m0[..., None], 3, axis=2), UI_KEY + "_mask")
    if p.get("filename"):
        item["mask"] = p
        item["mask_frames"] = int(mk.shape[0])


def make_preview(frame_rgb, tag):
    """Write a downscaled PNG of one frame into ComfyUI's temp dir -> the ui entry the frontend
    loads via /view. Degrades honestly: on failure the entry carries 'error' and no filename."""
    try:
        import folder_paths
        from PIL import Image as PILImage
        arr = np.clip(np.asarray(frame_rgb, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        pw, ph = _preview_size(w, h)
        img = PILImage.fromarray(arr[..., :3])
        if (pw, ph) != (w, h):
            img = img.resize((pw, ph), PILImage.LANCZOS)
        fname = "%s_%s.png" % (tag, uuid.uuid4().hex[:12])
        tmp = folder_paths.get_temp_directory()
        os.makedirs(tmp, exist_ok=True)      # headless runs have no server to create it
        img.save(os.path.join(tmp, fname))
        return {"filename": fname, "subfolder": "", "type": "temp", "width": pw, "height": ph,
                "src_width": w, "src_height": h}
    except Exception as e:
        print("[PLS] Polyhedron FX: preview failed: %r" % (e,))
        return {"error": str(e)}


class ULSFXDither:
    DESCRIPTION = (
        "Every numeric field doubles as a slider: click-drag it to scrub and watch the preview react. "
        "Dithers any picture or batch onto a palette: 15 error diffusions (Floyd-Steinberg to "
        "Stevenson-Arce), 12 ordered and 2 noise threshold maps (Bayer, clustered, blue noise, "
        "interleaved gradient, white noise, lines), 7 halftone screens (dot, line, cross, diamond, "
        "square, ring, your own shape from the shape input). Three colour modes: luma -> palette "
        "(depth levels onto the palette, the retro way), colour (nearest palette colour in Oklab) "
        "and rgb channels (each channel to depth levels, no palette). pixel_scale makes the grain "
        "independent of the resolution; the output keeps the input size. A preset overrides every "
        "setting (the fields jump and grey out; 'custom' frees them). With loop_frames set, "
        "everything that moves between frames repeats after that many frames -- frame N equals "
        "frame 0, a loop by construction."
    )

    @classmethod
    def INPUT_TYPES(cls):
        D = FX.DEFAULTS
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "A picture or a batch (video). Output keeps the size."}),
                "preset": (list(FX.PRESET_NAMES) + user_preset_names(), {"default": FX.P_CUSTOM,
                    "tooltip": "A whole recipe. The fields jump to its values and grey out; 'custom' frees them. "
                               "'my: ...' are the presets you saved above the preview."}),
                "algorithm": (list(FX.ALGORITHMS), {"default": D["algorithm"],
                    "tooltip": "ordered / noise: a fixed threshold map (calm in animation, patterned). halftone: a "
                               "printed screen with cell_size and angle. diffusion: error spread to the neighbours "
                               "(fine grain, organic; boils in animation, slower)."}),
                "pixel_scale": ("INT", {"default": D["pixel_scale"], "min": 1, "max": 64, "step": 1,
                    "tooltip": "The art grid: N source pixels become one dithered pixel (box average), scaled back "
                               "up without smoothing. 1 = the source resolution."}),
                "depth": ("INT", {"default": D["depth"], "min": 2, "max": 64, "step": 1,
                    "tooltip": "Tone levels per channel (luma / rgb modes). 2 = pure 1-bit dither; more levels "
                               "= more steps laid over the palette (a palette with fewer colours repeats them)."}),
                "strength": ("FLOAT", {"default": D["strength"], "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "How much of the in-between is dithered. 0 = plain threshold, 1 = full."}),
                "colour_mode": (list(FX.COLOUR_MODES), {"default": D["colour_mode"],
                    "tooltip": "luma -> palette: brightness to depth levels, each level a palette colour (dark to "
                               "light). colour (palette): nearest palette colour in Oklab, the dither spreads the "
                               "colour error. rgb channels: each channel on its own, no palette."}),
                "palette_source": (list(FX.PALETTE_SOURCES), {"default": D["palette_source"],
                    "tooltip": "duotone: colour_a (dark) -> colour_b (light). from image: the colours the first "
                               "frame needs most, as many as the count below. Or a classic machine set. A wired palette wins."}),
                "colour_a": ("STRING", {"default": D["colour_a"], "tooltip": "Duotone dark end, #RRGGBB."}),
                "colour_b": ("STRING", {"default": D["colour_b"], "tooltip": "Duotone light end, #RRGGBB."}),
                "colors": ("INT", {"default": D["colors"], "min": 2, "max": 256, "step": 1,
                    "tooltip": "For 'from image': how many colours to extract."}),
                "palette_shift": ("INT", {"default": D["palette_shift"], "min": -256, "max": 256, "step": 1,
                    "tooltip": "Cycles the palette: every level takes the colour N rows further on (wraps). "
                               "0 = as is. The hook for palette cycling."}),
                "brightness": ("FLOAT", {"default": D["brightness"], "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Before the dither: adds to every channel."}),
                "contrast": ("FLOAT", {"default": D["contrast"], "min": 0.0, "max": 4.0, "step": 0.01,
                    "tooltip": "Before the dither: around mid grey."}),
                "gamma": ("FLOAT", {"default": D["gamma"], "min": 0.1, "max": 4.0, "step": 0.01,
                    "tooltip": "Before the dither: > 1 lifts the midtones, < 1 darkens them."}),
                "cell_size": ("FLOAT", {"default": D["cell_size"], "min": 1.0, "max": 256.0, "step": 0.5,
                    "tooltip": "Halftone screens: the cell in art pixels."}),
                "angle": ("FLOAT", {"default": D["angle"], "min": -180.0, "max": 180.0, "step": 1.0,
                    "tooltip": "Halftone screens: the screen angle in degrees (45 = classic)."}),
                "pattern_seed": ("INT", {"default": D["pattern_seed"], "min": 0, "max": 2 ** 31 - 1, "step": 1,
                    "tooltip": "Noise maps (white noise, interleaved gradient): which pattern."}),
                "loop_frames": ("INT", {"default": D["loop_frames"], "min": 0, "max": 4096, "step": 1,
                    "tooltip": "The period of everything that moves (time_mode). Frame N equals frame 0 -- a loop "
                               "by construction. 0 = free-running (no loop)."}),
                "time_mode": (list(FX.TIME_MODES), {"default": D["time_mode"],
                    "tooltip": "still: the same map on every frame. shift pattern: the ordered map / screen walks "
                               "one step per frame (a full cell per loop). reseed noise: the noise map changes "
                               "every frame (the CRT flicker). Diffusion has no map and ignores this."}),
            },
            "optional": {
                "palette": ("PLS_PALETTE", {"tooltip": "Optional: a Palette node's colours. Wins over palette_source."}),
                "shape": ("IMAGE", {"tooltip": "Optional: the custom halftone shape (halftone: custom shape) -- a "
                                              "small picture, dark prints first; its centre square is used."}),
                "tracks": ("PH_TRACK", {"tooltip": "Optional: parameter tracks from FX Animate -- every "
                                                   "tracked value overrides its field frame by frame."}),
                "region": ("MASK", {"tooltip": "Optional: the effect only inside the region (white), the input outside. "
                                           "One mask or a batch (FX Region: one per frame; a shorter batch cycles). Named region, not mask: FX Look has a mask stage."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "apply"
    CATEGORY = "Polyhedron/FX"
    OUTPUT_NODE = False

    def apply(self, image, preset, palette=None, shape=None, tracks=None, region=None, **widgets):
        st, label = settings_for(preset, widgets)
        frames = _to_np(image)
        if frames.ndim == 3:
            frames = frames[None]
        n = int(frames.shape[0])
        first = frames[0][..., :3]
        mk = mask_frames(region, first.shape[0], first.shape[1])
        pal_u8, pal_label = FX.resolve_palette(st, first, palette)
        tile = None
        if shape is not None:
            try:
                tile = FX.tile_from_image(_to_np(shape)[0][..., :3], 32)
            except Exception as e:
                print("[PLS] Polyhedron FX: shape ignored: %r" % (e,))
        bar = None
        try:
            from comfy.utils import ProgressBar
            bar = ProgressBar(n)
        except Exception:
            pass
        outs = []
        info = None
        tracked = sorted((tracks or {}).get("tracks", {}).keys()) if isinstance(tracks, dict) else []
        pr = FxProgress("FX Dither", n)   # v1621: a console line at least every 10 s
        for i in range(n):
            sti = FX.apply_tracks(st, tracks, i) if tracked else st
            o, info = FX.render(frames[i][..., :3], sti, pal_u8, frame=i, tile=tile)
            outs.append(masked(frames[i][..., :3], o, mk, i))
            if bar is not None:
                bar.update(1)
            pr.tick(i)
        out = np.stack(outs, axis=0).astype(np.float32)
        try:
            import torch
            result = torch.from_numpy(out)
            if hasattr(image, "device"):
                result = result.to(image.device)
        except Exception:
            result = out
        kind = info.get("kind") if info else "?"
        grid = info.get("grid") if info else ("?", "?")
        report = ("Polyhedron FX Dither -- %s\n  algorithm: %s (%s), colour mode: %s\n  palette: %s (%d colours)"
                  "\n  art grid: %dx%d (pixel_scale %d), depth %d, strength %.2f\n  frames: %d, loop_frames %d, "
                  "time_mode %s" % (label, st["algorithm"], kind, st["colour_mode"], pal_label, len(pal_u8),
                                   grid[1], grid[0], st["pixel_scale"], st["depth"], st["strength"], n,
                                   st["loop_frames"], st["time_mode"]))
        if tracked:
            report += "\n  tracks: %s (%d frames)" % (", ".join(tracked), int(tracks.get("frames", 0)))
        if mk is not None:
            report += "\n  region: %d mask frame(s), the effect inside only" % mk.shape[0]
        print("[PLS] " + report.replace("\n", " |"))
        item = make_preview(first, UI_KEY)
        item["palette"] = FX.hex_list(pal_u8)
        item["palette_label"] = pal_label
        item["settings"] = st
        item["label"] = label
        item["frames"] = n
        item["kind"] = "dither"
        mask_preview_item(item, mk)
        if tile is not None:
            item["tile"] = [float("%.4f" % v) for v in tile.ravel().tolist()]
            item["tile_size"] = int(tile.shape[0])
        if shape is not None:
            item["shape"] = make_preview(_to_np(shape)[0][..., :3], UI_KEY + "_shape")
        if tracked:
            item["tracks"] = {"frames": int(tracks.get("frames", n)),
                              "tracks": {k: [float("%.5f" % v) for v in tracks["tracks"][k]] for k in tracked}}
        return {"ui": {UI_KEY: [item]}, "result": (result, report)}


class ULSFXTemporal:
    DESCRIPTION = (
        "Every numeric field doubles as a slider: click-drag it to scrub and watch the preview react. "
        "Temporal variation: a moving field laid over the picture before it is dithered -- grain, "
        "static, sparkle, a rolling scanline band, flicker, breathe, drifting value noise or three-octave "
        "turbulence (the 'dancing dither'). add moves the brightness, multiply the exposure. Everything that "
        "moves repeats after loop_frames frames: frame N equals frame 0, a loop by construction (0 = "
        "free-running). A still image in, a batch of loop_frames frames out; a batch in, one field per "
        "frame. A preset overrides every setting (the fields grey out; 'custom' frees them). Wire the "
        "output into FX Dither."
    )

    @classmethod
    def INPUT_TYPES(cls):
        D = FX.T_DEFAULTS
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "A picture (becomes loop_frames frames) or a batch (one field per frame)."}),
                "preset": (list(FX.T_PRESET_NAMES) + user_preset_names("temporal"), {"default": FX.P_CUSTOM,
                    "tooltip": "A whole recipe; the fields jump to it and grey out. 'custom' frees them."}),
                "pattern": (list(FX.PATTERNS), {"default": D["pattern"],
                    "tooltip": "grain: per-pixel noise, new every frame. static: coarse cells (scale/4 px). sparkle: "
                               "sparse bright pixels (density). scanroll: a dark band of `scale` px rolling down, one "
                               "pass per loop. flicker: the whole frame, a different value per frame. breathe: a "
                               "slow sine over the loop. drift: smooth noise of `scale` px drifting at `speed`. "
                               "turbulence: three octaves of drift -- the dancing dither."}),
                "amount": ("FLOAT", {"default": D["amount"], "min": 0.0, "max": 2.0, "step": 0.01,
                    "tooltip": "How strongly the field moves the picture (add: brightness units; multiply: exposure)."}),
                "scale": ("FLOAT", {"default": D["scale"], "min": 1.0, "max": 1024.0, "step": 1.0,
                    "tooltip": "Spatial size in pixels: the noise cell (drift, turbulence), the band (scanroll), "
                               "4x the static cell."}),
                "speed": ("FLOAT", {"default": D["speed"], "min": 0.0, "max": 64.0, "step": 0.1,
                    "tooltip": "Pixels per frame the noise drifts (drift, turbulence); free-running scanroll and "
                               "breathe use it too."}),
                "density": ("FLOAT", {"default": D["density"], "min": 0.0, "max": 1.0, "step": 0.005,
                    "tooltip": "sparkle: the share of pixels lit per frame."}),
                "loop_frames": ("INT", {"default": D["loop_frames"], "min": 0, "max": 4096, "step": 1,
                    "tooltip": "The period: frame N equals frame 0. A still image becomes this many frames "
                               "(0 -> 1 frame, free-running)."}),
                "pattern_seed": ("INT", {"default": D["pattern_seed"], "min": 0, "max": 2 ** 31 - 1, "step": 1,
                    "tooltip": "Which noise."}),
                "mode": (list(FX.T_MODES), {"default": D["mode"],
                    "tooltip": "add: brightness offset. multiply: exposure (keeps black black)."}),
            },
            "optional": {
                "tracks": ("PH_TRACK", {"tooltip": "Optional: parameter tracks from FX Animate -- amount, "
                                                   "scale, speed, density, pattern_seed frame by frame."}),
                "region": ("MASK", {"tooltip": "Optional: the effect only inside the region (white), the input outside. "
                                           "One mask or a batch (FX Region: one per frame; a shorter batch cycles). Named region, not mask: FX Look has a mask stage."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "apply"
    CATEGORY = "Polyhedron/FX"

    def apply(self, image, preset, tracks=None, region=None, **widgets):
        st, label = settings_for(preset, widgets, kind="temporal")
        tracked = sorted((tracks or {}).get("tracks", {}).keys()) if isinstance(tracks, dict) else []
        frames = _to_np(image)
        if frames.ndim == 3:
            frames = frames[None]
        n_in = int(frames.shape[0])
        mk = mask_frames(region, int(frames.shape[1]), int(frames.shape[2]))
        n = n_in if n_in > 1 else max(int(st["loop_frames"]), 1)
        bar = None
        try:
            from comfy.utils import ProgressBar
            bar = ProgressBar(n)
        except Exception:
            pass
        outs = []
        pr = FxProgress("FX Temporal", n)   # v1621: a console line at least every 10 s
        for i in range(n):
            src = frames[i if n_in > 1 else 0][..., :3]
            o, _ = FX.temporal_render(src, FX.apply_tracks(st, tracks, i) if tracked else st, frame=i)
            outs.append(masked(src, o, mk, i).astype(np.float32))
            if bar is not None:
                bar.update(1)
            pr.tick(i)
        out = np.stack(outs, axis=0)
        try:
            import torch
            result = torch.from_numpy(out)
            if hasattr(image, "device"):
                result = result.to(image.device)
        except Exception:
            result = out
        report = ("Polyhedron FX Temporal -- %s\n  pattern: %s, amount %.2f (%s), scale %.0f, speed %.1f\n  frames: %d "
                  "(%s), loop_frames %d" % (label, st["pattern"], st["amount"], st["mode"], st["scale"], st["speed"],
                                            n, "batch in" if n_in > 1 else "from a still", st["loop_frames"]))
        if tracked:
            report += "\n  tracks: %s (%d frames)" % (", ".join(tracked), int(tracks.get("frames", 0)))
        if mk is not None:
            report += "\n  region: %d mask frame(s), the effect inside only" % mk.shape[0]
        print("[PLS] " + report.replace("\n", " |"))
        item = make_preview(frames[0][..., :3], UI_KEY)
        item["settings"] = st
        item["label"] = label
        item["frames"] = n
        item["kind"] = "temporal"
        mask_preview_item(item, mk)
        if tracked:
            item["tracks"] = {"frames": int(tracks.get("frames", n)),
                              "tracks": {k: [float("%.5f" % v) for v in tracks["tracks"][k]] for k in tracked}}
        return {"ui": {UI_KEY: [item]}, "result": (result, report)}


class ULSFXLook:
    DESCRIPTION = (
        "Every numeric field doubles as a slider: click-drag it to scrub and watch the preview react. "
        "The look: one fixed chain, every stage off at 0 -- gradient map (luma onto colour_a -> "
        "colour_b), glow / halation (the bright part blurred and added back, halation tints it red), "
        "chromatic aberration (radial or linear), VHS (chroma bleed, a tracking band rolling through), "
        "CRT (scanlines, aperture mask), grain, vignette. The moving stages (tracking, grain) repeat after "
        "loop_frames frames; a still in becomes loop_frames frames when set. A preset overrides every "
        "setting; 'custom' frees them. Tracks from FX Animate drive any numeric field frame by frame."
    )

    @classmethod
    def INPUT_TYPES(cls):
        D = FX.L_DEFAULTS
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "A picture or a batch; the output keeps the size."}),
                "preset": (list(FX.L_PRESET_NAMES) + user_preset_names("look"), {"default": FX.P_CUSTOM,
                    "tooltip": "A whole recipe; the fields jump to it and grey out. 'custom' frees them."}),
                "gradient_amount": ("FLOAT", {"default": D["gradient_amount"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Gradient map: the luma laid onto colour_a (dark) -> colour_b (light), mixed in by this much."}),
                "colour_a": ("STRING", {"default": D["colour_a"], "tooltip": "Gradient map, dark end (#RRGGBB)."}),
                "colour_b": ("STRING", {"default": D["colour_b"], "tooltip": "Gradient map, light end (#RRGGBB)."}),
                "glow_threshold": ("FLOAT", {"default": D["glow_threshold"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Glow: luma above this glows."}),
                "glow_radius": ("FLOAT", {"default": D["glow_radius"], "min": 0.0, "max": 128.0, "step": 1.0,
                    "tooltip": "Glow: the blur radius in pixels (three box passes, near-gaussian)."}),
                "glow_amount": ("FLOAT", {"default": D["glow_amount"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Glow: how much of the blurred bright part is added back. 0 = off."}),
                "halation": ("FLOAT", {"default": D["halation"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Glow: tints the glow towards red, the film halation look."}),
                "aberration": ("FLOAT", {"default": D["aberration"], "min": 0.0, "max": 64.0, "step": 0.1,
                    "tooltip": "Chromatic aberration in pixels: red one way, blue the other. 0 = off."}),
                "aberration_mode": (list(FX.ABERRATION_MODES), {"default": D["aberration_mode"],
                    "tooltip": "radial: away from the centre (a lens). linear: along aberration_angle (a 3D split)."}),
                "aberration_angle": ("FLOAT", {"default": D["aberration_angle"], "min": -180.0, "max": 180.0, "step": 1.0,
                    "tooltip": "linear aberration: the direction in degrees."}),
                "bleed": ("FLOAT", {"default": D["bleed"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "VHS: the colour smeared sideways (up to 24 px), the luma stays sharp."}),
                "tracking": ("FLOAT", {"default": D["tracking"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "VHS: a band rolling through with torn rows and noise, one pass per loop."}),
                "scanlines": ("FLOAT", {"default": D["scanlines"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "CRT: dark lines every scanline_period pixels."}),
                "scanline_period": ("FLOAT", {"default": D["scanline_period"], "min": 1.0, "max": 64.0, "step": 0.5,
                    "tooltip": "CRT: the scanline spacing in pixels."}),
                "mask": ("FLOAT", {"default": D["mask"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "CRT: the aperture mask -- RGB triads across the columns."}),
                "grain": ("FLOAT", {"default": D["grain"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Film grain on the luma, new every frame (repeats after loop_frames)."}),
                "grain_size": ("FLOAT", {"default": D["grain_size"], "min": 1.0, "max": 16.0, "step": 1.0,
                    "tooltip": "Grain cell in pixels."}),
                "vignette": ("FLOAT", {"default": D["vignette"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Darkens towards the corners."}),
                "loop_frames": ("INT", {"default": D["loop_frames"], "min": 0, "max": 4096, "step": 1,
                    "tooltip": "The period of tracking and grain: frame N equals frame 0. A still becomes this many "
                               "frames (0 = one frame, free-running)."}),
                "pattern_seed": ("INT", {"default": D["pattern_seed"], "min": 0, "max": 2 ** 31 - 1, "step": 1,
                    "tooltip": "Which noise (tracking, grain)."}),
            },
            "optional": {
                "tracks": ("PH_TRACK", {"tooltip": "Optional: parameter tracks from FX Animate -- any numeric field "
                                                   "frame by frame."}),
                "region": ("MASK", {"tooltip": "Optional: the effect only inside the region (white), the input outside. "
                                           "One mask or a batch (FX Region: one per frame; a shorter batch cycles). Named region, not mask: FX Look has a mask stage."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "apply"
    CATEGORY = "Polyhedron/FX"

    def apply(self, image, preset, tracks=None, region=None, **widgets):
        st, label = settings_for(preset, widgets, kind="look")
        tracked = sorted((tracks or {}).get("tracks", {}).keys()) if isinstance(tracks, dict) else []
        frames = _to_np(image)
        if frames.ndim == 3:
            frames = frames[None]
        n_in = int(frames.shape[0])
        mk = mask_frames(region, int(frames.shape[1]), int(frames.shape[2]))
        n = n_in if n_in > 1 else max(int(st["loop_frames"]), 1)
        bar = None
        try:
            from comfy.utils import ProgressBar
            bar = ProgressBar(n)
        except Exception:
            pass
        outs = []
        pr = FxProgress("FX Look", n)   # v1621: a console line at least every 10 s
        for i in range(n):
            src = frames[i if n_in > 1 else 0][..., :3]
            o = FX.look_render(src, FX.apply_tracks(st, tracks, i) if tracked else st, frame=i)
            outs.append(masked(src, o, mk, i).astype(np.float32))
            if bar is not None:
                bar.update(1)
            pr.tick(i)
        out = np.stack(outs, axis=0)
        try:
            import torch
            result = torch.from_numpy(out)
            if hasattr(image, "device"):
                result = result.to(image.device)
        except Exception:
            result = out
        on = [k for k in FX.L_NUMERIC if k in ("gradient_amount", "glow_amount", "aberration", "bleed", "tracking",
                                                   "scanlines", "mask", "grain", "vignette") and float(st[k]) > 0.0]
        report = ("Polyhedron FX Look -- %s\n  stages on: %s\n  frames: %d (%s), loop_frames %d"
                  % (label, ", ".join(on) or "none (pass-through)", n, "batch in" if n_in > 1 else "from a still",
                     st["loop_frames"]))
        if tracked:
            report += "\n  tracks: %s (%d frames)" % (", ".join(tracked), int(tracks.get("frames", 0)))
        if mk is not None:
            report += "\n  region: %d mask frame(s), the effect inside only" % mk.shape[0]
        print("[PLS] " + report.replace("\n", " |"))
        item = make_preview(frames[0][..., :3], UI_KEY)
        item["settings"] = st
        item["label"] = label
        item["frames"] = n
        item["kind"] = "look"
        mask_preview_item(item, mk)
        if tracked:
            item["tracks"] = {"frames": int(tracks.get("frames", n)),
                              "tracks": {k: [float("%.5f" % v) for v in tracks["tracks"][k]] for k in tracked}}
        return {"ui": {UI_KEY: [item]}, "result": (result, report)}


class ULSFXAnimate:
    DESCRIPTION = (
        "Parameter tracks: up to four fields of an FX node run from a value to another over the "
        "frames, with an easing. ping-pong goes there and back (frame N equals frame 0), wrap runs from -> "
        "to exclusive and repeats (palette cycling: palette_shift 0 -> N over N frames). A still image in "
        "becomes `frames` frames; a batch in keeps its length (frames 0) or is trimmed / cycled to `frames`. "
        "Wire `tracks` into FX Dither (or FX Temporal) -- the tracked fields there are overridden frame by "
        "frame. Dither in/out: brightness -1 -> 0 (ease out) over the frames."
    )

    @classmethod
    def INPUT_TYPES(cls):
        params = ["none"] + list(FX.TRACK_PARAMS)
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "A picture (repeated `frames` times) or a batch."}),
                "frames": ("INT", {"default": 24, "min": 0, "max": 4096, "step": 1,
                    "tooltip": "How many frames the tracks span. 0 = the length of the batch (a still: 1)."}),
                "track1_param": (params, {"default": "none",
                    "tooltip": "The field this track drives (a field of the FX node the tracks are wired into)."}),
                "track1_from": ("FLOAT", {"default": 0.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value on frame 0."}),
                "track1_to": ("FLOAT", {"default": 1.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value on the last frame (ping-pong: the middle; wrap: never reached, the loop restarts)."}),
                "track1_ease": (list(FX.EASES), {"default": "linear",
                    "tooltip": "linear / ease in / ease out / ease in-out / hold (jumps at the middle) / ping-pong "
                               "(there and back, loops) / wrap (from -> to exclusive, loops: cycling)."}),
                "track2_param": (params, {"default": "none",
                    "tooltip": "The field this track drives (a field of the FX node the tracks are wired into)."}),
                "track2_from": ("FLOAT", {"default": 0.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value on frame 0."}),
                "track2_to": ("FLOAT", {"default": 1.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value on the last frame (ping-pong: the middle; wrap: never reached, the loop restarts)."}),
                "track2_ease": (list(FX.EASES), {"default": "linear",
                    "tooltip": "linear / ease in / ease out / ease in-out / hold (jumps at the middle) / ping-pong "
                               "(there and back, loops) / wrap (from -> to exclusive, loops: cycling)."}),
                "track3_param": (params, {"default": "none",
                    "tooltip": "The field this track drives (a field of the FX node the tracks are wired into)."}),
                "track3_from": ("FLOAT", {"default": 0.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value on frame 0."}),
                "track3_to": ("FLOAT", {"default": 1.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value on the last frame (ping-pong: the middle; wrap: never reached, the loop restarts)."}),
                "track3_ease": (list(FX.EASES), {"default": "linear",
                    "tooltip": "linear / ease in / ease out / ease in-out / hold (jumps at the middle) / ping-pong "
                               "(there and back, loops) / wrap (from -> to exclusive, loops: cycling)."}),
                "track4_param": (params, {"default": "none",
                    "tooltip": "The field this track drives (a field of the FX node the tracks are wired into)."}),
                "track4_from": ("FLOAT", {"default": 0.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value on frame 0."}),
                "track4_to": ("FLOAT", {"default": 1.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value on the last frame (ping-pong: the middle; wrap: never reached, the loop restarts)."}),
                "track4_ease": (list(FX.EASES), {"default": "linear",
                    "tooltip": "linear / ease in / ease out / ease in-out / hold (jumps at the middle) / ping-pong "
                               "(there and back, loops) / wrap (from -> to exclusive, loops: cycling)."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "PH_TRACK", "STRING")
    RETURN_NAMES = ("image", "tracks", "report")
    FUNCTION = "apply"
    CATEGORY = "Polyhedron/FX"

    def apply(self, image, frames, **w):
        src = _to_np(image)
        if src.ndim == 3:
            src = src[None]
        n_in = int(src.shape[0])
        n = int(frames) if int(frames) > 0 else n_in
        slots = [(w.get("track%d_param" % i, "none"), w.get("track%d_from" % i, 0.0), w.get("track%d_to" % i, 1.0),
                  w.get("track%d_ease" % i, "linear")) for i in (1, 2, 3, 4)]
        tracks = FX.make_tracks(n, slots)
        if n_in == 1:
            out = np.repeat(src[:1], n, axis=0)
        elif n == n_in:
            out = src
        else:
            out = src[np.arange(n) % n_in]
        try:
            import torch
            result = torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))
            if hasattr(image, "device"):
                result = result.to(image.device)
        except Exception:
            result = out
        names = sorted(tracks["tracks"].keys())
        report = ("Polyhedron FX Animate -- %d frames\n  tracks: %s" % (
            n, ", ".join("%s %s -> %s (%s)" % (p, a, b, e) for p, a, b, e in slots if p in names) or "none"))
        print("[PLS] " + report.replace("\n", " |"))
        item = {"kind": "animate", "frames": n, "tracks": {k: [float("%.5f" % v) for v in tracks["tracks"][k]]
                                                          for k in names}}
        return {"ui": {UI_KEY: [item]}, "result": (result, tracks, report)}


class ULSFXGlitch:
    DESCRIPTION = (
        "Every numeric field doubles as a slider: click-drag it to scrub and watch the preview react. "
        "The glitch: one fixed chain of damage, every stage off at 0 -- warp (wave, ripple, twirl), "
        "JPEG (8x8 DCT at jpeg_quality, a share of the blocks with a corrupted coefficient), block glitch "
        "(macroblocks copied from nearby), pixel sort (runs of bright pixels sorted along the line), wave "
        "(rows shifted by a sine), slices (bands torn sideways), bands (inverted), ASCII mosaic (cells to "
        "ramp glyphs). Everything random repeats after loop_frames frames: frame N equals frame 0. A still "
        "in becomes loop_frames frames when set. A preset overrides every setting; 'custom' frees them. "
        "Tracks from FX Animate drive any numeric field frame by frame."
    )

    @classmethod
    def INPUT_TYPES(cls):
        D = FX.G_DEFAULTS
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "A picture or a batch; the output keeps the size."}),
                "preset": (list(FX.G_PRESET_NAMES) + user_preset_names("glitch"), {"default": FX.P_CUSTOM,
                    "tooltip": "A whole recipe; the fields jump to it and grey out. 'custom' frees them."}),
                "warp_amount": ("FLOAT", {"default": D["warp_amount"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Warp strength (the displacement is amount x warp_scale / 2 pixels; twirl: up to 2 rad)."}),
                "warp_mode": (list(FX.WARP_MODES), {"default": D["warp_mode"],
                    "tooltip": "wave: rows swing sideways. ripple: rings from the centre. twirl: a rotation that fades to the edge. "
                               "The phase runs once per loop."}),
                "warp_scale": ("FLOAT", {"default": D["warp_scale"], "min": 4.0, "max": 1024.0, "step": 1.0,
                    "tooltip": "wave / ripple: the wavelength in pixels (also scales the displacement)."}),
                "jpeg_amount": ("FLOAT", {"default": D["jpeg_amount"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "JPEG: the share of 8x8 blocks that get a corrupted coefficient. > 0 switches the stage on "
                               "(the quality applies to every block). Chroma is subsampled 2x2 as well."}),
                "jpeg_quality": ("FLOAT", {"default": D["jpeg_quality"], "min": 1.0, "max": 100.0, "step": 1.0,
                    "tooltip": "JPEG: the quality (the standard luminance table scaled). Low = blocks and banding."}),
                "block_amount": ("FLOAT", {"default": D["block_amount"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Block glitch: the share of blocks that take the content of a block nearby."}),
                "block_size": ("INT", {"default": D["block_size"], "min": 2, "max": 256, "step": 1,
                    "tooltip": "Block glitch: the block in pixels."}),
                "sort_amount": ("FLOAT", {"default": D["sort_amount"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Pixel sort: the share of lines sorted."}),
                "sort_threshold": ("FLOAT", {"default": D["sort_threshold"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Pixel sort: runs of pixels with luma >= this are sorted dark to light along the line."}),
                "sort_direction": (list(FX.SORT_DIRECTIONS), {"default": D["sort_direction"],
                    "tooltip": "Pixel sort: along rows or columns."}),
                "wave_amount": ("FLOAT", {"default": D["wave_amount"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Wave: rows shifted sideways by a sine (up to 10 % of the width), one period per loop."}),
                "wave_period": ("FLOAT", {"default": D["wave_period"], "min": 2.0, "max": 1024.0, "step": 1.0,
                    "tooltip": "Wave: the wavelength in rows."}),
                "slice_amount": ("FLOAT", {"default": D["slice_amount"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Slices: the share of bands torn sideways (and how far: up to a quarter of the width)."}),
                "slice_height": ("INT", {"default": D["slice_height"], "min": 1, "max": 256, "step": 1,
                    "tooltip": "Slices: the band height in rows."}),
                "band_amount": ("FLOAT", {"default": D["band_amount"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Bands: the share of 16-row bands inverted."}),
                "ascii_amount": ("FLOAT", {"default": D["ascii_amount"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "ASCII mosaic: cells become ramp glyphs (space . : - = + * # % @) in the cell's colour on "
                               "black; this blends it in. Animate it 0 -> 1 for the reveal."}),
                "ascii_cell": ("INT", {"default": D["ascii_cell"], "min": 4, "max": 64, "step": 1,
                    "tooltip": "ASCII mosaic: the cell in pixels (the 5x7 glyph fills it with a 1 px margin)."}),
                "loop_frames": ("INT", {"default": D["loop_frames"], "min": 0, "max": 4096, "step": 1,
                    "tooltip": "The period of everything random and of the warp phase: frame N equals frame 0. A still "
                               "becomes this many frames (0 = one frame, free-running)."}),
                "pattern_seed": ("INT", {"default": D["pattern_seed"], "min": 0, "max": 2 ** 31 - 1, "step": 1,
                    "tooltip": "Which randomness."}),
            },
            "optional": {
                "tracks": ("PH_TRACK", {"tooltip": "Optional: parameter tracks from FX Animate -- any numeric field "
                                                   "frame by frame."}),
                "region": ("MASK", {"tooltip": "Optional: the effect only inside the region (white), the input outside. "
                                           "One mask or a batch (FX Region: one per frame; a shorter batch cycles). Named region, not mask: FX Look has a mask stage."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "apply"
    CATEGORY = "Polyhedron/FX"

    def apply(self, image, preset, tracks=None, region=None, **widgets):
        st, label = settings_for(preset, widgets, kind="glitch")
        tracked = sorted((tracks or {}).get("tracks", {}).keys()) if isinstance(tracks, dict) else []
        frames = _to_np(image)
        if frames.ndim == 3:
            frames = frames[None]
        n_in = int(frames.shape[0])
        mk = mask_frames(region, int(frames.shape[1]), int(frames.shape[2]))
        n = n_in if n_in > 1 else max(int(st["loop_frames"]), 1)
        bar = None
        try:
            from comfy.utils import ProgressBar
            bar = ProgressBar(n)
        except Exception:
            pass
        outs = []
        pr = FxProgress("FX Glitch", n)   # v1621: a console line at least every 10 s
        for i in range(n):
            src = frames[i if n_in > 1 else 0][..., :3]
            o = FX.glitch_render(src, FX.apply_tracks(st, tracks, i) if tracked else st, frame=i)
            outs.append(masked(src, o, mk, i).astype(np.float32))
            if bar is not None:
                bar.update(1)
            pr.tick(i)
        out = np.stack(outs, axis=0)
        try:
            import torch
            result = torch.from_numpy(out)
            if hasattr(image, "device"):
                result = result.to(image.device)
        except Exception:
            result = out
        on = [k for k in ("warp_amount", "jpeg_amount", "block_amount", "sort_amount", "wave_amount", "slice_amount",
                          "band_amount", "ascii_amount") if float(st[k]) > 0.0]
        report = ("Polyhedron FX Glitch -- %s\n  stages on: %s\n  frames: %d (%s), loop_frames %d"
                  % (label, ", ".join(on) or "none (pass-through)", n, "batch in" if n_in > 1 else "from a still",
                     st["loop_frames"]))
        if tracked:
            report += "\n  tracks: %s (%d frames)" % (", ".join(tracked), int(tracks.get("frames", 0)))
        if mk is not None:
            report += "\n  region: %d mask frame(s), the effect inside only" % mk.shape[0]
        print("[PLS] " + report.replace("\n", " |"))
        item = make_preview(frames[0][..., :3], UI_KEY)
        item["settings"] = st
        item["label"] = label
        item["frames"] = n
        item["kind"] = "glitch"
        mask_preview_item(item, mk)
        if tracked:
            item["tracks"] = {"frames": int(tracks.get("frames", n)),
                              "tracks": {k: [float("%.5f" % v) for v in tracks["tracks"][k]] for k in tracked}}
        return {"ui": {UI_KEY: [item]}, "result": (result, report)}


class FxProgress:
    """v1621: a console line while the frames of an FX node are rendered -- at the start of a clip and then at
    least every PROGRESS_SECONDS (frame, share, elapsed, time to go). A single frame stays quiet."""
    PROGRESS_SECONDS = 10.0

    def __init__(self, title, n):
        import time as _t
        self._t = _t
        self.title, self.n = str(title), int(n)
        self.t0 = self.last = _t.time()
        if self.n > 1:
            print("[PLS] %s: %d frames ..." % (self.title, self.n))

    def tick(self, i):
        if self.n <= 1:
            return
        now = self._t.time()
        if now - self.last >= self.PROGRESS_SECONDS or i + 1 == self.n:
            self.last = now
            el = now - self.t0
            print("[PLS] %s: frame %d / %d  (%.0f %%, %.1f s, about %.0f s to go)"
                  % (self.title, i + 1, self.n, 100.0 * (i + 1) / self.n, el, el / (i + 1) * (self.n - i - 1)))


def _run_chain(image, preset, tracks, widgets, kind, title, render, stage_keys, region=None):
    """The shared body of the chain nodes (Look / Glitch / Screen / Film): settings, frames, tracks, preview."""
    st, label = settings_for(preset, widgets, kind=kind)
    tracked = sorted((tracks or {}).get("tracks", {}).keys()) if isinstance(tracks, dict) else []
    frames = _to_np(image)
    if frames.ndim == 3:
        frames = frames[None]
    n_in = int(frames.shape[0])
    mk = mask_frames(region, int(frames.shape[1]), int(frames.shape[2]))
    n = n_in if n_in > 1 else max(int(st["loop_frames"]), 1)
    bar = None
    try:
        from comfy.utils import ProgressBar
        bar = ProgressBar(n)
    except Exception:
        pass
    outs = []
    pr = FxProgress("FX " + title, n)   # v1621: a console line at least every 10 s
    for i in range(n):
        src = frames[i if n_in > 1 else 0][..., :3]
        o = render(src, FX.apply_tracks(st, tracks, i) if tracked else st, frame=i)
        outs.append(masked(src, o, mk, i).astype(np.float32))
        if bar is not None:
            bar.update(1)
        pr.tick(i)
    out = np.stack(outs, axis=0)
    try:
        import torch
        result = torch.from_numpy(out)
        if hasattr(image, "device"):
            result = result.to(image.device)
    except Exception:
        result = out
    on = [k for k in stage_keys if (float(st[k]) > 0.0 if not isinstance(st[k], str) else st[k] != "none")]
    report = ("Polyhedron FX %s -- %s\n  stages on: %s\n  frames: %d (%s), loop_frames %d"
              % (title, label, ", ".join(on) or "none (pass-through)", n, "batch in" if n_in > 1 else "from a still",
                 st["loop_frames"]))
    if tracked:
        report += "\n  tracks: %s (%d frames)" % (", ".join(tracked), int(tracks.get("frames", 0)))
    if mk is not None:
        report += "\n  region: %d mask frame(s), the effect inside only" % mk.shape[0]
    print("[PLS] " + report.replace("\n", " |"))
    item = make_preview(frames[0][..., :3], UI_KEY)
    item["settings"] = st
    item["label"] = label
    item["frames"] = n
    item["kind"] = kind
    mask_preview_item(item, mk)
    if tracked:
        item["tracks"] = {"frames": int(tracks.get("frames", n)),
                          "tracks": {k: [float("%.5f" % v) for v in tracks["tracks"][k]] for k in tracked}}
    return {"ui": {UI_KEY: [item]}, "result": (result, report)}


class ULSFXScreen:
    DESCRIPTION = (
        "Every numeric field doubles as a slider: click-drag it to scrub and watch the preview react. "
        "The screen: science-fiction and broadcast looks, one fixed chain, every stage off at 0 -- "
        "posterize, solarize, false colour (night vision green, thermal iron, hologram cyan, amber tube, "
        "x-ray), edge glow (outlines lit in a colour), interlace (the odd field torn sideways and dimmed), "
        "vertical roll (the picture rolls once per loop with a blanking bar), ghost (a translucent copy "
        "circling once per loop), mirror (a half folded over, kaleido), barrel / pincushion. Everything "
        "moving repeats after loop_frames frames: frame N equals frame 0. A still in becomes loop_frames "
        "frames when set. A preset overrides every setting; 'custom' frees them. Tracks from FX Animate / "
        "FX Audio Tracks drive any numeric field frame by frame."
    )

    @classmethod
    def INPUT_TYPES(cls):
        D = FX.S_DEFAULTS
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "A picture or a batch; the output keeps the size."}),
                "preset": (list(FX.S_PRESET_NAMES) + user_preset_names("screen"), {"default": FX.P_CUSTOM,
                    "tooltip": "A whole recipe; the fields jump to it and grey out. 'custom' frees them."}),
                "posterize": ("INT", {"default": D["posterize"], "min": 0, "max": 64, "step": 1,
                    "tooltip": "Levels per channel (0 = off, 2 = two levels...)."}),
                "solarize": ("FLOAT", {"default": D["solarize"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Values above the middle fold back down (the Sabattier look); this blends it in."}),
                "false_colour": (list(FX.FALSE_COLOURS), {"default": D["false_colour"],
                    "tooltip": "A ramp mapped onto the luma: night green, thermal iron, hologram cyan, amber tube, x-ray."}),
                "false_amount": ("FLOAT", {"default": D["false_amount"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How much of the false colour (0 = off)."}),
                "edge_glow": ("FLOAT", {"default": D["edge_glow"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Edges (Sobel) lit in edge_colour and added (0 = off)."}),
                "edge_radius": ("FLOAT", {"default": D["edge_radius"], "min": 0.0, "max": 64.0, "step": 0.5,
                    "tooltip": "The glow blur in pixels (0 = crisp outlines)."}),
                "edge_colour": ("STRING", {"default": D["edge_colour"], "tooltip": "The glow colour, #RRGGBB."}),
                "interlace": ("FLOAT", {"default": D["interlace"], "min": 0.0, "max": 64.0, "step": 0.5,
                    "tooltip": "Interlace: the odd rows shifted sideways by this many pixels (0 = off)."}),
                "interlace_dim": ("FLOAT", {"default": D["interlace_dim"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Interlace: how much darker the odd field is."}),
                "vroll": ("FLOAT", {"default": D["vroll"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Vertical roll: the picture rolls once per loop; this is how dark the blanking bar gets (0 = off)."}),
                "vroll_bar": ("INT", {"default": D["vroll_bar"], "min": 0, "max": 1024, "step": 1,
                    "tooltip": "Vertical roll: the blanking bar in rows."}),
                "ghost": ("FLOAT", {"default": D["ghost"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Ghost: a copy added at ghost_offset (1 = lighten instead of add). 0 = off."}),
                "ghost_offset": ("FLOAT", {"default": D["ghost_offset"], "min": 0.0, "max": 512.0, "step": 0.5,
                    "tooltip": "Ghost: the distance in pixels."}),
                "ghost_angle": ("FLOAT", {"default": D["ghost_angle"], "min": -360.0, "max": 360.0, "step": 1.0,
                    "tooltip": "Ghost: the direction in degrees at frame 0; it circles once per loop (loop_frames 0: still)."}),
                "mirror": (list(FX.MIRRORS), {"default": D["mirror"],
                    "tooltip": "A half folded over the other: left, right, top, bottom; kaleido folds both."}),
                "barrel": ("FLOAT", {"default": D["barrel"], "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Lens: > 0 barrel (the CRT bulge), < 0 pincushion."}),
                "loop_frames": ("INT", {"default": D["loop_frames"], "min": 0, "max": 4096, "step": 1,
                    "tooltip": "The period of the roll and the ghost: frame N equals frame 0. A still becomes this many "
                               "frames (0 = one frame, free-running)."}),
                "pattern_seed": ("INT", {"default": D["pattern_seed"], "min": 0, "max": 2 ** 31 - 1, "step": 1,
                    "tooltip": "Reserved for randomness (the screen chain is deterministic)."}),
            },
            "optional": {
                "tracks": ("PH_TRACK", {"tooltip": "Optional: parameter tracks from FX Animate / FX Audio Tracks."}),
                "region": ("MASK", {"tooltip": "Optional: the effect only inside the region (white), the input outside. "
                                           "One mask or a batch (FX Region: one per frame; a shorter batch cycles). Named region, not mask: FX Look has a mask stage."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "apply"
    CATEGORY = "Polyhedron/FX"

    def apply(self, image, preset, tracks=None, region=None, **widgets):
        return _run_chain(image, preset, tracks, widgets, "screen", "Screen", FX.screen_render,
                          ("posterize", "solarize", "false_amount", "edge_glow", "interlace", "vroll", "ghost",
                           "mirror", "barrel"), region=region)


def _defect_bank_names():
    try:
        from . import ph_userdata as _UD
        from . import ph_film_recipe as _RC
        return ["none"] + _UD.defect_bank_names() + ["profile: " + n for n in _UD.defect_profile_names()] + [_RC.PREFIX + n for n in _RC.names()]
    except Exception:
        return ["none"]


_PROFILE_POLARITIES = ("auto", "light", "dark", "mixed")   # = ph_film_defects.PROFILE_POLARITIES


def _wear_blends():
    """v1593: the blend choices live in ph_film_defects (one source); the literal is only the import fallback."""
    try:
        from . import ph_film_defects as _FD
        return list(_FD.WEAR_BLENDS)
    except Exception:
        return ["auto (scratches light, dirt dark)", "light (screen)", "dark (multiply)", "soft light", "as found (each defect as harvested)"]


class ULSFXFilm:
    DESCRIPTION = (
        "Every numeric field doubles as a slider: click-drag it to scrub and watch the preview react. "
        "The film: old-film damage, the horror side -- fade (lifted blacks, a warm sepia cast), "
        "flicker (frame brightness), gate weave (the frame jumps), dust (specks), scratches (tramlines "
        "that run for many frames, drift slowly and fade along their length), light leak (a warm blob drifting), burn (dark corners with a "
        "warm rim). Everything random repeats after loop_frames frames: frame N equals frame 0. A still in "
        "becomes loop_frames frames when set. A preset overrides every setting; 'custom' frees them. "
        "`tracks` (PH_TRACK) can drive any numeric field frame by frame."
    )

    @classmethod
    def INPUT_TYPES(cls):
        D = FX.F_DEFAULTS
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "A picture or a batch; the output keeps the size."}),
                "preset": (list(FX.F_PRESET_NAMES) + user_preset_names("film"), {"default": FX.P_CUSTOM,
                    "tooltip": "A whole recipe; the fields jump to it and grey out. 'custom' frees them."}),
                "fade": ("FLOAT", {"default": D["fade"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Faded stock: lifted blacks, less contrast, a warm cast (0 = off)."}),
                "flicker": ("FLOAT", {"default": D["flicker"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Frame-to-frame brightness jitter (0 = off). Measured: a "
                    "print in good shape flickers by under 1 % (about 0.05 here), a very old one by 4 % (about 0.25)."}),
                "weave": ("FLOAT", {"default": D["weave"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Gate weave: the frame jumps from frame to frame, by the "
                    "frame's size -- at 1 by up to 0.74 % of its height along the film (8 px at 1080 rows) and half that share of "
                    "its width across (0 = off). Measured: a print in good shape stands at about 0.3 here, a very old one at 0.6."}),
                "dust": ("FLOAT", {"default": D["dust"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Dust: up to 60 specks per frame at 1, dark with a few light ones (0 = off)."}),
                "dust_size": ("INT", {"default": D["dust_size"], "min": 1, "max": 16, "step": 1,
                    "tooltip": "Dust: the largest speck in pixels."}),
                "scratches": ("FLOAT", {"default": D["scratches"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Scratches: up to 6 tramlines at 1 -- each runs along the film for 1..5 s, dashed (about half to two thirds of the height shows, the gaps move with the film), flickers, jumps a pixel or two now and then; plus short flash streaks of 1..6 frames anywhere across the width (0 = off)."}),
                "leak": ("FLOAT", {"default": D["leak"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Light leak: a warm soft blob drifting (loops) (0 = off)."}),
                "burn": ("FLOAT", {"default": D["burn"], "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Burn: the corners darken with a warm rim (0 = off)."}),
                "loop_frames": ("INT", {"default": D["loop_frames"], "min": 0, "max": 4096, "step": 1,
                    "tooltip": "The period of everything random: frame N equals frame 0. A still becomes this many "
                               "frames (0 = one frame, free-running)."}),
                "pattern_seed": ("INT", {"default": D["pattern_seed"], "min": 0, "max": 2 ** 31 - 1, "step": 1,
                    "tooltip": "Which randomness."}),
                "defect_bank": (_defect_bank_names(), {"default": "none", "tooltip": "Real damage from scans "
                    "(Defect Bank node, ComfyUI/user/polyhedron/defect_banks): dust, hair, scratches with their own "
                    "outlines, and a scanned frame gate. 'profile: ...' = a measured profile (Defect Bank, measure "
                    "clip -> profile), drawn as vector damage; it is then the ONE source of dirt: dust and scratches "
                    "are off and greyed. 'recipe: ...' = defects picked in the Defect Bank's browser and saved by name, the one "
                    "source too; damage is its main switch. Reload the node list after saving a new one."}),
                "defects": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Scanned "
                    "specks and scratches from the bank: up to ~80 per frame at 1, new every frame (0 = off)."}),
                "gate": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "The bank's "
                    "frame gate over the picture (0 = off): a scanned one, weaving a few pixels -- or, with a film made fresh "
                    "in the Defect Bank, a window made from numbers at the output's size (border, edge, corners, light "
                    "falling off), trembling from frame to frame and wandering slowly, more along the film than across."}),
                "defect_size": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 3.0, "step": 0.05, "tooltip": "Size "
                    "of the scanned specks and scratches. 1 = as scanned (the scan laid over the whole frame); 2 = twice "
                    "as big, for dustier stock or a small-gauge look. The count stays (defects)."}),
                "scratch_light": ("FLOAT", {"default": FX.SCRATCH_LIGHT, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How many scratches are light (scraped base side) instead of dark (emulsion "
                    "side): 0 = all dark, 1 = all light. Also the share of light scratches taken from a defect bank."}),
                "intermittency": ("FLOAT", {"default": FX.INTERMITTENCY, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How unevenly the reel is soiled: 0 = the same amount of dust and scratches all "
                    "through; higher = clean stretches between dirty ones, seconds long, at random. Every speck still "
                    "sits on one frame only, scratches run the whole frame height, flicker and weave never stop."}),
                "gate_hair": ("FLOAT", {"default": FX.GATE_HAIR, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Hairs caught in the projector gate: they reach in from an edge, keep their place for "
                    "seconds, move in small jerks, do not weave with the picture and drop out from one frame to the "
                    "next. A hair is a diffuse, pale shadow with a soft edge, a little paler towards its free end, "
                    "never pure black; in a film shown on a wall it is never darker than the wall. One hair at a time: 0 = off, "
                    "0.5 = now and then, 1 = most of the time."}),
                "clip_lines": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "With an overlay-clip bank: how strongly its running lines (tramlines) show. "
                    "The clip plays frame by frame; defects sets the whole clip."}),
                "clip_scuffs": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "With an overlay-clip bank: its scuffs -- slanted scrapes and fine scratches."}),
                "clip_dust": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "With an overlay-clip bank: its dust and specks, laid on dark (dirt on the print). With a "
                    "profile: HOW MUCH dust -- 1 = as many specks as the measured clip, 0.2 = a fifth, 0 = none; "
                    "wear_frequency does not thin it."}),
                "wear_frequency": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How OFTEN the overlay clip's damage shows. 1 = everything the clip carries. Lower: "
                    "each running line comes in for a while (1..4 s), runs and fades out again, with clean "
                    "stretches between; scuffs and dust are thinned out frame by frame. Real prints: 0.1..0.3. With a "
                    "profile it is the share of the time running lines show at all: they come as an episode of one "
                    "to three lines, clean film between (0.25 on a 10 s clip = one or two episodes, by the seed); "
                    "scuffs are thinned, the dust goes by clip_dust."}),
                "wear_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01,
                    "tooltip": "How STRONG the overlay clip's damage is (opacity, on top of defects). "
                    "Real prints: 0.3..0.5 -- a scratch over black reads light grey, not white."}),
                "wear_blend": (_wear_blends(), {"default": _wear_blends()[0],
                    "tooltip": "How the overlay clip's damage is laid on. auto: running lines and scuffs "
                    "light (screen, scratched through to the base), dust dark (multiply, dirt on the print). "
                    "light: all screen. dark: all multiply (base-side scratches). soft light: light marks lift, "
                    "dark marks press, mostly in the mid-tones -- the subtlest. With a recipe (Defect Bank library): "
                    "auto = lines, scratches, hairs and rub marks light, dust as found, dirt dark; light / dark = all "
                    "marks so; as found = each defect as it was harvested (soft light: as found)."}),
                "clip_line_width": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 1.0, "step": 0.05,
                    "tooltip": "How THIN the overlay clip's running lines are: 1 = as in the clip, 0.5 = half as "
                    "broad, each line keeping its brightness in the middle. A clip smaller than the picture is "
                    "scaled up and its lines grow with it -- real tramlines are 1..3 px on a 1344 px frame."}),
                "profile_lines": (list(_PROFILE_POLARITIES), {"default": "auto",
                    "tooltip": "With a profile: the tramlines light or dark. auto = as the clip (light: scratched on the "
                    "negative, printed white); dark = dirt or a scratch on the print; mixed = some of each (profile_mix)."}),
                "profile_scratches": (list(_PROFILE_POLARITIES), {"default": "auto",
                    "tooltip": "With a profile: the scratches and scratch fields light or dark (auto = light, as the clip)."}),
                "profile_specks_light": (list(_PROFILE_POLARITIES), {"default": "auto",
                    "tooltip": "With a profile: the clip's light dust -- dirt on the negative prints white (auto); "
                    "dark turns it into dirt on the print."}),
                "profile_specks_dark": (list(_PROFILE_POLARITIES), {"default": "auto",
                    "tooltip": "With a profile: the clip's dark dust -- dirt on the print (auto); light turns it into "
                    "dirt on the negative, white hairs and specks."}),
                "profile_mix": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "With a profile: for every layer set to mixed, the share of its marks laid on light "
                    "(0 = all dark, 1 = all light). Strength: defects x wear_strength; per layer clip_lines, "
                    "clip_scuffs (scratches), clip_dust (specks)."}),
                "damage": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                    "tooltip": "With a recipe (picked defects): how damaged the film is, all kinds together. 1 = as the recipe "
                    "says; 0.3 = hardly, marks come less often and weaker; 2.5 = heavy, more often and stronger; 0 = clean. "
                    "defect_size and clip_line_width go on top."}),
                "vary_by_seed": ("BOOLEAN", {"default": False, "label_on": "on", "label_off": "off",
                    "tooltip": "Random variation of the damage, tied to a seed: every seed is another print of the same film. "
                    "With a recipe the marks, their number, size, strength and places vary, and so do flicker, weave and the "
                    "hair in the gate (dust and scratches without a recipe). Neighbouring seeds differ a little: about one mark in "
                    "six is another one, the rest shift slightly; sixteen seeds on nothing of the first is left. The same seed always "
                    "gives the same film. off = exactly the settings above."}),
                "vary_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                    "tooltip": "The seed the variation follows. Wire the seed of the run here (Seed node), so that a new clip gets "
                    "its own damage. pattern_seed stays the film's own seed."}),
                "vary_amount": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "How far the variation goes from your settings: 0.5 = close to them, 2 = far. How many marks "
                    "are exchanged from seed to seed stays the same; 0 = no variation."}),
            },
            "optional": {
                "tracks": ("PH_TRACK", {"tooltip": "Optional: parameter tracks (PH_TRACK), one value per frame."}),
                "region": ("MASK", {"tooltip": "Optional: the effect only inside the region (white), the input outside. "
                                           "One mask or a batch, one per frame; a shorter batch cycles."}),
                "bank": ("DEFECT_BANK", {"tooltip": "A defect bank straight from the Defect Bank node -- "
                         "wins over the defect_bank list (cut and used in the same run). From its browser (kind library): the "
                         "picked defects play as a recipe, and the pane shows them live."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "apply"
    CATEGORY = "Polyhedron/FX"

    @classmethod
    def VALIDATE_INPUTS(cls, defect_bank=None, **_):
        return True                                   # a bank saved after the node list was read is still valid

    def apply(self, image, preset, tracks=None, region=None, defect_bank="none", defects=0.0, gate=0.0, bank=None,
              defect_size=1.0, scratch_light=FX.SCRATCH_LIGHT, intermittency=FX.INTERMITTENCY,
              gate_hair=FX.GATE_HAIR, clip_lines=1.0, clip_scuffs=1.0, clip_dust=1.0, wear_frequency=1.0,
              wear_strength=1.0, wear_blend="auto", clip_line_width=1.0, profile_lines="auto",
              profile_scratches="auto", profile_specks_light="auto", profile_specks_dark="auto", profile_mix=0.5, damage=1.0,
              vary_by_seed=False, vary_seed=0, vary_amount=1.0, **widgets):
        sl = float(scratch_light)
        # v1691: the run's seed varies the film -- factors on the node's own numbers, the recipe's in ph_film_recipe.varied
        va = float(np.clip(float(vary_amount), 0.0, 2.0)) if vary_by_seed else 0.0
        vs, vb = max(0, int(vary_seed)), int(widgets.get("pattern_seed", 0))
        vf = FX.vary_factors(vs, vb, va) if va > 0.0 else {}
        gate_hair = min(1.0, float(gate_hair) * vf.get("gate_hair", 1.0))
        itm = float(intermittency)

        # v1629: picked defects played as a recipe -- from the socket or saved by name; the one source of dirt
        rnote = ""
        if bank is None and str(defect_bank).startswith("recipe: "):
            from . import ph_film_recipe as _RC
            try:
                bank = _RC.load(str(defect_bank)[len(_RC.PREFIX):])
                rnote = "" if bank else "\n  '%s' not found -- no damage from it" % defect_bank
            except Exception as e:
                rnote = "\n  '%s' unreadable: %s" % (defect_bank, e)
            if bank is None:
                defect_bank = "none"
        recipe = bank if bank is not None and bank.get("pieces") else None
        if recipe is not None:
            bank, defect_bank = None, "none"
        # v1614: ONE source of dirt -- with a profile the synthetic dust and scratches are off (they doubled it)
        prof_src = str(defect_bank).startswith("profile: ") if bank is None else bool(bank.get("profile"))
        off = {"dust": 0.0, "scratches": 0.0} if prof_src or recipe is not None else {}

        def _film(rgb, st, frame=0):                           # v1689: without the hair in the gate -- it is laid last (_hair)
            v = {k: min(1.0, float(st.get(k, 0.0)) * vf[k]) for k in ("flicker", "weave", "dust", "scratches")} if vf else {}   # v1691
            return FX.film_render(rgb, dict(st, **dict(v, scratch_light=sl, intermittency=itm, gate_hair=0.0, **off)), frame=frame)

        def _hair(fn):
            """v1689: the hair hangs in the projector -- its shadow falls on everything the film carries (a bank's
            or a recipe's marks too), so it is laid after them; alone it is the last stage of film_render as before."""
            gh = float(gate_hair)
            if gh <= 0.0:
                return fn

            def _with(rgb, st, frame=0):
                n = int(st.get("loop_frames", 0))
                y = np.asarray(fn(rgb, st, frame=frame), np.float64)
                if recipe is not None and _RC.window_box(recipe, rg, y.shape[1], y.shape[0], rs, int(frame), rl) is not None:
                    return y                                   # v1713: a film thrown on a wall -- the hair is laid in the window (_render_recipe)
                return np.clip(FX.gate_hair_lay(y, gh, int(frame) % n if n > 0 else int(frame), int(st.get("pattern_seed", 0)), (vs, va) if va > 0.0 else None), 0.0, 1.0)
            return _with
        render = _film
        note = ""
        on = float(defects) > 0.0 or float(gate) > 0.0
        if bank is not None:
            defect_bank = "(socket)"
        elif on and defect_bank and defect_bank != "none":
            try:
                from . import ph_userdata as _UD
                from . import ph_film_defects as _FD
                if str(defect_bank).startswith(_FD.PROFILE_PREFIX):          # v1611: a measured profile
                    path = _UD.defect_profile_path(str(defect_bank)[len(_FD.PROFILE_PREFIX):])
                    bank = _FD.load_profile(path) if path else None
                else:
                    path = _UD.defect_bank_path(defect_bank)
                    bank = _FD.load(path) if path else None
                if bank is None:
                    note = "\n  defect bank '%s' not found -- synthetic stages only" % defect_bank
            except Exception as e:
                bank = None
                note = "\n  defect bank '%s' unreadable: %s" % (defect_bank, e)
        if bank is not None and on:
            from . import ph_film_defects as _FD
            seed = int(widgets.get("pattern_seed", 0))
            loop = int(widgets.get("loop_frames", 0))
            dv, gv, sz = float(defects), float(gate), float(defect_size)
            pol = {"lines": profile_lines, "scratches": profile_scratches, "specks_light": profile_specks_light,
                   "specks_dark": profile_specks_dark}

            def _render_bank(rgb, st, frame=0, _b=bank):
                return _FD.apply(_film(rgb, st, frame=frame), _b, dv, gv, seed, frame, loop, sz, light=sl,
                                 intermittency=itm, clip_lines=float(clip_lines), clip_scuffs=float(clip_scuffs),
                                 clip_dust=float(clip_dust), wear_frequency=float(wear_frequency),
                                 wear_strength=float(wear_strength), wear_blend=str(wear_blend),
                                 clip_line_width=float(clip_line_width), profile_polarity=pol,
                                 profile_mix=float(profile_mix))
            render = _render_bank
            note = "\n  defect bank %s: %d sprites, %d gates%s -- defects %.2f, gate %.2f, size x%.2f" % (
                defect_bank, len(bank["sprites"]), len(bank["gates"]),
                (", overlay clip %d frames" % len(bank["clip"]["files"])) if bank.get("clip") else
                (", profile drawn -- the one source of dirt, synthetic dust and scratches off (lines %s, scratches %s, light specks %s, dark specks %s, mix %.2f)" % (
                    profile_lines, profile_scratches, profile_specks_light, profile_specks_dark, float(profile_mix))
                 if bank.get("profile") else ""), dv, gv, sz)
        if recipe is not None:
            from . import ph_film_recipe as _RC
            rs, rl = int(widgets.get("pattern_seed", 0)), int(widgets.get("loop_frames", 0))
            if va > 0.0:                                       # v1691
                recipe = _RC.varied(recipe, vs, rs, va)
            recipe = _RC.with_clip(recipe, int(image.shape[0]) if hasattr(image, "shape") and len(image.shape) == 4 else 1)   # v1700: the clip's frames, for blocks on the timeline
            dm, rz, rw = float(damage), float(defect_size), float(clip_line_width)
            dm = dm * float((recipe.get("recipe") or {}).get("damage", 1.0))     # v1691: how damaged the film is, set in the Film Composer
            rb = str(wear_blend)                               # v1639: the recipe's marks lie as wear_blend says

            rg = float(gate)                                   # v1650: the film's own frame window, made from numbers

            rc_ = (recipe.get("recipe") or {}).get("cadence")   # v1663: narrow film runs slower -- pictures and their marks are held
            clip_ = image if hasattr(image, "shape") and len(image.shape) == 4 and int(image.shape[0]) > 1 else None   # v1682: the clip before it is held
            if isinstance(rc_, (int, float)) and not isinstance(rc_, bool) and 0 < rc_ < 24 and hasattr(image, "shape") and int(image.shape[0]) > 1:
                image = image[[_RC.hold(k, rc_) for k in range(int(image.shape[0]))]]

            def _render_recipe(rgb, st, frame=0):
                shot = frame                                   # v1674: the frame as the camera took it (the beat is the camera's, not the film's)
                frame = _RC.hold(frame, rc_)

                def _one(rgb, frame):
                    y = _RC.lay(np.asarray(_film(rgb, st, frame=frame), np.float32), recipe, rs, frame, rl, dm, rz, rw, rb)
                    y = _RC.slip(_RC.light(y, recipe, dm, rs, frame, rl), recipe, dm, rs, frame, rl)   # v1651: light on the film; v1652: the film slips
                    return y
                y = _one(rgb, frame)
                for nx, share in _RC.taken(recipe, dm, shot)[1:]:   # v1682: the picture changed while the shutter was open: both are on the frame
                    if clip_ is None:
                        y = _RC.both([(y, 1.0 - share), (_one(rgb, nx), share)])
                    elif nx < int(clip_.shape[0]) or (rl > 0 and rl == int(clip_.shape[0])):
                        y = _RC.both([(y, 1.0 - share), (_one(_to_np(clip_[nx % int(clip_.shape[0])])[..., :3], nx), share)])
                bx = _RC.window_box(recipe, rg, y.shape[1], y.shape[0], rs, frame, rl) if float(gate_hair) > 0.0 else None
                hm = FX.gate_hair_wall(y.shape[0], y.shape[1], float(gate_hair), shot % rl if rl > 0 else shot, rs, (vs, va) if va > 0.0 else None, *bx) if bx else None   # v1713
                hair = None if hm is None else (hm, _RC.screen(np.zeros_like(y), recipe, dm, rs, shot, rl))
                y = _RC.screen(y, recipe, dm, rs, shot, rl)      # v1673: shown on a wall -- the room's veil, the shutter's beat
                return _RC.window(y, recipe, rg, rs, frame, rl, dm, hair)   # the window stands; v1669: its perforation goes with a slip
            render = _render_recipe
            nm = (recipe.get("recipe") or {}).get("name")
            note = "\n  recipe %s -- the one source of dirt, synthetic dust and scratches off; damage %.2f\n%s" % (
                "'%s'" % nm if nm else "(socket)", dm, "\n".join(_RC.describe(recipe, dm)))
            le, ln, lt = _RC.leaks(recipe, dm, rs, rl)
            if (recipe.get("recipe") or {}).get("leak"):
                from . import ph_film_leak as _LK
                note += "\n  " + _LK.describe(le, ln, lt)
            if _RC.screen_much(recipe, dm) > 0.0:              # v1673
                from . import ph_film_screen as _SC
                note += "\n  " + _SC.describe(rs, int(image.shape[0]) if hasattr(image, "shape") else 24, rl, _RC.screen_much(recipe, dm), _RC.lamp_on(recipe), rc_)
            if (recipe.get("recipe") or {}).get("slip"):
                from . import ph_film_slip as _SL
                note += "\n  " + _SL.describe(*_RC.slips(recipe, dm, rs, rl))
            mg = [g for g in (recipe.get("gates") or []) if g.get("made")]
            note += ("\n  frame window: %s, gate %.2f%s" % (mg[0]["made"]["variety"], rg, "" if rg > 0 else " (0 = not laid; raise gate to see it)")) if mg \
                else ("\n  frame window: this recipe brings none -- gate does nothing" if rg > 0 else "")
        note += rnote
        if va > 0.0:                                           # v1691
            note += "\n  varied by seed %d, amount %.2f: flicker x%.2f, weave x%.2f, hair in the gate x%.2f%s" % (
                vs, va, vf["flicker"], vf["weave"], vf["gate_hair"], "; the recipe's numbers above are this seed's" if recipe is not None else
                ", dust x%.2f, scratches x%.2f" % (vf["dust"], vf["scratches"]))
        if float(gate_hair) > 0.0:                             # v1689
            note += "\n  hair in the gate %.2f -- its shadow is laid last, over everything on the film" % float(gate_hair)
        out = _run_chain(image, preset, tracks, widgets, "film", "Film", _hair(render),
                         ("fade", "flicker", "weave", "dust", "scratches", "leak", "burn"), region=region)
        if note:
            img, rep = out["result"]
            out["result"] = (img, rep + note)
        return out


class ULSFXSampleClip:
    DESCRIPTION = (
        "The sample clip: the built-in test clips every FX pane shows before a "
        "run -- synthwave (a cool blue vector look: sky, a ringed planet, stars, a wireframe grid, a bouncing chrome ball, a tower, a colour strip, HUD), pixel sprite "
        "(a walker on a tile map, blocks, a spinning coin), portrait (skin, eyes, a blink), test card "
        "(bars, wedges, a ramp, line pairs, a sweeping hand), clouds (drifting gradients), noir (black and white: venetian blind light on a wall, a man in a hat), film test in black and white and in colour (hills in the mist, hardly an outline: to judge film wear on). Here one comes "
        "out as an IMAGE batch, so "
        "a whole FX chain can be rendered on it before any picture of your own is wired: frame N equals "
        "frame 0 (a loop). The pane and this node compute the very same pixels."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("INT", {"default": 24, "min": 1, "max": 1024, "step": 1,
                    "tooltip": "How many frames; the motion loops over them (frame N == frame 0)."}),
                "width": ("INT", {"default": FX.SAMPLE_W, "min": 16, "max": 2048, "step": 1,
                    "tooltip": "Width in pixels (the panes show 320 x 240)."}),
                "height": ("INT", {"default": FX.SAMPLE_H, "min": 16, "max": 2048, "step": 1,
                    "tooltip": "Height in pixels."}),
                "clip": (list(FX.SAMPLE_KINDS), {"default": "synthwave",
                    "tooltip": "Which clip: synthwave, pixel sprite, portrait, test card, clouds, noir (black and white, venetian blinds, a man in a hat), film test in black and white or colour (quiet, hardly an outline: made to judge dust, scratches and slips on) -- the same ones the panes offer."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "apply"
    CATEGORY = "Polyhedron/FX"

    def apply(self, frames, width, height, clip="synthwave"):
        n = max(int(frames), 1)
        clip = clip if clip in FX.SAMPLE_KINDS else "synthwave"
        out = np.empty((n, int(height), int(width), 3), np.float32)      # v1685: frame by frame -- the whole clip in float64, twice, took 2.8 GB for 120 frames of 800 x 600
        pr = FxProgress("FX Sample Clip", n)
        for i in range(n):
            out[i] = FX.sample_frame(i, n, int(height), int(width), clip)
            pr.tick(i)
        try:
            import torch
            result = torch.from_numpy(out)
        except Exception:
            result = out
        report = "Polyhedron FX Sample Clip -- '%s', %d frames, %d x %d (loop: frame %d == frame 0)" % (clip, n, int(width), int(height), n)
        print("[PLS] " + report)
        return (result, report)


class ULSFXRegion:
    DESCRIPTION = (
        "The region: a mask becomes an animated mask batch for the `mask` input of every FX node -- "
        "moved (region_x / region_y, plus drift_x / drift_y that go there and back once per loop), scaled "
        "(region_scale, plus pulse: up to +pulse x once per loop), rotated around its own centre, feathered, "
        "inverted. Tracks from FX Animate / FX Audio Tracks drive any numeric field frame by frame (the beat "
        "can pulse the region). Frame N equals frame 0 for the built-in motion. Mark the area with the Mask "
        "Editor or Cutout, wire the result into FX Dither / Look / Glitch / Screen / Film: the effect happens "
        "only inside, animated."
    )

    @classmethod
    def INPUT_TYPES(cls):
        D = FX.R_DEFAULTS
        return {
            "required": {
                "mask": ("MASK", {"tooltip": "The area (white = inside), e.g. from the Mask Editor or Cutout."}),
                "frames": ("INT", {"default": D["frames"], "min": 1, "max": 4096, "step": 1,
                    "tooltip": "How many masks out; the built-in motion loops over them."}),
                "region_x": ("FLOAT", {"default": D["region_x"], "min": -8192.0, "max": 8192.0, "step": 1.0,
                    "tooltip": "Shift in pixels, sideways."}),
                "region_y": ("FLOAT", {"default": D["region_y"], "min": -8192.0, "max": 8192.0, "step": 1.0,
                    "tooltip": "Shift in pixels, down."}),
                "region_scale": ("FLOAT", {"default": D["region_scale"], "min": 0.01, "max": 16.0, "step": 0.01,
                    "tooltip": "Scale around the mask's own centre (1 = as is)."}),
                "region_angle": ("FLOAT", {"default": D["region_angle"], "min": -360.0, "max": 360.0, "step": 1.0,
                    "tooltip": "Rotation in degrees around the mask's own centre."}),
                "region_feather": ("FLOAT", {"default": D["region_feather"], "min": 0.0, "max": 256.0, "step": 0.5,
                    "tooltip": "Soft edge in pixels (0 = hard)."}),
                "drift_x": ("FLOAT", {"default": D["drift_x"], "min": -8192.0, "max": 8192.0, "step": 1.0,
                    "tooltip": "Loop motion: this many pixels sideways and back, once per loop."}),
                "drift_y": ("FLOAT", {"default": D["drift_y"], "min": -8192.0, "max": 8192.0, "step": 1.0,
                    "tooltip": "Loop motion: this many pixels down and back, once per loop."}),
                "pulse": ("FLOAT", {"default": D["pulse"], "min": 0.0, "max": 4.0, "step": 0.01,
                    "tooltip": "Loop motion: the scale swells to (1 + pulse) x and back, once per loop."}),
                "invert": ("BOOLEAN", {"default": D["invert"], "tooltip": "Inside becomes outside."}),
            },
            "optional": {
                "tracks": ("PH_TRACK", {"tooltip": "Optional: tracks for region_x / region_y / region_scale / "
                                                   "region_angle / region_feather / drift_x / drift_y / pulse."}),
            },
        }

    RETURN_TYPES = ("MASK", "STRING")
    RETURN_NAMES = ("mask", "report")
    FUNCTION = "apply"
    CATEGORY = "Polyhedron/FX"

    def apply(self, mask, frames, tracks=None, **w):
        m = _to_np(mask).astype(np.float64)
        if m.ndim == 3:
            m = m[0]
        if m.ndim == 4:
            m = m[0, ..., 0]
        st = FX.r_sanitize(dict(w, frames=int(frames)))
        tracked = sorted((tracks or {}).get("tracks", {}).keys()) if isinstance(tracks, dict) else []
        out = FX.region_frames(m, st, tracks if tracked else None).astype(np.float32)
        try:
            import torch
            result = torch.from_numpy(np.ascontiguousarray(out))
        except Exception:
            result = out
        cy, cx = FX.mask_centre(m)
        cover = [float(f.mean()) for f in out]
        report = ("Polyhedron FX Region -- %d masks %d x %d, centre (%d, %d), coverage %.1f%% .. %.1f%%\n  motion: drift (%g, %g) px, "
                  "pulse %g, shift (%g, %g), scale %g, angle %g, feather %g%s"
                  % (out.shape[0], out.shape[2], out.shape[1], cx, cy, min(cover) * 100.0, max(cover) * 100.0,
                     st["drift_x"], st["drift_y"], st["pulse"], st["region_x"], st["region_y"], st["region_scale"],
                     st["region_angle"], st["region_feather"], ", inverted" if st["invert"] else ""))
        if tracked:
            report += "\n  tracks: %s (%d frames)" % (", ".join(tracked), int(tracks.get("frames", 0)))
        print("[PLS] " + report.replace("\n", " |"))
        return (result, report)


class ULSFXAudioTracks:
    DESCRIPTION = (
        "Audio -> tracks: features of a sound, one value per video frame -- envelope (RMS), onset "
        "(transients: the beat), bass / mids / highs (band energy share) -- each normalised to 0..1 and "
        "mapped onto an FX field from -> to, as a PH_TRACK for FX Dither / Temporal / Look / Glitch. smooth "
        "lets a hit decay slowly (attack is instant), gain scales before the clip, floor lifts the bottom. "
        "A still in is repeated to the audio's frames (fps), a batch keeps its length (frames 0) or is "
        "trimmed / cycled. The pane plots the tracks after a run."
    )

    @classmethod
    def INPUT_TYPES(cls):
        params = ["none"] + list(FX.TRACK_PARAMS)
        feats = list(FX.A_FEATURES)
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "A picture (repeated to the frames) or a batch."}),
                "audio": ("AUDIO", {"tooltip": "The sound (Load Audio, a Music node, a Mixer...)."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5,
                    "tooltip": "Video frames per second: one feature value per frame."}),
                "frames": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1,
                    "tooltip": "How many frames. 0 = the audio's length at fps (a batch in: its length)."}),
                "smooth": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 0.99, "step": 0.01,
                    "tooltip": "Release: a value decays by this factor per frame instead of dropping (0 = none)."}),
                "gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.05,
                    "tooltip": "Scales the feature before the clip to 0..1."}),
                "floor": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "The bottom of the mapped range: 0.2 keeps every value at least 20 % of the way from -> to."}),
                "track1_param": (params, {"default": "none", "tooltip": "The field this track drives."}),
                "track1_feature": (feats, {"default": "onset", "tooltip": "Which feature of the sound drives it."}),
                "track1_from": ("FLOAT", {"default": 0.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value when the feature is 0."}),
                "track1_to": ("FLOAT", {"default": 1.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value when the feature is 1."}),
                "track2_param": (params, {"default": "none", "tooltip": "The field this track drives."}),
                "track2_feature": (feats, {"default": "envelope", "tooltip": "Which feature of the sound drives it."}),
                "track2_from": ("FLOAT", {"default": 0.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value when the feature is 0."}),
                "track2_to": ("FLOAT", {"default": 1.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value when the feature is 1."}),
                "track3_param": (params, {"default": "none", "tooltip": "The field this track drives."}),
                "track3_feature": (feats, {"default": "bass", "tooltip": "Which feature of the sound drives it."}),
                "track3_from": ("FLOAT", {"default": 0.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value when the feature is 0."}),
                "track3_to": ("FLOAT", {"default": 1.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value when the feature is 1."}),
                "track4_param": (params, {"default": "none", "tooltip": "The field this track drives."}),
                "track4_feature": (feats, {"default": "highs", "tooltip": "Which feature of the sound drives it."}),
                "track4_from": ("FLOAT", {"default": 0.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value when the feature is 0."}),
                "track4_to": ("FLOAT", {"default": 1.0, "min": -4096.0, "max": 4096.0, "step": 0.01,
                    "tooltip": "Value when the feature is 1."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "PH_TRACK", "STRING")
    RETURN_NAMES = ("image", "tracks", "report")
    FUNCTION = "apply"
    CATEGORY = "Polyhedron/FX"

    def apply(self, image, audio, fps, frames, smooth, gain, floor, **w):
        src = _to_np(image)
        if src.ndim == 3:
            src = src[None]
        n_in = int(src.shape[0])
        mono = FX.audio_mono(_to_np(audio["waveform"]) if isinstance(audio, dict) else audio)
        sr = int(audio.get("sample_rate", 44100)) if isinstance(audio, dict) else 44100
        want = int(frames) if int(frames) > 0 else (n_in if n_in > 1 else 0)
        feats, n = FX.audio_features(mono, sr, fps, want)
        slots = [(w.get("track%d_param" % i, "none"), w.get("track%d_feature" % i, "onset"),
                  w.get("track%d_from" % i, 0.0), w.get("track%d_to" % i, 1.0)) for i in (1, 2, 3, 4)]
        tracks = FX.audio_tracks(feats, n, slots, smooth, gain, floor)
        if n_in == 1:
            out = np.repeat(src[:1], n, axis=0)
        elif n == n_in:
            out = src
        else:
            out = src[np.arange(n) % n_in]
        try:
            import torch
            result = torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))
            if hasattr(image, "device"):
                result = result.to(image.device)
        except Exception:
            result = out
        names = sorted(tracks["tracks"].keys())
        report = ("Polyhedron FX Audio Tracks -- %d frames at %.1f fps (%.1f s of audio at %d Hz)\n  tracks: %s"
                  % (n, float(fps), len(mono) / float(sr), sr,
                     ", ".join("%s <- %s %s -> %s" % (p, f, a, b) for p, f, a, b in slots if p in names) or "none"))
        print("[PLS] " + report.replace("\n", " |"))
        item = {"kind": "audio", "frames": n,
                "tracks": {k: [float("%.4f" % v) for v in tracks["tracks"][k]] for k in names},
                "features": {k: [float("%.3f" % v) for v in feats[k]] for k in FX.A_FEATURES}}
        return {"ui": {UI_KEY: [item]}, "result": (result, tracks, report)}


NODE_CLASS_MAPPINGS = {"ULSFXDither": ULSFXDither, "ULSFXTemporal": ULSFXTemporal, "ULSFXAnimate": ULSFXAnimate,
                       "ULSFXLook": ULSFXLook, "ULSFXGlitch": ULSFXGlitch, "ULSFXAudioTracks": ULSFXAudioTracks,
                       "ULSFXScreen": ULSFXScreen, "ULSFXFilm": ULSFXFilm,
                       "ULSFXSampleClip": ULSFXSampleClip, "ULSFXRegion": ULSFXRegion}
NODE_DISPLAY_NAME_MAPPINGS = {"ULSFXDither": "\u2b21 Polyhedron FX Dither",
                              "ULSFXTemporal": "\u2b21 Polyhedron FX Temporal",
                              "ULSFXAnimate": "\u2b21 Polyhedron FX Animate",
                              "ULSFXLook": "\u2b21 Polyhedron FX Look",
                              "ULSFXGlitch": "\u2b21 Polyhedron FX Glitch",
                              "ULSFXAudioTracks": "\u2b21 Polyhedron FX Audio Tracks",
                              "ULSFXScreen": "\u2b21 Polyhedron FX Screen",
                              "ULSFXFilm": "\u2b21 Polyhedron FX Film",
                              "ULSFXSampleClip": "\u2b21 Polyhedron FX Sample Clip",
                              "ULSFXRegion": "\u2b21 Polyhedron FX Region"}

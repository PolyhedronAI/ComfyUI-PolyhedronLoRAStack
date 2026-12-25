"""v1678: Polyhedron Film Monitor -- a large pane that plays, in a loop, what a Defect Bank's recipe lays on a picture.

The pane does not draw the film itself: the server makes every frame with the functions the run uses
(ph_film_recipe.frame -- marks, light leaks, the picture slipping, a film shown on a wall, the window), so the monitor
shows the run. Frames travel in blocks (BLOCK frames as one JPEG sheet); the pane plays what is there and asks for the
next block.

  render_block(q)   one block of frames as a JPEG sheet + what it holds
  ULSFilmMonitor    the node: `bank` (looked up in the graph by the pane) and an optional `image` whose frames become
                    the background "the picture of the last run"
  POST /pls/film/monitor   the pane's request (see render_block)
  timeline_of(q)    v1698: when each kind, the leaks and the slips come over the loop (POST /pls/film/timeline)

What is LOOKED AT (the eyes of the pane: single kinds, the generator's marks or the picked ones, leaks, slips, window)
is a view only -- the recipe and its plan stay whole, a part looked at alone is exactly its share of the full film.
"""
import io
import json
import threading
import time

import numpy as np

BLOCK = 12                 # frames a sheet
COLS = 4
EDGE = (160, 960)          # a frame's sides are held to this
TOTAL = (12, 480)          # frames of the loop the monitor plays
KEEP_FRAMES, KEEP_EDGE = 121, 640     # of a run's picture: so many frames at most, this long edge
BACKS = ("sample clip", "grey", "black", "white", "picture")
QUALITY = 92
_pictures = {}             # node id -> uint8 (n, h, w, 3): the picture of the last run
_banks = {}                # recipe text -> its bank (the last two): a block does not make the bank again
_lock = threading.Lock()


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    return __import__(name)


def keep_picture(node_id, image):
    """the frames of a run for the background "picture" -> (frames, h, w) kept."""
    a = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image, np.float32)
    if a.ndim == 3:
        a = a[None]
    a = a[:KEEP_FRAMES, :, :, :3]
    h, w = a.shape[1:3]
    m = max(h, w)
    if m > KEEP_EDGE:
        import cv2
        s = KEEP_EDGE / float(m)
        a = np.stack([cv2.resize(f, (max(1, int(w * s + 0.5)), max(1, int(h * s + 0.5))), interpolation=cv2.INTER_AREA) for f in a])
    u = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    while len(_pictures) > 3:
        _pictures.pop(next(iter(_pictures)))
    _pictures[str(node_id)] = u
    return u.shape[0], u.shape[1], u.shape[2]


def sample_of(sample, bank):
    """v1685: "auto" -> the quiet film test picture that goes with the recipe's film: black and white film the grey one,
    everything else the coloured one. A clip named by hand stays."""
    FX = _mod("ph_fx_core")
    if sample in FX.SAMPLE_KINDS:
        return sample
    return FX.WEAR_BW if ((bank or {}).get("recipe") or {}).get("film") == "black and white" else FX.WEAR_COLOUR


def background(back, sample, frame, total, w, h, node_id=None):
    """the picture under the film for one frame -> (float32 (h, w, 3) 0..1, the name of what it is)."""
    if back == "picture":
        u = _pictures.get(str(node_id))
        if u is not None:
            f = u[int(frame) % u.shape[0]]
            if f.shape[0] != h or f.shape[1] != w:
                import cv2
                f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA if w < f.shape[1] else cv2.INTER_LINEAR)
            return f.astype(np.float32) / 255.0, "picture"
        back = "sample clip"                                   # nothing has run yet
    if back in ("grey", "black", "white"):
        return np.full((h, w, 3), {"grey": 0.5, "black": 0.0, "white": 1.0}[back], np.float32), back
    FX = _mod("ph_fx_core")
    kind = sample if sample in FX.SAMPLE_KINDS else FX.WEAR_COLOUR
    return np.asarray(FX.sample_frame(int(frame), int(total), h, w, kind), np.float32), "sample clip"


def projector(x, frame, flicker, weave, seed, loop):
    """v1686: FX Film's own flicker and gate weave on the picture, by its own function and before the marks, as in the run."""
    if flicker <= 0.0 and weave <= 0.0:
        return x
    st = {"fade": 0.0, "flicker": flicker, "weave": weave, "dust": 0.0, "scratches": 0.0, "leak": 0.0, "burn": 0.0, "gate_hair": 0.0, "pattern_seed": seed, "loop_frames": loop}
    return np.asarray(_mod("ph_fx_core").film_render(x, st, frame=frame), np.float32)


def _num(q, key, lo, hi, d):
    try:
        v = float(q.get(key, d))
    except Exception:
        v = float(d)
    return float(min(max(v, lo), hi)) if v == v else float(d)


def _bank(q, seed):
    """the film a request means: its bank (kept, the last two), varied by the run's seed when asked. Under _lock."""
    RC = _mod("ph_film_recipe")
    bk = "name:%s" % q["name"] if q.get("name") else "text:%s" % (q.get("picks") or "")
    bank = _banks.get(bk)
    if bank is None:
        bank = RC.bank_of(name=str(q["name"])) if q.get("name") else RC.bank_of(text=q.get("picks"))
        if bank is None:
            raise ValueError("no recipe of that name")
        while len(_banks) > 1:
            _banks.pop(next(iter(_banks)))
        _banks[bk] = bank
    if q.get("vary"):                                  # v1691: [seed, amount] -- the film as the run's seed varies it
        bank = RC.varied(bank, int(q["vary"][0]), int(q.get("vary_base", seed)), float(q["vary"][1]))
    return RC.with_clip(bank, int(_num(q, "clip", 0, 100000, 0)))     # v1700: the clip's frames a timeline's shares mean


def timeline_of(q):
    """v1698: the pane's timeline -- q as render_block takes it (picks | name, w, h, seed, damage, size, lw, loop, blend,
    vary, vary_base, total, clip) -> ph_film_recipe.timeline() of the same film, the same World the frames are drawn from."""
    RC = _mod("ph_film_recipe")
    t0 = time.time()
    w, h = (int(_num(q, k, EDGE[0], EDGE[1], d)) for k, d in (("w", 640), ("h", 480)))
    total = int(_num(q, "total", TOTAL[0], TOTAL[1], 120))
    loop = int(_num(q, "loop", 0, 4096, 0))
    if loop > 0:
        total = min(total, loop)
    seed, damage = int(_num(q, "seed", 0, 2 ** 53, 0)), _num(q, "damage", 0, 4, 1)
    size, lw = _num(q, "size", 0.1, 4, 1), _num(q, "lw", 0.1, 2, 1)
    with _lock:
        tl = RC.timeline(_bank(q, seed), seed, total, loop, damage, w, h, size, lw, str(q.get("blend") or RC.AS_FOUND))
    tl["ms"] = int((time.time() - t0) * 1000)
    return tl


def render_block(q):
    """q: {picks: the Defect Bank's recipe text | name: a saved recipe, w, h, seed, damage, size, lw, loop, gate,
    flicker, weave (v1686: FX Film's own; 0 = not looked at), vary + vary_base (v1691: [seed, amount] the film is varied by, and from which base), vary_fx (FX Film's own),
    blend, view: {marks, parts} | null, back, sample, start, count, total, node} -> (JPEG bytes, info).
    The frames start..start+count-1 of the loop, COLS in a row. info: cols, count, start, total, w, h, back,
    cadence, marks (how many different marks play), events (per frame: how many of the marks looked at are on it), ms."""
    from PIL import Image
    RC = _mod("ph_film_recipe")
    t0 = time.time()
    w, h = (int(_num(q, k, EDGE[0], EDGE[1], d)) for k, d in (("w", 640), ("h", 480)))
    total = int(_num(q, "total", TOTAL[0], TOTAL[1], 120))
    loop = int(_num(q, "loop", 0, 4096, 0))
    if loop > 0:
        total = min(total, loop)
    start = int(_num(q, "start", 0, total - 1, 0))
    count = int(min(_num(q, "count", 1, BLOCK, BLOCK), total - start))
    seed, damage = int(_num(q, "seed", 0, 2 ** 53, 0)), _num(q, "damage", 0, 4, 1)
    size, lw, gate = _num(q, "size", 0.1, 4, 1), _num(q, "lw", 0.1, 2, 1), _num(q, "gate", 0, 1, 1)
    blend = str(q.get("blend") or RC.AS_FOUND)
    fl, wv = _num(q, "flicker", 0, 1, 0), _num(q, "weave", 0, 1, 0)
    back = str(q.get("back") or BACKS[0])
    back = back if back in BACKS else BACKS[0]
    with _lock:                                            # one film at a time: the makers and the World are kept per recipe
        bank = _bank(q, seed)
        if q.get("vary_fx"):                               # FX Film's own flicker and weave at its seed
            vf = _mod("ph_fx_core").vary_factors(max(0, int(q["vary_fx"][0])), seed, min(max(float(q["vary_fx"][1]), 0.0), 2.0))
            fl, wv = min(1.0, fl * vf["flicker"]), min(1.0, wv * vf["weave"])
        cad = (bank.get("recipe") or {}).get("cadence")
        smp = sample_of(q.get("sample"), bank)
        rows = (count + COLS - 1) // COLS
        sheet = np.zeros((rows * h, COLS * w, 3), np.uint8)
        said, events = back, []
        v = RC.view_of(q.get("view"))
        wd = RC.world(bank, loop if loop > 0 else RC.HORIZON, seed, w, h, damage, size, lw, blend) if bank["pieces"] and damage > 0 else None
        made = _mod("ph_film_synth").FRESH_SET
        for k in range(count):
            shot = start + k
            held = RC.hold(shot, cad)
            pic, said = background(back, smp, held, total, w, h, q.get("node"))
            pic = projector(pic, held, fl, wv, seed, loop)
            y = RC.frame(pic, bank, seed, held, loop, damage, size, lw, blend, gate, shot=shot, view=q.get("view"),
                         other=lambda f: projector(background(back, smp, f % total, total, w, h, q.get("node"))[0], f, fl, wv, seed, loop)) if bank["pieces"] else pic
            sheet[(k // COLS) * h:(k // COLS + 1) * h, (k % COLS) * w:(k % COLS + 1) * w] = (np.clip(np.asarray(y)[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            # how many of the marks looked at are on this picture (the pane's strip: where in the loop they are)
            events.append(0 if wd is None else sum(1 for _j, e, _i in wd.at(held) if v is None or ("made:" if e["p"].get("set") == made else "picked:") + e["kind"] in v["marks"]))
    b = io.BytesIO()
    Image.fromarray(sheet).save(b, "JPEG", quality=QUALITY, subsampling=0)
    info = {"events": events, "cols": COLS, "count": count, "start": start, "total": total, "w": w, "h": h, "back": said, "sample": smp,
            "cadence": cad if isinstance(cad, (int, float)) and not isinstance(cad, bool) else 0,
            "marks": {"made": sum(p.get("set") == made for p in bank["pieces"]), "picked": sum(p.get("set") != made for p in bank["pieces"])},
            "ms": int((time.time() - t0) * 1000)}
    return b.getvalue(), info


async def handle_monitor(request):
    import asyncio
    from aiohttp import web
    try:
        q = await request.json()
        jpg, info = await asyncio.get_running_loop().run_in_executor(None, render_block, q)
        return web.Response(body=jpg, content_type="image/jpeg", headers={"X-PLS-Monitor": json.dumps(info, separators=(",", ":")), "Cache-Control": "no-store"})
    except Exception as e:
        return web.json_response({"ok": False, "error": "%s" % e}, status=400)


async def handle_timeline(request):
    import asyncio
    from aiohttp import web
    try:
        q = await request.json()
        return web.json_response(dict(await asyncio.get_running_loop().run_in_executor(None, timeline_of, q), ok=True), headers={"Cache-Control": "no-store"})
    except Exception as e:
        return web.json_response({"ok": False, "error": "%s" % e}, status=400)


def edit_of(q):
    """v1709: one step of setting marks by hand -- q as timeline_of takes it, and track, op, ids, by, value, at as
    ph_film_recipe.edit() -> {marks: the track's new list for the film's settings, ids, view, clip}."""
    RC = _mod("ph_film_recipe")
    w, h = (int(_num(q, k, EDGE[0], EDGE[1], d)) for k, d in (("w", 640), ("h", 480)))
    loop = int(_num(q, "loop", 0, 4096, 0))
    seed, damage = int(_num(q, "seed", 0, 2 ** 53, 0)), _num(q, "damage", 0, 4, 1)
    ids = [int(i) for i in (q.get("ids") if isinstance(q.get("ids"), list) else [])]
    with _lock:
        bank = _bank(q, seed)
        if not (bank.get("recipe") or {}).get("clip"):       # nothing on the timeline yet: the clip's length was not needed so far
            bank = dict(bank, recipe=dict(bank.get("recipe") or {}, clip=int(_num(q, "clip", 0, 100000, 0))))
        return RC.edit(bank, seed, str(q.get("track") or ""), str(q.get("op") or ""), ids, int(_num(q, "by", -100000, 100000, 0)), _num(q, "value", 0, 100000, 1),
                       int(_num(q, "at", 0, 100000, 0)), loop, damage, w, h, _num(q, "size", 0.1, 4, 1), _num(q, "lw", 0.1, 2, 1), str(q.get("blend") or RC.AS_FOUND))


async def handle_edit(request):
    import asyncio
    from aiohttp import web
    try:
        q = await request.json()
        return web.json_response(dict(await asyncio.get_running_loop().run_in_executor(None, edit_of, q), ok=True), headers={"Cache-Control": "no-store"})
    except Exception as e:
        return web.json_response({"ok": False, "error": "%s" % e}, status=400)


def preset_op(q):
    """v1704: the timeline presets. q: {op: "list" | "load" | "save" | "delete", name, time, timeline} ->
    list: {built: the timing recipes, saved: names}; load: {name, time, timeline, built}; save: {name}; delete: {gone}."""
    RC = _mod("ph_film_recipe")
    op = str(q.get("op") or "list")
    if op == "load":
        p = RC.preset_load(q.get("name"))
        if p is None:
            raise ValueError("no preset of that name")
        return p
    if op == "save":
        return {"name": RC.preset_save(q.get("name"), q.get("time"), q.get("timeline"), marks=q.get("marks"))}
    if op == "delete":
        return {"gone": RC.preset_delete(q.get("name"))}
    return {"built": list(RC.PRESETS_BUILT), "saved": RC.preset_names()}


async def handle_preset(request):
    from aiohttp import web
    try:
        return web.json_response(dict(preset_op(await request.json()), ok=True), headers={"Cache-Control": "no-store"})
    except Exception as e:
        return web.json_response({"ok": False, "error": "%s" % e}, status=400)


def register_monitor_routes():
    """/pls/film/monitor, bare and under /api, as every pack route."""
    try:
        from server import PromptServer
        app = PromptServer.instance.app
    except Exception as e:
        print("[PLS] film monitor routes not registered: %s" % e)
        return 0
    n = 0
    for p in ("/pls/film/monitor", "/api/pls/film/monitor"):
        try:
            app.router.add_route("POST", p, handle_monitor)
            n += 1
        except Exception as e:
            print("[PLS] film monitor route %s: %s" % (p, e))
    for p in ("/pls/film/timeline/edit", "/api/pls/film/timeline/edit"):     # v1709
        try:
            app.router.add_route("POST", p, handle_edit)
            n += 1
        except Exception as e:
            print("[PLS] film timeline edit route %s: %s" % (p, e))
    for p in ("/pls/film/timeline/preset", "/api/pls/film/timeline/preset"):     # v1704
        try:
            app.router.add_route("POST", p, handle_preset)
            n += 1
        except Exception as e:
            print("[PLS] film timeline preset route %s: %s" % (p, e))
    for p in ("/pls/film/timeline", "/api/pls/film/timeline"):     # v1698
        try:
            app.router.add_route("POST", p, handle_timeline)
            n += 1
        except Exception as e:
            print("[PLS] film timeline route %s: %s" % (p, e))
    return n


class ULSFilmMonitor:
    DESCRIPTION = (
        "Puts a film's damage together and plays it in a loop before anything runs. Two sources say what the marks LOOK "
        "like: a Defect Bank (picked defects of the library, `bank`) and a Defect Generator (marks made from a seed, "
        "`generator`) -- one of them or both. This node says how damaged the film is (wear and damage, on top), how often "
        "and how strong each kind comes, which kinds play, and what else happens to the film: light leaks, slips, the frame "
        "window, how the wear runs along the reel. Its `film` goes into FX Film's `bank`. vary_by_seed draws another "
        "constellation for every seed, near ones for near seeds; wear and damage are not touched by it. Every frame of the "
        "pane is made by the functions the run uses. An older workflow, in which the Defect Bank carries everything and this "
        "node stands beside FX Film, plays as it did.")
    CATEGORY = "Polyhedron/FX"
    FUNCTION = "show"
    RETURN_TYPES = ("DEFECT_BANK", "STRING")
    RETURN_NAMES = ("film", "report")
    OUTPUT_TOOLTIPS = ("The film put together: into FX Film's `bank`.", "What the film holds.")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        RC = _mod("ph_film_recipe")
        return {
            "required": {
                "wear": (list(RC.WEAR), {"default": RC.WEAR_DEFAULT,
                    "tooltip": "How damaged the film is, on top of everything: from a clean professional print with a mark now and then "
                    "(faint, light wear) to stock that is damaged all through (badly scratched). It sets how often and how strong "
                    "each kind comes; numbers of your own in the pane go on top. vary_by_seed does not touch it."}),
                "damage": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                    "tooltip": "The fine control of wear: 1 = as the wear level says, 0.5 = half as often and weaker, 2 = twice as often and "
                    "stronger, 0 = clean. FX Film's own damage multiplies it."}),
                "vary_by_seed": ("BOOLEAN", {"default": False, "label_on": "on", "label_off": "off",
                    "tooltip": "Random constellation, tied to a seed: which marks come, where and when, and how the kinds stand to each "
                    "other -- what one kind has more, the others have less, so wear and damage stay what you set. Near seeds give "
                    "near films (about one mark in six is another one), sixteen seeds on nothing of the first is left. off = "
                    "exactly the settings."}),
                "vary_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                    "tooltip": "The seed the constellation follows. Wire the seed of the run here (Seed node)."}),
                "vary_amount": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "How far the kinds may move against each other: 0.5 = close to the settings, 2 = far; 0 = no variation."}),
                "film": ("STRING", {"default": "", "tooltip": "The settings made in the pane (numbers per kind, kinds left out, the switches), "
                    "kept in the workflow. Empty and no Defect Generator wired: the Defect Bank's own recipe plays."}),
            },
            "optional": {
                "bank": ("DEFECT_BANK", {"tooltip": "A Defect Bank (kind library): the picked defects. The pane reads it as it stands -- nothing has to run."}),
                "generator": ("DEFECT_BANK", {"tooltip": "A Defect Generator: marks made from a seed. Alone or together with a Defect Bank."}),
                "image": ("IMAGE", {"tooltip": "Optional: the picture or clip the film is shown on after a run (background 'picture'): its first 121 frames, 640 px on the long edge."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def show(self, wear="worn print", damage=1.0, vary_by_seed=False, vary_seed=0, vary_amount=1.0, film="", bank=None, generator=None,
             image=None, unique_id=None):
        RC = _mod("ph_film_recipe")
        out, how = RC.composed(bank, generator, film, wear, damage)
        r = out.get("recipe") or {}
        made = _mod("ph_film_synth").FRESH_SET
        n_made = sum(p.get("set") == made for p in out["pieces"])
        lines = ["Polyhedron Film Composer -- " + ("the film put together here" if how == "composed" else
                                                   "nothing is set here and no Defect Generator is wired: the Defect Bank's own recipe plays"),
                 "  marks: %d made by the generator, %d picked from the library" % (n_made, len(out["pieces"]) - n_made)]
        if how == "composed":
            lines.append("  wear: %s, damage %.2f%s" % (r.get("wear"), float(damage), " -- look '%s'" % r["look"] if r.get("look") else ""))
        if vary_by_seed and float(vary_amount) > 0.0:
            out = RC.varied(out, int(vary_seed), 0, float(vary_amount))
            lines.append("  constellation varied by seed %d, amount %.2f (wear and damage are not touched; the numbers below are this seed's)" % (int(vary_seed), float(vary_amount)))
        lines += RC.describe(out, float(r.get("damage", 1.0)))
        txt = "\n".join(lines)
        print("[PLS] " + txt.replace("\n", " |"), flush=True)
        item = {"frames": 0, "w": 0, "h": 0, "stamp": int(time.time() * 1000)}
        if image is not None:
            n, h, w = keep_picture(unique_id, image)
            item.update(frames=n, w=w, h=h, clip=int(image.shape[0]) if hasattr(image, "shape") and len(image.shape) == 4 else 1)     # v1700: clip = all its frames
            print("[PLS] Film Composer: %d frame(s) of %d x %d kept as the background 'picture'" % (n, w, h), flush=True)
        return {"ui": {"pls_film_monitor": [item]}, "result": (out, txt)}

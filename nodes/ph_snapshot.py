"""ph_snapshot.py -- server side of Polyhedron Snapshot (web/js/ph_snapshot.js).

Frank 02.12.: a node like Align that sits at the top and takes the whole
(run) workflow as one picture in high resolution. The browser draws the graph
tile by tile (the frontend's own canvas, nothing on screen moves) and sends
every tile here at once -- nothing piles up in the browser. Here the tiles
land on disk one by one; "finish" sews them into one PNG strip by strip with
an own PNG writer, so only one row of tiles is ever in memory, never the
whole picture ("immer ans OOM denken"). The workflow goes into the PNG as the
'workflow' text chunk, so the picture loads back into ComfyUI.

Routes (bare and under /api, as every pack route):
  POST /pls/snapshot/start   {"name": str}                 -> {"session", "folder"}
  POST /pls/snapshot/tile    ?session=&r=&c=  body = PNG   -> {"ok": true}
  POST /pls/snapshot/finish  {"session", "rows", "cols", "tile", "width",
                              "height", "workflow", "stitch", "keep_tiles"}
                                                           -> {"file", "folder", "tiles"}

Where it lands: output/<YYYY-MM-DD>/SNAPSHOT/PH_<hhmmss>_<name>/ -- the
picture as PH_<hhmmss>_<name>.png, the tiles in tiles/r000_c000.png.
v1553: a shot of a run whose Saves wrote to a Run node's folder (start with
that run's "prompt_id") lands IN the run folder: 00_WORKFLOW.png beside
01_..., 02_... (each group: 00_WORKFLOW_<group>.png); kept tiles in
00_WORKFLOW/tiles/. Without a run folder: as before.
"""
import json
import os
import re
import struct
import time
import zlib

SUBDIR = "SNAPSHOT"
_SESSIONS = {}          # session id -> absolute folder
_TARGETS = {}           # v1553: session folder -> the picture's path when it goes into a run folder
MAX_SIDE = 65535        # PNG and PIL limits; the browser plans far below this
MAX_TILE = 8192


def safe_name(name, fallback="workflow"):
    """A file-name part: letters, digits, '-', '_' only, at most 60 chars."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "")).strip("_")[:60]
    return s or fallback


def output_root():
    try:
        import folder_paths
        return folder_paths.get_output_directory()
    except Exception:
        return os.path.join(os.getcwd(), "output")


def new_session(name, root=None, now=None, run_folder=None):
    """Make the session folder; returns (session id, absolute folder). v1553: run_folder (relative to output, the
    Run node's folder of the run shown) -> the picture goes there as 00_WORKFLOW[_<name>].png, the working folder
    is 00_WORKFLOW[_<name>]/ beside it (only kept tiles stay in it)."""
    if run_folder:
        stem = "00_WORKFLOW" if safe_name(name) == "workflow" else "00_WORKFLOW_" + safe_name(name)
        rf = [seg for seg in str(run_folder).replace("\\", "/").split("/") if seg and seg not in (".", "..")]
        dest = os.path.join(root or output_root(), *rf)
        base, k, pic = stem, 2, os.path.join(dest, stem + ".png")
        while os.path.exists(pic) or os.path.exists(os.path.join(dest, stem)):
            stem = "%s_%d" % (base, k)
            pic = os.path.join(dest, stem + ".png")
            k += 1
        folder = os.path.join(dest, stem)
        os.makedirs(os.path.join(folder, "tiles"), exist_ok=True)
        sid = stem + "_" + format(int(time.time() * 1000) % 1000000, "06d")
        _SESSIONS[sid] = folder
        _TARGETS[folder] = pic
        return sid, folder
    t = time.localtime(now if now is not None else time.time())
    day = time.strftime("%Y-%m-%d", t)
    stem = "PH_%s_%s" % (time.strftime("%H%M%S", t), safe_name(name))
    folder = os.path.join(root or output_root(), day, SUBDIR, stem)
    base, k = folder, 2
    while os.path.exists(folder):
        folder = "%s_%d" % (base, k)
        k += 1
    os.makedirs(os.path.join(folder, "tiles"), exist_ok=True)
    sid = os.path.basename(folder) + "_" + format(int(time.time() * 1000) % 1000000, "06d")
    _SESSIONS[sid] = folder
    return sid, folder


def tile_path(folder, r, c):
    return os.path.join(folder, "tiles", "r%03d_c%03d.png" % (int(r), int(c)))


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def _load_rgb(path):
    from PIL import Image
    import numpy as np
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def json_ascii(workflow):
    """The workflow as ASCII JSON text for the PNG's tEXt chunk. A dict is dumped with ensure_ascii; a JSON STRING (as
    the frontend sends it, JSON.stringify keeps the real characters) gets every non-ASCII character as a JSON escape
    \\uXXXX (a surrogate pair above the BMP). v1539: before, the ascii encode with backslash escapes wrote Python's \\xb7 for a middle
    dot -- no JSON escape, so the picture's workflow did not parse and ComfyUI could not load it back."""
    if not isinstance(workflow, str):
        return json.dumps(workflow, ensure_ascii=True, separators=(",", ":"))
    out = []
    for ch in workflow:
        o = ord(ch)
        if o < 128:
            out.append(ch)
        elif o < 0x10000:
            out.append("\\u%04x" % o)
        else:
            o -= 0x10000
            out.append("\\u%04x\\u%04x" % (0xD800 + (o >> 10), 0xDC00 + (o & 0x3FF)))
    return "".join(out)


def stitch_tiles(folder, rows, cols, tile, width, height, out_path, workflow=None):
    """Sew tiles/rRRR_cCCC.png into one RGB PNG, one row of tiles at a time.

    tile = the full tile side; the last column / row may be narrower / lower.
    workflow: a JSON-able object or a JSON string, stored as the 'workflow'
    text chunk (ASCII JSON via json_ascii, so a plain tEXt that ComfyUI loads back). Returns out_path.
    """
    import numpy as np
    rows, cols, tile, width, height = int(rows), int(cols), int(tile), int(width), int(height)
    if not (0 < width <= MAX_SIDE and 0 < height <= MAX_SIDE and 0 < tile <= MAX_TILE):
        raise ValueError("size out of range")
    if rows != -(-height // tile) or cols != -(-width // tile):
        raise ValueError("rows/cols do not match the size")
    tmp = out_path + ".part"
    comp = zlib.compressobj(6)
    with open(tmp, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
        if workflow is not None:
            f.write(_chunk(b"tEXt", b"workflow\x00" + json_ascii(workflow).encode("ascii")))
        pending = []
        size = 0
        for r in range(rows):
            th = min(tile, height - r * tile)
            band = np.zeros((th, width, 3), dtype=np.uint8)
            for c in range(cols):
                tw = min(tile, width - c * tile)
                p = tile_path(folder, r, c)
                if os.path.exists(p):
                    a = _load_rgb(p)
                    h, w = min(a.shape[0], th), min(a.shape[1], tw)
                    band[:h, c * tile:c * tile + w] = a[:h, :w]
            for y in range(th):
                pending.append(comp.compress(b"\x00" + band[y].tobytes()))
                size += len(pending[-1])
                if size >= 1 << 20:
                    f.write(_chunk(b"IDAT", b"".join(pending)))
                    pending, size = [], 0
            del band
        pending.append(comp.flush())
        f.write(_chunk(b"IDAT", b"".join(pending)))
        f.write(_chunk(b"IEND", b""))
    os.replace(tmp, out_path)
    return out_path


def finish(folder, rows, cols, tile, width, height, workflow=None, stitch=True, keep_tiles=False):
    """Stitch (if asked) and tidy up; returns {"file", "folder", "tiles"}."""
    out = None
    target = _TARGETS.get(folder)
    if stitch:
        out = target or os.path.join(folder, os.path.basename(folder) + ".png")
        stitch_tiles(folder, rows, cols, tile, width, height, out, workflow)
    tiles_dir = os.path.join(folder, "tiles")
    if workflow is not None and (keep_tiles or not stitch):
        with open(os.path.join(folder, "workflow.json"), "w", encoding="utf-8") as f:
            f.write(workflow if isinstance(workflow, str) else json.dumps(workflow, indent=1))
        with open(os.path.join(tiles_dir, "layout.json"), "w", encoding="utf-8") as f:
            json.dump({"rows": int(rows), "cols": int(cols), "tile": int(tile),
                       "width": int(width), "height": int(height)}, f)
    if stitch and not keep_tiles:
        for n in os.listdir(tiles_dir):
            if re.fullmatch(r"r\d{3}_c\d{3}\.png|layout\.json", n):
                os.remove(os.path.join(tiles_dir, n))
        try:
            os.rmdir(tiles_dir)
        except OSError:
            pass
        if target:                                        # v1553: no empty working folder left in the run folder
            try:
                os.rmdir(folder)
            except OSError:
                pass
    if target:
        folder = os.path.dirname(target)
    return {"file": out, "folder": folder, "tiles": tiles_dir if os.path.isdir(tiles_dir) else None}


def _rel(path):
    if not path:
        return None
    try:
        return os.path.relpath(path, output_root()).replace(os.sep, "/")
    except ValueError:
        return path


# ------------------------------------------------------------------ routes
async def handle_start(request):
    from aiohttp import web
    try:
        body = await request.json()
    except Exception:
        body = {}
    rf = None
    if body.get("prompt_id"):                             # v1553: the shot of a run -> into its Run folder
        try:
            try:
                from . import ph_save_util as SU
            except ImportError:
                import ph_save_util as SU
            rf = SU.run_folder_of(str(body.get("prompt_id")))
        except Exception:
            rf = None
    sid, folder = new_session(body.get("name"), run_folder=rf)
    return web.json_response({"session": sid, "folder": _rel(folder), "run_folder": rf})


async def handle_tile(request):
    from aiohttp import web
    q = request.rel_url.query
    folder = _SESSIONS.get(q.get("session", ""))
    if not folder:
        return web.json_response({"error": "unknown session"}, status=404)
    try:
        r, c = int(q.get("r", "")), int(q.get("c", ""))
    except ValueError:
        return web.json_response({"error": "bad tile index"}, status=400)
    if not (0 <= r < 1000 and 0 <= c < 1000):
        return web.json_response({"error": "bad tile index"}, status=400)
    data = await request.read()
    if not data.startswith(b"\x89PNG"):
        return web.json_response({"error": "not a PNG"}, status=400)
    p = tile_path(folder, r, c)
    with open(p + ".part", "wb") as f:
        f.write(data)
    os.replace(p + ".part", p)
    return web.json_response({"ok": True})


async def handle_finish(request):
    from aiohttp import web
    body = await request.json()
    folder = _SESSIONS.get(body.get("session", ""))
    if not folder:
        return web.json_response({"error": "unknown session"}, status=404)
    try:
        import asyncio
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, lambda: finish(
            folder, body["rows"], body["cols"], body["tile"], body["width"], body["height"],
            body.get("workflow"), bool(body.get("stitch", True)), bool(body.get("keep_tiles", False))))
    except Exception as e:
        return web.json_response({"error": str(e)}, status=400)
    _SESSIONS.pop(body.get("session", ""), None)
    return web.json_response({"file": _rel(res["file"]), "folder": _rel(res["folder"]), "tiles": _rel(res["tiles"])})


def register_snapshot_routes():
    try:
        from server import PromptServer
        app = PromptServer.instance.app
    except Exception as e:
        print("[PLS] Snapshot routes not registered: %s" % e)
        return 0
    n = 0
    for method, path, fn in (("POST", "/pls/snapshot/start", handle_start),
                             ("POST", "/pls/snapshot/tile", handle_tile),
                             ("POST", "/pls/snapshot/finish", handle_finish)):
        for p in (path, "/api" + path):
            try:
                app.router.add_route(method, p, fn)
                n += 1
            except Exception as e:
                print("[PLS] could not add route %s %s: %s" % (method, p, e))
    return n

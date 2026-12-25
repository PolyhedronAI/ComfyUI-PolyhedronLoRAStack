"""
Polyhedron film line -- server-side routes of the Film Emulsion and the Defect Bank (self-contained).

One module a node family, as ph_filter_routes.py: nodes/uls_routes.py keeps the LoRA Stack's routes and is not opened
for this. The Film Composer, the Defect Generator, the FX family and the Snapshot register their routes from their own
modules.

Every name a caller sends is reduced to a plain file name; the folders are fixed (ComfyUI/user/polyhedron and the
pack's shipped sets), so nothing else on the host can be reached. Heavy modules are imported inside the handlers.

Routes, each under the bare path and the /api alias:
    GET  /uls/grain/profile      the fitted numbers of a grain profile
    POST /uls/grain/import       a grain scan / analogue photo / short film scan dropped on the Film Emulsion
    GET  /uls/defects/list       the defect library: sets, kinds, facts
    GET  /uls/defects/thumb      one defect's tile
    GET  /uls/defects/mix        a wear level's picks
    GET  /uls/defects/recipe     saved recipes
    POST /uls/defects/recipe
    POST /uls/defects/hide | made | keep
"""

import asyncio
import json
import os
import shutil

from aiohttp import web

from .ph_media_routes import _lan_deny


async def handle_grain_profile_get(request: web.Request) -> web.Response:
    """v1576: a saved grain profile's fitted grain values for the Film Emulsion's locked fields. Only numbers and
    the film kind leave -- the name is basename-sanitized, nothing outside grain_profiles is reachable."""
    name = os.path.basename(request.query.get("name", ""))
    if not name or name == "none":
        return web.Response(status=400, text="Missing 'name' parameter")
    from . import ph_userdata as _UD
    path = _UD.grain_profile_path(name)
    if not path:
        return web.Response(status=404, text=f"Profile not found: {name}")
    try:
        from .ph_grain_profile import load as _gload
        prof = _gload(path)
        fit = prof.get("fit") if isinstance(prof.get("fit"), dict) else None
        out = None
        if fit:
            out = {k: float(fit[k]) for k in ("grain_um", "grain", "size_variation", "clumping", "colour_grain",
                                              "scan_um") if isinstance(fit.get(k), (int, float))}
            out["film"] = "black and white" if fit.get("film") == "black and white" else "colour"
        return web.json_response({"name": name, "bw": bool(prof.get("bw")), "fit": out})
    except Exception as e:
        return web.Response(status=500, text=f"Profile unreadable: {e}")


async def handle_defects_list(request: web.Request) -> web.Response:
    """v1628: GET -> the film defect library for the Defect Bank's browser: sets, kinds and the facts of every defect
    (no shapes, no paths below the library folder)."""
    from . import ph_film_library as _LB
    try:
        return web.json_response(dict(await asyncio.to_thread(_LB.listing), ok=True))
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=500)


async def handle_defects_mix(request: web.Request) -> web.Response:
    """v1641: GET ?level=&seed=&set= -> a wear level drawn from the library by its fixed rules: {picks, kinds, level}.
    set empty = every set; the level must be one of ph_film_recipe.WEAR."""
    from . import ph_film_library as _LB
    from . import ph_film_recipe as _RC
    lv = request.query.get("level", "")
    if lv not in _RC.WEAR:
        return web.json_response({"ok": False, "error": "unknown wear level", "levels": list(_RC.WEAR)}, status=400)
    try:
        seed = int(request.query.get("seed", "0")) & 0x7FFFFFFF
    except ValueError:
        seed = 0
    st = request.query.get("set", "")
    try:
        picks = await asyncio.to_thread(_LB.mix, lv, seed, [st] if st else None)
        return web.json_response({"ok": True, "picks": picks, "kinds": _RC.wear_kinds(lv), "level": lv, "seed": seed})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=500)


async def handle_defects_thumb(request: web.Request) -> web.Response:
    """v1628: GET ?set=&id= -> the running thumbnail (animated WebP) of one defect; drawn once if it is missing. The
    set must be one that is there, the id has a fixed form -- no path comes in from outside."""
    from . import ph_film_library as _LB
    try:
        if request.query.get("made"):                          # v1684: a mark of the generator, not in the library
            data = await asyncio.to_thread(_LB.made_thumb, request.query.get("id", ""))
        else:
            data = await asyncio.to_thread(_LB.thumb, request.query.get("set", ""), request.query.get("id", ""))
    except Exception as e:
        return web.Response(status=500, text="thumbnail failed: %s" % e)
    if data is None:
        return web.Response(status=404, text="no such defect")
    return web.Response(body=data, content_type="image/webp", headers={"Cache-Control": "private, max-age=86400"})


async def handle_defects_made(request: web.Request) -> web.Response:
    """v1684: POST {picks: the recipe text} -> the marks its generator makes, as tiles. Nothing is written."""
    from . import ph_film_library as _LB
    try:
        body = await request.json()
        return web.json_response(dict(await asyncio.to_thread(_LB.made, str(body.get("picks") or "")), ok=True))
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_defects_keep(request: web.Request) -> web.Response:
    """v1684: POST {id, picks} -> one mark of the generator written into the library's set "from_generator"; the id has
    a fixed form and the mark is made here, so nothing from outside is written."""
    _deny = _lan_deny(request)
    if _deny is not None:
        return _deny
    from . import ph_film_library as _LB
    try:
        body = await request.json()
        q = await asyncio.to_thread(_LB.keep, str(body.get("id") or ""), str(body.get("picks") or ""))
        return web.json_response({"ok": True, "item": q} if q else {"ok": False, "error": "the recipe does not make this mark any more"}, status=200 if q else 404)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_defects_hide(request: web.Request) -> web.Response:
    """v1628: POST {ids: [...], hidden: bool} -> takes defects out of the library's view, or brings them back. Only
    defects/hidden.json is written; no defect file is touched."""
    _deny = _lan_deny(request)
    if _deny is not None:
        return _deny
    from . import ph_film_library as _LB
    try:
        body = await request.json()
        ids = body.get("ids")
        if not isinstance(ids, list) or not ids or not isinstance(body.get("hidden"), bool):
            return web.json_response({"ok": False, "error": "ids (a list) and hidden (true or false) are needed"}, status=400)
        now = await asyncio.to_thread(_LB.set_hidden, ids[:5000], body["hidden"])
        return web.json_response({"ok": True, "hidden": len(now)})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=500)


async def handle_defects_recipe_get(request: web.Request) -> web.Response:
    """v1629: GET -> the names of the saved recipes; GET ?name= -> one of them as the browser keeps a selection."""
    from . import ph_film_recipe as _RC
    try:
        name = request.query.get("name")
        if not name:
            return web.json_response({"ok": True, "names": _RC.names()})
        bank = await asyncio.to_thread(_RC.load, name)
        if bank is None:
            return web.json_response({"ok": False, "error": "no recipe of that name"}, status=404)
        return web.json_response({"ok": True, "name": name, "picks": json.loads(_RC.as_text(bank))})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=500)


async def handle_defects_recipe_post(request: web.Request) -> web.Response:
    """v1629: POST {name, picks} -> the selection saved as a recipe under the user folder (the name becomes a safe stem)."""
    _deny = _lan_deny(request)
    if _deny is not None:
        return _deny
    from . import ph_film_recipe as _RC
    try:
        body = await request.json()
        name, n, missing = await asyncio.to_thread(_RC.save, str(body.get("name") or ""), str(body.get("picks") or ""))
        return web.json_response({"ok": True, "name": name, "defects": n, "missing": len(missing), "names": _RC.names()})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


GRAIN_IMPORT_MAX = 600 * 1024 * 1024     # v1621: a grain file dropped on the Film Emulsion (6000 px scans, short clips)


async def handle_grain_import(request: web.Request) -> web.Response:
    """v1621: POST multipart (file, name, format, mode) -> the file measured into a grain profile, saved in the
    user's grain_profiles. The upload goes to a private temp folder that is removed afterwards; the name is reduced
    to a safe stem; nothing is written into the pack."""
    _deny = _lan_deny(request)
    if _deny is not None:
        return _deny
    import tempfile
    from . import ph_grain_profile as _G
    from . import ph_film_emulsion as _FE
    try:
        reader = await request.multipart()
    except Exception as e:
        return web.json_response({"ok": False, "error": f"not a multipart upload: {e}"}, status=400)
    tmpd = tempfile.mkdtemp(prefix="pls_grain_")
    fields, src = {}, None
    try:
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "file":
                raw = os.path.basename(getattr(part, "filename", "") or "")
                ext = os.path.splitext(raw)[1].lower()
                if ext not in _G.IMG_EXT + _G.VIDEO_EXT:
                    return web.json_response({"ok": False, "error": f"not a picture or video: {raw}"}, status=400)
                src = os.path.join(tmpd, "upload" + ext)
                size = 0
                with open(src, "wb") as fh:
                    while True:
                        chunk = await part.read_chunk(256 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > GRAIN_IMPORT_MAX:
                            return web.json_response({"ok": False, "error": "the file is larger than %d MB"
                                                      % (GRAIN_IMPORT_MAX >> 20)}, status=413)
                        fh.write(chunk)
                fields.setdefault("name", os.path.splitext(raw)[0])
            else:
                fields[part.name] = (await part.text())[:200]
        if not src:
            return web.json_response({"ok": False, "error": "no file in the upload"}, status=400)
        stem = _G.safe_stem(fields.get("name", ""))
        if not stem:
            return web.json_response({"ok": False, "error": "no usable name"}, status=400)
        fmt = fields.get("format") if fields.get("format") in _FE.FORMATS else _FE.FORMAT_NAMES[0]
        mode = fields.get("mode") if fields.get("mode") in _G.MODES else "auto"
        log = []
        loop = asyncio.get_running_loop()
        prof, pj = await loop.run_in_executor(None, lambda: _G.import_file(src, stem, fmt, mode, None, log))
        print("[PLS] Grain import: %s -> %s" % (fields.get("name", ""), pj))
        return web.json_response({"ok": True, "name": stem, "bw": bool(prof.get("bw")),
                                  "report": _G.report_text(prof)})
    except Exception as e:
        return web.json_response({"ok": False, "error": f"import failed: {e}"}, status=500)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def register_film_routes():
    """Register the routes above, bare and under /api; a double registration is not an error."""
    try:
        from server import PromptServer
        app = PromptServer.instance.app
    except Exception as e:
        print(f"[PLS] film routes not registered: {e}")
        return 0
    n = 0
    for method, path, fn in (
            ("GET", "/uls/grain/profile", handle_grain_profile_get),
            ("POST", "/uls/grain/import", handle_grain_import),
            ("GET", "/uls/defects/list", handle_defects_list),
            ("GET", "/uls/defects/thumb", handle_defects_thumb),
            ("GET", "/uls/defects/mix", handle_defects_mix),
            ("GET", "/uls/defects/recipe", handle_defects_recipe_get),
            ("POST", "/uls/defects/recipe", handle_defects_recipe_post),
            ("POST", "/uls/defects/hide", handle_defects_hide),
            ("POST", "/uls/defects/made", handle_defects_made),
            ("POST", "/uls/defects/keep", handle_defects_keep)):
        for p in (path, "/api" + path):
            try:
                app.router.add_route(method, p, fn)
                n += 1
            except Exception as e:
                print(f"[PLS] film route {p}: {e}")
    return n

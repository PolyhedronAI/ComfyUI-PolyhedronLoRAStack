"""v1691: Polyhedron Defect Generator -- the marks of a film made from numbers, as a source of its own.

Until v1690 the generator lived inside the Defect Bank's recipe. Now there are two sources and a composer:

  Defect Bank        the picked defects of the library            } what the marks LOOK like
  Defect Generator   marks made new from a seed (this node)       }
  Film Composer      how damaged the film is, how often each kind comes, what else happens to the film

Either source runs alone into FX Film's `bank`, or both go into the Film Composer and its `film` into FX Film.
The seed decides what the marks look like; `cap` keeps the extreme forms out (ph_film_synth.CAP).

v1692: the pane shows the seed's marks as running tiles (tiles(), POST /pls/film/generator). A click puts a mark into
a selection of one's own (widget `picks`, names of marks -- ph_film_synth.ref_of); a selection plays instead of the
seed's stock. `random_seed` wired: that seed's stock plays and the selection rests.
"""
import json

SEEDS = 2147483647          # a seed is taken modulo this (the pane does the same)


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    return __import__(name)


class ULSDefectGenerator:
    DESCRIPTION = (
        "Makes film damage new from numbers -- running lines, scratches, hairs, dust, dirt and rub marks in every variety "
        "that was measured on real film. The seed decides what the marks look like; no file of the library is used. "
        "This node says what the marks LOOK like: how many different ones there are, how large each kind is, which "
        "varieties are made, and whether extreme forms are kept out. How often they come and what else happens to the film "
        "is set in the Film Composer (wire `generator` there). Alone it runs straight into FX Film's `bank`.")
    CATEGORY = "Polyhedron/FX"
    FUNCTION = "make"
    RETURN_TYPES = ("DEFECT_BANK", "IMAGE", "STRING")
    RETURN_NAMES = ("generator", "sheet", "report")
    OUTPUT_TOOLTIPS = ("The made marks: into the Film Composer's `generator`, or alone into FX Film's `bank`.",
                       "A running sheet of the marks.", "What was made.")

    @classmethod
    def INPUT_TYPES(cls):
        RC = _mod("ph_film_recipe")
        return {"required": {
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True,
                             "tooltip": "What the marks look like: every seed makes other marks, the same seed always the same ones."}),
            "variety": (list(RC.GEN_VARIETY), {"default": "normal",
                        "tooltip": "How many different marks are made of each kind: few = about 5 lines, 7 scratches, 11 hairs, 25 specks of dust, "
                        "18 of dirt, 4 rub marks; normal = 9, 12, 18, 42, 30, 6; very many = twice that. More marks make a film that "
                        "repeats itself less; how often a mark comes is the Film Composer's."}),
            "cap": ("BOOLEAN", {"default": True, "label_on": "capped (no extreme forms)", "label_off": "as measured (all forms)",
                                "tooltip": "Keeps the extreme forms out: hairs wound into knots or rings, scratches and rub marks across a quarter of "
                                "the frame, wavy running lines -- about one mark in twenty of what was measured. Another mark is made in its place."}),
            "shape": ("STRING", {"default": "", "tooltip": "The size of each kind and the varieties left out, set in the rows below and kept in the "
                                 "workflow, e.g. {\"hair\": {\"size\": 1.5, \"no\": [\"...\"]}}. Size 1 = as measured (0.25 to 4)."}),
            "picks": ("STRING", {"default": "", "tooltip": "Your own selection: the marks clicked in the pane, kept in the workflow. With a selection "
                                 "exactly these marks play, whatever the seed stands on. Empty: all marks of the seed play."}),
        }, "optional": {
            "random_seed": ("INT", {"forceInput": True, "tooltip": "Optional: a seed from outside (the Seed node). Wired, it decides the marks "
                                    "-- every run its own -- and your selection rests; the pane shows what that seed makes."}),
        }}

    def make(self, seed, variety="normal", cap=True, shape="", picks="", random_seed=None):
        RC, FD = _mod("ph_film_recipe"), _mod("ph_film_defects")
        try:
            shp = json.loads(str(shape or "").strip() or "{}")
        except Exception:
            raise ValueError("Defect Generator: shape is not readable -- set it in the rows of the node")
        hand = [] if random_seed is not None else _refs(picks)
        spec = RC.gen_spec(variety, int(seed if random_seed is None else random_seed) % SEEDS, shp, cap, hand)
        print("[PLS] Defect Generator: making the marks %s ..." % ("picked by hand (%d)" % len(hand) if hand else "of seed %d" % spec["seed"]), flush=True)
        text = RC.compose(None, spec, "", spec["level"])
        bank = RC.bank_of(text=text)
        bank["recipe"]["gen"] = spec
        ps = bank["pieces"]
        fr, shown = FD._mod_thumbs().running_sheet([(None, [p]) for p in ps], "made", limit=FD.FRESH_SHEET)
        kinds = ", ".join("%s %d" % (k, sum(p["type"] == k for p in ps)) for k in RC.KINDS if any(p["type"] == k for p in ps))
        lines = ["Polyhedron Defect Generator -- " + ("%d marks picked by hand (%s)" % (len(ps), kinds) if hand else "%d marks made from seed %d (%s)" % (len(ps), spec["seed"], kinds)),
                 "  the selection in the pane plays; seed, variety and cap only say what the pane offers" if hand else
                 "  variety: %s; %s" % (variety, "capped: no extreme forms" if spec["cap"] else "as measured: every form, the extreme ones too")]
        if random_seed is not None:
            lines.append("  random_seed is wired: its marks play" + (", the selection of %d rests" % len(_refs(picks)) if _refs(picks) else ""))
        if hand and len(ps) < len(hand):
            lines.append("  %d picked mark(s) could not be made again and are left out" % (len(hand) - len(ps)))
        if not ps:
            raise ValueError("Defect Generator: none of the picked marks could be made -- pick again in the pane")
        if spec["shape"]:
            lines.append("  shape: " + "; ".join("%s%s%s" % (k, " size x%g" % v["size"] if "size" in v else "", " without " + ", ".join(v["no"]) if v.get("no") else "") for k, v in spec["shape"].items()))
        if shown < len(ps):
            lines.append("  on the sheet: %d of %d" % (shown, len(ps)))
        lines.append("  alone into FX Film it plays as the wear level of its variety; in a Film Composer the composer says how often")
        return FD.ULSDefectBank._pieces_out(ps, fr, lines, bank["recipe"], bank["gates"])


def _refs(picks):
    try:
        v = json.loads(str(picks or "").strip() or "[]")
    except Exception:
        v = []
    return _mod("ph_film_synth").refs_of(v)


def tiles(q):
    """the pane's request {seed, variety, cap, shape, picks} -> {"items": the seed's marks as tiles, each with its name
    "ref", "picked": the selection's tiles (marks of any seed), "lost": names that could not be made again}."""
    RC, SY, LB = _mod("ph_film_recipe"), _mod("ph_film_synth"), _mod("ph_film_library")
    shape = q.get("shape") if isinstance(q.get("shape"), dict) else {}
    spec = RC.gen_spec(q.get("variety"), int(float(q.get("seed") or 0)) % SEEDS, shape, bool(q.get("cap", True)))
    drop = {k: v["no"] for k, v in spec["shape"].items() if v.get("no")}
    ps = SY.fresh(spec["level"], spec["seed"], None, cap=spec["cap"], drop=drop)
    items = [dict(t, ref=SY.ref_of(p, spec["cap"], drop.get(p["type"]))) for t, p in zip(LB.listed(ps), ps)]
    refs = SY.refs_of(q.get("picks"))
    mine, lost = SY.picked(refs)
    return {"items": items, "picked": [dict(t, ref=SY.ref_of(p, p_ref["c"], p_ref.get("no"))) for t, p, p_ref in zip(LB.listed(mine), mine, _made_refs(mine, refs))],
            "lost": lost, "seed": spec["seed"]}


def _made_refs(pieces, refs):
    """the names of the pieces that could be made, in their order."""
    by = {}
    for r in refs:
        by.setdefault((r["k"], r["s"], r["t"]), r)
    return [by[(p["type"], int(p["source"]["seed"][0]), int(p["source"]["seed"][2]))] for p in pieces]


async def handle_generator(request):
    import asyncio
    from aiohttp import web
    try:
        q = await request.json()
        return web.json_response(dict(await asyncio.get_running_loop().run_in_executor(None, tiles, q), ok=True))
    except Exception as e:
        return web.json_response({"ok": False, "error": "%s" % e}, status=400)


def register_generator_routes():
    """/pls/film/generator, bare and under /api, as every pack route."""
    try:
        from server import PromptServer
        app = PromptServer.instance.app
    except Exception as e:
        print("[PLS] defect generator routes not registered: %s" % e)
        return 0
    n = 0
    for p in ("/pls/film/generator", "/api/pls/film/generator"):
        try:
            app.router.add_route("POST", p, handle_generator)
            n += 1
        except Exception as e:
            print("[PLS] defect generator route %s: %s" % (p, e))
    return n

"""v1678: the Film Monitor -- a pane that plays a Defect Bank's recipe in a loop, every frame made by the run's functions.

  M1  ph_film_recipe.frame = FX Film's own chain (marks, light leaks, slip, shown on a wall, window), frame by frame,
      with the cadence's hold and the camera's frame for the beat; FX Film still lays in that order
  M2  the view: the kinds looked at alone, together, are the full film; a part switched out of the view is the chain
      without it; a view of everything is no view; made and picked marks are told apart
  M3  a block: BLOCK frames, COLS in a row, each the frame() of its background (JPEG, within a few levels); the
      loop's end and FX Film's loop_frames hold the count; the bank is made once per recipe
  M4  the background "picture": a run's frames are kept (640 px, 121 frames at most) and shown; before a run the
      sample clip stands in and the block says so
  M5  the pane's plain logic (run in node): browser constants = Python; what a recipe plays; a tick writes the
      recipe (group, kind, part) and refuses to leave nothing; eyes and "only"; the frame size; which block is asked
      next; the loop plays through what is there
  M6  the node: registered, no output, an output node, literal types; the route; the pane asks one block at a time
      and keeps the old film until the new one is there
  X   mutations: frame() without the light leaks -> M1 red; the view not telling made from picked -> M2 red; the
      loop not turning back at the end of what is there -> M5 red
"""
import hashlib, importlib.util, io, json, os, re, shutil, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def load(file, patch=()):
    src = open(os.path.join(NODES, file), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(file[:-3] + "_t", loader=None))
    m.__file__ = os.path.join(NODES, file); m.__package__ = ""
    exec(compile(src, file[:-3] + "_t", "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="plsmon_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC0
import ph_film_monitor as MO
import ph_film_library as LB
import ph_film_synth as SY
from PIL import Image
SEED, W, H = 2094697661, 128, 96
JSM = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
JSB = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
FXN = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
INIT = open(os.path.join(ROOT, "__init__.py"), encoding="utf-8").read()
LB.sets()
_ids = sorted(n[:-5] for n in os.listdir(os.path.join(LB.root(), SY.WEAR)) if n.endswith(".json") and n.split("_")[0] in ("dust", "scratch"))
PK = [{"set": SY.WEAR, "id": i, "often": 6} for i in [n for n in _ids if n.startswith("dust")][:6] + [n for n in _ids if n.startswith("scratch")][:6]]
REC = {"v": 2, "picks": PK, "play": "both", "level": "heavily worn", "seed": SEED, "fresh": True, "film": "colour", "leak": 40, "leak_tone": "burn", "gate": "projected",
       "slip": 30, "time": "steady", "cadence": 16, "kinds": {"dust": {"often": 60}, "scratch": {"often": 60}}}
T = lambda **k: json.dumps(dict(REC, **k))
yy, xx = np.mgrid[0:H, 0:W]
PIC = np.stack([0.25 + 0.5 * xx / W, 0.3 + 0.4 * yy / H, 0.5 + 0 * xx], -1).astype(np.float32)
FR = (0, 5, 11, 17, 23, 30, 41)


def chain(RC, b, k, cad, damage=0.9, gate=0.8, skip=()):
    """FX Film's _render_recipe, as it stands in nodes/ph_fx_nodes.py"""
    shot, f = k, RC.hold(k, cad)
    y = RC.lay(PIC, b, SEED, f, 0, damage, 1.0, 1.0, "auto (scratches light, dirt dark)")
    if "leak" not in skip:
        y = RC.light(y, b, damage, SEED, f, 0)
    if "slip" not in skip:
        y = RC.slip(y, b, damage, SEED, f, 0)
    if "screen" not in skip:
        y = RC.screen(y, b, damage, SEED, shot, 0)
    if "window" not in skip:
        y = RC.window(y, b, gate, SEED, f, 0, damage)
    return y


def m1(RC):
    b = RC.bank_of(text=T())
    lit = [k for k in range(0, 480, 3) if float(np.abs(RC0.light(PIC, b, 0.9, SEED, RC0.hold(k, 16), 0) - PIC).max()) > 0.05][:4]
    slp = [k for k in range(0, 480, 3) if float(np.abs(RC0.slip(PIC, b, 0.9, SEED, RC0.hold(k, 16), 0) - PIC).max()) > 0.05][:3]
    fr = sorted(set(FR) | set(lit) | set(slp))
    ok = all(np.array_equal(chain(RC0, b, k, 16), RC.frame(PIC, b, SEED, RC.hold(k, 16), 0, 0.9, 1.0, 1.0, "auto (scratches light, dirt dark)", 0.8, shot=k)) for k in fr)
    _need(ok and len(lit) >= 3 and len(slp) >= 2, "M1 frame() = FX Film's chain on %d frames (%d with a light leak, %d with a slip)" % (len(fr), len(lit), len(slp)))
    i = [FXN.find(s) for s in ("y = _RC.lay(np.asarray(_film(rgb, st, frame=frame), np.float32), recipe, rs, frame, rl, dm, rz, rw, rb)",
                               "y = _RC.slip(_RC.light(y, recipe, dm, rs, frame, rl), recipe, dm, rs, frame, rl)",
                               "y = _RC.screen(y, recipe, dm, rs, shot, rl)", "return _RC.window(y, recipe, rg, rs, frame, rl, dm, hair)")]   # AMENDED v1713: the hair on a wall
    _need(all(v > 0 for v in i) and i == sorted(i), "M1 FX Film lays in that order still (marks, light, slip, wall, window)")


def m2(RC):
    b = RC.bank_of(text=T())
    wd = RC.world(b, RC.HORIZON, SEED, W, H)
    full = list(wd.layers(0, 36))
    alone = [list(wd.layers(0, 36, show={m})) for m in RC.MARKS]
    _need(all(np.allclose(full[f][c], np.maximum.reduce([a[f][c] for a in alone]), atol=1e-6) for f in range(36) for c in (0, 1))
          and float(sum(l.sum() + d.sum() for l, d in full)) > 0, "M2 every row looked at alone, together = the full film")
    ink = {m: float(sum(l.sum() + d.sum() for l, d in a)) for m, a in zip(RC.MARKS, alone)}
    _need(ink["picked:dust"] > 0 and ink["picked:scratch"] > 0 and ink["made:dust"] > 0 and ink["picked:hair"] == 0 and ink["made:hair"] > 0,
          "M2 made and picked marks are told apart (picked dust %.1f, made dust %.1f, picked hair %.1f)" % (ink["picked:dust"], ink["made:dust"], ink["picked:hair"]))
    ok = True
    for part in RC.PARTS:
        v = {"parts": [p for p in RC.PARTS if p != part]}
        ok = ok and all(np.array_equal(chain(RC, b, k, 16, skip=(part,)), RC.frame(PIC, b, SEED, RC.hold(k, 16), 0, 0.9, 1.0, 1.0, "auto (scratches light, dirt dark)", 0.8, shot=k, view=v)) for k in FR)
    _need(ok, "M2 a part out of the view = the chain without it (leak, slip, screen, window)")
    _need(RC.view_of(None) is None and RC.view_of({"marks": list(RC.MARKS), "parts": list(RC.PARTS)}) is None and RC.view_of({}) is None
          and RC.view_of({"marks": ["made:dust", "x"], "parts": []}) == {"marks": {"made:dust"}, "parts": set()}, "M2 a view of everything is no view; unknown names are dropped")


def sheet(q):
    jpg, info = MO.render_block(q)
    return np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")).astype(np.float32) / 255.0, info


def m3(RC):
    q = {"picks": T(), "w": 160, "h": 160, "seed": SEED, "damage": 0.9, "gate": 0.8, "blend": "auto (scratches light, dirt dark)", "back": "grey", "start": 12, "count": 12, "total": 48}
    MO._banks.clear()
    a, info = sheet(q)
    _need(MO.BLOCK == 12 and MO.COLS == 4 and a.shape == (3 * 160, 4 * 160, 3) and info["count"] == 12 and info["start"] == 12 and info["total"] == 48 and info["cadence"] == 16
          and info["marks"]["picked"] == 12 and info["marks"]["made"] > 100, "M3 a block: 12 frames, 4 in a row (%s)" % (info,))
    b = RC.bank_of(text=T())
    grey = np.full((160, 160, 3), 0.5, np.float32)
    worst = 0.0
    for k in (0, 5, 11):
        want = RC.frame(grey, b, SEED, RC.hold(12 + k, 16), 0, 0.9, 1.0, 1.0, q["blend"], 0.8, shot=12 + k)
        got = a[(k // 4) * 160:(k // 4 + 1) * 160, (k % 4) * 160:(k % 4 + 1) * 160]
        worst = max(worst, float(np.abs(got - want).mean()))
    _need(worst < 0.012, "M3 each frame is frame() of its background (mean off %.4f, JPEG)" % worst)
    wd = RC.world(b, RC.HORIZON, SEED, 160, 160, 0.9, 1.0, 1.0, q["blend"])
    _need(info["events"] == [len(wd.at(RC.hold(12 + k, 16))) for k in range(12)] and max(info["events"]) > 0
          and MO.render_block(dict(q, view={"marks": ["picked:dust"], "parts": []}))[1]["events"] == [sum(1 for _j, e, _i in wd.at(RC.hold(12 + k, 16)) if e["kind"] == "dust" and e["p"].get("set") != SY.FRESH_SET) for k in range(12)],
          "M3 the block counts the marks on each picture, and those looked at alone (the pane's strip): %s" % info["events"])
    _need(len(MO._banks) == 1 and MO.render_block(dict(q, start=40))[1]["count"] == 8 and MO.render_block(dict(q, start=99))[1]["start"] == 47
          and MO.render_block(dict(q, loop=30, start=24))[1] ["total"] == 30, "M3 the loop's end and loop_frames hold the count; one bank for the recipe")
    v, _i = sheet(dict(q, view={"marks": [], "parts": []}, start=0))
    _need(float(np.abs(v - 0.5).max()) < 0.02, "M3 nothing looked at: the plain background")
    _need(MO.render_block(dict(q, picks="", w=160, h=160))[1]["marks"]["picked"] > 0, "M3 an empty recipe plays the starter mix, as the Defect Bank does")


def m4():
    q = {"picks": T(leak="none", slip="none", gate="none"), "w": 160, "h": 120, "seed": SEED, "damage": 0, "back": "picture", "sample": "noir", "start": 0, "count": 4, "total": 24, "node": "77"}
    MO._pictures.clear()
    a, info = sheet(q)
    _need(info["back"] == "sample clip", "M4 before a run: the sample clip stands in, and the block says so")
    clip = np.zeros((130, 480, 1280, 3), np.float32)
    clip[:, :, :, 1] = np.linspace(0.2, 0.8, 130)[:, None, None]
    n, h, w = MO.keep_picture("77", clip)
    b, info = sheet(q)
    _need((n, h, w) == (121, 240, 640) and info["back"] == "picture" and abs(float(b[:120, :160, 1].mean()) - 0.2) < 0.02 and abs(float(b[:120, 480:640, 1].mean()) - (0.2 + 0.6 * 3 / 129)) < 0.02
          and float(b[..., 0].max()) < 0.03, "M4 a run's picture is kept (121 frames, 640 px) and shown frame by frame")


def js(extra=""):
    a = re.search(r"export const recipeText = .*?;\n(export function parseFresh.*?\n})", JSB, re.S)
    p = re.search(r"export function parsePicks.*?\n}", JSB, re.S)
    m = re.search(r"// -+ plain logic\n(.*?)// -+ the graph", extra or JSM, re.S)
    k = re.search(r"export const KINDS = .*?const PROP = ", extra or JSM, re.S)
    if not (a and p and m and k and shutil.which("node")):
        return None
    return (a.group(0) + "\n" + p.group(0) + "\n" + k.group(0) + '"x";\n' + m.group(1)).replace("export ", "")


def m5(RC, src=None):
    code = js(src)
    if not _need(code is not None, "M5 the pane's plain logic found, node there"):
        return
    pk = json.dumps(PK[:3] + [dict(PK[7], on=False)])
    code += """
const pk = %s;
const J = (o) => JSON.stringify(o);
const fresh = J({v:2, picks:[], level:"light wear", seed:7, fresh:true, off:["dust"], leak:3});
const both = J({v:2, picks:pk, play:"both", level:"light wear", seed:7, fresh:true});
const picked = J({v:2, picks:pk, kinds:{}});
const look = J({v:2, picks:[], level:"worn print", seed:7, fresh:true, look:"home movie on the wall"});
const S = (t) => { const s = stateOf(t); return {hasGen:s.hasGen, hasPicks:s.hasPicks, gen:s.gen, bank:s.bank, off:[...s.off], parts:s.parts, look:s.look, picked:s.picked}; };
const have = new Map([[0, 1], [1, 1]]);
console.log(J({K: KINDS, P: PARTS, G: GROUPS, B: BLOCK, C: COLS, BK: BACKS,
  s_fresh: S(fresh), s_both: S(both), s_picked: S(picked), s_look: S(look),
  t_gen_off: tick(both, "gen", false), t_gen_off_alone: tick(fresh, "gen", false), t_bank_off: tick(both, "bank", false), t_bank_off_alone: tick(picked, "bank", false),
  t_add: tick(picked, "gen", true, {}, 99), t_kind: tick(fresh, "kind:hair", false), t_kind_on: tick(fresh, "kind:dust", true), t_look: tick(look, "kind:hair", false),
  t_leak_off: tick(fresh, "part:leak", false), t_leak_on: tick(J({v:2, picks:[], level:"light wear", seed:7, fresh:true, leak:"none"}), "part:leak", true, {leak: 3}),
  t_win_on: tick(J({v:2, picks:[], level:"light wear", seed:7, fresh:true, gate:"none"}), "part:window", true, {}), t_wall: tick(fresh, "part:screen", true),
  v_all: viewOf([]), v_some: viewOf(["made:dust", "part:leak"]), only: viewOf(onlyOf("made:scratch")), only_group: viewOf(onlyOf("picked")), only_part: viewOf(onlyOf("part:window")),
  eye1: eye([], "made"), eye2: eye(eye([], "made"), "made"), eye3: eye(["made:dust"], "made"), seen: [seen(["made:dust"], "made"), seen(KINDS.map((k) => "made:" + k), "made"), seen(["part:leak"], "part:leak")],
  size: [frameSize(640, "4:3"), frameSize(960, "16:9"), frameSize(480, "9:16"), frameSize(640, "picture", {w: 1024, h: 768}), frameSize(640, "picture", null), frameSize(5000, "1:1")],
  next: [nextBlock(new Map(), 120, 0), nextBlock(new Map(), 120, 50), nextBlock(have, 120, 0), nextBlock(new Map([[4, 1], [5, 1], [6, 1], [7, 1], [8, 1], [9, 1]]), 120, 50), nextBlock(new Map([[0,1],[1,1],[2,1],[3,1]]), 48, 30)],
  adv: [advance(have, 120, 5), advance(have, 120, 23), advance(new Map([[0,1],[1,1],[2,1],[3,1]]), 48, 47), advance(new Map(), 120, 5)], cell: [cellOf(0), cellOf(5), cellOf(23)]}));""" % pk
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    try:
        o = json.loads(r.stdout or "{}")
    except Exception:
        o = {}
    if not _need(bool(o), "M5 the logic runs in node (%s)" % (r.stderr or "")[-300:].strip()):
        return
    _need(o["K"] == list(RC.KINDS) and o["P"] == list(RC.PARTS) and o["G"] == list(RC.GROUPS) and o["B"] == MO.BLOCK and o["C"] == MO.COLS and o["BK"] == list(MO.BACKS), "M5 kinds, parts, groups, block and backgrounds: pane = Python")
    f, b, p, l = o["s_fresh"], o["s_both"], o["s_picked"], o["s_look"]
    _need(f["gen"] and not f["bank"] and f["off"] == ["dust"] and f["parts"] == {"leak": True, "slip": True, "window": True, "screen": False}
          and b["gen"] and b["bank"] and b["picked"] == {"dust": 3} and p["bank"] and not p["hasGen"] and l["look"] == "home movie on the wall" and l["parts"]["screen"] and not l["parts"]["leak"],
          "M5 what a recipe plays (a film made fresh, both, picked alone, a look)")
    _need(o["t_gen_off"]["fresh"]["play"] == "picked" and o["t_bank_off"]["fresh"]["play"] == "made" and o["t_gen_off_alone"] is None and o["t_bank_off_alone"] is None
          and o["t_add"]["fresh"] == {"level": "worn print", "seed": 99, "play": "both"} and len(o["t_add"]["picks"]) == 4, "M5 the group ticks: one group off, never both; a generator added to picked defects")
    _need(o["t_kind"]["fresh"]["off"] == ["hair", "dust"] and o["t_kind_on"]["fresh"]["off"] == [] and o["t_look"] is None, "M5 a kind's tick writes 'off'; a look holds the ticks")
    _need(o["t_leak_off"]["fresh"]["leak"] == "none" and o["t_leak_on"]["fresh"]["leak"] == 3 and "gate" not in o["t_win_on"]["fresh"] and o["t_wall"]["fresh"]["screen"] == "projected",
          "M5 a part's tick: off = none, on = as it was (or auto); shown = projected")
    _need(o["v_all"] is None and len(o["v_some"]["marks"]) == 11 and "made:dust" not in o["v_some"]["marks"] and o["v_some"]["parts"] == ["slip", "screen", "window"]
          and o["only"] == {"marks": ["made:scratch"], "parts": []} and len(o["only_group"]["marks"]) == 6 and o["only_part"] == {"marks": [], "parts": ["window"]}, "M5 eyes: a view of everything is none; 'only' leaves one row")
    _need(len(o["eye1"]) == 6 and o["eye2"] == [] and len(o["eye3"]) == 6 and o["seen"] == [True, False, False], "M5 a group's eye takes all its kinds")
    _need(o["size"] == [[640, 480], [960, 540], [270, 480], [640, 480], [640, 480], [960, 960]], "M5 the frame's size by detail and format (%s)" % o["size"])
    _need(o["next"] == [0, 4, 2, 0, -1] and o["adv"] == [6, 0, 0, 5] and o["cell"] == [[0, 0], [1, 1], [3, 2]], "M5 the play head's block first, then on; the loop plays through what is there (%s %s)" % (o["next"], o["adv"]))


def m6():
    _need(MO.ULSFilmMonitor.RETURN_TYPES == ("DEFECT_BANK", "STRING") and MO.ULSFilmMonitor.OUTPUT_NODE is True and MO.ULSFilmMonitor.INPUT_TYPES()["optional"]["bank"][0] == "DEFECT_BANK"   # AMENDED v1691: the composer -- bank and generator optional, the film goes out
         
          and MO.ULSFilmMonitor.INPUT_TYPES()["optional"]["image"][0] == "IMAGE" and 'NODE_CLASS_MAPPINGS["ULSFilmMonitor"] = ULSFilmMonitor' in INIT and "for _reg in (_reg_film_generator, _reg_film_monitor," in INIT,
          "M6 the node: registered, bank + optional image, no output, an output node")
    src = open(os.path.join(NODES, "ph_film_monitor.py"), encoding="utf-8").read()
    _need('for p in ("/pls/film/monitor", "/api/pls/film/monitor"):' in src and '"/pls/film/monitor"' in JSM and "run_in_executor(None, render_block, q)" in src, "M6 the route, bare and under /api, off the event loop")
    _need("if (!c || this.busy || c.error) return;" in JSM and "if (this.cur && this.cur.have.size) { this.old = this.cur; }" in JSM and "if (this.old) { this.old = null; this.dropBitmaps(); }" in JSM
          and "performance.now() - this.keyAt >= 250" in JSM and "c.events[info.start + k] = n;" in JSM, "M6 the pane: one block at a time, the old film stays until the new one is there, a dragged slider asks once")
    out = MO.ULSFilmMonitor().show(bank={"pieces": []}, image=np.zeros((3, 64, 96, 3), np.float32), unique_id="5")   # AMENDED v1691: by name, new fields before
    _need(out["ui"]["pls_film_monitor"][0]["frames"] == 3 and out["ui"]["pls_film_monitor"][0]["w"] == 96 and "5" in MO._pictures, "M6 a run hands the pane its picture's size")
    _need(not re.search(r"[^\x00-\x7F]", JSM + src), "M6 ASCII")


m1(RC0); m2(RC0); m3(RC0); m4(); m5(RC0); m6()
base = list(_fails)
QUIET[0] = True
for name, fn in (("frame() without the light leaks -> M1 red", lambda: m1(load("ph_film_recipe.py", [('    if on("leak"):\n        y = light(', '    if False:\n        y = light(')]))),
                 ("the view not telling made from picked -> M2 red", lambda: m2(load("ph_film_recipe.py", [('("made:" if e["p"].get("set") == made else "picked:")', '("made:")')]))),
                 ("the loop not turning back -> M5 red", lambda: m5(RC0, JSM.replace("return have.has(blockOf(nx)) ? nx : (have.has(0) ? 0 : frame);", "return nx;", 1)))):
    _fails.clear()
    try:
        fn()
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "X " + name)
    if not _fails:
        base.append("X " + name)
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1678_film_monitor")
sys.exit(1 if base else 0)

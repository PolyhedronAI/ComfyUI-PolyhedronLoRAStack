"""v1677: the generator and picked defects of the library together; a kind switched off; the recipe preview's faults.

  G1  which marks play: a film made fresh alone; with picks and no "play" the picks win (as before v1677); "both" =
      the made marks and the picked ones; "made" = the generator alone; "picked" = the picks alone; a pick with
      "on": false is left out; "off" kinds are not made
  G2  the marks of a level and seed are the ones of v1676 (fingerprint); a smaller level of the same seed is the
      first marks of the larger one, kind by kind
  G3  dust switched off takes the fine dust on every picture with it
  G4  the recipe text keeps play / off / picks; saved by name it plays without the library (the shapes are in the file)
  G5  browser = Python: PLAYS; recipeText / parseFresh keep play, off and the picks; without picks no "play" is
      written; a tile picked on a film made fresh keeps the film
  G6  the preview knows the switches: another leak colour, window or "shown" gives the sheet a cleared memory gives
  G7  the pane: at most 640 px for FX Film (other kinds as they are), pictures held as ph_film_recipe.hold, a
      sheet of another size is not read, the info names the cadence
  G8  the console: --off
  M   mutations: the switches out of the preview's key -> G6 red; "both" without the picks -> G1 red; the pane's
      hold off -> G7 red
"""
import hashlib, importlib.util, io, json, os, re, shutil, subprocess, sys, tempfile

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
tmp = tempfile.mkdtemp(prefix="pls1677_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC0
import ph_film_library as LB
import ph_film_synth as SY
SEED = 2094697661
JSB = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
JSF = open(os.path.join(ROOT, "web", "js", "ph_fx.js"), encoding="utf-8").read()
BASE = {"v": 2, "picks": [], "level": "light wear", "seed": SEED, "fresh": True}
LB.sets()
_ids = sorted(n[:-5] for n in os.listdir(os.path.join(LB.root(), SY.WEAR)) if n.endswith(".json") and n.split("_")[0] in ("dust", "hair"))
PK = [{"set": SY.WEAR, "id": i} for i in [n for n in _ids if n.startswith("dust")][:4] + [n for n in _ids if n.startswith("hair")][:2]]
T = lambda **k: json.dumps(dict(BASE, **k))


def count(RC, text):
    f, m, how = RC.pieces_of(RC.parse(text))
    c = {}
    for fo, p in f:
        k = p["type"] + ("*" if fo else "")
        c[k] = c.get(k, 0) + 1
    return how, c


def g1(RC):
    made = SY.fresh_counts("light wear")
    how, c = count(RC, T())
    _need(how == "fresh" and c == made, "G1 a film made fresh alone: %s" % c)
    how, c = count(RC, T(picks=PK))
    _need(how == "picked" and c == {"dust*": 4, "hair*": 2}, "G1 picks and no 'play': the picks win, as before (%s)" % c)
    how, c = count(RC, T(picks=PK, play="both"))
    _need(how == "fresh" and c == dict(made, **{"dust*": 4, "hair*": 2}), "G1 both: the made marks and the picked ones (%s)" % c)
    how, c = count(RC, T(picks=PK, play="made"))
    _need(how == "fresh" and c == made, "G1 made: the generator alone, the picks unplayed")
    how, c = count(RC, T(picks=PK, play="picked"))
    _need(how == "picked" and c == {"dust*": 4, "hair*": 2}, "G1 picked: the picks alone")
    off5 = [dict(p, on=False) if n < 5 else p for n, p in enumerate(PK)]
    how, c = count(RC, T(picks=off5, play="picked"))
    _need(c == {"hair*": 1}, "G1 a pick with on: false is left out (%s)" % c)
    how, c = count(RC, T(picks=off5, play="both"))
    _need(c == dict(made, **{"hair*": 1}), "G1 ... also when both play")
    SY._fresh.clear()
    how, c = count(RC, json.dumps(dict(BASE, seed=SEED + 9, off=["dust", "dirt", "nonsense"])))
    _need(c == {k: v for k, v in made.items() if k not in ("dust", "dirt")} and not any(k in ("dust", "dirt") for _s, k in SY._fresh),
          "G1 off: dust and dirt are not played and not made (%s)" % sorted(k for _s, k in SY._fresh))
    _need(RC.parse(T(play="nonsense"))["play"] == "" and RC.parse(json.dumps({"v": 2, "picks": PK, "play": "both"})).get("play", "") == "",
          "G1 an unknown 'play' and one without a film made fresh mean nothing")


def bare(o):
    """AMENDED v1687/v1688: the running lines are drawn straight since v1687 -- the digests hold everything but how a line
    wanders (its x, its bend, the id made from them); the values were computed with v1686's code."""
    o = json.loads(json.dumps(o))
    for p in o:
        if p["type"] == "line":
            p.pop("id", None); p.pop("bend", None); p["shape"]["path"] = [q[1] for q in p["shape"]["path"]]
    return o


def g2():
    fp = lambda o: hashlib.md5(json.dumps(bare(o), sort_keys=True).encode()).hexdigest()
    SY._fresh.clear()
    big = SY.fresh("heavily worn", SEED)
    small = SY.fresh("faint (barely visible)", SEED)
    w = SY.fresh("worn print", SEED)
    _need(len(w) == 117 and fp(w) == "0cc1b7cb31dbdff8f4220a03ae95c92f", "G2 'worn print', seed %d: the marks of v1676 (%s)" % (SEED, fp(w)[:8]))
    _need(len(big) == 176 and fp(big) == "158b6755b67de4a9cc92da43a33aeab9", "G2 'heavily worn': the marks of v1676")
    by = lambda o, k: [p for p in o if p["type"] == k]
    _need(all(by(small, k) == by(big, k)[:len(by(small, k))] for k in SY.WEAR_KINDS) and fp(small) == "a973dc03b0b9141235dcdc505eee96b6",
          "G2 a smaller level is the first marks of the larger one, kind by kind, and the ones of v1676")
    w[0]["peak"] = -1
    _need(SY.fresh("worn print", SEED)[0]["peak"] != -1, "G2 the kept marks are not handed out to be changed")


def g3(RC):
    a = RC.bank_of(text=T(time="steady"))["recipe"]
    b = RC.bank_of(text=T(time="steady", off=["dust"]))["recipe"]
    _need(RC.floor_of(a) is not None and RC.floor_of(b) is None and b["off"] == ["dust"], "G3 dust off: no fine dust on every picture (%s -> %s)" % (RC.floor_of(a), RC.floor_of(b)))


def g4(RC):
    off2 = [dict(p, on=False) if n < 2 else p for n, p in enumerate(PK)]
    t = RC.fresh_text(RC.parse(T(picks=off2, play="both", off=["line"], gate="super 8")))
    d = json.loads(t)
    _need(d.get("play") == "both" and d.get("off") == ["line"] and d.get("picks") == off2 and d.get("gate") == "super 8", "G4 the text keeps play, off, picks and the switches")
    _need("play" not in json.loads(RC.fresh_text(RC.parse(T(off=["hair"])))) and json.loads(RC.fresh_text(RC.parse(T(off=["hair"]))))["off"] == ["hair"], "G4 without picks no 'play' is written")
    folder = os.path.join(tmp, "rec")
    RC.save("combo", t, folder)
    b = RC.load("combo", folder)
    lib2 = os.path.join(tmp, "moved")
    os.rename(LB.root(), lib2)
    try:
        os.makedirs(LB.root())
        b2 = RC.load("combo", folder)
    finally:
        shutil.rmtree(LB.root(), ignore_errors=True)
        os.rename(lib2, LB.root())
    n_made = sum(v for k, v in SY.fresh_counts("light wear").items() if k != "line")
    _need(len(b["pieces"]) == n_made + 4 and [p["id"] for p in b["pieces"]] == [p["id"] for p in b2["pieces"]] and RC.as_text(b) == t,
          "G4 saved by name: %d made + 4 picked, the same without the library, the text comes back" % n_made)


def g5():
    _need(json.loads(re.search(r"export const PLAYS = (\[.*?\]);", JSB).group(1)) == list(RC0.PLAYS)
          and json.loads(re.search(r"const KIND_ORDER = (\[.*?\]);", JSB).group(1)) == list(RC0.KINDS), "G5 PLAYS and the kinds: browser = Python")
    m = re.search(r"export const recipeText = .*?;\n(export function parseFresh.*?\n})", JSB, re.S)
    if not _need(bool(m) and shutil.which("node") is not None, "G5 recipeText / parseFresh found, node there"):
        return
    pk = json.dumps(PK[:2])
    code = m.group(0).replace("export ", "") + """
const pk = %s;
const t = JSON.stringify({v:2, picks:pk, level:"light wear", seed:7, fresh:true, play:"picked", off:["dust","line","x"], gate:"super 8"});
const fr = parseFresh(t);
console.log(JSON.stringify({fr, again: JSON.parse(recipeText(pk, {}, fr)), none: JSON.parse(recipeText([], {}, fr)),
  old: parseFresh(JSON.stringify({v:2, picks:pk, level:"light wear", seed:7, fresh:true})), plain: recipeText(pk, {a:1}, null)}));""" % pk
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    o = json.loads(r.stdout or "{}")
    fr, ag, no = o.get("fr") or {}, o.get("again") or {}, o.get("none") or {}
    _need(fr.get("play") == "picked" and fr.get("off") == ["line", "dust"] and fr.get("gate") == "super 8", "G5 parseFresh reads play and off (%s)" % fr)
    _need(ag.get("play") == "picked" and ag.get("picks") == PK[:2] and ag.get("off") == ["line", "dust"] and ag.get("fresh") is True, "G5 recipeText writes them back with the picks")
    _need("play" not in no and no.get("picks") == [] and no.get("off") == ["line", "dust"], "G5 without picks: no 'play'")
    _need(o.get("old") is None and json.loads(o.get("plain") or "{}") == {"v": 2, "picks": PK[:2], "kinds": {"a": 1}}, "G5 picks without 'play' read as a picked recipe, as before")
    _need('if (fresh === undefined) fresh = parseFresh(w.value);' in JSB and 'else if (!PLAYS.includes(fresh.play)) fresh.play = "both";' in JSB
          and "this.setPicks(j.picks, j.kinds, null);" in JSB and "this.setPicks(starterMix(lib.data.items), undefined, null);" in JSB,
          "G5 a tile picked on a film made fresh keeps the film (both); starter mix and random draw give picks alone")


def g6(RC):
    from PIL import Image
    base = dict(BASE, film="colour", leak=6, leak_tone="burn", gate="super 8", slip="none", leak_as="flashes", screen="none")
    def sig(d):
        p = RC.preview_png(RC.bank_of(text=json.dumps(d)), SEED, 96, 72, 1.0, extra=True)
        return hashlib.md5(p[0]).hexdigest() + hashlib.md5(json.dumps(p[3], sort_keys=True).encode()).hexdigest()
    bad = []
    for k, v in (("leak_tone", "amber"), ("gate", "projected"), ("leak", 30), ("screen", "projected"), ("film", "black and white"), ("slip", "hopping")):
        RC._PREVIEW.clear()
        sig(base)
        live = sig(dict(base, **{k: v}))
        RC._PREVIEW.clear()
        if live != sig(dict(base, **{k: v})):
            bad.append(k)
    _need(not bad, "G6 a switch changed draws a new sheet (stale: %s)" % (bad or "none"))


def g7(RC):
    m = re.search(r"export const sheetFits = .*?\n(function sheetOf)", JSF, re.S)
    p = re.search(r"export const SHEET_EDGE = 640;\nexport function paneSize.*?\n}", JSF, re.S)
    if not _need(bool(m and p) and shutil.which("node") is not None, "G7 the pane's helpers found, node there"):
        return
    code = m.group(0).replace("function sheetOf", "").replace("export ", "") + p.group(0).replace("export ", "") + """
const held = {};
for (const c of [18, 16, 12, 24, "as the clip"]) held[c] = Array.from({length: 49}, (_, f) => heldFrame(f, {cadence: c}));
const sh = {data: {length: 11 * 96 * 11 * 72 * 4 * 3}, sw: 11 * 96, cols: 11, frames: 121, extra: {}};
console.log(JSON.stringify({held, film: paneSize({kind: "film"}, 768, 576), tall: paneSize({kind: "film"}, 432, 768), small: paneSize({kind: "film"}, 320, 240),
  other: paneSize({kind: "look"}, 768, 576), fits: sheetFits(sh, 96, 72), not: sheetFits(sh, 128, 96)}));"""
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    o = json.loads(r.stdout or "{}")
    h = o.get("held") or {}
    _need(all(h.get(str(c)) == [RC.hold(f, c) for f in range(49)] for c in (18, 16, 12, 24, "as the clip")) and h.get("16", [0, 0])[1] == 0 and h.get("16", [0] * 3)[2] == 1,
          "G7 the pane holds the pictures as the run does (18, 16, 12 in 24 frames)")
    _need(o.get("film") == [640, 480] and o.get("tall") == [360, 640] and o.get("small") == [320, 240] and o.get("other") == [768, 576],
          "G7 FX Film's pane works on at most 640 px, other FX nodes as before (%s)" % o.get("film"))
    _need(o.get("fits") is True and o.get("not") is False, "G7 a sheet drawn for another size is not read")
    info = RC.preview_png(RC.bank_of(text=T(cadence=16)), SEED, 48, 36, 1.0, extra=True)[3]
    _need(info.get("cadence") == 16 and "SC.beat[shot]" in JSF and "heldFrame(shot, sh.extra), Wd, H, shot)" in JSF, "G7 the info names the cadence; the beat stays the camera's frame")
    _need("old: cur && (cur.data ? cur : cur.old) || null" in JSF, "G7 the sheet before stays while the new one is drawn")


def g8():
    r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "fresh", "--level", "light wear", "--seed", "7", "--off", "dust, hair"],
                       capture_output=True, text=True, timeout=120)
    d = json.loads((r.stdout or "{}").strip().splitlines()[-1])
    _need(d.get("off") == ["hair", "dust"] and "play" not in d, "G8 the console: --off (%s)" % d.get("off"))


g1(RC0); g2(); g3(RC0); g4(RC0); g5(); g6(RC0); g7(RC0); g8()
base = list(_fails)
QUIET[0] = True
for name, fn in (("the switches out of the preview's key -> G6 red", lambda: g6(load("ph_film_recipe.py", [(", int(seed), _switches(bank))", ", int(seed))")]))),
                 ("'both' without the picks -> G1 red", lambda: g1(load("ph_film_recipe.py", [('if play == "both" and picks_on(rec):', 'if False and picks_on(rec):')]))),
                 ("the pane's hold off -> G7 red", lambda: (globals().__setitem__("JSF", JSF.replace("return c ? Math.floor(Math.floor((frame | 0) * c / 24 + 1e-9) * 24 / c + 1e-9) : frame | 0;", "return frame | 0;", 1)), g7(RC0)))):
    _fails.clear()
    try:
        fn()
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M " + name)
    if not _fails:
        base.append("M " + name)
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1677_made_and_picked")
sys.exit(1 if base else 0)

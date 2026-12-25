"""v1663: colour film, stages F3 to F5 -- light marks take the picture's colour, Super 8 / 16 mm windows, the cadence,
named looks.

  T1  light marks: on a colour picture a light mark is tinted (less blue than white light would give on a warm
      ground) and never darker than the picture; on a grey picture and with film "black and white" lay() is the old
      formula, bytes equal; dark marks are the old formula everywhere
  G1  the old gate varieties make and draw as before (digest of numbers and of the drawn window at v1662)
  G2  "super 8": one hole, left, at mid-height, 29.9 % of the height; the right side has no margin, round corners;
      "16 mm one side": holes on the left only, at the frame line; both only by name (share 0)
  H1  hold(): 18 in 24 -> 0 0 1 2 4 4 5 6, 12 in 24 -> 0 0 2 2, "as the clip" -> the frame; the recipe carries
      "cadence" to the bank and the report says it
  L1  LOOKS: every look names a wear level and every switch of FRESH with a valid choice; the browser's LOOKS and
      FRESH = Python's
  L2  a look overrides: level, switches and numbers of one's own in the text lose against the look; fresh_text()
      writes level + look only; the browser's recipeText / parseFresh do the same and "custom" keeps the values
  M   mutations: LIGHT_TINT 0 -> T1 red; the super 8 hole on both sides -> G2 red; hold() the identity -> H1 red;
      a look that does not override the level -> L2 red
"""
import hashlib, importlib.util, json, os, re, shutil, subprocess, sys, tempfile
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


def load(name, file, patch=()):
    src = open(os.path.join(NODES, file), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    m.__file__ = os.path.join(NODES, file)
    sys.modules[name] = m
    exec(compile(src, name, "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1663_")
UD.user_root = lambda: tmp
SEED = 2094697661
JS = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
TXT = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "badly scratched", "seed": SEED, "fresh": True, "gate": "none", "leak": "none", "slip": "none"}, **k))


def t1(RC):
    H, W = 90, 120
    warm = np.ones((H, W, 3), np.float32) * np.array([0.61, 0.38, 0.19], np.float32)
    grey = np.full((H, W, 3), 0.4, np.float32)
    b = RC.bank_of(text=TXT())
    wd = RC.world(b, RC.HORIZON, SEED, W, H, 1.0)
    f, lt, dk = next((k, l, d) for k, (l, d) in enumerate(wd.layers(0, 60)) if l.max() > 0.6 and d.max() > 0.3)
    old = lambda x: np.clip((1.0 - (1.0 - x) * (1.0 - lt[..., None])) * (1.0 - dk[..., None]), 0.0, 1.0).astype(np.float32)
    y = RC.lay(warm, b, SEED, f)
    m = (lt > 0.5) & (dk < 0.01)
    _need(m.sum() > 3 and float((old(warm)[m][:, 2] - y[m][:, 2]).mean()) > 0.03 and float(np.abs(old(warm)[m][:, 0] - y[m][:, 0]).max()) < 1e-6,
          "T1 a light mark on a warm picture: less blue than white light gives (%.3f), red as before" % float((old(warm)[m][:, 2] - y[m][:, 2]).mean()))
    _need(bool((y[dk == 0] >= warm[dk == 0] - 1e-6).all()), "T1 a light mark never darkens the picture")
    _need(np.array_equal(RC.lay(grey, b, SEED, f), old(grey)), "T1 a grey picture: the old formula, bytes equal")
    bw = RC.bank_of(text=TXT(film="black and white"))
    _need(np.array_equal(RC.lay(warm, bw, SEED, f), old(warm)), "T1 film \"black and white\" on a colour picture: the old formula")
    d = (dk > 0.3) & (lt < 0.01)
    _need(d.sum() > 0 and np.allclose(y[d], old(warm)[d]), "T1 dark marks: as before (the picture darkened in its own hue)")


def g1(G):
    h = hashlib.sha1()
    for v in ("clean gate", "worn gate", "rounded gate", "curved sides", "perforated strip", None):
        g = G.make(np.random.default_rng(5), v)
        h.update(json.dumps(g, sort_keys=True).encode()); h.update(np.round(G.draw(g, 96, 72, 0.01, 0.02) * 255).astype(np.uint8).tobytes())
        ho = G.holes(g, 96, 72)
        h.update(b"-" if ho is None else np.round(ho * 255).astype(np.uint8).tobytes())
    _need(h.hexdigest() == "63bc171a70568c274263c189747dcec3c76dbecd", "G1 the old windows make and draw as at v1662 (%s)" % h.hexdigest()[:12])


def g2(G):
    g = G.make(np.random.default_rng(7), "super 8")
    W, H = 400, 300
    ho, dr = G.holes(g, W, H), G.draw(g, W, H)
    ys, xs = np.where(ho > 0.5)
    _need(xs.max() < W / 2 and abs(ys.mean() - H / 2) < 3 and abs((ys.max() - ys.min() + 1) / H - 0.299) < 0.02,
          "G2 super 8: one hole on the left at mid-height, %.1f %% of the height" % (100.0 * (ys.max() - ys.min() + 1) / H))
    row = dr[H // 2]
    _need(row[W - 12] > 0.9 and row[int(0.2 * H)] < 0.2 and min(g["corner"]) >= 0.008,
          "G2 super 8: a margin on the left only, the picture's corner is round")
    g = G.make(np.random.default_rng(7), "16 mm one side")
    ho = G.holes(g, W, H); ys, xs = np.where(ho > 0.5)
    _need(xs.max() < W / 2 and ys.min() == 0 and ys.max() == H - 1 and not ((ys > H * 0.2) & (ys < H * 0.8)).any(), "G2 16 mm one side: holes left, at the frame line")
    _need(G.VARIETIES["super 8"]["share"] == 0 and G.VARIETIES["16 mm one side"]["share"] == 0, "G2 both only by name")


def h1(RC):
    _need([RC.hold(f, 18) for f in range(8)] == [0, 0, 1, 2, 4, 4, 5, 6] and [RC.hold(f, 12) for f in range(4)] == [0, 0, 2, 2]
          and RC.hold(7, "as the clip") == 7 and RC.hold(7, 24) == 7, "H1 hold(): 18 and 12 pictures in 24 frames, held")
    b = RC.bank_of(text=TXT(cadence=16))
    _need(b["recipe"]["cadence"] == 16 and RC.bank_of(text=TXT())["recipe"]["cadence"] == "as the clip", "H1 the recipe carries the cadence")
    src = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
    _need("image = image[[_RC.hold(k, rc_) for k in range(int(image.shape[0]))]]" in src and "frame = _RC.hold(frame, rc_)" in src, "H1 FX Film holds the pictures and their marks")


def js_const(name):
    m = re.search(r"export const %s = (\{.*?\});\n" % name, JS)
    return json.loads(m.group(1)) if m else None


def l1(RC):
    ok = len(RC.LOOKS) >= 5
    for n, L in RC.LOOKS.items():
        ok = ok and L["level"] in RC.WEAR and all(k in L and (RC.fresh_choice(k, L[k]) == L[k]) for k in RC.FRESH)
    _need(ok, "L1 every look: a wear level and every switch, each a valid choice (%d looks)" % len(RC.LOOKS))
    _need(js_const("LOOKS") == RC.LOOKS and js_const("FRESH") == RC.FRESH, "L1 the browser's LOOKS and FRESH = Python's")


def l2(RC):                                                 # AMENDED v1667: the look's leak may be "none" (v1666); the text says 3
    name = "super 8 home movie"; L = RC.LOOKS[name]
    r = RC.parse(json.dumps({"v": 2, "picks": [], "level": "faint (barely visible)", "seed": 9, "fresh": True, "look": name, "leak": 3, "gate": "none",
                             "kinds": {"dust": {"often": 59}}}))
    _need(r["level"] == L["level"] and r["look"] == name and r["leak"] == RC.leak_of(L["leak"], L["level"]) and r["gate"] == L["gate"] and r["cadence"] == L["cadence"]
          and r["kinds"] == RC.wear_kinds(L["level"]) and r["seed"] == 9, "L2 a look overrides level, switches and own numbers; the seed stays")
    _need(json.loads(RC.fresh_text(r)) == {"v": 2, "picks": [], "level": L["level"], "seed": 9, "fresh": True, "look": name}, "L2 fresh_text(): level + look only")
    b = RC.bank_of(text=RC.fresh_text(r))
    _need(b["recipe"]["look"] == name and b["recipe"]["leak_tone"] == L["leak_tone"] and b["gates"][0]["made"]["variety"] == L["gate"], "L2 the bank is the look's")
    m = re.search(r"export const RECIPE = .*?\nexport function parseFresh.*?\n}", JS, re.S)
    if not _need(bool(m) and shutil.which("node") is not None, "L2 the browser's code found, node there"):
        return
    body = m.group(0).replace("export ", "") + """
const t = recipeText([], {}, {level: "light wear", seed: 9, look: "%s", leak: "none", kinds: {dust: {often: 59, strong: 1}}});
const back = parseFresh(t), free = Object.assign({}, back); delete free.look;
console.log(JSON.stringify({t: JSON.parse(t), back, free: JSON.parse(recipeText([], {}, free))}));""" % name
    out = json.loads(subprocess.run(["node", "-e", body], capture_output=True, text=True, timeout=60).stdout or "null")
    _need(out and out["t"] == {"v": 2, "picks": [], "level": L["level"], "seed": 9, "fresh": True, "look": name}, "L2 the browser writes level + look only")
    _need(out and out["back"].get("gate") == L["gate"] and out["back"].get("leak") == L["leak"] and out["back"]["look"] == name, "L2 the browser reads the look's switches")
    _need(out and "look" not in out["free"] and out["free"].get("gate") == L["gate"] and out["free"].get("leak_tone") == L["leak_tone"] and out["free"].get("cadence") == L["cadence"],
          "L2 custom: the look's values stay, freed")
    _need("this.freshSel[k].disabled = !!fr.look" in JS and "lookSet(name)" in JS, "L2 the switches grey out under a look")


print("v1663 colour film: tinted light marks, narrow-film windows, cadence, looks")
import ph_film_recipe as RC
import ph_film_gate as G
t1(RC); g1(G); g2(G); h1(RC); l1(RC); l2(RC)
base = list(_fails)


def mut(label, fn):
    QUIET[0] = True; _fails.clear()
    try:
        fn()
    except Exception as e:
        _fails.append(str(e))
    red = bool(_fails); QUIET[0] = False
    _need(red, label)
    if not red:
        base.append(label)
    sys.modules["ph_film_recipe"], sys.modules["ph_film_gate"] = RC, G


mut("M LIGHT_TINT 0 -> T1 red", lambda: t1(load("ph_film_recipe", "ph_film_recipe.py", [("LIGHT_TINT = 0.4", "LIGHT_TINT = 0.0")])))
mut("M the super 8 hole on both sides -> G2 red", lambda: g2(load("m_g", "ph_film_gate.py", [('"sides": ("left",), "at": "middle"', '"sides": ("left", "right"), "at": "middle"')])))
mut("M hold() the identity -> H1 red", lambda: h1(load("ph_film_recipe", "ph_film_recipe.py", [("    return int(int(int(frame) * cadence / 24.0 + 1e-9) * 24.0 / cadence + 1e-9)", "    return int(frame)")])))
mut("M a look that does not override the level -> L2 red", lambda: l2(load("ph_film_recipe", "ph_film_recipe.py", [("d = dict({k: v for k, v in d.items() if k not in FRESH and k != \"kinds\"}, **LOOKS[lk])", "d = dict(LOOKS[lk], **{k: v for k, v in d.items() if k != \"kinds\"})")])))
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1663_colour_marks_formats_looks")
sys.exit(1 if base else 0)

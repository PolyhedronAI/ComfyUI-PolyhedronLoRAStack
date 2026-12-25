"""v1661: wavy marks are rare; a film made fresh takes numbers of one's own per kind (browser rows AND console text).

  R1  the shares: a wavy or S-shaped scratch at most 1.2 %, a wavy hair at most 2.2 % (Frank 21.12.: "very, very rarely");
      the other varieties keep their proportions to each other (straight hairline : dashed as at v1660)
  R2  the pack's set polyhedron_wear is of version 1661 and holds wavy scratches / hairs only as rarely
  K1  WEAR_KINDS of the browser = ph_film_recipe.wear_kinds() for every wear level
  K2  the browser: a film made fresh writes "kinds" only when they differ from its level; parseFresh reads them back;
      the level's own numbers are never written (v1654's text stays the same characters)
  K3  Python: given numbers lie on top of the LEVEL (what is not given keeps the level's number, not the defaults);
      fresh_text() writes them back, the run (bank_of) and the report use them
  K4  the browser shows rows for a film made fresh (freshRows), drops one's own numbers for another level, and has a
      way back to the level's numbers
  M   mutations: a wavy share back to 0.10 -> R1 red; a level number changed in the browser only -> K1 red;
      given numbers laid on the defaults instead of the level -> K3 red
"""
import importlib.util, json, os, re, shutil, subprocess, sys, tempfile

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
tmp = tempfile.mkdtemp(prefix="pls1661_")
UD.user_root = lambda: tmp
JS0 = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()


def shares(S, kind):
    return dict(S.varieties(kind))


def r1(S):
    sc, ha = shares(S, "scratch"), shares(S, "hair")
    _need(sc["wavy or S-shaped"] <= 0.012, "R1 wavy scratches %.3f <= 0.012" % sc["wavy or S-shaped"])
    _need(ha["wavy or S-shaped"] <= 0.022, "R1 wavy hairs %.3f <= 0.022" % ha["wavy or S-shaped"])
    _need(abs(sc["straight hairline"] / sc["dashed (3+ pieces)"] - 0.37 / 0.17) < 1e-6, "R1 the other varieties keep their proportions")


def r2():
    import ph_film_synth as SY
    d = os.path.join(ROOT, "defects", "polyhedron_wear")
    # AMENDED v1687: the running lines made again, scratches and hairs as at v1661
    _need(SY.WEAR_VERSION == 1687 and SY._version(d) == 1687, "R2 the set is of version 1687 (%s)" % SY._version(d))
    n = {"scratch": [0, 0], "hair": [0, 0]}
    for f in os.listdir(d):
        k = f.split("_")[0]
        if k in n and f.endswith(".json"):
            p = json.load(open(os.path.join(d, f), encoding="utf-8"))
            n[k][0] += 1
            n[k][1] += "wavy" in str((p.get("source") or {}).get("variety", ""))
    _need(n["scratch"][0] == 96 and 0 < n["scratch"][1] + n["hair"][1] and n["scratch"][1] <= 4, "R2 wavy scratches in the set: %d of %d" % (n["scratch"][1], n["scratch"][0]))
    _need(n["hair"][0] == 96 and n["hair"][1] <= 6, "R2 wavy hairs in the set: %d of %d" % (n["hair"][1], n["hair"][0]))


def js_kinds(js):
    m = re.search(r"export const WEAR_KINDS = (\{.*?\});\n", js)
    return json.loads(m.group(1)) if m else None


def k1(js, RC):
    jk = js_kinds(js)
    _need(jk is not None and all(jk.get(lv) == RC.wear_kinds(lv) for lv in RC.WEAR) and list(jk) == list(RC.WEAR),
          "K1 WEAR_KINDS of the browser = wear_kinds() of every level")


def node_js(js, body):
    m = re.search(r"export const RECIPE = .*?\nexport function parseFresh.*?\n}", js, re.S)
    if not m or shutil.which("node") is None:
        return None
    r = subprocess.run(["node", "-e", m.group(0).replace("export ", "") + "\n" + body], capture_output=True, text=True, timeout=60)
    return json.loads(r.stdout or "null")


def k2(js):
    out = node_js(js, """
const lv = "heavily worn", own = JSON.parse(JSON.stringify(WEAR_KINDS[lv])); own.dust.often = 3; own.line.stay = 0.5;
const plain = recipeText([], {}, {level: lv, seed: 7});
const same = recipeText([], {}, {level: lv, seed: 7, kinds: WEAR_KINDS[lv]});
const t = recipeText([], {}, {level: lv, seed: 7, kinds: own, gate: "worn gate"});
console.log(JSON.stringify({plain, same, t: JSON.parse(t), back: parseFresh(t)}));""")
    if not _need(out is not None, "K2 recipeText / parseFresh found, node there"):
        return
    _need(out["plain"] == out["same"] == '{"v":2,"picks":[],"level":"heavily worn","seed":7,"fresh":true}', "K2 the level's own numbers are not written")
    _need(out["t"].get("kinds", {}).get("dust", {}).get("often") == 3 and out["t"]["kinds"]["line"]["stay"] == 0.5, "K2 numbers of one's own are written")
    _need((out["back"] or {}).get("kinds", {}).get("dust", {}).get("often") == 3 and out["back"].get("gate") == "worn gate", "K2 parseFresh reads them back")


def k3(RC):
    lv = "badly scratched"
    r = RC.parse(json.dumps({"v": 2, "picks": [], "level": lv, "seed": 3, "fresh": True, "kinds": {"dust": {"often": 3}}}))
    base = RC.wear_kinds(lv)
    _need(r["kinds"]["dust"]["often"] == 3 and r["kinds"]["dust"]["strong"] == base["dust"]["strong"] and r["kinds"]["scratch"] == base["scratch"],
          "K3 given numbers lie on top of the level (dust %s, scratch %s)" % (r["kinds"]["dust"], r["kinds"]["scratch"]))
    t = json.loads(RC.fresh_text(r))
    _need(t.get("kinds", {}).get("dust", {}).get("often") == 3 and RC.parse(json.dumps(t))["kinds"] == r["kinds"], "K3 fresh_text() keeps them")
    b = RC.bank_of(text=json.dumps(t))
    _need(any("dust" in l and "3 times" in l for l in RC.describe(b, 1.0)), "K3 the run takes them (report: dust 3 times)")
    plain = RC.parse(json.dumps({"v": 2, "picks": [], "level": lv, "seed": 3, "fresh": True}))
    _need("kinds" not in json.loads(RC.fresh_text(plain)), "K3 a film without numbers of its own stays as it was")


def k4(js):
    _need("freshRows(fr)" in js and "this.rows(n, fr)" in js, "K4 rows for a film made fresh")
    _need("if (was.level !== nu.level) delete nu.kinds" in js, "K4 another level starts from its own numbers")
    _need("level's numbers" in js, "K4 a way back to the level's numbers")


print("v1661 rare waves, own numbers")
import ph_film_strokes as S
import ph_film_recipe as RC
r1(S); r2(); k1(JS0, RC); k2(JS0); k3(RC); k4(JS0)
base = list(_fails)
QUIET[0] = True
_fails.clear(); r1(load("m_s", "ph_film_strokes.py", [("WAVY_SCRATCH = 0.01", "WAVY_SCRATCH = 0.10")]))
_need_m = bool(_fails); QUIET[0] = False; _need(_need_m, "M a wavy share back to 0.10 -> R1 red")
QUIET[0] = True
_fails.clear(); k1(JS0.replace('"badly scratched": {"line": {"often": 12.0', '"badly scratched": {"line": {"often": 11.0'), RC)
_need_m = bool(_fails); QUIET[0] = False; _need(_need_m, "M a level number changed in the browser only -> K1 red")
QUIET[0] = True
_fails.clear(); k3(load("m_rc", "ph_film_recipe.py", [('"kinds": _on_level(wear_kinds(lw), given) if given', '"kinds": kinds_of(given) if given')]))
_need_m = bool(_fails); QUIET[0] = False; _need(_need_m, "M numbers laid on the defaults -> K3 red")
sys.modules["ph_film_recipe"] = RC
base += [f for f in _fails if f.startswith("M ")]
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1661_rare_waves_own_numbers")
sys.exit(1 if base else 0)

"""v1628: the film defect browser -- the library read, hidden, picked; the pane's logic driven in node.

  B1  listing: every defect of every set with its facts, sorted by kind; foreign and broken files are left out
  B2  a changed file is read again, an unchanged one is not
  B3  thumb: drawn on the way when missing, the same bytes after; no path gets in from outside
  B4  hidden: kept in one file by id, brought back, no defect file touched; a new harvest does not bring it back
  B5  picks: broken text is said, doubles once, other keys kept; a moved set is found, a lost one is named
  N1  Defect Bank: kind and picks are appended; nothing picked says what to do; the run gives the picked pieces
  N2  show defects leaves out what is hidden
  J1  the pane's logic: picking toggles by shape, filters and counts, broken selection is empty, the tile grid
  J2  fields and pane take turns, a widget comes back as it was
  J3  the pane says the same kind as the node and hides only fields the node has
  M   mutations: the set not checked -> B3 red; hidden ignored -> N2 red; doubles kept -> B5 red;
      hidden shown -> J1 red; the widget's type not given back -> J2 red
"""
import json, os, re, shutil, subprocess, sys, tempfile, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
JS = os.path.join(ROOT, "web", "js", "ph_defect_browser.js")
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
    exec(compile(src, name, "exec"), m.__dict__)
    if hasattr(m, "AUTO_STARTER"):
        m.AUTO_STARTER = False                     # v1636: this guard reads its own library, without the pack's starter set
    return m


import ph_film_pieces as PC
import ph_film_defects as FD
import ph_userdata as UD

tmp = tempfile.mkdtemp(prefix="pls1628_")
UD.user_root = lambda: tmp
import ph_film_library as _LBM
_LBM.AUTO_STARTER = False                          # v1636: see load()
BASE = os.path.join(tmp, "defects")


def blot(r, light, seed):
    t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    ring = [[round(float(r * (1 + 0.1 * np.sin(seed * a)) * np.cos(a)), 7), round(float(r * np.sin(a)), 7)] for a in t]
    return {"type": "dust" if light else "dirt", "light": light, "peak": 0.7, "extent": 2 * r, "length": 0.0, "fit": 0.95, "ink": r * r, "bend": 0.0,
            "source": {"file": "synthetic.png", "width": 1000}, "shape": {"form": "outline", "soft": r / 10, "levels": [{"a": 0.7, "rings": [ring]}]}}


A = [blot(0.004, True, 2), blot(0.006, True, 3), blot(0.01, False, 2)]
B = [blot(0.02, False, 5)]
PC.save_set(A, os.path.join(BASE, "scans"), "scans")
PC.save_set(B + [A[0]], os.path.join(BASE, "clip"), "clip")
ids = [PC.piece_id(p) for p in A + B]
open(os.path.join(BASE, "scans", "foreign.json"), "w").write("{\"kind\": \"else\"}")
open(os.path.join(BASE, "scans", "dust_0000000000.json"), "w").write("broken")


def check_thumb(L):
    d1 = L.thumb("scans", ids[0])
    _need(d1 and d1[:4] == b"RIFF" and L.thumb("scans", ids[0]) == d1, "B3 drawn on the way, the same after")
    os.makedirs(os.path.join(tmp, "secret"), exist_ok=True)
    shutil.copy(os.path.join(BASE, "scans", ids[0] + ".json"), os.path.join(tmp, "secret"))
    _need(L.thumb("../secret", ids[0]) is None and L.thumb("scans", "../scans/" + ids[0]) is None and L.thumb("scans", "dust_ffffffffff") is None,
          "B3 no path gets in from outside")


def check_picks(L):
    txt = json.dumps([{"set": "scans", "id": ids[0], "often": 0.5}, {"set": "scans", "id": ids[0]}, {"set": "gone", "id": ids[3]},
                      {"set": "scans", "id": "dust_ffffffffff"}, {"id": "../x"}, 7])
    p = L.parse_picks(txt)
    found, missing = L.resolve(p)
    _need([e["id"] for e in p] == [ids[0], ids[3], "dust_ffffffffff"] and p[0]["often"] == 0.5, "B5 each once, other keys kept")
    _need([q["id"] for _, q in found] == [ids[0], ids[3]] and found[0][1]["pick"] == {"often": 0.5} and missing == ["dust_ffffffffff"],
          "B5 a defect is found in another set, a lost one is named")


def check_show(FDm):
    import ph_film_library as LB
    LB.set_hidden([ids[0]])
    try:
        bank, _, txt = FDm.ULSDefectBank().build(FD.KINDS[6], 4.0, save_as="scans")
        _need(len(bank["pieces"]) == 2 and "hidden 1" in txt, "N2 show defects leaves out what is hidden")
    finally:
        LB.set_hidden([ids[0]], False)


try:
    L = load("plsl1628", "ph_film_library.py")
    d = L.listing()
    _need(d["sets"] == ["clip", "scans"] and len(d["items"]) == 5 and [q["type"] for q in d["items"]] == ["dust"] * 3 + ["dirt"] * 2
          and all(q["file"] == "synthetic.png" and "shape" not in q for q in d["items"]), "B1 five defects of two sets, sorted, no shapes")
    reads = [0]
    real = PC.load_piece
    PC.load_piece = lambda p: (reads.__setitem__(0, reads[0] + 1), real(p))[1]
    L.listing()
    f = os.path.join(BASE, "scans", ids[1] + ".json")
    q = json.load(open(f))
    q["peak"] = 0.31
    json.dump(q, open(f, "w"), indent=1)
    again = [x for x in L.listing()["items"] if x["id"] == ids[1]][0]["peak"]
    PC.load_piece = real
    _need(again == 0.31 and reads[0] == 1, "B2 only the changed file is read again (%d read)" % reads[0])
    check_thumb(L)
    before = {n: os.path.getmtime(os.path.join(BASE, "scans", n)) for n in os.listdir(os.path.join(BASE, "scans")) if n.endswith(".json")}
    L.set_hidden([ids[0], "nonsense", 5])
    h = {x["id"]: x["hidden"] for x in L.listing()["items"]}
    PC.save_set(A, os.path.join(BASE, "scans"), "scans")
    still = L.hidden()
    L.set_hidden([ids[0]], False)
    _need(h[ids[0]] and not h[ids[1]] and still == {ids[0]} and L.hidden() == set() and set(before) <= set(os.listdir(os.path.join(BASE, "scans"))),
          "B4 hidden by shape, survives a new harvest, comes back, no file gone")
    check_picks(L)
    try:
        L.parse_picks("[{")
        _need(False, "B5 broken text is said")
    except ValueError as e:
        _need("pick the defects again" in str(e), "B5 broken text is said")

    it = FD.ULSDefectBank.INPUT_TYPES()["required"]
    _need(FD.KINDS[7] == "library (pick in the browser)" and list(it)[-1] == "picks" and it["picks"][1]["default"] == "", "N1 kind and picks are appended")
    try:
        FD.ULSDefectBank().build(FD.KINDS[7], 4.0)
        _need(False, "N1 nothing picked says what to do")
    except ValueError as e:
        _need("click defects" in str(e) and "scans" in str(e), "N1 nothing picked says what to do")
    try:
        import torch
        bank, img, txt = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=json.dumps([{"set": "scans", "id": ids[2]}, {"set": "clip", "id": ids[3]},
                                                                                     {"set": "clip", "id": "hair_ffffffffff"}]))
        _need([p["id"] for p in bank["pieces"]] == [ids[2], ids[3]] and img.shape[0] == 24 and "no" in txt and "dirt 2" in txt,
              "N1 the run gives the two picked defects and names the lost one")
        check_show(FD)
    except ImportError:
        torch = None
        print("  skip  N1 / N2 (no torch)")

    node = shutil.which("node")
    src = open(JS, encoding="ascii").read()
    _need(re.search(r'KIND_LIBRARY = "([^"]+)"', src).group(1) == FD.KINDS[7] and
          json.loads(re.search(r"OTHER_FIELDS = (\[[^\]]+\])", src).group(1)) == [k for k in it if k not in ("kind", "picks")],
          "J3 the pane knows the node's kind and fields")
    DRIVE = r'''
import * as B from "./b.mjs";
const items = [["a","x","dust",true,1,.5,false],["b","x","dirt",false,9,.9,false],["c","y","dust",true,4,.2,true],["a","y","dust",true,1,.5,false]].map(
  ([i,s,t,l,z,p,h]) => ({ id:"dust_"+i, set:s, type:t, light:l, size:z, peak:p, hidden:h }));
const F = (o) => Object.assign({ kinds:[], set:"", tone:"", order:"kind", only:false, hid:false }, o);
const ids = (o, p=[]) => B.filterItems(items, F(o), p).map((q) => q.id.slice(5) + q.set).join(" ");
let p = B.togglePick([], items[0]); const one = p.length; const twin = B.togglePick(p, items[3]).length; p = B.togglePick(p, items[1]);
const w = { name:"t", type:"number", computeSize: undefined }; delete w.computeSize;
const w2 = { name:"u", type:"div", computeSize: () => [1, 2], element: { style: {} } };
B.showWidget(w, false); B.showWidget(w, false); const off = w.hidden && w.computeSize()[1] === -4; B.showWidget(w, true);
B.showWidget(w2, false); const gone = w2.element.style.display; B.showWidget(w2, true);
console.log(JSON.stringify({ one, twin, two: p.length, all: ids({}), dark: ids({ tone:"dark" }), kind: ids({ kinds:["dirt"] }), set: ids({ set:"y" }),
  large: ids({ order:"large" }), strong: ids({ order:"strong" }), hid: ids({ hid:true }), only: ids({ only:true }, [{ id:"dust_c", set:"y" }]),
  count: B.countKinds(items, F({ kinds:["dirt"] }), []), broken: B.parsePicks("[{").length, dbl: B.parsePicks('[{"id":"a"},{"id":"a"},3]').length,
  grid: [B.gridOf(588), B.gridOf(60)], off, back: w.type + w.hidden + ("computeSize" in w), gone, back2: w2.type + w2.computeSize()[1] + w2.element.style.display }));
'''

    def drive(patch=()):
        s = src
        for a, b in patch:
            assert s.count(a) == 1, a
            s = s.replace(a, b)
        d_ = tempfile.mkdtemp(prefix="pls1628js_")
        try:
            s = s.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {} };").replace(
                'import { api } from "../../scripts/api.js";', "const api = {};")
            open(os.path.join(d_, "b.mjs"), "w").write(s)
            open(os.path.join(d_, "d.mjs"), "w").write(DRIVE)
            r = subprocess.run([node, "d.mjs"], cwd=d_, capture_output=True, text=True, timeout=60)
            return json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr}
        finally:
            shutil.rmtree(d_, ignore_errors=True)

    def check_js(patch=()):
        r = drive(patch)
        g = r.get
        _need(g("one") == 1 and g("twin") == 0 and g("two") == 2 and g("broken") == 0 and g("dbl") == 1, "J1 picking toggles by shape (%s)" % g("error", "ok"))
        _need(g("all") == "ax bx ay" and g("dark") == "bx" and g("kind") == "bx" and g("set") == "ay" and g("large") == "bx ax ay"
              and g("strong") == "bx ax ay" and g("hid") == "cy" and g("only") == "cy" and g("count") == {"dust": 2, "dirt": 1}, "J1 filters, orders, counts")
        _need(g("grid") == [{"cols": 4, "row": 107}, {"cols": 2, "row": 40}], "J1 the tile grid in px (%s)" % g("grid"))
        _need(g("off") and g("back") == "numberfalsefalse" and g("gone") == "none" and g("back2") == "div2", "J2 a widget goes and comes back as it was")

    if node:
        check_js()
    else:
        print("  skip  J1 / J2 (no node binary)")

    base = list(_fails)
    QUIET[0] = True
    muts = [("the set not checked", lambda: check_thumb(load("m1", "ph_film_library.py", [("if name in sets(base) else None", "")]))),
            ("doubles kept", lambda: check_picks(load("m2", "ph_film_library.py", [("if k not in seen:", "if True:")])))]
    if torch is not None:
        muts.append(("hidden ignored", lambda: check_show(load("m3", "ph_film_defects.py", [("ps = [p for p in ps if p[\"id\"] not in hid]", "ps = list(ps)")]))))
    if node:
        muts += [("hidden shown", lambda: check_js([("f.hid ? q.hidden : (!q.hidden ||", "f.hid ? q.hidden : (true ||")])),
                 ("the type not given back", lambda: check_js([("w.type = w._pls_type !== undefined ? w._pls_type : String(w.type).slice(HID.length);", "")]))]
    for name, run in muts:
        _fails.clear()
        try:
            run()
        except Exception:
            _fails.append("raised")
        print(("  ok    " if _fails else "  FAIL  ") + "M %s -> red" % name)
        if not _fails:
            base.append("M " + name)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1628_defect_browser")
sys.exit(1 if base else 0)

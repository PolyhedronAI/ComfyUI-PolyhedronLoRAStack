"""v1681: a double click fills the list "in the film" of the Defect Bank; the Film Monitor always begins on pause.

  L1  addPick puts a defect in once (the same one again changes nothing), dropPick takes out that one alone and keeps
      the numbers of the others
  L2  the tile: a single click changes nothing, a double click enlists -- not one on the tile's own cross or a number;
      (v1684: a mark of the generator is kept first); the list's cross drops from the recipe, never from the library
  L3  the list is filled from the recipe's picks in marks(), so starter mix, random draw and a loaded recipe show too
  M1  the monitor's play state begins false, is set false on load, is never kept in the node's properties
  X   mutations: a second entry for the same defect -> L1; picking on a click -> L2; a kept play state -> M1
Driven in node; the real page was checked in the frontend.
"""
import json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
B = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
M = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def l1(src):
    node = shutil.which("node")
    if not node:
        print("  skip  L1 (no node binary)")
        return
    d = tempfile.mkdtemp(prefix="pls1681_")
    try:
        open(os.path.join(d, "b.mjs"), "w").write(src.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {} };").replace(
            'import { api } from "../../scripts/api.js";', "const api = {};"))
        open(os.path.join(d, "d.mjs"), "w").write(
            'import * as B from "./b.mjs";\nconst a = {set: "s", id: "hair_1"}, b = {set: "s", id: "dust_2"}, a2 = {set: "t", id: "hair_1"};\n'
            'let p = B.addPick([], a); p[0].often = 3; p = B.addPick(p, b); const n = B.addPick(p, a2);\n'
            'console.log(JSON.stringify([p, n === p, B.dropPick(p, "dust_2"), B.dropPick(p, "none").length]));\n')
        q = subprocess.run([node, "d.mjs"], cwd=d, capture_output=True, text=True, timeout=60)
        got = json.loads(q.stdout) if q.returncode == 0 else q.stderr[-300:]
    finally:
        shutil.rmtree(d, ignore_errors=True)
    a, b = {"set": "s", "id": "hair_1", "often": 3}, {"set": "s", "id": "dust_2"}
    _need(got == [[a, b], True, [a], 2], "L1 in once, out alone, numbers kept (%s)" % (got,))


def l2(src):
    ok = 't.addEventListener("click", (ev) => ev.stopPropagation());' in src and "togglePick(this.picks, q)); });\n        this.tiles" not in src
    ok &= 't.addEventListener("dblclick"' in src and 'closest("button, input")) return;\n            if (q.made) this.keepMade(q); else this.enlist(q);' in src
    ok &= "() => this.setPicks(dropPick(this.picks, p.id)));" in src
    _need(ok, "L2 click: nothing; double click: into the list; the entry's cross: out of the recipe only")


def l3(src):
    i = src.index("    marks() {")
    _need("this.list(picks, known," in src[i:src.index("    async hide(", i)], "L3 the list follows the recipe wherever it was changed")


def m1(src):
    ok = "this.playing = false;                                  // v1681" in src and "m.run(false);" in src and "delete o.playing;" in src
    ok &= "playing: true" not in src and "p.playing" not in src.replace("o.playing", "") and "if (!this.playing || !film" in src
    _need(ok, "M1 on pause first: new node, loaded workflow; the state is not saved")


l1(B); l2(B); l3(B); m1(M)
base = list(_fails)
QUIET[0] = True
muts = [("a second entry", lambda: l1(B.replace("(pickOf(picks, item) >= 0 ? picks : picks.concat(", "(false ? picks : picks.concat("))),
        ("picking on a click", lambda: l2(B.replace('t.addEventListener("click", (ev) => ev.stopPropagation());', 't.addEventListener("click", () => this.enlist(q));'))),
        ("a kept play state", lambda: m1(M.replace("if (!this.playing || !film", "if (!this.p.playing || !film")))]
for name, run in muts:
    _fails.clear()
    try:
        run()
    except Exception:
        _fails.append("raised")
    print(("  ok    " if _fails else "  FAIL  ") + "mutation '%s' is caught" % name)
    if not _fails:
        base.append("mutation " + name)
print("test_v1681: %s" % ("RED: " + "; ".join(base) if base else "all green"))
sys.exit(1 if base else 0)

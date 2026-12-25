"""v1640: the Defect Bank's browser starts paused (Frank 18.12.: "Pause als Standard").

  P1  stillByDefault: a new node (no state), a node saved before v1638 (no `still`) and a paused one stand still;
      only a node where "play" was pressed (still === false) runs
  P2  the pane goes by it: the button toggles from it, new tiles are held on load by it, pressing writes a plain
      true / false into the node's properties; play draws the tiles anew (only those in view load)
  M   mutations: running as the default -> P1 red; the button reading the raw property -> P2 red
Driven in node; the real page was checked in the frontend.
"""
import json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
JS = os.path.join(ROOT, "web", "js", "ph_defect_browser.js")
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def p1(src):
    node = shutil.which("node")
    if not node:
        print("  skip  P1 (no node binary)")
        return
    d = tempfile.mkdtemp(prefix="pls1640_")
    try:
        open(os.path.join(d, "b.mjs"), "w").write(src.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {} };").replace(
            'import { api } from "../../scripts/api.js";', "const api = {};"))
        open(os.path.join(d, "d.mjs"), "w").write('import * as B from "./b.mjs";\nconsole.log(JSON.stringify([undefined, {}, {kinds: []}, {still: true}, {still: false}].map(B.stillByDefault)));\n')
        q = subprocess.run([node, "d.mjs"], cwd=d, capture_output=True, text=True, timeout=60)
        got = json.loads(q.stdout) if q.returncode == 0 else q.stderr[-300:]
    finally:
        shutil.rmtree(d, ignore_errors=True)
    _need(got == [True, True, True, True, False], "P1 new / old / paused nodes stand still, only 'play' runs (%s)" % (got,))


def p2(src):
    ok = "get held() { return stillByDefault(this.f); }" in src and "() => this.still(!this.held));" in src
    ok &= 'if (this.held && img.dataset.still !== "held")' in src and "this.f.still = !!on;" in src
    ok &= 'this.stillBtn.textContent = this.held ?' in src and "if (!on) { this.draw(); return; }" in src
    _need(ok, "P2 button, loader and label go by the default, a press writes true / false")


src = open(JS, encoding="utf-8").read()
p1(src)
p2(src)
base = list(_fails)
QUIET[0] = True
muts = [("running as the default", lambda: p1(src.replace("!(f && f.still === false)", "!!(f && f.still)"))),
        ("the button reading the raw property", lambda: p2(src.replace("() => this.still(!this.held));", "() => this.still(!this.f.still));")))]
for name, run in muts:
    _fails.clear()
    try:
        run()
    except Exception:
        _fails.append("raised")
    print(("  ok    " if _fails else "  FAIL  ") + "M %s -> red" % name)
    if not _fails:
        base.append("M " + name)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1640_pause_default")
sys.exit(1 if base else 0)

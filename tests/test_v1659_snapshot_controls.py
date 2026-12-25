"""v1659: the Snapshot takes a panel with its controls -- button rows, selects, text fields, labels -- not only its
pictures (Blatt 64: "Snapshot-Node nimmt Knopfzeilen der Defect Bank nicht auf"). Checked in the frontend 1.58.5 on
Workflow 14 (Defect Bank, FX Film, the whole workflow): every row there, the tiles' labels on their pictures, the
scrolled grid cut at its box.

  C1  colourOf reads rgb / rgba and the first stop of a gradient (the Suite's buttons have no plain colour); a
      colour with no alpha left is none
  C2  cutTo: a rect cut to every scrolled box around it; nothing left -> null
  C3  scaleRect maps a box on screen into the widget's box in the shot
  C4  the order in paintLaidOut: boxes and controls, then the pictures (each cut to its scrolled boxes), then the
      texts on top; a text cut by its own box too (an ellipsis line); a textarea inside a panel keeps its text
  M   mutations: gradients not read -> C1 red; clips ignored -> C2 red
"""
import json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
JS = open(os.path.join(ROOT, "web", "js", "ph_snapshot.js"), encoding="utf-8").read()
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def lift(js, name):
    m = re.search(r"export function %s\(.*?\n}\n" % name, js, re.S)
    return m.group(0).replace("export ", "") if m else ""


def run(js):
    code = "\n".join(lift(js, n) for n in ("colourOf", "scaleRect", "cutTo")) + """
console.log(JSON.stringify({
  a: colourOf("rgb(10, 20, 30)"), b: colourOf("rgba(0, 0, 0, 0)", "linear-gradient(rgb(52, 71, 106), rgb(42, 58, 87))"),
  c: colourOf("rgba(0, 0, 0, 0)", "none"), d: colourOf("rgba(5, 6, 7, 0.5)"),
  e: cutTo([0, 0, 100, 100], [[10, 20, 300, 60]]), f: cutTo([0, 0, 100, 100], [[150, 0, 200, 50]]),
  g: scaleRect({left: 110, top: 220, width: 50, height: 10}, {left: 100, top: 200, width: 200, height: 100}, [1000, 2000, 400, 200])}));"""
    if shutil.which("node") is None:
        return None
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    return json.loads(r.stdout or "null")


def checks(js):
    o = run(js)
    if not _need(o is not None, "C node there, helpers lifted"):
        return
    _need(o["a"] == "rgba(10,20,30,1)" and o["b"] == "rgba(52,71,106,1)" and o["c"] is None and o["d"] == "rgba(5,6,7,0.5)",
          "C1 rgb, rgba, the first stop of a gradient; transparent is none (%s)" % [o["a"], o["b"], o["c"], o["d"]])
    _need(o["e"] == [10, 20, 100, 60] and o["f"] is None, "C2 cut to the scrolled box; nothing left -> null")
    _need(o["g"] == [1020, 2040, 100, 20], "C3 screen box into the shot's box (%s)" % o["g"])


checks(JS)
i = [JS.find(s) for s in ("painted = paintControls(ctx, el, er, box, memo)", "if (!lay || clipCtx(ctx, m, el, er, box, memo)) { ctx.drawImage", "    texts();\n    return n + painted > 0;")]
_need(all(x > 0 for x in i) and i[0] < i[1] < i[2], "C4 boxes and controls, then the pictures cut to their boxes, then the texts")
_need("its own box cuts it too" in JS and 'if (e.tagName === "TEXTAREA") { paintText(' in JS, "C4 a text cut by its own box; a textarea in a panel keeps its text")
base = list(_fails)
QUIET[0] = True
for what, js in (("gradients not read -> C1 red", JS.replace('String(img || "").indexOf("gradient") >= 0', 'false', 1)),
                 ("clips ignored -> C2 red", JS.replace("for (const c of clips || [])", "for (const c of [])", 1))):
    _fails.clear()
    assert js != JS
    checks(js)
    print(("  ok    " if _fails else "  FAIL  ") + "M " + what)
    if not _fails:
        base.append("M " + what)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1659_snapshot_controls")
sys.exit(1 if base else 0)

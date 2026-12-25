"""v1658: a switch of the Defect Bank's browser changed by hand keeps what the recipe holds besides -- a number of
one's own for leaks and slips (12 a minute, set in the recipe text or by the console) is not lost to "auto"; the wear
level of a loaded recipe shows in the browser.

Found in the frontend (Workflow 14 on 1.58.5): the recipe held "leak": 12, "slip": 12; the switch row showed auto
for both, and changing the leak colour wrote the recipe again without them.

  O1  parseFresh keeps a number of one's own for leaks and slips (held to 0..60), and freshOut writes it again;
      changing another switch keeps it
  O2  the switch row shows such a number as itself (an option is added), and the wear select follows the recipe
  M   mutation: no number of one's own -> O1 red
"""
import json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
JS = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def o1(js):
    m = re.search(r"export const recipeText = .*?;\n(export function parseFresh.*?\n})", js, re.S)
    if not _need(bool(m) and shutil.which("node") is not None, "O1 recipeText / parseFresh found, node there"):
        return
    code = m.group(0).replace("export ", "") + """
const t = '{"v":2,"picks":[],"level":"heavily worn","seed":7,"fresh":true,"gate":"perforated strip","leak":12,"slip":12}';
const fr = parseFresh(t);
const again = JSON.parse(recipeText([], {}, Object.assign({}, fr, {leak_tone: "red"})));
console.log(JSON.stringify({fr, again, big: parseFresh('{"v":2,"picks":[],"level":"light wear","seed":1,"fresh":true,"slip":"75"}')}));"""
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    out = json.loads(r.stdout or "{}")
    _need(out.get("fr", {}).get("leak") == 12 and out.get("fr", {}).get("slip") == 12, "O1 read: leak 12, slip 12 stay (%s)" % out.get("fr"))
    a = out.get("again", {})
    _need(a.get("leak") == 12 and a.get("slip") == 12 and a.get("leak_tone") == "red" and a.get("gate") == "perforated strip", "O1 another switch changed: the numbers stay (%s)" % a)
    _need(out.get("big", {}).get("slip") == 60, "O1 held to 60 a minute, as the recipe holds it")


def o2(js):
    _need("if (!opts.some((c) => String(c) === String(cur))) opts.push(cur);" in js and "if (WEAR.includes(fr.level)) this.wearSel.value = fr.level;" in js,
          "O2 a number of one's own shows as itself; the wear select follows the recipe")


o1(JS)
o2(JS)
base = list(_fails)
QUIET[0] = True
_fails.clear()
try:
    o1(JS.replace('if ((k === "leak" || k === "slip")', 'if (false && (k === "leak" || k === "slip")', 1))
except Exception as e:
    _fails.append("raised %s" % e)
print(("  ok    " if _fails else "  FAIL  ") + "M no number of one's own -> O1 red")
if not _fails:
    base.append("M")
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1658_own_numbers_stay")
sys.exit(1 if base else 0)

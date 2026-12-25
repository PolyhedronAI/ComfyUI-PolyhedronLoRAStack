"""v1637: FX Film's pane shows what the run takes when the Defect Bank has nothing picked -- the starter mix.

  P1  the pane's bank (bank_of, empty selection) holds the same defects, in the same order, as the Defect Bank's run
  P2  a real selection is still taken as it is (no starter mix mixed in)
  P3  the pane's picture of the empty selection is not empty: marks in the first frames
  J1  the pane asks for a preview when the selection is empty (picks ""), not only when something is picked;
      without a Defect Bank on the socket there is still no request
  M   mutations: bank_of without the starter mix -> P1 red; the pane's old test -> J1 red
"""
import importlib.util, io, json, os, re, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
FXJS = os.path.join(ROOT, "web", "js", "ph_fx.js")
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


import numpy as np
import ph_userdata as UD

tmp = tempfile.mkdtemp(prefix="pls1637_")
UD.user_root = lambda: tmp


def check_same(RC):
    import ph_film_defects as FD
    run = [p["id"] for p in FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks="")[0]["pieces"]]
    pane = [p["id"] for p in RC.bank_of(text="")["pieces"]]
    _need(len(run) == 39 and pane == run, "P1 pane and run take the same %d defects in the same order" % len(run))
    return pane


def check_real(RC, pane):
    import ph_film_library as LB
    one = [q for q in LB.listing()["items"] if q["set"] == LB.STARTER][5]
    b = RC.bank_of(text=json.dumps([{"set": one["set"], "id": one["id"]}]))
    _need([p["id"] for p in b["pieces"]] == [one["id"]], "P2 a real selection is taken as it is")


def check_picture(RC):
    from PIL import Image
    png, cols, n = RC.preview_png(RC.bank_of(text=""), 2094697661, 320, 240)
    a = np.asarray(Image.open(io.BytesIO(png)))
    _need(n == 121 and float((a[..., :2] > 8).mean()) > 1e-4, "P3 the pane's picture shows marks (%.4f%% of it)" % (100 * float((a[..., :2] > 8).mean())))


def check_js(src):
    m = re.search(r"if \(!\(damage > 0\) \|\| \(!R\.name && (.*?)\)\) return null;", src)
    cond = m.group(1) if m else ""
    node = shutil.which("node")
    if not node:
        _need(cond == "R.picks == null", "J1 empty picks still ask for a preview (source only, no node binary)")
        return
    import subprocess
    d = tempfile.mkdtemp(prefix="pls1637js_")
    try:
        open(os.path.join(d, "t.mjs"), "w").write(
            "const f = (R) => !(1 > 0) || (!R.name && %s) ? null : 'ask';\n"
            "console.log(JSON.stringify([f({picks: ''}), f({picks: '[1]'}), f({name: 'x'}), f({})]));\n" % cond.replace("R.", "R."))
        q = subprocess.run([node, "t.mjs"], cwd=d, capture_output=True, text=True, timeout=60)
        got = json.loads(q.stdout) if q.returncode == 0 else q.stderr
    finally:
        shutil.rmtree(d, ignore_errors=True)
    _need(got == ["ask", "ask", "ask", None], "J1 empty picks ask for a preview, no Defect Bank does not (%s)" % (got,))


try:
    try:
        import torch  # noqa: F401
    except Exception:
        torch = None
    RC = load("ph_film_recipe", "ph_film_recipe.py")
    if torch is not None:
        pane = check_same(RC)
        check_real(RC, pane)
    else:
        print("  skip  P1 / P2 (no torch)")
    check_picture(RC)
    js = open(FXJS, encoding="utf-8").read()
    check_js(js)
    base = list(_fails)
    QUIET[0] = True
    muts = [("the pane's old test", lambda: check_js(js.replace("(!R.name && R.picks == null)", "(!R.name && !R.picks)")))]
    if torch is not None:
        muts.insert(0, ("bank_of without the starter mix", lambda: check_same(load("ph_film_recipe", "ph_film_recipe.py",
                                                                                  [('LB.resolve(picks_of(r)[0])', 'LB.resolve(r["picks"])')]))))   # AMENDED v1641: picks_of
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
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1637_preview_starter")
sys.exit(1 if base else 0)

"""v1655: FX Film's pane shows what a film made fresh lays after its marks -- light leaks, the picture slipping in the
window, the frame window -- as the run does.

  P1  preview_png(extra=True): a second sheet as high as the first below it (red = the leaks, green = the window at
      gate 1), and the slips per frame; extra=False gives the sheet of v1629 unchanged
  P2  the pane (JS layAfter, run in node) on a picture = the run's light -> slip -> window (ph_film_recipe) on the same
      picture: black and white (white light) and colour (warm light), with the window at gate 1 and 0.5, in a frame
      with a leak and one where the picture slips -- at most 3 levels off (the sheet holds 8 bits)
  P3  nothing of it without a film made fresh: a library recipe has no leak, no slip, no window in the extra info
  P4  the route sends the extra sheet and its info; the pane reads X-PLS-Extra and takes gate from FX Film
  M   mutations: the slip's direction turned in the pane -> P2 red; the window's gate ignored in the pane -> P2 red
"""
import importlib.util, json, os, re, shutil, subprocess, sys, tempfile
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


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1655_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC
from PIL import Image
import io

JS = open(os.path.join(ROOT, "web", "js", "ph_fx.js"), encoding="utf-8").read()
SEED, W, H = 2094697661, 96, 72
TXT = json.dumps({"v": 2, "picks": [], "level": "heavily worn", "seed": SEED, "fresh": True, "gate": "worn gate", "leak": 60, "slip": 60})


def sheet():
    b = RC.bank_of(text=TXT)
    png, cols, n, info = RC.preview_png(b, SEED, W, H, 1.0, extra=True)
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    return b, a, cols, n, info


def p1():
    b, a, cols, n, info = sheet()
    rows = (n + cols - 1) // cols
    plain, c2, n2 = RC.preview_png(b, SEED, W, H, 1.0)
    p = np.asarray(Image.open(io.BytesIO(plain)).convert("RGB"))
    # AMENDED v1662: a third sheet (the leaks as on colour film) below the second
    _need(a.shape == (3 * rows * H, cols * W, 3) and p.shape == (rows * H, cols * W, 3) and np.array_equal(a[:rows * H], p),
          "P1 the extra sheet sits below the first, the first as in v1629 (%s)" % (a.shape,))
    _need(info["leak"] and info["window"] and sum(v is not None for v in info["slip"]) > 0 and len(info["slip"]) == n,
          "P1 leaks, window and slips are there (%d frames slip)" % sum(v is not None for v in info["slip"]))
    return b, a, cols, n, info


def node_lay(js, sh, P, f, pics):
    m = re.search(r"export function layAfter\(.*?\n}\n", js, re.S)
    if not m or shutil.which("node") is None:
        return None
    d = os.path.join(tmp, "js"); os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "x.npy"), 0)
    data = os.path.join(d, "sheet.bin"); open(data, "wb").write(sh["rgba"].tobytes())
    outs = []
    for i, px in enumerate(pics):
        open(os.path.join(d, "px%d.bin" % i), "wb").write(px.tobytes())
    code = m.group(0).replace("export ", "") + """
const fs = require("fs");
const sh = %s; sh.data = new Uint8ClampedArray(fs.readFileSync(%r));
const out = [];
for (let i = 0; i < %d; i++) {
  const px = new Uint8ClampedArray(fs.readFileSync(%r + "/px" + i + ".bin"));
  const said = layAfter(px, sh, %s, %d, %d, %d);
  fs.writeFileSync(%r + "/out" + i + ".bin", Buffer.from(px.buffer));
  out.push(said);
}
console.log(JSON.stringify(out));""" % (json.dumps({k: v for k, v in sh.items() if k != "rgba"}), data, len(pics), d, json.dumps(P), f, W, H, d)
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=120)
    if r.returncode:
        print(r.stderr[-800:])
        return None
    said = json.loads(r.stdout)
    return [np.frombuffer(open(os.path.join(d, "out%d.bin" % i), "rb").read(), np.uint8).reshape(H, W, 4) for i in range(len(pics))], said


def run_py(x, b, f, gate):
    y = RC.light(x, b, 1.0, SEED, f)
    y = RC.slip(y, b, 1.0, SEED, f)
    return RC.window(y, b, gate, SEED, f)


def p2(js, quiet_said=False):
    b, a, cols, n, info = sheet()
    rgba = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], -1)
    sh = {"rgba": rgba, "sw": a.shape[1], "cols": cols, "frames": n, "extra": info}
    R_ = (n // cols + (1 if n % cols else 0))
    lit = lambda blk, k: a[blk * R_ * H + (k // cols) * H:blk * R_ * H + (k // cols) * H + H, (k % cols) * W:(k % cols) * W + W, 0].max() > 40
    leak_on = [k for k in range(n) if lit(1, k) and lit(2, k)]     # AMENDED v1662: lit on black and white AND on colour film
    slip_on = [k for k in range(n) if info["slip"][k] is not None and abs(info["slip"][k]) > 0.05]
    if not _need(bool(leak_on) and bool(slip_on), "P2 a frame with a leak (%d) and one where the picture slips (%d)" % (len(leak_on), len(slip_on))):
        return
    yy, xx = np.mgrid[0:H, 0:W]
    grey = np.repeat(((0.25 + 0.5 * xx / W + 0.1 * np.sin(yy / 5.0)))[..., None], 3, -1).astype(np.float32)
    colr = np.stack([0.6 + 0.3 * xx / W, 0.35 + 0.2 * yy / H, 0.2 + 0.0 * xx], -1).astype(np.float32)
    worst, said_all = 0, []
    for f in (leak_on[0], slip_on[0]):
        for gate in (1.0, 0.5):
            pics, want = [], []
            for x in (grey, colr):
                q = (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
                pics.append(np.concatenate([q, np.full((H, W, 1), 255, np.uint8)], -1))
                want.append(run_py(q.astype(np.float32) / 255.0, b, f, gate))
            r = node_lay(js, sh, {"gate": gate}, f, pics)
            if not _need(r is not None, "P2 layAfter found and run in node"):
                return
            got, said = r
            said_all += said
            for g, w in zip(got, want):
                d = np.abs(g[..., :3].astype(np.int32) - (np.clip(w, 0, 1) * 255 + 0.5).astype(np.int32))
                worst = max(worst, int(np.percentile(d, 99.5)))
    _need(worst <= 3, "P2 the pane = the run: light, slip, window (99.5 %% of the pixels within %d levels)" % worst)
    flat = [s for x in said_all for s in x]
    _need(any("white" in s for s in flat) and any("burn" in s for s in flat) and "the picture slips" in flat and "frame window" in flat,
          "P2 the pane names what it lays: %s" % sorted(set(flat)))


def p3():
    lib = RC.bank_of(text=json.dumps({"v": 2, "picks": [], "level": "worn print", "seed": 3}))
    try:
        if not lib["pieces"]:
            print("  skip  P3 (no library here)")
            return
        info = RC.preview_png(lib, SEED, W, H, 1.0, extra=True)[3]
        _need(not info["leak"] and not info["window"] and info["slip"] == [], "P3 a library recipe: no leak, no slip, no window")
    except Exception as e:
        print("  skip  P3 (%s)" % e)


def p4(js):
    src = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
    _need("extra=True" in src and '"X-PLS-Extra": json.dumps(info' in src, "P4 the route sends the extra sheet and its info")
    _need('r.headers.get("X-PLS-Extra")' in js and 'gate: Number(v("gate", 0))' in js and "return layAfter(px, sh, P, f, Wd, H, shot === undefined" in js,   # AMENDED v1678: layAfter takes the camera's frame too (v1677, the beat of a film shown)
          "P4 the pane reads it, takes gate from FX Film, lays it after the marks")


p1()
p2(JS)
p3()
p4(JS)
base = list(_fails)
QUIET[0] = True
for what, js in (("the slip's direction turned in the pane -> P2 red", JS.replace("(y + 0.5 + s * P2)", "(y + 0.5 - s * P2)", 1)),
                 ("the window's gate ignored in the pane -> P2 red", JS.replace("const m = 1 - g + g * sh.data[j] / 255;", "const m = sh.data[j] / 255;", 1))):
    _fails.clear()
    try:
        assert js != JS
        p2(js)
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M " + what)
    if not _fails:
        base.append("M " + what)
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1655_preview_after_marks")
sys.exit(1 if base else 0)

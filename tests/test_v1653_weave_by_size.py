"""v1653: FX Film's gate weave goes by the frame's size, and more along the film than across.

Measured on a print (2287 frames): the picture stands 0.11 % of its height unsteady along the film against 0.05 % of
its width across. Until now the frame jumped by up to 8 px whatever its size, as far across as along.

  V1  at 1080 rows the jump along the film is the 8 px it always was (weave 1); at 540 rows half, at 2160 twice
  V2  across it is half that share: at most 4/1080 of the width
  V3  python == node (JS) for the weave at three sizes (the pane's preview shows the run)
  V4  the tooltips say it (weave by size; flicker with the measured anchors)
  M   mutation: the jump in fixed pixels -> V1 red
"""
import importlib.util, json, os, subprocess, sys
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


def load(patch=()):
    src = open(os.path.join(NODES, "ph_fx_core.py"), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("ph_fx_core_v1653", loader=None))
    m.__file__ = os.path.join(NODES, "ph_fx_core.py")
    exec(compile(src, "ph_fx_core", "exec"), m.__dict__)
    return m


def jumps(FX, H, W, wv=1.0, frames=160):
    """the shift of each frame: a picture whose value says its own row and column."""
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    pic = np.stack([yy / 4096.0, xx / 4096.0, np.zeros_like(yy)], -1)
    out = []
    for f in range(frames):
        r = FX.film_render(pic, dict(FX.F_DEFAULTS, weave=wv, pattern_seed=7), frame=f)
        c = r[H // 2, W // 2]
        out.append((round(H // 2 - c[0] * 4096.0), round(W // 2 - c[1] * 4096.0)))
    return np.array(out)


def v1(FX):
    a, b, c = jumps(FX, 1080, 64), jumps(FX, 540, 64), jumps(FX, 2160, 64)
    _need(np.abs(a[:, 0]).max() == 8 and np.abs(b[:, 0]).max() == 4 and np.abs(c[:, 0]).max() == 16, "V1 along the film at weave 1: 8 px at 1080 rows, 4 at 540, 16 at 2160")
    h = jumps(FX, 1080, 64, 0.3)
    _need(np.abs(h[:, 0]).max() in (2, 3) and len(set(h[:, 0])) >= 4, "V1 at weave 0.3 and 1080 rows up to %d px, as before" % np.abs(h[:, 0]).max())


def v2(FX):
    a = jumps(FX, 64, 1920)
    _need(np.abs(a[:, 1]).max() == 7 and np.abs(jumps(FX, 64, 960)[:, 1]).max() in (3, 4), "V2 across: 7 px of 1920 (4/1080 of the width), half of it at 960")
    s = jumps(FX, 1080, 1920)
    _need(0.4 < (s[:, 1].std() / 1920) / (s[:, 0].std() / 1080) < 0.62, "V2 across half the share of along (%.2f)" % ((s[:, 1].std() / 1920) / (s[:, 0].std() / 1080)))


def v3(FX):
    js = os.path.join(ROOT, "web", "js", "ph_fx_core.js").replace("\\", "/")
    code = ("import * as C from 'file://%s';\nconst out = [];\nfor (const [H, W] of [[270, 480], [96, 128], [540, 60]]) {\n"
            "  const N = H * W, x = new Float64Array(N * 3);\n  for (let i = 0; i < N; i++) { x[i * 3] = (Math.floor(i / W) %% 256) / 255; x[i * 3 + 1] = ((i %% W) %% 256) / 255; }\n"
            "  for (const f of [0, 3, 11, 29]) { const r = C.filmRender(x, H, W, Object.assign({}, C.F_DEFAULTS, { weave: 0.8, pattern_seed: 7 }), f);\n"
            "    out.push([H, W, f, Array.from(r)]); }\n}\nconsole.log(JSON.stringify(out));\n") % js
    try:
        res = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, timeout=120)
    except Exception as e:
        print("  skip  V3 (no node: %s)" % e)
        return
    if res.returncode != 0:
        return _need(False, "V3 node ran (%s)" % res.stderr.strip()[-200:])
    bad, n, moved = 0, 0, 0
    for H, W, f, r in json.loads(res.stdout):
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        pic = np.stack([(yy % 256) / 255.0, (xx % 256) / 255.0, np.zeros((H, W))], -1)
        py = (np.clip(FX.film_render(pic, dict(FX.F_DEFAULTS, weave=0.8, pattern_seed=7), frame=f), 0, 1) * 255 + 0.5).astype(np.uint8).astype(np.int64)
        jsr = np.array(r, dtype=np.int64).reshape(H, W, -1)[..., :3]
        bad += int((np.abs(py - jsr).max(-1) > 0).sum())
        moved += int(not np.array_equal(py, (pic * 255 + 0.5).astype(np.int64)))
        n += 1
    _need(bad == 0 and n == 12 and moved >= 6, "V3 python == node for the weave at three sizes (%d frames, %d of them moved, 0 pixels off)" % (n, moved))


def v4():
    s = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
    _need("by up to 0.74 % of its height along the film (8 px at 1080 rows)" in s and "jumps up to 8 px at 1" not in s and "a very old one by 4 %" in s, "V4 the tooltips say it")


FX = load()
fn = "filmRender" in open(os.path.join(ROOT, "web", "js", "ph_fx_core.js"), encoding="utf-8").read()
v1(FX); v2(FX)
if fn:
    v3(FX)
else:
    _need(False, "V3 the JS render is called filmRender")
v4()
base = list(_fails)
QUIET[0] = True
_fails.clear()
try:
    v1(load([("* wv * (H * WEAVE_ALONG) + 0.5))", "* wv * 8.0 + 0.5))")]))
except Exception as e:
    _fails.append("raised %s" % e)
print(("  ok    " if _fails else "  FAIL  ") + "M the jump in fixed pixels -> red")
if not _fails:
    base.append("M")
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1653_weave_by_size")
sys.exit(1 if base else 0)

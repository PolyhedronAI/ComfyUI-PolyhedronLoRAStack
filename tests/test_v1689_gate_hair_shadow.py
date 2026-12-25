"""v1689: the hair in the gate is a shadow, not a painted line.

THE ASK (Frank, 24.12., run PH_093410, noir r40): "the hair is in, but it looks slightly unreal ... perhaps a little more
blurred ... we have to settle the physics of it." Measured on that run: a line 1..2 px wide whatever the frame's size,
88 % black with a hard edge, trembling in every frame, laid UNDER the marks of the recipe.
The physics: the hair hangs at the projector's aperture, a little before the film. The lens sees it out of focus --
its shadow is the hair spread by a disc of distance / f-number, wider than the hair itself. So there is no black core,
the edge is soft, picture and grain show through; where the hair stands off the film the shadow is wider and paler.
It is flicked by the film and the lamp's draught: jerks, not a tremble. It shades everything the film carries.

  P1  python == node (JS) for the mask and for film_render on frames that hold a hair, 0 values off; the constants equal
  S1  never black: the density stays under HAIR_DEEPEST < 1 and over 0.3 in the middle of a hair, over six seeds
  S2  a soft edge: across the hair no step from one pixel to the next above 60 % of its depth, and a band of
      0.6 % of the frame's height or more (at 768 rows)      AMENDED v1690: 45 % and 1 % -- the hair lies nearer to the
      film now (a dark line with a soft edge); what "sharp enough, soft enough" means is held by test_v1690
  S3  by the frame's size: the share of the frame a hair shades is the same at 480 and at 1080 rows (within 0.6 .. 1.6)
  S4  paler where it stands off the film: further in, the shadow is weaker than near the edge (a third of the hairs or
      more, and never stronger)      AMENDED v1690: "most hairs" -- near the film the core of a thick hair stays dark
  S5  it only takes light away: out = in x (1 - density), so a grain under it is still there, by the light left
  S6  jerks: in more than half of the frames the hair rests (it moves under 0.04 % of the short side), now and then it jumps
  S7  laid last in FX Film: with a recipe's marks the run equals the run without a hair, shaded by the hair
  W   the widgets of FX Film are those of v1688 (no new one), the tooltip says what it is (AMENDED v1690: its wording)
  M1-M7 mutations: a hard edge, a black core, no lean, paint instead of shadow, the old tremble, fixed pixels, the hair
        under the marks -- each is caught
"""
import importlib, json, math, os, re, shutil, subprocess, sys, tempfile, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
NODE = shutil.which("node")
_fails, QUIET = [], [False]
SEEDS = range(2094697661, 2094697667)


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def load(name, mod="ph_fx_core", patch=None):
    """a module of the pack under a package of its own; patch = [(old, new)] makes a mutant from the source."""
    if name not in sys.modules:
        pkg = types.ModuleType(name); pkg.__path__ = [NODES]; sys.modules[name] = pkg
    if patch is None:
        return importlib.import_module(name + "." + mod)
    src = open(os.path.join(NODES, mod + ".py"), encoding="utf-8").read()
    for old, new in patch:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    m = types.ModuleType(name + "." + mod); m.__package__ = name; m.__file__ = os.path.join(NODES, mod + ".py")
    sys.modules[name + "." + mod] = m
    exec(compile(src, "mut_" + name, "exec"), m.__dict__)
    return m


FX = load("plsv1689")
CORE = open(os.path.join(NODES, "ph_fx_core.py"), encoding="utf-8").read()
JS = open(os.path.join(ROOT, "web", "js", "ph_fx_core.js"), encoding="utf-8").read()
FXN_SRC = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()


def hairs(fx, H, W, n=40, gh=0.5, step=5, span=1200):
    """masks of single hairs (gate_hair 0.5 = one at a time): [(seed, frame, mask)]"""
    out = []
    for s in SEEDS:
        for f in range(0, span, step):
            m = fx.gate_hair_mask(H, W, gh, f, s)
            if m.max() > 0:
                out.append((s, f, m))
            if len(out) >= n * (s - SEEDS[0] + 1) // len(SEEDS):
                break
    return out


def across(m):
    """the hair's profile across itself where it is deepest inside the frame: along the row or the column, whichever is narrower."""
    H, W = m.shape
    q = m.copy(); b = max(4, int(0.03 * min(H, W))); q[:b] = 0; q[-b:] = 0; q[:, :b] = 0; q[:, -b:] = 0
    if q.max() <= 0:
        return None
    y, x = np.unravel_index(int(q.argmax()), q.shape)
    r, c = m[y], m[:, x]
    cut = lambda v, i: v[max(i - 40, 0):i + 41]
    a, b_ = cut(r, x), cut(c, y)
    return a if (a > 0.05 * a.max()).sum() <= (b_ > 0.05 * b_.max()).sum() else b_


# ------------------------------------------------------------------ P1 parity
def p1():
    consts = ("HAIR_WIDTH", "HAIR_BLUR", "HAIR_LEAN", "HAIR_STRIP", "HAIR_DEEPEST", "HAIR_ROOT", "HAIR_TIP", "HAIR_JERK", "HAIR_REST", "HAIR_FLUTTER", "HAIR_LONG", "HAIR_CURL", "HAIR_SOFT", "HAIR_PALE")   # AMENDED v1713: longer, a second bend
    js = {k: json.loads(re.search(r"\b%s = (\[[^\]]*\]|[0-9.eE+-]+)" % k, JS[JS.index("export const HAIR_WIDTH"):JS.index("export function gateHairMask")]).group(1)) for k in consts}
    py = {k: (list(getattr(FX, k)) if isinstance(getattr(FX, k), tuple) else getattr(FX, k)) for k in consts}
    _need(js == py, "P1 the hair's numbers are the same in Python and in the browser")
    if not NODE:
        print("  --    P1 node is not installed: the parity run is left out"); return
    tmpd = tempfile.mkdtemp(prefix="pls1689js_")
    try:
        shutil.copy(os.path.join(ROOT, "web", "js", "ph_fx_core.js"), tmpd)
        H, W = 60, 84
        fr = [(s, f) for s, f, _m in hairs(FX, H, W, n=12, gh=1.0, step=11)]
        src = np.random.default_rng(7).random((H, W, 3))
        st = dict(FX.F_DEFAULTS, flicker=0.3, weave=0.5, gate_hair=1.0)
        json.dump({"fr": fr, "st": st, "H": H, "W": W, "src": src.reshape(-1).tolist()}, open(os.path.join(tmpd, "c.json"), "w"))
        open(os.path.join(tmpd, "m.mjs"), "w").write(r"""
import fs from "node:fs";
const C = await import("./ph_fx_core.js");
const c = JSON.parse(fs.readFileSync("c.json", "utf8"));
const out = c.fr.map(([s, f]) => [Array.from(C.gateHairMask(c.H, c.W, 1.0, f, s)), Array.from(C.filmRender(c.src, c.H, c.W, Object.assign({}, c.st, { pattern_seed: s }), f))]);
fs.writeFileSync("o.json", JSON.stringify(out));
""")
        r = subprocess.run([NODE, "m.mjs"], cwd=tmpd, capture_output=True, text=True, timeout=600)
        if not _need(r.returncode == 0, "P1 the JS core runs in node (%s)" % r.stderr[-200:]):
            return
        o = json.load(open(os.path.join(tmpd, "o.json")))
        dm, bad, seen = 0.0, 0, 0
        for (s, f), (jm, jf) in zip(fr, o):
            pm = FX.gate_hair_mask(H, W, 1.0, f, s)
            dm = max(dm, float(np.abs(pm.reshape(-1) - np.array(jm)).max())); seen += int(pm.max() > 0)
            pf = np.floor(np.clip(FX.film_render(src, dict(st, pattern_seed=s), frame=f), 0, 1) * 255 + 0.5).astype(int)
            bad += int((pf.reshape(-1) != np.array(jf).reshape(-1, 4)[:, :3].reshape(-1)).sum())
        _need(len(fr) >= 8 and seen == len(fr) and dm == 0.0 and bad == 0, "P1 python == node on %d frames with a hair: mask off by %g, %d values of film_render off" % (len(fr), dm, bad))
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


# ------------------------------------------------------------------ S1-S6 the shadow
def s1(fx):
    pk = [float(m.max()) for _s, _f, m in hairs(fx, 384, 512, n=60)]
    mid = [float(a.max()) for a in (across(m) for _s, _f, m in hairs(fx, 384, 512, n=60)) if a is not None]
    return _need(len(pk) >= 30 and max(pk) <= fx.HAIR_DEEPEST + 1e-9 and fx.HAIR_DEEPEST < 0.95 and min(mid) > 0.3,   # AMENDED v1690: under 0.9
                 "S1 never black: density %.2f .. %.2f at its deepest (limit %.2f), %.2f at least inside the frame, %d hairs" % (min(pk), max(pk), fx.HAIR_DEEPEST, min(mid), len(pk)))


def s2(fx):
    st, wd = [], []
    for _s, _f, m in hairs(fx, 768, 1024, n=24):
        a = across(m)
        if a is None:
            continue
        st.append(float(np.abs(np.diff(a)).max() / a.max())); wd.append(int((a > 0.05 * a.max()).sum()))
    return _need(len(st) >= 12 and max(st) < 0.6 and min(wd) >= 0.006 * 768,   # AMENDED v1690: 0.45 and 0.01
                 "S2 a soft edge at 768 rows: steepest step %.2f of the depth (under 0.6), band %d .. %d px wide (0.6 %% of the height or more)" % (max(st), min(wd), max(wd)))


def s3(fx):
    r = []
    for s in SEEDS:
        for f in range(0, 600, 37):
            a, b = fx.gate_hair_mask(480, 640, 0.5, f, s), fx.gate_hair_mask(1080, 1440, 0.5, f, s)
            if a.max() > 0 and b.max() > 0:
                r.append(float((a > 0.05).mean() / max((b > 0.05).mean(), 1e-12)))
    return _need(len(r) >= 20 and 0.6 < float(np.median(r)) < 1.6 and 0.4 < min(r) and max(r) < 2.2,
                 "S3 by the frame's size: share shaded at 480 rows against 1080 rows, median %.2f (%.2f .. %.2f), %d hairs" % (float(np.median(r)), min(r), max(r), len(r)))


def s4(fx):
    pale, n, more = 0, 0, 0
    for _s, _f, m in hairs(fx, 384, 512, n=60):
        ys, xs = np.nonzero(m > 0.02)
        dep = np.minimum(np.minimum(ys, 383 - ys), np.minimum(xs, 511 - xs)).astype(float)
        if dep.max() < 12:
            continue
        v = m[ys, xs]; t = dep / dep.max()
        near, far = v[(t > 0.2) & (t < 0.4)], v[(t > 0.6) & (t < 0.8)]
        if len(near) and len(far):
            n += 1; pale += int(far.max() < 0.97 * near.max()); more += int(far.max() > near.max() + 1e-9)
    return _need(n >= 30 and pale >= 0.33 * n and more == 0, "S4 paler where it stands off the film: %d of %d hairs are weaker further in, %d stronger" % (pale, n, more))   # AMENDED v1690: 0.7 * n


def s5(fx):
    src = np.random.default_rng(5).random((96, 128, 3)) * 0.6 + 0.3
    s, f, _m = hairs(fx, 96, 128, n=6, gh=1.0)[0]
    m = fx.HAIR_PALE * fx.gate_hair_mask(96, 128, 1.0, f, s, None, fx.HAIR_SOFT)      # AMENDED v1717: as it is laid
    out = fx.film_render(src, dict(fx.F_DEFAULTS, gate_hair=1.0, pattern_seed=s), frame=f)
    core = m > 0.5 * m.max()
    left = float(out[core].std() / src[core].std())
    return _need(float(np.abs(out - src * (1.0 - m[..., None])).max()) < 1e-12 and 0.1 < left < 0.97 and float(out.max()) <= float(src.max()),
                 "S5 only light taken away: out = in x (1 - density); the grain under the hair keeps %.2f of its strength" % left)


def s6(fx):
    H, W = 384, 512
    steps = []
    for s in SEEDS:
        prev = None
        for f in range(0, 260):
            m = fx.gate_hair_mask(H, W, 0.5, f, s)
            if m.max() <= 0:
                prev = None; continue
            ys, xs = np.nonzero(m > 0); v = m[ys, xs]; c = (float((xs * v).sum() / v.sum()), float((ys * v).sum() / v.sum()), float(m.sum()))   # AMENDED v1690: the centre by density (the centre of the pixels above half depth jumps by itself on a narrow hair)
            if prev is not None and abs(c[2] - prev[2]) < 0.5 * prev[2]:
                steps.append(math.hypot(c[0] - prev[0], c[1] - prev[1]) / min(H, W))
            prev = c
    steps = np.array(steps)
    rest, jump = float((steps < 0.0004).mean()), float((steps > 0.001).mean())
    return _need(len(steps) > 200 and rest > 0.5 and 0.03 < jump < 0.4,
                 "S6 jerks: it rests in %d %% of the frames and jumps in %d %% (%d steps; a jump is over 0.1 %% of the short side)" % (100 * rest, 100 * jump, len(steps)))


# ------------------------------------------------------------------ S7 the node
def s7(name="plsv1689n", patch=None):
    import torch
    fxn = load(name, "ph_fx_nodes", patch) if patch else load(name, "ph_fx_nodes")
    rcp, fxc = load(name, "ph_film_recipe"), load(name, "ph_fx_core")
    seed, n, H, W = 2094697662, 6, 240, 320                         # AMENDED v1713: one hair at a time -- a seed that has it in these frames
    kw = {}
    for grp in fxn.ULSFXFilm.INPUT_TYPES().values():
        for k, v in grp.items():
            if isinstance(v, tuple) and len(v) > 1 and isinstance(v[1], dict) and "default" in v[1]:
                kw[k] = v[1]["default"]
    kw.update(pattern_seed=seed, damage=3.0, gate=0.0, fade=0.0, flicker=0.0, weave=0.0, leak=0.0, burn=0.0, loop_frames=0, wear_blend="light (screen)")
    kw.pop("preset", None); kw.pop("image", None)
    bank = rcp.bank_of(text=json.dumps({"v": 2, "picks": [], "level": "badly scratched", "seed": seed, "fresh": True, "film": "black and white", "gate": "none", "leak": "none", "slip": "none", "time": "steady", "floor": "much"}))
    clip = torch.from_numpy(np.full((n, H, W, 3), 0.3, np.float32))
    run = lambda gh: np.asarray(fxn.ULSFXFilm().apply(clip, "custom", bank=bank, **dict(kw, gate_hair=gh))["result"][0], np.float64)
    a, b = run(0.0), run(1.0)
    worst, shaded, lit = 0.0, 0, 0
    for f in range(n):
        m = fxc.HAIR_PALE * fxc.gate_hair_mask(H, W, 1.0, f, seed, None, fxc.HAIR_SOFT)   # AMENDED v1717
        worst = max(worst, float(np.abs(b[f] - np.clip(a[f] * (1.0 - m[..., None]), 0, 1)).max()))
        shaded += int((m > 0.12).sum()); lit += int(((m > 0.12) & (a[f].max(-1) > 0.36)).sum())
    return _need(shaded > 100 and lit > 10 and worst < 1e-5,
                 "S7 laid last: FX Film with a recipe and a hair = the same run without the hair, shaded (off by %.1e; %d shaded pixels, %d of them carry a light mark)" % (worst, shaded, lit))


def w():
    old = "preset,fade,flicker,weave,dust,dust_size,scratches,leak,burn,loop_frames,pattern_seed,defect_bank,defects,gate,defect_size,scratch_light,intermittency,gate_hair,clip_lines,clip_scuffs,clip_dust,wear_frequency,wear_strength,wear_blend,clip_line_width,profile_lines,profile_scratches,profile_specks_light,profile_specks_dark,profile_mix,damage"
    bl = open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v414.txt"), encoding="utf-8").read()
    names = re.findall(r'^ +"([a-z_]+)": \(', FXN_SRC[FXN_SRC.index("class ULSFXFilm"):FXN_SRC.index('"tracks": ("PH_TRACK"', FXN_SRC.index("class ULSFXFilm"))], re.M)
    _need("ULSFXFilm\t" + old + "," in bl and [x for x in names if x != "image"][:len(old.split(","))] == old.split(","), "W FX Film has the widgets of v1688, in their order (no new one)")   # AMENDED v1691: three fields appended, the baseline regenerated
    tip = FXN_SRC[FXN_SRC.index('"gate_hair": ("FLOAT"'):FXN_SRC.index('"clip_lines": ("FLOAT"')]
    _need("soft edge" in tip and "never pure black" in tip and "jerks" in tip and "tremble" not in tip, "W the tooltip says what it is: a soft edge, never pure black, moving in jerks")   # AMENDED v1690: the wording
    _need("gate_hair=0.0, **off" in FXN_SRC and '_hair(render)' in FXN_SRC and "0.03 * hm" not in CORE and "0.03 * a" not in JS, "W the source: FX Film lays the hair itself, last; no painted hair left (Python, JS)")


p1(); s1(FX); s2(FX); s3(FX); s4(FX); s5(FX); s6(FX); s7(); w()
base = list(_fails)

# ------------------------------------------------------------------ M1-M7
MUT = [("M1 a hard edge", s2, [("            cov = p * q * np.sqrt(q)", "            cov = p * (d < 1.0)")]),
       ("M2 a black core", s1, [("            p = min(HAIR_DEEPEST, HAIR_STRIP * w / b)", "            p = 1.0")]),
       ("M3 no lean", s4, [("            b = b0 * (1.0 + lean * u) + 1.0 ", "            b = b0 + 1.0 ")]),
       ("M4 paint instead of shadow", s5, [("    return x * (1.0 - HAIR_PALE * gate_hair_mask(x.shape[0], x.shape[1], gh, f, seed, vary, HAIR_SOFT)[..., None])", "    hm = HAIR_PALE * gate_hair_mask(x.shape[0], x.shape[1], gh, f, seed, vary, HAIR_SOFT)[..., None]\n    return x * (1.0 - hm) + 0.03 * hm")]),
       ("M5 the old tremble", s6, [("        s = key * 131 + t // rest ", "        s = key * 131 + t ")]),
       ("M6 fixed pixels", s3, [("_hs(key, 9, sh + 43)) * mn", "_hs(key, 9, sh + 43)) * 768.0"), ("_hs(key, 10, sh + 43)) * mn", "_hs(key, 10, sh + 43)) * 768.0")])]
QUIET[0] = True
for i, (what, check, patch) in enumerate(MUT):
    _fails.clear(); check(load("plsv1689m%d" % i, patch=patch))
    print(("  ok    " if _fails else "  FAIL  ") + what + " is caught")
    if not _fails:
        base.append(what)
_fails.clear()
s7("plsv1689m7", [("gate_hair=0.0, **off)), frame=frame)", "gate_hair=float(gate_hair), **off)), frame=frame)"),
                  ('"Film", _hair(render),', '"Film", render,')])
print(("  ok    " if _fails else "  FAIL  ") + "M7 the hair under the marks is caught")
if not _fails:
    base.append("M7 the hair under the marks")
print("[test_v1689_gate_hair_shadow] %s" % ("FAIL (%d): %s" % (len(base), "; ".join(base)) if base else "PASS"))
sys.exit(1 if base else 0)

"""v1673: a film SHOWN -- thrown on a wall and filmed off it (measured on a 1970s home movie filmed off the wall).

  S1  the veil: black stands at BLACK, white at WHITE (warm, lifted); much 0 leaves the picture, 0.5 is half way
  S2  the beat: every other picture darker -- a picture stands off the mean of its neighbours by 3 to 12 % at the
      median, the sign flips in more than 85 steps of 100; the brightness stays within 0.85..1.15; it closes over a
      loop; much 0 = 1
  S3  the window "projected": soft over 6 to 10 % of the width, round corners, by name only ("auto" never draws it);
      the other varieties' edges keep their wavelength
  S4  the recipe: the look "home movie on the wall" is shown; "screen": "projected" alone is; the window "projected"
      with "auto" is; "none" is not; FX Film's damage scales it (0.5 -> half); a film not shown comes back untouched
  S5  the wall around the window takes the picture's light: brighter under a bright picture than under a dark one,
      warm (red > green > blue); the picture's middle is the veiled picture times the window's field
  S6  Python = browser (FRESH, LOOKS), the row "shown" is there; the pane = the run (JS layAfter against screen() +
      window()) within 3 levels
  S7  (v1674) the beat is the camera's: it goes by the frame taken, not by the picture a slower film holds -- in
      the look's own run (16 pictures in 24 frames) every other frame still stands off its neighbours by 3 % and more
      AMENDED v1682: the pane lays the lamp's light before the veil (the pinned line names it)
      (mutation: the beat by the picture held -> S7 red)
  M   mutations: the beat not alternating -> S2 red; the wall's light not laid -> S5 red; the pane without the
      veil -> S6 red
"""
import importlib.util, io, json, os, re, shutil, subprocess, sys, tempfile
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


def load(file, patch=()):
    src = open(os.path.join(NODES, file), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(file[:-3] + "_t", loader=None))
    m.__file__ = os.path.join(NODES, file); m.__package__ = ""
    exec(compile(src, file[:-3] + "_t", "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1673_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC0
import ph_film_screen as SC0
import ph_film_gate as GT0
SEED = 2094697661
T = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "light wear", "seed": SEED, "fresh": True, "leak": "none", "slip": "none"}, **k))
JS = open(os.path.join(ROOT, "web", "js", "ph_fx.js"), encoding="utf-8").read()
JSB = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()


def s1(SC):
    k, w = np.zeros((4, 4, 3), np.float32), np.ones((4, 4, 3), np.float32)
    _need(np.allclose(SC.veil(k, 1.0)[0, 0], SC.BLACK, atol=1e-5) and np.allclose(SC.veil(w, 1.0)[0, 0], SC.WHITE, atol=1e-5)
          and SC.BLACK[0] > SC.BLACK[1] > SC.BLACK[2] > 0.1 and SC.WHITE[0] > SC.WHITE[2] and max(SC.WHITE) < 0.95, "S1 black at BLACK, white at WHITE: lifted and warm")
    _need(SC.veil(k, 0.0) is k and np.allclose(SC.veil(k, 0.5)[0, 0], 0.5 * np.asarray(SC.BLACK), atol=1e-5), "S1 much 0 leaves the picture, 0.5 is half way")


def s2(SC):
    okk = True
    for sd in range(SEED, SEED + 6):
        f = np.array([SC.factor(sd, k) for k in range(480)])
        off = (f[1:-1] - 0.5 * (f[:-2] + f[2:])) / f[1:-1]
        flips = float(np.mean(np.sign(off[1:]) != np.sign(off[:-1])))
        okk = okk and 0.03 <= float(np.median(np.abs(off))) <= 0.12 and flips > 0.85 and 0.85 < f.min() and f.max() < 1.15
    _need(okk, "S2 every other picture darker: off its neighbours by %.1f %% at the median, the sign flips in %.0f of 100, within 0.85..1.15" % (100 * float(np.median(np.abs(off))), 100 * flips))
    _need(all(abs(SC.factor(SEED, k, 96) - SC.factor(SEED, k + 96, 96)) < 1e-9 for k in range(0, 96, 5)) and SC.factor(SEED, 3, 0, 0.0) == 1.0, "S2 it closes over a loop; much 0 = 1")


def s3(GT):
    g = [GT.make(np.random.default_rng([s, 1649]), "projected") for s in range(40)]
    _need(all(0.06 <= q["soft"] <= 0.1 and min(q["corner"]) >= 0.035 and q["tone"] <= 0.04 and not q.get("perf") for q in g), "S3 'projected': soft over 6 to 10 %% of the width, round")
    drawn = {GT.make(np.random.default_rng([s, 7]))["variety"] for s in range(300)}
    c = GT.make(np.random.default_rng([5, 1649]), "clean gate")
    _need("projected" not in drawn and all(GT.ROUGH_LEN[0] <= v["rough_len"] <= GT.ROUGH_LEN[1] for v in c["sides"].values()), "S3 by name only; the other varieties keep their edges")


def s4(RC):
    look = RC.bank_of(text=T(look="home movie on the wall"))
    x = np.full((60, 80, 3), 0.5, np.float32)
    _need(RC.screen_much(look, 1.0) == 1.0 and look["gates"][0]["made"]["variety"] == "projected" and look["recipe"]["cadence"] == 16, "S4 the look is shown, in its window, at 16 pictures")
    _need(RC.screen_much(RC.bank_of(text=T(screen="projected")), 1.0) == 1.0 and RC.screen_much(RC.bank_of(text=T(gate="projected")), 1.0) == 1.0
          and RC.screen_much(RC.bank_of(text=T(gate="projected", screen="none")), 1.0) == 0.0 and RC.screen_much(RC.bank_of(text=T(gate="super 8")), 1.0) == 0.0, "S4 the switch: projected, auto with the window, none")
    plain = RC.bank_of(text=T(gate="super 8"))
    _need(RC.screen_much(look, 0.5) == 0.5 and RC.screen_much(look, 3.0) == 1.0 and RC.screen(x, plain, 1.0, SEED, 0) is x and RC.screen(x, look, 0.0, SEED, 0) is x, "S4 damage scales it; a film not shown comes back untouched")


def s5(RC):
    look = RC.bank_of(text=T(look="home movie on the wall"))
    H, W = 120, 160
    lit, dark = np.full((H, W, 3), 0.8, np.float32), np.full((H, W, 3), 0.1, np.float32)
    a, b = RC.window(lit, look, 1.0, SEED, 0), RC.window(dark, look, 1.0, SEED, 0)
    wall_a, wall_b = a[1, 1], b[1, 1]
    _need(wall_a.mean() > wall_b.mean() + 0.08 and wall_a[0] > wall_a[1] > wall_a[2] and wall_b.mean() > 0.1, "S5 the wall follows the picture (%.3f against %.3f), warm" % (wall_a.mean(), wall_b.mean()))
    g = look["gates"][0]["made"]
    m = GT0.draw(g, W, H, *GT0.stand(g, 0, SEED, 0))
    _need(abs(float(a[H // 2, W // 2, 0]) - 0.8 * float(m[H // 2, W // 2])) < 0.01, "S5 the picture's middle is the picture under the window's field")


def s6(RC, js):
    fj = json.loads(re.search(r"export const FRESH = (\{.*?\});", JSB).group(1)); lj = json.loads(re.search(r"export const LOOKS = (\{.*?\}\});", JSB).group(1))
    _need(fj == RC0.FRESH and lj == RC0.LOOKS and '["screen", "shown",' in JSB and RC0.FRESH["screen"] == ["auto", "none", "projected"] and RC0.FRESH["gate"][-1] == "projected", "S6 FRESH and LOOKS: Python = browser, the row 'shown' is there")
    from PIL import Image
    W, H = 160, 120
    b = RC.bank_of(text=T(look="home movie on the wall"))
    png, cols, n, info = RC.preview_png(b, SEED, W, H, 1.0, extra=True)
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    m = re.search(r"export function layAfter\(.*?\n}\n", js, re.S)
    if not _need(bool(m) and shutil.which("node") and bool(info.get("screen")) and len(info["screen"]["beat"]) == n, "S6 layAfter found, node there, the sheet's notes carry the wall"):
        return
    d = tempfile.mkdtemp(dir=tmp)
    open(os.path.join(d, "s.bin"), "wb").write(np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], -1).tobytes())
    yy, xx = np.mgrid[0:H, 0:W]
    q8 = (np.stack([0.2 + 0.6 * xx / W, 0.2 + 0.5 * yy / H, 0.5 + 0 * xx], -1) * 255 + 0.5).astype(np.uint8)
    open(os.path.join(d, "p.bin"), "wb").write(np.concatenate([q8, np.full((H, W, 1), 255, np.uint8)], -1).tobytes())
    sh = {"sw": a.shape[1], "cols": cols, "frames": n, "extra": info}
    worst = 0
    for f in (0, 7):
        code = m.group(0).replace("export ", "") + """
const fs = require("fs"); const sh = %s; sh.data = new Uint8ClampedArray(fs.readFileSync(%r));
const px = new Uint8ClampedArray(fs.readFileSync(%r)); layAfter(px, sh, {gate: 1}, %d, %d, %d);
fs.writeFileSync(%r, Buffer.from(px.buffer));""" % (json.dumps(sh), os.path.join(d, "s.bin"), os.path.join(d, "p.bin"), f, W, H, os.path.join(d, "o.bin"))
        r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
        if r.returncode:
            if not QUIET[0]:
                print(r.stderr[-600:])
            _need(False, "S6 node ran")
            return
        got = np.frombuffer(open(os.path.join(d, "o.bin"), "rb").read(), np.uint8).reshape(H, W, 4)[..., :3].astype(int)
        x = q8.astype(np.float32) / 255
        want = (np.clip(RC0.window(RC0.screen(x, b, 1.0, SEED, f, 0), b, 1.0, SEED, f, 0, 1.0), 0, 1) * 255 + 0.5).astype(int)
        worst = max(worst, int(np.percentile(np.abs(got - want), 99.5)))
    _need(worst <= 3, "S6 the pane = the run: veil, beat, window, the wall's light (99.5 %% within %d levels)" % worst)


def s7(FCm):
    T7 = json.dumps({"v": 2, "picks": [], "level": "light wear", "seed": SEED, "fresh": True, "look": "home movie on the wall"})
    F = FCm.film(T7, 72, 96, 72, ground="grey", gate=0.0)
    L = F.reshape(len(F), -1).mean(1).astype(np.float64)
    off = (L[1:-1] - 0.5 * (L[:-2] + L[2:])) / L[1:-1]
    src = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
    _need(float(np.median(np.abs(off))) >= 0.03 and "y = _RC.screen(y, recipe, dm, rs, shot, rl)" in src and "shot = frame" in src,
          "S7 at 16 pictures in 24 frames the beat still goes frame by frame (%.1f %% at the median)" % (100 * float(np.median(np.abs(off)))))


def mutations():
    QUIET[0] = True
    veil_js = "const v = px[i + c] / 255 * lp, o = Math.min(Math.max((v + mu * ((SC.black[c] + v * (SC.white[c] - SC.black[c])) - v)) * bt, 0), 1);"
    assert veil_js in JS
    for name, fn in (("the beat not alternating", lambda: s2(load("ph_film_screen.py", [("(1.0 if f % 2 == 0 else -1.0)", "1.0")]))),
                     ("the wall's light not laid", lambda: s5(load("ph_film_recipe.py", [("    if much > 0.0:                                         # v1673: the wall around the picture takes the picture's light", "    if False:")]))),
                     ("the beat by the picture held", lambda: s7(load("ph_film_colour.py", [("y = RC.screen(y, bank, damage, seed, k, frames)", "y = RC.screen(y, bank, damage, seed, f, frames)")]))),
                     ("the pane without the veil", lambda: s6(RC0, JS.replace(veil_js, "const v = px[i + c] / 255 * lp, o = Math.min(Math.max(v * bt, 0), 1);")))):
        n0 = len(_fails)
        fn()
        red = len(_fails) > n0
        del _fails[n0:]
        QUIET[0] = False
        _need(red, "M  mutation '%s' turns the guard red" % name)
        QUIET[0] = True
    QUIET[0] = False


if __name__ == "__main__":
    import ph_film_colour as FC0
    s1(SC0); s2(SC0); s3(GT0); s4(RC0); s5(RC0); s6(RC0, JS); s7(FC0)
    mutations()
    print("FAILED: " + "; ".join(_fails) if _fails else "PASS test_v1673_shown_on_a_wall")
    sys.exit(1 if _fails else 0)

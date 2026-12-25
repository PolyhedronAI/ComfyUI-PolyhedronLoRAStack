"""v1662: colour film (line F, stages F1 + F2) -- the recipe's "film", a leak's run of colours, flashes and glow.

  C1  black and white stays as it was: plan() gives the same episodes as v1661 (digest), and lay() on a grey picture
      (auto, warm, red) is the same bytes with the colour code switched off (field() only, one tone)
  C2  RAMPS: four families (burn, amber, violet, cyan); a run of colours -- rim and core differ in hue, the core is
      paler (less saturated) than the rim; burn's rim is red to magenta (hue > 330 or < 20), cyan's rim is blue
  C3  on colour film a tone of RAMPS colours the light by its strength: weak light and strong light of one frame have
      different hues; a tone of TONES stays one tone
  C4  time on colour film: flashes on 1-7 frames with gaps, or a glow from the left (perforation) side that swells;
      over many episodes about one in four is a glow; an episode never runs longer than planned (flash) and
      black and white episodes keep their length
  C5  the recipe: "film" auto / black and white / colour is read, written (fresh_text), reaches the bank and the
      report; "black and white" on a colour picture gives white light and the old timing; "colour" on a grey picture
      gives coloured light; browser FRESH = Python FRESH; the console takes --film
  M   mutations: the ramp flattened to one colour -> C3 red; flashes switched off (field() on colour film) -> C4 red;
      "film" not passed to lay() -> C5 red
"""
import hashlib, importlib.util, json, os, re, shutil, subprocess, sys, tempfile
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


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1662_")
UD.user_root = lambda: tmp
SEED = 2094697661


def hue(c):
    import colorsys
    return colorsys.rgb_to_hsv(*[float(v) for v in c])


def c1(LK):
    eps = LK.plan(1440, SEED, 6.0)
    dg = hashlib.sha1(json.dumps([{k: v for k, v in e.items() if not k.startswith("_")} for e in eps], sort_keys=True).encode()).hexdigest()
    _need(dg == "32a416e87e1a34cf1dac95763a525320ddb430c6", "C1 plan() as at v1661 (%s)" % dg[:12])
    g = np.full((60, 80, 3), 0.3, np.float32)
    ok = True
    for f in range(0, 1440, 11):
        for tone in ("auto", "warm", "red"):
            want = g
            c = np.asarray(LK.TONES["white" if tone == "auto" else tone], np.float32)
            for e in eps:
                a = LK.field(e, 80, 60, f, 1440)
                if a is not None:
                    want = 1.0 - (1.0 - want) * (1.0 - np.clip(a[..., None] * c[None, None, :] * 1.0, 0.0, 1.0))
            ok = ok and np.array_equal(LK.lay(g, eps, f, 1440, 1.0, tone), want)
    _need(ok, "C1 a black and white picture: lay() is the old sum, bytes equal")


def c2(LK):
    _need(sorted(LK.RAMPS) == ["amber", "burn", "cyan", "violet"], "C2 four families of colour")
    ok = True
    for t in LK.RAMPS:
        lut = LK.ramp_lut(t)
        h0, s0, _ = hue(lut[40]); h1, s1, _ = hue(lut[245])
        ok = ok and s1 < s0 and float(np.abs(lut[40] - lut[245]).max()) > 0.05
    _need(ok, "C2 every run: the core is paler than the rim, and another colour")
    hb = hue(LK.ramp_lut("burn")[40])[0] * 360; hc = hue(LK.ramp_lut("cyan")[40])[0] * 360
    _need((hb > 330 or hb < 20) and 200 < hc < 250, "C2 burn's rim is red (%.0f), cyan's rim is blue (%.0f)" % (hb, hc))


def lit(LK, eps, W=80, H=60, n=1440):
    for e in eps:
        for k in range(e["n"] + 40):
            a = LK.field_colour(e, W, H, (e["t"] + k) % n, n)
            if a is not None and a.max() > 0.6 and (a > 0.1).mean() > 0.1:
                return e, (e["t"] + k) % n, a
    return None, None, None


def c3(LK):
    eps = LK.plan(1440, SEED, 20.0)
    e, f, a = lit(LK, eps)
    if not _need(e is not None, "C3 a strong flash found"):
        return
    black = np.zeros((60, 80, 3), np.float32)
    y = LK.lay(black, [e], f, 1440, 1.0, "burn", "colour")
    weak = y[(a > 0.12) & (a < 0.3)].mean(0); strong = y[a > 0.6].mean(0)
    hw, hs = hue(weak / weak.max()), hue(strong / strong.max())
    d = abs(hw[0] - hs[0]) * 360; d = min(d, 360 - d)
    _need(d > 8 and hs[1] < hw[1], "C3 burn: weak light hue %.0f sat %.2f, strong light hue %.0f sat %.2f" % (hw[0] * 360, hw[1], hs[0] * 360, hs[1]))
    y = LK.lay(black, [e], f, 1440, 1.0, "red", "colour")
    w2 = y[(a > 0.12) & (a < 0.3)].mean(0); s2 = y[a > 0.6].mean(0)
    _need(float(np.abs(w2 / w2.max() - s2 / s2.max()).max()) < 0.02, "C3 a tone of TONES stays one tone")


def c4(LK):
    eps = LK.plan(14400, SEED, 24.0)
    kinds = [LK.as_colour(e)["kind"] for e in eps]
    gl = kinds.count("glow") / float(len(kinds))
    _need(len(eps) > 150 and 0.15 < gl < 0.35, "C4 about one episode in four is a glow (%.2f of %d)" % (gl, len(eps)))
    ok_len, ok_gap, ok_side, ok_swell = True, True, True, True
    for e in eps[:80]:
        c = LK.as_colour(e)
        if c["kind"] == "flash":
            ok_len = ok_len and c["n"] == e["n"] and all(1 <= ln <= 7 and k0 + ln <= e["n"] for k0, ln, _ in c["parts"])
            ok_gap = ok_gap and all(b[0] > a[0] + a[1] for a, b in zip(c["parts"], c["parts"][1:]))
        else:
            ok_side = ok_side and c["parts"][0][2]["side"] == "left" and c["fade"] >= 3
            a1 = LK.field_colour(e, 40, 30, e["t"], 14400); a2 = LK.field_colour(e, 40, 30, (e["t"] + c["fade"]) % 14400, 14400)
            ok_swell = ok_swell and a1 is not None and a2 is not None and a2.max() > a1.max() * 1.5
    _need(ok_len, "C4 flashes: on 1 to 7 frames, inside the planned episode")
    _need(ok_gap, "C4 flashes: a gap between them")
    _need(ok_side and ok_swell, "C4 a glow sits at the perforation side and swells")
    e = eps[0]
    on_bw = sum(LK.field(e, 40, 30, (e["t"] + k) % 14400, 14400) is not None for k in range(e["n"] + 5))
    _need(on_bw == e["n"], "C4 black and white: the episode keeps its length (%d)" % on_bw)


def c5(LK, RC):
    T = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "badly scratched", "seed": 7, "fresh": True, "leak": 30}, **k))
    r = RC.parse(T(film="colour", leak_tone="cyan"))
    _need(r["film"] == "colour" and r["leak_tone"] == "cyan" and RC.parse(T())["film"] == "auto" and RC.parse(T(film="x"))["film"] == "auto", "C5 \"film\" is read")
    back = json.loads(RC.fresh_text(r))
    _need(back.get("film") == "colour" and back.get("leak_tone") == "cyan" and "film" not in json.loads(RC.fresh_text(RC.parse(T()))), "C5 fresh_text() writes it, not the default")
    grey = np.full((45, 60, 3), 0.3, np.float32); col = grey * np.array([1.6, 1.0, 0.5], np.float32)
    def lights(text, x):
        b = RC.bank_of(text=text)
        out = []
        for f in range(0, 1440):
            y = RC.light(x, b, 1.0, 7, f)
            if float(np.abs(y - x).max()) > 0.05:
                out.append((y - x) / (1.0 - x))
        return b, out
    b, lc = lights(T(film="colour"), grey)
    _need(b["recipe"]["film"] == "colour" and lc and max(float((l.max(-1) - l.min(-1)).max()) for l in lc) > 0.1, "C5 \"colour\" on a grey picture: coloured light")
    b2, lb = lights(T(film="black and white"), col)
    _need(lb and max(float((l.max(-1) - l.min(-1)).max()) for l in lb) < 1e-3, "C5 \"black and white\" on a colour picture: white light")
    _need(len(lb) > len(lc) * 1.5, "C5 black and white keeps the long episodes (%d frames lit against %d in flashes)" % (len(lb), len(lc)))
    FD = sys.modules.get("ph_film_defects") or __import__("ph_film_defects")
    js = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
    m = re.search(r"export const FRESH = (\{.*?\});", js)
    _need(bool(m) and json.loads(m.group(1)) == RC.FRESH and '["film", "film"' in js, "C5 the browser's FRESH = Python's, a row for the film")
    r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "fresh", "--film", "colour", "--leak-tone", "violet"], capture_output=True, text=True)
    _need(r.returncode == 0 and json.loads(r.stdout.strip().splitlines()[-1]).get("film") == "colour", "C5 the console takes --film")


print("v1662 colour film: film switch, run of colours, flashes and glow")
import ph_film_leak as LK
import ph_film_recipe as RC
c1(LK); c2(LK); c3(LK); c4(LK); c5(LK, RC)
base = list(_fails)
def mut(label, fn):
    QUIET[0] = True; _fails.clear(); fn(); red = bool(_fails); QUIET[0] = False
    _need(red, label)
    if not red: base.append(label)
# AMENDED v1668: the run of colours is smoothed as colours after this line (v1667)
mut("M the ramp flattened to one colour -> C3 red", lambda: c3(load("m_lk1", "ph_film_leak.py", [("        rgb = np.array([_hsv(h, s) for h, s in zip(hue, sat)], np.float64)", "        rgb = np.array([_hsv(hue[128], sat[128]) for h, s in zip(hue, sat)], np.float64)")])))
# AMENDED v1667: the line that decides glow or flashes takes the said way too (v1666)
mut("M flashes switched off -> C4 red", lambda: c4(load("m_lk2", "ph_film_leak.py", [("        if (u < GLOWS) if how not in (\"flashes\", \"glow\") else how == \"glow\":", "        if True:")])))
def m3():
    sys.modules["ph_film_leak"] = LK
    c5(LK, load("m_rc", "ph_film_recipe.py", [('n, 1.0, tone, (bank.get("recipe") or {}).get("film", "auto"), how, seed,', 'n, 1.0, tone, "auto", how, seed,')]))
mut("M \"film\" not passed to lay() -> C5 red", m3)
sys.modules["ph_film_recipe"] = RC
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1662_colour_film")
sys.exit(1 if base else 0)

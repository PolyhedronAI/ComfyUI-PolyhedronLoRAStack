# -*- coding: utf-8 -*-
"""v1695: the damage of a film with a picture; the search for a measured film runs beside the pane.

  P  plates: repeated pictures dropped, the picture gone, weave and flicker out and counted, the marks stand
  S  the calmest stretch; marks a picture restated for the whole frame
  K  the Defect Bank's kind (appended last), its way into the profile
  O  the originals that come with the pack: listed, found, with their settings
  B  the search: started once, asked again, an error said once
  J  the pane's lines; the pane asks again instead of waiting
  M  mutations
"""
import importlib
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nodes"))
PL = importlib.import_module("ph_film_plate")
MT = importlib.import_module("ph_film_match")
FD = importlib.import_module("ph_film_defects")
fails = []


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


# ---- P: a clip with a picture, 30 pictures, every fifth shown twice, the frame weaves, the light flickers
import cv2
H, W, N = 180, 240, 30
rs = np.random.default_rng(1695)
pic = cv2.GaussianBlur(rs.random((H + 8, W + 8)).astype(np.float32), (0, 0), 3.0)
pic = (pic - pic.min()) / (pic.max() - pic.min()) * 0.6 + 0.2
SH = [(int(rs.integers(-1, 2)), int(rs.integers(-1, 2))) for _ in range(N)]
FL = [1.0 + float(rs.uniform(-0.05, 0.05)) for _ in range(N)]
MARKS = {7: (60, 80, 0.25), 13: (120, 150, -0.2), 19: (40, 200, 0.25)}       # picture -> (y, x, how much)
clip = []
for t in range(N):
    dy, dx = SH[t]
    f = pic[4 + dy:4 + dy + H, 4 + dx:4 + dx + W] * FL[t]
    f = f.copy()
    if t in MARKS:
        y, x, a = MARKS[t]
        f[y - 1:y + 2, x - 1:x + 2] += a
    if 10 <= t < 22:
        f[:, 100] += 0.05                                    # a running line
    fr = np.repeat(np.clip(f, 0, 1)[:, :, None], 3, axis=2).astype(np.float32)
    clip.append(fr)
    if t % 5 == 4:
        clip.append(fr.copy())                               # shown twice


def run():
    d = tempfile.mkdtemp()
    store, n, calm, shifts, flick = PL.plates(clip, d, 64, width=W)
    return np.asarray(store[:n]).astype(np.float32) / 255.0 - 0.5, n, calm, shifts, flick


def stand(P):
    """every mark stands on its plate and on no other"""
    for t, (y, x, a) in MARKS.items():
        v = P[t - 1][y - 2:y + 3, x - 2:x + 3]
        if not (np.sign(a) * v).max() > 0.08:
            return False
        if np.abs(P[t - 2][y - 2:y + 3, x - 2:x + 3]).max() > 0.03:
            return False
    return True


P, n, calm, shifts, flick = run()
ok("P1 a picture shown twice is one picture", n == N - 2, n)
ok("P2 the marks stand, each on its picture", stand(P))
quiet = np.delete(P, [t - 1 for t in MARKS], axis=0)[:, :, np.r_[0:95, 106:W]]
ok("P3 the picture is gone", float(np.mean(np.abs(quiet) > 0.02)) < 0.002, float(np.mean(np.abs(quiet) > 0.02)))
ok("P4 the running line stands while it runs", abs(float(np.median(P[14][10:-10, 100])) - 0.05) < 0.03 and abs(float(np.median(P[3][10:-10, 100]))) < 0.01,
   (float(np.median(P[14][10:-10, 100])), float(np.median(P[3][10:-10, 100]))))
ok("P5 weave and flicker are counted", 0.7 < float(np.mean(np.abs(shifts))) * W / 960.0 < 1.5 and 0.01 < float(np.median(flick)) < 0.08 and float(np.median(calm)) > 0.9,
   (float(np.mean(np.abs(shifts))) * W / 960.0, float(np.median(flick)), float(np.median(calm))))

# ---- S
c = np.r_[np.full(36, 0.7), np.full(36, 0.95), np.full(40, 0.3), np.full(20, 0.8)]
ok("S1 the calmest stretch, restless pictures left out", PL.stretch(c, 36) == list(range(36, 72)) and PL.stretch(c, 500) == [i for i in range(132) if c[i] >= PL.MIN_CALM])
ok("S2 a restless clip still gives its calmest pictures", len(PL.stretch(np.full(50, 0.2), 30)) == 30)
prof = {"scratches": {"per_frame": 1.0}, "specks": {"light": {"per_frame": 4.0}, "dark": {"per_frame": 8.0}}, "source": {}}
PL.restate(prof, 0.8, 30, shifts, flick)
ok("S3 marks a picture are stated for the whole frame", abs(prof["scratches"]["per_frame"] - 1.25) < 1e-9 and abs(prof["specks"]["dark"]["per_frame"] - 10.0) < 1e-9
   and prof["source"]["picture"]["calm_share"] == 0.8 and len(prof["source"]["picture"]["weave_px_of_960"]) == 2 and "lower bound" in PL.describe(prof))

# ---- K
src = open(os.path.join(ROOT, "nodes", "ph_film_defects.py"), encoding="utf-8").read()
ok("K1 the kind is appended last, the others stay", FD.KINDS[-1] == "measure film with a picture -> profile" == FD.PICTURE_KIND and FD.KINDS[4] == "measure clip -> profile"
   and FD.KINDS[5] == "harvest -> single defects" and FD.KINDS[7].startswith("library"))
ok("K2 it goes the profile's way with the picture taken away", "self._profile(save_as, scan_folder, image, picture=True)" in src and "_PL.build_profile" in src
   and src.index("if kind == PICTURE_KIND") > src.index('startswith("measure clip")'))

# ---- O
ok("O1 the originals that come with the pack are listed", "seven_samurai_trailer" in MT.names(), MT.names())
pp = MT.profile_path("seven_samurai_trailer")
m0 = MT.matched("seven_samurai_trailer") if pp else {}
ok("O2 ... with their profile and their settings (no search)", bool(pp) and m0.get("version") == MT.VERSION and set(m0["film"]["kinds"]) == {"line", "scratch", "dust", "dirt"}
   and m0["picture"]["pictures"] > 100 and MT.profile_path("../x") is None and MT.profile_path("") is None)

# ---- B
calls = []


def slow(name, say=None, again=False):
    calls.append(name)
    (say or (lambda t: None))("round 1 of 5")
    time.sleep(0.4)
    if name == "bad":
        raise ValueError("no good")
    return {"version": MT.VERSION, "film": {"kinds": {}}}


def search():
    with tempfile.TemporaryDirectory() as d:
        for nme in ("one", "bad"):
            os.makedirs(os.path.join(d, nme))
            open(os.path.join(d, nme, "profile.json"), "w").write("{}")
        old = (MT.matched, MT.profile_path)
        MT.matched, MT.profile_path = slow, (lambda nme: os.path.join(d, os.path.basename(nme), "profile.json") if os.path.basename(nme) in ("one", "bad") else None)
        MT._jobs.clear()
        calls.clear()
        try:
            a = MT.start("one")
            b = MT.start("one")
            w = MT.start("bad")
            time.sleep(0.2)
            mid = MT.start("one")
            time.sleep(0.5)
            open(os.path.join(d, "one", "film.json"), "w").write("{}")
            done = MT.start("one")
            x = MT.start("bad")
            time.sleep(0.8)
            try:
                MT.start("bad")
                err = ""
            except ValueError as e:
                err = str(e)
            try:
                MT.start("none")
                gone = False
            except ValueError:
                gone = True
            return (a.get("busy") and b.get("busy") and w.get("waiting") and mid["say"] == "round 1 of 5" and done.get("version") == MT.VERSION and not done.get("busy")
                    and x.get("busy") and err == "no good" and gone and calls.count("one") == 2 and calls.count("bad") == 1 and "bad" not in MT._jobs)
        finally:
            MT.matched, MT.profile_path = old
            MT._jobs.clear()


ok("B1 started once, asked again, one at a time, an error said once", search())

# ---- J
with tempfile.TemporaryDirectory() as dd:
    cut = lambda t: "\n".join(("const %s = { registerExtension() {}, apiURL: (u) => u };" % l.split("{")[1].split("}")[0].strip()) if "../../scripts/" in l else l for l in t.split("\n"))
    for f in ("ph_film_compose", "ph_defect_browser", "ph_fx_core"):
        t = cut(open(os.path.join(ROOT, "web", "js", f + ".js"), encoding="utf-8").read())
        for g in ("ph_film_compose", "ph_defect_browser", "ph_fx_core"):
            t = t.replace('"./%s.js"' % g, '"./%s.mjs"' % g)
        open(os.path.join(dd, f + ".mjs"), "w", encoding="utf-8").write(t)
    open(os.path.join(dd, "a.mjs"), "w", encoding="utf-8").write("""
import * as C from "./ph_film_compose.mjs";
console.log(JSON.stringify([C.busyNote("x", "round 2 of 5: lines 1.2 -- 26 s"), C.busyNote("x", "starting"), C.fxLine({}), C.fxLine({ picture: { weave_px_of_960: [0.441, 0.489], flicker: 0.0175 } })]));
""")
    r = subprocess.run(["node", os.path.join(dd, "a.mjs")], capture_output=True, text=True)
j = json.loads(r.stdout) if r.returncode == 0 else None
ok("J0 node runs", j is not None, r.stderr[-400:])
if j:
    ok("J1 the pane's lines", j[0].endswith("round 2 of 5: lines 1.2") and "half a minute" in j[1] and j[2] == "" and "0.44 / 0.49 px" in j[3] and "1.8 %" in j[3], j)
mo = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
ok("J2 the pane asks again instead of waiting on one answer", "if (!m.busy) break;" in mo and "setTimeout(res, 4000)" in mo and "busyNote(name, m.say)" in mo)


# ---- M
def mut(name, attr, val, check):
    old = getattr(PL, attr)
    setattr(PL, attr, val)
    try:
        bad = not check()
    except Exception:
        bad = True
    finally:
        setattr(PL, attr, old)
    ok("M  %s is caught" % name, bad)


mut("a mark that has to stand far out", "MARK", 0.5, lambda: stand(run()[0]))
mut("repeated pictures kept", "SAME", -1.0, lambda: run()[1] == N - 2)

print("FAILED: %s" % fails if fails else "PASS")

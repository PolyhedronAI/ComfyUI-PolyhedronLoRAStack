"""v1694: a measured film sets the Film Composer.

A profile (Defect Bank, measure clip -> profile) holds what a clip's damage is in numbers. match() finds the Film
Composer's settings whose film measures the same: it makes the film from a first guess, measures it with the profile's
own measure (ph_film_profile.measure), sets every number by what came out against what the clip has, and does that a few
times. Nothing is taken on trust: the table it returns lists, row by row, what the clip has and what the composed film
measures.

  what is matched     running lines, scratches, light and dark specks a picture -- how many and how strong; how a line
                      comes and goes (the timing recipe nearest to the clip's); the way most scratches run ("main",
                      degrees off the film's run) and how long a scratch is (the Defect Generator's scratch size: the
                      FORM of a mark is the generator's, so that number is handed back for it)
  what cannot be      a film's rows stop at 400 marks in 240 pictures and damage at 3: a clip scratched beyond that is
  reached             matched as far as that goes, and the table says so
  what a profile does not know: hairs and rub marks (left out), the frame window, light leaks, slips (not touched),
                      flicker and gate weave (FX Film's own)

  targets(prof)       the clip's numbers that are matched
  settings(state)     the composer's film settings and damage for a state of the search
  match(prof)         the search -> {"film", "damage", "table", ...}
  matched(name)       the same for a saved profile, kept beside it as film.json (made once)
  POST /pls/film/match {name} -> the settings, or {"busy": true, "say": the round} while the search runs (v1695: the
                      pane asks again every few seconds) | GET -> the names: the user's profiles and the pack's originals
"""
import json
import math
import os
import time

import numpy as np

VERSION = 2
FRAMES, ROUNDS = 48, 5            # pictures of our film measured a round; rounds
STEP = (0.25, 4.0)                # a number moves by at most this in one round
FLOOR_STEP = 8.0                  # fine dust "much" holds so many times the marks of "some" (729 against 91 a picture)
GUESS = {"line": 12.0, "scratch": 200.0, "floor": 1.0, "s_line": 0.6, "s_scratch": 1.0, "s_speck": 1.0, "size": 1.5}
NOT_MEASURED = ("hair", "abrasion")


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    return __import__(name)


def _amp(d):
    return float(math.exp(d["mu"])) if isinstance(d, dict) and "mu" in d else 0.0


def targets(prof):
    """the numbers of a profile that the composer is set to."""
    t, sp = prof["tramlines"], prof["specks"]
    sites = t.get("sites") or {}
    return {"lines": float(t.get("per_frame", 0.0)), "scratches": float(prof["scratches"].get("per_frame", 0.0)),
            "light": float(sp["light"].get("per_frame", 0.0)), "dark": float(sp["dark"].get("per_frame", 0.0)),
            "a_line": float((t.get("amp_frames") or {}).get("median", 0.0)), "a_scratch": _amp(prof["scratches"].get("amp")),
            "a_speck": 0.5 * (_amp(sp["light"].get("amp")) + _amp(sp["dark"].get("amp"))),
            "length": _amp(prof["scratches"].get("length")), "main": main_of(prof["scratches"].get("angle_hist")),
            "on": float((sites.get("on_run") or {}).get("median", 0.0)) if sites.get("count") else 0.0,
            "off": float((sites.get("off_run") or {}).get("median", 0.0)) if sites.get("count") else 0.0}


def main_of(hist):
    """the way most scratches of a clip run, degrees off the film's run (0 along it, 90 across); None: no scratches.
    The profile counts a scratch's angle from across, in 12 steps over the half turn."""
    h = np.asarray(hist if hist is not None else [], np.float64)
    if h.size != 12 or h.sum() <= 0 or h.max() - h.min() < 1e-9:
        return None
    a = np.radians((np.arange(12) + 0.5) * 15.0) * 2.0             # a half turn is a full one for a line
    m = math.degrees(math.atan2(float((h * np.sin(a)).sum()), float((h * np.cos(a)).sum()))) / 2.0
    return round((m + 90.0) % 180.0, 1)


def timing_of(on, off):
    """the timing recipe whose running lines come and go most like the clip's (no line followed: episodes)."""
    RC = _mod("ph_film_recipe")
    if on <= 0 or off <= 0:
        return "episodes"
    return min(RC.TIMINGS, key=lambda k: abs(math.log(on / RC.TIMINGS[k]["on"])) + abs(math.log(off / RC.TIMINGS[k]["off"])))


def settings(state, tm, main=None):
    """a state of the search -> (the composer's film settings, damage). Numbers beyond what a row may hold are carried
    by damage (up to 3), which turns everything up together."""
    RC = _mod("ph_film_recipe")
    lim = RC.LIMITS["often"][1]
    d = float(np.clip(max(state["line"], state["scratch"]) / lim, 1.0, 3.0))
    sd = d ** 0.35
    F = state["floor"] / d                                  # damage multiplies the fine dust too
    if F < 0.25 * 0.6:
        floor, f = "none", 0.0
    elif F <= 2.0:
        floor, f = "some", float(np.clip(F, 0.25, 2.0))
    else:
        floor, f = "much", float(np.clip(F / FLOOR_STEP, 0.25, 2.0))
    dust = float(np.clip(RC.FLOOR_LEVEL * f * f, 0.0, lim)) if f else 0.0
    st = lambda v: round(float(np.clip(v / sd, 0.0, RC.LIMITS["strong"][1])), 3)
    kinds = {"line": {"often": round(min(lim, state["line"] / d), 2), "strong": st(state["s_line"]), "stay": 1.0},
             "scratch": {"often": round(min(lim, state["scratch"] / d), 2), "strong": st(state["s_scratch"])},
             "dust": {"often": round(dust, 2), "strong": st(state["s_speck"])},
             "dirt": {"often": round(dust * 0.5, 2), "strong": st(state["s_speck"])}}
    film = {"time": tm, "floor": floor, "off": list(NOT_MEASURED), "kinds": kinds}
    if main is not None:
        film["main"] = float(main)
    return film, round(d, 3)


def shape_of(state):
    """the Defect Generator's shape for a state: how big a scratch is."""
    lo, hi = _mod("ph_film_recipe").SIZE
    return {"scratch": {"size": round(float(np.clip(state["size"], lo, hi)), 2)}}


def film_frames(film, damage, n, w, h, seed=1694, shape=None):
    """n pictures of the composed film on an even grey ground, as a clip of damage is."""
    RC = _mod("ph_film_recipe")
    f = dict(film, gate="none", leak="none", slip="none")
    bank = RC.bank_of(text=RC.compose(None, RC.gen_spec("normal", seed, shape, True), json.dumps(f), RC.WEAR_DEFAULT, damage))
    x = np.full((h, w, 3), 0.5, np.float32)
    return [np.asarray(RC.frame(x, bank, seed, k, 0, damage), np.float32) for k in range(n)]


def measured(film, damage, src, frames=FRAMES, shape=None):
    """what the composed film measures -> targets() of it."""
    FP = _mod("ph_film_profile")
    w, h = int(src.get("work_width", 960)), int(src.get("work_height", 540))
    out = FP.measure(film_frames(film, damage, frames, w, h, shape=shape), "composed", width=w)
    return targets(out[0] if isinstance(out, tuple) else out)


def match(prof, rounds=ROUNDS, frames=FRAMES, say=None):
    """the search -> {"film", "damage", "shape" (the generator's), "table": [[what, the clip, the composed film], ...],
    "stops": what stands at its stop, "rounds", "frames"}."""
    T = targets(prof)
    tm = timing_of(T["on"], T["off"])
    st = dict(GUESS)
    step = lambda want, got, lo=STEP[0], hi=STEP[1]: hi if got <= 0 < want else (1.0 if want <= 0 and got <= 0 else float(np.clip(want / max(got, 1e-9), lo, hi)))
    best, first = None, None
    for r in range(int(rounds) + 1):
        film, dmg = settings(st, tm, T["main"])
        t0 = time.time()
        M = measured(film, dmg, prof.get("source") or {}, frames, shape_of(st))
        err = float(np.mean([abs(math.log((M[k] + 0.05) / (T[k] + 0.05))) for k in ("lines", "scratches", "light", "dark")]))
        if say:
            say("round %d of %d: lines %.2f (the clip %.2f), scratches %.2f (%.2f), specks %.0f (%.0f) a picture -- %.0f s" % (
                r, rounds, M["lines"], T["lines"], M["scratches"], T["scratches"], M["light"] + M["dark"], T["light"] + T["dark"], time.time() - t0))
        first = err if first is None else first
        if best is None or err < best[0]:
            best = (err, film, dmg, M, shape_of(st), dict(st))
        if r == rounds:
            break
        st["line"] *= step(T["lines"], M["lines"]) ** 0.7      # lines come in stretches: a short film counts them roughly
        if T["length"] > 0 and M["length"] > 0:
            st["size"] = float(np.clip(st["size"] * step(T["length"], M["length"], 0.6, 1.7), *_mod("ph_film_recipe").SIZE))
        st["scratch"] *= step(T["scratches"], M["scratches"])
        st["floor"] *= step(T["light"] + T["dark"], M["light"] + M["dark"])
        for a, b in (("s_line", "a_line"), ("s_scratch", "a_scratch"), ("s_speck", "a_speck")):
            if T[b] > 0 and M[b] > 0:
                st[a] *= step(T[b], M[b], 0.5, 2.0)
    err, film, dmg, M, shape, st = best
    RC = _mod("ph_film_recipe")
    stops = [n for n, on in (("scratches", film["kinds"]["scratch"]["often"] >= RC.LIMITS["often"][1] and dmg >= 3.0 and M["scratches"] < 0.8 * T["scratches"]),
                             ("running lines", film["kinds"]["line"]["often"] >= RC.LIMITS["often"][1] and dmg >= 3.0 and M["lines"] < 0.8 * T["lines"]),
                             ("a scratch's length", st["size"] >= RC.SIZE[1] and M["length"] < 0.8 * T["length"])) if on]
    rows = [["running lines a picture", T["lines"], M["lines"]], ["scratches a picture", T["scratches"], M["scratches"]],
            ["light specks a picture", T["light"], M["light"]], ["dark specks a picture", T["dark"], M["dark"]],
            ["a line's strength", T["a_line"], M["a_line"]], ["a scratch's strength", T["a_scratch"], M["a_scratch"]], ["a speck's strength", T["a_speck"], M["a_speck"]],
            ["a scratch's length (of the width)", T["length"], M["length"]], ["scratches run (degrees off the film's run)", T["main"], M["main"]]]
    return {"version": VERSION, "film": film, "damage": dmg, "shape": shape, "stops": stops,
            "table": [[a, None if b is None else round(b, 4), None if c is None else round(c, 4)] for a, b, c in rows], "error": round(err, 3), "first": round(first, 3),
            "rounds": int(rounds), "frames": int(frames), "timing": tm, "not_measured": list(NOT_MEASURED)}


def describe(m, name=""):
    out = ["Film Composer settings from the measured clip%s (%d rounds of %d pictures; the clip / the composed film):" % (" '%s'" % name if name else "", m["rounds"], m["frames"])]
    num = lambda v: "%10s" % "-" if v is None else "%10.4g" % v
    out += ["  %-42s %s %s" % (a, num(b), num(c)) for a, b, c in m["table"]]
    k = m["film"]["kinds"]
    out.append("  -> damage %.2f, time '%s', fine dust '%s'; lines %g at %g, scratches %g at %g, dust %g at %g" % (
        m["damage"], m["film"]["time"], m["film"]["floor"], k["line"]["often"], k["line"]["strong"], k["scratch"]["often"], k["scratch"]["strong"], k["dust"]["often"], k["dust"]["strong"]))
    out.append("  -> the Defect Generator's scratch size %g%s" % (m["shape"]["scratch"]["size"], "" if m["film"].get("main") is None else "; scratches run %g degrees off the film's run" % m["film"]["main"]))
    if m.get("stops"):
        out.append("  at the stop (the clip has more than a film's rows hold): %s" % ", ".join(m["stops"]))
    out.append("  a profile does not know hairs and rub marks (left out), the window, light leaks, slips, flicker and weave (not touched);")
    out.append("  how many of the specks are light and how many dark is the film's own, not a setting")
    return out


ORIGINALS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "film_originals")   # v1695: measured originals that come with the pack


def _found(d):
    return [n for n in (os.listdir(d) if os.path.isdir(d) else []) if os.path.isfile(os.path.join(d, n, "profile.json"))]


def names():
    """the measured clips: the user's own, then the originals that come with the pack (a name of the user's goes first)."""
    return sorted(set(_found(_mod("ph_userdata").defect_profile_dir())) | set(_found(ORIGINALS)), key=str.lower)


def profile_path(name):
    n = os.path.basename(str(name or ""))
    p = _mod("ph_userdata").defect_profile_path(n)
    q = os.path.join(ORIGINALS, n, "profile.json")
    return p or (q if n and os.path.isfile(q) else None)


def matched(name, say=None, again=False):
    """the settings for a saved profile; kept beside it as film.json, made once (again: made anew)."""
    FP = _mod("ph_film_profile")
    p = profile_path(name)
    if not p:
        raise ValueError("no profile of that name: %s" % name)
    f = os.path.join(os.path.dirname(p), "film.json")
    prof = FP.load_profile(p)
    pic = (prof.get("source") or {}).get("picture")         # v1695: a film with a picture: its weave and flicker, said with the settings
    if not again and os.path.isfile(f):
        try:
            m = json.loads(open(f, encoding="utf-8").read())
            if m.get("version") == VERSION:
                return dict(m, picture=pic) if pic else m
        except Exception:
            pass
    m = match(prof, say=say or (lambda t: print("[PLS] Film match %s: %s" % (name, t), flush=True)))
    m["name"] = os.path.basename(os.path.dirname(p))
    if pic:
        m["picture"] = pic
    try:
        with open(f + ".part", "w", encoding="utf-8") as fh:
            fh.write(json.dumps(m, separators=(",", ":")) + "\n")
        os.replace(f + ".part", f)
    except OSError as e:                                    # a folder that cannot be written: the settings still stand
        print("[PLS] Film match %s: not kept (%s)" % (name, e), flush=True)
    return m


_jobs = {}      # v1695: name -> {"say": the last line, "error": text or None, "done": bool}; one search at a time


def start(name):
    """the settings if they are there; else the search is started (or looked after) -> {"busy": True, "say": ...}.
    A search takes minutes: the pane asks again every few seconds instead of waiting on one answer."""
    import threading
    n = os.path.basename(str(name or ""))
    p = profile_path(n)
    if not p:
        raise ValueError("no profile of that name: %s" % name)
    j = _jobs.get(n)
    if j and j["done"]:
        _jobs.pop(n, None)
        if j["error"]:
            raise ValueError(j["error"])
    elif j:
        return {"busy": True, "say": j["say"]}
    f = os.path.join(os.path.dirname(p), "film.json")
    if os.path.isfile(f):
        return matched(n)
    if any(not x["done"] for x in _jobs.values()):
        return {"busy": True, "say": "another clip is being measured -- this one comes after it", "waiting": True}
    j = _jobs[n] = {"say": "starting", "error": None, "done": False}

    def run():
        def say(t):
            j["say"] = t
            print("[PLS] Film match %s: %s" % (n, t), flush=True)
        try:
            matched(n, say=say)
        except Exception as e:
            j["error"] = "%s" % e
        j["done"] = True
    threading.Thread(target=run, daemon=True).start()
    return {"busy": True, "say": j["say"]}


async def handle_match(request):
    from aiohttp import web
    try:
        if request.method == "GET":
            return web.json_response({"ok": True, "names": names()})
        q = await request.json()
        m = start(str(q.get("name") or ""))
        if m.get("busy"):
            return web.json_response(dict(m, ok=True))
        return web.json_response(dict(m, ok=True, lines=describe(m, m.get("name", ""))))
    except Exception as e:
        return web.json_response({"ok": False, "error": "%s" % e}, status=400)


def register_match_routes():
    """/pls/film/match, bare and under /api, as every pack route."""
    try:
        from server import PromptServer
        app = PromptServer.instance.app
    except Exception as e:
        print("[PLS] film match routes not registered: %s" % e)
        return 0
    n = 0
    for method in ("GET", "POST"):
        for p in ("/pls/film/match", "/api/pls/film/match"):
            try:
                app.router.add_route(method, p, handle_match)
                n += 1
            except Exception as e:
                print("[PLS] film match route %s: %s" % (p, e))
    return n

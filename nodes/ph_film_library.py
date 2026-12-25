# -*- coding: utf-8 -*-
"""Polyhedron Film Defect Library -- all harvested sets read as one library, for the browser in the Defect Bank.

  listing()      every defect of every set, the facts a tile needs (no shapes)
  thumb()        the running thumbnail of one defect, drawn on the way if it is missing
  set_hidden()   takes defects out of the library's view for good, or brings them back; nothing is deleted. Kept in
                 defects/hidden.json by id, and the id comes from the shape -- a new harvest does not bring them back
  resolve()      a selection (the browser's picks, kept in the workflow) -> the defects

  made()         v1684: the marks the generator makes for a recipe made fresh, as tiles (nothing is written)
  keep()         v1684: one of them put into the library, set "from_generator", so that it can be picked like any other

A selection is JSON: [{"set": "film_scans", "id": "hair_0123456789"}, ...]. Other keys of an entry are kept.

v1636: the pack's own set "polyhedron_starter" (made from numbers, ph_film_synth) is copied into the library the first
time it is read, so a fresh install has defects to pick; starter_mix() is the selection a Defect Bank with nothing
picked falls back to.
"""
import json
import os
import re
import sys
import threading

ID = re.compile(r"^(line|scratch|hair|dust|dirt|abrasion)_[0-9a-f]{10}$")
HIDDEN_KIND = "polyhedron.defect_hidden"
MAX_PICKS = 400
STARTER_MIX = {"line": 3, "scratch": 4, "hair": 6, "dust": 14, "dirt": 10, "abrasion": 2}   # = STARTER of ph_defect_browser.js
AUTO_STARTER = True               # copy the pack's starter set into the library on the first read
_installed = []
_facts = {}                       # path -> (mtime, size, facts)
_lock = threading.Lock()


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return __import__(name)


def root():
    return _mod("ph_userdata").defect_library_dir()


def _starter(base):
    """v1636: the first read of the user's own library brings the pack's starter set into it (once per run)."""
    if base is None and AUTO_STARTER and not _installed:
        with _lock:
            if not _installed:
                _installed.append(True)
                try:
                    SY = _mod("ph_film_synth")
                    for n in SY.SHIPPED:                  # v1643: the starter set and the stroke core's set
                        SY.install(root(), name=n)
                except Exception as e:                    # a library that cannot be written still lists what it has
                    print("[PLS] Defect library: the pack's own sets could not be copied (%s)" % e)


def sets(base=None):
    _starter(base)
    base = base or root()
    return sorted(n for n in (os.listdir(base) if os.path.isdir(base) else []) if os.path.isdir(os.path.join(base, n)))


def _set_dir(name, base=None):
    """the folder of a set; only a name that is really there (never a path from outside)."""
    base = base or root()
    return os.path.join(base, name) if name in sets(base) else None


def hidden(base=None):
    try:
        d = json.loads(open(os.path.join(base or root(), "hidden.json"), encoding="utf-8").read())
        return set(i for i in d.get("ids", []) if isinstance(i, str) and ID.match(i)) if d.get("kind") == HIDDEN_KIND else set()
    except Exception:
        return set()


def set_hidden(ids, on=True, base=None):
    base = base or root()
    ids = [i for i in ids if isinstance(i, str) and ID.match(i)]
    with _lock:
        now = hidden(base)
        now = now | set(ids) if on else now - set(ids)
        os.makedirs(base, exist_ok=True)
        p = os.path.join(base, "hidden.json")
        with open(p + ".part", "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"kind": HIDDEN_KIND, "version": 1, "ids": sorted(now)}, indent=1) + "\n")
        os.replace(p + ".part", p)
    return now


def _tile(d, set_name):
    """what a tile shows of a defect."""
    s = d.get("source") or {}
    f = {"id": d["id"], "set": set_name, "type": d["type"], "light": bool(d["light"]),
         "size": round(100.0 * float(d["extent"]), 2), "peak": round(float(d["peak"]), 3), "fit": round(float(d["fit"]), 3),
         "file": str(s.get("file", "")), "stroke": d["shape"]["form"] == "stroke"}
    if "frame" in s:
        f["frame"] = int(s["frame"])
    if d.get("time"):
        f["stay"] = int(d["time"]["frames"])
        f["more"] = bool(d["time"].get("at_least"))
    return f


def facts(path, set_name):
    """what a tile shows of one defect file, kept until the file changes; None for a foreign or broken file."""
    key = None
    try:
        st = os.stat(path)
        key = (st.st_mtime_ns, st.st_size)
        got = _facts.get(path)
        if got and got[0] == key:
            return got[1]
        d = _mod("ph_film_pieces").load_piece(path)
        f = None
        if ID.match(str(d.get("id", ""))) and d["id"] + ".json" == os.path.basename(path):
            f = _tile(d, set_name)
        _facts[path] = (key, f)
        return f
    except Exception:
        if key:
            _facts[path] = (key, None)                        # broken is remembered too, until the file changes
        return None


def listing(base=None):
    _starter(base)
    base = base or root()
    hid, items, names = hidden(base), [], sets(base)
    kinds = list(_mod("ph_film_pieces").TYPES)
    for n in names:
        for f in sorted(os.listdir(os.path.join(base, n))):
            if f.endswith(".json"):
                q = facts(os.path.join(base, n, f), n)
                if q:
                    items.append(dict(q, hidden=q["id"] in hid))
    items.sort(key=lambda q: (kinds.index(q["type"]), q["set"], q["id"]))
    return {"sets": names, "kinds": kinds, "items": items, "folder": base}


def thumb(set_name, pid, base=None):
    """-> the bytes of the running thumbnail, or None if there is no such defect."""
    d = _set_dir(str(set_name), base)
    if d is None or not ID.match(str(pid)) or not os.path.isfile(os.path.join(d, pid + ".json")):
        return None
    T = _mod("ph_film_thumbs")
    p = T.thumb_path(d, pid)
    if not os.path.isfile(p):
        data = T.encode(T.loop(_mod("ph_film_pieces").load_piece(os.path.join(d, pid + ".json"))))
        with _lock:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p + ".part", "wb") as fh:
                fh.write(data)
            os.replace(p + ".part", p)
        return data
    with open(p, "rb") as fh:
        return fh.read()


# v1684: the generator's own marks in the browser
KEPT_SET = "from_generator"
MADE_KEEP = 1200                  # marks remembered for their thumbnails (a few films' worth)
_made, _made_thumbs = {}, {}


def made(text):
    """the marks a recipe made fresh will play, as tiles -> {"items", "level", "seed"}. The same pieces the run takes."""
    RC, SY = _mod("ph_film_recipe"), _mod("ph_film_synth")
    rec = RC.parse(text)
    if not (rec.get("fresh") and rec.get("level")):
        raise ValueError("the recipe has no generator -- press 'made fresh' first")
    ps = SY.fresh(rec["level"], rec.get("seed", 0), None, skip=rec.get("off"), drop={k: v["no"] for k, v in (rec.get("shape") or {}).items() if v.get("no")})
    return {"items": listed(ps), "level": rec["level"], "seed": int(rec.get("seed", 0))}


def listed(ps):
    """v1692: made marks as tiles; they are remembered for their running thumbnails (/uls/defects/thumb?made=1)."""
    SY = _mod("ph_film_synth")
    with _lock:
        for p in ps:
            _made.pop(p["id"], None)
            _made[p["id"]] = p
        while len(_made) > MADE_KEEP:
            old = next(iter(_made))
            _made.pop(old)
            _made_thumbs.pop(old, None)
    return [dict(_tile(p, SY.FRESH_SET), hidden=False) for p in ps]


def made_thumb(pid):
    """the running thumbnail of a mark made() has listed, or None."""
    p = _made.get(str(pid))
    if p is None:
        return None
    if pid not in _made_thumbs:
        T = _mod("ph_film_thumbs")
        _made_thumbs[pid] = T.encode(T.loop(p))
    return _made_thumbs[pid]


def keep(pid, text, base=None):
    """puts one mark of the generator into the library's set KEPT_SET -> its tile, or None if the recipe makes no such
    mark. The id comes from the shape: kept twice it is one file."""
    pid = str(pid)
    if not ID.match(pid):
        return None
    if pid not in _made:
        made(text)                                          # the server was started anew since the tiles were drawn
    p = _made.get(pid)
    if p is None:
        return None
    PC = _mod("ph_film_pieces")
    d = os.path.join(base or root(), KEPT_SET)
    path = os.path.join(d, pid + ".json")
    if not os.path.isfile(path):
        out = PC.clean(p, KEPT_SET)
        if out["id"] != pid:
            raise ValueError("this mark does not keep its id")
        with _lock:
            os.makedirs(d, exist_ok=True)
            with open(path + ".part", "w", encoding="utf-8") as fh:
                fh.write(json.dumps(out, separators=(",", ":")) + "\n")
            os.replace(path + ".part", path)
    q = facts(path, KEPT_SET)
    return dict(q, hidden=pid in hidden(base)) if q else None


def parse_picks(text):
    """the selection as kept in the workflow -> a list of entries, each once. Broken text says so."""
    t = str(text or "").strip()
    if not t:
        return []
    try:
        v = json.loads(t)
    except Exception:
        raise ValueError("Defect Bank (library): the selection (picks) is not readable -- pick the defects again in the browser")
    out, seen = [], set()
    for e in v if isinstance(v, list) else []:
        if isinstance(e, dict) and ID.match(str(e.get("id", ""))):
            k = (str(e.get("set", "")), e["id"])
            if k not in seen:
                seen.add(k)
                out.append(dict(e, set=k[0]))
    return out[:MAX_PICKS]


def resolve(picks, base=None):
    """-> (found [(folder, piece)], missing ids). A defect whose set was renamed or taken away is looked for in the
    other sets: the same id is the same shape."""
    PC = _mod("ph_film_pieces")
    _starter(base)
    base = base or root()
    names, found, missing, got = sets(base), [], [], set()
    for e in picks:
        for n in ([e["set"]] if e["set"] in names else []) + [n for n in names if n != e["set"]]:
            p = os.path.join(base, n, e["id"] + ".json")
            if os.path.isfile(p):
                try:
                    q = PC.load_piece(p)
                except Exception:
                    continue
                if e["id"] not in got:                    # picked from two sets: still one defect
                    got.add(e["id"])
                    found.append((os.path.join(base, n), dict(q, pick={k: v for k, v in e.items() if k not in ("id", "set")})))
                break
        else:
            missing.append(e["id"])
    return found, missing


def starter_mix(seed=0, base=None):
    """v1636: the selection a Defect Bank takes when nothing is picked -- the browser's starter mix (the same counts and
    preferences: lines that stay a while, whole strokes, the best drawn ones with a little chance), drawn from the pack's
    starter set only, the same for the same seed. [] if that set is not in the library."""
    return mix(None, seed, [STARTER], base)


def mix(level, seed=0, sets=None, base=None):
    """v1641: a wear level drawn from the library by the starter mix's rules: per kind round(starter count x the level's
    picks) defects, the best drawn ones with a little chance, the same for the same seed. sets: names to draw from
    (None = every set). level None = the starter mix's counts. [] if nothing fits."""
    import random
    RC = _mod("ph_film_recipe")
    f = float((RC.WEAR.get(str(level)) or {}).get("picks", 1.0)) if level else 1.0
    d = listing(base)
    rnd = random.Random(int(seed))
    want = set(sets) if sets else None
    items = [q for q in d["items"] if (want is None or q["set"] in want) and not q["hidden"]]
    out = []
    for k, n0 in STARTER_MIX.items():
        n = int(round(n0 * f))
        c = [q for q in items if q["type"] == k]
        if k == "line":
            l = [q for q in c if q.get("stay", 0) >= 8]
            c = l if len(l) >= n else c
        if k in ("hair", "scratch"):
            l = [q for q in c if q["stroke"]]
            c = l if len(l) >= n else c
        c = sorted(c, key=lambda q: (-(q["fit"] + 0.3 * q["peak"]), q["id"]))[:n * 3]
        for _ in range(min(n, len(c))):
            q = c.pop(rnd.randrange(len(c)))
            out.append({"set": q["set"], "id": q["id"]})
    return out


STARTER = "polyhedron_starter"     # = ph_film_synth.STARTER

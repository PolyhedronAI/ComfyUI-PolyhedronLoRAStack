#!/usr/bin/env python3
"""
test_v1234_fx_audio -- E5 of the FX family: audio -> tracks, and the preview worker.

  A  features on the synthetic test beat (120 bpm, kick on the beat, hat on the off-beat, a bass line):
     every curve in [0,1]; the frame count is ceil(samples / hop) or the override; the onset peaks sit on
     the hat/kick frames (at least 12 of the 16 beats and off-beats within one frame of a peak); on the
     kick frames bass beats highs, on the hat frames highs beat bass.
  S  smoothing and mapping: smooth 0 is the identity, smooth 0.5 decays a 1 to 0.5 next frame and never
     drops below the input; gain scales before the clip; floor lifts the bottom; only named params land.
  N  the node: 21 widgets in order (pinned in the baseline, not DYNAMIC); a ComfyUI AUDIO dict in, a
     still repeated to the audio's frames, a PH_TRACK with the named params, an item of kind "audio" with
     the five feature curves; a batch with frames 0 keeps its length.
  W  the worker: web/js/ph_fx_worker.js imports ph_fx_core.js and answers a job for each of the four
     kinds with the same pixels the inline render gives (driven in node with a fake `self`); ph_fx.js
     creates it as a module worker from import.meta.url, keeps one job in flight per node, coalesces a
     scrub during a job, and falls back inline when the worker is dead; the pane module: KINDS carries
     FX Audio Tracks, plotTracks of an audio node returns the last run's curves.

MUTATIONS (each must turn the run red):
  M1 -- python swaps the bass and highs bands            -> A (bass vs highs on kick / hat frames)
  M2 -- python smooth_curve forgets the release          -> S
  M3 -- JS worker answers with the source instead of px -> W
"""
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PLS_FX_ROOT") or Path(__file__).resolve().parents[1])
NAME = "test_v1234_fx_audio"
INNER = "--inner" in sys.argv
FAILS = []
NODE = shutil.which("node")


def _need(c, m):
    if not c:
        FAILS.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


pkg = types.ModuleType("plsn1234")
pkg.__path__ = [str(ROOT / "nodes")]
sys.modules["plsn1234"] = pkg
FX = importlib.import_module("plsn1234.ph_fx_core")
FXN = importlib.import_module("plsn1234.ph_fx_nodes")
JS_UI = (ROOT / "web" / "js" / "ph_fx.js").read_text(encoding="utf-8")
JS_WK = (ROOT / "web" / "js" / "ph_fx_worker.js").read_text(encoding="utf-8")
rng = np.random.default_rng(1234)

# ------------------------------------------------------------------ A  features
SR, FPS, BPM = 22050, 24.0, 120.0
beat = FX.make_test_beat(SR, 8.0, BPM)
feats, n = FX.audio_features(beat, SR, FPS)
hop = int(round(SR / FPS))
_need(n == int(math.ceil(len(beat) / float(hop))) and all(0.0 <= float(v.min()) and float(v.max()) <= 1.0 for v in feats.values()),
      "A  %d frames = ceil(samples / hop); every curve in [0,1]" % n)
_need(FX.audio_features(beat, SR, FPS, 50)[1] == 50, "A  the frame override wins")
sec = 60.0 / BPM
kick_f = [int(round(k * sec * FPS)) for k in range(int(8.0 / sec))]
hat_f = [int(round((k + 0.5) * sec * FPS)) for k in range(int(8.0 / sec))]
onset = feats["onset"]
hits = 0
for fr in kick_f + hat_f:
    lo, hi = max(fr - 1, 0), min(fr + 2, n)
    if float(onset[lo:hi].max()) >= 0.3:
        hits += 1
_need(hits >= 24, "A  onset peaks on the kicks and hats (%d of %d within a frame)" % (hits, len(kick_f) + len(hat_f)))
kb = np.mean([feats["bass"][f] for f in kick_f if f < n])
kh = np.mean([feats["highs"][f] for f in kick_f if f < n])
hb = np.mean([feats["bass"][f] for f in hat_f if f < n])
hh = np.mean([feats["highs"][f] for f in hat_f if f < n])
_need(kb > kh and hh > hb, "A  bass beats highs on the kicks (%.2f / %.2f), highs beat bass on the hats (%.2f / %.2f)" % (kb, kh, hb, hh))

# ------------------------------------------------------------------ S  smoothing and mapping
v = np.array([1.0, 0.0, 0.0, 0.6, 0.0])
s0 = FX.smooth_curve(v, 0.0)
s5 = FX.smooth_curve(v, 0.5)
_need(np.array_equal(s0, v) and abs(s5[1] - 0.5) < 1e-12 and abs(s5[2] - 0.25) < 1e-12 and s5[3] == 0.6 and np.all(s5 >= v),
      "S  smooth 0 = identity; 0.5 releases 1 -> 0.5 -> 0.25 and never drops below the input")
tr = FX.audio_tracks({"onset": np.array([0.0, 0.5, 1.0])}, 3, [("glow_amount", "onset", 0.0, 2.0), ("none", "onset", 0, 1), ("bogus", "onset", 0, 1),
                                                                 ("vignette", "nope", 0, 1)], 0.0, 1.5, 0.2)
_need(list(tr["tracks"]) == ["glow_amount"] and tr["frames"] == 3
      and np.allclose(tr["tracks"]["glow_amount"], [0.4, 1.6, 2.0]),
      "S  gain 1.5 then clip, floor 0.2, from -> to; only named params with known features")

# ------------------------------------------------------------------ N  the node
it = FXN.ULSFXAudioTracks.INPUT_TYPES()
want = ["image", "audio", "fps", "frames", "smooth", "gain", "floor"] + [("track%d_" % i) + k for i in (1, 2, 3, 4) for k in ("param", "feature", "from", "to")]
_need(list(it["required"].keys()) == want, "N  FX Audio Tracks: 23 inputs in slot order")
import glob as _glob
base = open(sorted(_glob.glob(str(ROOT / "WIDGET_ORDER_baseline_v*.txt")))[-1], encoding="utf-8").read()
_need("ULSFXAudioTracks\tfps,frames" in base and "DYNAMIC\tULSFXAudioTracks" not in base, "N  pinned in the baseline, not DYNAMIC")
still = rng.random((1, 16, 24, 3)).astype(np.float32)
audio = {"waveform": beat[None, None, :].astype(np.float32), "sample_rate": SR}
adef = {k: v[1]["default"] for k, v in it["required"].items() if k not in ("image", "audio")}
res = FXN.ULSFXAudioTracks().apply(still, audio, **dict(adef, track1_param="glow_amount", track1_feature="onset", track1_to=0.8,
                                                        track2_param="aberration", track2_feature="bass", track2_to=5.0))
imgs, tracks, report = res["result"]
imgs = imgs.numpy() if hasattr(imgs, "numpy") else np.asarray(imgs)
item = res["ui"]["ph_fx"][0]
_need(imgs.shape == (n, 16, 24, 3) and tracks["frames"] == n and sorted(tracks["tracks"]) == ["aberration", "glow_amount"]
      and item["kind"] == "audio" and sorted(item["features"]) == sorted(FX.A_FEATURES) and len(item["features"]["onset"]) == n
      and "glow_amount <- onset" in report,
      "N  a still repeated to the audio's frames, PH_TRACK with the named params, an audio item with the five curves")
res = FXN.ULSFXAudioTracks().apply(np.repeat(still, 5, axis=0), audio, **dict(adef, track1_param="grain"))
o2 = res["result"][0]
o2 = o2.numpy() if hasattr(o2, "numpy") else np.asarray(o2)
_need(o2.shape[0] == 5 and len(res["result"][1]["tracks"]["grain"]) == 5, "N  a batch with frames 0 keeps its length")

# ------------------------------------------------------------------ W  the worker and the pane
_need('import * as C from "./ph_fx_core.js"' in JS_WK and "self.onmessage" in JS_WK and all(k in JS_WK for k in ('"temporal"', '"look"', '"glitch"')),
      "W  the worker imports the one core and knows the four kinds")
_need('new Worker(new URL("./ph_fx_worker.js", import.meta.url), { type: "module" })' in JS_UI
      and "if (node._fxBusy) { node._fxAgain = true; return; }" in JS_UI
      and "if (_workerDead) { recompute(node); return; }" in JS_UI and "function renderInline(" in JS_UI,
      "W  ph_fx.js: module worker from import.meta.url, one job in flight, a scrub coalesced, inline fallback")
if NODE:
    tmpd = Path(tempfile.mkdtemp(prefix="pls1234js_"))
    try:
        shutil.copy(ROOT / "web" / "js" / "ph_fx_core.js", tmpd / "ph_fx_core.js")
        shutil.copy(ROOT / "web" / "js" / "ph_fx_worker.js", tmpd / "ph_fx_worker.js")
        ui = JS_UI.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {}, graph: { _nodes: [] } };")
        ui = ui.replace('import { api } from "../../scripts/api.js";', "const api = null;")
        (tmpd / "ui.mjs").write_text(ui, encoding="utf-8")
        (tmpd / "w.mjs").write_text(r"""
const replies = [];
globalThis.self = { postMessage: (m) => replies.push(m) };
const C = await import("./ph_fx_core.js");
await import("./ph_fx_worker.js");
const H = 12, W = 16, rgb = new Float64Array(H * W * 3);
for (let i = 0; i < rgb.length; i++) rgb[i] = ((i * 37) % 101) / 100;
const jobs = [
    { id: 1, kind: "dither", rgb: Float64Array.from(rgb), H, W, st: Object.assign({}, C.DEFAULTS, { algorithm: "diffusion: floyd-steinberg" }), pal: C.parseHex("000000 FFFFFF"), frame: 0, tile: null, tileK: 0 },
    { id: 2, kind: "temporal", rgb: Float64Array.from(rgb), H, W, st: Object.assign({}, C.T_DEFAULTS, { amount: 0.4, loop_frames: 4 }), frame: 2 },
    { id: 3, kind: "look", rgb: Float64Array.from(rgb), H, W, st: Object.assign({}, C.L_DEFAULTS, { vignette: 0.8, scanlines: 0.5 }), frame: 0 },
    { id: 4, kind: "glitch", rgb: Float64Array.from(rgb), H, W, st: Object.assign({}, C.G_DEFAULTS, { band_amount: 0.9, wave_amount: 0.5 }), frame: 1 },
];
for (const j of jobs) self.onmessage({ data: j });
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const r = { n: replies.length, ids: replies.map((x) => x.id), errors: replies.filter((x) => x.error).length };
r.eq = [
    same(Array.from(replies[0].px), Array.from(C.render(rgb, H, W, jobs[0].st, jobs[0].pal, 0, null, 0))),
    same(Array.from(replies[1].px), Array.from(C.temporalRender(rgb, H, W, jobs[1].st, 2))),
    same(Array.from(replies[2].px), Array.from(C.lookRender(rgb, H, W, jobs[2].st, 0))),
    same(Array.from(replies[3].px), Array.from(C.glitchRender(rgb, H, W, jobs[3].st, 1))),
];
const M = await import("./ui.mjs");
const node = { type: "ULSFXAudioTracks", widgets: M.KINDS.ULSFXAudioTracks.fields.map((f) => ({ name: f, value: 0 })), setDirtyCanvas() {}, size: [300, 200] };
node._fxItem = { kind: "audio", frames: 3, tracks: { glow_amount: [0, 0.5, 1] } };
r.plot = M.plotTracks(node); r.kinds = Object.keys(M.KINDS).includes("ULSFXAudioTracks");
console.log(JSON.stringify(r));
""", encoding="ascii")
        rj = subprocess.run([NODE, "w.mjs"], capture_output=True, text=True, timeout=300, cwd=str(tmpd))
        o = json.loads(rj.stdout.strip().splitlines()[-1]) if rj.returncode == 0 and rj.stdout.strip() else None
        _need(o is not None, "W  the worker and the pane module run in node (%s)" % ((rj.stderr or "")[-300:],))
        if o:
            _need(o["n"] == 4 and o["ids"] == [1, 2, 3, 4] and o["errors"] == 0 and all(o["eq"]),
                  "W  the worker answers every kind with the inline pixels (eq %s)" % o["eq"])
            _need(o["kinds"] is True and o["plot"] == {"frames": 3, "tracks": {"glow_amount": [0, 0.5, 1]}},
                  "W  KINDS carries FX Audio Tracks; plotTracks of an audio node returns the last run's curves")
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
else:
    _need(False, "W  node is needed")

# ------------------------------------------------------------------ mutations
if INNER:
    print("%s %s" % (NAME, "FAILED" if FAILS else "PASSED"))
    sys.exit(1 if FAILS else 0)


def _mutant(label, path, old, new):
    tmp = Path(tempfile.mkdtemp(prefix="pls1234m_"))
    try:
        for sub in ("nodes", "web/js", "tests"):
            (tmp / sub).mkdir(parents=True, exist_ok=True)
        for f in ("nodes/ph_fx_core.py", "nodes/ph_fx_nodes.py", "web/js/ph_fx_core.js", "web/js/ph_fx.js", "web/js/ph_fx_worker.js"):
            shutil.copy(ROOT / f, tmp / f)
        for b in _glob.glob(str(ROOT / "WIDGET_ORDER_baseline_v*.txt")):
            shutil.copy(b, tmp / os.path.basename(b))
        shutil.copy(Path(__file__).resolve(), tmp / "tests" / Path(__file__).name)
        p = tmp / path
        s = p.read_text(encoding="utf-8")
        if s.count(old) != 1:
            _need(False, "M  %s: mutation site not found once in %s" % (label, path))
            return
        p.write_text(s.replace(old, new), encoding="utf-8")
        env = dict(os.environ, PLS_FX_ROOT=str(tmp))
        r = subprocess.run([sys.executable, str(tmp / "tests" / Path(__file__).name), "--inner"],
                           capture_output=True, text=True, timeout=900, env=env)
        _need(r.returncode != 0, "M  %s turns the run red" % label)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_mutant("M1 python swaps bass and highs", "nodes/ph_fx_core.py",
        'A_BANDS = {"bass": (20.0, 150.0), "mids": (150.0, 2000.0), "highs": (2000.0, 20000.0)}',
        'A_BANDS = {"bass": (2000.0, 20000.0), "mids": (150.0, 2000.0), "highs": (20.0, 150.0)}')
_mutant("M2 python smooth_curve forgets the release", "nodes/ph_fx_core.py",
        "        prev = max(float(x), prev * s)", "        prev = float(x)")
_mutant("M3 JS worker answers with the source", "web/js/ph_fx_worker.js",
        "self.postMessage({ id: m.id, px, ms: Math.round(performance.now() - t0) }, [px.buffer]);",
        "px = new Uint8ClampedArray(m.H * m.W * 4); self.postMessage({ id: m.id, px, ms: 0 }, [px.buffer]);")

print("%s %s (%d checks failed)" % (NAME, "FAILED" if FAILS else "PASSED", len(FAILS)))
sys.exit(1 if FAILS else 0)

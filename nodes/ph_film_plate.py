"""v1695: the damage of a film that has a PICTURE.

The Defect Bank's measure (ph_film_profile) wants the damage alone on an even ground -- an overlay clip. An old print,
a trailer, a transfer from tape has a picture under it. This module takes the picture away and leaves a clip of plates:
grey, with the marks on it. That clip is measured as any overlay clip.

  a repeated picture     is dropped (film at 24 a second, shown at 25 or 30)
  the neighbours         of a picture are laid onto it first: the gate's weave (a shift between two pictures) and the
                         flicker (brightness, slowly over the frame) are taken out -- and counted, a profile gets both
  a mark of one picture  is what the picture has outside of what BOTH neighbours have nearby, where the neighbours
                         agree. Where they do not (something moves, a cut), nothing is counted: the calm share
  a running line         is a column lighter or darker than its surroundings over the whole height
  what is measured       the calmest stretch of pictures; marks a picture are stated for the whole frame (counted on
                         the calm share of it)

What it cannot see: a mark under motion, a mark that stays for several pictures and is no line, and whatever the copy's
compression has smoothed away -- the numbers are a lower bound.

  python ph_film_plate.py CLIP NAME [--out DIR] [--pictures N]      -> DIR/NAME/profile.json, report.png, report.txt
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

PICTURES = 2400        # film pictures read at most (100 seconds)
TAKEN = 720            # the calmest stretch that is measured
SAME = 0.6 / 255.0     # mean difference below which a picture repeats the one before
MARK = 0.02            # a mark stands so far outside its neighbours
LINE = 0.012           # a line's column stands so far off its surroundings
CALM = 0.04            # the neighbours agree within this
EDGE = 0.03            # share of the width left out at every side (the window's edge moves)
MIN_CALM = 0.6         # a picture counts when so much of it is calm


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    return __import__(name)


def _cv2():
    try:
        import cv2
        return cv2
    except Exception:
        raise ValueError("Defect Bank (measure film with a picture): this needs opencv (pip install opencv-python)")


class Plates(list):
    """the plates as a clip, one at a time (a list for ph_film_profile.iter_source)."""

    def __init__(self, store, pick):
        super().__init__(pick)
        self.store = store

    def __iter__(self):
        for i in list.__iter__(self):
            yield np.repeat(np.asarray(self.store[i])[:, :, None], 3, axis=2)


def plates(src, folder, max_pictures=PICTURES, width=960, progress=None):
    """the clip -> (store: uint8 plates on disk, n, calm share a picture, shifts (dx, dy), flicker (log ratio))."""
    cv2, FP = _cv2(), _mod("ph_film_profile")
    say = progress or (lambda t: None)
    K, K3 = np.ones((5, 5), np.uint8), np.ones((3, 3), np.uint8)
    shifts, flick, calm, win = [], [], [], {}
    store, k, a, b, prev, seen = None, 0, None, None, None, 0

    def fit(x, y, W, H):
        if win.get("s") != (W, H):                          # windowed: without it a shift is read a third too small
            win["s"], win["w"] = (W, H), cv2.createHanningWindow((W, H), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(x * win["w"], y * win["w"])   # (handing the window to opencv changes the pictures themselves)
        if abs(dx) < 0.0125 * W and abs(dy) < 0.0125 * W:
            x = cv2.warpAffine(x, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            shifts.append((dx * 960.0 / W, dy * 960.0 / W))
        d = cv2.resize(cv2.blur(cv2.resize(y - x, (max(8, W // 8), max(8, H // 8)), interpolation=cv2.INTER_AREA), (9, 9)), (W, H), interpolation=cv2.INTER_LINEAR)
        flick.append(abs(float(np.log(max(float(np.mean(y)), 1e-3) / max(float(np.mean(x)), 1e-3)))))
        return x + d

    for fr, _ in FP.iter_source(src, int(max_pictures * 1.3) + 8):
        c = np.ascontiguousarray(FP._to_work(fr, width)[0], np.float32)
        seen += 1
        if prev is not None and float(np.mean(np.abs(c - prev))) < SAME:
            continue
        prev = c
        H, W = c.shape
        e = max(2, int(round(EDGE * W)))
        if store is None:
            store = np.lib.format.open_memmap(os.path.join(folder, "plates.npy"), mode="w+", dtype=np.uint8, shape=(int(max_pictures), H, W))
        if a is not None and k < max_pictures:
            A, C = fit(a, b, W, H), fit(c, b, W, H)
            lo, hi = cv2.erode(np.minimum(A, C), K3), cv2.dilate(np.maximum(A, C), K3)
            r = np.where(b > hi, b - hi, np.where(b < lo, b - lo, 0.0))
            still = cv2.erode((np.abs(A - C) < CALM).astype(np.uint8), K)
            still[:e] = 0
            still[-e:] = 0
            still[:, :e] = 0
            still[:, -e:] = 0
            r = np.where(np.abs(r) > MARK, r, 0.0) * still
            col = np.median((b - cv2.blur(b, (max(3, int(round(15 * W / 960.0)) | 1), 1)))[e:-e], axis=0)
            col = np.where(np.abs(col) > LINE, col, 0.0)
            col[:e] = 0
            col[-e:] = 0
            store[k] = np.clip((0.5 + r + col[None, :]) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            calm.append(float(still.mean()) / max(1e-6, (1.0 - 2.0 * e / W) * (1.0 - 2.0 * e / H)))
            k += 1
            if k % 240 == 0:
                say("picture %d taken apart (of the clip's first %d frames)" % (k, seen))
        if k >= max_pictures:
            break
        a, b = b, c
    if store is None or k < 8:
        raise ValueError("Defect Bank (measure film with a picture): the clip needs at least 10 different pictures (got %d)" % (k + 2 if store is not None else 0))
    store.flush()
    return store, k, np.asarray(calm, np.float64), np.asarray(shifts, np.float64).reshape(-1, 2), np.asarray(flick, np.float64)


def stretch(calm, taken=TAKEN):
    """the pictures that are measured: the calmest stretch of the calm pictures, in their order."""
    ok = [i for i in range(len(calm)) if calm[i] >= MIN_CALM]
    if len(ok) < 8:                                         # a restless clip: its calmest pictures, however few are calm
        ok = sorted(np.argsort(-np.asarray(calm))[:max(8, min(taken, len(calm)))].tolist())
    if len(ok) <= taken:
        return ok
    s = max(range(0, len(ok) - taken + 1, 12), key=lambda j: float(np.mean([calm[i] for i in ok[j:j + taken]])))
    return ok[s:s + taken]


def restate(prof, share, n, shifts, flick):
    """marks a picture for the whole frame; what the clip showed of weave and flicker."""
    share = float(np.clip(share, 0.05, 1.0))
    prof["scratches"]["per_frame"] = float(prof["scratches"]["per_frame"]) / share
    for k in ("light", "dark"):
        prof["specks"][k]["per_frame"] = float(prof["specks"][k]["per_frame"]) / share
    prof["source"]["picture"] = {
        "calm_share": round(share, 4), "pictures": int(n),
        "weave_px_of_960": [round(float(np.median(np.abs(shifts[:, 0]))), 3), round(float(np.median(np.abs(shifts[:, 1]))), 3)] if len(shifts) else [0.0, 0.0],
        "flicker": round(float(np.median(flick)), 4) if len(flick) else 0.0, "flicker_p90": round(float(np.percentile(flick, 90)), 4) if len(flick) else 0.0}
    return prof


def describe(prof):
    p = (prof.get("source") or {}).get("picture") or {}
    return ("a film with a picture: %d pictures measured, %.0f%% of the frame calm (marks a picture are stated for the whole frame). "
            "Between two pictures the frame moves %.2f px across and %.2f px along (of 960), the light changes by %.1f%% (a tenth of the pictures: over %.1f%%) "
            "-- FX Film's gate weave and flicker. A lower bound: marks under motion and what the copy's compression smoothed are not seen."
            % (p.get("pictures", 0), 100 * p.get("calm_share", 0), p.get("weave_px_of_960", [0, 0])[0], p.get("weave_px_of_960", [0, 0])[1], 100 * p.get("flicker", 0), 100 * p.get("flicker_p90", 0)))


def build_profile(src, name, folder=None, max_pictures=PICTURES, taken=TAKEN, progress=None):
    """as ph_film_profile.build_profile, for a clip with a picture -> (profile, sheet, text)."""
    FP = _mod("ph_film_profile")
    say = progress or (lambda t: None)
    tmp = tempfile.mkdtemp(prefix="ph_plates_")
    try:
        say("taking the picture away (weave and flicker out, motion left aside)")
        store, n, calm, shifts, flick = plates(src, tmp, max_pictures, progress=progress)
        pick = stretch(calm[:n], taken)
        share = float(np.mean(calm[pick]))
        say("%d pictures, %d of them measured, %.0f%% of the frame calm" % (n, len(pick), 100 * share))
        prof, sheet, text = FP.build_profile(Plates(store, pick), name, None, max_frames=len(pick), progress=progress)
        restate(prof, share, len(pick), shifts, flick)
        prof.pop("colour", None)                            # the plates are grey: they say nothing of the film's colour
        text = text + "\n" + describe(prof)
        if folder:
            from PIL import Image
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "profile.json"), "w", encoding="utf-8") as fh:
                fh.write(json.dumps(prof, indent=1) + "\n")
            Image.fromarray((np.asarray(sheet) * 255 + 0.5).astype(np.uint8)).save(os.path.join(folder, "report.png"))
            with open(os.path.join(folder, "report.txt"), "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        del store
        return prof, sheet, text
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="the damage of a film with a picture -> a defect profile")
    ap.add_argument("clip")
    ap.add_argument("name")
    ap.add_argument("--out", default=".")
    ap.add_argument("--pictures", type=int, default=PICTURES)
    ap.add_argument("--taken", type=int, default=TAKEN)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    print(build_profile(a.clip, a.name, os.path.join(a.out, a.name), a.pictures, a.taken, progress=lambda t: print("  " + t, flush=True))[2])

#!/usr/bin/env python3
"""
test_v1468_snapshot_run -- the RUN workflow in the shot (web/js/ph_snapshot.js).

Frank 02.12. with a shot of his R6 run: "ich will den GELAUFENEN Workflow screenshotten" -- the run previews of
Image to Stage, Stage and Stage Render were missing (only their "w x h" line was there).

Measured in the frontend 1.58.5 bundle: ImagePreviewWidget -> renderPreview pushes each preview image into a queue
and paints it in the next microtask (scheduleDeferredImageRender) -- AFTER draw() returned. v1464 copied the tile
straight after draw(). Sandbox run (Load Image -> Preview Image, run, shot): both previews in the picture.

  R1  drawTile is async and waits for the queued microtasks (flushDeferred, twice) between draw() and the copy;
      flushDeferred uses queueMicrotask (no timer: no frame is painted with the tile's view).
  R2  takeSnapshot awaits drawTile.
  R3  the canvas info (show_info) is off while a tile is drawn and given back in the finally.
  R4  a driver: flushDeferred lets a microtask queued before it run first (the frontend's order).
"""
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = "[test_v1468_snapshot_run]"


def main():
    src = open(os.path.join(ROOT, "web", "js", "ph_snapshot.js"), encoding="utf-8").read()
    f = []
    tile = src[src.index("async function drawTile"):src.index("// ------------------------------------------------------------- the shot")]
    if "export const flushDeferred = () => new Promise((r) => queueMicrotask(r));" not in src:
        f.append("R1 flushDeferred not a microtask")
    d, cp = tile.find("c.draw(true, true);"), tile.find("o.drawImage(el, 0, 0);")
    between = tile[d:cp] if 0 <= d < cp else ""
    if between.count("await flushDeferred();") < 2:
        f.append("R1 no wait between draw() and the copy")
    if "setTimeout" in tile:
        f.append("R1 a timer in drawTile")
    if "const cv = await drawTile(" not in src:
        f.append("R2 drawTile not awaited")
    fin = tile[tile.index("} finally {"):]
    if "c.show_info = false;" not in tile or "c.show_info = keep.info;" not in fin:
        f.append("R3 canvas info")
    drv = ("let order = []; queueMicrotask(() => order.push('preview'));\n"
           "const flushDeferred = () => new Promise((r) => queueMicrotask(r));\n"
           "await flushDeferred(); order.push('copy'); console.log(order.join(','));\n")
    t = tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False)
    t.write(drv)
    t.close()
    r = subprocess.run(["node", t.name], capture_output=True, text=True, timeout=30)
    os.unlink(t.name)
    if r.stdout.strip() != "preview,copy":
        f.append("R4 order %r" % r.stdout.strip())
    for x in f:
        print(TAG, "FAIL", x)
    print(TAG, "RED" if f else "GREEN (R1-R4)")
    return 1 if f else 0


def test_v1468_snapshot_run():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())

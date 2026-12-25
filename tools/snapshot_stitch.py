#!/usr/bin/env python3
"""snapshot_stitch.py -- sew the tiles of a Polyhedron Snapshot into one PNG.

A shot taken with output = "tiles only" (or "picture + tiles") leaves
  output/<day>/SNAPSHOT/PH_<hhmmss>_<name>/tiles/r000_c000.png ... + layout.json
  output/<day>/SNAPSHOT/PH_<hhmmss>_<name>/workflow.json
This sews them strip by strip (one row of tiles in memory, never the whole
picture) into <folder>/<folder name>.png with the workflow inside.

usage: python snapshot_stitch.py SNAPSHOT_FOLDER [more folders ...]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nodes"))
import ph_snapshot  # noqa: E402


def stitch_folder(folder):
    folder = os.path.abspath(folder)
    lay = json.load(open(os.path.join(folder, "tiles", "layout.json"), encoding="utf-8"))
    wf = None
    p = os.path.join(folder, "workflow.json")
    if os.path.exists(p):
        wf = json.load(open(p, encoding="utf-8"))
    out = os.path.join(folder, os.path.basename(folder) + ".png")
    ph_snapshot.stitch_tiles(folder, lay["rows"], lay["cols"], lay["tile"], lay["width"], lay["height"], out, wf)
    return out


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    for f in argv:
        print("[snapshot_stitch] %s -> %s" % (f, stitch_folder(f)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

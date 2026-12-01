# -*- coding: ascii -*-
"""Guard v1449 -- Media Loader upload: a file never loses its original on the way in.

(Frank, 01.12.: a photo dragged from the input folder and copied INTO the input folder -> endless spinner, the
photo vanished; log 'uploaded 056.jpg (819200 bytes)' = a round 800 KiB, i.e. the source was truncated while the
browser was still reading it.)

  S  same path: the part streams FROM the very file it is written to -- the file comes out whole and unchanged
  I  identical content: the target is left untouched (same inode, same mtime), no temp file stays behind
  N  new content replaces the target completely
  K  cap: an upload over the cap raises ValueError, the existing target keeps its bytes, no temp file stays
  X  a break mid-stream (client gone): the existing target keeps its bytes, no temp file stays
  H  handlers: no os.remove(out_path) any more, failure cleanup only over names this request created
  J  JS: the button path clears its busy ring in a finally and names a failure; the drop path names server errors
  V  stamps
Script-style: exit 0 = pass.

PUBLIC build (v410): the Media Loader's upload lives in nodes/ph_media_routes.py here (its own copy of the
routes, cap _MAX_UPLOAD_BYTES); the 3D Cockpit is not part of the pack, so only the media handler is checked.
"""
import ast
import re
import asyncio
import os
import sys
import tempfile
import time
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAILS = []


def _need(c, m):
    print(("  ok    " if c else "  FAIL  ") + m)
    if not c:
        FAILS.append(m)


src = (ROOT / "nodes/ph_media_routes.py").read_text(encoding="utf-8")
tree = ast.parse(src)
want = ("_stream_part_to_disk", "_same_content", "_cleanup_names")
fns = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in want]
_need(len(fns) == 3, "H the three helpers are there")
ns = {"os": os, "time": time, "hashlib": hashlib, "_MAX_UPLOAD_BYTES": 256 * 1024 * 1024}
exec(compile(ast.Module(body=fns, type_ignores=[]), "helpers", "exec"), ns)
stream = ns["_stream_part_to_disk"]


class FilePart:
    """A multipart part that reads lazily from a path -- like the browser reading the dropped file."""
    def __init__(self, path, fail_after=None):
        self.path, self.f, self.n, self.fail_after = path, None, 0, fail_after

    async def read_chunk(self, size):
        if self.f is None:
            self.f = open(self.path, "rb")
        if self.fail_after is not None and self.n >= self.fail_after:
            self.f.close()
            raise ConnectionResetError("client gone")
        b = self.f.read(size)
        self.n += len(b)
        if not b:
            self.f.close()
        return b


class BytesPart:
    def __init__(self, data):
        self.data, self.i = data, 0

    async def read_chunk(self, size):
        b = self.data[self.i:self.i + size]
        self.i += len(b)
        return b


def run(c):
    return asyncio.run(c)


def temps(d):
    return [n for n in os.listdir(d) if n.endswith(".tmp")]


data = os.urandom(3 * 1024 * 1024 + 12345)
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "056.jpg")
    with open(p, "wb") as f:
        f.write(data)
    st0 = os.stat(p)
    n = run(stream(FilePart(p), p))
    _need(n == len(data), "S the whole file was read (%d of %d bytes)" % (n, len(data)))
    _need(open(p, "rb").read() == data, "S the file is whole and unchanged after a same-path upload")
    st1 = os.stat(p)
    _need(st1.st_ino == st0.st_ino and st1.st_mtime_ns == st0.st_mtime_ns, "I identical content: target untouched")
    _need(not temps(d), "I no temp file stays behind")

    new = os.urandom(500000)
    run(stream(BytesPart(new), p))
    _need(open(p, "rb").read() == new, "N new content replaces the target completely")
    _need(not temps(d), "N no temp file stays behind")

    ns["_MAX_UPLOAD_BYTES"] = 100000
    try:
        run(stream(BytesPart(os.urandom(300000)), p))
        _need(False, "K cap raises ValueError")
    except ValueError:
        _need(True, "K cap raises ValueError")
    _need(open(p, "rb").read() == new, "K the existing target keeps its bytes after the cap")
    _need(not temps(d), "K no temp file stays behind")
    ns["_MAX_UPLOAD_BYTES"] = 256 * 1024 * 1024

    src_other = os.path.join(d, "other.bin")
    with open(src_other, "wb") as f:
        f.write(os.urandom(2 * 1024 * 1024))
    try:
        run(stream(FilePart(src_other, fail_after=512 * 1024), p))
        _need(False, "X a mid-stream break raises")
    except ConnectionResetError:
        _need(True, "X a mid-stream break raises")
    _need(open(p, "rb").read() == new, "X the existing target keeps its bytes after a mid-stream break")
    _need(not temps(d), "X no temp file stays behind")

for hname, var in (("handle_media_upload", "rp"),):
    fn = [n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == hname]
    body = ast.get_source_segment(src, fn[0]) if fn else ""
    _need("os.remove(out_path)" not in body, "H %s: no os.remove(out_path)" % hname)
    _need("_cleanup_names(%s, saved)" % var not in body and "_cleanup_names(%s, created)" % var in body,
          "H %s: failure cleanup only over created names" % hname)
    _need("existed = os.path.lexists(out_path)" in body and "if not existed:" in body,
          "H %s: a name counts as created only if it did not exist" % hname)

js = (ROOT / "web/js/ph_media_loader.js").read_text(encoding="utf-8")
a = js.index("    async upload(fileList) {")
b = js.index("    async openBrowseModal()", a)
up = js[a:b]
_need('this._busyOn("Uploading' in up and "finally {" in up and "this._busyOff();" in up,
      "J the button path shows and always clears its busy ring")
_need("catch (e) { /* ignore */ }" not in up and "The upload failed" in up, "J the button path names a failure")
_need('"\u26a0 The copy failed \u2014 " + r.error' in js, "J the drop path names a server error")

_need(re.search(r'const PLUGIN_VERSION = "v\d+";', (ROOT / "web/js/uls_compat.js").read_text(encoding="utf-8"))
      is not None, "V plugin stamp present (not pinned: v1425)")
_need('version = "4.' in (ROOT / "pyproject.toml").read_text(encoding="utf-8"), "V pyproject version present")
try:
    (ROOT / "tests/test_v1449_upload_same_file.py").read_bytes().decode("ascii")
    _need(True, "V this guard is ASCII")
except UnicodeDecodeError:
    _need(False, "V this guard is ASCII")

print("FAIL" if FAILS else "PASS", "test_v1449_upload_same_file")
sys.exit(1 if FAILS else 0)

# -*- coding: utf-8 -*-
"""v414: a shipped template carries its widget values ONCE. ComfyUI also writes `widgets_values_named` and restores from it
when Comfy.Workflow.NamedValuesRestore is on; a second copy that a script did not follow then loads other settings."""
import glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def nodes(o):
    yield from o.get("nodes", [])
    for s in (o.get("definitions") or {}).get("subgraphs", []):
        yield from s.get("nodes", [])


def stale(w):
    return [n["id"] for n in nodes(w) if "widgets_values_named" in n]


files = sorted(glob.glob(os.path.join(ROOT, "example_workflows", "*.json")))
bad = {os.path.basename(f): stale(json.load(open(f, encoding="utf-8"))) for f in files}
bad = {k: v for k, v in bad.items() if v}
ok = len(files) >= 14 and not bad and stale({"nodes": [{"id": 1, "widgets_values_named": {}}]}) == [1]
print("templates", len(files), "with a second copy", bad)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

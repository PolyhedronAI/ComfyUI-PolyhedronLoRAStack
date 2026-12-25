#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1571 -- the yardstick measures on the CPU, wherever the picture comes from.

THE WOUND (field run PH_154129, 11.12., v1570 on Frank's RTX 5060 Ti): fit_to_reference measured its GPU test
renders with Sobel kernels made on the CPU -> "Input type (torch.cuda.FloatTensor) and weight type
(torch.FloatTensor) should be the same". The sandbox has no GPU, so every guard ran on the CPU and missed it.

  C1  measure() moves its input to the CPU before anything else (source: .to("cpu" ...) on the first tensor line,
      before the first conv / interpolate)
  C2  every tensor measure() creates itself (the Sobel kernels) is made without a device -> CPU, the same as the input
  C3  a picture on another device object is measured like the same picture on the CPU ('meta' cannot carry
      values, so a CPU tensor wrapped as a view runs the code path; equal results)
  C4  fit_to and the node hand renders straight to measure() (no own .cpu() needed any more) -- the call sites stay

MUTATION (must turn the run red), run 11.12. on v1571:
  X1 the .to("cpu", ...) back to .to(torch.float32)   -> C1

Script-style: exit 0 = pass.
"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "nodes"))
import torch                            # noqa: E402
import ph_film_emulsion as E            # noqa: E402

_fails = []


def _need(cond, msg):
    if not cond:
        _fails.append(msg)
    print(("  ok    " if cond else "  FAIL  ") + msg)


SRC = open(os.path.join(ROOT, "nodes", "ph_film_emulsion.py"), encoding="utf-8").read()
tree = ast.parse(SRC)
fn = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "measure"][0]
body = ast.get_source_segment(SRC, fn)
lines = [l.strip() for l in body.split("\n") if l.strip() and not l.strip().startswith("#")]
first_tensor = next(i for i, l in enumerate(lines) if "torch.as_tensor" in l)
first_op = next(i for i, l in enumerate(lines) if "TF." in l)
_need('.to("cpu"' in lines[first_tensor] and first_tensor < first_op,
      "C1 measure() moves its input to the CPU before the first operation")
made = [l for l in lines if "torch.tensor(" in l]
_need(made and all("device" not in l for l in made), "C2 the kernels measure() makes are CPU tensors (%d)" % len(made))
pic = torch.rand(90, 120, 3)
a = E.measure(pic, width=120)
b = E.measure(pic.clone().requires_grad_(False)[None][0], width=120)
_need(a == b, "C3 the same picture measures the same")
_need(SRC.count("measure(emulsion_frame(") == 1 and "mo = measure(out[0])" in SRC,
      "C4 fit_to and the node call measure() directly")
print("[test_v1571] %s (%d failure(s))" % ("PASS" if not _fails else "FAIL", len(_fails)))
sys.exit(1 if _fails else 0)

# -*- coding: utf-8 -*-
"""新锚点安全性：正常页(35张GT)不得误伤。
当前 glare.py 靠 detect_glare_mask 的 frac<0.003 跳过正常页；
新锚点只改重映射值域，不改检测，理论上安全性一致。此处实证。
"""
import os
import sys
import json
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, ".."))
PROJ = os.path.normpath(os.path.join(BENCH, "..", ".."))
sys.path.insert(0, BENCH)
import glare as G  # noqa: E402
from glare_tune import suppress_v2  # noqa: E402

mf = os.path.join(BENCH, "gt_samples", "gt_samples_manifest.json")
with open(mf, encoding="utf-8") as fh:
    man = json.load(fh)

detected = 0
changed = 0
rows = []
for s in man["samples"]:
    p = os.path.join(PROJ, s["path_rel"].replace("\\", "/"))
    bgr = cv2.imread(p)
    if bgr is None:
        continue
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask, info = G.detect_glare_mask(bgr)
    out = suppress_v2(gray, mask, 5, 95, 120, 245) if info["applied"] else None
    delta = float(np.abs(out.astype(np.float32) - gray.astype(np.float32)).mean()) if out is not None else 0.0
    if info["applied"]:
        detected += 1
    if delta > 0.5:
        changed += 1
    rows.append((s["id"], s["category"], info["applied"], round(delta, 3), info["frac"]))

print("总页=%d 检出高光=%d 实际改动(delta>0.5)=%d" % (len(rows), detected, changed))
print("%-22s %-14s %8s %8s %8s" % ("id", "category", "applied", "delta", "frac"))
for r in rows:
    if r[2] or r[3] > 0.1:
        print("%-22s %-14s %8s %8.3f %8.4f" % r)

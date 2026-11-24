# -*- coding: utf-8 -*-
"""新锚点肉眼 A/B：CLEAN / GLARE / 当前(40,255) / 新(120,245) 四栏。"""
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
from glare_tune import suppress_v2, load_all, evaluate  # noqa: E402

CASES = ["gt_clean_02_g0_v0", "gt_clean_00_g0_v0", "gt_clean_00_g1_v1", "gt_clean_00_g2_v1"]

data = load_all()
D = {d["id"]: d for d in data}
for sid in CASES:
    d = D[sid]
    cur = G.suppress_glare(cv2.cvtColor(d["gl"], cv2.COLOR_GRAY2BGR))[0]
    cur = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
    new = suppress_v2(d["gl"], d["mask"], 5, 95, 120, 245)
    h, w = d["gl"].shape[:2]
    y0, x0 = h // 2 - 100, w // 2 - 100
    crop = lambda im: im[y0:y0 + 200, x0:x0 + 200]
    ims = [crop(d["clean"]), crop(d["gl"]), crop(cur), crop(new)]
    labels = ["CLEAN", "GLARE", "CUR 40/255", "NEW 120/245"]
    row = [cv2.putText(c.copy(), labels[i], (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                       0.48, (0, 0, 255), 1) for i, c in enumerate(ims)]
    strip = np.hstack(row)
    cv2.imwrite(os.path.join(HERE, "glare_tune_%s.png" % sid), strip)
    # 数值
    mae = lambda x: float(np.abs(x.astype(np.float32) - d["clean"].astype(np.float32))[d["core"]].mean())
    print("%-20s  GLARE %.1f  CUR %.1f  NEW %.1f" % (sid, mae(d["gl"]), mae(cur), mae(new)))

# 找唯一劣化样本
r = evaluate(data, 5, 95, 120, 245)
print("NEW overall mae=%.2f rec=%.3f bad=%d" % (r["mae"], r["rec"], r["bad"]))
for d in data:
    before = float(np.abs(d["gl"].astype(np.float32) - d["clean"].astype(np.float32))[d["core"]].mean())
    out = suppress_v2(d["gl"], d["mask"], 5, 95, 120, 245)
    if out is None:
        continue
    after = float(np.abs(out.astype(np.float32) - d["clean"].astype(np.float32))[d["core"]].mean())
    if after > before + 1.0:
        print("BAD CASE:", d["id"], "a=%.1f" % d["alpha"], "%.1f->%.1f" % (before, after))

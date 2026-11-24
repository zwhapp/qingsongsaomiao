# -*- coding: utf-8 -*-
"""二值化贴近端侧：新锚点恢复的120灰墨能否被Sauvola正确二值化。
最终输出是二值图，必须验证而不是只看灰度 MAE。
用 proto_p59_sharp 的 sauvola 复刻，对比 CUR(40/255) vs NEW(120/245)
二值化后 vs clean 二值化的像素一致率 + CER。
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
sys.path.insert(0, os.path.join(BENCH, "real_20261120c"))
from glare_tune import suppress_v2, load_all  # noqa: E402
import glare as G  # noqa: E402
from proto_p59_sharp import sauvola  # noqa: E402
from ocr_util import cer, ocr_texts  # noqa: E402

mf = os.path.join(BENCH, "gt_samples", "gt_samples_manifest.json")
with open(mf, encoding="utf-8") as fh:
    meta = {s["id"]: s for s in json.load(fh)["samples"]}


def bin_ink(gray):
    return sauvola(gray, 0.22)


rows = []
for d in load_all():
    clean = d["clean"]
    cur_bgr, _ = G.suppress_glare(cv2.cvtColor(d["gl"], cv2.COLOR_GRAY2BGR))
    cur = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
    new = suppress_v2(d["gl"], d["mask"], 5, 95, 120, 245)
    if new is None:
        continue
    ref_ink = bin_ink(clean)
    # 二值一致率：输出二值 vs clean二值（在核心区）
    def agree(g):
        return float((bin_ink(g)[d["core"]] == ref_ink[d["core"]]).mean())
    agree_raw, agree_cur, agree_new = agree(d["gl"]), agree(cur), agree(new)
    # 墨召回：clean是墨的像素，输出仍是墨的比例
    rec = lambda g: float(bin_ink(g)[d["ink"]].mean())
    rows.append((d["id"], d["alpha"], agree_raw, agree_cur, agree_new,
                 rec(d["gl"]), rec(cur), rec(new)))

print("%-22s %5s %9s %9s %9s | %8s %8s %8s" %
      ("id", "a", "agrRAW", "agrCUR", "agrNEW", "inkRAW", "inkCUR", "inkNEW"))
for r in sorted(rows, key=lambda x: x[0]):
    print("%-22s %5.1f %9.3f %9.3f %9.3f | %8.3f %8.3f %8.3f" % r)
print("-" * 90)
n = len(rows)
print("均值  agr: RAW=%.3f CUR=%.3f NEW=%.3f | ink召回: RAW=%.3f CUR=%.3f NEW=%.3f" %
      (np.mean([r[2] for r in rows]), np.mean([r[3] for r in rows]),
       np.mean([r[4] for r in rows]), np.mean([r[5] for r in rows]),
       np.mean([r[6] for r in rows]), np.mean([r[7] for r in rows])))

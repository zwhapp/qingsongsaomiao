# -*- coding: utf-8 -*-
"""决定性裁决：二值图 OCR CER（贴近端侧最终输出）。
配对样本 gt_text = clean 渲染真值（无自证）。二值化复刻端侧 Sauvola。
对比锚点 lo∈{40(当前),60,80,100,120} hi∈{245,255}，
三指标：二值一致率 vs clean、墨召回、二值图 CER。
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

mf = os.path.join(BENCH, "glare_pairs", "glare_pairs_manifest.json")
with open(mf, encoding="utf-8") as fh:
    gmann = {s["id"]: s for s in json.load(fh)["samples"]}

bin_ink = lambda g: sauvola(g, 0.22)
to_bgr = lambda m: cv2.cvtColor(np.where(m, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
data = load_all()


def evaluate(lo_val, hi_val):
    agrees, recs, cers = [], [], []
    worse = 0
    for d in data:
        s = gmann[d["id"]]
        out = suppress_v2(d["gl"], d["mask"], 5, 95, lo_val, hi_val)
        if out is None:
            continue  # 跳过的不参与（与当前一致）
        ref_ink = bin_ink(d["clean"])
        oi = bin_ink(out)
        agrees.append(float((oi[d["core"]] == ref_ink[d["core"]]).mean()))
        recs.append(float(oi[d["ink"]].mean()))
        c = cer(s["gt_text"], "".join(ocr_texts(to_bgr(oi))))
        cers.append(c)
    return dict(agr=float(np.mean(agrees)), rec=float(np.mean(recs)),
                cer=float(np.mean(cers)), n=len(cers))


print("%-12s %6s %9s %9s %9s" % ("anchor", "n", "二值一致", "墨召回", "CER↓"))
print("-" * 55)
for lo, hi, name in [(40, 255, "CUR 40/255"), (60, 245, "60/245"),
                     (80, 245, "80/245"), (100, 245, "100/245"),
                     (120, 245, "NEW 120/245"), (120, 255, "120/255")]:
    r = evaluate(lo, hi)
    print("%-12s %6d %9.4f %9.4f %9.4f" % (name, r["n"], r["agr"], r["rec"], r["cer"]))

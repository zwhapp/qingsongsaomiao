# -*- coding: utf-8 -*-
"""新锚点安全底线：35 张正常 GT 页 CER 不得劣化。
对比 RAW / 当前(40,255) / 新(120,245) 三者 CER，逐样本列出劣化。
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
from ocr_util import cer, ocr_texts  # noqa: E402
import glare as G  # noqa: E402
from glare_tune import suppress_v2  # noqa: E402

mf = os.path.join(BENCH, "gt_samples", "gt_samples_manifest.json")
with open(mf, encoding="utf-8") as fh:
    man = json.load(fh)


def do_cer(bgr, ref):
    return cer(ref, "".join(ocr_texts(bgr)))


rows = []
for s in man["samples"]:
    bgr = cv2.imread(os.path.join(PROJ, s["path_rel"].replace("\\", "/")))
    if bgr is None:
        continue
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask, info = G.detect_glare_mask(bgr)
    cur_bgr, _ = G.suppress_glare(bgr)
    cur = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
    new = (suppress_v2(gray, mask, 5, 95, 120, 245) if info["applied"] else None)
    # 跳过时必须用原始彩色 bgr 作对照，不能灰度回环（否则彩色页 OCR 假劣化）
    new_bgr = cv2.cvtColor(new, cv2.COLOR_GRAY2BGR) if new is not None else bgr
    ref = s["gt_text"]
    c0 = do_cer(bgr, ref)
    c1 = do_cer(cur_bgr, ref)
    c2 = do_cer(new_bgr, ref)
    rows.append(dict(id=s["id"], cat=s["category"],
                     raw=round(c0, 3), cur=round(c1, 3), new=round(c2, 3)))

print("%-22s %-14s %7s %7s %7s %8s %8s" %
      ("id", "cat", "RAW", "CUR", "NEW", "dCUR", "dNEW"))
worse_cur = worse_new = 0
for r in rows:
    dc, dn = r["cur"] - r["raw"], r["new"] - r["raw"]
    if dc > 0.02:
        worse_cur += 1
    if dn > 0.02:
        worse_new += 1
    flag = " <<<" if dn > 0.02 else ""
    print("%-22s %-14s %7.3f %7.3f %7.3f %8.3f %8.3f%s" %
          (r["id"], r["cat"], r["raw"], r["cur"], r["new"], dc, dn, flag))
print("-" * 80)
print("CER劣化>0.02: CUR=%d  NEW=%d  (n=%d)" % (worse_cur, worse_new, len(rows)))
print("平均 CER: RAW=%.3f CUR=%.3f NEW=%.3f" %
      (np.mean([r["raw"] for r in rows]), np.mean([r["cur"] for r in rows]),
       np.mean([r["new"] for r in rows])))

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""4组人工真值 CER 基准：原始照片(orig) vs WPS成品(wps)。

口径（与 run_benchmark.py 的 ocr_eval 一致）：
  hyp = "".join(ocr_texts(img))；CER = cer(gt_text_manual, hyp)
  直接对图 OCR，不二值化。

诚实边界：
  - 这是 rapidocr 口径，不是 app 的二值图输出（本目录没有 app 处理链、
    也没有 adb 真机输出）。app 侧 CER 需真机另测。
  - CER 对"信息仍在的高光"无区分度（历史已证），反光场景看 CER 会低估收益。
  - 真值是 AI 读图修正 + 用户确认，非双盲双人转录。
"""
import os
import sys
import json
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, BENCH)
from ocr_util import cer, ocr_texts, ocr_chars, normalize  # noqa: E402

MAN = os.path.join(HERE, "manifest.json")
IMGDIR = os.path.join(HERE, "images")


def main():
    man = json.load(open(MAN, encoding="utf-8"))
    rows = []
    for s in man["samples"]:
        gt = s.get("gt_text_manual", "").strip()
        if not gt:
            continue
        pid = s["id"]
        po = os.path.join(IMGDIR, "%s_orig.jpg" % pid)
        pw = os.path.join(IMGDIR, "%s_wps.jpg" % pid)
        io, iw = cv2.imread(po), cv2.imread(pw)
        if io is None or iw is None:
            print("[skip] %s 读图失败" % pid)
            continue
        ho = "".join(ocr_texts(io))
        hw = "".join(ocr_texts(iw))
        co, cw = cer(gt, ho), cer(gt, hw)
        no, nw = len(normalize(ho)), len(normalize(hw))
        ng = len(normalize(gt))
        rows.append(dict(id=pid, scene=s["scene"], gt_chars=ng,
                         orig_ocr_chars=no, wps_ocr_chars=nw,
                         orig_cer=round(co, 3), wps_cer=round(cw, 3),
                         delta=round(co - cw, 3)))

    print("%-9s %-8s %7s %9s %9s %9s %9s %8s" %
          ("id", "scene", "gt字", "orig字数", "wps字数", "orig_CER", "wps_CER", "Δ"))
    for r in rows:
        print("%-9s %-8s %7d %9d %9d %9.3f %9.3f %+8.3f" %
              (r["id"], r["scene"], r["gt_chars"], r["orig_ocr_chars"],
               r["wps_ocr_chars"], r["orig_cer"], r["wps_cer"], r["delta"]))

    if rows:
        mo = float(np.mean([r["orig_cer"] for r in rows]))
        mw = float(np.mean([r["wps_cer"] for r in rows]))
        print("\n均值: orig_CER=%.3f  wps_CER=%.3f  处理降低=%.3f (%.0f%%)" %
              (mo, mw, mo - mw, 100 * (mo - mw) / mo if mo else 0))
        print("可识字数: orig=%d  wps=%d  真值=%d" %
              (sum(r["orig_ocr_chars"] for r in rows),
               sum(r["wps_ocr_chars"] for r in rows),
               sum(r["gt_chars"] for r in rows)))

    out = os.path.join(HERE, "cer_baseline.json")
    json.dump({"rows": rows, "note": "rapidocr CER, not app output; "
               "gt=AI读图+用户确认非双盲"}, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已存", out)


if __name__ == "__main__":
    main()

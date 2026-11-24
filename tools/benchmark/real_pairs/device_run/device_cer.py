#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真机 app 输出 CER：对导出的 4 张黑白图跑 rapidocr，与人工真值比。

口径与 cer_baseline.py 完全一致：
  hyp = "".join(ocr_texts(img))；CER = cer(gt_text_manual, hyp)

对比列：orig_CER / wps_CER 取自 ../cer_baseline.json（已有基准）。
运行：
  <env with rapidocr>/python.exe device_cer.py --tag 192.168.0.110_37759
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, BENCH)
import cv2  # noqa: E402
from ocr_util import cer, ocr_texts, normalize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="192.168.0.110_37759")
    args = ap.parse_args()

    man = json.load(open(os.path.join(HERE, "..", "manifest.json"), encoding="utf-8"))
    gt_by_id = {s["id"]: (s.get("gt_text_manual") or "").strip()
                for s in man["samples"]}
    base = {r["id"]: r for r in json.load(
        open(os.path.join(HERE, "..", "cer_baseline.json"), encoding="utf-8"))["rows"]}

    exp_dir = os.path.join(HERE, "exports", args.tag)
    exp = json.load(open(os.path.join(exp_dir, "manifest.json"), encoding="utf-8"))

    rows = []
    for p in exp["pages"]:
        pid = p["pair"]
        gt = gt_by_id.get(pid, "")
        img = cv2.imread(os.path.join(exp_dir, p["file"]))
        if img is None or not gt:
            print("[skip]", pid)
            continue
        hyp = "".join(ocr_texts(img))
        b = base.get(pid, {})
        rows.append(dict(
            id=pid, scene=b.get("scene", ""),
            gt_chars=len(normalize(gt)),
            orig_cer=b.get("orig_cer"), wps_cer=b.get("wps_cer"),
            app_ocr_chars=len(normalize(hyp)),
            app_cer=round(cer(gt, hyp), 3)))

    print("%-9s %-8s %7s %10s %10s %10s %10s" %
          ("id", "scene", "gt字", "orig_CER", "wps_CER", "app_CER", "app字数"))
    for r in rows:
        print("%-9s %-8s %7d %10s %10s %10.3f %10d" %
              (r["id"], r["scene"], r["gt_chars"],
               r["orig_cer"], r["wps_cer"], r["app_cer"], r["app_ocr_chars"]))

    if rows:
        valid_o = [r["orig_cer"] for r in rows if r["orig_cer"] is not None]
        valid_w = [r["wps_cer"] for r in rows if r["wps_cer"] is not None]
        mean_a = sum(r["app_cer"] for r in rows) / len(rows)
        mean_o = sum(valid_o) / len(valid_o) if valid_o else 0
        mean_w = sum(valid_w) / len(valid_w) if valid_w else 0
        print("\n均值: orig=%.3f  wps=%.3f  app=%.3f" % (mean_o, mean_w, mean_a))
        print("app 相对 orig 降低: %.3f (%.0f%%)" %
              (mean_o - mean_a, 100 * (mean_o - mean_a) / mean_o if mean_o else 0))

    out = os.path.join(exp_dir, "device_cer.json")
    json.dump(dict(rows=rows,
                   note="rapidocr 口径同 cer_baseline；app 输出=真机黑白/超清4000 JPEG；"
                        "WPS侧CER有循环论证嫌疑，orig侧为独立参照",
                   source_manifest=os.path.join(exp_dir, "manifest.json")),
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n已存", out)


if __name__ == "__main__":
    main()

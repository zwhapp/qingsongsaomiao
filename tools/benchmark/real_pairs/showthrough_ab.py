# -*- coding: utf-8 -*-
"""单面去背字透出（show-through）离线 A/B。

不改 app/管线：直接对已导出的灰度图做预处理，前后各跑一次 OCR，比较 CER。
若 CER 无改善，则"去背字"对 OCR 是伪需求，不写 Kotlin。

原理：正文深且笔画粗、背字浅且细。用深墨膨胀出"正文保护区"，
区外落在 [dark_thr, paper-delta] 的中灰像素视为背字，提亮到局部背景。

用法：
  python showthrough_ab.py --images <gray.jpg> ... --json out.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
from ocr_util import cer, normalize, ocr_texts

MANIFEST = os.path.join(HERE, "manifest.json")


def remove_showthrough(gray, dark_thr=135, protect_k=9, bg_k=41, delta=28):
    g = gray
    dark = (g < dark_thr).astype(np.uint8)
    protect = cv2.dilate(dark, np.ones((protect_k, protect_k), np.uint8)) > 0
    bg = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k)))
    paper = float(np.percentile(g, 92))
    ghost_hi = int(paper - delta)
    diff = bg.astype(np.int16) - g.astype(np.int16)
    ghost = (~protect) & (g >= dark_thr) & (g <= ghost_hi) & (diff > delta)
    out = g.copy()
    out[ghost] = bg[ghost]
    return out, dict(paper=round(paper, 1), ghost_hi=ghost_hi,
                     frac=round(float(ghost.mean()), 4))


def load_gt():
    m = json.load(open(MANIFEST, encoding="utf-8"))
    return {s["id"]: (s.get("gt_text_manual") or "").strip() for s in m["samples"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--pair-ids", nargs="+", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--dark-thr", type=int, default=135)
    ap.add_argument("--protect-k", type=int, default=9)
    ap.add_argument("--bg-k", type=int, default=41)
    ap.add_argument("--delta", type=int, default=28)
    args = ap.parse_args()

    gt = load_gt()
    rows = []
    print("%-10s %-6s %-6s %-7s %-7s %-7s" %
          ("pair", "paper", "gfrac", "CER原", "CER去", "gain"))
    print("-" * 52)
    for i, path in enumerate(args.images):
        pid = args.pair_ids[i] if args.pair_ids else os.path.basename(path).split(".")[0]
        im = cv2.imread(path)
        if im is None:
            print(pid, "读图失败", path)
            continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        out, st = remove_showthrough(g, args.dark_thr, args.protect_k,
                                     args.bg_k, args.delta)
        hyp0 = "".join(ocr_texts(im))
        bgr = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        hyp1 = "".join(ocr_texts(bgr))
        gt_text = gt.get(pid, "")
        c0 = round(cer(gt_text, hyp0), 3) if gt_text else None
        c1 = round(cer(gt_text, hyp1), 3) if gt_text else None
        gain = round(c0 - c1, 3) if (c0 is not None and c1 is not None) else None
        print("%-10s %6.1f %6.4f %7s %7s %+7s" %
              (pid, st["paper"], st["frac"],
               "%.3f" % c0 if c0 is not None else "-",
               "%.3f" % c1 if c1 is not None else "-",
               "%+.3f" % gain if gain is not None else "-"))
        rows.append(dict(pair=pid, image=path, stats=st,
                         cer_orig=c0, cer_clean=c1, gain=gain,
                         chars_orig=len(normalize(hyp0)), chars_clean=len(normalize(hyp1))))
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(args.save_dir, pid + "_clean.jpg"), bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])

    if args.json:
        json.dump(rows, open(args.json, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("JSON ->", args.json)


if __name__ == "__main__":
    main()

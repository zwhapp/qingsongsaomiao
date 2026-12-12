# -*- coding: utf-8 -*-
"""评估 rapidocr 对贴边文本行的漏检：给图四周加白边 pad 后 CER/字数变化。

若所有页 pad 后字数只增不减、CER 只降或持平 → 是量尺缺陷（检测器边缘效应），
应把 pad 固化进 ocr_util 测量口径，而不是改 app 算法。
若某些页 pad 后反而变差 → 谨慎，可能是别的问题。

用法：
  python pad_eval.py --src device|bwdump --pads 0 40 80 120
"""
import argparse
import json
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
from ocr_util import ocr_lines, cer, normalize  # noqa: E402

DEVICE_SERIAL = "adb-R5CW82RW6NY-F0ffG7._adb-tls-connect._tcp"


def build_paths(src):
    m = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))
    gt = {s["id"]: (s.get("gt_text_manual") or "") for s in m["samples"]}
    paths = {}
    for i in range(10, 14):
        pid = "pair%d" % i
        if src == "device":
            p = os.path.join(HERE, "device_run", "exports", DEVICE_SERIAL,
                             "page_%03d.jpg" % (i - 9))
        else:
            p = os.path.join(BENCH, "bw_dump", pid + "_preenh.jpg")
        if os.path.exists(p):
            paths[pid] = (p, gt[pid])
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", choices=["device", "bwdump"], default="device")
    ap.add_argument("--pads", nargs="+", type=int, default=[0, 40, 80, 120])
    args = ap.parse_args()
    paths = build_paths(args.src)
    print("src=%s pages=%s pads=%s" % (args.src, list(paths), args.pads))
    print(f"{'id':8}", "  ".join(f"pad{p:<3}" for p in args.pads))
    for pid, (path, gt) in paths.items():
        img = cv2.imread(path)
        cells = []
        for pad in args.pads:
            x = img if pad == 0 else cv2.copyMakeBorder(
                img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            txt = "".join(t for t, _, _ in ocr_lines(x, min_score=0.5))
            cells.append("c%.3f/%d" % (cer(gt, txt), len(normalize(txt))))
        print(f"{pid:8}", "  ".join(cells))


if __name__ == "__main__":
    main()

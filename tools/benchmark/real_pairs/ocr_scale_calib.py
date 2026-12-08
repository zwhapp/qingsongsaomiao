#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR 量尺校准：rapidocr 默认 det_box_thresh=0.5 在密集正文页严重漏检
（pair10 二值图只检出 10/30+ 行，CER 虚高到 0.71）。

本脚本对比多组检测参数，选一组在「退化页检出更多行」且「正常页不恶化」
的口径，作为后续 A/B 的固定量尺。

只校准量尺，不改任何 app / 算法。
"""
import argparse
import json
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
from ocr_util import cer, normalize

from rapidocr_onnxruntime import RapidOCR

MODEL_DIR = r"C:\Users\zwhco\.workbuddy\binaries\python\envs\default\Lib\site-packages\rapidocr_onnxruntime\models"
DET = os.path.join(MODEL_DIR, "ch_PP-OCRv3_det_infer.onnx")

PRESETS = {
    "default": dict(),
    "loose10": dict(det_box_thresh=0.10, det_thresh=0.10),
    "loose20": dict(det_box_thresh=0.20, det_thresh=0.20,
                    det_unclip_ratio=1.4, det_use_dilation=False),
    "loose30": dict(det_box_thresh=0.30, det_thresh=0.20,
                    det_unclip_ratio=1.4, det_use_dilation=False),
    "loose20max": dict(det_box_thresh=0.20, det_thresh=0.20,
                       det_unclip_ratio=1.4, det_use_dilation=False,
                       det_limit_side_len=1600, det_limit_type="max"),
}


def make_engine(preset):
    kw = dict(PRESETS[preset])
    if kw:
        kw["det_model_path"] = DET
    return RapidOCR(**kw)


def ocr_text(engine, img):
    res, _ = engine(img)
    return "".join(it[1] for it in (res or []) if float(it[2]) >= 0.5), len(res or [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", default=["pair10", "pair11", "pair12", "pair13"])
    ap.add_argument("--src", choices=["bwbw", "preenh"], default="bwbw",
                    help="bwbw=端侧Sauvola二值图; preenh=预处理彩色图")
    ap.add_argument("--json", default=os.path.join(HERE, "_glare_gate_work", "ocr_scale_calib.json"))
    args = ap.parse_args()

    man = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))
    gt = {s["id"]: (s.get("gt_text_manual") or "") for s in man["samples"]}
    bwdir = os.path.join(HERE, "_glare_gate_work", "ksweep")

    imgs = {}
    for pid in args.ids:
        if args.src == "bwbw":
            path = os.path.join(bwdir, f"{pid}_k0.22.png")
        else:
            for n in (pid + "_preenh.jpg", pid + "_preenh.png"):
                p = os.path.join(BENCH, "bw_dump", n)
                if os.path.exists(p) and os.path.getsize(p) > 0:
                    path = p
                    break
            else:
                path = ""
        if not path or not os.path.exists(path):
            print("SKIP", pid, "(no image)")
            continue
        imgs[pid] = cv2.imread(path)

    results = {}
    for preset in PRESETS:
        engine = make_engine(preset)
        print("\n=== %s ===" % preset, flush=True)
        results[preset] = {}
        for pid, img in imgs.items():
            txt, nline = ocr_text(engine, img)
            c = cer(gt[pid], txt)
            results[preset][pid] = {"cer": round(c, 4), "chars": len(normalize(txt)),
                                    "lines": nline}
            print("  %-8s CER=%.4f chars=%3d lines=%2d" %
                  (pid, c, len(normalize(txt)), nline), flush=True)

    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    json.dump(results, open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nsaved ->", args.json)


if __name__ == "__main__":
    main()

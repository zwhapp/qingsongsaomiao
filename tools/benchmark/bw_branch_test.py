# -*- coding: utf-8 -*-
"""验证假设：pair12 被 isSharpCleanPage 误判为 normal，走错二值化分支。

用真机 ORIG 输出(近似 preenh bgr)复刻三条分支，测 CER：
  A 现状 normal: divide去阴影→flatten→gray→lift→binarize(0.22)
  B 强制 SHARP: raw bgr→gray→binarize(0.08)
  C 折中: raw bgr→gray→lift→binarize(0.08)
口径同 device_cer.py: rapidocr + 人工真值。
"""
import os
import sys
import json
import cv2
import numpy as np
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ocr_util import cer, ocr_texts, normalize

spec = importlib.util.spec_from_file_location("br", os.path.join(HERE, "bw_repro.py"))
br = importlib.util.module_from_spec(spec)
spec.loader.exec_module(br)

BASE = os.path.join(HERE, "real_pairs", "device_run", "exports")
man = json.load(open(os.path.join(HERE, "real_pairs", "manifest.json"), encoding="utf-8"))
GT = {s["id"]: (s.get("gt_text_manual") or "").strip() for s in man["samples"]}
PAIRS = [("pair10", "page_001"), ("pair11", "page_002"),
         ("pair12", "page_003"), ("pair13", "page_004")]


def estimate_bg(bgr, edge=1000, kdiv=12, kmax=151, sigdiv=6.0):
    h, w = bgr.shape[:2]
    f = min(1.0, edge / max(h, w))
    small = cv2.resize(bgr, (max(int(w*f),1), max(int(h*f),1)), interpolation=cv2.INTER_AREA) if f < 1 else bgr.copy()
    sl = max(small.shape[:2])
    k = int(np.clip(sl//kdiv, 31, kmax))
    if k % 2 == 0: k += 1
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kern)
    small = cv2.GaussianBlur(small, (0,0), max(k/sigdiv, 3.0))
    out = cv2.resize(small, (w,h), interpolation=cv2.INTER_LINEAR) if f < 1 else small
    return np.maximum(out, 1.0)


def flatten(bgr, edge=600, kdiv=8, kmax=151, sigdiv=8.0, max_gain=1.5):
    f32 = bgr.astype(np.float32)
    field = estimate_bg(f32, edge, kdiv, kmax, sigdiv)
    m = float(field.mean())
    gain = np.clip(m/np.maximum(field,1e-6), 1.0, max_gain).astype(np.float32)
    return np.clip(f32*gain, 0, 255).astype(np.uint8)


def lift_gray(gray, pctl=85.0, target=252.0, max_gain=1.25):
    small = cv2.resize(gray, (160,160), interpolation=cv2.INTER_AREA)
    p = float(np.percentile(small, pctl))
    if p <= 1: return gray
    gain = min(target/p, max_gain)
    if gain > 1: gray = np.clip(gray.astype(np.float32)*gain, 0, 255).astype(np.uint8)
    return gray


def score(gt, img):
    hyp = "".join(ocr_texts(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img))
    return round(cer(gt, hyp), 3), len(normalize(hyp))


def run(branch):
    print("=== 分支 %s ===" % branch)
    for pid, pg in PAIRS:
        orig = cv2.imread(os.path.join(BASE, "192.168.0.110_37759_original", pg + ".jpg"))
        if orig is None:
            print("  %s MISSING" % pid); continue
        gray_raw = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
        if branch == "normal":
            bg = estimate_bg(orig)
            norm = np.clip(orig.astype(np.float32)/bg*255, 0, 255).astype(np.uint8)
            norm = flatten(norm)
            g = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
            g = lift_gray(g)
            b = br.binarize(g, k_weak=0.22)
        elif branch == "sharp":
            b = br.binarize(gray_raw, k_weak=0.08)
        elif branch == "sharp_lift":
            b = br.binarize(lift_gray(gray_raw), k_weak=0.08)
        c, n = score(GT[pid], b)
        print("  %s %-6s CER=%.3f 字=%d ink=%.3f" % (pid, "", c, n, float((b==0).mean())))
    print()


if __name__ == "__main__":
    run("normal")
    run("sharp")
    run("sharp_lift")

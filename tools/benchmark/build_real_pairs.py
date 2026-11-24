# -*- coding: utf-8 -*-
"""整理散落的真实 orig+WPS 配对为标准化真值集 tools/benchmark/real_pairs/。

只复制、不改原始文件。每组记录：
  - 配对置信度(ORB inliers)：判断 wps.jpg 是否真是 orig.jpg 的处理成品
  - 尺寸、sha256、目录来源
  - wps_text：rapidocr 从 WPS 成品提取的文本（参考转录，非人工真值）
  - app_detects：该目录已有的 app OCR 输出文件（自证，仅记录不采信）

真值适用边界见 real_pairs/README.md。
"""
import os
import sys
import json
import shutil
import hashlib
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "real_pairs")
IMGDIR = os.path.join(OUT, "images")

# (来源目录, orig文件, wps文件, 场景备注)
SOURCES = [
    ("real_20261120",   "orig.jpg", "wps.jpg", "书页/正文, 早期清晰度实验"),
    ("real_20261120b",  "orig.jpg", "wps.jpg", "书页, quad适配实验"),
    ("real_20261120c",  "orig.jpg", "wps.jpg", "p58 清晰细宋体"),
    ("real_20261120d",  "orig.jpg", "wps.jpg", "p59 逼近宋体清晰页"),
    ("real_20261120e",  "orig.jpg", "wps.jpg", "p60 图表+正文混排"),
    ("real_20261120f",  "orig.jpg", "wps.jpg", "p61 复杂版面"),
    ("real_20261121",   "orig.jpg", "wps.jpg", "p63 行/边界实验"),
    ("real_20261121g",  "orig.jpg", "wps.jpg", "p64 表格keystone页"),
    ("real_20261121g",  "wps_pair_orig.jpg", "wps_pair_wps.jpg", "user_p2 纯正文弯折页(用户提供配对)"),
]

orb = cv2.ORB_create(nfeatures=1200)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(65536), b""):
            h.update(b)
    return h.hexdigest()


def pair_confidence(o, w):
    """ORB+RANSAC 单应 inliers；>=22强 /\t8~21弱 / <8不匹配。"""
    k1, d1 = orb.detectAndCompute(o, None)
    k2, d2 = orb.detectAndCompute(w, None)
    if d1 is None or d2 is None:
        return dict(good=0, inliers=0, level="no_feature")
    ms = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, n in ms if m.distance < 0.75 * n.distance]
    inl = 0
    if len(good) >= 8:
        p1 = np.float32([k1[m.queryIdx].pt for m in good])
        p2 = np.float32([k2[m.trainIdx].pt for m in good])
        H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 5.0)
        inl = int(mask.sum()) if mask is not None else 0
    level = "strong" if inl >= 22 else ("weak" if inl >= 8 else "unmatched")
    return dict(good=len(good), inliers=inl, level=level)


def ocr_text(bgr):
    try:
        from ocr_util import ocr_texts
        return "".join(ocr_texts(bgr))
    except Exception as e:
        return ""


def main():
    samples = []
    for i, (srcdir, of, wf, note) in enumerate(SOURCES, 1):
        op = os.path.join(HERE, srcdir, of)
        wp = os.path.join(HERE, srcdir, wf)
        o = cv2.imread(op)
        w = cv2.imread(wp)
        if o is None or w is None:
            print("SKIP (missing)", srcdir, of, wf)
            continue
        conf = pair_confidence(o, w)
        pid = "pair%02d" % i
        oname = "%s_orig.jpg" % pid
        wname = "%s_wps.jpg" % pid
        shutil.copy2(op, os.path.join(IMGDIR, oname))
        shutil.copy2(wp, os.path.join(IMGDIR, wname))
        # 该目录已有的 app OCR detect 文件（自证，仅记录）
        det = [f for f in os.listdir(os.path.join(HERE, srcdir)) if f.endswith("_detect.txt")]
        samples.append(dict(
            id=pid, source_dir=srcdir, orig_file=of, wps_file=wf,
            note=note, orig_wh=[o.shape[1], o.shape[0]], wps_wh=[w.shape[1], w.shape[0]],
            pair_confidence=conf,
            orig_sha256=sha256(op), wps_sha256=sha256(wp),
            wps_text_ref=ocr_text(w),          # 参考转录(rapidocr, 非人工)
            wps_text_ref_source="rapidocr_on_wps_output",
            app_detect_files=det,
        ))
        print("%-6s %-16s conf=%-9s inl=%3d  %dx%d -> %dx%d  wps_text=%d字" %
              (pid, srcdir, conf["level"], conf["inliers"],
               o.shape[1], o.shape[0], w.shape[1], w.shape[0],
               len(samples[-1]["wps_text_ref"])))

    man = dict(
        schema=1,
        dataset_id="qss-real-orig-wps-pairs-v1",
        purpose="真实拍摄原图 + WPS 处理成品配对，供数据驱动优化的参考目标与端到端评测",
        n=len(samples),
        truth_boundary=dict(
            usable_as_truth=["二值化/去阴影/笔画清晰度的视觉参考目标",
                             "端到端增强效果的相对对比基准"],
            NOT_usable_as_truth=["几何展平真值(WPS更平约一半来自裁边/取景,历史已证伪)",
                                 "独立OCR文本真值(wps_text_ref由rapidocr提取,非人工转录)",
                                 "quad边界真值(app detect文件为自证)"],
        ),
        note="pair_confidence=strong 才适合逐像素/特征级对齐；weak/unmatched 仅作整体观感参考。"
             "wps_text_ref 是 rapidocr 从 WPS 成品读出的文本，可作'可读文本'参考，非人工真值。",
        samples=samples,
    )
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=2)
    print("\nsaved manifest:", os.path.join(OUT, "manifest.json"), "n=", len(samples))


if __name__ == "__main__":
    main()

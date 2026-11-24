# -*- coding: utf-8 -*-
"""real_pairs 补采工作流共享工具。

被 ingest_pairs.py / transcribe.py / health_check.py 复用，保证哈希、
配对置信度、OCR、场景口径完全一致。只读 manifest 不缓存，避免多进程写冲突。
"""
import os
import sys
import json
import hashlib
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)                       # tools/benchmark
sys.path.insert(0, BENCH)

MANIFEST = os.path.join(HERE, "manifest.json")
IMGDIR = os.path.join(HERE, "images")
INCOMING = os.path.join(HERE, "incoming")
TRANSCRIPTS = os.path.join(HERE, "transcripts")

# 允许的场景标签（补采时必须从中选，用于均衡检查）
SCENES = ["bent", "text", "table", "glare", "complex", "chart", "clean"]
SCENE_ZH = {
    "bent": "书脊弯折", "text": "纯正文", "table": "表格", "glare": "反光",
    "complex": "复杂版面", "chart": "图表", "clean": "清晰印刷", "unknown": "未标注",
}

_orb = cv2.ORB_create(nfeatures=1200)
_sift = cv2.SIFT_create(nfeatures=2000)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(65536), b""):
            h.update(b)
    return h.hexdigest()


def pair_confidence(o, w):
    """ORB+RANSAC 单应 inliers: >=22 强 / 8~21 弱 / <8 不匹配。"""
    k1, d1 = _orb.detectAndCompute(o, None)
    k2, d2 = _orb.detectAndCompute(w, None)
    if d1 is None or d2 is None:
        return dict(good=0, inliers=0, level="no_feature")
    ms = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, n in ms if m.distance < 0.75 * n.distance]
    inl = 0
    if len(good) >= 8:
        p1 = np.float32([k1[m.queryIdx].pt for m in good])
        p2 = np.float32([k2[m.queryIdx].pt for m in good])
        H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 5.0)
        inl = int(mask.sum()) if mask is not None else 0
    level = "strong" if inl >= 22 else ("weak" if inl >= 8 else "unmatched")
    return dict(good=len(good), inliers=inl, level=level)


def sift_confidence(o, w):
    """SIFT+RANSAC：文字/重复纹理页上比 ORB 稳，作配对主判据。"""
    g1 = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY)
    k1, d1 = _sift.detectAndCompute(g1, None)
    k2, d2 = _sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return dict(good=0, inliers=0, level="no_feature")
    ms = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in ms if m.distance < 0.7 * n.distance]
    inl = 0
    if len(good) >= 8:
        p1 = np.float32([k1[m.queryIdx].pt for m in good])
        p2 = np.float32([k2[m.trainIdx].pt for m in good])
        H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 5.0)
        inl = int(mask.sum()) if mask is not None else 0
    level = "strong" if inl >= 22 else ("weak" if inl >= 8 else "unmatched")
    return dict(good=len(good), inliers=inl, level=level)


def text_cover(a, b, seg=10):
    """a 的 10 字片段有多少能在 b 中找到；判同一页的辅助证据。"""
    ta, tb = norm_text(a), norm_text(b)
    if len(ta) < 20 or len(tb) < 20:
        return 0.0
    segs = range(0, len(ta) - seg, seg)
    hits = sum(1 for i in segs if ta[i:i + seg] in tb)
    return round(hits / max(1, len(list(segs))), 3)


def verify_same_page(o, w, otext=None, wtext=None):
    """综合判据。ORB 在文字/重复纹理页会误判 unmatched，以 SIFT 为主、
    文本覆盖为辅（取双向较高值）。返回 dict 含三路证据与最终 level。"""
    orb = pair_confidence(o, w)
    sift = sift_confidence(o, w)
    if otext is None or wtext is None:
        otext, wtext = ocr_text(o), ocr_text(w)
    cover = max(text_cover(otext, wtext), text_cover(wtext, otext))
    # SIFT 主判：>=22 强；8~21 弱。SIFT 失效但文本覆盖>=0.5 也认弱。
    if sift["inliers"] >= 22:
        level = "strong"
    elif sift["inliers"] >= 8:
        level = "weak"
    elif cover >= 0.5:
        level = "weak"
    else:
        level = "unmatched"
    return dict(orb=orb, sift=sift, text_cover=cover, level=level)


def sharpness(bgr):
    """Laplacian 方差，粗标清晰度（只作元数据提示，不作真值）。"""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1)


def ocr_text(bgr):
    """rapidocr 提取文本，仅作人工转录草稿/参考，绝不当真值。"""
    try:
        from ocr_util import ocr_texts
        return "".join(ocr_texts(bgr))
    except Exception:
        return ""


def load_manifest():
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)


def save_manifest(man):
    tmp = MANIFEST + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    os.replace(tmp, MANIFEST)   # 原子替换，防写坏


def next_pair_id(man):
    mx = 0
    for s in man["samples"]:
        try:
            mx = max(mx, int(s["id"].replace("pair", "")))
        except ValueError:
            pass
    return "pair%02d" % (mx + 1)


def draft_path(pid):
    return os.path.join(TRANSCRIPTS, pid + ".draft.txt")


def transcript_path(pid):
    return os.path.join(TRANSCRIPTS, pid + ".txt")


def norm_text(s):
    """一致性校验用的归一化：去所有空白与常见标点差异。"""
    import re
    s = re.sub(r"\s+", "", s or "")
    return s

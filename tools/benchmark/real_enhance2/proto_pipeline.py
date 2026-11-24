# -*- coding: utf-8 -*-
"""原型 v2：四边形裁切 → 书沟封边 → 行基线纠偏/展平 → 暗边裁除 → 二值化。

对标 WPS 的输出观感，用于离线调参与回归。
  python proto_pipeline.py <原图> <输出.png> [--quad <x1,y1,x2,y2,x3,y3,x4,y4>]
"""
import os
import sys

import cv2
import numpy as np

import proto_dewarp as pdw

HERE = os.path.dirname(os.path.abspath(__file__))
WORK_MAX_EDGE = 1200
STROKE_THR, DENSITY_THR = 20.0, 12.0
BG_EST_SCALE, PAPER_RATIO = 0.15, 0.92
MIN_BLOCK_AREA, MIN_REGION_AREA = 0.004, 0.05
MIN_QUAD_AREA, MAX_QUAD_AREA = 0.10, 0.97
OUT_MAX_EDGE = 1600


def order_corners(pts):
    pts = np.array(pts, np.float32).reshape(-1, 2)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def dominant_text_bbox(tm, gap_ratio=0.03):
    """文本种子掩码的主簇 bbox（只取列方向最长连续段，排除相邻页零星文字）。"""
    cols = (tm > 0).sum(0)
    if cols.max() <= 0:
        return None
    idx = np.where(cols > cols.max() * 0.08)[0]
    if len(idx) == 0:
        return None
    gap = max(10, int(tm.shape[1] * gap_ratio))
    runs, s0, prev = [], idx[0], idx[0]
    for v in idx[1:]:
        if v - prev > gap:
            runs.append((s0, prev))
            s0 = v
        prev = v
    runs.append((s0, prev))
    a, b = max(runs, key=lambda r: r[1] - r[0])
    sub = tm[:, a:b + 1]
    rows = (sub > 0).sum(1)
    ridx = np.where(rows > 0)[0]
    if len(ridx) == 0:
        return None
    return float(a), float(b), float(ridx[0]), float(ridx[-1])


def detect_quad(src):
    h0, w0 = src.shape[:2]
    k = WORK_MAX_EDGE / float(max(h0, w0)) if max(h0, w0) > WORK_MAX_EDGE else 1.0
    work = cv2.resize(src, (int(w0 * k), int(h0 * k)), interpolation=cv2.INTER_AREA) if k != 1.0 else src.copy()
    sx, sy = w0 / work.shape[1], h0 / work.shape[0]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    area = float(w * h)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    _, strokes = cv2.threshold(bh, STROKE_THR, 255, cv2.THRESH_BINARY)
    _, blocks = cv2.threshold(cv2.GaussianBlur(strokes, (61, 61), 0), DENSITY_THR, 255, cv2.THRESH_BINARY)
    k31 = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_CLOSE, k31)
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_OPEN, k31)
    n, lab, st, _ = cv2.connectedComponentsWithStats(blocks, 8)
    keep = [i for i in range(1, n) if st[i, 4] >= area * MIN_BLOCK_AREA and st[i, 2] >= 10 and st[i, 3] >= 6]
    if not keep:
        return None, None, None
    tm = np.isin(lab, keep).astype(np.uint8)
    seeds = dominant_text_bbox(tm)
    if seeds is not None:
        seeds = (seeds[0] * sx, seeds[1] * sx, seeds[2] * sy, seeds[3] * sy)
    ew, eh = max(int(w * BG_EST_SCALE), 8), max(int(h * BG_EST_SCALE), 8)
    small = cv2.resize(gray, (ew, eh), interpolation=cv2.INTER_AREA)
    ps = cv2.GaussianBlur(cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))), (0, 0), 3.0)
    paper = cv2.resize(ps, (w, h), interpolation=cv2.INTER_LINEAR)
    pm = (gray.astype(np.float32) >= paper.astype(np.float32) * PAPER_RATIO).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(pm, 8)
    ov = np.bincount(lab2[tm > 0].ravel(), minlength=n2)
    best = max(range(1, n2), key=lambda i: ov[i] if st2[i, 4] >= area * MIN_REGION_AREA else -1)
    if ov[best] == 0:
        return None, None, seeds
    fg = (lab2 == best).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    ar = cv2.contourArea(c) / area
    approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    if len(approx) == 4:
        quad = order_corners(approx.reshape(-1, 2))
    elif 5 <= len(approx) <= 12:
        quad = order_corners(cv2.boxPoints(cv2.minAreaRect(c)))
    else:
        return None, None
    if not (MIN_QUAD_AREA <= ar <= MAX_QUAD_AREA):
        return None, None, seeds
    return work, quad * np.array([sx, sy], np.float32), seeds


def _quad_edges(q):
    """返回 (起点, 终点, 外法线) 四条边，q 顺序 tl,tr,br,bl。"""
    c = q.mean(0)
    out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        n = np.array([d[1], -d[0]], np.float32)
        ln = np.linalg.norm(n)
        if ln < 1e-6:
            continue
        n /= ln
        # 外法线指向远离中心的一侧
        if np.dot((a + b) / 2.0 - c, n) < 0:
            n = -n
        out.append((a, b, n))
    return out


def expand_quad(quad, seeds, margin_ratio=0.02):
    """沿外法线外扩四边形，保证 seeds 文本框（含 margin）完整落在框内。"""
    if seeds is None or quad is None:
        return quad
    q = quad.astype(np.float32).copy()
    x0, x1, y0, y1 = seeds
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    w = max(float(q[:, 0].max() - q[:, 0].min()), 1.0)
    h = max(float(q[:, 1].max() - q[:, 1].min()), 1.0)
    margin = min(w, h) * margin_ratio
    for it in range(3):
        moved = False
        for i in (0, 1, 2, 3):
            a, b, n = _quad_edges(q)[i]
            dist = ((corners - a) @ n)   # >0 = 在边外
            need = dist.max() + margin
            if need > 0.5:
                q[i] = q[i] + n * need
                q[(i + 1) % 4] = q[(i + 1) % 4] + n * need
                moved = True
        if not moved:
            break
    return q


def warp(src, quad, max_edge=OUT_MAX_EDGE):
    tl, tr, br, bl = quad
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    k = min(1.0, max_edge / float(max(w, h)))
    W, H = max(int(round(w * k)), 1), max(int(round(h * k)), 1)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32),
                                    np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
    return cv2.warpPerspective(src, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def col_paper_profile(gray):
    h = gray.shape[0]
    band = gray[int(h * 0.12):int(h * 0.88)]
    return np.percentile(band, 90, axis=0).astype(np.float32)


def text_col_range(gray):
    """正文列范围：只统计文字行带内的墨量，按"最长连续段"取正文主体，
    避开零星书脊字/边框列。"""
    ink = pdw.ink_mask(gray)
    bands = pdw.row_bands(ink)
    if len(bands) < 3:
        return None
    mask = np.zeros_like(ink)
    for y0, y1 in bands:
        mask[y0:y1] = ink[y0:y1]
    cols = (mask > 0).sum(0)
    if cols.max() <= 0:
        return None
    idx = np.where(cols > cols.max() * 0.12)[0]
    if len(idx) == 0:
        return None
    gap = max(8, int(gray.shape[1] * 0.015))
    runs, s0, prev = [], idx[0], idx[0]
    for v in idx[1:]:
        if v - prev > gap:
            runs.append((s0, prev))
            s0 = v
        prev = v
    runs.append((s0, prev))
    a, b = max(runs, key=lambda r: r[1] - r[0])
    return int(a), int(b)


def find_seam(gray, side="right", min_gain=2.5):
    """在纸张亮度剖面上找"下陷后抬升"的台阶，返回 x 或 None。"""
    p = cv2.GaussianBlur(col_paper_profile(gray).reshape(1, -1), (0, 0), 2.0).ravel()
    w = len(p)
    best = (-1.0, None)
    if side == "right":
        rng = range(int(w * 0.60), int(w * 0.97))
    else:
        rng = range(int(w * 0.40), int(w * 0.03), -1)
    for x in rng:
        dip = float(p[max(0, x - 2):x + 3].min())
        if side == "right":
            seg = p[min(w, x + 5):min(w, x + 12)]
        else:
            seg = p[max(0, x - 12):max(0, x - 5)]
        if seg.size == 0:
            continue
        outer = float(seg.max())
        gain = outer - dip
        if gain > best[0]:
            best = (gain, x)
    if best[1] is None or best[0] < min_gain:
        return None
    return best[1]


def trim_dark(gray, thr=150, max_ratio=0.18):
    """裁掉四周连续的暗边（纸外桌面/黑边）。"""
    h, w = gray.shape
    top = 0
    while top < h * max_ratio and np.percentile(gray[top], 60) < thr:
        top += 1
    bot = h - 1
    while bot > h * (1 - max_ratio) and np.percentile(gray[bot], 60) < thr:
        bot -= 1
    left = 0
    while left < w * max_ratio and np.percentile(gray[:, left], 60) < thr:
        left += 1
    right = w - 1
    while right > w * (1 - max_ratio) and np.percentile(gray[:, right], 60) < thr:
        right -= 1
    if bot - top < h * 0.5 or right - left < w * 0.5:
        return gray
    return gray[top:bot + 1, left:right + 1]


def enhance(gray):
    bg = cv2.GaussianBlur(gray, (0, 0), max(9, min(gray.shape) * 0.03))
    norm = cv2.divide(gray, bg, scale=255)
    return cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 41, 10)


def run(path, out_path, quad_override=None):
    src = cv2.imread(path)
    quad = quad_override
    seeds = None
    if quad is None:
        _, quad, seeds = detect_quad(src)
        quad = expand_quad(quad, seeds) if quad is not None else None
    print("quad =", None if quad is None else np.round(quad, 1).tolist())
    img = warp(src, quad) if quad is not None else src.copy()
    print("warp ->", img.shape[1], "x", img.shape[0])
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    tr = text_col_range(gray)
    print("文本列", tr)
    for side in ("right", "left"):
        x = find_seam(gray, side)
        if x is None:
            continue
        if tr:
            ok = (x > tr[1] + gray.shape[1] * 0.005) if side == "right" else (x < tr[0] - gray.shape[1] * 0.005)
            if not ok:
                print("  %s seam x=%d 会切字，跳过" % (side, x))
                continue
        print("  %s seam x=%d (宽 %d)" % (side, x, gray.shape[1]))
        if side == "right":
            img = img[:, :x]
        else:
            img = img[:, x:]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flat = pdw.dewarp(gray, nstrips=18, passes=2)
    flat = trim_dark(flat)
    bw = enhance(flat)
    cv2.imwrite(out_path, bw)
    print("out", bw.shape[1], "x", bw.shape[0], "->", out_path)


def main():
    path, out = sys.argv[1], sys.argv[2]
    run(path, out)


if __name__ == "__main__":
    main()

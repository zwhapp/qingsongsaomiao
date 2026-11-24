# -*- coding: utf-8 -*-
"""离线复刻 TextSeedDetector.detectQuad，检查 orig36 的四边形落点。

与 Kotlin 版逐步同参：blackhat 15x15 / thr20 → blur61 / thr12 → close+open 31
→ 纸面 0.15 尺度 dilate9 + blur σ3 → ratio 0.92 → 最大重叠亮区 → close11
→ approxPolyDP 0.02·peri。
输出：quad 四点在原图上的坐标、按 quad 裁切后的图（用于和 app 输出对比）。
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK_MAX_EDGE = 1200
STROKE_THR = 20.0
DENSITY_THR = 12.0
BG_EST_SCALE = 0.15
PAPER_RATIO = 0.92
MIN_BLOCK_AREA = 0.004
MIN_REGION_AREA = 0.05
MIN_QUAD_AREA = 0.10
MAX_QUAD_AREA = 0.97


def order_corners(pts):
    pts = np.array(pts, np.float32).reshape(-1, 2)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], np.float32)


def detect(src):
    h0, w0 = src.shape[:2]
    longest = max(h0, w0)
    k = WORK_MAX_EDGE / float(longest) if longest > WORK_MAX_EDGE else 1.0
    work = cv2.resize(src, (max(int(w0 * k), 1), max(int(h0 * k), 1)), interpolation=cv2.INTER_AREA) if k != 1.0 else src
    sx, sy = w0 / float(work.shape[1]), h0 / float(work.shape[0])
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    area = float(w * h)

    k15 = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k15)
    _, strokes = cv2.threshold(bh, STROKE_THR, 255, cv2.THRESH_BINARY)
    density = cv2.GaussianBlur(strokes, (61, 61), 0)
    _, blocks = cv2.threshold(density, DENSITY_THR, 255, cv2.THRESH_BINARY)
    k31 = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_CLOSE, k31)
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_OPEN, k31)

    n, lab, st, _ = cv2.connectedComponentsWithStats(blocks, 8)
    keep = [i for i in range(1, n) if st[i, 4] >= area * MIN_BLOCK_AREA and st[i, 2] >= 10 and st[i, 3] >= 6]
    print("文字块数 =", len(keep))
    if not keep:
        return None
    text_mask = np.isin(lab, keep).astype(np.uint8)

    ew, eh = max(int(w * BG_EST_SCALE), 8), max(int(h * BG_EST_SCALE), 8)
    small = cv2.resize(gray, (ew, eh), interpolation=cv2.INTER_AREA)
    paper_small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    paper_small = cv2.GaussianBlur(paper_small, (0, 0), 3.0)
    paper = cv2.resize(paper_small, (w, h), interpolation=cv2.INTER_LINEAR)
    pm = (gray.astype(np.float32) >= paper.astype(np.float32) * PAPER_RATIO).astype(np.uint8)

    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(pm, 8)
    overlap = np.bincount(lab2[text_mask > 0].ravel(), minlength=n2)
    best, best_ov = -1, 0
    for i in range(1, n2):
        if st2[i, 4] < area * MIN_REGION_AREA:
            continue
        if overlap[i] > best_ov:
            best_ov, best = overlap[i], i
    if best < 0:
        print("无合格纸面亮区")
        return None
    fg = (lab2 == best).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    ar = cv2.contourArea(c) / area
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    print("轮廓面积占比 %.1f%%  顶点数 %d" % (ar * 100, len(approx)))
    if len(approx) == 4:
        quad = order_corners(approx.reshape(-1, 2))
    elif 5 <= len(approx) <= 12:
        box = cv2.boxPoints(cv2.minAreaRect(c))
        quad = order_corners(box)
    else:
        print("无法拟合四边形")
        return None
    quad_orig = quad * np.array([sx, sy], np.float32)
    return work, quad, quad_orig, fg


def main():
    p = os.path.join(HERE, "orig36.jpg")
    src = cv2.imread(p)
    r = detect(src)
    if r is None:
        return
    work, quad, quad_orig, fg = r
    print("quad(工作图) =", quad.round(1).tolist())
    print("quad(原图)   =", quad_orig.round(1).tolist())
    vis = work.copy()
    cv2.polylines(vis, [quad.astype(np.int32)], True, (0, 0, 255), 3)
    for i, pt in enumerate(quad):
        cv2.circle(vis, tuple(pt.astype(int)), 8, (0, 255, 0), -1)
    cv2.imwrite(os.path.join(HERE, "_quad36.png"), vis)
    cv2.imwrite(os.path.join(HERE, "_quad36_fg.png"), fg)
    # 按 quad 做透视裁切（与 warpToRect 同口径，输出长边 1600）
    W, H = 1600, int(1600 * (np.linalg.norm(quad[3] - quad[0]) / max(np.linalg.norm(quad[1] - quad[0]), 1)))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    warped = cv2.warpPerspective(work, M, (W, H))
    cv2.imwrite(os.path.join(HERE, "_warp36.png"), warped)
    print("裁切输出 %dx%d -> _warp36.png" % (W, H))


if __name__ == "__main__":
    main()

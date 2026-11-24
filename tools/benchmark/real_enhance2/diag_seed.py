# -*- coding: utf-8 -*-
"""逐阶段复刻 TextSeedDetector.detectQuad，定位它在 orig36/orig46 上的失败点。

输出每一步的中间量：文本块数量、纸面亮连通域数量/面积占比/与文本重叠、
选中区域的 bbox、轮廓顶点数、拟合四边形、外扩后的四边形。
"""
import os
import sys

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
    """与 DocumentGeometry.orderCorners 同义：tl, tr, br, bl。"""
    pts = np.array(pts, dtype=np.float64).reshape(-1, 2)
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmax(d)]
    bl = pts[np.argmin(d)]
    return np.array([tl, tr, br, bl], dtype=np.float64)


def quad_area(q):
    x, y = q[:, 0], q[:, 1]
    s = 0.0
    for i in range(4):
        j = (i + 1) % 4
        s += x[i] * y[j] - x[j] * y[i]
    return abs(s) / 2.0


def expand_quad(q, rect, margin_ratio):
    """沿四边外法线外扩，直到把 rect（含 margin）包住；只扩不缩（≤3 轮）。"""
    x, y, w, h = rect
    corners = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)
    cx, cy = q[:, 0].mean(), q[:, 1].mean()
    span = min(max(q[1, 0] - q[0, 0], q[2, 0] - q[3, 0]), max(q[3, 1] - q[0, 1], q[2, 1] - q[1, 1]))
    margin = span * margin_ratio
    moved = q.copy()
    for _ in range(3):
        any_move = False
        for e in range(4):
            a, b = moved[e], moved[(e + 1) % 4]
            nx, ny = b[1] - a[1], -(b[0] - a[0])
            ln = float(np.hypot(nx, ny))
            if ln < 1e-6:
                continue
            nx, ny = nx / ln, ny / ln
            mid = (a + b) / 2.0
            if (mid[0] - cx) * nx + (mid[1] - cy) * ny < 0:
                nx, ny = -nx, -ny
            d = (corners[:, 0] - a[0]) * nx + (corners[:, 1] - a[1]) * ny
            need = float(d.max()) + margin
            if need > 0.5:
                moved[e] = a + np.array([nx, ny]) * need
                moved[(e + 1) % 4] = b + np.array([nx, ny]) * need
                any_move = True
        if not any_move:
            break
    return moved


def dominant_text_rect(stats, labels, area):
    if not labels:
        return None
    max_area = max(stats[i][4] for i in labels)
    if max_area <= 0:
        return None
    keep_thr = max(max_area * 0.25, area * MIN_BLOCK_AREA * 0.5)
    xs0 = ys0 = 10 ** 9
    xs1 = ys1 = -1
    for i in labels:
        s = stats[i]
        if s[4] < keep_thr:
            continue
        xs0 = min(xs0, s[0]); ys0 = min(ys0, s[1])
        xs1 = max(xs1, s[0] + s[2]); ys1 = max(ys1, s[1] + s[3])
    if xs1 <= xs0 or ys1 <= ys0:
        return None
    return (int(xs0), int(ys0), int(xs1 - xs0), int(ys1 - ys0))


def run(path, tag):
    src = cv2.imread(path)
    h0, w0 = src.shape[:2]
    k = WORK_MAX_EDGE / float(max(h0, w0)) if max(h0, w0) > WORK_MAX_EDGE else 1.0
    work = cv2.resize(src, (int(w0 * k), int(h0 * k)), interpolation=cv2.INTER_AREA) if k != 1.0 else src
    sx, sy = w0 / work.shape[1], h0 / work.shape[0]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    area = float(w * h)
    print(f"\n===== {tag}  src={w0}x{h0} work={w}x{h} =====")

    # ---- 阶段 1：文本种子 ----
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    _, strokes = cv2.threshold(bh, STROKE_THR, 255, cv2.THRESH_BINARY)
    density = cv2.GaussianBlur(strokes, (61, 61), 0)
    _, blocks = cv2.threshold(density, DENSITY_THR, 255, cv2.THRESH_BINARY)
    kb = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_CLOSE, kb)
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_OPEN, kb)
    nb, lab_b, st_b, _ = cv2.connectedComponentsWithStats(blocks, 8)
    block_labels = [i for i in range(1, nb)
                    if st_b[i][4] >= area * MIN_BLOCK_AREA and st_b[i][2] >= 10 and st_b[i][3] >= 6]
    print(f"[1] 文本块 total={nb-1} kept={len(block_labels)}")
    print(f"    笔画像素={np.count_nonzero(strokes)} 密度>0 比例={np.count_nonzero(density)/area*100:.2f}%")
    for i in block_labels[:8]:
        s = st_b[i]
        print(f"    blk#{i} bbox=({s[0]},{s[1]},{s[2]}x{s[3]}) A%={s[4]/area*100:.2f}")
    if not block_labels:
        print("[!] 文本块为空 → 直接 return null")
        return

    text_mask = np.zeros((h, w), np.uint8)
    for i in block_labels:
        text_mask[lab_b == i] = 255
    seed = dominant_text_rect(st_b, block_labels, area)
    print(f"    dominantTextRect={seed}")

    # ---- 阶段 2：纸面生长 ----
    est_w, est_h = max(int(w * BG_EST_SCALE), 8), max(int(h * BG_EST_SCALE), 8)
    small = cv2.resize(gray, (est_w, est_h), interpolation=cv2.INTER_AREA)
    paper_small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    paper_small = cv2.GaussianBlur(paper_small, (0, 0), 3.0)
    paper = cv2.resize(paper_small, (w, h), interpolation=cv2.INTER_LINEAR)
    pm = (gray.astype(np.float32) >= paper.astype(np.float32) * PAPER_RATIO).astype(np.uint8)
    print(f"[2] paperMask 占比={np.count_nonzero(pm)/area*100:.1f}%")

    nr, lab_r, st_r, _ = cv2.connectedComponentsWithStats(pm, 8)
    overlap = np.zeros(nr, np.int64)
    labels_flat = lab_r.reshape(-1)
    mask_flat = text_mask.reshape(-1)
    sel = mask_flat.astype(bool)
    np.add.at(overlap, labels_flat[sel], 1)
    cands = [(i, st_r[i][4] / area * 100, int(overlap[i])) for i in range(1, nr)
             if st_r[i][4] >= area * MIN_REGION_AREA]
    cands.sort(key=lambda t: -t[2])
    print(f"    亮连通域 total={nr-1} 合格(>=5%)={len(cands)}")
    for i, a, ov in cands[:8]:
        s = st_r[i]
        print(f"    reg#{i} A%={a:.1f} overlap={ov} bbox=({s[0]},{s[1]},{s[2]}x{s[3]})")
    if not cands:
        print("[!] 无合格亮连通域 → return null")
        return
    best = cands[0][0]

    fg = (lab_r == best).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        print("[!] 无轮廓 → return null")
        return
    bestC = max(cnts, key=cv2.contourArea)
    ar = cv2.contourArea(bestC) / area
    x, y, bw, bh2 = cv2.boundingRect(bestC)
    print(f"[3] 选中区域 A%={ar*100:.1f} bbox=({x},{y},{bw}x{bh2})")
    if ar < MIN_QUAD_AREA or ar > MAX_QUAD_AREA:
        print(f"[!] 面积占比 {ar*100:.1f}% 超出 10%~97% → return null")
        return

    peri = cv2.arcLength(bestC, True)
    approx = cv2.approxPolyDP(bestC, 0.02 * peri, True)
    pts = approx.reshape(-1, 2)
    print(f"    轮廓顶点数={len(pts)}")
    if len(pts) == 4:
        q = order_corners(pts)
    elif 5 <= len(pts) <= 12:
        q = order_corners(cv2.boxPoints(cv2.minAreaRect(bestC)))
    else:
        print("[!] 顶点数不合法 → return null")
        return
    print(f"    quad(work)=", np.round(q, 1).tolist())
    if seed is not None:
        exp = expand_quad(q, seed, 0.02)
        print(f"    expanded=", np.round(exp, 1).tolist(),
              f"area%={quad_area(exp)/area*100:.1f}")
        use = q if quad_area(exp) > area * 0.985 else exp
        if quad_area(exp) > area * 0.985:
            print("    [!] 外扩后面积 >98.5% → 回退原框")
    else:
        use = q
    full = np.column_stack([use[:, 0] * sx, use[:, 1] * sy])
    print(f"[OK] quad(src)=", np.round(full, 1).tolist())


if __name__ == "__main__":
    targets = sys.argv[1:] or ["orig36.jpg", "orig46.jpg"]
    for t in targets:
        p = t if os.path.isabs(t) else os.path.join(HERE, t)
        if not os.path.exists(p):
            print("missing", p)
            continue
        run(p, os.path.basename(t))

# -*- coding: utf-8 -*-
"""原型 v3：修正 seed 统计串用 + 近似四边形优先 4 点 + 书沟裁边（只挪左右边）。

对齐基准（diag_crop_quad.py 由 WPS 输出反解）：
  orig36 → TL(115,273) TR(1483,115) BR(1420,2342) BL(99,2144)
  orig46 → TL( 68,175) TR(1744,-18) BR(1607,2619) BL(61,2314)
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
SEAM_MIN_GAIN = 3.0
TEXT_MARGIN_RATIO = 0.05


def order_corners(pts):
    pts = np.array(pts, dtype=np.float64).reshape(-1, 2)
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    return np.array([pts[np.argmin(s)], pts[np.argmax(d)],
                     pts[np.argmax(s)], pts[np.argmin(d)]], dtype=np.float64)


def quad_area(q):
    x, y = q[:, 0], q[:, 1]
    s = 0.0
    for i in range(4):
        j = (i + 1) % 4
        s += x[i] * y[j] - x[j] * y[i]
    return abs(s) / 2.0


def paper_column_profile(gray):
    h, w = gray.shape
    y0, y1 = int(h * 0.12), int(h * 0.88)
    step = max(1, (y1 - y0) // 48)
    ys = np.arange(y0, y1, step)
    return np.percentile(gray[ys].astype(np.float32), 90, axis=0)


def find_seam_from(profile, start, side, min_gain=SEAM_MIN_GAIN):
    """从 start 起向 side 方向找「下陷后抬升」的最大落差列。"""
    w = len(profile)
    rad = 6
    k = np.exp(-(np.arange(-rad, rad + 1) ** 2) / 8.0)
    pad = np.pad(profile.astype(np.float64), rad, mode="edge")
    p = np.convolve(pad, k / k.sum(), mode="same")[rad:rad + w]
    best, best_gain = -1, min_gain
    if side > 0:
        for x in range(max(int(start), 10), min(w - 13, w - 1)):
            dip = p[max(0, x - 2):x + 3].min()
            outer = p[x + 5:x + 12]
            if outer.size == 0:
                continue
            gain = float(outer.max() - dip)
            if gain > best_gain:
                best_gain, best = gain, x
    else:
        for x in range(min(int(start), w - 11), 12, -1):
            dip = p[x - 2:x + 3].min()
            outer = p[x - 11:x - 4]
            if outer.size == 0:
                continue
            gain = float(outer.max() - dip)
            if gain > best_gain:
                best_gain, best = gain, x
    return best


def text_col_range(gray):
    """正文列范围：墨迹列投影 → 横向 max 滤波（补字间空隙）→ 阈值取最长连续段。"""
    h, w = gray.shape
    k = 0.05 * min(h, w)
    kb = int(k) // 2 * 2 + 1
    bs = int(0.04 * min(h, w)) // 2 * 2 + 1
    bg = cv2.medianBlur(gray, kb)
    norm = cv2.divide(gray, bg, scale=255)
    bw = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, bs, 10)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    keep = np.zeros(n, np.uint8)
    for i in range(1, n):
        x, y, cw, ch, a = st[i]
        if ch > 0.08 * h and ch > 6 * max(cw, 1):
            continue
        if cw > 0.5 * w and ch < 4:
            continue
        if a < max(8, 0.00002 * h * w):
            continue
        keep[i] = 1
    ink = keep[lab] * 255
    y0, y1 = int(h * 0.18), int(h * 0.82)
    col = (ink[y0:y1] > 0).sum(axis=0).astype(np.float32)
    rad = max(int(0.02 * w), 2)
    kk = np.ones(2 * rad + 1, np.float32)
    colsm = cv2.dilate(col.reshape(1, -1), kk.reshape(1, -1)).ravel()
    thr = max(colsm.max() * 0.25, 2)
    on = colsm >= thr
    best, s0 = (0, w - 1), None
    for x in range(w):
        if on[x] and s0 is None:
            s0 = x
        elif not on[x] and s0 is not None:
            if x - s0 > best[1] - best[0]:
                best = (s0, x - 1)
            s0 = None
    if s0 is not None and w - s0 > best[1] - best[0]:
        best = (s0, w - 1)
    return best, ink


def run(path, verbose=True):
    src = cv2.imread(path)
    h0, w0 = src.shape[:2]
    k = WORK_MAX_EDGE / float(max(h0, w0)) if max(h0, w0) > WORK_MAX_EDGE else 1.0
    work = cv2.resize(src, (int(w0 * k), int(h0 * k)), interpolation=cv2.INTER_AREA) if k != 1.0 else src
    sx, sy = w0 / work.shape[1], h0 / work.shape[0]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    area = float(w * h)
    print(f"\n===== {os.path.basename(path)} src={w0}x{h0} work={w}x{h} =====")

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
    bl = [i for i in range(1, nb) if st_b[i][4] >= area * MIN_BLOCK_AREA
          and st_b[i][2] >= 10 and st_b[i][3] >= 6]
    # ★ 关键：block 统计必须**立刻快照**，后面纸面连通域统计会覆盖同一个数组
    block_rows = [tuple(int(v) for v in st_b[i]) for i in bl]
    text_mask = np.zeros((h, w), np.uint8)
    for i in bl:
        text_mask[lab_b == i] = 255

    # ---- 阶段 2：纸面生长 ----
    est_w, est_h = max(int(w * BG_EST_SCALE), 8), max(int(h * BG_EST_SCALE), 8)
    small = cv2.resize(gray, (est_w, est_h), interpolation=cv2.INTER_AREA)
    ps = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    ps = cv2.GaussianBlur(ps, (0, 0), 3.0)
    paper = cv2.resize(ps, (w, h), interpolation=cv2.INTER_LINEAR)
    pm = (gray.astype(np.float32) >= paper.astype(np.float32) * PAPER_RATIO).astype(np.uint8)
    nr, lab_r, st_r, _ = cv2.connectedComponentsWithStats(pm, 8)
    overlap = np.zeros(nr, np.int64)
    np.add.at(overlap, lab_r.reshape(-1)[text_mask.reshape(-1).astype(bool)], 1)
    cands = [i for i in range(1, nr) if st_r[i][4] >= area * MIN_REGION_AREA]
    if not cands:
        print("[!] 无合格亮连通域"); return
    best = max(cands, key=lambda i: overlap[i])
    print(f"[2] 纸面 CC#{best} A%={st_r[best][4]/area*100:.1f} bbox={tuple(int(v) for v in st_r[best][:4])}")

    fg = (lab_r == best).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        print("[!] 无轮廓"); return
    bestC = max(cnts, key=cv2.contourArea)
    ar = cv2.contourArea(bestC) / area
    print(f"[3] 轮廓 A%={ar*100:.1f} bbox={cv2.boundingRect(bestC)}")
    if ar < MIN_QUAD_AREA or ar > MAX_QUAD_AREA:
        print("[!] 面积不合格"); return

    # ---- 轮廓 → 四边形：优先抠出正好 4 点，别一上来就用外接矩形 ----
    c2f = bestC.reshape(-1, 1, 2).astype(np.float32)
    peri = cv2.arcLength(c2f, True)
    quad, used_eps, npts = None, None, 0
    for eps in (0.02, 0.03, 0.045, 0.06):
        ap = cv2.approxPolyDP(c2f, eps * peri, True)
        p = ap.reshape(-1, 2)
        npts = len(p)
        if npts == 4:
            quad, used_eps = order_corners(p), eps
            break
    if quad is None:
        print("[!] 无 4 点近似，退回外接矩形")
        quad = order_corners(cv2.boxPoints(cv2.minAreaRect(c2f)))
    print(f"[4] 顶点数(首次)={npts} 采用 eps={used_eps} quad={np.round(quad,0).astype(int).tolist()}")

    # ---- 文本完整性外扩（用快照的 block 统计） ----
    if block_rows:
        maxa = max(r[4] for r in block_rows)
        keep_thr = max(maxa * 0.25, area * MIN_BLOCK_AREA * 0.5)
        kept = [r for r in block_rows if r[4] >= keep_thr]
        sx0 = min(r[0] for r in kept); sy0 = min(r[1] for r in kept)
        sx1 = max(r[0] + r[2] for r in kept); sy1 = max(r[1] + r[3] for r in kept)
        seed = (sx0, sy0, sx1 - sx0, sy1 - sy0)
        print(f"    seed={seed}")
        corners = np.array([[sx0, sy0], [sx1, sy0], [sx1, sy1], [sx0, sy1]], np.float64)
        cx, cy = quad[:, 0].mean(), quad[:, 1].mean()
        span = min(max(quad[1, 0] - quad[0, 0], quad[2, 0] - quad[3, 0]),
                   max(quad[3, 1] - quad[0, 1], quad[2, 1] - quad[1, 1]))
        margin = span * 0.02
        moved = quad.copy()
        for _ in range(3):
            anym = False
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
                    anym = True
            if not anym:
                break
        if quad_area(moved) <= area * 0.985:
            quad = moved
        print(f"[5] 外扩后={np.round(quad,0).astype(int).tolist()} "
              f"A%={quad_area(quad)/area*100:.1f}")
    quad = np.clip(quad, [0, 0], [w - 1, h - 1])

    # ---- 右边收口：不切字、不吞相邻页 ----
    prof = paper_column_profile(gray)
    pr = st_r[best]
    paper_l, paper_r = int(pr[0]), int(pr[0] + pr[2])
    rseam = find_seam_from(prof, 0.60 * w, +1)
    # 正文本右界：沿用 dominantTextRect（只统计够大的块）
    if block_rows:
        maxa = max(r[4] for r in block_rows)
        keep_thr = max(maxa * 0.25, area * MIN_BLOCK_AREA * 0.5)
        kept = [r for r in block_rows if r[4] >= keep_thr]
        text_r = max(r[0] + r[2] for r in kept)
    else:
        text_r = paper_r
    right = float(paper_r)
    if paper_r >= 0.97 * w and rseam > 0:
        right = min(right, max(float(rseam), text_r + 0.06 * w))
    right = max(right, text_r + 0.03 * w)
    print(f"[6] 正文右界={text_r} 纸面 L/R={paper_l}/{paper_r} 台阶={rseam}"
          f" → 右边={right:.0f} (src {right*sx:.0f})")
    if right < min(quad[1, 0], quad[2, 0]) - 1:
        quad[1, 0] = right
        quad[2, 0] = right

    qs = np.column_stack([quad[:, 0] * sx, quad[:, 1] * sy])
    print(f"[7] 最终 quad(src)={np.round(qs,0).astype(int).tolist()}")

    # 可视化
    vis = work.copy()
    cv2.polylines(vis, [np.round(quad).astype(np.int32)], True, (0, 0, 255), 3)
    if rseam > 0:
        cv2.line(vis, (rseam, 0), (rseam, h), (0, 165, 255), 2)
    cv2.imwrite(os.path.join(HERE, "_q3_" + os.path.basename(path).replace(".jpg", ".png")), vis)

    wq = int(max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3])))
    hq = int(max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1])))
    M = cv2.getPerspectiveTransform(quad.astype(np.float32),
                                    np.array([[0, 0], [wq, 0], [wq, hq], [0, hq]], np.float32))
    warp = cv2.warpPerspective(gray, M, (wq, hq), flags=cv2.INTER_CUBIC)
    cv2.imwrite(os.path.join(HERE, "_q3warp_" + os.path.basename(path).replace(".jpg", ".png")), warp)
    print(f"    warp {wq}x{hq}  → _q3warp_{os.path.basename(path).replace('.jpg','.png')}")


if __name__ == "__main__":
    for p in (sys.argv[1:] or ["orig36.jpg", "orig46.jpg"]):
        run(p if os.path.isabs(p) else os.path.join(HERE, p))

# -*- coding: utf-8 -*-
"""原型 v2：在轮廓拟合**之前**按书沟台阶把纸面连通域切开，保证只框一页。

与旧流程的差别：旧流程让纸面 CC 一路长到画幅边缘（p36 右界 1597/1600、
p46 右界冲到 1600），warp 后整页被横向压扁、右缘留下书脊黑带；
再靠 warp 之后的 trimSeamBand 裁剪只是补救。这里提前切，warp 直接正确。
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
SEAM_MIN_GAIN = 2.5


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
    sub = gray[ys][:, :].astype(np.float32)
    return np.percentile(sub, 90, axis=0)


def find_seam(profile, side, min_gain=SEAM_MIN_GAIN):
    w = len(profile)
    if w < 60:
        return -1
    rad = 6
    k = np.exp(-(np.arange(-rad, rad + 1) ** 2) / 8.0)
    pad = np.pad(profile.astype(np.float64), rad, mode="edge")
    p = np.convolve(pad, k / k.sum(), mode="same")[rad:rad + w]
    best, best_gain = -1, min_gain
    if side > 0:
        rng = range(int(w * 0.60), int(w * 0.97))
        for x in rng:
            dip = p[max(0, x - 2):min(w, x + 3)].min()
            outer = p[min(w, x + 5):min(w, x + 12)]
            if outer.size == 0:
                continue
            gain = float(outer.max() - dip)
            if gain > best_gain:
                best_gain, best = gain, x
    else:
        rng = range(int(w * 0.40), int(w * 0.03), -1)
        for x in rng:
            dip = p[max(0, x - 2):min(w, x + 3)].min()
            outer = p[max(0, x - 11):max(0, x - 4)]
            if outer.size == 0:
                continue
            gain = float(outer.max() - dip)
            if gain > best_gain:
                best_gain, best = gain, x
    return best


def text_col_range(ink, bands=None):
    """按行带统计墨迹列投影 → 最长连续列段。"""
    h, w = ink.shape
    if bands is None:
        y0, y1 = int(h * 0.2), int(h * 0.8)
        col = (ink[y0:y1] > 0).sum(axis=0).astype(np.float32)
    else:
        col = np.zeros(w, np.float32)
        for b in bands:
            col += (ink[b[0]:b[1]] > 0).sum(axis=0).astype(np.float32)
    thr = max(col.max() * 0.03, 2)
    on = col >= thr
    best, s = (0, -1), None
    for x in range(w):
        if on[x] and s is None:
            s = x
        elif not on[x] and s is not None:
            if x - s > best[1] - best[0]:
                best = (s, x - 1)
            s = None
    if s is not None and w - s > best[1] - best[0]:
        best = (s, w - 1)
    return best


def run(path):
    src = cv2.imread(path)
    h0, w0 = src.shape[:2]
    k = WORK_MAX_EDGE / float(max(h0, w0)) if max(h0, w0) > WORK_MAX_EDGE else 1.0
    work = cv2.resize(src, (int(w0 * k), int(h0 * k)), interpolation=cv2.INTER_AREA) if k != 1.0 else src
    sx, sy = w0 / work.shape[1], h0 / work.shape[0]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    area = float(w * h)
    print(f"\n===== {os.path.basename(path)} src={w0}x{h0} work={w}x{h} =====")

    # 文本种子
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
    text_mask = np.zeros((h, w), np.uint8)
    for i in bl:
        text_mask[lab_b == i] = 255
    maxa = max(st_b[i][4] for i in bl)
    keep = max(maxa * 0.25, area * MIN_BLOCK_AREA * 0.5)
    xs0 = min(st_b[i][0] for i in bl if st_b[i][4] >= keep)
    ys0 = min(st_b[i][1] for i in bl if st_b[i][4] >= keep)
    xs1 = max(st_b[i][0] + st_b[i][2] for i in bl if st_b[i][4] >= keep)
    ys1 = max(st_b[i][1] + st_b[i][3] for i in bl if st_b[i][4] >= keep)
    seed = (xs0, ys0, xs1 - xs0, ys1 - ys0)
    print(f"[1] 文本块={len(bl)} seed={seed}")

    # 纸面生长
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
    print(f"[2] 选中 CC#{best} A%={st_r[best][4]/area*100:.1f} "
          f"bbox={tuple(st_r[best][:4])}")

    fg = (lab_r == best).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))

    # ---- 新增：按书沟台阶切掉相邻页 ----
    prof = paper_column_profile(gray)
    rseam = find_seam(prof, +1)
    lseam = find_seam(prof, -1)
    print(f"[3] 书沟左右 = {lseam} / {rseam}  (src: "
          f"{'%.0f' % (lseam*sx) if lseam > 0 else '-'} / "
          f"{'%.0f' % (rseam*sx) if rseam > 0 else '-'})")
    cut_l = cut_r = None
    if rseam > 0 and rseam > seed[0] + seed[2] + 0.01 * w:
        cut_r = rseam
    if lseam > 0 and lseam < seed[0] - 0.01 * w:
        cut_l = lseam
    if cut_l is not None:
        fg[:, :cut_l] = 0
    if cut_r is not None:
        fg[:, cut_r:] = 0
    print(f"    裁切左={cut_l} 右={cut_r}")

    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        print("[!] 无轮廓"); return
    bestC = max(cnts, key=cv2.contourArea)
    ar = cv2.contourArea(bestC) / area
    print(f"[4] 轮廓 A%={ar*100:.1f} bbox={cv2.boundingRect(bestC)}")
    if ar < MIN_QUAD_AREA or ar > MAX_QUAD_AREA:
        print("[!] 面积不合格"); return
    peri = cv2.arcLength(bestC, True)
    approx = cv2.approxPolyDP(bestC, 0.02 * peri, True)
    pts = approx.reshape(-1, 2)
    if len(pts) == 4:
        q = order_corners(pts)
    elif 5 <= len(pts) <= 12:
        q = order_corners(cv2.boxPoints(cv2.minAreaRect(bestC)))
    else:
        print(f"[!] 顶点数 {len(pts)} 不合法"); return
    # 保住文本：只扩不缩
    q2 = q.copy()
    corners = np.array([[seed[0], seed[1]], [seed[0] + seed[2], seed[1]],
                        [seed[0] + seed[2], seed[1] + seed[3]],
                        [seed[0], seed[1] + seed[3]]], dtype=np.float64)
    cx, cy = q2[:, 0].mean(), q2[:, 1].mean()
    span = min(max(q2[1, 0] - q2[0, 0], q2[2, 0] - q2[3, 0]),
               max(q2[3, 1] - q2[0, 1], q2[2, 1] - q2[1, 1]))
    margin = span * 0.02
    moved = q2.copy()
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
    if quad_area(moved) > area * 0.985:
        moved = q2
    qs = np.column_stack([moved[:, 0] * sx, moved[:, 1] * sy])
    print(f"[5] quad(src) = {np.round(qs, 0).astype(int).tolist()}")
    print(f"    宽/高比 = {quad_area(np.column_stack([moved[:,0],moved[:,1]])):.0f}px² work")

    # 可视化
    vis = work.copy()
    cv2.polylines(vis, [np.round(q).astype(np.int32)], True, (0, 200, 0), 3)
    cv2.polylines(vis, [np.round(moved).astype(np.int32)], True, (0, 0, 255), 2)
    cv2.rectangle(vis, (seed[0], seed[1]), (seed[0]+seed[2], seed[1]+seed[3]), (255, 0, 0), 2)
    for c, col in ((lseam, (0, 165, 255)), (rseam, (0, 165, 255))):
        if c > 0:
            cv2.line(vis, (c, 0), (c, h), col, 2)
    out = os.path.join(HERE, "_q2_" + os.path.basename(path).replace(".jpg", ".png"))
    cv2.imwrite(out, vis)
    print("    可视化:", out)

    # 按 quad 透视裁切，输出图（不做增强），供人工比对
    wq = int(max(np.linalg.norm(moved[1] - moved[0]), np.linalg.norm(moved[2] - moved[3])))
    hq = int(max(np.linalg.norm(moved[3] - moved[0]), np.linalg.norm(moved[2] - moved[1])))
    M = cv2.getPerspectiveTransform(moved.astype(np.float32),
                                    np.array([[0, 0], [wq, 0], [wq, hq], [0, hq]], np.float32))
    warp = cv2.warpPerspective(gray, M, (wq, hq), flags=cv2.INTER_CUBIC)
    cv2.imwrite(os.path.join(HERE, "_q2warp_" + os.path.basename(path).replace(".jpg", ".png")), warp)
    print(f"    warp 尺寸 {wq}x{hq}")


if __name__ == "__main__":
    for p in (sys.argv[1:] or ["orig36.jpg", "orig46.jpg"]):
        run(p if os.path.isabs(p) else os.path.join(HERE, p))

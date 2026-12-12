# -*- coding: utf-8 -*-
"""逐行斜率剖面（单字连通域口径）：测每行文字基线的 dy/dx，看畸变是全页梯度还是局部。

口径（项目铁律）：二值图 → 4/8 连通域 → 单字筛选（宽高比 0.35~3.2、高 6~46px）
→ 按 y 聚类成行 → 每行字中心最小二乘拟合斜率。禁止形态学闭运算连行/全局单应。

用法：python row_slope_profile.py --img <二值图> [--step 100]
"""
import argparse
import cv2
import numpy as np


def measure(img, min_h=6, max_h=46, min_ar=0.35, max_ar=3.2):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bw = cv2.threshold(g, 128, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bw, 8)
    chars = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h < min_h or h > max_h:
            continue
        ar = w / h
        if ar < min_ar or ar > max_ar:
            continue
        chars.append((cent[i][0], cent[i][1], y, h))
    if not chars:
        return []
    # 按中心 y 排序，按 y 邻近聚类成行（行的字高中位数作为容差）
    chars.sort(key=lambda c: c[1])
    rows = []
    cur = [chars[0]]
    for c in chars[1:]:
        cy = np.median([z[1] for z in cur])
        ch = np.median([z[3] for z in cur])
        tol = max(ch * 0.7, 6)
        if abs(c[1] - cy) <= tol:
            cur.append(c)
        else:
            rows.append(cur)
            cur = [c]
    rows.append(cur)
    out = []
    for r in rows:
        if len(r) < 5:
            continue
        xs = np.array([c[0] for c in r])
        ys = np.array([c[1] for c in r])
        if xs.max() - xs.min() < 200:
            continue
        slope = np.polyfit(xs, ys, 1)[0]
        resid = ys - (slope * xs + np.polyfit(xs, ys, 1)[1])
        out.append((float(np.median(ys)), slope, float(np.median(np.abs(resid))), len(r)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--bandfrac", type=int, default=10, help="按页高分 N 段汇总")
    a = ap.parse_args()
    img = cv2.imread(a.img)
    rows = measure(img)
    h = img.shape[0]
    print(f"image {img.shape[1]}x{h}, rows measured={len(rows)}")
    print(f"{'y':>6} {'ny':>5} {'slope':>8} {'rms':>6} {'chars':>5}")
    for y, s, rms, n in rows:
        print(f"{y:6.0f} {y/h:5.2f} {s:+8.4f} {rms:6.2f} {n:5d}")
    # 分段中位斜率：看头部 vs 中部 vs 尾部
    print("\n--- band median slope ---")
    for b in range(a.bandfrac):
        lo, hi = b / a.bandfrac, (b + 1) / a.bandfrac
        vals = [s for y, s, _, _ in rows if lo <= y / h < hi]
        if vals:
            print(f"ny {lo:.1f}-{hi:.1f}: n={len(vals):2d} median={np.median(vals):+.4f}")


if __name__ == "__main__":
    main()

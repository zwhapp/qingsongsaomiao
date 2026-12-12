# -*- coding: utf-8 -*-
"""稳健测量文字行的弯曲（二次曲率）与倾斜（一次斜率）。

方法：二值图 → 单字连通域（字高按图比例自适应，0.35<w/h<3.2）→ 按 y 聚类成行
→ 每行字中心按 x 分桶取 y 中位 → 二次拟合 y = a·x² + b·x + c。
归一化到行宽：slope=b（dy/dx）、curv=a·W（整行两端相对中点的弯曲像素量）。

只做诊断，不进包。
"""
import argparse
import cv2
import numpy as np


def extract_chars(gray):
    bw = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bw, 8)
    h, w = gray.shape
    # 字高范围按图高自适应：1540px 工作图用 6~46，这里按比例
    k = h / 1540.0
    lo, hi = 6 * k, 46 * k
    chars = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if ch < lo or ch > hi:
            continue
        ar = cw / ch
        if ar < 0.35 or ar > 3.2:
            continue
        if area < 0.3 * cw * ch:
            continue
        chars.append((float(cent[i][0]), float(cent[i][1]), ch))
    return chars


def cluster_rows(chars):
    if not chars:
        return []
    chars = sorted(chars, key=lambda c: c[1])
    rows = []
    cur = [chars[0]]
    for c in chars[1:]:
        cy = np.median([z[1] for z in cur])
        ch = np.median([z[2] for z in cur])
        if abs(c[1] - cy) <= max(ch * 1.3, 8):
            cur.append(c)
        else:
            rows.append(cur)
            cur = [c]
    rows.append(cur)
    return rows


def fit_row(row, nbin=9, min_span_ratio=0.5):
    xs = np.array([c[0] for c in row])
    ys = np.array([c[1] for c in row])
    span = xs.max() - xs.min()
    ch = np.median([c[2] for c in row])
    if len(row) < 8 or span < 300:
        return None
    edges = np.linspace(xs.min(), xs.max() + 1e-6, nbin + 1)
    bx, by = [], []
    for k in range(nbin):
        m = (xs >= edges[k]) & (xs < edges[k + 1])
        if m.sum() >= 2:
            bx.append(np.median(xs[m]))
            by.append(np.median(ys[m]))
    if len(bx) < 5:
        return None
    bx = np.array(bx); by = np.array(by)
    x0 = (bx.min() + bx.max()) / 2
    W = bx.max() - bx.min()
    u = (bx - x0) / (W / 2)  # [-1,1]
    co = np.polyfit(u, by, 2)  # a u² + b u + c
    a, b, c = co
    # 归一化：slope=b/(W/2) 平均 dy/dx；curv=a = 端点相对中点的 y 差（像素量级）
    return dict(y=float(np.median(by)), n=len(row), span=float(span),
                W=float(W), slope=float(b / (W / 2)), curv=float(a),
                edge_mid_diff=float(a),  # 端点(u=±1) y=a+c，中点=c，差=a
                residual=float(np.std(by - np.polyval(co, u))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--ylo", type=int, default=0)
    ap.add_argument("--yhi", type=int, default=100000)
    a = ap.parse_args()
    gray = cv2.imread(a.img, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit("cannot read " + a.img)
    h = gray.shape[0]
    chars = extract_chars(gray)
    rows = cluster_rows(chars)
    fits = []
    for r in rows:
        f = fit_row(r)
        if f and a.ylo <= f["y"] <= a.yhi:
            fits.append(f)
    print(f"image h={h} chars={len(chars)} rows={len(rows)} fitted={len(fits)}")
    print(f"{'y':>6} {'ny':>5} {'chars':>5} {'span':>5} {'slope':>8} {'curv':>7} {'resid':>6}")
    for f in sorted(fits, key=lambda z: z["y"]):
        print(f"{f['y']:6.0f} {f['y']/h:5.2f} {f['n']:5d} {f['span']:5.0f} "
              f"{f['slope']:+8.4f} {f['curv']:+7.1f} {f['residual']:6.2f}")


if __name__ == "__main__":
    main()

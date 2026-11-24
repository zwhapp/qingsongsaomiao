#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""诊断 rms 残差的两个来源：二值化字顶断裂 + 右侧装订暗块。

输入：lac6_lower_ab.png（OLD|NEW|WPS 三面板，各 1200 宽）
输出：
  diag_lower_gray_zoom.png   各面板下半页灰度放大
  diag_lower_bw_zoom.png     各面板 Otsu 二值放大（看字顶断裂）
  diag_rightband.png         NEW/OLD/WPS 右侧装订区灰度放大
  diag_colprofile.png        各面板右侧列暗度剖面
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
im = cv2.imread(os.path.join(D, 'lac6_lower_ab.png'), cv2.IMREAD_GRAYSCALE)
assert im is not None, 'missing lac6_lower_ab.png'
H, W = im.shape
PW = W // 3
names = ['OLD', 'NEW', 'WPS']
panels = [im[:, i * PW:(i + 1) * PW] for i in range(3)]

# ---------- 1) 灰度放大（整块下半页，2x） ----------
zoom = [cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) for p in panels]
top = np.hstack(zoom)
cv2.imwrite(os.path.join(D, 'diag_lower_gray_zoom.png'), top)

# ---------- 2) Otsu 二值放大 ----------
bws = []
for p, nm in zip(panels, names):
    bw = cv2.threshold(p, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    bws.append(bw)
    print('%s otsu thr=%.1f ink=%.3f' % (nm, 0, (bw > 0).mean()))
# 黑底显示：字为白，便于看字顶是否断裂
bwshow = np.hstack([cv2.resize(bw, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) for bw in bws])
cv2.imwrite(os.path.join(D, 'diag_lower_bw_zoom.png'), bwshow)

# ---------- 3) 右侧装订区放大（x>0.80W） ----------
x0 = int(PW * 0.78)
rb = [cv2.resize(p[:, x0:], None, fx=3, fy=2, interpolation=cv2.INTER_CUBIC) for p in panels]
cv2.imwrite(os.path.join(D, 'diag_rightband.png'), np.hstack(rb))

# ---------- 4) 右侧列暗度剖面（排除最上/最下 5%） ----------
prof = []
for p, nm in zip(panels, names):
    ys = slice(int(H * 0.05), int(H * 0.95))
    dark = (255.0 - p[ys, :].astype(np.float32)).mean(axis=0)
    # 平滑
    ds = cv2.GaussianBlur(dark.reshape(1, -1).astype(np.float32), (21, 1), 0).ravel()
    prof.append(ds)
    xs = np.arange(int(PW * 0.80), PW, 12)
    print('%s right dark mean(x=%.2f..1.0): %.1f  max=%.1f at x=%.3f' %
          (nm, 0.80, ds[xs].mean(), ds[xs].max(), xs[ds[xs].argmax()] / PW))

# 画剖面（纵轴暗度 0..255）
vis = np.full((300, PW, 3), 255, np.uint8)
for ds, nm, col in zip(prof, names, [(0, 0, 200), (0, 160, 0), (200, 0, 0)]):
    pts = np.stack([np.arange(PW), (285 - ds).astype(np.int32)], axis=1).astype(np.int32)
    cv2.polylines(vis, [pts], False, col, 1)
    cv2.putText(vis, nm, (int(PW * 0.02), 20 + names.index(nm) * 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
for x in [int(PW * f) for f in [0.8, 0.85, 0.9, 0.95]]:
    cv2.line(vis, (x, 0), (x, 299), (180, 180, 180), 1)
cv2.imwrite(os.path.join(D, 'diag_colprofile.png'), vis)
print('wrote diag_lower_gray_zoom.png, diag_lower_bw_zoom.png, diag_rightband.png, diag_colprofile.png')

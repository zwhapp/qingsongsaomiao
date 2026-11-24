# -*- coding: utf-8 -*-
"""对 v71 实机输出做真实链路验证（无需离线推断）。

v71 链路：... removeBorderBands -> removeSpeckleRows(新规则) -> bridgeClose
本脚本把 v71_out 腐蚀 k3 还原为「过滤前」状态 pre，然后：
  1) bridge(pre) 应 ≈ v71_out（验证 erode 还原保真度）；
  2) 对 pre 施加 Kotlin 同构规则得到 m，bridge(m) 应 ≈ v71_out（验证规则命中集
     与实机一致）；
  3) 在 pre 上跑更宽松变体（排除巨型 CC），桥接后测乱纹 ROI 残墨——评估还能安全
     清掉多少、正文是否受损。
"""
import cv2, numpy as np

img = cv2.imread("v71_p61_out.png", 0)
h, w = img.shape
ink = (img == 0).astype(np.uint8) * 255
k = np.ones((3, 3), np.uint8)
pre = cv2.erode(ink, k, iterations=1)

def bridge(mm):
    br = cv2.dilate(mm, k, iterations=1)
    nl, lb, st, _c = cv2.connectedComponentsWithStats(br, 8)
    keep = np.zeros(nl + 1, bool)
    for i in range(1, nl):
        keep[i] = st[i][4] >= 4
    return np.where(keep[lb], 255, 0).astype(np.uint8)

rec = bridge(pre)
agree = int((rec == ink).mean() * 100)
print(f"erode-restore fidelity: bridge(erode(out)) vs out pixel agreement = {agree:.3f}%")

scanLimit = int(np.ceil(h * 0.08))
nlab, lab, stats, _ = cv2.connectedComponentsWithStats(pre, 8)
big = max(range(1, nlab), key=lambda i: stats[i][4])

def run(H, W, F, excludeBig):
    m = pre.copy(); sel = []
    for i in range(1, nlab):
        if excludeBig and i == big:
            continue
        x, y, ww, hh, a = stats[i]
        if y + hh > scanLimit:
            continue
        if hh > H or ww < W:
            continue
        if a / max(ww * hh, 1) > F:
            continue
        m[y:y+hh, x:x+ww] = 0
        sel.append(i)
    fin = bridge(m)
    return sel, fin

SPECK = [(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),
         (269,142),(974,149),(336,151),(456,154),(80,166)]
sx, sy = 1.434, 1.438
def roi_ink(fin):
    per = []
    for ox, oy in SPECK:
        x0, x1 = max(int(ox*sx)-20, 0), int(ox*sx)+20
        y0, y1 = max(int(oy*sy)-20, 0), int(oy*sy)+20
        per.append(int((fin[y0:y1, x0:x1] == 255).sum()))
    return per

# 基线：v71 实机输出本身
per_v71 = roi_ink(ink)
print("v71 real ROI ink:", per_v71, "sum", sum(per_v71))

# Kotlin 规则复跑（应命中实机已清除的集合）
selK, finK = run(8, 25.0, 0.6, excludeBig=False)
dK = int((finK != ink).sum())
print(f"Kotlin-rule replay: sel={len(selK)} bridge(m) vs real out diff px={dK}")

# WPS 基线 ROI（wps.jpg）
wps = cv2.imread("wps.jpg", 0)
hw, ww_ = wps.shape
sxx, syy = ww_/1600*1.434/1.434, None  # not needed; compute per-image scale
# WPS 与 orig 同页: use ratio of wps dims to orig (1600x2789)
wsc_x = ww_ / 1600 * (2294/1600) if False else ww_ / 2294  # direct: assume same page mapped to its own res
print("wps dims:", wps.shape)

# 变体扫描（排除 big，因为 big 即首行正文粘连带）
for (H, W, F) in [(8,25,0.6),(9,20,0.6),(10,20,0.6),(10,15,0.65),(12,15,0.7),(14,12,0.7)]:
    sel, fin = run(H, W, F, excludeBig=True)
    per = roi_ink(fin)
    body0 = int((ink[400:] == 255).sum()); body1 = int((fin[400:] == 255).sum())
    print(f"pre-rule H{H} W{W} F{F}: sel={len(sel)} ROIsum={sum(per)} bodyΔ={body0-body1}")

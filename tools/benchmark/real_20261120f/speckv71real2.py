# -*- coding: utf-8 -*-
"""v71 实机输出真实链路验证 + 更宽松变体评估（排除巨型 CC 防正文误伤）。

链路：... removeBorderBands -> removeSpeckleRows(新) -> bridgeClose(3x3)
bridge 对墨 ≈ dilate + CC>=4；erode(out,k3) ≈ 过滤前状态 pre（保真度实测 99%）。
"""
import cv2, numpy as np

img = cv2.imread("v71_p61_out.png", 0)
h, w = img.shape
ink = (img == 0).astype(np.uint8) * 255          # ink=255
k = np.ones((3, 3), np.uint8)
pre = cv2.erode(ink, k, iterations=1)

def bridge(mm):
    br = cv2.dilate(mm, k, iterations=1)
    nl, lb, st, _c = cv2.connectedComponentsWithStats(br, 8)
    keep = np.zeros(nl + 1, bool)
    for i in range(1, nl):
        keep[i] = st[i][4] >= 4
    return np.where(keep[lb], 255, 0).astype(np.uint8)

scanLimit = int(np.ceil(h * 0.08))
nlab, lab, stats, _ = cv2.connectedComponentsWithStats(pre, 8)
big = max(range(1, nlab), key=lambda i: stats[i][4])
print(f"pre big CC: bbox=({stats[big][0]},{stats[big][1]},{stats[big][2]}x{stats[big][3]}) area={stats[big][4]}")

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
    return sel, bridge(m)

# 基线（无过滤）：bridge(pre) —— v71 实机输出是加了过滤的真实结果，这里用
# bridge(pre) 作"若无新规则"的对照（≈v70_out）。
base_fin = bridge(pre)
perBase = roi_ink(base_fin)
perReal = roi_ink(ink)   # v71 实机
print("no-filter ROI ink:", perBase, "sum", sum(perBase))
print("v71-real  ROI ink:", perReal, "sum", sum(perReal))

# Kotlin 规则复跑（含 big，与实机同构）——验证命中集一致性
selK, finK = run(8, 25.0, 0.6, excludeBig=False)
print(f"Kotlin-rule replay: sel={len(selK)} bridge(m) vs v71real diff px={int((finK!=ink).sum())}")

# 变体扫描：排除 big，只清独立小 CC（安全）
for (H, W, F) in [(8,25,0.6),(9,20,0.6),(10,20,0.6),(10,15,0.65),
                  (12,15,0.7),(14,12,0.7),(16,10,0.7)]:
    sel, fin = run(H, W, F, excludeBig=True)
    per = roi_ink(fin)
    bodyd = int((fin[400:] == 255).sum() - (base_fin[400:] == 255).sum())
    topr = int((fin[:scanLimit] == 255).sum())
    print(f"pre-rule H{H} W{W} F{F}: sel={len(sel)} ROIsum={sum(per)} topband={topr} bodyΔ={bodyd}")

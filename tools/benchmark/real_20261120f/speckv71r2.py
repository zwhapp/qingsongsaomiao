# -*- coding: utf-8 -*-
"""v71 实机输出二次分析（real_20261120f）。

目标：量化残余乱纹的形态，判断"更宽规则能否安全清除"。

步骤：
 1. pre = erode(ink, k3)   —— 近似还原桥接前状态（保真度打印）
 2. 逐 speck ROI（orig 坐标 × scale）列出 pre 中命中 CC 的形状统计，
    按是否已被 v71 规则（H8/W25/F0.6）清除分组；
 3. 网格搜索更宽规则 (H,W,F) ∈ {9,10,12}×{20,25,30}×{0.6,0.7,0.8}，
    测：ROI 残墨、正文区(>=400px) 擦除量 bodyΔ、命中 CC 数。
"""
import cv2, numpy as np

img = cv2.imread("v71_p61_out.png", 0)          # 纸=255 墨=0（实机输出）
h, w = img.shape
ink = (img == 0).astype(np.uint8) * 255         # ink=255
k = np.ones((3, 3), np.uint8)
pre = cv2.erode(ink, k, iterations=1)

# 保真度：bridge(erode(out)) ≈ out ?
def bridge(mm):
    br = cv2.dilate(mm, k, iterations=1)
    nl, lb, st, _c = cv2.connectedComponentsWithStats(br, 8)
    keep = np.zeros(nl, bool)
    for i in range(1, nl):
        keep[i] = st[i][4] >= 4
    return np.where(keep[lb], 255, 0).astype(np.uint8)

recon = bridge(pre)
agree = float((recon == ink).mean()) * 100.0
print(f"image={w}x{h} erode-restore fidelity bridge(erode(out)) agreement={agree:.3f}%")

scanLimit = int(np.ceil(h * 0.08))
nlab, lab, stats, _c = cv2.connectedComponentsWithStats(pre, 8)

SPECK = [(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),
         (269,142),(974,149),(336,151),(456,154),(80,166)]
sx, sy = 1.434, 1.438

def rule_hits(H, W, F):
    hits = []
    for i in range(1, nlab):
        x, y, ww, hh, a = stats[i]
        if y + hh > scanLimit: continue
        if hh > H or ww < W: continue
        if a / max(ww * hh, 1) > F: continue
        hits.append(i)
    return hits

baseHits = set(rule_hits(8, 25.0, 0.6))
print(f"v71 rule (H8/W25/F0.6) hit CC count on pre = {len(baseHits)}")

# ---- 逐 ROI 分析：残余墨属于什么形态 ----
print("\nper-ROI analysis (pre state):")
residualShapes = []
for ox, oy in SPECK:
    cx, cy = int(ox * sx), int(oy * sy)
    x0, x1 = max(cx - 20, 0), cx + 20
    y0, y1 = max(cy - 20, 0), cy + 20
    roi = pre[y0:y1, x0:x1]
    n2, lab2, st2, _c2 = cv2.connectedComponentsWithStats(roi, 8)
    items = []
    for i in range(1, n2):
        x, y, ww, hh, a = st2[i]
        if a < 3: continue
        # global label id (map via lab value at pixel)
        gl = int(lab2[y + 0, x])  # not exact; use centroid lookup below
        items.append((x, y, ww, hh, a))
    # ink remaining in ROI on REAL v71 output
    realink = int((img[y0:y1, x0:x1] == 0).sum())
    preink = int(roi.sum() // 255)
    print(f"  ROI orig=({ox},{oy}) out@({cx},{cy}) preInk={preink} realOutInk={realink}")
    for (x, y, ww, hh, a) in items:
        # global CC id via lab at that pixel offset
        gy, gx = y0 + y, x0 + x
        gid = int(lab[gy, gx]) if gy < h and gx < w else -1
        cleared = gid in baseHits
        fill = a / max(ww * hh, 1)
        residualShapes.append((ox, oy, ww, hh, a, round(fill, 3), gid, cleared))
        print(f"     CC global={gid} box=({x},{y},{ww}x{hh}) area={a} fill={fill:.3f} {'CLEARED' if cleared else 'RESIDUAL'}")

# ---- 宽规则网格搜索 ----
print("\nlooser-rule grid search (on pre, then bridge):")
bodyBase = int((ink[400:] == 255).sum())
best = None
for H in (8, 9, 10, 12):
    for Wq in (20.0, 25.0, 30.0):
        for F in (0.6, 0.7, 0.8):
            hits = rule_hits(H, Wq, F)
            m = pre.copy()
            for i in hits:
                x, y, ww, hh, a = stats[i]
                m[y:y+hh, x:x+ww] = 0
            fin = bridge(m)
            per = []
            for ox, oy in SPECK:
                cx2, cy2 = int(ox * sx), int(oy * sy)
                xx0, xx1 = max(cx2 - 20, 0), cx2 + 20
                yy0, yy1 = max(cy2 - 20, 0), cy2 + 20
                per.append(int((fin[yy0:yy1, xx0:xx1] == 255).sum()))
            bodyNew = int((fin[400:] == 255).sum())
            bodyDelta = bodyBase - bodyNew
            topInk = int((fin[:scanLimit] == 255).sum())
            print(f"  H={H:>2} W={Wq:>4.0f} F={F:.1f}: hits={len(hits):>3} ROIsum={sum(per):>5} "
                  f"(v71real={3748}) bodyDelta={bodyDelta:>4} topInk={topInk}")
            if best is None or (sum(per) < best[0]):
                best = (sum(per), H, Wq, F, len(hits), bodyDelta)
print("\nbest by ROI residual:", best)

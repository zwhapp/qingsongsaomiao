# -*- coding: utf-8 -*-
"""v71 实机输出残余乱纹定量评估 + 宽规则风险评估（real_20261120f）。

修正上一版脚本的 bodyDelta bug（用 fin vs recon 同链路对比，不是 vs out）。

关键事实（已实证）：残余乱纹墨全部位于"巨型桥接 CC"内部——
  bridge(erode(out)) 保真度 99.789%，且 erode 后仍连到大块的 CC
  无法通过"独立小 CC 形状判据"触及；规则再宽也无效，因为它们在
  pre 里就不是独立 CC（与首行正文粘连）。

本脚本：
 1. 逐 ROI 列出 v71 实机输出中残余墨的形态分类（孤立小 CC vs 大 CC 边缘）；
 2. 宽规则 (H=12,W=20,F=0.7) 命中集合的形状画像——判断是否含真文字碎片；
 3. 给出"顶部带内、不与大 CC 粘连的独立小碎块"总墨量，作为残余上限。
"""
import cv2, numpy as np

img = cv2.imread("v71_p61_out.png", 0)          # 纸=255 墨=0（实机输出）
h, w = img.shape
ink = (img == 0).astype(np.uint8) * 255         # ink=255
k = np.ones((3, 3), np.uint8)
pre = cv2.erode(ink, k, iterations=1)

def bridge(mm):
    br = cv2.dilate(mm, k, iterations=1)
    nl, lb, st, _c = cv2.connectedComponentsWithStats(br, 8)
    keep = np.zeros(nl, bool)
    for i in range(1, nl):
        keep[i] = st[i][4] >= 4
    return np.where(keep[lb], 255, 0).astype(np.uint8)

recon = bridge(pre)
print(f"image={w}x{h} fidelity bridge(erode(out)) vs out agreement={float((recon==ink).mean())*100:.3f}%")

scanLimit = int(np.ceil(h * 0.08))
nlab, lab, stats, _c = cv2.connectedComponentsWithStats(pre, 8)
big = max(range(1, nlab), key=lambda i: stats[i][4])
bx, by, bw_, bh_, ba_ = stats[big]
print(f"pre bigCC id={big} box=({bx},{by},{bw_}x{bh_}) area={ba_}")

SPECK = [(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),
         (269,142),(974,149),(336,151),(456,154),(80,166)]
sx, sy = 1.434, 1.438

def rule_hits(H, Wq, F):
    hits = []
    for i in range(1, nlab):
        x, y, ww, hh, a = stats[i]
        if y + hh > scanLimit: continue
        if hh > H or ww < Wq: continue
        if a / max(ww * hh, 1) > F: continue
        hits.append(i)
    return set(hits)

cur = rule_hits(8, 25.0, 0.6)
wide = rule_hits(12, 20.0, 0.7)
print(f"current rule hits={len(cur)}; wide(H12/W20/F0.7) hits={len(wide)} "
      f"(extra={len(wide-cur)})")

# ---- 逐 ROI：v71 实机残余墨的形态分类 ----
print("\nper-ROI residual classification (real v71 out):")
totResidual = 0
for ox, oy in SPECK:
    cx, cy = int(ox * sx), int(oy * sy)
    x0, x1 = max(cx - 20, 0), cx + 20
    y0, y1 = max(cy - 20, 0), cy + 20
    roi = img[y0:y1, x0:x1]
    n2, lab2, st2, _c2 = cv2.connectedComponentsWithStats(roi, 8)
    # 每个 ROI 内残余墨 CC：判断其是否属于全局大 CC（边缘）还是独立碎块
    detail = []
    roiInk = int((roi == 0).sum())
    totResidual += roiInk
    for i in range(1, n2):
        x, y, ww, hh, a = st2[i]
        if a < 3: continue
        gy, gx = y0 + int(y), x0 + int(x)
        gid = int(lab[gy, gx]) if gy < h and gx < w else -1
        kind = "bigCC-edge" if gid == big else ("cleared-rule-would-hit" if gid in cur else "indep-small")
        detail.append((gid, (int(x), int(y), int(ww), int(hh)), int(a), kind))
    print(f"  ROI orig=({ox},{oy}) out@({cx},{cy}) residualInk={roiInk}")
    for gid, boxx, a2, kind in detail:
        print(f"     CC global={gid} localbox={boxx} area={a2} {kind}")

# ---- 宽规则命中集合画像：是否含真文字碎片 ----
print("\nwide-rule extra hits (H12/W20/F0.7 minus current):")
for i in sorted(wide - cur):
    x, y, ww, hh, a = stats[i]
    fill = a / max(ww * hh, 1)
    print(f"  CC {i} box=({int(x)},{int(y)},{int(ww)}x{int(hh)}) area={int(a)} fill={fill:.3f}")

# ---- 顶带内不与大CC粘连的独立小碎块总墨量（可清除上限）----
indepInk = 0
indepCnt = 0
for i in range(1, nlab):
    if i == big: continue
    x, y, ww, hh, a = stats[i]
    if y + hh > scanLimit: continue
    # 该 CC 在 pre 里独立，且形状像乱纹（宽扁）才计入；真文字行碎片 h>=10 不算
    if hh <= 9 and ww >= 12:
        indepInk += int(a)
        indepCnt += 1
print(f"\ntop-band independent flat CCs (h<=9,w>=12): count={indepCnt} ink={indepInk}")
print(f"ROI residual total (real v71 out, 40x40 windows): {totResidual}")

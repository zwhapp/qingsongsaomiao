# -*- coding: utf-8 -*-
"""v71 乱纹过滤端到端离线验证（real_20261120f）。

真实链路：... removeBorderBands -> [removeSpeckleRows] -> bridgeClose(3x3)
桥接 close 对墨 = dilate + CC>=4（jvmcheck 链已实证等价），故
  bridge(pre) == v70_out   （v70 的过滤命中 0，输出与"无过滤"一致）
=> erode(v70_out, k3) ≈ pre（removeSpeckleRows 的真实输入状态）。

本脚本对 erode 还原的 pre 施加与 Kotlin removeSpeckleRows **完全同构**的规则
（y0+hh>scanLimit 跳过 / hh<=SPECK_HMAX / ww>=SPECK_WMIN / fill<=SPECK_FILL_MAX），
再重新桥接，测：11 个乱纹 ROI 残墨、顶带总墨、正文区(>=400px)变化。
"""
import cv2, numpy as np

img = cv2.imread("v70_p61_out.png", 0)
h, w = img.shape
ink = (img == 0).astype(np.uint8) * 255          # ink=255
k = np.ones((3, 3), np.uint8)
pre = cv2.erode(ink, k, iterations=1)

TOP_FRAC, HMAX, WMIN, FILL_MAX = 0.08, 8, 25.0, 0.6
scanLimit = int(np.ceil(h * TOP_FRAC))

nlab, lab, stats, _ = cv2.connectedComponentsWithStats(pre, 8)
m = pre.copy()
sel = []
for i in range(1, nlab):
    x, y, ww, hh, a = stats[i]
    if y + hh > scanLimit:   # CC 必须完全位于顶部带内（与 Kotlin 同构）
        continue
    if hh > HMAX or ww < WMIN:
        continue
    fill = a / max(ww * hh, 1)
    if fill > FILL_MAX:
        continue
    m[y:y+hh, x:x+ww] = 0
    sel.append((i, x, y, ww, hh, round(fill, 3)))

def bridge(mm):
    br = cv2.dilate(mm, k, iterations=1)
    nl, lb, st, _c = cv2.connectedComponentsWithStats(br, 8)
    keep = np.zeros(nl + 1, bool)
    for i in range(1, nl):
        keep[i] = st[i][4] >= 4
    return np.where(keep[lb], 255, 0).astype(np.uint8)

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

base_fin = bridge(pre)                      # == v70_out（过滤命中0）
new_fin = bridge(m)                         # == v71 预期输出

per0, per1 = roi_ink(base_fin), roi_ink(new_fin)
top0 = int((base_fin[:scanLimit] == 255).sum())
top1 = int((new_fin[:scanLimit] == 255).sum())
body0 = int((base_fin[400:] == 255).sum())
body1 = int((new_fin[400:] == 255).sum())

print(f"image={w}x{h} scanLimit={scanLimit}")
print(f"命中 CC={len(sel)} 擦除墨(pre)={int((pre-m==255).sum())}")
for t in sel:
    print("  sel idx=%d box=(%d,%d,%dx%d) fill=%.3f" % (t[0], t[1], t[2], t[3], t[4], t[5]))
print(f"乱纹 ROI 残墨 基线={sum(per0)} -> v71={sum(per1)}  清除率={(sum(per0)-sum(per1))/max(sum(per0),1)*100:.1f}%")
print("逐 ROI:", per0, "->", per1)
print(f"顶带总墨 {top0} -> {top1} (-{top0-top1})")
print(f"正文区(>=400px) 墨 {body0} -> {body1}  bodyΔ={body0-body1}")
cv2.imwrite("v71_pred_out.png", np.where(new_fin == 255, 0, 255).astype(np.uint8))
print("saved v71_pred_out.png")

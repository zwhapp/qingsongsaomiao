"""
局部行角矫正原型: 把用户标注的那一行从约3.4°拉到完全水平(0°),
并用单字连通域验证: ①首末字连线水平 ②每个字心都落在该水平连线上。
输入: up2_up2_out.png (app真实输出)
"""
import cv2, numpy as np

SRC = 'up2_up2_out.png'
g = cv2.imread(SRC, 0)
H, W = g.shape

Y0, Y1 = 2980, 3340           # 目标段所在大带
THETA = 3.4                   # 该行估计倾角(左低右高)
BAND = (66, 136)              # 旋转后目标行的窄y带(逐行扫描锁定: 高黑占比带)

# ---- 1) 旋转大带到水平 ----
roi = g[Y0:Y1, :].copy()
rh, rw = roi.shape
M = cv2.getRotationMatrix2D((rw/2, rh/2), THETA, 1.0)
rot = cv2.warpAffine(roi, M, (rw, rh), borderValue=255)
Minv = cv2.invertAffineTransform(M)

# ---- 2) 在旋转图的窄带里切单字 ----
line_bw = (rot[BAND[0]:BAND[1], :] < 100).astype(np.uint8)
k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
lb = cv2.morphologyEx(line_bw, cv2.MORPH_CLOSE, k)
col = lb.sum(axis=0)
centers = []; inw = False
for x in range(rw):
    if col[x] > 0 and not inw:
        st = x; inw = True
    elif col[x] == 0 and inw:
        if x - st >= 6:
            ys, xs = np.where(lb[:, st:x])
            centers.append((xs.mean()+st, ys.mean()+BAND[0]))
        inw = False
if inw and rw - st >= 6:
    ys, xs = np.where(lb[:, st:])
    centers.append((xs.mean()+st, ys.mean()+BAND[0]))
cs = np.array(centers)
# 剔除残留相邻行: 旋转坐标下按字心y聚类, 只保留主带字心(中位数±18px)
if len(cs):
    cy = cs[:,1]
    med = np.median(cy)
    keep = np.abs(cy - med) < 18
    print('字心y聚类: %d个 -> 主带%d个 (中位y=%.1f)' % (len(cs), keep.sum(), med))
    cs = cs[keep]

# 反变换字心到原图坐标
pts = np.array([
    (Minv[0,0]*rx + Minv[0,1]*ry + Minv[0,2],
     Minv[1,0]*rx + Minv[1,1]*ry + Minv[1,2] + Y0)
    for rx, ry in cs
])
pts = pts[np.argsort(pts[:,0])]
x, y = pts[:,0], pts[:,1]
print('提取字数 %d, x范围 %.0f~%.0f' % (len(pts), x.min(), x.max()))

# ---- 3) 原图字心基线拟合 ----
c2 = np.polyfit(x, y, 2)
c1 = np.polyfit(x, y, 1)
yfit = np.polyval(c2, x)
resid = y - yfit
print('原图字心: 线性角 %+.3f°, 二次项 %.7f, 拟合rms %.2fpx' %
      (np.degrees(np.arctan(c1[0])), c2[0], resid.std()))

# 用户验收口径①: 首末字连线(端点连线)的斜率
end_slope = (y[-1]-y[0])/(x[-1]-x[0])
end_line = y[0] + end_slope*(x - x[0])
dev_before = y - end_line           # 各字相对首末字连线的偏离
print('【矫正前】首末字连线角 %+.3f°; 各字偏离连线: max %.1fpx, rms %.1fpx' %
      (np.degrees(np.arctan(end_slope)), np.abs(dev_before).max(), dev_before.std()))

# ---- 4) 施加矫正场 ----
#  目标: 让每个字心落到水平线 y=TARGET。逐列位移 dy(x)=TARGET-y_line(x)
#  用二次拟合捕捉弧度; 高斯窗口只在该行y邻域生效, 避免影响相邻行
TARGET = float(np.median(np.polyval(c2, x)))
gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
y_line = np.polyval(c2.astype(np.float32), gx)   # 基线y(随x)
dy = TARGET - y_line
baseline_y = np.polyval(c1.astype(np.float32), gx)
# 带状权重: |gy-baseline|<=R 内全额(=1)移动, 带外平滑衰减到0
R = 30.0      # 全额区半高(覆盖字高)
FADE = 25.0   # 带外过渡
dabs = np.abs(gy - baseline_y)
wgt = np.clip((R + FADE - dabs) / FADE, 0, 1).astype(np.float32)
dymap = (dy * wgt).astype(np.float32)
mx = gx.copy()
my = (gy + dymap).astype(np.float32)
fixed = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
cv2.imwrite('line_fix_result.png', fixed)
print('wrote line_fix_result.png TARGET=%.1f' % TARGET)

# ---- 5) 矫正后验证: 在新图上按原x取该行字心 ----
newpts = []
for ox, oy in zip(x, y):
    xi = int(round(ox))
    col = fixed[max(0,int(TARGET)-25):int(TARGET)+25, xi]
    idx = np.where(col < 100)[0]
    if len(idx):
        newpts.append((ox, int(TARGET)-25 + idx.mean()))
newpts = np.array(newpts)
nx, ny = newpts[:,0], newpts[:,1]
end_slope_a = (ny[-1]-ny[0])/(nx[-1]-nx[0])
end_line_a = ny[0] + end_slope_a*(nx-nx[0])
dev_after = ny - end_line_a
print('【矫正后】首末字连线角 %+.3f° (目标0°); 各字偏离连线: max %.1fpx, rms %.1fpx' %
      (np.degrees(np.arctan(end_slope_a)), np.abs(dev_after).max(), dev_after.std()))
print('矫正后字心y范围 %.1f~%.1f' % (ny.min(), ny.max()))

# ---- 6) A/B 可视化: 用旋转后的水平视图, 上下对比 ----
# before: 旋转图的目标行; after: 矫正图同段再旋转(应已水平)
rot_fixed = cv2.warpAffine(fixed[Y0:Y1,:], M, (rw, rh), borderValue=255)
b1 = rot[BAND[0]:BAND[1], :]
b2 = rot_fixed[BAND[0]:BAND[1], :]
pad = 24
ab = np.full((b1.shape[0]*2+pad, rw, 3), 255, np.uint8)
ab[:b1.shape[0], :] = np.dstack([b1]*3)
ab[b1.shape[0]+pad:, :] = np.dstack([b2]*3)
cv2.putText(ab, 'BEFORE  end-line %+.2f deg' % np.degrees(np.arctan(end_slope)),
            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
cv2.putText(ab, 'AFTER  end-line %+.2f deg' % np.degrees(np.arctan(end_slope_a)),
            (10, b1.shape[0]+pad+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,150,0), 2)
# 画字心散点: 上=原偏离, 下=矫正后
for xx, dd in zip(x, dev_before):
    cx = int(M[0,0]*xx + M[0,1]*(oy if False else TARGET) + M[0,2])
# 简化: 只在AFTER半区画一条水平参考线
cv2.line(ab, (0, b1.shape[0]+pad+BAND[1]-BAND[0]//2),
         (rw, b1.shape[0]+pad+BAND[1]-BAND[0]//2), (0,220,0), 1)
cv2.imwrite('line_fix_ab.png', ab)
print('wrote line_fix_ab.png', ab.shape)

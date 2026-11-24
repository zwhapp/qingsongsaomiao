"""
在用户给的拼图上做矫正演示(坐标系与用户看到的完全一致):
把APP段目标行拉平, 并用"连线之上的字顶轮廓"验证:
  ①首末连线水平 ②行内每个字都落在该水平线上(起伏≈0)
"""
import cv2, numpy as np

im = cv2.imread('C:/Users/zwhco/Desktop/image.jpeg')
g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
h, w = g.shape

APP_LINE_Y = 1029
BAND_TOP, BAND_BOT = 995, 1029   # 连线之上(取字顶轮廓, 避开连线)

def top_profile(gray, y0, y1):
    prof = []
    for x in range(gray.shape[1]):
        col = gray[y0:y1, x]
        idx = np.where(col < 80)[0]
        prof.append(y0+idx[0] if len(idx) else np.nan)
    return np.array(prof)

def metrics(prof):
    v = ~np.isnan(prof); xs = np.arange(len(prof))[v]; ys = prof[v]
    c = np.polyfit(xs, ys, 1)
    ang = np.degrees(np.arctan(c[0]))
    # 相对首末连线的偏离
    end_line = ys[0] + (ys[-1]-ys[0])/(xs[-1]-xs[0])*(xs-xs[0])
    dev = ys - end_line
    return ang, np.abs(dev).max(), dev.std()

# ---- 矫正前 ----
p_before = top_profile(g, BAND_TOP, BAND_BOT)
a0, d0, r0 = metrics(p_before)
print('【APP 矫正前】字顶轮廓角 %+.2f°; 偏离连线 max %.1fpx rms %.1fpx' % (a0, d0, r0))

# ---- 施加局部行角矫正: 让该行每个x的垂直位置归到一条水平线 ----
# 目标水平线 y = 该行字顶的中位y
valid = ~np.isnan(p_before)
y_target = float(np.nanmedian(p_before))
# 逐列位移 dy(x) = y_target - prof(x), 只在该行y邻域(连线之上到连线)生效
dy = np.zeros(w, np.float32)
dy[valid] = (y_target - p_before[valid])
# 平滑dy避免噪声
dy = cv2.GaussianBlur(dy.reshape(1,-1), (21,1), 0).ravel()

gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
# 权重: 以连线为中心, 向上覆盖到BAND_TOP, 带外衰减
center = APP_LINE_Y - 15
sigma = 22.0
wgt = np.exp(-((gy-center)**2)/(2*sigma**2))
# 只影响APP段(y>960), 不碰WPS/ORIG
seg = (gy > 955).astype(np.float32)
dymap = (dy[gx.astype(int)] * wgt * seg).astype(np.float32)
mx = gx.copy(); my = (gy + dymap).astype(np.float32)
fixed = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

# ---- 矫正后验证(同口径) ----
p_after = top_profile(fixed, BAND_TOP, BAND_BOT)
a1, d1, r1 = metrics(p_after)
print('【APP 矫正后】字顶轮廓角 %+.2f° (目标0°); 偏离连线 max %.1fpx rms %.1fpx' % (a1, d1, r1))

# ---- 生成对比图: APP段 before/after 并排, 各画一条水平连线 ----
crop_y0, crop_y1 = 990, 1060
b1 = im[crop_y0:crop_y1, :].copy()
b2 = cv2.cvtColor(fixed[crop_y0:crop_y1, :], cv2.COLOR_GRAY2BGR)
# 放大2倍宽便于看
scale = 2
b1 = cv2.resize(b1, (w*scale, (crop_y1-crop_y0)*scale), interpolation=cv2.INTER_CUBIC)
b2 = cv2.resize(b2, (w*scale, (crop_y1-crop_y0)*scale), interpolation=cv2.INTER_CUBIC)
# 画水平参考线(矫正后该是水平的)
yy = int((APP_LINE_Y-crop_y0)*scale)
cv2.line(b1, (0,yy), (w*scale,yy), (0,0,255), 2)
cv2.line(b2, (0,yy), (w*scale,yy), (0,200,0), 2)
cv2.putText(b1, 'APP BEFORE %+.2f deg' % a0, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
cv2.putText(b2, 'APP AFTER %+.2f deg' % a1, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,150,0), 2)
# 上下拼
out = np.vstack([b1, b2])
cv2.imwrite('montage_line_fix_ab.png', out)
print('wrote montage_line_fix_ab.png', out.shape)

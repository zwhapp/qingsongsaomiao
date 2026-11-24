"""
全场连续剪切矫正: 根据测得的"行角随页高单调增加"分布,
对整个下半页施加连续渐变的行角场 dy = -(s(y))*(x-w/2), s(y)平滑随y变化。
连续场 => 无带边界撕裂, 字形基本保持(剪切量小且渐变)。
在app输出图上验证: 目标行角 -> 0, 无字形压扁。
"""
import cv2, numpy as np

g = cv2.imread('up2_up2_out.png', 0)
H, W = g.shape
gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)

# 测得的行角(度)随页高分布(取正文可信段)
knots_y = np.array([1400, 1880, 2360, 2600, 2840, 3080, 3320, 3560, 3800], np.float32)
knots_a = np.array([0.0,   0.0,   0.0,   1.5,   1.25,  3.0,   2.75,  3.5,   3.5 ], np.float32)
# 只修正下半页(上半页本就平), 从y=2360开始平滑接入
angle_map = np.interp(gy, knots_y, knots_a)     # 每行的行角(度)

# 剪切场: 把倾角a的行拉平, 需要 dy = -tan(a)*(x - w/2) *? 
# 行左低右高(正角) => 右侧y小; 要把右侧压下来 => dy(右)>0 => dy = +tan(a)*(x-w/2)
# 先小增益试, 全套 = 1.0
for gain in [0.5, 1.0]:
    a_rad = np.radians(angle_map) * gain
    dymap = np.tan(a_rad) * (gx - W/2.0)
    # 上半页(y<2360)不施加
    dymap *= (gy >= 2360).astype(np.float32)
    mx = gx.copy(); my = (gy + dymap).astype(np.float32)
    fixed = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cv2.imwrite('globalfield_g%s.png' % int(gain*10), fixed)

    # 验证: 目标行(y~3080~3320)角度
    roi = fixed[3080:3320, :]
    bw = (roi < 100).astype(np.uint8)
    hh, ww = bw.shape; best = (0, -1)
    for ang in np.arange(-6, 6.01, 0.25):
        M = cv2.getRotationMatrix2D((ww/2, hh/2), ang, 1.0)
        r = cv2.warpAffine(bw, M, (ww, hh), flags=cv2.INTER_NEAREST, borderValue=0)
        sc = r.mean(axis=1).std()
        if sc > best[1]: best = (ang, sc)
    print('gain=%.1f: 目标段(3080~3320)行角 %+.2f° (原+3.0°)' % (gain, best[0]))

# 局部放大对比目标行
y0, y1 = 3040, 3380
for name, img in [('orig', g), ('fix', cv2.imread('globalfield_g10.png', 0))]:
    crop = img[y0:y1, :]
    s = cv2.resize(crop, (1000, int(crop.shape[0]*1000/crop.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite('globalfield_%s.png' % name, s)
print('wrote globalfield_orig.png / globalfield_fix.png')

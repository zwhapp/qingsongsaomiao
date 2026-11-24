import cv2, numpy as np

SRC = 'up2_up2_out.png'
g = cv2.imread(SRC, 0)
H, W = g.shape

# 目标区: "凡人为善..."这一段(下半页)
Y0, Y1 = 2980, 3340
roi = g[Y0:Y1, :].copy()
h, w = roi.shape
bw = (roi < 100).astype(np.uint8)

# 1) 角度扫描: 找使水平投影方差最大的角(=行的真实倾角)
best = (None, -1, None, None)
for ang in np.arange(-7, 7.01, 0.1):
    M = cv2.getRotationMatrix2D((w/2, h/2), ang, 1)
    r = cv2.warpAffine(bw, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    sc = r.mean(axis=1).std()
    if sc > best[1]:
        best = (ang, sc, M, r)
ang, sc, M, r = best
print('最佳行角 %.2f°  投影方差 %.4f' % (ang, sc))

Minv = cv2.invertAffineTransform(M)

# 2) 旋转后找行带
proj = r.mean(axis=1)
bands = []
inb = False
for i, v in enumerate(proj):
    if v > 0.02 and not inb:
        s = i; inb = True
    elif v <= 0.02 and inb:
        bands.append((s, i)); inb = False
print('行带:', bands)

def glyph_centers(line_bw):
    # 闭运算连接字内断裂, 再按垂直投影切字
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
    lb = cv2.morphologyEx(line_bw, cv2.MORPH_CLOSE, k)
    col = lb.sum(axis=0)
    centers = []
    inw = False
    for x in range(len(col)):
        if col[x] > 0 and not inw:
            st = x; inw = True
        elif col[x] == 0 and inw:
            if x - st >= 3:
                sub = lb[:, st:x]
                ys, xs = np.where(sub)
                centers.append((xs.mean() + st, ys.mean()))
            inw = False
    if inw and len(col) - st >= 3:
        sub = lb[:, st:]
        ys, xs = np.where(sub)
        centers.append((xs.mean() + st, ys.mean()))
    return centers

# 3) 对每个行带: 反变换字心到原图坐标, 拟合真实倾角与字心离散
for a, b in bands:
    if b - a < 12:
        continue
    cs = glyph_centers(r[a:b, :])
    if len(cs) < 5:
        continue
    pts = []
    for rx, ry in cs:
        ox = Minv[0, 0]*rx + Minv[1, 0]*ry + 0  # 占位, 下面用正确公式
    # 正确反变换: ox = Minv00*rx + Minv01*ry + Minv02 ; oy同理
    pts = np.array([
        (Minv[0, 0]*rx + Minv[0, 1]*ry + Minv[0, 2],
         Minv[1, 0]*rx + Minv[1, 1]*ry + Minv[1, 2] + Y0)
        for rx, ry in cs
    ])
    x, y = pts[:, 0], pts[:, 1]
    c1 = np.polyfit(x, y, 1)
    deg = np.degrees(np.arctan(c1[0]))
    print('旋转带 %3d-%3d: 字%2d 原图倾角%+.2f° 字心y范围 %.1f~%.1f (跨度%.1f)'
          % (a, b, len(cs), deg, y.min(), y.max(), y.max()-y.min()))

# 4) 画旋转图供人工确认目标行
vis = cv2.cvtColor((r*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
for a, b in bands:
    cv2.line(vis, (0, a), (w, a), (0, 0, 255), 1)
    cv2.putText(vis, '%d-%d' % (a, b), (5, max(12, a-3)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
cv2.imwrite('line_fix_diag_rot.png', vis)
print('wrote line_fix_diag_rot.png', vis.shape)

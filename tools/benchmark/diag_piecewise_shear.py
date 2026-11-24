# -*- coding: utf-8 -*-
"""验证「分段局部端正(piecewise shear)」能否拉平 app3 的梯形残留。

app3 症状：文字行倾角随 y 渐变（上 -4.75° → 下 0°），全局旋转救不了。
方案：把图按 y 分成 N 带，各带估倾角 theta(y)，用 cv2.remap 做逐行水平 shear：
      对输出行 y，源 x 偏移 dx = tan(theta(y)) * (y - y_pivot)
      这样每行按自己的角度旋正，且因是 shear（非整幅旋转）不产生黑三角。

判据：
  1) app3 处理后各段倾角→0
  2) wps3（本就水平）处理后恒等（各段 theta≈0）
  3) 文字不被明显拉伸/断裂（shear 角<6°时几乎无损）
"""
import cv2, numpy as np, os
import diag_orientation_real as D
import diag_skew_app3 as S

def estimate_band_angles(gray, nbands=6, overlap=0.15):
    """按 y 分带估每行倾角，返回 (y中心, 角度) 列表。"""
    h, w = gray.shape
    band_h = h / nbands
    ov = int(band_h * overlap)
    out = []
    for i in range(nbands):
        y0 = max(0, int(i*band_h) - ov)
        y1 = min(h, int((i+1)*band_h) + ov)
        band = gray[y0:y1]
        ang, info = S.estimate_skew(band)
        yc = (y0 + y1) / 2.0
        a = 0.0 if ang is None else ang
        out.append((yc, a, ang is None))
    return out

def shear_by_angles(bgr, angles, pivot_frac=0.5):
    """逐行垂直 shear：每行按该行插值角度把文字行旋正。
    angles = [(yc, angle_deg)]，角度为「文字行当前倾角」(正=向右下倾)。
    拉平：源 y = y - tan(theta(y)) * (x - xc)，右侧上提抵消右下倾。
    ★ 这是位移随 y 变化的二维场，能修「倾角随 y 渐变」的梯形。"""
    h, w = bgr.shape[:2]
    yc = np.array([a[0] for a in angles], np.float32)
    av = np.array([a[1] for a in angles], np.float32)
    ys = np.arange(h, dtype=np.float32)
    xs = np.arange(w, dtype=np.float32)
    theta = np.interp(ys, yc, av)              # deg，每行角度
    xc = w * pivot_frac
    # 垂直位移场：行 y 上、列 x 的源 y 偏移
    dy = np.tan(np.deg2rad(theta))[:, None] * (xs[None, :] - xc)
    map_y = np.repeat(ys[:, None], w, axis=1) + dy
    map_x = np.tile(xs, (h, 1))
    map_y = np.clip(map_y, 0, h-1).astype(np.float32)
    return cv2.remap(bgr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def report(label, bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ang = estimate_band_angles(gray, nbands=5)
    print(f"  {label}: 分段倾角 " + " ".join(f"{a:+.2f}°" for _,a,_ in ang))

if __name__ == "__main__":
    d = os.path.join(os.path.dirname(__file__), "real_orientation2")
    app3 = cv2.imread(os.path.join(d,"app3.jpg"))
    wps3 = cv2.imread(os.path.join(d,"wps3.jpg"))
    print("=== 处理前 ===")
    report("app3", app3)
    report("wps3", wps3)
    print("=== app3 经分段shear后 ===")
    ang = estimate_band_angles(cv2.cvtColor(app3,cv2.COLOR_BGR2GRAY), nbands=6)
    fixed = shear_by_angles(app3, ang)
    report("app3-fixed", fixed)
    cv2.imwrite(os.path.join(d,"_app3_sheared.png"), fixed)
    print("=== wps3 经分段shear后（应恒等）===")
    angw = estimate_band_angles(cv2.cvtColor(wps3,cv2.COLOR_BGR2GRAY), nbands=6)
    print("  wps3 分段角度 " + " ".join(f"{a:+.2f}°" for _,a,_ in angw))
    fixedw = shear_by_angles(wps3, angw)
    diff = np.abs(fixedw.astype(np.int16)-wps3.astype(np.int16)).mean()
    print(f"  wps3 shear后平均像素差 = {diff:.3f} (越小越恒等)")

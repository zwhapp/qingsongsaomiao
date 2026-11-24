"""
全场低维样条展平原型（warp 阶段候选）。

思路：
  1) 在 dewarp 工作灰度图（与端侧 planDewarp 输入完全相同）上，按页高分带做
     角度扫描（旋转 ROI 使水平投影方差最大），得到每行倾角 a(r)；
  2) 用低维三次多项式平滑 a(r)，只保留低频全场曲率，不逐列硬掰；
  3) 在 remap 的源坐标上施加 dy = tan(a(r)) * (x - w/2)，一次性重采样；
  4) 用同一角度扫描口径验证各带倾角是否归零，并输出肉眼 A/B。

注意符号：角度扫描正角 = 行向右下倾斜；remap 源坐标 y 增大 = 内容向上移，
故直接把 tan(a) 加到源 y 上即可把右下倾的行拉平。
"""
import cv2
import numpy as np
import os

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "up2_up2_dwgray.png")   # 端侧展平工作灰度（710x1200）
FULL = os.path.join(BASE, "up2_up2_out.png")      # 全分辨率输出，仅用于原型 A/B
OUT = os.path.join(BASE, "splinefield_ab.png")


def band_angle(gray, y0, y1, x0r=0.05, x1r=0.95, step=0.1):
    h, w = gray.shape
    x0, x1 = int(w * x0r), int(w * x1r)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    bw = (roi < 110).astype(np.uint8)
    ink = bw.mean()
    if ink < 0.008 or ink > 0.55:
        return None
    hh, ww = bw.shape
    best = (-1.0, 0.0)
    for ang in np.arange(-6.0, 6.0 + 1e-9, step):
        M = cv2.getRotationMatrix2D((ww / 2.0, hh / 2.0), ang, 1.0)
        r = cv2.warpAffine(bw, M, (ww, hh), flags=cv2.INTER_NEAREST, borderValue=0)
        score = r.mean(axis=1).std()
        if score > best[0]:
            best = (score, ang)
    return best[1], best[0], ink


def measure_table(gray):
    h = gray.shape[0]
    rows = []
    # 分带：带高 10%H，步进 5%H，覆盖正文主要区域
    band_h = int(round(h * 0.10))
    step_h = int(round(h * 0.05))
    for y0 in range(int(h * 0.15), h - band_h + 1, step_h):
        m = band_angle(gray, y0, y0 + band_h)
        if m is None:
            continue
        ang, score, ink = m
        r = (y0 + band_h / 2.0) / (h - 1)
        rows.append((r, ang, score, ink))
    return rows


def smooth_fit(rows, deg=3):
    """返回 (r[], angle[]) 或 None（不满足下页单调倾角闸门）。

    闸门设计（针对 p64 这类上下反号/底部换区的页，避免误伤）：
      - 上半页 r<0.5 中位 |angle| 必须 < 1.0°；
      - 下半页 r>=0.6 至少 4 个有效带，角度同号（允许 1 个 |a|<1° 的零带）；
      - 下半页最大 |angle| >= 1.5°，且后 1/3 均值绝对值 >= 前 1/3 + 0.8°
        （真实物理弯曲越靠页底越斜）；
      - 下半页不得出现相邻带符号翻转。
    """
    r = np.array([x[0] for x in rows])
    a = np.array([x[1] for x in rows])
    sc = np.array([x[2] for x in rows])
    ink = np.array([x[3] for x in rows])
    upper = (r < 0.5)
    if upper.sum() >= 2 and np.median(np.abs(a[upper])) >= 1.0:
        return None
    low = (r >= 0.58) & (r <= 0.92) & (sc > np.median(sc) * 0.45) & (ink < 0.28)
    if low.sum() < 4:
        return None
    lr, la = r[low], a[low]
    sig = np.sign(la[np.abs(la) >= 1.0])
    if sig.size < 3 or np.unique(sig).size != 1:
        return None
    for i in range(1, len(la)):
        if abs(la[i]) >= 1.0 and abs(la[i - 1]) >= 1.0 and np.sign(la[i]) != np.sign(la[i - 1]):
            return None
    if np.max(np.abs(la)) < 1.5:
        return None
    n3 = max(2, len(la) // 3)
    if np.mean(np.abs(la[-n3:])) < np.mean(np.abs(la[:n3])) + 0.8:
        return None
    # 三点中值滤掉单带离群，保留真实峰值（三次拟合会把 +5° 峰压到 +2.9°）
    la = np.array([np.median(la[max(0, i - 1):min(len(la), i + 2)]) for i in range(len(la))])
    rr = np.concatenate(([0.52], lr, [1.0]))
    aa = np.concatenate(([0.0], la, [la[-1]]))
    return rr, aa


def eval_table(tab, r):
    return np.interp(r, tab[0], tab[1])


def apply_field(full, tab, max_shift_ratio=0.06):
    h, w = full.shape
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = gy / (h - 1.0)
    a_deg = eval_table(tab, r)
    dymap = (np.tan(np.radians(a_deg)) * (gx - w / 2.0)).astype(np.float32)
    lim = max_shift_ratio * h
    peak = float(np.max(np.abs(dymap)))
    if peak > lim:
        dymap *= lim / peak
    my = (gy + dymap).astype(np.float32)
    out = cv2.remap(full, gx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, peak, lim


def main():
    work = cv2.imread(WORK, 0)
    full = cv2.imread(FULL, 0)
    rows = measure_table(work)
    print("measured bands (r, angle_deg, score, ink):")
    for r, a, s, ink in rows:
        print("  r=%.3f  a=%+.2f  score=%.4f  ink=%.3f" % (r, a, s, ink))
    tab = smooth_fit(rows)
    if tab is None:
        print("gate rejected: no monotone lower-page tilt table")
        return
    print("angle table (r -> deg):")
    for rr, aa in zip(*tab):
        print("  r=%.3f -> %+.2f deg" % (rr, aa))
    print("interpolated table:")
    for rr in np.arange(0.1, 1.01, 0.1):
        print("  r=%.2f -> %+.2f deg" % (rr, eval_table(tab, rr)))

    fixed, peak, lim = apply_field(full, tab)
    print("max source shift %.1f px (limit %.1f)" % (peak, lim))

    # 验证：全分辨率上同样分带扫描（放大带高以匹配语义）
    def full_table(img, tag):
        h = img.shape[0]
        tab = []
        for y0 in range(int(h * 0.55), h - int(h * 0.10) + 1, int(h * 0.05)):
            m = band_angle(img, y0, y0 + int(h * 0.10))
            if m:
                tab.append(m[0])
        print(tag, "bands:", ["%+.2f" % a for a in tab])
        return tab
    a0 = full_table(full, "before")
    a1 = full_table(fixed, "after ")

    # A/B 拼图：原图 / 修复 / 差值（下半页）
    y0, y1 = int(full.shape[0] * 0.60), full.shape[0]
    crop0 = full[y0:y1, :]
    crop1 = fixed[y0:y1, :]
    diff = cv2.absdiff(crop0, crop1)
    scale = 900.0 / crop0.shape[1]
    def rs(im):
        return cv2.resize(im, (900, int(im.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    montage = np.vstack([rs(crop0), rs(crop1), rs(diff)])
    cv2.imwrite(OUT, montage)
    cv2.imwrite(os.path.join(BASE, "splinefield_fixed.png"), fixed)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

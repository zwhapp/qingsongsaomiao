"""
逐行字符锚点三次曲线展平原型 v3（WPS 专利 CN201910330806.X 路线，纯离线）。

对应报告 6.3：先粗展平（V4 角度表），再逐行轻量细化。
关键修正（相对 v2）：
  - 用水平投影检测行中心（而非按字 y 聚类），避免弯曲处相邻行混在一起；
  - 每行在行带内取字顶锚点，x 限定正文区避开右侧装订暗块；
  - IRLS 前先剔除右端偏离 > 3.5*rms 的跳点（装订阴影误检）；
  - 每行基准 g 用拟合曲线在行中心的值，位移场按相邻行线性过渡并限幅。

验证：目标行字顶连线倾角、行内 rms、字形宽高比，与 OLD/V4/WPS 对比。
仅离线原型，未写 Kotlin、未打包；未达标即否决。
"""
import cv2
import numpy as np
import os

BASE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.join(BASE, "angtable4_angtable_p2_out.png")
OLD = os.path.join(BASE, "up2_up2_out.png")
WPS = os.path.join(BASE, "wps_pair_wps.jpg")
PREFIX = "lac3"

H_MIN, H_MAX = 40, 85
AR_MIN, AR_MAX = 0.35, 3.2
X0R, X1R = 0.05, 0.90      # 正文 x 区


def row_centers(gray):
    h, w = gray.shape
    x0, x1 = int(w * X0R), int(w * X1R)
    bw = (gray[:, x0:x1] < 160).astype(np.uint8)
    proj = bw.sum(axis=1).astype(np.float32)
    k = cv2.GaussianBlur(proj.reshape(-1, 1), (1, 31), 0).ravel()
    med = np.median(k)
    cand = [i for i in range(1, len(k) - 1)
            if k[i] >= k[i - 1] and k[i] > k[i + 1] and k[i] > med * 1.3]
    peaks = []
    for i in cand:
        if not peaks or i - peaks[-1] > 100:
            peaks.append(i)
        elif k[i] > k[peaks[-1]]:
            peaks[-1] = i
    return peaks


def anchors_in_band(gray, y0, y1, thr=160):
    bw = cv2.threshold(gray[y0:y1, :], thr, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw)
    out = []
    w = gray.shape[1]
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        cx = x + ww / 2.0
        if not (w * X0R <= cx <= w * X1R):
            continue
        if area < 25 or hh <= 0:
            continue
        if not (AR_MIN <= ww / hh <= AR_MAX):
            continue
        if not (H_MIN <= hh <= H_MAX):
            continue
        out.append((cx, y + 0.06 * hh + y0, y + hh + y0, hh))
    return out


def fit_robust(xs, ys, xc, deg=3):
    """先普通三次拟合，剔除偏离>3.5*rms的跳点，再 IRLS 一次。"""
    x = np.asarray(xs) - xc
    y = np.asarray(ys)
    if len(x) < 5:
        deg = max(1, len(x) - 1)
    A = np.vander(x, deg + 1, increasing=True)
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    r = y - A @ c
    rms0 = np.sqrt((r ** 2).mean()) + 1e-6
    keep = np.abs(r) < 3.5 * rms0
    if keep.sum() >= 6:
        A, x, y = A[keep], x[keep], y[keep]
    w = np.ones(len(x))
    for _ in range(5):
        r = y - A @ c
        mad = np.median(np.abs(r - np.median(r))) + 1e-6
        u = np.clip(r / (1.4826 * mad), -2.5, 2.5)
        w = np.sqrt(np.clip(1.0 / np.maximum(np.abs(u), 1e-3), 0.25, 1.0))
        c = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    r = y - A @ c
    return c, float(np.sqrt((r ** 2).mean())), int(keep.sum())


def polyval(c, x):
    return sum(ci * x ** i for i, ci in enumerate(c))


def build_field(shape, centers, rows_anchors, max_shift=70.0):
    h, w = shape
    fitted = []
    for cy, anch in zip(centers, rows_anchors):
        if len(anch) < 8:
            continue
        xs = np.array([p[0] for p in anch]); ys = np.array([p[1] for p in anch])
        xc = float(np.median(xs))
        c, rms, nk = fit_robust(xs, ys, xc)
        if rms > 12:      # 拟合太差的行不参与，避免污染场
            continue
        g = float(polyval(c, cy - xc))
        fitted.append(dict(cy=cy, xc=xc, coef=c, g=g, rms=rms, n=nk))
    fitted.sort(key=lambda d: d["cy"])
    cys = np.array([d["cy"] for d in fitted])

    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    delta = np.zeros((h, w), np.float32)
    for d in fitted:
        f = polyval(d["coef"], gx - d["xc"])
        dev = np.clip(f - d["g"], -max_shift, max_shift)
        j = int(np.searchsorted(cys, d["cy"]))
        lo = cys[j - 1] if j > 0 else d["cy"] - 65
        hi = cys[j + 1] if j + 1 < len(cys) else d["cy"] + 65
        ylo, yhi = max(0, lo), min(h - 1, hi)
        if yhi <= ylo:
            continue
        wgt = np.where(gy <= d["cy"],
                       (gy - ylo) / max(1.0, d["cy"] - ylo),
                       (yhi - gy) / max(1.0, yhi - d["cy"]))
        wgt = np.clip(wgt, 0, 1) * (gy >= ylo) * (gy <= yhi)
        delta += dev * wgt
    peak = float(np.max(np.abs(delta)))
    if peak > max_shift:
        delta *= max_shift / peak
    return gy + delta, delta, fitted


def line_metric(img, cy, half=55, thr=160):
    a = anchors_in_band(img, cy - half, cy + half, thr)
    if len(a) < 8:
        return None
    xs = np.array([p[0] for p in a]); ys = np.array([p[1] for p in a])
    o = np.argsort(xs); xs, ys = xs[o], ys[o]
    lo = xs.min() + 0.05 * (xs.max() - xs.min())
    hi = xs.max() - 0.05 * (xs.max() - xs.min())
    m = (xs >= lo) & (xs <= hi); xs, ys = xs[m], ys[m]
    if len(xs) < 6:
        return None
    A = np.vstack([xs, np.ones_like(xs)]).T
    c = np.linalg.lstsq(A, ys, rcond=None)[0]
    r = ys - A @ c
    q = np.polyfit(xs - np.median(xs), ys, 2)[0]
    return (float(np.degrees(np.arctan(c[0]))), float(np.sqrt((r ** 2).mean())),
            len(xs), float(q))


def main():
    old = cv2.imread(OLD, 0); v4 = cv2.imread(V4, 0); wps = cv2.imread(WPS, 0)
    centers = row_centers(v4)
    print("row centers:", centers)
    rows_anchors = [anchors_in_band(v4, c - 55, c + 55) for c in centers]
    for c, a in zip(centers, rows_anchors):
        if len(a) >= 8:
            xs = np.array([p[0] for p in a]); ys = np.array([p[1] for p in a])
            cc, rms, nk = fit_robust(xs, ys, float(np.median(xs)))
            print(" cy=%4d n=%2d rms=%.2f cub=%+.2e quad=%+.5f slope=%+.3f kept=%d"
                  % (c, len(a), rms, cc[-1], cc[2], cc[1], nk))
        else:
            print(" cy=%4d n=%d (skip)" % (c, len(a)))

    my, delta, fitted = build_field(v4.shape, centers, rows_anchors)
    gx = np.broadcast_to(np.arange(v4.shape[1], dtype=np.float32), v4.shape)
    fixed = cv2.remap(v4, gx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    print("delta peak=%.1f p95=%.1f" % (np.max(np.abs(delta)), np.percentile(np.abs(delta), 95)))

    # 目标行：cy=3209（图内“凡人为善”行）
    target = 3209
    print("\n== 目标行(投影中心 cy≈%d) 字顶连线 ==" % target)
    bands = [("OLD", old, target - 90), ("V4", v4, target), ("NEW", fixed, target)]
    for tag, img, cy in bands:
        r = line_metric(img, cy)
        print(" %s: %s" % (tag, "ang=%+.2f rms=%.2f n=%d quad=%.2e" % r if r else "none"))
    # WPS 对应行（人工给 cy）
    for cyw in [1600, 1610, 1620]:
        r = line_metric(wps, cyw, half=45)
        if r and r[2] >= 10:
            print(" WPS cy=%d: ang=%+.2f rms=%.2f n=%d quad=%.2e" % ((cyw,) + r))

    def crop_rs(img, r0, r1, tw=900):
        c = img[int(img.shape[0] * r0):int(img.shape[0] * r1), :]
        return cv2.resize(c, (tw, int(c.shape[0] * tw / c.shape[1])), interpolation=cv2.INTER_AREA)
    ab = np.vstack([crop_rs(old, .62, 1), crop_rs(v4, .62, 1),
                    crop_rs(fixed, .62, 1), crop_rs(wps, .62, 1)])
    cv2.imwrite(os.path.join(BASE, PREFIX + "_lower_ab.png"), ab)
    cv2.imwrite(os.path.join(BASE, PREFIX + "_fixed.png"), fixed)

    zooms = []
    for tag, img, cy, half in [("OLD", old, target - 90, 70), ("V4", v4, target, 70),
                               ("NEW", fixed, target, 70), ("WPS", wps, 1610, 55)]:
        c = img[cy - half:cy + half, :]
        c = cv2.resize(c, (1200, int(c.shape[0] * 1200 / c.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.putText(c, tag, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 128, 2)
        zooms.append(c)
    zh = max(z.shape[0] for z in zooms)
    zc = np.full((zh, 4800), 255, np.uint8); x = 0
    for z in zooms:
        zc[0:z.shape[0], x:x + 1200] = z; x += 1200
    cv2.imwrite(os.path.join(BASE, PREFIX + "_targetline_ab.png"), zc)
    print("wrote", PREFIX + "_lower_ab.png")


if __name__ == "__main__":
    main()

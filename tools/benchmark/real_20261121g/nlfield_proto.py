#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下半页非线性残余场离线原型（先量化验证，再写 Kotlin）。

发现（2026-11-21）：全页线性梯度场 s0+s1*r 应用后，上半页单字行斜率≈0，
但残余呈二次形状：中间(y≈0.45)≈0、上端+0.015、下端-0.03~-0.055，
而 WPS 全页≈0。线性场只压了斜率的一次梯度，够不着二次残余。

本原型：
1) 复刻 Kotlin glyphSlopesK 的单字连通域口径测斜率；
2) 对原始 dwgray 单字斜率做 线性 vs 二次 稳健拟合；
3) 施加剪切场 dy=s(r)*(x-w/2)（与 applyLineTwist 同号），重测斜率；
4) 对比两种场应用后输出的下半页残余 + 肉眼对比图。

拟合域铁律：自变量统一用归一化 r=y/(h-1)，与 remap 采样域一致。
"""
import cv2, numpy as np, os
D = os.path.dirname(os.path.abspath(__file__))


def glyph_slopes(gray):
    """复刻 glyphSlopesK：Otsu + 连通域筛字块 + y 聚类成行 + 字中心拟合斜率。"""
    h, w = gray.shape
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bw, 8)
    gx, gy = [], []
    for i in range(1, n):
        x, y, bwI, bh, area = stats[i]
        if bh <= 0:
            continue
        ar = bwI / bh
        if area < 8 or ar < 0.35 or ar > 3.0:
            continue
        if bh < 5 or bh > 30:
            continue
        if y <= h * 0.05 or y + bh >= h * 0.98:
            continue
        gx.append(cent[i][0]); gy.append(cent[i][1])
    if len(gx) < 20:
        return []
    order = np.argsort(gy)
    xs = np.array(gx)[order]; ys = np.array(gy)[order]
    groups, start = [], 0
    for k in range(1, len(ys)):
        if ys[k] - ys[k - 1] > 8.0:
            groups.append(np.arange(start, k)); start = k
    groups.append(np.arange(start, len(ys)))
    out = []
    for g in groups:
        if len(g) < 8:
            continue
        xx, yy = xs[g], ys[g]
        if xx.max() - xx.min() < w * 0.32:
            continue
        A = np.vstack([xx, np.ones(len(xx))]).T
        k, c = np.linalg.lstsq(A, yy, rcond=None)[0]
        out.append((yy.mean() / (h - 1.0), k))
    return sorted(out)


def robust_polyfit(r, s, deg, iters=2):
    """稳健多项式拟合：迭代剔除 |残差|>2.5*median 的离群行。"""
    keep = np.ones(len(r), bool)
    co = np.polyfit(r, s, deg)
    for _ in range(iters):
        resid = np.abs(s - np.polyval(co, r))
        med = np.median(resid)
        keep = resid < max(med * 2.5, 0.006)
        if keep.sum() < deg + 3:
            break
        co = np.polyfit(np.array(r)[keep], np.array(s)[keep], deg)
    return co, keep


def apply_field(gray, co):
    """dy = s(r)*(x-w/2)，s(r)=polyval(co, r)，与 applyLineTwist 同号。"""
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    # 逐次项累加，避免大数
    s = np.zeros((h, w), np.float32)
    for p in co:
        s = s * r + np.float32(p)
    dy = s * (xx - w / 2.0)
    cap = h * 0.06
    dy = np.clip(dy, -cap, cap)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), s


def report(tag, slopes):
    low = [(y, s) for y, s in slopes if y > 0.55]
    up = [(y, s) for y, s in slopes if 0.15 < y < 0.5]
    medlow = np.median([abs(s) for _, s in low]) if low else 0
    medup = np.median([abs(s) for _, s in up]) if up else 0
    print(f'\n[{tag}] glyph行={len(slopes)} 上半|slope|中位={medup:.4f} 下半|slope|中位={medlow:.4f}')
    for y, s in slopes:
        mark = ' <<<' if y > 0.55 and abs(s) > 0.015 else ''
        print(f'  y={y:.3f} slope={s:+.4f}{mark}')


def main():
    gray = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), 0)
    h, w = gray.shape
    gl = glyph_slopes(gray)
    r = np.array([x[0] for x in gl]); s = np.array([x[1] for x in gl])
    good = np.abs(s) < 0.5
    r, s = r[good], s[good]
    report('原始 dwgray', gl)

    co1, k1 = robust_polyfit(r, s, 1)
    co2, k2 = robust_polyfit(r, s, 2)
    print(f'\n线性拟合(y归一化): {np.round(co1,4)} 保留{k1.sum()}/{len(k1)}')
    print(f'二次拟合(y归一化): {np.round(co2,4)} 保留{k2.sum()}/{len(k2)}')

    out1, _ = apply_field(gray, np.poly1d(co1))
    out2, fld2 = apply_field(gray, co2)
    report('线性场 applied', glyph_slopes(out1))
    report('二次场 applied', glyph_slopes(out2))

    # 场形状：看 s(r) 在几个 r 的值（应是斜率补偿量）
    print('\n二次场 s(r) 抽样:')
    for rr in [0.15, 0.3, 0.45, 0.6, 0.75, 0.9]:
        print(f'  r={rr:.2f} s={np.polyval(co2, rr):+.4f}')

    cv2.imwrite(os.path.join(D, 'nl_out_linear.png'), out1)
    cv2.imwrite(os.path.join(D, 'nl_out_quad.png'), out2)

    # 下半页肉眼对比：原始 | 线性场 | 二次场 | WPS
    wps = cv2.imread(os.path.join(D, 'wps_work.png'), 0)
    wps = cv2.resize(wps, (w, h), interpolation=cv2.INTER_AREA)
    ya, W = int(h * 0.55), 560
    def crop(x):
        return cv2.resize(x[ya:, :], (W, int((h - ya) * W / w)), interpolation=cv2.INTER_AREA)
    panels = [crop(x) for x in [gray, out1, out2, wps]]
    Hs = panels[0].shape[0]
    sep = np.full((Hs, 8), 160, np.uint8)
    cmp = panels[0]
    for p in panels[1:]:
        cmp = np.hstack([cmp, sep, p])
    cv2.imwrite(os.path.join(D, 'nl_compare_lower.png'), cmp)
    print('\nsaved nl_compare_lower.png [原始|线性|二次|WPS]')


if __name__ == '__main__':
    main()

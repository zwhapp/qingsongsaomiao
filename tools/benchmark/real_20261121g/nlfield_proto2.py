#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""原型2：按实测单字斜率点做保形插值场（非全局多项式），专攻下半页残余。

原型1结论：线性/二次全局场都拉不平下半页（残余中位 0.016~0.018），
因下半页斜率非单调（-0.06 / -0.019 / -0.095 交替）。
本原型用实测斜率点直接插值成 s(r) 逐行补偿，少量离群剔除 + 平滑。
铁律：自变量归一化 r=y/(h-1)，与 remap 同域。
"""
import cv2, numpy as np, os
from nlfield_proto import glyph_slopes, report, apply_field

D = os.path.dirname(os.path.abspath(__file__))


def build_field(slopes, h, mode='interp', robust=True):
    """从实测 (r,slope) 构造逐行 s(r)（补偿量=实测斜率）。"""
    r = np.array([x[0] for x in slopes]); s = np.array([x[1] for x in slopes])
    good = np.abs(s) < 0.5
    r, s = r[good], s[good]
    order = np.argsort(r); r, s = r[order], s[order]
    rr = np.arange(h, dtype=np.float64) / (h - 1.0)

    if mode == 'linear':
        co = np.polyfit(r, s, 1)
        return np.polyval(co, rr), ('linear', co)
    if mode == 'quad':
        co = np.polyfit(r, s, 2)
        return np.polyval(co, rr), ('quad', co)

    # interp: 保形分段线性插值（PCHIP 风格，单调处不越界）。用 numpy interp 即可，
    # 但先做一次中值滤波压掉单点噪声（如 y≈0.72 的异常正跳变）。
    # 构建锚点：每个实测点
    if robust:
        # 单点孤立离群：若与前后邻居符号相反且幅值跳变>0.04，替换为邻居均值
        ss = s.copy()
        for i in range(1, len(ss) - 1):
            if (ss[i] * ss[i-1] < 0) and abs(ss[i] - ss[i-1]) > 0.04 and abs(ss[i] - ss[i+1]) > 0.04:
                ss[i] = (ss[i-1] + ss[i+1]) / 2
        s = ss
    field = np.interp(rr, r, s)
    # 上/下边界外推用端点值
    return field, ('interp', (r, s))


def main():
    gray = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), 0)
    h, w = gray.shape
    gl = glyph_slopes(gray)

    variants = {}
    for mode in ['linear', 'quad', 'interp']:
        fld, info = build_field(gl, h, mode)
        # 施加：dy = -s(r)*(x-w/2)?? 需与 Kotlin applyLineTwist 同号：
        # ty = y + ts*(x-w/2)，dst(x,y)=src(x, y+ts*(x-w/2))，
        # 故 src 的斜率 k_src 在 dst 变成 k_src - ts；要抵消 k_src 需 ts = k_src。
        # apply_field 里 mapy = yy + s*(x-w/2) 用 ts=s，正好 idx。s=实测斜率。
        # 直接复用 apply_field 但传入逐行场：写个 apply_field_arr。
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dy = fld[:, None] * (xx - w / 2.0)
        cap = h * 0.06
        dy = np.clip(dy, -cap, cap)
        mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
        out = cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        variants[mode] = (out, fld, info)
        report(f'{mode} 场 applied', glyph_slopes(out))
        print(f'  {mode} 场抽样 r=0.2/0.5/0.8/0.95:',
              [round(float(fld[int(rr*(h-1))]), 4) for rr in [0.2, 0.5, 0.8, 0.95]])

    # 肉眼看：原始 | interp | WPS
    wps = cv2.imread(os.path.join(D, 'wps_work.png'), 0)
    wps = cv2.resize(wps, (w, h), interpolation=cv2.INTER_AREA)
    ya, W = int(h * 0.55), 700
    def crop(x):
        c = x[ya:, :]
        return cv2.resize(c, (W, int(c.shape[0] * W / c.shape[1])), interpolation=cv2.INTER_CUBIC)
    panels = [crop(gray), crop(variants['interp'][0]), crop(wps)]
    Hs = max(p.shape[0] for p in panels)
    sep = np.full((Hs, 10), 200, np.uint8)
    def pad(x):
        o = np.full((Hs, x.shape[1]), 255, np.uint8); o[:x.shape[0]] = x; return o
    panels = [pad(p) for p in panels]
    cmp = panels[0]
    for p in panels[1:]:
        cmp = np.hstack([cmp, sep, p])
    cv2.imwrite(os.path.join(D, 'nl2_compare_lower.png'), cmp)
    cv2.imwrite(os.path.join(D, 'nl2_out_interp.png'), variants['interp'][0])
    print('\nsaved nl2_compare_lower.png [原始|插值场|WPS]')


if __name__ == '__main__':
    main()

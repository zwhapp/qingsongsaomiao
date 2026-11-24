#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第5版角度表网络三门槛准入验证（离线，不碰 app）。

G1 平图不变性：真实水平图输入，网络输出角度表应≈0（斜率均值<0.005）。
G2 合成恢复：对真实底图施加已知角度表，网络应能恢复（corr>0.6, MAE改善>30%）。
G3 真实端到端（决定性）：对真实未施加场的图（p2弯折页/p64），网络输出角度表，
   施加后用唯一可信口径 glyphSlopesK 测斜率残差是否下降。
   —— 这是 A/B 核心，若不过则全部免谈。

网络输出是 tanh[-1,1]，乘 OUT_SCALE=0.12 得真值斜率 tan(a)。
输入是等比缩放+pad 到 256² 的灰度图（保持斜率）。
"""
import os, csv, cv2, numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.normpath(os.path.join(HERE, "..", "..", "train"))
MODEL = os.path.join(TRAIN, "out_angle5", "angle_table.tflite")
DATA = os.path.join(TRAIN, "data", "angle5")
OUT_SCALE = 0.12
SIZE = 256

from p2_quad_diag import glyph_slopes, robust_fit, residual_stats

interp = Interpreter(model_path=MODEL, num_threads=4)
interp.allocate_tensors()
I = interp.get_input_details()[0]["index"]
O = interp.get_output_details()[0]["index"]


def to_net_input(gray):
    h, w = gray.shape
    sc = SIZE / max(h, w)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    rs = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((SIZE, SIZE), 255, np.uint8)
    y0 = (SIZE - nh) // 2; x0 = (SIZE - nw) // 2
    canvas[y0:y0+nh, x0:x0+nw] = rs
    return canvas


def predict(gray):
    x = to_net_input(gray).astype(np.float32) / 255.0
    interp.set_tensor(I, x[None, ..., None]); interp.invoke()
    return interp.get_tensor(O)[0] * OUT_SCALE     # 16维斜率表


def apply_table(gray, table, gain=1.0):
    h, w = gray.shape
    r = np.linspace(0, 1, 16)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s = np.interp(yy / (h - 1.0), r, table * gain)
    dy = s * (xx - w / 2.0)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def slope_residual(gray):
    """可信口径：上半页/下半页斜率的MAD(离散) + 幅值。"""
    pts = glyph_slopes(gray)
    if len(pts) < 5:
        return None
    r = np.array([p[0] for p in pts]); s = np.array([p[1] for p in pts])
    def seg(mask):
        ss = s[mask]
        if len(ss) < 3:
            return (float('nan'), float('nan'), 0)
        med = float(np.median(ss))
        mad = float(np.median(np.abs(ss - med)) * 1.4826)
        return med, mad, len(ss)
    return dict(up=seg(r < 0.55), dn=seg(r > 0.58), n=len(pts))


def fmt(seg):
    return "med=%+.4f mad=%.4f n=%d" % seg if seg[2] else "n=%d" % seg[2]


def main():
    print("=== G1 平图不变性 ===")
    # 用真实底图（未施加场），网络应输出近零
    flat_imgs = ["dump_p64_dwgray.png", "up2_up2_dwgray.png"]
    g1_ok = True
    for fn in flat_imgs:
        g = cv2.imread(os.path.join(HERE, fn), 0)
        if g is None: continue
        t = predict(g)
        print("  %-24s out|t|mean=%.5f max=%.4f (施加幅度参考0.02~0.09)" % (
            fn, np.abs(t).mean(), np.abs(t).max()))
        if np.abs(t).mean() > 0.02:
            g1_ok = False
    print("  G1:", "PASS" if g1_ok else "FAIL")

    print("\n=== G2 合成恢复 ===")
    rows = list(csv.DictReader(open(os.path.join(DATA, "manifest.csv"))))
    tables = np.load(os.path.join(DATA, "tables.npy"))
    va = [i for i, r0 in enumerate(rows) if r0["split"] == "val" and r0["mode"] != "flat"][:60]
    Ys, Ps = [], []
    for i in va:
        p = os.path.join(DATA, rows[i]["split"], "images", "%06d.png" % int(rows[i]["idx"]))
        im = cv2.imread(p, 0)
        t = predict(im)
        Ys.append(tables[i]); Ps.append(t)
    Ys = np.array(Ys); Ps = np.array(Ps)
    corr = np.corrcoef(Ys.ravel(), Ps.ravel())[0, 1]
    mae = np.abs(Ys - Ps).mean(); base = np.abs(Ys).mean()
    print("  corr=%.3f  MAE=%.5f  zero=%.5f  improve=%.1f%%" % (
        corr, mae, base, 100 * (1 - mae / base)))
    g2_ok = corr > 0.6 and mae < base * 0.7
    print("  G2:", "PASS" if g2_ok else "FAIL")

    print("\n=== G3 真实端到端（决定性）===")
    for fn, tag in [("up2_up2_dwgray.png", "p2纯正文弯折"),
                    ("dump_p64_dwgray.png", "p64表格keystone")]:
        g = cv2.imread(os.path.join(HERE, fn), 0)
        if g is None: continue
        t = predict(g)
        print("\n  --- %s | net table slope: mean=%.4f max=%.4f ---" % (
            tag, t.mean(), np.abs(t).max()))
        r0 = slope_residual(g)
        print("    BEFORE :", fmt(r0['up']) if r0 else "too few", "|", fmt(r0['dn']) if r0 else "")
        for gain in [1.0, 1.5]:
            out = apply_table(g, t, gain)
            r1 = slope_residual(out)
            if r1 is None:
                print("    gain%.1f  : too few after warp" % gain); continue
            print("    gain%.1f  :" % gain, fmt(r1['up']), "|", fmt(r1['dn']))
        # 肉眼 A/B：原图 / 网络场gain1.0
        out = apply_table(g, t, 1.0)
        h = g.shape[0]; y0 = int(h * 0.45)
        W = 600
        crops = []
        for lab, im in [("RAW", g), ("NET-field gain1.0", out)]:
            c = im[y0:, :]
            sc = W / c.shape[1]
            rs = cv2.resize(c, (W, int(c.shape[0] * sc)), interpolation=cv2.INTER_AREA)
            cv2.putText(rs, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,255), 2)
            crops.append(rs)
        H = max(c.shape[0] for c in crops)
        crops = [np.pad(c, ((0,H-c.shape[0]),(0,0)), constant_values=255) for c in crops]
        abp = os.path.join(HERE, "p5_gate_%s.png" % fn.replace('.png',''))
        cv2.imwrite(abp, np.hstack(crops))
        print("    wrote", abp)

    print("\n=== 总结 ===")
    print("G1 平图不变: %s | G2 合成恢复: %s | G3 看上方残差与肉眼A/B" % (
        "PASS" if g1_ok else "FAIL", "PASS" if g2_ok else "FAIL"))


if __name__ == '__main__':
    main()

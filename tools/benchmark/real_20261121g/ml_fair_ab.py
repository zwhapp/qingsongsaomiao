#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""公平 A/B：同一 Sauvola 参数，只比较"展平"这一步的两种结果。
  A = app 展平后的彩色 preenh（app warp+端正+裁边+dewarpByLines，未二值化）
  B = ML 全链路去弯曲+warp 后的彩图（proto_warped.jpg）
两者都过 sauvola(51,0.2) -> 唯一变量是展平算法。
再各自做行带斜率测量作为客观辅证（但以肉眼为准）。
"""
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def sauvola(gray, win=51, k=0.2, R=128):
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, cv2.CV_32F, (win, win), normalize=True)
    mean2 = cv2.boxFilter(g*g, cv2.CV_32F, (win, win), normalize=True)
    std = np.sqrt(np.maximum(mean2 - mean*mean, 0))
    thr = mean * (1 + k * (std / R - 1))
    return ((gray > thr).astype(np.uint8)) * 255


def stack(rows, labels, path, tile_w=560):
    cr = []
    for imgs in rows:
        line = []
        for im in imgs:
            if im.ndim == 2:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            line.append(cv2.resize(im, (tile_w, int(im.shape[0]*tile_w/im.shape[1])),
                                   interpolation=cv2.INTER_AREA))
        hh = max(r.shape[0] for r in line)
        c = np.full((hh, tile_w*len(line), 3), 255, np.uint8)
        for j, r in enumerate(line):
            c[:r.shape[0], j*tile_w:(j+1)*tile_w] = r
        cr.append(c)
    W = max(r.shape[1] for r in cr)
    H = 34*len(cr) + sum(r.shape[0] for r in cr)
    out = np.full((H, W, 3), 245, np.uint8); y = 0
    for k, r in enumerate(cr):
        cv2.putText(out, labels[k], (10, y+24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (20,20,20), 2, cv2.LINE_AA); y += 34
        out[y:y+r.shape[0], :r.shape[1]] = r; y += r.shape[0]
    cv2.imwrite(path, out); print("wrote", path)


def row_baseline_sag(bw):
    """行带基线：投影找行，每行取墨迹x重心随x的二次项(曲率)，返回下半页中值。"""
    inv = (bw < 128).astype(np.uint8)
    proj = inv.sum(axis=1)
    # 找行带
    thr = proj.max() * 0.15
    bands = []; inb = False
    for i, v in enumerate(proj):
        if v > thr and not inb: s = i; inb = True
        elif v <= thr and inb:
            if i - s >= 6: bands.append((s, i))
            inb = False
    res = []
    h, w = inv.shape
    for (y0, y1) in bands:
        if y0 < h * 0.5: continue
        band = inv[y0:y1, :]
        col = band.sum(axis=0)
        # 按 x 分 8 段取加权 y 重心
        seg = 8; xs = []; ys = []
        for j in range(seg):
            x0 = j*w//seg; x1 = (j+1)*w//seg
            cc = col[x0:x1]
            if cc.sum() < 3: continue
            local = band[:, x0:x1]
            yy = (np.arange(y0, y1) * local.sum(axis=1)).sum() / local.sum()
            xs.append((x0+x1)/2/w); ys.append(yy)
        if len(xs) < 6: continue
        c = np.polyfit(xs, ys, 2)[0]  # 二次项=弧度(像素)
        res.append(c)
    return np.median(res) if res else float('nan'), len(res)


def main():
    pre = cv2.imread(os.path.join(HERE, "up2_up2_preenh.png"))      # app 展平后彩图
    mlw = cv2.imread(os.path.join(HERE, "proto_warped.jpg"))        # ML 展平+warp 彩图
    print("pre", pre.shape, "ml", mlw.shape)
    # 统一尺寸便于同口径测量
    mlw = cv2.resize(mlw, (pre.shape[1], pre.shape[0]), interpolation=cv2.INTER_AREA)

    bw_pre = sauvola(cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY))
    bw_ml = sauvola(cv2.cvtColor(mlw, cv2.COLOR_BGR2GRAY))
    cv2.imwrite(os.path.join(HERE, "fair_app_bw.png"), bw_pre)
    cv2.imwrite(os.path.join(HERE, "fair_ml_bw.png"), bw_ml)

    sag_a, na = row_baseline_sag(bw_pre)
    sag_b, nb = row_baseline_sag(bw_ml)
    print("app sag %.2f (n=%d) | ML sag %.2f (n=%d)" % (sag_a, na, sag_b, nb))

    stack([(bw_pre, bw_ml)],
          ["APP flattened | ML flattened (same Sauvola 51/0.2)"],
          os.path.join(HERE, "ml_fair_ab.png"), tile_w=700)

    # 下半页放大
    def crop(im): return im[int(im.shape[0]*0.5):, :]
    stack([(crop(bw_pre), crop(bw_ml))],
          ["LOWER: APP | ML (same Sauvola)"],
          os.path.join(HERE, "ml_fair_lower.png"), tile_w=760)
    print("DONE")


if __name__ == "__main__":
    main()

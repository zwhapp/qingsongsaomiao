#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量尺台：合成已知弯曲形变 -> 校准口径 + 测算法恢复能力。

核心思想（治本）：过去几轮都在"真实弯曲照片"上猜弧度，口径(行带sag/单字c2/Hough)
互相矛盾、无法可信。反过来做——拿一张已知平整的图，施加**已知的**弯曲场，
真值完全已知。任何算法处理后直接与真值比，不再依赖被污染的口径。

产出：
  1. calib_synth_*.png : 合成弯曲图(肉眼确认形变合理)
  2. 口径校准表 : 行带sag读数 vs 真值幅度(判断口径是否可信)
  3. ML恢复残差 : DewarpNet 对已知形变的恢复能力(角点残差, 几何真值)
  4. calib_ab.png : 平整原图 / 合成弯曲 / ML恢复 三列肉眼对比
"""
import os
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))
it = Interpreter(model_path=os.path.join(HERE, "ml_models", "dewarp.tflite"), num_threads=4)
it.allocate_tensors()
I = it.get_input_details()[0]["index"]
O = it.get_output_details()[0]["index"]
IN = 256


def get_flow(bgr):
    small = cv2.resize(bgr, (IN, IN), interpolation=cv2.INTER_AREA)
    x = np.expand_dims(small.transpose(2, 0, 1).astype(np.float32) / 255.0, 0).copy()
    it.set_tensor(I, x); it.invoke()
    return it.get_tensor(O)[0]


def remap_full(bgr, flow, interp=cv2.INTER_CUBIC):
    h, w = bgr.shape[:2]
    fx = cv2.resize(flow[0], (w, h), interpolation=cv2.INTER_CUBIC)
    fy = cv2.resize(flow[1], (w, h), interpolation=cv2.INTER_CUBIC)
    mx = ((fx + 1) * 0.5 * (w - 1)).astype(np.float32)
    my = ((fy + 1) * 0.5 * (h - 1)).astype(np.float32)
    return cv2.remap(bgr, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)


def apply_bowl(bgr, amp, mode="bowl"):
    """施加已知弯曲场。返回 (warped, map_y_delta)。
    bowl: dy = amp * (2x/w - 1)^2  两侧低、中间高(或反)
    tilt: dy = amp * (x/w)         线性斜坡
    """
    h, w = bgr.shape[:2]
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = 2 * gx / (w - 1) - 1
    if mode == "bowl":
        dy = amp * xn * xn
    elif mode == "tilt":
        dy = amp * (gx / (w - 1))
    else:
        raise ValueError(mode)
    mx = gx.copy()
    my = gy - dy           # backward map: 目标(x,y)取源(x, y-dy)
    warped = cv2.remap(bgr, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return warped, dy


def sauvola(gray, win=51, k=0.2, R=128):
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, cv2.CV_32F, (win, win), normalize=True)
    mean2 = cv2.boxFilter(g*g, cv2.CV_32F, (win, win), normalize=True)
    std = np.sqrt(np.maximum(mean2 - mean*mean, 0))
    thr = mean * (1 + k * (std / R - 1))
    return ((gray > thr).astype(np.uint8)) * 255


def band_sag(bw):
    """行带投影口径：每行墨迹x重心随x的二次项中值。这就是被质疑的口径。"""
    inv = (bw < 128).astype(np.uint8)
    proj = inv.sum(axis=1)
    thr = proj.max() * 0.15
    bands = []; inb = False
    for i, v in enumerate(proj):
        if v > thr and not inb: s = i; inb = True
        elif v <= thr and inb:
            if i - s >= 6: bands.append((s, i))
            inb = False
    res = []; h, w = inv.shape; seg = 8
    for (y0, y1) in bands:
        xs = []; ys = []
        for j in range(seg):
            x0 = j*w//seg; x1 = (j+1)*w//seg
            local = inv[y0:y1, x0:x1]
            if local.sum() < 3: continue
            yy = (np.arange(y0, y1) * local.sum(axis=1)).sum() / local.sum()
            xs.append((x0+x1)/2/w); ys.append(yy)
        if len(xs) >= 6:
            res.append(np.polyfit(xs, ys, 2)[0])
    return np.median(res) if res else float("nan"), len(res)


def feature_residual(base_bw, test_bw):
    """几何真值口径：在平整图上取角点，看在test图上的纵向位移残差。
    用LK光流从test追回base，取位移中值。不受二值化/光照影响。"""
    p0 = cv2.goodFeaturesToTrack(base_bw, 200, 0.01, 12)
    if p0 is None: return float("nan"), 0
    # 只取页面中部的点，避开边缘
    h, w = base_bw.shape
    p0 = np.array([p for p in p0[:, 0, :] if w*0.1 < p[0] < w*0.9 and h*0.1 < p[1] < h*0.9])
    if len(p0) < 10: return float("nan"), 0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(test_bw, base_bw, p0.astype(np.float32), None,
                                          winSize=(31,31), maxLevel=3)
    if p1 is None: return float("nan"), 0
    ok = st[:, 0] == 1
    d = (p1[ok][:, 1] - p0[ok][:, 1])
    return np.median(np.abs(d)), int(ok.sum())


def stack(rows, labels, path, tile_w=420):
    cr = []
    for imgs in rows:
        line = []
        for im in imgs:
            if im.ndim == 2: im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            line.append(cv2.resize(im, (tile_w, int(im.shape[0]*tile_w/im.shape[1])),
                                   interpolation=cv2.INTER_AREA))
        hh = max(r.shape[0] for r in line)
        c = np.full((hh, tile_w*len(line), 3), 255, np.uint8)
        for j, r in enumerate(line): c[:r.shape[0], j*tile_w:(j+1)*tile_w] = r
        cr.append(c)
    W = max(r.shape[1] for r in cr)
    H = 34*len(cr) + sum(r.shape[0] for r in cr)
    out = np.full((H, W, 3), 245, np.uint8); y = 0
    for k, r in enumerate(cr):
        cv2.putText(out, labels[k], (10, y+24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (20,20,20), 2, cv2.LINE_AA); y += 34
        out[y:y+r.shape[0], :r.shape[1]] = r; y += r.shape[0]
    cv2.imwrite(path, out); print("wrote", path)


def main():
    # base = app 现版彩色 preenh（已知接近平整）
    base = cv2.imread(os.path.join(HERE, "up2_up2_preenh.png"))
    if base is None: raise SystemExit("preenh missing")
    base_bw = sauvola(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY))
    sag0, n0 = band_sag(base_bw)
    print("base sag", round(sag0, 2), "n", n0)

    amps = [0, 20, 40, 80]
    rows = []; report = []
    for amp in amps:
        warp, dy = apply_bowl(base, amp, "bowl")
        warp_bw = sauvola(cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY))
        sag_w, nw = band_sag(warp_bw)
        res_w, nres = feature_residual(base_bw, warp_bw)
        # ML 恢复
        flow = get_flow(warp)
        rest = remap_full(warp, flow)
        rest_bw = sauvola(cv2.cvtColor(rest, cv2.COLOR_BGR2GRAY))
        sag_r, nr = band_sag(rest_bw)
        res_r, _ = feature_residual(base_bw, rest_bw)
        report.append((amp, sag_w, sag_r, res_w, res_r))
        print("amp=%3d | sag warp=%7.2f rest=%7.2f | featRes warp=%6.2f rest=%6.2f" % (
            amp, sag_w, sag_r, res_w, res_r))
        rows.append((base, warp, rest))

    print("\n=== 口径校准 ===")
    print("真值幅度 amp 与 行带sag 应单调对应；featureRes 应随amp增大而增大，ML恢复后应减小")
    for amp, sw, sr, rw, rr in report:
        print("  amp=%3d: sag %7.2f->%7.2f  feat %6.2f->%6.2f" % (amp, sw, sr, rw, rr))

    stack(rows, ["amp=0   : 平整 | 合成弯曲 | ML恢复",
                 "amp=20  : 平整 | 合成弯曲 | ML恢复",
                 "amp=40  : 平整 | 合成弯曲 | ML恢复",
                 "amp=80  : 平整 | 合成弯曲 | ML恢复"],
          os.path.join(HERE, "calib_ab.png"), tile_w=420)
    print("DONE")


if __name__ == "__main__":
    main()

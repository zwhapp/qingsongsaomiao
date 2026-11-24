#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""决定性实验：ML 场能否作用在 app 的 preenh 图(warp+端正+裁边后,增强前,彩色)上
拉平残留弧度？上一轮测的是最终二值化输出(纯黑白)->identity；本轮测彩色 preenh。

若 preenh 上 ML 场给出实质形变 -> 可直接嵌入管线步骤1.8后/增强前，全分辨率remap。
若仍 identity -> ML 必须前置到 warp 之前，需重做 quad 映射。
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


def stack(rows, labels, path, tile_w=560):
    cr = []
    for imgs in rows:
        line = [cv2.resize(im, (tile_w, int(im.shape[0]*tile_w/im.shape[1])),
                           interpolation=cv2.INTER_AREA) for im in imgs]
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
                    0.65, (20,20,20), 2, cv2.LINE_AA); y += 34
        out[y:y+r.shape[0], :r.shape[1]] = r; y += r.shape[0]
    cv2.imwrite(path, out); print("wrote", path)


def flow_stats(flow, tag):
    # 相对 identity 的偏离：identity 时 ch0≈2x/(w-1)-1, ch1≈2y/(h-1)-1
    n = flow.shape[1]
    gy, gx = np.mgrid[0:n, 0:n]
    idx = 2.0 * gx / (n - 1) - 1.0
    idy = 2.0 * gy / (n - 1) - 1.0
    dx = flow[0] - idx
    dy = flow[1] - idy
    print("%s: dev_x mean %.4f p95 %.4f max %.4f | dev_y mean %.4f p95 %.4f max %.4f" % (
        tag, np.abs(dx).mean(), np.percentile(np.abs(dx),95), np.abs(dx).max(),
        np.abs(dy).mean(), np.percentile(np.abs(dy),95), np.abs(dy).max()))


def main():
    pre = cv2.imread(os.path.join(HERE, "up2_up2_preenh.png"))
    raw = cv2.imread(os.path.join(HERE, "user_p2_rot.jpg"))
    print("preenh shape", pre.shape)

    f_pre = get_flow(pre)
    f_raw = get_flow(raw)
    flow_stats(f_pre, "on preenh (after app warp)")
    flow_stats(f_raw, "on RAW photo")

    ml_pre = remap_full(pre, f_pre)
    ml_raw = remap_full(raw, f_raw)

    def crop(im, f): return im[int(im.shape[0]*(1-f)):, :]

    # 用同样的灰度化口径拼图，肉眼可比
    stack([(crop(pre,0.5), crop(ml_pre,0.5))],
          ["app preenh LOWER | preenh -> ML flow (fullres)"],
          os.path.join(HERE, "ml_preenh_ab.png"), tile_w=700)
    print("DONE")


if __name__ == "__main__":
    main()

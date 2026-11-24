#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证假设：DewarpNet 的 flow 是低频场(128²够用), 模糊来自把图也缩到256。
正确做法 = 模型吃256估flow, 但 remap 作用在原始全分辨率图上 -> 几何好且清晰。

对比:
  col1 APP 现版输出(正立,清晰但弯曲未除)
  col2 ML-lowres : 256图 remap (旧做法,糊)
  col3 ML-hires  : 原分辨率 remap (新做法)
另出一张插值对比: LINEAR/CUBIC/LANCZOS。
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


def remap_full(bgr, flow, interp):
    h, w = bgr.shape[:2]
    fx = cv2.resize(flow[0], (w, h), interpolation=cv2.INTER_CUBIC)
    fy = cv2.resize(flow[1], (w, h), interpolation=cv2.INTER_CUBIC)
    mx = ((fx + 1) * 0.5 * (w - 1)).astype(np.float32)
    my = ((fy + 1) * 0.5 * (h - 1)).astype(np.float32)
    return cv2.remap(bgr, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)


def stack(rows, labels, path, tile_w=560):
    cv_rows = []
    for imgs in rows:
        line = [cv2.resize(im, (tile_w, int(im.shape[0]*tile_w/im.shape[1])),
                           interpolation=cv2.INTER_AREA) for im in imgs]
        hh = max(r.shape[0] for r in line)
        c = np.full((hh, tile_w*len(line), 3), 255, np.uint8)
        for j, r in enumerate(line):
            c[:r.shape[0], j*tile_w:(j+1)*tile_w] = r
        cv_rows.append(c)
    W = max(r.shape[1] for r in cv_rows)
    H = 34*len(cv_rows) + sum(r.shape[0] for r in cv_rows)
    out = np.full((H, W, 3), 245, np.uint8); y = 0
    for k, r in enumerate(cv_rows):
        cv2.putText(out, labels[k], (10, y+24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (20,20,20), 2, cv2.LINE_AA); y += 34
        out[y:y+r.shape[0], :r.shape[1]] = r; y += r.shape[0]
    cv2.imwrite(path, out); print("wrote", path)


def main():
    raw = cv2.imread(os.path.join(HERE, "user_p2_rot.jpg"))
    app = cv2.imread(os.path.join(HERE, "up2_up2_out.png"))
    flow = get_flow(raw)

    # 旧做法: 先缩到256再remap (糊)
    small = cv2.resize(raw, (IN, IN), interpolation=cv2.INTER_AREA)
    h0, w0 = IN, IN
    mx = ((cv2.resize(flow[0], (w0,h0), interpolation=cv2.INTER_LINEAR)+1)*0.5*(w0-1)).astype(np.float32)
    my = ((cv2.resize(flow[1], (w0,h0), interpolation=cv2.INTER_LINEAR)+1)*0.5*(h0-1)).astype(np.float32)
    ml_low = cv2.remap(small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 新做法: 原分辨率 remap
    ml_cub = remap_full(raw, flow, cv2.INTER_CUBIC)

    def crop(im, f=0.5): return im[int(im.shape[0]*(1-f)):, :]

    stack([(crop(app), crop(ml_low), crop(ml_cub))],
          ["APP(clear,still curved) | ML-256(flat but BLURRY) | ML-FULLRES(flat + clear?)"],
          os.path.join(HERE, "ml_hires_ab.png"), tile_w=520)

    # 全图
    stack([(app, ml_cub)],
          ["APP output | DewarpNet flow applied at FULL resolution"],
          os.path.join(HERE, "ml_hires_full.png"), tile_w=700)

    # 插值对比 (局部放大)
    ml_lin = remap_full(raw, flow, cv2.INTER_LINEAR)
    ml_lan = remap_full(raw, flow, cv2.INTER_LANCZOS4)
    stack([(crop(app,0.35), crop(ml_lin,0.35), crop(ml_cub,0.35), crop(ml_lan,0.35))],
          ["APP | ML-full LINEAR | ML-full CUBIC | ML-full LANCZOS4"],
          os.path.join(HERE, "ml_interp_ab.png"), tile_w=420)
    print("DONE")


if __name__ == "__main__":
    main()

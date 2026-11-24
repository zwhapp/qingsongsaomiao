#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""离线最小验证：DewarpNet(TFLite) 对我们真正疼的样本能不能比现版更平。

两次对比：
  A) 原图 -> ML 展平   vs  现版管线输出（端到端，看 ML 整体是否更强）
  B) 现版输出 -> ML 再展平（看 ML 能否修现版残留弧度）—— 这条才针对"下半页弧度"。

模型：litert-community/DewarpNet-LiteRT (MIT)
  输入 [1,3,256,256] BGR float32 /255
  输出 [1,2,128,128] backward map，值域约 [-1,1]
  host 侧：把 map resize 到原图尺寸，cv2.remap 双线性采样。

只做离线推理 + 肉眼拼图，不碰 app 代码、不碰合规、不需要真机。
"""
import os
import sys
import cv2
import numpy as np

from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "ml_models", "dewarp.tflite")
IN = 256

it = Interpreter(model_path=MODEL, num_threads=4)
it.allocate_tensors()
inp = it.get_input_details()[0]["index"]
out = it.get_output_details()[0]["index"]


def infer_bgr(bgr):
    """返回 ML 展平后的 BGR 图（同原尺寸）。"""
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (IN, IN), interpolation=cv2.INTER_AREA)
    # HWC BGR -> NCHW BGR float [0,1]
    nchw = small.transpose(2, 0, 1).astype(np.float32) / 255.0
    x = np.expand_dims(nchw, 0).copy()
    it.set_tensor(inp, x)
    it.invoke()
    flow = it.get_tensor(out)[0]          # [2,128,128]
    # 诊断确认: ch0 随 x 变(map_x), ch1 随 y 变(map_y)。README 未标明, 曾写反导致转置。
    # 归一化 [-1,1] -> 像素坐标
    fx = cv2.resize(flow[0], (w, h), interpolation=cv2.INTER_LINEAR)
    fy = cv2.resize(flow[1], (w, h), interpolation=cv2.INTER_LINEAR)
    map_x = ((fx + 1.0) * 0.5 * (w - 1)).astype(np.float32)
    map_y = ((fy + 1.0) * 0.5 * (h - 1)).astype(np.float32)
    return cv2.remap(bgr, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def stack(pairs, labels, out_path, tile_w=760):
    """[(img,...)] 纵向拼图，每列一个 label，行内多图并排。"""
    rows = []
    for imgs in pairs:
        row = []
        for im in imgs:
            s = tile_w / im.shape[1]
            row.append(cv2.resize(im, (tile_w, int(im.shape[0] * s)),
                                  interpolation=cv2.INTER_AREA))
        h = max(r.shape[0] for r in row)
        canvas = np.full((h, tile_w * len(row), 3), 255, np.uint8)
        for j, r in enumerate(row):
            canvas[:r.shape[0], j * tile_w:(j + 1) * tile_w] = r
        rows.append(canvas)
    W = max(r.shape[1] for r in rows)
    H = 34 * len(rows) + sum(r.shape[0] for r in rows)
    out = np.full((H, W, 3), 245, np.uint8)
    y = 0
    for k, r in enumerate(rows):
        cv2.putText(out, labels[k], (10, y + 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (20, 20, 20), 2, cv2.LINE_AA)
        y += 34
        out[y:y + r.shape[0], :r.shape[1]] = r
        y += r.shape[0]
    cv2.imwrite(out_path, out)
    print("wrote", out_path)


def bottom_crop(im, frac=0.42):
    h = im.shape[0]
    return im[int(h * (1 - frac)):, :]


def main():
    # ---- A 组：user_p2 原图端到端 ----
    p2_raw = cv2.imread(os.path.join(HERE, "user_p2_rot.jpg"))
    p2_app = cv2.imread(os.path.join(HERE, "up2_up2_out.png"))
    print("infer p2 raw ...")
    p2_ml = infer_bgr(p2_raw)
    stack([(p2_raw, p2_app, p2_ml)],
          ["user_p2: RAW | APP(current pipeline) | DewarpNet-ML"],
          os.path.join(HERE, "ml_ab_p2_end2end.png"), tile_w=520)

    # ---- B 组：现版输出再过 ML（针对下半页弧度）----
    print("infer p2 app-out ...")
    p2_ml2 = infer_bgr(p2_app)
    stack([(bottom_crop(p2_app), bottom_crop(p2_ml2))],
          ["user_p2 LOWER: APP output | APP output -> DewarpNet-ML"],
          os.path.join(HERE, "ml_ab_p2_lower.png"), tile_w=760)

    # ---- C 组：p64 表格页现版输出再过 ML ----
    p64_app = cv2.imread(os.path.join(HERE, "dump_p64_out.png"))
    print("infer p64 app-out ...")
    p64_ml = infer_bgr(p64_app)
    stack([(bottom_crop(p64_app), bottom_crop(p64_ml))],
          ["p64 LOWER: APP output | APP output -> DewarpNet-ML"],
          os.path.join(HERE, "ml_ab_p64_lower.png"), tile_w=760)
    print("DONE")


if __name__ == "__main__":
    main()

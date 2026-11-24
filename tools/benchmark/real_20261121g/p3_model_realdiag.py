#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断四版自研 dewarp 模型在【真实样本】上的实际输出，判断重训是否有意义。

关键问题（v4 失败日志的核心）：
  - 合成域输出幅度塌缩(flat/amp40 几乎一样)
  - 真实域(up2_preenh)输出 fx 均值恒0.05 → 域外崩坏
本脚本对 v2/v4 两个代表模型，在真实 dwgray / preenh 上看：
  1) flow 的幅度/分布（是否常数场、是否有响应）
  2) 输出 vs 输入的像素差（是否 identity、是否乱变形）
  3) 肉眼 A/B 拼图
"""
import os
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.normpath(os.path.join(HERE, "..", "..", "train"))
MODELS = {
    "v2": os.path.join(TRAIN, "out_dewarp_v2", "dewarp_flow.tflite"),
    "v4": os.path.join(TRAIN, "out_dewarp_v4", "dewarp_flow.tflite"),
}


def make_interp(path):
    it = Interpreter(model_path=path, num_threads=4)
    it.allocate_tensors()
    return it, it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]


def infer(it, I, O, gray, out_size=None):
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    if small.ndim == 2:
        rgb = cv2.cvtColor(small, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    x = np.expand_dims(rgb.astype(np.float32) / 255.0, 0).copy()
    it.set_tensor(I, x); it.invoke()
    flow = it.get_tensor(O)[0]
    fy = cv2.resize(flow[:, :, 1], (w, h), interpolation=cv2.INTER_CUBIC)
    fx = cv2.resize(flow[:, :, 0], (w, h), interpolation=cv2.INTER_CUBIC)
    mx = np.tile(np.arange(w, dtype=np.float32), (h, 1)) + fx * (w - 1) / 2
    my = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w)) + fy * (h - 1) / 2
    out = cv2.remap(gray, mx.astype(np.float32), my.astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, flow


def main():
    samples = {
        "p64": os.path.join(HERE, "dump_p64_dwgray.png"),
        "p2": os.path.join(HERE, "up2_up2_dwgray.png"),
    }
    for tag, path in samples.items():
        gray = cv2.imread(path, 0)
        if gray is None:
            print("skip", path); continue
        print("\n########## 真实样本 %s (%dx%d) ##########" % (tag, gray.shape[1], gray.shape[0]))
        crops = [("INPUT", gray)]
        for mtag, mpath in MODELS.items():
            if not os.path.exists(mpath):
                print("  [%s] model missing" % mtag); continue
            it, I, O = make_interp(mpath)
            out, flow = infer(it, I, O, gray)
            diff = cv2.absdiff(gray, out)
            fy = flow[:, :, 1]
            print("  [%s] flow|f|mean=%.4f fy[min,max]=[%.3f,%.3f] fy_std=%.4f "
                  "pxdiff mean=%.2f max=%d" % (
                      mtag, np.abs(flow).mean(), fy.min(), fy.max(), fy.std(),
                      diff.mean(), diff.max()))
            crops.append((mtag + " out", out))
            crops.append((mtag + " |diff|", diff))
        # 肉眼拼图（下半页放大）
        h = gray.shape[0]; y0 = int(h * 0.5)
        W = 500
        parts = []
        for lab, img in crops:
            c = img[y0:, :]
            sc = W / c.shape[1]
            rs = cv2.resize(c, (W, max(1, int(c.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            cv2.putText(rs, lab, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            parts.append(rs)
        H = max(p.shape[0] for p in parts)
        parts = [np.pad(p, ((0, H - p.shape[0]), (0, 0)), constant_values=255) for p in parts]
        outp = os.path.join(HERE, "p3model_realdiag_%s.png" % tag)
        cv2.imwrite(outp, np.hstack(parts))
        print("  wrote", outp)


if __name__ == '__main__':
    main()

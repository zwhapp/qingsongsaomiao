#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用 featureRes 量尺测自研 dewarp_flow.tflite 的两个关键指标:
  1. 平图不变性: amp=0 时残差应≈0 (DewarpNet 是 34, 我们目标 <2)
  2. 弯曲恢复: amp 20/40 时残差应下降 (真值 2.67/5.15)
与 calib_rig.py 完全同口径, 可直接对比 DewarpNet。
"""
import os
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(os.path.dirname(HERE), "..", "train", "out_dewarp", "dewarp_flow.tflite")
MODEL = os.path.normpath(MODEL)
print("model", MODEL, os.path.exists(MODEL))
it = Interpreter(model_path=MODEL, num_threads=4)
it.allocate_tensors()
I = it.get_input_details()[0]["index"]
O = it.get_output_details()[0]["index"]


def infer(bgr):
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = np.expand_dims(rgb, 0).copy()
    it.set_tensor(I, x); it.invoke()
    flow = it.get_tensor(O)[0]        # [256,256,2] tanh [-1,1]
    fx = cv2.resize(flow[:, :, 0], (w, h), interpolation=cv2.INTER_CUBIC)
    fy = cv2.resize(flow[:, :, 1], (w, h), interpolation=cv2.INTER_CUBIC)
    mx = np.tile(np.arange(w, dtype=np.float32), (h, 1)) + fx * (w - 1) / 2
    my = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w)) + fy * (h - 1) / 2
    return cv2.remap(bgr, mx.astype(np.float32), my.astype(np.float32),
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), flow


def apply_bowl(bgr, amp):
    h, w = bgr.shape[:2]
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = 2 * gx / (w - 1) - 1
    dy = amp * xn * xn
    my = gy - dy
    return cv2.remap(bgr, gx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def sauvola(gray, win=51, k=0.2, R=128):
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, cv2.CV_32F, (win, win), normalize=True)
    mean2 = cv2.boxFilter(g*g, cv2.CV_32F, (win, win), normalize=True)
    std = np.sqrt(np.maximum(mean2 - mean*mean, 0))
    return ((gray > mean * (1 + k*(std/R - 1))).astype(np.uint8)) * 255


def feature_residual(base_bw, test_bw):
    p0 = cv2.goodFeaturesToTrack(base_bw, 200, 0.01, 12)
    if p0 is None: return float("nan"), 0
    h, w = base_bw.shape
    p0 = np.array([p for p in p0[:, 0, :] if w*0.1 < p[0] < w*0.9 and h*0.1 < p[1] < h*0.9])
    if len(p0) < 10: return float("nan"), 0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(test_bw, base_bw, p0.astype(np.float32), None,
                                          winSize=(31,31), maxLevel=3)
    if p1 is None: return float("nan"), 0
    ok = st[:, 0] == 1
    return np.median(np.abs(p1[ok][:, 1] - p0[ok][:, 1])), int(ok.sum())


def main():
    base = cv2.imread(os.path.join(HERE, "up2_up2_preenh.png"))
    base_bw = sauvola(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY))
    print("=== 自研 dewarp_flow (2-epoch 粗糙版) vs DewarpNet(已知) ===")
    print("amp | ours before->after | DewarpNet before->after")
    dn = {0: (0.00, 34.45), 20: (2.67, 32.88), 40: (5.15, 38.80), 80: (9.88, 38.39)}
    for amp in [0, 20, 40, 80]:
        warp = apply_bowl(base, amp) if amp > 0 else base.copy()
        warp_bw = sauvola(cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY))
        before, _ = feature_residual(base_bw, warp_bw)
        rest, flow = infer(warp)
        rest_bw = sauvola(cv2.cvtColor(rest, cv2.COLOR_BGR2GRAY))
        after, _ = feature_residual(base_bw, rest_bw)
        print("amp=%3d | ours %6.2f -> %6.2f | DN %6.2f -> %6.2f | flow|f|mean %.4f" % (
            amp, before, after, dn[amp][0], dn[amp][1], np.abs(flow).mean()))


if __name__ == "__main__":
    main()

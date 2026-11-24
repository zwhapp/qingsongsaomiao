#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""展平模型准入门槛（自动 pass/fail）。

两条硬门槛（来自 DewarpNet 失败教训 + featureRes 量尺）:
  G1 平图不变性: amp=0 时 featureRes 必须 < 2.0px (DewarpNet=34.45 失败)
  G2 弯曲恢复  : amp=20/40 时 after < before*0.6 (至少恢复40%)
  G3 单调性    : amp 越大 flow 幅度越大 (网络真在响应输入, 非塌缩常数场)

用法: python calib_gate.py <model.tflite>
"""
import os
import sys
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))


def make_interp(model_path):
    it = Interpreter(model_path=model_path, num_threads=4)
    it.allocate_tensors()
    return it, it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]


def infer(it, I, O, bgr):
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    it.set_tensor(I, np.expand_dims(rgb, 0).copy()); it.invoke()
    flow = it.get_tensor(O)[0]
    fh, fw = flow.shape[:2]
    fx = cv2.resize(flow[:, :, 0], (w, h), interpolation=cv2.INTER_CUBIC)
    fy = cv2.resize(flow[:, :, 1], (w, h), interpolation=cv2.INTER_CUBIC)
    mx = np.tile(np.arange(w, dtype=np.float32), (h, 1)) + fx * (w - 1) / 2
    my = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w)) + fy * (h - 1) / 2
    out = cv2.remap(bgr, mx.astype(np.float32), my.astype(np.float32),
                    cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, float(np.abs(flow).mean()), flow.shape[-1]


def apply_bowl(bgr, amp):
    h, w = bgr.shape[:2]
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    dy = amp * (2 * gx / (w - 1) - 1) ** 2
    return cv2.remap(bgr, gx, gy - dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def sauvola(gray, win=51, k=0.2, R=128):
    g = gray.astype(np.float32)
    m = cv2.boxFilter(g, cv2.CV_32F, (win, win), normalize=True)
    m2 = cv2.boxFilter(g*g, cv2.CV_32F, (win, win), normalize=True)
    s = np.sqrt(np.maximum(m2 - m*m, 0))
    return ((gray > m * (1 + k*(s/R - 1))).astype(np.uint8)) * 255


def feature_residual(base_bw, test_bw):
    p0 = cv2.goodFeaturesToTrack(base_bw, 200, 0.01, 12)
    if p0 is None: return float("nan")
    h, w = base_bw.shape
    p0 = np.array([p for p in p0[:, 0, :] if w*.1 < p[0] < w*.9 and h*.1 < p[1] < h*.9])
    if len(p0) < 10: return float("nan")
    p1, st, _ = cv2.calcOpticalFlowPyrLK(test_bw, base_bw, p0.astype(np.float32), None,
                                          winSize=(31,31), maxLevel=3)
    if p1 is None: return float("nan")
    ok = st[:, 0] == 1
    return float(np.median(np.abs(p1[ok][:, 1] - p0[ok][:, 1])))


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        HERE, "..", "..", "train", "out_dewarp_v2", "dewarp_flow.tflite")
    model = os.path.normpath(model)
    if not os.path.exists(model):
        print("MODEL NOT FOUND:", model); sys.exit(2)
    print("model:", model, round(os.path.getsize(model)/1024), "KB")
    it, I, O = make_interp(model)
    base = cv2.imread(os.path.join(HERE, "up2_up2_preenh.png"))
    base_bw = sauvola(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY))

    res = {}
    for amp in [0, 20, 40]:
        warp = apply_bowl(base, amp) if amp else base.copy()
        wb = sauvola(cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY))
        before = feature_residual(base_bw, wb)
        rest, fm, ch = infer(it, I, O, warp)
        rb = sauvola(cv2.cvtColor(rest, cv2.COLOR_BGR2GRAY))
        after = feature_residual(base_bw, rb)
        res[amp] = (before, after, fm)
        print("amp=%2d | before %6.2f -> after %6.2f | flow|mean %.4f" % (amp, before, after, fm))

    g1 = res[0][1] < 2.0
    g2 = res[20][1] < res[20][0] * 0.6 and res[40][1] < res[40][0] * 0.6
    g3 = res[0][2] < res[20][2] < res[40][2]
    print("\nG1 平图不变性(amp0 after<2.0): %s" % ("PASS" if g1 else "FAIL"))
    print("G2 弯曲恢复(after<before*0.6) : %s" % ("PASS" if g2 else "FAIL"))
    print("G3 场随幅度单调(非塌缩)       : %s" % ("PASS" if g3 else "FAIL"))
    verdict = "PASS" if (g1 and g2 and g3) else "FAIL"
    print("\n=== TOTAL: %s ===" % verdict)
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()

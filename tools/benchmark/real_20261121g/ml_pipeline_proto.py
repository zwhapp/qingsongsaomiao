#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""完整链路原型：ML去弯曲(前置,全分辨率) -> 四角warp -> 二值化 -> 对比app现版。

验证"用户认可的ML铺平 + app后处理"能否得到既平、又清晰、又干净的扫描件。
全部离线，不改app代码。

流程:
  1. user_p2_rot.jpg -> DewarpNet flow -> 全分辨率 remap (去弯曲,保留细节)
  2. 在去弯曲图上检测纸张四角 -> warpToRect 正立
  3. Sauvola二值化 (对标app的BLACK_WHITE)
  4. 与 app 现版输出并排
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


def sauvola(gray, win=51, k=0.2, R=128):
    try:
        from skimage.filters import threshold_sauvola
        return (gray > threshold_sauvola(gray, window_size=win, k=k)) * 255
    except ImportError:
        mean = cv2.boxFilter(gray, cv2.CV_32F, (win, win), normalize=True)
        mean2 = cv2.boxFilter(gray.astype(np.float32)**2, cv2.CV_32F, (win, win), normalize=True)
        std = np.sqrt(np.maximum(mean2 - mean*mean, 0))
        thr = mean * (1 + k * (std / R - 1))
        return (gray > thr).astype(np.uint8) * 255


def detect_page_quad(bgr):
    """灰度阈值+最大轮廓+近似四边形。书页亮、背景暗，简单可靠。"""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 形态学闭运算连接纸面
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.15 * bgr.shape[0] * bgr.shape[1]:
        return None
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.04, 0.06, 0.1):
        ap = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float32)
    # 退化：取最小外接矩形
    return cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)


def order_quad(q):
    s = q.sum(axis=1); d = np.diff(q, axis=1)
    tl = q[np.argmin(s)]; br = q[np.argmax(s)]
    tr = q[np.argmin(d)]; bl = q[np.argmax(d)]
    return np.array([tl, tr, br, bl], np.float32)


def warp_quad(bgr, q, out_wh=(1200, 1600)):
    ow, oh = out_wh
    dst = np.array([[0,0],[ow-1,0],[ow-1,oh-1],[0,oh-1]], np.float32)
    M = cv2.getPerspectiveTransform(order_quad(q), dst)
    return cv2.warpPerspective(bgr, M, (ow, oh))


def stack(rows, labels, path, tile_w=520):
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


def main():
    raw = cv2.imread(os.path.join(HERE, "user_p2_rot.jpg"))
    app_out = cv2.imread(os.path.join(HERE, "up2_up2_out.png"))
    print("raw", raw.shape)

    # 1) ML 去弯曲(全分辨率)
    flow = get_flow(raw)
    dew = remap_full(raw, flow)
    cv2.imwrite(os.path.join(HERE, "proto_dewarped_full.jpg"), dew,
                [cv2.IMWRITE_JPEG_QUALITY, 95])

    # 2) 四角 warp
    q = detect_page_quad(dew)
    print("quad:", None if q is None else q.tolist())
    if q is None:
        print("NO QUAD, abort"); return
    warped = warp_quad(dew, q)
    cv2.imwrite(os.path.join(HERE, "proto_warped.jpg"), warped)

    # 3) 二值化
    g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    bw = sauvola(g)
    cv2.imwrite(os.path.join(HERE, "proto_bw.png"), bw)

    # 对比: app输出 / ML全链路 / ML去弯曲(未warp)
    app_small = cv2.resize(app_out, (520, int(app_out.shape[0]*520/app_out.shape[1])))
    stack([(app_out, bw), (dew, warped)],
          ["APP output (black-white) | ML full pipeline (dewarp+warp+sauvola)",
           "ML dewarped (still perspective) | after quad warp"],
          os.path.join(HERE, "ml_pipeline_ab.png"), tile_w=520)
    print("DONE")


if __name__ == "__main__":
    main()

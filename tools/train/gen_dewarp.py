#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成自研轻量展平模型的合成配对数据。

核心（吸取 DewarpNet 教训）：
  网络任务 = 输入一张"可能带残留弯曲"的图, 输出把弯曲拉平的修正流场。
  真值 100% 已知: 我们先造平整图, 施加已知弯曲场 dy 得到输入, 标签 = -dy。
  ★ identity-on-flat: 30% 样本 amp=0(平整), 标签全零场。
    这是 DewarpNet 失败的根因——它对平图也施加形变。必须写进数据分布。

弯曲场族（真实书页残留的物理形变）：
  bowl  : dy = a·(2x/w-1)^2   两侧低中间高 (书页锅底)
  tilt  : dy = a·(x/w)         线性残余倾斜
  sag   : dy = a·(2x/w-1)^2·r  随纵向r增强的碗(下半页更弯, 用户痛点)
  local : dy = a·exp(-((x/w-0.5)/0.25)^2)·r  中缝附近局部下坠

输出 (image, flow):
  image [256,256,3] float [0,1] : 施加弯曲后的图(网络输入)
  flow  [256,256,2] float       : 修正场(归一化到 [-1,1] 网格坐标)
                                  ch0=map_x偏移, ch1=map_y偏移
  网络输出经 tanh 缩到 [-1,1], 端侧 remap 时 ((flow+1)/2*(size-1)) 采样。

源图: tools/train/data/handsynth/images/ (4000张合成文档) + benchmark 的平整 preenh。
"""
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
BENCH = os.path.join(WORK, "benchmark", "real_20261121g")
SRC_DIRS = [
    os.path.join(HERE, "data", "handsynth", "images"),
]
EXTRA_IMGS = [
    os.path.join(BENCH, "up2_up2_preenh.png"),
    os.path.join(BENCH, "dump_p64_preenh.png"),
]
OUT = os.path.join(HERE, "data", "dewarp")
SIZE = 256
N_PER_MODE = 350          # 每种弯曲模式生成的样本数
FLAT_RATIO = 0.30         # 平图(零场)占比
rng = np.random.default_rng(20261122)


def collect_sources():
    paths = []
    for d in SRC_DIRS:
        if os.path.isdir(d):
            paths += [os.path.join(d, f) for f in sorted(os.listdir(d))
                      if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    paths += [p for p in EXTRA_IMGS if os.path.exists(p)]
    return paths


def load_flat(path):
    im = cv2.imread(path)
    if im is None: return None
    im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return im


def make_field(mode, amp, h, w, r0=None):
    """返回 dy[py] 像素偏移场。amp 以像素计(256尺度)。"""
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = 2 * gx / (w - 1) - 1
    r = gy / (h - 1)
    if r0 is None: r0 = r
    if mode == "flat":
        return np.zeros((h, w), np.float32)
    if mode == "bowl":
        dy = amp * xn * xn
    elif mode == "tilt":
        dy = amp * (gx / (w - 1))
    elif mode == "sag":
        dy = amp * xn * xn * r0
    elif mode == "local":
        dy = amp * np.exp(-((gx/w - 0.5)/0.25)**2) * r0
    else:
        raise ValueError(mode)
    return dy.astype(np.float32)


def main():
    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "flows"), exist_ok=True)
    srcs = collect_sources()
    print("sources", len(srcs))
    if not srcs:
        raise SystemExit("no source images")

    modes = ["flat", "bowl", "tilt", "sag", "local"]
    idx = 0
    for mode in modes:
        for j in range(N_PER_MODE):
            # flat 模式恒为 amp=0; 其余模式也按 FLAT_RATIO 掺入平图
            is_flat = (mode == "flat") or (rng.random() < FLAT_RATIO)
            src = load_flat(srcs[(idx * 7 + j) % len(srcs)])
            if src is None: continue

            if is_flat:
                amp = 0.0
                field_mode = "flat"
            else:
                amp = float(rng.uniform(2.0, 14.0)) * rng.choice([-1, 1])
                field_mode = mode

            dy = make_field(field_mode, amp, SIZE, SIZE)
            # 施加弯曲: backward map (目标取源 y-dy)
            mx = np.tile(np.arange(SIZE, dtype=np.float32), (SIZE, 1))
            my = np.tile(np.arange(SIZE, dtype=np.float32)[:, None], (1, SIZE)) - dy
            warped = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            # 标签: 修正场 = -dy, 归一化到 [-1,1] 网格坐标
            # 端侧 remap: sample_y = y + (flow_y_norm)* (SIZE-1)/2 ... 即 flow_y_norm = -2*dy/(SIZE-1)
            fx = np.zeros((SIZE, SIZE), np.float32)
            fy = (-2.0 * dy / (SIZE - 1)).astype(np.float32)
            flow = np.stack([fx, fy], axis=-1)
            flow = np.clip(flow, -1, 1)

            cv2.imwrite(os.path.join(OUT, "images", "%06d.png" % idx), warped)
            # flow 存成 16bit png 两通道, 值 (flow+1)/2*65535 无损
            f16 = ((flow + 1) * 0.5 * 65535).astype(np.uint16)
            b, g = cv2.split(f16)
            cv2.imwrite(os.path.join(OUT, "flows", "%06d.png" % idx),
                        cv2.merge([b, g, np.zeros_like(b)]))
            idx += 1

    print("generated", idx, "pairs in", OUT)


if __name__ == "__main__":
    main()

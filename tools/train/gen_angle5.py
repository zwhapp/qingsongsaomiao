#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第5版数据：真实 dwgray 底图 + 已知逐带角度场 → (256²灰度, 16维角度表)。

与前四版(dense flow)的本质区别：
  1) 输出是 16 维低维角度表 tan(a(r))，r=0..1 均匀16点 —— 迫使网络学全局
     低频行倾斜，而非逐像素 flow（后者病态、塌缩、域外崩坏）。
  2) 底图用【真实 dwgray 工作图】(端侧 planDewarp 的真实输入域)，不是 PIL
     渲染字 —— 直接针对 v4"真实域崩坏"。
  3) 施加的场形态模拟真实物理：下半页单调倾角(user_p2)、keystone 上下反号
     (p64)、轻微弯曲；幅度参考真实观测(斜率±0.02~0.09)。
  4) 平图样本(零场)占 30%，强制 identity-on-flat。

真值 = 施加的角度表本身（16维 tan(a)）。施加与端侧同号同域：
  dy(x,y) = s(r)·(x - w/2),  s(r)=tan(a(r)),  r=y/(h-1)
  mapy = y + dy  (remap 源坐标) —— 与 applyLineTwist 一致
"""
import os
import glob
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, "..", "benchmark"))
OUT = os.path.join(HERE, "data", "angle5")
SIZE = 256
NBANDS = 16
N_PER_MODE = 260          # 每种模式样本数
FLAT_RATIO = 0.30
rng = np.random.default_rng(20261124)


def find_bottoms():
    files = glob.glob(os.path.join(BENCH, "**", "*dwgray*.png"), recursive=True)
    seen = set(); out = []
    for f in files:
        try:
            if os.path.getsize(f) < 100000:
                continue
            import hashlib
            h = hashlib.md5(open(f, "rb").read()).hexdigest()[:10]
            if h in seen:
                continue
            seen.add(h)
            im = cv2.imread(f, 0)
            if im is None or im.shape[0] < 400 or im.shape[1] < 400:
                continue
            out.append(im)
        except Exception:
            pass
    return out


def make_table(mode):
    """生成 16 维角度表 tan(a(r))，r 均匀 0..1。返回 (table, is_flat)。"""
    r = np.linspace(0, 1, NBANDS)
    if mode == "flat":
        return np.zeros(NBANDS, np.float32), True
    t = np.zeros(NBANDS, np.float32)
    if mode == "lower_mono":
        # user_p2 型：下半页单调增强倾角（正值=右下倾）
        sign = rng.choice([-1, 1])
        amp = rng.uniform(0.025, 0.09)
        onset = rng.uniform(0.45, 0.62)
        for i, rr in enumerate(r):
            if rr > onset:
                t[i] = sign * amp * (rr - onset) / (1 - onset)
    elif mode == "keystone":
        # p64 型：上半正、下半负（反号）
        amp = rng.uniform(0.03, 0.09)
        cross = rng.uniform(0.42, 0.58)
        for i, rr in enumerate(r):
            t[i] = amp if rr < cross else -amp
        # 平滑过渡
        k = int(cross * NBANDS)
        for i in range(max(0, k - 1), min(NBANDS, k + 2)):
            t[i] = amp * (1 - 2 * (i - (k - 1)) / 2.0)
    elif mode == "bowl":
        # 锅底：两端倾斜方向相反（线性斜率）
        s1 = rng.uniform(-0.09, 0.09)
        s0 = -s1 * 0.5
        t[:] = s0 + s1 * r
    elif mode == "gentle_curve":
        # 轻微二次弯曲
        c = rng.uniform(-0.08, 0.08)
        b = rng.uniform(-0.04, 0.04)
        t[:] = b * r + c * r * r
    else:
        raise ValueError(mode)
    return t.astype(np.float32), False


def apply_table(gray, table):
    """施加角度场到原图（真实 dwgray 域）。table=16维 tan(a)。"""
    h, w = gray.shape
    r = np.linspace(0, 1, NBANDS)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rn = yy / (h - 1.0)
    s = np.interp(rn, r, table)          # 每行的斜率
    dy = s * (xx - w / 2.0)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def to_network_input(gray):
    """等比缩放长边到 SIZE，短边 pad 到 SIZE² —— 保持斜率/角度不变。"""
    h, w = gray.shape
    sc = SIZE / max(h, w)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    rs = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((SIZE, SIZE), 255, np.uint8)
    y0 = (SIZE - nh) // 2
    x0 = (SIZE - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = rs
    return canvas


def main():
    bottoms = find_bottoms()
    print("unique real dwgray bottoms:", len(bottoms))
    if len(bottoms) < 5:
        print("FATAL: not enough bottom images"); return
    modes = ["flat", "lower_mono", "keystone", "bowl", "gentle_curve"]
    idx = 0
    manifest = []
    tables = []
    for mode in modes:
        for j in range(N_PER_MODE):
            is_flat = (mode == "flat") or (rng.random() < FLAT_RATIO * (mode != "flat"))
            base = bottoms[(idx * 7 + j) % len(bottoms)]
            fm = "flat" if is_flat else mode
            table, _ = make_table(fm)
            warped = apply_table(base, table)
            # 数据增强：明暗扰动（不改角度表，因等比缩放/亮度不影响斜率）
            if rng.random() < 0.5:
                k = rng.uniform(0.82, 1.18)
                warped = np.clip(warped.astype(np.float32) * k, 0, 255).astype(np.uint8)
            netin = to_network_input(warped)
            split = "val" if (idx % 8 == 0) else "train"
            imgp = os.path.join(OUT, split, "images", "%06d.png" % idx)
            os.makedirs(os.path.dirname(imgp), exist_ok=True)
            cv2.imwrite(imgp, netin)
            manifest.append((idx, split, fm, float(table.min()), float(table.max())))
            tables.append(table)
            idx += 1
    with open(os.path.join(OUT, "manifest.csv"), "w") as f:
        f.write("idx,split,mode,tmin,tmax\n")
        for row in manifest:
            f.write("%d,%s,%s,%.4f,%.4f\n" % row)
    np.save(os.path.join(OUT, "tables.npy"), np.asarray(tables, np.float32))
    # 抽样存盘供肉眼核对（从该模式第一个 train 样本读，路径含 split）
    for m in ["lower_mono", "keystone", "bowl"]:
        r = [x for x in manifest if x[2] == m and x[1] == "train"]
        if r:
            sample = r[0][0]
            p = os.path.join(OUT, "train", "images", "%06d.png" % sample)
            img = cv2.imread(p)
            if img is not None:
                cv2.imwrite(os.path.join(OUT, "sample_%s.png" % m), img)
    print("generated", idx, "images; tables saved", np.asarray(tables).shape)
    print("mode counts:", {m: sum(1 for x in manifest if x[2] == m) for m in modes})


if __name__ == "__main__":
    main()

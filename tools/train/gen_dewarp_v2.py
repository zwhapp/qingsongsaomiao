#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""展平模型数据 v2：用 PIL 渲染清晰印刷中文页(水平行结构)替代涂鸦数据。

v1 失败根因: handsynth 里的"手写"是随机涂鸦, 没有稳定水平行, 网络学不到行弯曲,
             输出塌缩成常数场(flat/amp40 输出几乎一样)。
v2: 渲染真实排版的中文段落(标题+正文行+页码), 行结构清晰 -> 弯曲可辨。

保留 DewarpNet 教训:
  - 30% 平图(零场), loss 强制 identity-on-flat
  - 真值场 100% 已知(施加的 -dy)
"""
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "dewarp_v2")
SIZE = 256
N = 1600                 # 总样本数
FLAT_RATIO = 0.30
rng = np.random.default_rng(20261122)

FONTS = ["simsun.ttc", "simhei.ttf", "Deng.ttf", "simkai.ttf"]
FONT_DIR = r"C:\Windows\Fonts"
_font_cache = {}
# 一段真实感中文正文(足够长, 随机取连续片段)
BODY = ("中华传统慈善文化源远流长凡人为善不当望报施恩于人绝对不要希望得到人家的回报"
        "真正的善行是无怨无悔地帮助别人是没有任何要求地帮助他人是忘记自己利益得失地帮助他人"
        "是不求结果地帮助他人是不刻意地帮助他人是一切随缘顺其自然地帮助别人这样才能算作真正"
        "的大善才是难能可贵的善行否则凡是有所求地去行善都不算真正的善行往往都会难如人愿"
        "在施恩予人存在有恩不望报有恩必报有怨不报三种可能性有恩必报是世俗礼尚往来的价值观"
        "有恩不报是忘恩负义的行为有怨不报彰显一个人的心胸仁爱真诚发自内心的愉悦自然彰显了一个人")


def get_font(name, size):
    key = (name, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(os.path.join(FONT_DIR, name), size)
    return _font_cache[key]


def render_page(seed):
    """渲染一张清晰印刷中文页(256²), 返回 BGR。"""
    r = np.random.default_rng(seed)
    W = H = SIZE
    # 纸面(带轻微不均匀)
    bg = r.integers(232, 250)
    img = Image.new("L", (W, H), int(bg))
    d = ImageDraw.Draw(img)
    margin = int(r.integers(16, 26))
    body_size = int(r.integers(9, 13))
    font = get_font(r.choice(FONTS), body_size)
    title_font = get_font(r.choice(FONTS), body_size + 4)
    ink = int(r.integers(30, 80))

    y = margin
    # 标题(可选)
    if r.random() < 0.7:
        t = BODY[r.integers(0, 20):r.integers(30, 50)]
        d.text((margin, y), t, font=title_font, fill=ink)
        y += body_size + int(r.integers(6, 12))

    # 正文行: 每行从随机起点截取, 按字宽排到行尾
    line_h = body_size + int(r.integers(3, 6))
    while y < H - margin - body_size:
        start = int(r.integers(0, len(BODY) - 60))
        line = BODY[start:start + 80]
        x = margin
        for ch in line:
            w = d.textlength(ch, font=font)
            if x + w > W - margin: break
            d.text((x, y), ch, font=font, fill=ink)
            x += w
        y += line_h

    arr = np.array(img)
    bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return bgr


def make_field(mode, amp, h, w):
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = 2 * gx / (w - 1) - 1
    r = gy / (h - 1)
    if mode == "flat": return np.zeros((h, w), np.float32)
    if mode == "bowl":  dy = amp * xn * xn
    elif mode == "tilt": dy = amp * (gx / (w - 1))
    elif mode == "sag":  dy = amp * xn * xn * r
    elif mode == "local": dy = amp * np.exp(-((gx/w - 0.5)/0.25)**2) * r
    else: raise ValueError(mode)
    return dy.astype(np.float32)


def main():
    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "flows"), exist_ok=True)
    pages = [render_page(10000 + i) for i in range(120)]
    print("rendered pages", len(pages))

    modes = ["flat", "bowl", "tilt", "sag", "local"]
    per = N // len(modes)
    idx = 0
    for mode in modes:
        for j in range(per):
            is_flat = (mode == "flat") or (rng.random() < FLAT_RATIO)
            src = pages[(idx * 13 + j) % len(pages)].copy()
            if is_flat:
                amp = 0.0; fm = "flat"
            else:
                amp = float(rng.uniform(2.0, 14.0)) * rng.choice([-1, 1]); fm = mode
            dy = make_field(fm, amp, SIZE, SIZE)
            gx = np.tile(np.arange(SIZE, dtype=np.float32), (SIZE, 1))
            gy = np.tile(np.arange(SIZE, dtype=np.float32)[:, None], (1, SIZE))
            warped = cv2.remap(src, gx, gy - dy, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            fx = np.zeros_like(dy)
            # ★ 符号修正: warped=remap(src,gx,gy-dy) 使像素下移 dy,
            #   恢复需 remap(warped,gx,gy+dy) -> map_y 偏移 +dy
            #   端侧 my=y+fy*(H-1)/2, 故 fy=+2*dy/(SIZE-1) (原为负号,错误)
            fy = np.clip(2.0 * dy / (SIZE - 1), -1, 1)
            flow = np.stack([fx, fy], -1)
            cv2.imwrite(os.path.join(OUT, "images", "%06d.png" % idx), warped)
            f16 = ((flow + 1) * 0.5 * 65535).astype(np.uint16)
            cv2.imwrite(os.path.join(OUT, "flows", "%06d.png" % idx),
                        cv2.merge([f16[:,:,0], f16[:,:,1], np.zeros_like(f16[:,:,0])]))
            idx += 1
    print("generated", idx, "pairs in", OUT)


if __name__ == "__main__":
    main()

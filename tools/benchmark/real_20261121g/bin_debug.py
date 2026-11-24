#!/usr/bin/env py
"""独立调试 app Sauvola 二值化复刻。"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))


def binarize_replica(gray, kweak=0.08, rounds=2, ksize=31, shape=cv2.MORPH_ELLIPSE):
    g = gray.astype(np.float32)
    mean = cv2.blur(g, (ksize, ksize))
    mean2 = cv2.blur(g * g, (ksize, ksize))
    std = np.sqrt(np.maximum(mean2 - mean * mean, 0))
    tstrong = mean * (1 - 0.34) + mean * std * 0.34 / 128
    tweak = mean * (1 - kweak) + mean * std * kweak / 128
    strong = (g < tstrong).astype(np.uint8) * 255
    weak = (g < tweak).astype(np.uint8) * 255
    seed = strong.copy()
    grown = np.zeros_like(g, np.uint8)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for _ in range(rounds):
        grown = cv2.dilate(seed, kern)
        grown = cv2.min(grown, weak)
        if int(grown.sum() // 255) == 0:
            break
        seed = grown.copy()
    return np.where(grown > 0, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    g = cv2.imread(os.path.join(D, 'lac6_rawangle_angtable_p2_preenh.png'), 0)
    o = binarize_replica(g)
    print('out', o.shape, o.min(), o.max(), 'ink%', 100 * np.mean(o < 128))
    gg = g.astype(np.float32)
    mean = cv2.blur(gg, (31, 31))
    mean2 = cv2.blur(gg * gg, (31, 31))
    std = np.sqrt(np.maximum(mean2 - mean * mean, 0))
    ts = mean * .66 + mean * std * .34 / 128
    tw = mean * .92 + mean * std * .08 / 128
    strong = (gg < ts).astype(np.uint8) * 255
    weak = (gg < tw).astype(np.uint8) * 255
    print('strong%', 100 * np.mean(strong > 0), 'weak%', 100 * np.mean(weak > 0))
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    grown = cv2.dilate(strong, kern)
    print('dilate%', 100 * np.mean(grown > 0))
    grown = cv2.min(grown, weak)
    print('grown%', 100 * np.mean(grown > 0))

# -*- coding: utf-8 -*-
"""去反光肉眼 A/B：clean真值 / glare输入 / 当前算法输出 的裁图对比。"""
import os
import sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, ".."))
PROJ = os.path.normpath(os.path.join(BENCH, "..", ".."))
sys.path.insert(0, BENCH)
from glare import suppress_glare  # noqa: E402

CASES = [
    ("gt_clean_02_g0_v0", 0.5),   # 劣化最严重
    ("gt_clean_00_g0_v0", 0.5),   # 空白区高光
    ("gt_clean_00_g1_v1", 0.7),   # 墨区高光
    ("gt_clean_00_g2_v1", 0.9),   # 重度
]

tiles = []
for sid, a in CASES:
    gl = cv2.imread(os.path.join(PROJ, "tools/benchmark/glare_pairs/images/%s.jpg" % sid))
    base = sid.rsplit("_g", 1)[0]
    clean = cv2.imread(os.path.join(PROJ, "tools/benchmark/gt_samples/images/%s.jpg" % base))
    out, info = suppress_glare(gl)
    # 裁中心 200x200 放大观察
    h, w = gl.shape[:2]
    y0, x0 = h // 2 - 100, w // 2 - 100
    crop = lambda im: im[y0:y0 + 200, x0:x0 + 200]
    row = [crop(clean), crop(gl), crop(out)]
    lab = lambda im, t: cv2.putText(im.copy(), t, (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                                   0.5, (0, 0, 255), 1)
    row = [lab(row[0], "CLEAN truth"), lab(row[1], "GLARE in"), lab(row[2], "CURRENT out")]
    tiles.append((sid + " a=%.1f %s" % (a, info["applied"]), np.hstack(row)))

for name, strip in tiles:
    cv2.imwrite(os.path.join(HERE, "glare_ab_%s.png" % name.split()[0]), strip)
    print(name, "->", "glare_ab_%s.png" % name.split()[0])

# -*- coding: utf-8 -*-
"""对比 app 旧输出与「v1.5.23 内部伪影线清理」再处理结果。

输入：
  p36.jpg / p46.jpg          app 旧版输出（已二值化）
  p36_clean.png / p46_clean.png   JVM 侧 InkSkew.removeBorderBandsForTest 真跑结果
输出：
  控制台：清除像素统计 + 被清连通域清单
  p36_diff.png / p46_diff.png     三联图（原图 / 清理后 / 红色标出被清像素）
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_mask(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    assert g is not None, path
    return (g < 128).astype(np.uint8)


def components(mask, min_area):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        out.append((area, x, y, w, h))
    out.sort(reverse=True)
    return out


def annotate(img, lines, x=8, y=0):
    from PIL import Image, ImageDraw, ImageFont

    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    yy = y + 8
    for t in lines:
        draw.text((x + 2, yy + 2), t, font=font, fill=(255, 255, 255))
        draw.text((x, yy), t, font=font, fill=(0, 0, 0))
        yy += 28
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def process(name):
    src = os.path.join(HERE, name + ".jpg")
    cleaned_p = os.path.join(HERE, name + "_clean.png")
    ink0 = load_mask(src)
    ink1 = load_mask(cleaned_p)
    h, w = ink0.shape
    removed = ((ink0 == 1) & (ink1 == 0)).astype(np.uint8)
    total = int(ink0.sum())
    rem = int(removed.sum())
    print("=" * 72)
    print("%s  %dx%d  墨像素 %d  被清 %d (%.3f%%)" % (name, w, h, total, rem, 100.0 * rem / max(total, 1)))

    comps = components(removed, max(40, int(w * h * 0.00002)))
    print("  被清连通域 (area, bbox, 占幅宽/幅高, 填充率):")
    for area, x, y, cw, ch in comps[:12]:
        print("    area=%-6d bbox=(%d,%d,%d,%d)  w%%=%.3f h%%=%.3f fill=%.2f"
              % (area, x, y, cw, ch, cw / w, ch / h, area / float(cw * ch)))

    # 三联图：原 | 清理后 | 差异
    base = cv2.imread(src)
    after = np.full((h, w, 3), 255, np.uint8)
    after[ink1 == 1] = (0, 0, 0)
    diff = base.copy()
    diff[removed == 1] = (0, 0, 255)
    left = annotate(base, ["旧版 app 输出", "ink=%d" % total])
    mid = annotate(after, ["v1.5.23 清理后", "ink=%d" % int(ink1.sum())])
    right = annotate(diff, ["红色=被清像素", "%d px (%.3f%%)" % (rem, 100.0 * rem / max(total, 1))])
    gap = np.full((h, 12, 3), 200, np.uint8)
    out = np.hstack([left, gap, mid, gap, right])
    dst = os.path.join(HERE, name + "_diff.png")
    cv2.imwrite(dst, out)
    print("  -> %s" % dst)
    return rem, total


if __name__ == "__main__":
    for n in sys.argv[1:] or ["p36", "p46"]:
        process(n)

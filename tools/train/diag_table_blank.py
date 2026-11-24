# -*- coding: utf-8 -*-
"""
diag_table_blank.py — 复现"含表格照片识别为空白页"。

严格按 ScanEnhancer.kt / ScanPipeline.kt 的参数逐级复刻黑白链路，
逐级转储，定位内容在哪一步被洗掉。

输入：用户提供的照片（剪贴板预览版，与真机原图同构图）。
链路：decode(长边2000) → 纸面四边形检测(代理) → warp → Lanczos预放大到4000
      → estimateBackground → divide → flattenResidual → liftPaperWhiteGray
      → 迟滞Sauvola → CC去噪 → 摩尔纹滤波 → 贴边黑带 → 桥接
"""
import cv2
import numpy as np
import os
import sys

SRC = r"C:\Users\zwhco\.workbuddy\clipboard-images\clipboard-2026-10-28T13-33-24-333Z-4bd49b51.jpg"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_tableblank")
os.makedirs(OUT, exist_ok=True)

def dump(name, img):
    p = os.path.join(OUT, name)
    if img.dtype == np.float32:
        cv2.imwrite(p, np.clip(img, 0, 255).astype(np.uint8))
    else:
        cv2.imwrite(p, img)
    return p

def stats(name, img):
    if img.dtype == np.float32:
        a = np.clip(img, 0, 255)
    else:
        a = img.astype(np.float32)
    print(f"  [{name}] shape={img.shape} P1={np.percentile(a,1):.1f} P50={np.percentile(a,50):.1f} "
          f"P85={np.percentile(a,85):.1f} P99={np.percentile(a,99):.1f} min={a.min():.1f} max={a.max():.1f}")

# ---------------- 常量（与 Kotlin 逐字对齐） ----------------
BG_EDGE, BG_K_DIV, BG_K_MAX, BG_SIGMA_DIV = 1000, 12, 151, 6.0
RES_EDGE, RES_K_DIV, RES_K_MAX, RES_SIGMA_DIV = 600, 8, 151, 8.0
RES_MAX_GAIN, RES_PAPER_PCT = 2.6, 85.0
PAPER_TARGET, PAPER_PCT, LIFT_MAX_GAIN = 252.0, 85.0, 1.25
BIN_K_STRONG, BIN_K_WEAK, BIN_R, BIN_MIN_AREA = 0.34, 0.18, 128.0, 4

def percentile_u8(gray8, p):
    hist = np.bincount(gray8.reshape(-1), minlength=256)
    target = gray8.size * (p / 100.0)
    acc = 0.0
    for i in range(256):
        acc += hist[i]
        if acc >= target:
            return float(i)
    return 255.0

def estimate_background(src_bgr, edge, k_div, k_max, sigma_div):
    """对应 estimateBackgroundAt：低分辨率上逐通道 close+高斯，再放大回去。"""
    longest = max(src_bgr.shape[:2])
    f = min(1.0, edge / longest)
    small = cv2.resize(src_bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1.0 else src_bgr.copy()
    sl = max(small.shape[:2])
    k = int(sl / k_div)
    k = max(31, min(k_max, k))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), max(k / sigma_div, 3.0))
    out = cv2.resize(bg, (src_bgr.shape[1], src_bgr.shape[0]), interpolation=cv2.INTER_LINEAR) if f < 1.0 else bg
    return np.maximum(out, 1.0)

def flatten_residual(bgr):
    """对应 flattenResidual：二级背景场，gain = clamp(P85/局部场, 1, 2.6)，只提亮。"""
    f32 = bgr.astype(np.float32)
    field = estimate_background(f32, RES_EDGE, RES_K_DIV, RES_K_MAX, RES_SIGMA_DIV)
    field_gray = cv2.cvtColor(np.clip(field, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    small = cv2.resize(field_gray, (160, 160), interpolation=cv2.INTER_AREA)
    p = percentile_u8(small, RES_PAPER_PCT)
    if p <= 1.0:
        return bgr
    gain = np.clip(p / np.maximum(field, 1.0), 1.0, RES_MAX_GAIN)
    out = f32 * gain
    return out  # float32

def lift_paper_white_gray(gray_f32):
    small_src = np.clip(gray_f32, 0, 255).astype(np.uint8)
    small = cv2.resize(small_src, (160, 160), interpolation=cv2.INTER_AREA)
    p = percentile_u8(small, PAPER_PCT)
    if p <= 1.0:
        return gray_f32, 1.0
    gain = min(PAPER_TARGET / p, LIFT_MAX_GAIN)
    if gain > 1.0:
        return gray_f32 * gain, gain
    return gray_f32, 1.0

def sauvola_threshold(mean, std, k):
    return mean * (1.0 - k) + mean * std * k / BIN_R

def binarize_black_white(gray_u8, tag=""):
    """对应 binarizeBlackWhite（迟滞 Sauvola 全链）。返回最终二值图与诊断信息。"""
    g32 = gray_u8.astype(np.float32)
    longest = max(gray_u8.shape[:2])
    win = max(15, min(201, longest // 65))
    if win % 2 == 0:
        win += 1
    mean = cv2.boxFilter(g32, -1, (win, win))
    mean_sq = cv2.boxFilter(g32 * g32, -1, (win, win))
    std = np.maximum(mean_sq - mean * mean, 0.0)
    std = np.sqrt(std)

    t_strong = sauvola_threshold(mean, std, BIN_K_STRONG)
    t_weak = sauvola_threshold(mean, std, BIN_K_WEAK)
    strong = (g32 < t_strong).astype(np.uint8) * 255
    weak = (g32 < t_weak).astype(np.uint8) * 255
    print(f"  [{tag}] win={win} strong_px={int((strong>0).sum())} weak_px={int((weak>0).sum())}")
    dump(f"{tag}_strong.png", strong)
    dump(f"{tag}_weak.png", weak)

    # 迭代膨胀 ∩ weak（传递闭包）
    seed = strong.copy()
    kernel = np.ones((3, 3), np.uint8)
    prev = -1
    for _ in range(64):
        grown = cv2.dilate(seed, kernel)
        grown = cv2.min(grown, weak)
        cnt = int((grown > 0).sum())
        seed = grown
        if cnt == prev:
            break
        prev = cnt
    ink = 255 - seed  # 纸=255 / 墨=0

    # CC 面积去噪（BIN_MIN_AREA=4）
    n, labels, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < BIN_MIN_AREA:
            ink[labels == i] = 255

    # 摩尔纹开-闭（核 = min(分辨率核, 笔画宽-1)）
    ink_m = (255 - ink).astype(np.uint8)
    sw = estimate_stroke_width(ink_m)
    res_k = max(3, min(6, longest // 1000))
    moire_k = max(1, min(6, min(res_k, int(sw - 1.0))))
    if moire_k >= 3:
        mk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (moire_k, moire_k))
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, mk)
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, mk)
    print(f"  [{tag}] strokeW={sw:.2f} moireK={moire_k}")

    # 贴边黑带
    ink = remove_border_bands(ink)

    # 墨内微隙桥接
    bridge = (255 - ink).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bridge = cv2.morphologyEx(bridge, cv2.MORPH_CLOSE, k3)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(bridge, connectivity=8)
    for i in range(1, n2):
        if st2[i, cv2.CC_STAT_AREA] < BIN_MIN_AREA:
            bridge[lab2 == i] = 255
    ink = 255 - bridge
    return ink, sw

def estimate_stroke_width(ink_mask):
    longest = max(ink_mask.shape[:2])
    if longest > 800:
        f = 800.0 / longest
        small = cv2.resize(ink_mask, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        _, small = cv2.threshold(small, 127, 255, cv2.THRESH_BINARY)
    else:
        small = ink_mask.copy()
    if int((small > 0).sum()) == 0:
        return 10.0
    dist = cv2.distanceTransform(small, cv2.DIST_L2, 3)
    m = dist[small > 0].mean() if cv2.countNonZero(small) else 10.0
    return m * 4.0

def remove_border_bands(binimg):
    h, w = binimg.shape[:2]
    ink = (255 - binimg).astype(np.uint8)
    n, labels, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    remove = np.zeros(n, bool)
    for i in range(1, n):
        x, y, cw, ch, area = st[i, 0], st[i, 1], st[i, 2], st[i, 3], st[i, 4]
        touches = x == 0 or y == 0 or x + cw >= w or y + ch >= h
        if not touches or area < w * h * 0.005:
            continue
        horiz = cw >= w * 0.95 and ch >= h * 0.005
        vert = ch >= h * 0.95 and cw >= w * 0.005
        if horiz or vert:
            remove[i] = True
    if remove.any():
        m = remove[labels]
        ink[m] = 0
    return (255 - ink).astype(np.uint8)

# ---------------- 主流程 ----------------
def main():
    src = cv2.imread(SRC)
    if src is None:
        print("无法读取源图", SRC); sys.exit(1)
    print(f"源图: {src.shape[1]}x{src.shape[0]}")

    # 1) 模拟应用端 decode：长边压到 2000（对应 LOAD_MAX_EDGE=3200 对 3000x4000 的 2x 抽样）
    long_edge = max(src.shape[:2])
    f = 2000.0 / long_edge
    if f < 1.0:
        src = cv2.resize(src, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    print(f"decode 后: {src.shape[1]}x{src.shape[0]}")
    dump("0_decode.png", src)

    # 2) 纸面四边形检测（代理：亮度阈值 + 最大轮廓 + 多边形逼近）
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    quad = None
    for eps in (0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        box = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
        quad = box
    # 排序 tl,tr,br,bl
    s = quad.sum(axis=1); d = np.diff(quad, axis=1).reshape(-1)
    tl = quad[np.argmin(s)]; br = quad[np.argmax(s)]
    tr = quad[np.argmin(d)]; bl = quad[np.argmax(d)]
    quad = np.array([tl, tr, br, bl], dtype=np.float32)
    print("quad:", quad.tolist())

    # 3) warp（对应 warpToRect：按边长定输出尺寸，长边上限 4000）
    e_top = np.linalg.norm(quad[1] - quad[0]); e_bot = np.linalg.norm(quad[2] - quad[3])
    e_l = np.linalg.norm(quad[3] - quad[0]); e_r = np.linalg.norm(quad[2] - quad[1])
    tw = (e_top + e_bot) / 2; th = (e_l + e_r) / 2
    scale = min(1.0, 4000.0 / max(tw, th))
    tw, th = int(tw * scale), int(th * scale)
    dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(src, M, (tw, th))
    print(f"warp: {tw}x{th}")
    dump("1_warped.png", warped)

    # 4) 黑白预放大（targetLongEdge=4000, Lanczos4）
    cur_long = max(warped.shape[:2])
    if 4000 > cur_long:
        f4 = 4000.0 / cur_long
        warped = cv2.resize(warped, None, fx=f4, fy=f4, interpolation=cv2.INTER_LANCZOS4)
    print(f"预放大后: {warped.shape[1]}x{warped.shape[0]}")
    dump("2_preupscale.png", warped)

    # 5) 增强链
    bgr = warped.astype(np.float32)
    bg = estimate_background(bgr, BG_EDGE, BG_K_DIV, BG_K_MAX, BG_SIGMA_DIV)
    dump("3_background.png", np.clip(bg, 0, 255).astype(np.uint8))
    normalized = bgr / np.maximum(bg, 1.0) * 255.0
    print("归一化后:"); stats("normalized", normalized)
    dump("4_normalized.png", normalized)

    flattened = flatten_residual(normalized)
    print("平坦化后:"); stats("flattened", flattened)
    dump("5_flattened.png", flattened)

    gray_n = cv2.cvtColor(np.clip(flattened, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    lifted, gain = lift_paper_white_gray(gray_n.astype(np.float32))
    print(f"提白 gain={gain:.3f}"); stats("lifted", lifted)
    gray_u8 = np.clip(lifted, 0, 255).astype(np.uint8)
    dump("6_gray_before_bin.png", gray_u8)

    ink_img, sw = binarize_black_white(gray_u8, tag="bin")
    black_ratio = (ink_img == 0).mean()
    print(f"最终黑占比: {black_ratio*100:.2f}%")
    dump("7_final_bw.png", ink_img)

if __name__ == "__main__":
    main()

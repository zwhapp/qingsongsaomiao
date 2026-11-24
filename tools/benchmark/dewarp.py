# -*- coding: utf-8 -*-
"""通用曲面展平（dewarp）：从图像自身估计逐列垂直弯曲场并拉平文字行。

设计原则（避免"针对自己生成器"的自证陷阱）：
  - **不读** manifest 的 scene/amp/seed 等任何生成参数；
  - 只用图像自身的纸内墨迹分布；
  - 全部场景同一组参数（无弯曲时自然退化为恒等，不伤正常页）。

踩坑记录（务必保留，避免重复）：
  1. 逐条带互相关求"绝对位移"→ 文字行垂直周期性导致跨行错锁；
  2. 相邻条带累积 → 文字内容沿 x 变化使累积漂移，正常页也算出 60px 假曲率；
  3. 投影锐度判据用 np.roll（循环卷绕）↔ 实际应用用 cv2.remap（边界复制），
     两者信号不一致 → 峰值位置错、正常页被强扭。★ 判据必须与实际重采样同口径。

最终方案 —— 投影锐度优化（与 DocumentGeometry.projectionScore 同判据，remap 口径）：
  1. 纸内墨迹掩膜 ink（85 分位纸白、最大亮区、闭+腐蚀，口径同 diag_skew_ink）。
  2. 参数化锅底场：抛物线 s(x)=amp*(1-(2x/w-1)^2)，中间最大、两端为 0。
     真实书页锅底形即此几何；单参数 amp 不过拟合、不针对任何生成器。
  3. 目标函数：按场用 cv2.remap 拉平 ink 后「行投影减平滑基线的残差方差」
     （行越对齐越大）。★ 与最终 unwarp 用同一 remap 路径，信号一致。
  4. 只搜 amp>=0（下凹；上凸书页极少且会被门限挡住）；粗扫+细化。
  5. 三重门限防误伤：锐度绝对增益、相对增益、动态范围均需达标，否则恒等返回。
  6. 双线性重采样原图：out(x,y)=src(x, y+s[x])，BORDER_REPLICATE。

本模块纯 Python/OpenCV，是 Kotlin 端 DocumentGeometry.dewarp 的离线参照。
"""
import cv2
import numpy as np


def ink_mask(gray):
    """纸面内墨迹掩膜（uint8 0/255），无文档返回 None。口径同 diag_skew_ink。"""
    g = gray.astype(np.float32)
    paper = float(np.percentile(g, 85))
    if paper < 40:
        return None
    bright = (g >= 0.75 * paper).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    if n <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    page = (lab == largest).astype(np.uint8)
    page = cv2.morphologyEx(page, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    interior = cv2.erode(page, np.ones((5, 5), np.uint8))
    ink = ((g < 0.60 * paper) & (interior > 0)).astype(np.uint8)
    if ink.sum() < 0.0015 * ink.size:
        return None
    return ink


def _remap_rows(src, field):
    """按垂直场拉平 2D 图（remap 口径，与 unwarp 一致）。"""
    h, w = src.shape
    xs = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    base_y = np.repeat(np.arange(h, dtype=np.float32)[:, None], w, axis=1)
    map_y = np.clip(base_y + field[None, :], 0, h - 1).astype(np.float32)
    return cv2.remap(src, xs, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)


def _row_sharpness(ink, field):
    """按弯曲场拉平 ink 后，行投影的高频残差方差（越大=行越平直）。"""
    warped = _remap_rows(ink, field)
    proj = warped.sum(axis=1, dtype=np.float32)
    h = len(proj)
    k = max(9, (h // 12) | 1)
    base = cv2.GaussianBlur(proj.reshape(-1, 1), (1, k), 0,
                            borderType=cv2.BORDER_REPLICATE).ravel()
    return float((proj - base).var())


def _parabola(w, amp):
    """中间为 1、两端为 0 的锅底形场，幅度 amp（px）。"""
    t = (np.arange(w, dtype=np.float32) / max(1, w - 1)) * 2.0 - 1.0
    return (amp * (1.0 - t * t)).astype(np.float32)


def estimate_bend(gray, max_amp=None, coarse_step=2.0, debug=False):
    """估计逐列垂直弯曲场 s[x]（float32，长度=w；s>0=该列内容下移）。

    返回 (field, info)；无可靠文档/无显著弯曲时返回全零场。
    """
    h, w = gray.shape
    ink = ink_mask(gray)
    if ink is None:
        return np.zeros(w, np.float32), {"ok": False, "reason": "no ink"}

    if max_amp is None:
        max_amp = max(8.0, 0.11 * w)     # 416 图约 45px，覆盖强弯曲

    # 缩小图搜索（判据对分辨率不敏感，纯提速）；场幅度按 scale 折算
    SIDE = 320
    f = min(1.0, SIDE / float(max(w, h)))
    iw, ih = max(1, int(w * f)), max(1, int(h * f))
    work = cv2.resize(ink, (iw, ih), interpolation=cv2.INTER_NEAREST) if f < 1.0 else ink
    a2i = 1.0 / f                        # info 幅度 → 原图像素

    amps_work = np.arange(0, max_amp * f + 1e-6, coarse_step * f)
    scores = np.array([_row_sharpness(work, _parabola(iw, a)) for a in amps_work])
    base_score = float(scores[0])        # amp=0
    best_i = int(np.argmax(scores))
    best_amp_w = float(amps_work[best_i])
    best_score = float(scores[best_i])

    # 细化：峰值 ±1 粗步内 1px 步长
    lo = max(0.0, best_amp_w - coarse_step * f)
    hi = best_amp_w + coarse_step * f
    fine = np.arange(lo, hi + 1e-6, max(0.5 * f, 0.25))
    fs = np.array([_row_sharpness(work, _parabola(iw, a)) for a in fine])
    if len(fs) and fs.max() > best_score:
        best_amp_w = float(fine[int(np.argmax(fs))])
        best_score = float(fs.max())

    gain = best_score - base_score
    rel = gain / max(base_score, 1.0)
    dyn = float(scores.max() - scores.min())   # 锐度动态范围：弯曲页大、正常页小

    # 三重门限：增益绝对值 + 相对增益 + 动态范围（防正常页被误扭）
    apply = (best_amp_w >= 1.5 * f and gain >= 6.0 and rel >= 0.10 and dyn >= 9.0)
    if apply:
        field = _parabola(w, best_amp_w * a2i)
    else:
        field = np.zeros(w, np.float32)

    info = {
        "ok": bool(apply), "amp_px": round(best_amp_w * a2i, 2),
        "sharp_base": round(base_score, 1), "sharp_best": round(best_score, 1),
        "gain": round(gain, 1), "rel_gain": round(rel, 3), "dyn": round(dyn, 1),
        "pp_px": round(float(np.percentile(field, 95) - np.percentile(field, 5)), 2),
        "ink": int(ink.sum()),
    }
    return field, info


def unwarp(bgr, field, interp=cv2.INTER_LINEAR):
    """按弯曲场反向重采样拉平：out(x,y)=src(x, y+s[x])。"""
    h, w = bgr.shape[:2]
    if field is None or not np.any(field):
        return bgr.copy()
    xs = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    base_y = np.repeat(np.arange(h, dtype=np.float32)[:, None], w, axis=1)
    map_y = np.clip(base_y + field[None, :], 0, h - 1).astype(np.float32)
    return cv2.remap(bgr, xs, map_y, interp, borderMode=cv2.BORDER_REPLICATE)


def dewarp(bgr, coarse_step=2.0, debug=False):
    """纯几何版（不推荐）：BGR 图 → (拉平图, 弯曲场, info)。

    ★ 离线证实纯几何判据无法区分"真弯曲"与"文字排布差异"（正常页也会
    产生更高的假锐度增益），会误伤正常页。**实际采用 [dewarp_ocr_feedback]。**
    保留此函数仅供对拍/复现踩坑过程。
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    field, info = estimate_bend(gray, coarse_step=coarse_step, debug=debug)
    return unwarp(bgr, field), field, info


# ============================================================
# OCR 反馈闭环（★ 实际采用方案）
# ============================================================
def feedback_score(lines):
    """OCR 结果的反馈分：置信度加权的归一化字符数。

    既奖励识别出的字符数，又惩罚低置信；对弯曲页拉平后字符数骤增、
    置信度上升 → 分数显著高于未拉平。
    """
    from ocr_util import normalize
    return sum(float(sc) * len(normalize(t)) for t, sc, _ in lines)


def dewarp_ocr_feedback(bgr, ocr_lines_fn, amps=(0, 8, 16, 24, 32)):
    """OCR 反馈闭环选最优锅底幅度（★ 推荐入口）。

    @param bgr: 输入图（BGR）
    @param ocr_lines_fn: 回调，输入 BGR 图返回 [(text, score, box), ...]
                         端侧传 ML Kit/Android OCR 封装，离线传 ocr_util.ocr_lines
    @param amps: 候选锅底幅度（px，原图坐标）；0=不拉平
    @return (拉平图, 选中幅度, info)
    """
    h, w = bgr.shape[:2]
    best_score, best_amp, best_flat = -1.0, 0, bgr.copy()
    detail = []
    for amp in amps:
        flat = unwarp(bgr, _parabola(w, amp)) if amp else bgr.copy()
        sc = feedback_score(ocr_lines_fn(flat))
        detail.append((amp, round(sc, 1)))
        if sc > best_score:
            best_score, best_amp, best_flat = sc, amp, flat
    info = {"ok": best_amp > 0, "amp_px": best_amp,
            "feedback": round(best_score, 1), "detail": detail,
            "n_ocr": len(amps)}
    return best_flat, best_amp, info

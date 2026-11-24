# -*- coding: utf-8 -*-
"""轻松扫描 · 扫描算法离线 benchmark（统一入口 / 基线锁定 / 回归对比）。

这是报告第 4 节落地路线"第一步"的交付物：把散落在 tools/train/diag_*.py
里的验证口径收敛成一个可复现的入口，输出固定指标集，并把当前代码状态锁定为
基线。后续任何端正/增强/边界算法改动，都用它裁决"是否真的改进"。

设计原则：
  1. 评测函数原样复用仓库已验证实现（见每个函数的 SOURCE 注释），口径不另造；
  2. 只报告能离线复现的指标；需要 OCR / 真机 / 模型的指标列为 "pending"，
     不伪造数值、不假装达标；
  3. 控制台输出全英文（规避 Windows GBK），JSON 写 UTF-8；
  4. 不修改任何被测源码，只读 tools/ 下的样本与模型。

用法（必须用带 cv2/litert 的解释器）：
  PY=/c/Users/zwhco/.workbuddy/binaries/python/envs/default/Scripts/python.exe

  # 跑一次并打印结果（不落盘）
  $PY tools/benchmark/run_benchmark.py

  # 跑一次并锁定为基线
  $PY tools/benchmark/run_benchmark.py --save-baseline v1.5.21-57

  # 与已锁基线对比（改动后裁决用）
  $PY tools/benchmark/run_benchmark.py --compare v1.5.21-57
"""
import argparse
import io
import json
import os
import sys
import time
import datetime

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", ".."))
TOOLS = os.path.join(PROJ, "tools")
MANIFEST = os.path.join(HERE, "benchmark_manifest.json")
BASE_DIR = os.path.join(HERE, "baselines")
VIS_DIR = os.path.join(HERE, "out")

GPL_MODEL = os.path.join(PROJ, "_model_dl", "model.tflite")
V3_MODEL = os.path.join(TOOLS, "train", "out_v3", "doc_seg_quant.tflite")

INPUT_SIZE, INFER_MAX_EDGE = 256, 2000
SKEW_MAX_EDGE = 1000


# ============================================================
# 指标定义（口径/方向/目标，与《扫描算法对标分析.html》第 3.1 表一致）
# ============================================================
METRIC_DEFS = {
    "boundary_iou_vs_gpl": {
        "desc": "预测 Quad 与 GPL 分割模型参考基准的掩膜交并比（256 空间）。"
                "GPL 不可外发但作独立评估基准有效，是边界算法的有效裁决列。",
        "unit": "IoU", "direction": "higher", "target": 0.85,
        "source": "compare3way.quad_iou (GPL ref)", "tool": "eval_real.py / compare3way.py",
    },
    "boundary_iou_vs_gt": {
        "desc": "预测 Quad 与 real_labels.json 的掩膜交并比（256 空间）。"
                "注意：该 GT 疑为 textseed 回标（自证），textseed 的该项≈1.0 不可作质量证据，"
                "仅供观察模型与回标源的一致性。",
        "unit": "IoU", "direction": "higher", "target": None,
        "source": "compare3way.quad_iou (self-referential GT)", "tool": "real_labels.json",
    },
    "corner_err_pct": {
        "desc": "4 角平均欧氏距离 / 图像短边",
        "unit": "%", "direction": "lower", "target": 2.0,
        "source": "derived", "tool": "real_labels.json",
    },
    "hit_rate": {
        "desc": "成功返回可信 Quad 的样本占比",
        "unit": "ratio", "direction": "higher", "target": 0.95,
        "source": "detector != None", "tool": "benchmark",
    },
    "skew_err_deg": {
        "desc": "合成旋转回归 |估计角 - GT 角|",
        "unit": "deg", "direction": "lower", "target": 1.0,
        "source": "diag_skew_ink synthetic", "tool": "diag_skew_ink.py",
    },
    "paper_uniformity_gap": {
        "desc": "去阴影后 空白区纸面 - 文字区纸面（分块 P90 口径）",
        "unit": "gray level", "direction": "lower", "target": 0.5,
        "source": "two_scale_test.paper_gap", "tool": "two_scale_test.py",
    },
    "bin_black_cc": {
        "desc": "二值化黑连通域个数（越少越连贯，须防过糊）",
        "unit": "count", "direction": "lower", "target": None,
        "source": "diag_bin_hyst", "tool": "diag_bin_hyst.py",
    },
    "gt_boundary_iou": {
        "desc": "预测 Quad 与渲染真值四角的 IoU（无自证），分场景统计",
        "unit": "IoU", "direction": "higher", "target": 0.90,
        "source": "render_truth perspective dst", "tool": "gen_gt_samples.py",
    },
    "gt_ocr_cer": {
        "desc": "端到端 OCR 字符错误率（渲染真值文本 vs rapidocr 识别）",
        "unit": "CER", "direction": "lower", "target": 0.15,
        "source": "rapidocr + render_truth gt_text", "tool": "gt_samples",
    },
    "dewarp_curved_cer": {
        "desc": "曲面展平后曲面场景 CER（OCR 反馈闭环选锅底幅度）",
        "unit": "CER", "direction": "lower", "target": 0.10,
        "source": "dewarp_ocr_feedback", "tool": "dewarp.py",
    },
    "glare_contrast_gain": {
        "desc": "反光抑制后高光区文字对比度提升量（paper中位数-ink中位数）",
        "unit": "gray levels", "direction": "higher", "target": 60,
        "source": "glare_pairs (paired control)", "tool": "glare.py",
        "note": "价值指标用视觉对比度而非 CER——rapidocr 对保留信息的高光鲁棒，"
                "信息丢失的高光不可逆；CER 在两类场景都无区分度。",
    },
    "glare_safety_worsened": {
        "desc": "反光算法套到真实GT页后 CER 劣化>0.02 的页数（须为0）",
        "unit": "pages", "direction": "lower", "target": 0,
        "source": "gt_samples safety check", "tool": "glare.py",
    },
}

# 明确标注当前离线环境无法复现的指标，不伪造数值
PENDING_METRICS = {
    "orientation_accuracy": {"reason": "0/90/180 GT 标签未建（GT 集当前仅 ±30° 倾斜，无横躺/倒立真值）"},
    "e2e_latency_ms": {"reason": "端侧 onStage 打点需真机，Python 复刻计时仅作相对参考，不作验收"},
}
# 已解锁（2026-11-18 装 rapidocr-onnxruntime + 渲染真值 GT 集）：
#   - high_light_ocr_chars / ocr_cer → 见 result["gt_ocr"]
#   - 边界 IoU 自证问题 → 见 result["gt_boundary"]（渲染真值）


# ============================================================
# 几何 / 检测器  —— SOURCE: tools/train/compare3way.py（已验证复刻）
# ============================================================
def order_corners(pts):
    pts = np.asarray(pts, dtype=float)
    s = pts.sum(axis=1)
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    m = np.ones(len(pts), bool)
    m[np.argmin(s)] = False
    m[np.argmax(s)] = False
    rem = pts[m]
    d = rem[:, 1] - rem[:, 0]
    return np.array([tl, rem[np.argmin(d)], br, rem[np.argmax(d)]])


def quad_mask(quad, shape):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(quad)).astype(np.int32)], 1)
    return m.astype(bool)


def quad_iou(a, b, shape):
    if a is None or b is None:
        return None
    ma, mb = quad_mask(a, shape), quad_mask(b, shape)
    u = (ma | mb).sum()
    return float((ma & mb).sum() / u) if u else None


def corner_err_pct(pred, gt, shape):
    """4 角平均欧氏距离 / 短边。pred/gt 均在 shape(=256) 空间。"""
    if pred is None or gt is None:
        return None
    p = np.asarray(pred, float)
    g = np.asarray(gt, float)
    if p.shape != (4, 2) or g.shape != (4, 2):
        return None
    short = min(shape[0], shape[1])
    d = np.sqrt(((p - g) ** 2).sum(axis=1)).mean()
    return float(d / short * 100.0)


def _to_256(quad, orig):
    """原图坐标 quad → 256 空间（GT quad256 已是该空间）。"""
    if quad is None:
        return None
    w, h = orig
    return np.asarray(quad, float) * np.array([256.0 / w, 256.0 / h])


def ml_quad(model_path, img):
    """SOURCE: compare3way.ml_quad —— ML 分割（GPL 基准 / v3 候选）。"""
    from ai_edge_litert.interpreter import Interpreter
    h, w = img.shape[:2]
    sc = min(1.0, INFER_MAX_EDGE / max(h, w))
    work = cv2.resize(img, (max(int(w * sc), 1), max(int(h * sc), 1))) if sc < 1.0 else img
    sx, sy = w / work.shape[1], h / work.shape[0]
    rgb = cv2.cvtColor(cv2.resize(work, (INPUT_SIZE, INPUT_SIZE)), cv2.COLOR_BGR2RGB)
    it = Interpreter(model_path=model_path)
    it.allocate_tensors()
    ii, oi = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    it.set_tensor(ii, (rgb.astype(np.float32) / 255.0)[None])
    it.invoke()
    lg = it.get_tensor(oi)[0, :, :, 0]
    prob = 1.0 / (1.0 + np.exp(-lg))
    pf = cv2.resize(prob, (work.shape[1], work.shape[0]))
    binary = (pf > 0.5).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    cs, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    ia = work.shape[0] * work.shape[1]
    a = cv2.contourArea(c)
    if a < ia * 0.15 or a > ia * 0.97:
        return None
    ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    n = len(ap)
    if n == 4:
        q = ap.reshape(-1, 2).astype(float)
    elif 5 <= n <= 12:
        q = cv2.boxPoints(cv2.minAreaRect(c)).astype(float)
    else:
        return None
    return order_corners(q * np.array([sx, sy]))


def text_quad(img):
    """SOURCE: compare3way.text_quad —— TextSeedDetector 复刻（分发版实际用）。"""
    h, w = img.shape[:2]
    k = min(1.0, 1200.0 / max(h, w))
    work = cv2.resize(img, (max(int(w * k), 1), max(int(h * k), 1)),
                      interpolation=cv2.INTER_AREA) if k < 1.0 else img
    wh, ww = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kern)
    _, strokes = cv2.threshold(bh, 20, 255, cv2.THRESH_BINARY)
    density = cv2.GaussianBlur(strokes, (61, 61), 0)
    _, blocks = cv2.threshold(density, 12, 255, cv2.THRESH_BINARY)
    kb = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_CLOSE, kb)
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_OPEN, kb)
    image_area = ww * wh
    n, lab, stats, _ = cv2.connectedComponentsWithStats(blocks, 8)
    text_mask = np.zeros((wh, ww), np.uint8)
    ok = False
    for i in range(1, n):
        if stats[i, 4] >= image_area * 0.004 and stats[i, 2] >= 10 and stats[i, 3] >= 6:
            text_mask[lab == i] = 255
            ok = True
    if not ok:
        return None
    est_w, est_h = max(int(ww * 0.15), 8), max(int(wh * 0.15), 8)
    small = cv2.resize(gray, (est_w, est_h), interpolation=cv2.INTER_AREA)
    kd = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    paper_small = cv2.dilate(small, kd)
    paper_small = cv2.GaussianBlur(paper_small, (0, 0), 3)
    paper = cv2.resize(paper_small, (ww, wh), interpolation=cv2.INTER_LINEAR)
    paper_mask = (gray >= (paper.astype(np.float32) * 0.92)).astype(np.uint8)
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(paper_mask, 8)
    overlap = np.bincount(lab2.ravel(), weights=text_mask.ravel() > 0, minlength=n2)
    best, best_ov = -1, 0
    for i in range(1, n2):
        if stats2[i, 4] < image_area * 0.05:
            continue
        if overlap[i] > best_ov:
            best_ov, best = overlap[i], i
    if best < 0:
        return None
    fg = (lab2 == best).astype(np.uint8) * 255
    k11 = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k11)
    cs, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    r = cv2.contourArea(c) / image_area
    if r < 0.10 or r > 0.97:
        return None
    ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    n = len(ap)
    if n == 4:
        q = ap.reshape(-1, 2).astype(float)
    elif 5 <= n <= 12:
        q = cv2.boxPoints(cv2.minAreaRect(c)).astype(float)
    else:
        return None
    return order_corners(q / np.array([ww, wh]) * np.array([w, h]))


# ============================================================
# 倾角 —— SOURCE: tools/train/diag_skew_ink.py（已验证复刻）
# ============================================================
def methodA_hough(img):
    import math
    h, w = img.shape[:2]
    k = min(1.0, SKEW_MAX_EDGE / max(h, w))
    work = cv2.resize(img, (max(int(w * k), 1), max(int(h * k), 1))) if k < 1.0 else img
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    bin_ = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 15.0)
    klen = int(min(40.0, max(8.0, work.shape[1] / 30.0)))
    bin_ = cv2.morphologyEx(bin_, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
    lines = cv2.HoughLinesP(bin_, 1, math.pi / 180, 60,
                            minLineLength=work.shape[1] / 6.0, maxLineGap=20.0)
    if lines is None or len(lines) == 0:
        return 0.0
    cands = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if abs(ang) <= 45.0:
            cands.append((ang, math.hypot(x2 - x1, y2 - y1)))
    if not cands:
        return 0.0
    peak = max(range(-11, 11),
               key=lambda b: sum(l for a, l in cands if b * 4 <= a < (b + 1) * 4))
    center = peak * 4.0 + 2.0
    cluster = sorted([(a, l) for a, l in cands if abs(a - center) <= 8.0])
    if not cluster:
        return 0.0
    total = sum(l for _, l in cluster)
    acc = 0.0
    for a, l in cluster:
        acc += l
        if acc >= total / 2:
            return a
    return cluster[-1][0]


def _ink_mask(gray):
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
    interior = cv2.erode(page, np.ones((7, 7), np.uint8))
    ink = ((g < 0.60 * paper) & (interior > 0)).astype(np.uint8)
    if ink.sum() < 0.002 * ink.size:
        return None
    return ink


def _proj_score(ink, angle_deg, smooth_h=None):
    import math
    h, w = ink.shape
    nw = int(abs(math.cos(math.radians(angle_deg))) * w +
             abs(math.sin(math.radians(angle_deg))) * h) + 2
    nh = int(abs(math.sin(math.radians(angle_deg))) * w +
             abs(math.cos(math.radians(angle_deg))) * h) + 2
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    rot = cv2.warpAffine(ink, M, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)
    proj = rot.sum(axis=1, dtype=np.float64)
    if smooth_h is None:
        smooth_h = max(7, nh // 30) | 1
    ps = cv2.boxFilter(proj.reshape(-1, 1).astype(np.float32), -1,
                       (1, smooth_h), borderType=cv2.BORDER_REPLICATE).ravel()
    resid = proj - ps
    return float(resid.var())


def methodC_ink_proj(img):
    h, w = img.shape[:2]
    k = min(1.0, SKEW_MAX_EDGE / max(h, w))
    work = cv2.resize(img, (max(int(w * k), 1), max(int(h * k), 1)),
                      interpolation=cv2.INTER_AREA) if k < 1.0 else img
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    ink = _ink_mask(gray)
    if ink is None:
        return 0.0
    ih, iw = ink.shape
    k2 = min(1.0, 400.0 / max(ih, iw))
    if k2 < 1.0:
        ink = cv2.resize(ink, (max(int(iw * k2), 1), max(int(ih * k2), 1)),
                         interpolation=cv2.INTER_NEAREST)
    best_a, best_s = 0.0, -1.0
    for a in range(-45, 46, 3):
        sc = _proj_score(ink, float(a))
        if sc > best_s:
            best_s, best_a = sc, float(a)
    fine_a, fine_s = best_a, best_s
    for a in np.arange(best_a - 3.0, best_a + 3.01, 0.25):
        sc = _proj_score(ink, float(a))
        if sc > fine_s:
            fine_s, fine_a = sc, float(a)
    return float(fine_a)


# ============================================================
# 增强质量 —— SOURCE: diag_bin_hyst.py / two_scale_test.py
# ============================================================
def estimate_background(bgr, edge=1000, kdiv=12, kmax=151, sigdiv=6.0):
    h, w = bgr.shape[:2]
    f = min(1.0, edge / max(h, w))
    small = cv2.resize(bgr, (max(int(w * f), 1), max(int(h * f), 1)),
                       interpolation=cv2.INTER_AREA) if f < 1.0 else bgr.copy()
    sl = max(small.shape[:2])
    k = int(np.clip(sl // kdiv, 31, kmax))
    if k % 2 == 0:
        k += 1
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kern)
    small = cv2.GaussianBlur(small, (0, 0), max(k / sigdiv, 3.0))
    return np.maximum(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
                      if f < 1.0 else small, 1.0)


def flatten_residual(bgr, edge=600, kdiv=8, kmax=151, sigdiv=8.0, max_gain=1.5):
    f32 = bgr.astype(np.float32)
    field = estimate_background(f32, edge, kdiv, kmax, sigdiv)
    m = float(field.mean())
    gain = np.clip(m / np.maximum(field, 1e-6), 1.0, max_gain).astype(np.float32)
    return np.clip(f32 * gain, 0, 255).astype(np.uint8)


def lift_paper_white_gray(gray, pctl=85.0, target=252.0, max_gain=1.25):
    small = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)
    p = float(np.percentile(small, pctl))
    if p <= 1.0:
        return gray
    gain = min(target / p, max_gain)
    return np.clip(gray.astype(np.float32) * gain, 0, 255).astype(np.uint8) if gain > 1.0 else gray


def prep_gray(path):
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    bg = estimate_background(bgr)
    norm = np.clip(bgr.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255).astype(np.uint8)
    norm = flatten_residual(norm)
    return lift_paper_white_gray(cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY))


def sauvola(gray, k=0.28, r=128.0, win_div=65, lo=15, hi=201):
    g = gray.astype(np.float32)
    win = int(np.clip(max(gray.shape) // win_div, lo, hi))
    if win % 2 == 0:
        win += 1
    mean = cv2.boxFilter(g, -1, (win, win))
    mean_sq = cv2.boxFilter(g * g, -1, (win, win))
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0))
    return np.where(g > mean * (1 - k) + mean * std * (k / r), 255, 0).astype(np.uint8)


def cc_denoise(binary, min_area=4):
    ink = (binary == 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    out = binary.copy()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            out[lab == i] = 255
    return out


def bin_current(gray):
    return cv2.medianBlur(sauvola(gray, 0.28), 3)


def bin_hyst(gray):
    """SOURCE: diag_bin_hyst.hysteresis(0.34,0.18) —— 现行采用的迟滞方案。"""
    g = gray.astype(np.float32)
    win = int(np.clip(max(gray.shape) // 65, 15, 201))
    if win % 2 == 0:
        win += 1
    mean = cv2.boxFilter(g, -1, (win, win))
    mean_sq = cv2.boxFilter(g * g, -1, (win, win))
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0))
    ks, kw, r = 0.34, 0.18, 128.0
    strong = (g < mean * (1 - ks) + mean * std * (ks / r)).astype(np.uint8)
    weak = (g < mean * (1 - kw) + mean * std * (kw / r)).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, 8)
    keep = np.isin(lab, np.unique(lab[strong > 0]))
    out = cc_denoise(np.where(keep, 0, 255).astype(np.uint8), 4)
    mk = int(np.clip(max(out.shape) // 1000, 3, 6))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
    return cv2.morphologyEx(cv2.morphologyEx(out, cv2.MORPH_OPEN, kern), cv2.MORPH_CLOSE, kern)


def black_cc_count(binary):
    n, _ = cv2.connectedComponents((binary == 0).astype(np.uint8), 8)
    return int(n - 1)


def paper_gap(bgr, tile=96):
    """SOURCE: two_scale_test.paper_gap —— 分块局部高分位纸面亮度落差。"""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    dense, blank = [], []
    for y in range(0, H - tile + 1, tile):
        for x0 in range(0, W - tile + 1, tile):
            t = g[y:y + tile, x0:x0 + tile]
            ink = float((t < 128).mean())
            paper = float(np.percentile(t, 90))
            if paper < 100:
                continue
            if 0.05 <= ink <= 0.35:
                dense.append(paper)
            elif ink < 0.01:
                blank.append(paper)
    d = float(np.mean(dense)) if dense else 0.0
    b = float(np.mean(blank)) if blank else 0.0
    return d, b, b - d


def de_shadow(bgr, mode="two"):
    """SOURCE: two_scale_test.de_shadow_two_scale —— 两级去阴影。"""
    x = bgr.astype(np.float32)
    bg1 = estimate_bg(x, 1000, 12, 151, 6.0)
    n = np.clip(x / bg1 * 255.0, 0, 255)
    if mode == "two":
        bg2 = estimate_bg(n, 800, 8, 201, 8.0)
        n = np.clip(n / bg2 * float(bg2.mean()), 0, 255)
    n8 = n.astype(np.uint8)
    _, _, _ = (None, None, None)
    # percentile_white(85,252,1.25)
    v = float(np.percentile(cv2.cvtColor(n8, cv2.COLOR_BGR2GRAY), 85))
    if v > 1:
        gain = min(252.0 / v, 1.25)
        if gain > 1.0:
            n8 = np.clip(n8.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return n8


def estimate_bg(x, edge, k_div, k_max, sigma_div=6.0):
    return estimate_background(x, edge, k_div, k_max, sigma_div)


# ============================================================
# 主评测
# ============================================================
def load_manifest():
    with io.open(MANIFEST, encoding="utf-8") as f:
        m = json.load(f)
    for s in m["samples"]:
        p = os.path.join(PROJ, s["path_rel"])
        if not os.path.exists(p):
            raise RuntimeError("missing sample: %s" % p)
    return m


def run_boundary(m, do_vis=True):
    """边界识别：GPL 基准 / v3 候选 / textseed（分发版实际）三方对比。"""
    detectors = [
        ("gpl", lambda img: ml_quad(GPL_MODEL, img) if os.path.exists(GPL_MODEL) else None),
        ("v3", lambda img: ml_quad(V3_MODEL, img) if os.path.exists(V3_MODEL) else None),
        ("textseed", text_quad),
    ]
    result = {name: [] for name, _ in detectors}
    for s in m["samples"]:
        img = cv2.imread(os.path.join(PROJ, s["path_rel"]))
        if img is None:
            continue
        orig = s["gt"]["orig"] if s["has_gt"] else [img.shape[1], img.shape[0]]
        gt256 = np.asarray(s["gt"]["quad256"], float) if s["has_gt"] else None
        gt256 = order_corners(gt256) if gt256 is not None else None
        # 先算 GPL 参考框（有效裁决基准），供所有检测器计算 vs_gpl IoU
        gpl_q = None
        if os.path.exists(GPL_MODEL):
            try:
                gpl_q = _to_256(ml_quad(GPL_MODEL, img), orig)
            except Exception as e:
                print("  WARN gpl ref failed on %s: %s" % (s["id"], e))
        gpl256 = order_corners(gpl_q) if gpl_q is not None else None
        vis_polys = [("gt", gt256, (0, 255, 0))]
        for name, det in detectors:
            t0 = time.perf_counter()
            try:
                q = det(img)
            except Exception as e:
                print("  WARN detector %s failed on %s: %s" % (name, s["id"], e))
                q = None
            dt = (time.perf_counter() - t0) * 1000.0
            q256 = _to_256(q, orig)
            # vs GPL（有效裁决列）：gpl 自身该列记 1.0
            if name == "gpl":
                iou_gpl = 1.0 if q256 is not None else None
            else:
                iou_gpl = quad_iou(q256, gpl256, (256, 256)) if gpl256 is not None else None
            # vs GT（自证列，仅观察）
            iou_gt = quad_iou(q256, gt256, (256, 256)) if s["has_gt"] else None
            cerr = corner_err_pct(q256, gt256, (256, 256)) if s["has_gt"] else None
            result[name].append({
                "id": s["id"], "category": s["category"], "has_gt": s["has_gt"],
                "hit": q is not None, "iou_vs_gpl": iou_gpl, "iou_vs_gt": iou_gt,
                "corner_err_pct": cerr, "ms": round(dt, 1),
            })
            if q is not None:
                vis_polys.append((name, np.asarray(q, float),
                                  {"gpl": (0, 0, 255), "v3": (255, 0, 255),
                                   "textseed": (255, 128, 0)}[name]))
        if do_vis:
            vis = img.copy()
            lw = max(2, img.shape[1] // 400)
            for label, poly, col in vis_polys:
                if poly is None:
                    continue
                pts = np.asarray(poly, np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [pts], True, col, lw)
                tl = tuple(int(v) for v in np.asarray(poly, float).min(axis=0))
                cv2.putText(vis, label, (max(0, tl[0]), max(16, tl[1] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, max(0.6, lw / 3.2), col, lw)
            vw = 900
            vis = cv2.resize(vis, (vw, int(vw * img.shape[0] / img.shape[1])))
            cv2.imwrite(os.path.join(VIS_DIR, "boundary_%s.jpg" % s["id"]), vis)

    summary = {}
    for name, _ in detectors:
        rows = result[name]
        g = [r for r in rows if r["has_gt"]]
        ig = [r["iou_vs_gpl"] for r in g if r["iou_vs_gpl"] is not None]
        it = [r["iou_vs_gt"] for r in g if r["iou_vs_gt"] is not None]
        cerrs = [r["corner_err_pct"] for r in g if r["corner_err_pct"] is not None]
        summary[name] = {
            "hit_rate": round(sum(r["hit"] for r in rows) / len(rows), 3) if rows else None,
            "mean_iou_vs_gpl": round(float(np.mean(ig)), 4) if ig else None,
            "mean_iou_vs_gt": round(float(np.mean(it)), 4) if it else None,
            "mean_corner_err_pct": round(float(np.mean(cerrs)), 3) if cerrs else None,
            "mean_ms": round(float(np.mean([r["ms"] for r in rows])), 1) if rows else None,
            "n_gt": len(g),
        }
    return {"per_sample": result, "summary": summary}


def run_skew(m):
    import math
    # 真值集合：合成旋转 -15°（diag_skew_ink 同款回归）
    syn = []
    for s in m["samples"]:
        if not s["has_gt"] or s["category"] == "curved_book":
            continue
        img = cv2.imread(os.path.join(PROJ, s["path_rel"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        rot = cv2.warpAffine(img, M, (nw, nh), borderValue=(0, 0, 0))
        gt = -15.0
        aA, aC = methodA_hough(rot), methodC_ink_proj(rot)
        syn.append({"id": s["id"], "gt_deg": gt,
                    "est_A_hough": round(aA, 2), "est_C_ink": round(aC, 2),
                    "err_A": round(abs(aA - gt), 2), "err_C": round(abs(aC - gt), 2)})
    # 真图输出值（无 GT，仅记录）
    real = []
    for s in m["samples"]:
        img = cv2.imread(os.path.join(PROJ, s["path_rel"]))
        if img is None:
            continue
        real.append({"id": s["id"],
                     "A_hough": round(methodA_hough(img), 2),
                     "C_ink": round(methodC_ink_proj(img), 2)})
    summary = {
        "mean_err_A_hough": round(float(np.mean([r["err_A"] for r in syn])), 2) if syn else None,
        "mean_err_C_ink": round(float(np.mean([r["err_C"] for r in syn])), 2) if syn else None,
        "n_synthetic": len(syn),
    }
    return {"synthetic": syn, "realtime": real, "summary": summary}


def run_enhance(m, do_vis=True):
    uniform, bincmp = [], []
    for s in m["samples"]:
        if not s["has_gt"]:
            continue
        path = os.path.join(PROJ, s["path_rel"])
        img = cv2.imread(path)
        if img is None:
            continue
        # 纸面均匀度：放大到 4000px（与 two_scale_test 一致）
        f = 4000.0 / max(img.shape[:2])
        big = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC) if f > 1 else img
        raw_d, raw_b, raw_gap = paper_gap(big)
        t0 = time.perf_counter()
        sh = de_shadow(big, "two")
        sh_ms = (time.perf_counter() - t0) * 1000.0
        sh_d, sh_b, sh_gap = paper_gap(sh)
        uniform.append({"id": s["id"], "raw_gap": round(raw_gap, 2),
                        "deshadow_gap": round(sh_gap, 2), "deshadow_ms": round(sh_ms, 1),
                        "raw_paper_dense": round(raw_d, 1), "raw_paper_blank": round(raw_b, 1),
                        "sh_paper_dense": round(sh_d, 1), "sh_paper_blank": round(sh_b, 1)})

        # 二值化：现行 vs 迟滞（同 ROI 口径，统计黑 CC）
        gray = prep_gray(path)
        if gray is not None:
            b0, b1 = bin_current(gray), bin_hyst(gray)
            bincmp.append({"id": s["id"],
                           "ink_pct_current": round(float((b0 == 0).mean() * 100), 2),
                           "ink_pct_hyst": round(float((b1 == 0).mean() * 100), 2),
                           "cc_current": black_cc_count(b0),
                           "cc_hyst": black_cc_count(b1)})
            if do_vis:
                small = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5,
                                   interpolation=cv2.INTER_AREA)
                s0 = cv2.resize(b0, (small.shape[1], small.shape[0]))
                s1 = cv2.resize(b1, (small.shape[1], small.shape[0]))
                row = np.hstack([small, s0, s1])
                cv2.imwrite(os.path.join(VIS_DIR, "enhance_%s.jpg" % s["id"]), row)

    summary = {
        "mean_deshadow_gap": round(float(np.mean([r["deshadow_gap"] for r in uniform])), 2)
                             if uniform else None,
        "mean_raw_gap": round(float(np.mean([r["raw_gap"] for r in uniform])), 2)
                        if uniform else None,
    }
    return {"paper_uniformity": uniform, "binarization": bincmp, "summary": summary}


GT_MANIFEST = os.path.join(HERE, "gt_samples", "gt_samples_manifest.json")


def load_gt_manifest():
    if not os.path.exists(GT_MANIFEST):
        return None
    with io.open(GT_MANIFEST, encoding="utf-8") as f:
        return json.load(f)


def run_gt_boundary(gtm, do_vis=True):
    """在渲染真值 GT 集上评边界检测（IoU/角点误差/命中），分场景统计。GT 来自渲染 dst，无自证。"""
    if gtm is None:
        return None
    from collections import defaultdict
    detectors = [
        ("gpl", lambda img: ml_quad(GPL_MODEL, img) if os.path.exists(GPL_MODEL) else None),
        ("v3", lambda img: ml_quad(V3_MODEL, img) if os.path.exists(V3_MODEL) else None),
        ("textseed", text_quad),
    ]
    result = {name: [] for name, _ in detectors}
    for s in gtm["samples"]:
        path = os.path.join(PROJ, s["path_rel"])
        img = cv2.imread(path)
        if img is None:
            continue
        gt256 = order_corners(np.asarray(s["quad256"], float))
        vis = img.copy()
        lw = max(2, img.shape[1] // 300)
        cv2.polylines(vis, [np.round(gt256 * (img.shape[1] / 256.0)).astype(np.int32)],
                      True, (0, 255, 0), lw)
        for name, det in detectors:
            try:
                q = det(img)
            except Exception:
                q = None
            q256 = _to_256(q, [img.shape[1], img.shape[0]])
            iou = quad_iou(q256, gt256, (256, 256))
            cerr = corner_err_pct(q256, gt256, (256, 256))
            result[name].append({
                "id": s["id"], "scene": s["category"], "hit": q is not None,
                "iou": iou, "corner_err_pct": cerr,
            })
            if q is not None:
                cv2.polylines(vis, [np.asarray(q, np.int32)], True,
                              {"gpl": (0, 0, 255), "v3": (255, 0, 255),
                               "textseed": (255, 128, 0)}[name], lw)
        if do_vis:
            cv2.imwrite(os.path.join(VIS_DIR, "gtbound_%s.jpg" % s["id"]), vis)

    summary = {}
    for name, _ in detectors:
        rows = result[name]
        ious = [r["iou"] for r in rows if r["iou"] is not None]
        cerrs = [r["corner_err_pct"] for r in rows if r["corner_err_pct"] is not None]
        by_scene = defaultdict(list)
        for r in rows:
            if r["iou"] is not None:
                by_scene[r["scene"]].append(r["iou"])
        summary[name] = {
            "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
            "mean_corner_err_pct": round(float(np.mean(cerrs)), 3) if cerrs else None,
            "hit_rate": round(sum(r["hit"] for r in rows) / len(rows), 3) if rows else None,
            "iou_by_scene": {k: round(float(np.mean(v)), 3) for k, v in by_scene.items()},
        }
    return {"per_sample": result, "summary": summary}


def run_ocr(gtm, do_vis=True):
    """OCR 端到端：每张真值样本算 CER + 可识字数的场景均值，并量化反光场景。"""
    if gtm is None:
        return None
    from ocr_util import cer, ocr_texts, ocr_chars, ocr_lines
    from collections import defaultdict
    rows = []
    for s in gtm["samples"]:
        path = os.path.join(PROJ, s["path_rel"])
        img = cv2.imread(path)
        if img is None:
            continue
        texts = ocr_texts(img)
        hyp = "".join(texts)
        rows.append({
            "id": s["id"], "scene": s["category"],
            "gt_chars": len(s["gt_text"]),
            "ocr_chars": ocr_chars(img),
            "cer": round(cer(s["gt_text"], hyp), 3),
        })
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r["scene"]].append(r)
    summary = {
        "mean_cer": round(float(np.mean([r["cer"] for r in rows])), 3) if rows else None,
        "cer_by_scene": {k: round(float(np.mean([r["cer"] for r in v])), 3)
                         for k, v in by_scene.items()},
        "reflection_mean_cer": round(float(np.mean([r["cer"] for r in by_scene["reflection"]])), 3)
                               if by_scene.get("reflection") else None,
        "n": len(rows),
    }
    return {"per_sample": rows, "summary": summary}


def run_dewarp(gtm, do_vis=True):
    """曲面展平（OCR 反馈闭环）：逐样本对拍 dewarp 前后 CER + 选中幅度。"""
    if gtm is None:
        return None
    import dewarp as dw
    from ocr_util import cer, ocr_lines, ocr_texts, normalize
    from collections import defaultdict

    def fb(img):
        return sum(float(sc) * len(normalize(t)) for t, sc, _ in ocr_lines(img))

    amps = (0, 8, 16, 24, 32)
    rows = []
    for s in gtm["samples"]:
        img = cv2.imread(os.path.join(PROJ, s["path_rel"]))
        if img is None:
            continue
        gt = s["gt_text"]
        cb = round(cer(gt, "".join(ocr_texts(img))), 3)
        # 闭环选 amp
        best_sc, best_amp, best_flat = -1.0, 0, img
        for amp in amps:
            flat = dw.unwarp(img, dw._parabola(img.shape[1], amp)) if amp else img
            sc = fb(flat)
            if sc > best_sc:
                best_sc, best_amp, best_flat = sc, amp, flat
        ca = round(cer(gt, "".join(ocr_texts(best_flat))), 3)
        row = {"id": s["id"], "scene": s["category"],
               "cer_before": cb, "cer_after": ca,
               "delta": round(ca - cb, 3), "sel_amp": best_amp,
               "feedback": round(best_sc, 1)}
        rows.append(row)
        if do_vis and s["category"] == "curved" and cb > 0.05:
            cv2.imwrite(os.path.join(VIS_DIR, "dewarp_%s.jpg" % s["id"]),
                        np.hstack([img, best_flat]))

    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r["scene"]].append(r)
    summary = {
        "mean_cer_before": round(float(np.mean([r["cer_before"] for r in rows])), 3) if rows else None,
        "mean_cer_after": round(float(np.mean([r["cer_after"] for r in rows])), 3) if rows else None,
        "curved_cer_before": round(float(np.mean([r["cer_before"] for r in by_scene["curved"]])), 3)
                             if by_scene.get("curved") else None,
        "curved_cer_after": round(float(np.mean([r["cer_after"] for r in by_scene["curved"]])), 3)
                            if by_scene.get("curved") else None,
        "cer_by_scene_before": {k: round(float(np.mean([r["cer_before"] for r in v])), 3)
                                for k, v in by_scene.items()},
        "cer_by_scene_after": {k: round(float(np.mean([r["cer_after"] for r in v])), 3)
                               for k, v in by_scene.items()},
        "n_ocr_per_sample": len(amps),
        "n": len(rows),
    }
    return {"per_sample": rows, "summary": summary}


def run_glare(gtm, do_vis=True):
    """P0 反光抑制：①配对集高光区对比度恢复 ②真实GT页零误伤检查。
    
    指标用"高光区文字对比度"而非 CER——已验证 rapidocr 对信息仍在的高光
    几乎不掉 CER、信息丢失的高光不可逆，故 CER 不是反光抑制的有效价值指标。
    """
    import glare as gmod
    from ocr_util import cer, ocr_texts
    from collections import defaultdict

    pair_mf = os.path.join(HERE, "glare_pairs", "glare_pairs_manifest.json") if "HERE" in globals() \
        else os.path.join(os.path.dirname(os.path.abspath(__file__)), "glare_pairs", "glare_pairs_manifest.json")
    if not os.path.exists(pair_mf):
        return None
    with io.open(pair_mf, encoding="utf-8") as f:
        pm = json.load(f)

    def hi_mask(s, h, w):
        cx, cy = s["center"]
        sg = s["sigma"]
        xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        return np.exp(-(((xx - cx) / sg) ** 2 + ((yy - cy) / (sg * 1.3)) ** 2)) > 0.5

    def contrast(g, base_g, mask):
        ink, paper = base_g < 128, base_g > 200
        iv, pv = g[ink & mask], g[paper & mask]
        if len(iv) < 10 or len(pv) < 10:
            return None
        return float(np.median(pv) - np.median(iv))

    pair_rows = []
    by_alpha = defaultdict(lambda: {"cb": [], "ca": [], "applied": 0, "skip": defaultdict(int)})
    for s in pm["samples"]:
        img = cv2.imread(os.path.join(PROJ, s["path_rel"]))
        base = cv2.imread(os.path.join(PROJ, s["base_path_rel"]))
        if img is None or base is None:
            continue
        bg = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
        h, w = bg.shape
        hm = hi_mask(s, h, w)
        out, info = gmod.suppress_glare(img)
        g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        cb, ca = contrast(g0, bg, hm), contrast(g1, bg, hm)
        a = s["alpha"]
        if cb is not None:
            by_alpha[a]["cb"].append(cb)
            by_alpha[a]["ca"].append(ca)
        by_alpha[a]["applied"] += int(info["applied"])
        if info.get("skip_reason"):
            by_alpha[a]["skip"][info["skip_reason"]] += 1
        pair_rows.append({
            "id": s["id"], "alpha": a, "info_kept": s["info_kept"],
            "contrast_before": None if cb is None else round(cb, 1),
            "contrast_after": None if ca is None else round(ca, 1),
            "applied": info["applied"], "skip": info.get("skip_reason"),
        })
        if do_vis and s["id"].endswith("_v0"):
            cv2.imwrite(os.path.join(VIS_DIR, "glare_%s.jpg" % s["id"]), np.hstack([img, out]))

    contrast_by_alpha = {}
    for a in sorted(by_alpha):
        v = by_alpha[a]
        if v["cb"]:
            contrast_by_alpha[str(a)] = {
                "before": round(float(np.mean(v["cb"])), 1),
                "after": round(float(np.mean(v["ca"])), 1),
                "gain": round(float(np.mean(v["ca"]) - np.mean(v["cb"])), 1),
                "applied": v["applied"], "n": len(v["cb"]),
                "skip": dict(v["skip"]),
            }

    # ② 真实 GT 页零误伤：CER 劣化页数（用传入的 gtm）
    safety_rows = []
    worse = 0
    if gtm:
        for s in gtm["samples"]:
            img = cv2.imread(os.path.join(PROJ, s["path_rel"]))
            if img is None:
                continue
            out, info = gmod.suppress_glare(img)
            cb = round(cer(s["gt_text"], "".join(ocr_texts(img))), 3)
            ca = round(cer(s["gt_text"], "".join(ocr_texts(out))), 3)
            d = round(ca - cb, 3)
            if d > 0.02:
                worse += 1
            safety_rows.append({"id": s["id"], "scene": s["category"],
                                "cer_before": cb, "cer_after": ca, "delta": d,
                                "applied": info["applied"]})
    summary = {
        "contrast_by_alpha": contrast_by_alpha,
        "safety_worsened_pages": worse,
        "safety_n_pages": len(safety_rows),
        "paired_n": len(pair_rows),
    }
    return {"paired": pair_rows, "safety": safety_rows, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-baseline", metavar="NAME",
                    help="把本次结果锁定为 baselines/<NAME>.json")
    ap.add_argument("--compare", metavar="NAME",
                    help="与 baselines/<NAME>.json 对比，输出改进/回退裁决")
    ap.add_argument("--no-vis", action="store_true", help="不生成对拍拼图")
    args = ap.parse_args()

    os.makedirs(VIS_DIR, exist_ok=True)
    os.makedirs(BASE_DIR, exist_ok=True)
    m = load_manifest()

    print("=" * 66)
    print("QSS DOC-SCAN BENCHMARK  id=%s  lock=%s" %
          (m["benchmark_id"], m["version_lock"]))
    print("python=%s cv2=%s numpy=%s" % (sys.version.split()[0], cv2.__version__, np.__version__))
    print("=" * 66)

    gtm = load_gt_manifest()
    if gtm:
        print("GT truth set: %d samples across %d scenes (source=%s)" %
              (gtm["n_samples"], len(gtm["scenes"]), gtm["gt_source"]))

    t0 = time.perf_counter()
    boundary = run_boundary(m, do_vis=not args.no_vis)
    skew = run_skew(m)
    enhance = run_enhance(m, do_vis=not args.no_vis)
    gt_boundary = run_gt_boundary(gtm, do_vis=not args.no_vis) if gtm else None
    gt_ocr = run_ocr(gtm) if gtm else None
    dewarp = run_dewarp(gtm, do_vis=not args.no_vis) if gtm else None
    glare = run_glare(gtm, do_vis=not args.no_vis) if gtm else None
    elapsed = time.perf_counter() - t0

    # 边界表 —— vs_gpl 是有效裁决列，vs_gt 标注为自证
    print("\n[boundary] IoU_vs_GPL (VALID verdict) / IoU_vs_GT (self-ref, observe only)")
    print("  %-12s %11s %11s %10s %9s %10s" %
          ("detector", "IoU/gpl*", "IoU/GT!", "corner%", "hit", "ms"))
    print("  (*) vs independent GPL model = valid.  (!) GT self-referential = observe only.")
    for name in ("gpl", "v3", "textseed"):
        s = boundary["summary"][name]
        print("  %-12s %11s %11s %10s %9s %10s" %
              (name, s["mean_iou_vs_gpl"], s["mean_iou_vs_gt"],
               s["mean_corner_err_pct"], s["hit_rate"], s["mean_ms"]))
        for r in boundary["per_sample"][name]:
            print("      %-20s gpl=%-6s gt=%-6s corner=%-6s hit=%s" %
                  (r["id"], r["iou_vs_gpl"], r["iou_vs_gt"],
                   r["corner_err_pct"], r["hit"]))

    print("\n[skew] synthetic -15 deg regression")
    print("  %-20s %8s %10s %10s" % ("id", "GT", "err_A", "err_C"))
    for r in skew["synthetic"]:
        print("  %-20s %8s %10s %10s" % (r["id"], r["gt_deg"], r["err_A"], r["err_C"]))
    print("  mean err A=%.2f  C=%.2f  (n=%d)" %
          (skew["summary"]["mean_err_A_hough"], skew["summary"]["mean_err_C_ink"],
           skew["summary"]["n_synthetic"]))

    print("\n[enhance] paper gap (lower=more uniform) + binarization CC")
    print("  %-20s %10s %12s %12s" % ("id", "raw_gap", "deshadow", "cc(cur/hyst)"))
    for u in enhance["paper_uniformity"]:
        bc = next((b for b in enhance["binarization"] if b["id"] == u["id"]), None)
        cc = "%s/%s" % (bc["cc_current"], bc["cc_hyst"]) if bc else "-"
        print("  %-20s %10s %12s %12s" %
              (u["id"], u["raw_gap"], u["deshadow_gap"], cc))

    if gt_boundary:
        print("\n[TRUE GT boundary] IoU vs render-truth (no self-reference)")
        print("  %-12s %9s %10s %9s" % ("detector", "IoU", "corner%", "hit"))
        for name in ("gpl", "v3", "textseed"):
            s = gt_boundary["summary"][name]
            print("  %-12s %9s %10s %9s" %
                  (name, s["mean_iou"], s["mean_corner_err_pct"], s["hit_rate"]))
            print("      by scene: " + "  ".join(
                "%s=%s" % (k, v) for k, v in s["iou_by_scene"].items()))
        # 逐场景命中率（textseed 分发版实际）
        print("  textseed hit by scene: " + "  ".join(
            "%s=%s" % (sc, round(sum(r["hit"] for r in gt_boundary["per_sample"]["textseed"]
                                     if r["scene"] == sc) /
                                 max(1, sum(1 for r in gt_boundary["per_sample"]["textseed"]
                                            if r["scene"] == sc)), 2))
            for sc in sorted({r["scene"] for r in gt_boundary["per_sample"]["textseed"]})))

    if gt_ocr:
        print("\n[OCR end-to-end] CER (lower=better) + reflection impact")
        print("  mean CER = %s  (n=%d)" %
              (gt_ocr["summary"]["mean_cer"], gt_ocr["summary"]["n"]))
        print("  CER by scene: " + "  ".join(
            "%s=%s" % (k, v) for k, v in gt_ocr["summary"]["cer_by_scene"].items()))

    if dewarp:
        ds = dewarp["summary"]
        print("\n[DEWARP via OCR feedback] CER before -> after (lower=better)")
        print("  curved CER: %s -> %s  (delta=%s)" %
              (ds["curved_cer_before"], ds["curved_cer_after"],
               round(ds["curved_cer_after"] - ds["curved_cer_before"], 3)))
        print("  ALL    CER: %s -> %s" % (ds["mean_cer_before"], ds["mean_cer_after"]))
        print("  by scene after: " + "  ".join(
            "%s=%s" % (k, v) for k, v in ds["cer_by_scene_after"].items()))
        print("  OCR calls/sample=%d (feedback closed loop)" % ds["n_ocr_per_sample"])

    if glare:
        gs = glare["summary"]
        print("\n[GLARE suppression] highlight-zone text contrast (higher=clearer)")
        for a, v in gs["contrast_by_alpha"].items():
            print("  alpha=%-4s contrast %5.1f -> %5.1f (gain %+5.1f)  applied %d/%d  skip=%s" %
                  (a, v["before"], v["after"], v["gain"], v["applied"], v["n"], v["skip"]))
        print("  safety: CER worsened pages = %d/%d (0 = no harm on real pages)" %
              (gs["safety_worsened_pages"], gs["safety_n_pages"]))
        print("  NOTE: CER is NOT the value metric here (rapidocr robust to retained-info glare;")
        print("        info-lost glare is irreversible). Value = visual contrast recovery.")

    print("\n[pending metrics - NOT fabricated]")
    for k, v in PENDING_METRICS.items():
        print("  %-24s %s" % (k, v["reason"]))

    result = {
        "schema": 1,
        "benchmark_id": m["benchmark_id"],
        "version_lock": m["version_lock"],
        "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "env": {"python": sys.version.split()[0], "cv2": cv2.__version__,
                "numpy": np.__version__},
        "manifest_sha": os.path.getsize(MANIFEST),
        "gt_provenance": m.get("gt_provenance"),
        "metric_defs": METRIC_DEFS,
        "pending_metrics": PENDING_METRICS,
        "boundary": boundary, "skew": skew, "enhance": enhance,
        "gt_provenance_truth": gtm.get("gt_note") if gtm else None,
        "gt_boundary": gt_boundary, "gt_ocr": gt_ocr, "dewarp": dewarp,
        "glare": glare,
        "elapsed_sec": round(elapsed, 1),
    }

    if args.save_baseline:
        out = os.path.join(BASE_DIR, args.save_baseline + ".json")
        with io.open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
            f.write("\n")
        print("\nBASELINE SAVED:", out)

    if args.compare:
        base_path = os.path.join(BASE_DIR, args.compare + ".json")
        if not os.path.exists(base_path):
            print("baseline not found:", base_path)
            sys.exit(2)
        with io.open(base_path, encoding="utf-8") as f:
            base = json.load(f)
        print("\n" + "=" * 66)
        print("REGRESSION VERDICT vs", args.compare)
        print("=" * 66)
        verdicts = []
        # 逐指标对比：boundary 三个检测器的 iou/corner/hit、skew、enhance
        def cmp_scalar(label, cur, old, direction, fmt="%.4f"):
            if cur is None or old is None:
                print("  %-42s %s (missing)" % (label, "SKIP"))
                return
            d = cur - old
            if direction == "higher":
                good = d > 1e-6
                bad = d < -1e-6
            else:
                good = d < -1e-6
                bad = d > 1e-6
            tag = "IMPROVE" if good else ("REGRESS" if bad else "FLAT")
            verdicts.append(tag)
            print("  %-42s %s -> %s  (delta %+0.4f) %s" %
                  (label, fmt % old, fmt % cur, d, tag))

        for name in ("gpl", "v3", "textseed"):
            cs, bs = boundary["summary"][name], base["boundary"]["summary"][name]
            cmp_scalar("boundary.%s.iou_vs_gpl(VALID)" % name, cs["mean_iou_vs_gpl"],
                       bs["mean_iou_vs_gpl"], "higher")
            # vs_gt 自证列仍对比（用于发现回标源稳定性），但不计入裁决口径说明
            if name != "gpl":
                cmp_scalar("boundary.%s.iou_vs_gt(self-ref)" % name, cs["mean_iou_vs_gt"],
                           bs["mean_iou_vs_gt"], "higher")
            cmp_scalar("boundary.%s.corner_err" % name, cs["mean_corner_err_pct"],
                       bs["mean_corner_err_pct"], "lower")
        cmp_scalar("skew.err_A", skew["summary"]["mean_err_A_hough"],
                   base["skew"]["summary"]["mean_err_A_hough"], "lower")
        cmp_scalar("skew.err_C", skew["summary"]["mean_err_C_ink"],
                   base["skew"]["summary"]["mean_err_C_ink"], "lower")
        cmp_scalar("enhance.deshadow_gap", enhance["summary"]["mean_deshadow_gap"],
                   base["enhance"]["summary"]["mean_deshadow_gap"], "lower")
        # 真值 GT 集指标（旧基线无此字段则跳过）
        bg = base.get("gt_boundary")
        if gt_boundary and bg:
            for name in ("gpl", "v3", "textseed"):
                cmp_scalar("gt_boundary.%s.iou(TRUTH)" % name,
                           gt_boundary["summary"][name]["mean_iou"],
                           bg["summary"][name]["mean_iou"], "higher")
        bo = base.get("gt_ocr")
        if gt_ocr and bo:
            cmp_scalar("gt_ocr.mean_CER", gt_ocr["summary"]["mean_cer"],
                       bo["summary"]["mean_cer"], "lower")
            if gt_ocr["summary"].get("reflection_mean_cer") is not None:
                cmp_scalar("gt_ocr.reflection_CER",
                           gt_ocr["summary"]["reflection_mean_cer"],
                           bo["summary"].get("reflection_mean_cer"), "lower")
        bd = base.get("dewarp")
        if dewarp and bd:
            cmp_scalar("dewarp.curved_CER(after)",
                       dewarp["summary"]["curved_cer_after"],
                       bd["summary"].get("curved_cer_after"), "lower")
            cmp_scalar("dewarp.ALL_CER(after)",
                       dewarp["summary"]["mean_cer_after"],
                       bd["summary"].get("mean_cer_after"), "lower")
        bg = base.get("glare")
        if glare and bg:
            ga, ba = glare["summary"], bg.get("summary", {})
            # 用 alpha=0.7（信息仍在的代表档）的对比度增益做裁决
            gnow = ga.get("contrast_by_alpha", {}).get("0.7", {})
            gold = ba.get("contrast_by_alpha", {}).get("0.7", {})
            if gnow and gold:
                cmp_scalar("glare.contrast_gain(a0.7)", gnow.get("gain"),
                           gold.get("gain"), "higher")
            cmp_scalar("glare.safety_worsened", ga.get("safety_worsened_pages"),
                       ba.get("safety_worsened_pages"), "lower")
        print("\n  IMPROVE=%d REGRESS=%d FLAT=%d" %
              (verdicts.count("IMPROVE"), verdicts.count("REGRESS"), verdicts.count("FLAT")))
        if verdicts.count("REGRESS"):
            print("  >>> 存在回退项，逐条核对是否可接受；不可接受则不要合并该算法改动。")

    print("\nDONE in %.1fs. visuals -> %s" % (elapsed, VIS_DIR))


if __name__ == "__main__":
    main()

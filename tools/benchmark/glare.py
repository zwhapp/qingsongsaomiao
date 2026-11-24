# -*- coding: utf-8 -*-
"""
P0 反光抑制 —— 纯 CV 算法（可移植 Kotlin，不依赖 OCR）。

问题：塑封反光把高光区文字"加性抬亮"冲淡（黑字 50→200，纸面 255），
      信息在轻中度时仍存在（对比度 105→14），只是几乎不可见。
      除法归一化(去阴影)是乘性模型，救不了加性饱和高光。

核心洞察（离线标定，见报告）：
  高光最本质的特征是"连最暗的墨都被抬亮了"。
  局部 min 池化(15x15)：正常页文字区 ≈26，高光区 ≈157(alpha0.5)/192(0.7)/221(0.9)。
  这是可分性极强的判据，天然不会把正常文字/暗角/低清页误判为高光。

方案（纯图像信号，可移植）：
  1. 检测高光掩膜：局部 min 池化 > 门槛 → 该处墨被高光抬亮。
  2. 对比度恢复：仅掩膜内做分位重映射（被抬亮的墨 p5 → 暗墨 40，纸 p95 → 255）。
  3. 信息丢失保护：分位跨度 < 门槛 → 信息已物理洗白，跳过（避免噪声爆炸）。

铁律遵守：
  · 不把任何像素置纯白 255（抬均值→Sauvola 阈值上移→误判更多墨）。
  · 全部来自图像自身局部统计，不用生成器参数 / OCR 闭环
    → 可用 sync_skew.py 逐字同步到 Kotlin 并经 jvmcheck 真跑。
"""
import cv2
import numpy as np

# 参数（离线标定，见 README 与报告）
MINPOOL_KSIZE = 15          # 局部min池化核
GLARE_MINPOOL = 110         # min池化 > 此值 → 墨被高光抬亮（正常页文字区~26）
MIN_GLARE_FRAC = 0.003      # 高光占比低于此值视为无高光，跳过（防误伤）
MASK_ERODE = 2              # 掩膜腐蚀（去孤立噪点）
MASK_CLOSE = 15             # 掩膜闭运算（连成片）
FEATHER = 7                 # 掩膜羽化半径（避免边界硬切）
REMAP_LO_Q = 5.0            # 重映射低分位（墨锚点）
REMAP_HI_Q = 95.0           # 重映射高分位（纸锚点）
REMAP_LO_VAL = 40.0         # 低分位→暗墨（非纯黑，避免噪声爆炸）
REMAP_HI_VAL = 255.0        # 高分位→纸白
MIN_RANGE = 13.0            # 分位跨度低于此值视为信息已丢失，跳过
MAX_INK_FRAC = 0.30         # 重映射后墨占比超此值视为噪声爆炸，回退


def detect_glare_mask(bgr):
    """从图像自身检测高光掩膜。返回 (mask uint8 0/255, info dict)。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # 局部 min 池化：高光区连最暗的墨都被抬亮 → min 显著升高
    ker = np.ones((MINPOOL_KSIZE, MINPOOL_KSIZE), np.uint8)
    local_min = cv2.erode(gray, ker)
    cand = (local_min > GLARE_MINPOOL).astype(np.uint8) * 255
    # 形态学整理：闭运算连片 → 腐蚀去噪
    ker_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MASK_CLOSE, MASK_CLOSE))
    ker_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MASK_ERODE, MASK_ERODE))
    mask = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, ker_c)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker_e)
    frac = float((mask > 0).mean())
    info = {"frac": round(frac, 4), "applied": frac >= MIN_GLARE_FRAC}
    if not info["applied"]:
        return np.zeros_like(mask), info
    return mask, info


def suppress_glare(bgr):
    """主入口：BGR → (抑制后BGR, info)。纯 CV，可移植。"""
    mask, info = detect_glare_mask(bgr)
    if not info["applied"]:
        return bgr.copy(), info

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sel = mask > 0
    vals = gray[sel]
    lo, hi = np.percentile(vals, [REMAP_LO_Q, REMAP_HI_Q])
    info["remap_range"] = round(float(hi - lo), 1)
    if hi - lo < MIN_RANGE:
        # 信息已物理丢失（高光饱和，分位跨度极小）→ 拉伸只放大噪声，跳过
        info["applied"] = False
        info["skip_reason"] = "information_lost"
        return bgr.copy(), info

    # 分位重映射：把被抬亮的墨(lo)压回暗墨，纸(hi)保持亮
    remapped = np.clip((gray - lo) * (REMAP_HI_VAL - REMAP_LO_VAL) / (hi - lo) + REMAP_LO_VAL,
                       0, 255)
    ink_frac = float((remapped[sel] < 110).mean())
    info["ink_frac"] = round(ink_frac, 3)
    if ink_frac > MAX_INK_FRAC:
        info["applied"] = False
        info["skip_reason"] = "noise_explosion"
        return bgr.copy(), info

    # 羽化掩膜，避免硬切边界（保持单通道）
    feathered = cv2.GaussianBlur(mask, (0, 0), FEATHER).astype(np.float32) / 255.0
    out = gray * (1 - feathered) + remapped * feathered
    out = np.clip(out, 0, 255).astype(np.uint8)
    info["delta_mean"] = round(float((out.astype(np.float32) - gray)[sel].mean()), 2)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR), info


if __name__ == "__main__":
    import json
    import io
    import os
    HERE = os.path.dirname(os.path.abspath(__file__))
    PROJ = os.path.dirname(os.path.dirname(HERE))
    mf = os.path.join(HERE, "glare_pairs", "glare_pairs_manifest.json")
    with io.open(mf, encoding="utf-8") as f:
        m = json.load(f)
    print("glare.py self-test: %d samples" % m["n_samples"])
    for s in m["samples"][:6]:
        img = cv2.imread(os.path.join(PROJ, s["path_rel"]))
        out, info = suppress_glare(img)
        print("  %-20s alpha=%.1f kept=%.2f -> det=%s applied=%s range=%s skip=%s" %
              (s["id"], s["alpha"], s["info_kept"], info["frac"],
               info["applied"], info.get("remap_range"), info.get("skip_reason", "-")))

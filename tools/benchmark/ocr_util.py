# -*- coding: utf-8 -*-
"""OCR 封装 + CER 计算，供 benchmark 与 GT 生成器共用。

后端：rapidocr_onnxruntime（纯 onnxruntime，自带中英文模型，CPU 可用）。
统一接口：ocr_texts(img) -> list[str]；cer(ref, hyp) -> float。

安装：pip install rapidocr-onnxruntime==1.2.3
"""
import re
import unicodedata

_OCR = None


# 2026-12-08 量尺校准（ocr_scale_calib.py）：rapidocr 默认 det_box_thresh=0.5
# 在密集正文页严重漏检——pair10 二值图只检出 10/30+ 行、CER 虚高到 0.71；
# 放宽到 0.2 + unclip=1.4 + 关膨胀后检出 23 行、CER=0.22。12 样本全量验证：
#   p10 0.66→0.26 / p13 0.63→0.05 / p19 0.07→0.017 / 正常页 p12 不恶化。
# loose20max（缩长边到 1600）在 p18 引入误检 0.01→0.08，故不选。
# 所有 benchmark 共用此口径；A/B 必须同版本量尺，禁止与旧 CER 横比。
_DET_PARAMS = dict(det_box_thresh=0.20, det_thresh=0.20,
                   det_unclip_ratio=1.4, det_use_dilation=False)


def get_ocr():
    global _OCR
    if _OCR is None:
        import os
        import rapidocr_onnxruntime as _r
        from rapidocr_onnxruntime import RapidOCR
        # UpdateParameters 要求 det_* 任一出现时必须给 det_model_path
        model = os.path.join(os.path.dirname(_r.__file__),
                             "models", "ch_PP-OCRv3_det_infer.onnx")
        kw = dict(_DET_PARAMS)
        kw["det_model_path"] = model
        _OCR = RapidOCR(**kw)
    return _OCR


def ocr_lines(img_bgr, min_score=0.5):
    """返回 [(text, score, box), ...]，按检测顺序。"""
    res, _ = get_ocr()(img_bgr)
    out = []
    for item in (res or []):
        # rapidocr 1.2.3: [box, text, score_str]
        try:
            box, text, score = item[0], item[1], float(item[2])
        except Exception:
            continue
        if score >= min_score and text:
            out.append((text, score, box))
    return out


def ocr_texts(img_bgr, min_score=0.5):
    return [t for t, _, _ in ocr_lines(img_bgr, min_score)]


def normalize(s):
    """CER 归一化：全角转半角、去空白、统一大小写。中文逐字计。"""
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", "", s)
    return s.lower()


def cer(ref, hyp):
    """字符错误率 = (S+D+I)/len(ref)，0=完全一致。"""
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 0.0 if not h else 1.0
    n, m = len(r), len(h)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            tmp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1,
                        prev + (0 if r[i - 1] == h[j - 1] else 1))
            prev = tmp
    return dp[m] / n


def ocr_chars(img_bgr, min_score=0.5):
    """识别出的字符总数（归一化后，用于反光区可识字数指标）。"""
    return len(normalize("".join(ocr_texts(img_bgr, min_score))))


if __name__ == "__main__":
    import cv2
    img = cv2.imread("/tmp/ocr_test.png")
    print("lines:", ocr_lines(img))
    print("chars:", ocr_chars(img))

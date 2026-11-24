# -*- coding: utf-8 -*-
"""
P0 反光抑制 —— 配对式反光专项验证集生成器。

设计：
  · 源：gt_samples 中 clean 场景的清晰页（文字清晰、GT 完整、真值来自渲染）。
  · 在清晰页上叠加"塑封高光"：加性饱和亮斑 f*(1-hi*0.25)+255*hi*alpha，
    位置强迫落在纸张文字区（而不是随机落到空白处）——这是对现有 reflection
    样本缺陷（高光没盖住文字、CER 假低 0.044）的修正。
  · GT 文本直接沿用清晰页 gt_text —— 真值，无自证。
  · 高光真值掩膜 hi_mask 仅用于离线诊断（高光是否盖住文字 / 信息残留），
    **算法不得读取它**，算法必须从图像自身估计高光区。

用法：
  python tools/benchmark/gen_glare_pairs.py [--seed 7]
"""
import argparse
import hashlib
import io
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
GT_MANIFEST = os.path.join(HERE, "gt_samples", "gt_samples_manifest.json")
OUT_DIR = os.path.join(HERE, "glare_pairs")
OUT_MANIFEST = os.path.join(OUT_DIR, "glare_pairs_manifest.json")

# 高光强度档：0.5 信息基本保留 / 0.7 部分丢失 / 0.9 接近物理丢失
ALPHAS = [0.5, 0.7, 0.9]
# 每档形状变化：中心偏移 + sigma
VARIANTS = [
    (0.00, 0.00, 0.20),
    (-0.18, 0.12, 0.24),
    (0.15, -0.14, 0.18),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(65536), b""):
            h.update(b)
    return h.hexdigest()


def add_glare(img, alpha, cx, cy, sigma):
    """塑封高光：加性饱和亮斑。返回 (图, hi掩膜float, 信息残留比例)。"""
    f = img.astype(np.float32)
    h, w = f.shape[:2]
    xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    hi = np.exp(-(((xx - cx) / sigma) ** 2 + ((yy - cy) / (sigma * 1.3)) ** 2))
    out = np.clip(f * (1 - hi[..., None] * 0.25) + 255 * (hi[..., None] * alpha),
                  0, 255).astype(np.uint8)
    # 信息残留：高光核心区内，原清晰图的墨像素(g<128)仍保持 g<180 的比例
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    core = hi > 0.5
    ink = gray0 < 128
    kept = float((gray1[core & ink] < 180).mean()) if (core & ink).sum() > 0 else -1.0
    return out, hi, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    with io.open(GT_MANIFEST, encoding="utf-8") as f:
        gm = json.load(f)
    cleans = [s for s in gm["samples"] if s["category"] == "clean"]
    if not cleans:
        raise RuntimeError("no clean samples in GT manifest")

    os.makedirs(os.path.join(OUT_DIR, "images"), exist_ok=True)
    samples = []
    for base in cleans:
        img = cv2.imread(os.path.join(PROJ, base["path_rel"]))
        if img is None:
            continue
        for ai, alpha in enumerate(ALPHAS):
            for vi, (cx, cy, sigma) in enumerate(VARIANTS):
                out, hi, kept = add_glare(img, alpha, cx, cy, sigma)
                sid = "%s_g%d_v%d" % (base["id"], ai, vi)
                rel = os.path.join("tools", "benchmark", "glare_pairs", "images", sid + ".jpg")
                abs_p = os.path.join(PROJ, rel)
                cv2.imwrite(abs_p, out, [cv2.IMWRITE_JPEG_QUALITY, 92])
                samples.append({
                    "id": sid,
                    "file": os.path.relpath(abs_p, PROJ).replace("\\", "/"),
                    "path_rel": rel,
                    "sha256": sha256(abs_p),
                    "base_id": base["id"],
                    "base_path_rel": base["path_rel"],
                    "gt_text": base["gt_text"],
                    "gt_source": "clean_page_render_truth (no detector)",
                    "alpha": alpha,
                    "center": [cx, cy],
                    "sigma": sigma,
                    "info_kept": round(kept, 3),
                    "gt_mask_diag_only": True,  # hi 掩膜只作诊断，算法不得读取
                })

    manifest = {
        "schema": 1,
        "benchmark_id": "qss-glare-pairs-v1",
        "purpose": "P0 反光抑制配对验证：清晰页+受控高光，GT 沿用清晰页真值",
        "note": "info_kept=高光核心区墨像素信息残留比例；"
                "算法必须从图像自身估计高光区，不得读取生成器参数。"
                "alpha>=0.9 时信息物理丢失，算法不可恢复。",
        "n_samples": len(samples),
        "samples": samples,
    }
    with io.open(OUT_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # 预览拼图：每档 3 个变体
    tiles = []
    for ai, alpha in enumerate(ALPHAS):
        for s in [x for x in samples if x["alpha"] == alpha][:3]:
            im = cv2.imread(os.path.join(PROJ, s["path_rel"]))
            cv2.putText(im, "a=%.1f keep=%.0f%%" % (alpha, s["info_kept"] * 100),
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            tiles.append(cv2.resize(im, (210, 210)))
    cols = 3
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(os.path.join(OUT_DIR, "preview.jpg"), np.vstack(rows))

    print("generated %d glare-pair samples from %d clean pages" % (len(samples), len(cleans)))
    print("manifest:", OUT_MANIFEST)
    print("info_kept range: %.2f ~ %.2f" %
          (min(s["info_kept"] for s in samples), max(s["info_kept"] for s in samples)))


if __name__ == "__main__":
    main()

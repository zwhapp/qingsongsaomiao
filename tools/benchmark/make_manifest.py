# -*- coding: utf-8 -*-
"""生成/校验 benchmark 样本清单（benchmark_manifest.json）。

- 首次运行：从 tools/train/real_labels.json 读取 4 张 GT 四边形，
  补充 1 张无 GT 的鲁棒性样本，计算每张图的 sha256 + 尺寸后写入清单。
- 再次运行：校验现有清单里的 sha256 与磁盘一致；不一致即报错退出，
  防止基准样本被悄悄替换导致基线失效。

GT 口径：quad256 = 256x256 归一化四边形（4 点，顺序 TL,TR,BR,BL），
         orig = [w, h] 原图尺寸。IoU 在 256x256 空间计算（与 eval_real 一致）。

用法：python tools/benchmark/make_manifest.py [--force]
"""
import io
import json
import os
import sys
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", ".."))
TOOLS = os.path.join(PROJ, "tools")
LABELS = os.path.join(TOOLS, "train", "real_labels.json")
MANIFEST = os.path.join(HERE, "benchmark_manifest.json")

# 场景标签：与报告 3.2 的五类场景对齐。manifest 里只能标注"已有代表样本"的类别，
# 缺口类（反光/低清/曲面/复杂背景）在报告里明确列为待补。
SCENE = {
    "book2_raw.jpg":        {"scene": "书页/装订(曲面雏形)", "category": "curved_book"},
    "photo_moved.jpg":      {"scene": "倾斜拍摄", "category": "tilted"},
    "text_photo_moved.jpg": {"scene": "倾斜+文字页", "category": "tilted_text"},
    "text_photo_full.jpg":  {"scene": "正拍文字页(基准)", "category": "text_flat"},
    "photo_full.jpg":       {"scene": "纯照片页(无GT,鲁棒性)", "category": "photo_nogt"},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jpeg_size(path):
    # 不依赖 PIL/cv2：直接解析 JPEG SOF 标记拿宽高
    with open(path, "rb") as f:
        data = f.read()
    i = 2
    while i < len(data) - 9:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seglen = int.from_bytes(data[i + 2:i + 4], "big")
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                      0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h = int.from_bytes(data[i + 5:i + 7], "big")
            w = int.from_bytes(data[i + 7:i + 9], "big")
            return [w, h]
        i += 2 + seglen
    return None


def build():
    with io.open(LABELS, encoding="utf-8") as f:
        labels = json.load(f)
    samples = []
    for name, meta in SCENE.items():
        path = os.path.join(TOOLS, name)
        if not os.path.exists(path):
            print("SKIP (missing):", name)
            continue
        gt = None
        if name in labels:
            gt = {"quad256": labels[name]["quad256"],
                  "orig": labels[name]["orig"]}
        samples.append({
            "id": name.replace(".jpg", ""),
            "file": name,
            "path_rel": os.path.join("tools", name),
            "sha256": sha256(path),
            "jpeg_size": jpeg_size(path),
            "scene": meta["scene"],
            "category": meta["category"],
            "has_gt": gt is not None,
            "gt": gt,
        })
    return {
        "schema": 2,
        "benchmark_id": "qss-doc-scan-v1",
        "version_lock": "v1.5.21-57",
        "gt_space": 256,
        "gt_provenance": {
            "source": "tools/train/real_labels.json",
            "status": "SELF_REFERENTIAL_SUSPECTED",
            "detail": "经逐点核验，quad256 与 TextSeedDetector 复刻输出偏差 <0.26px(256空间)，"
                      "判定该 GT 为文本种子检测器回标，非独立人工标注。"
                      "因此 textseed 的 'vs GT IoU≈1.0' 属自证，不可作为质量证据；"
                      "裁决请以 'vs GPL 参考基准' 列为准，或后续补真正的人工标注 GT。",
        },
        "note": "IoU 在 256x256 空间计算；GT 来自 real_labels.json（见 gt_provenance）。"
                "另提供以 GPL 分割模型为参考基准的 IoU（GPL 不可外发，但作评估基准有效）。"
                "photo_full 无 GT，仅用于鲁棒性/命中率观察，不计入 IoU 均值。",
        "samples": samples,
    }


def main():
    force = "--force" in sys.argv
    if os.path.exists(MANIFEST) and not force:
        with io.open(MANIFEST, encoding="utf-8") as f:
            old = json.load(f)
        errs = []
        for s in old["samples"]:
            p = os.path.join(PROJ, s["path_rel"])
            if not os.path.exists(p):
                errs.append("MISSING %s" % s["path_rel"])
            elif sha256(p) != s["sha256"]:
                errs.append("CHANGED %s (sha256 mismatch)" % s["path_rel"])
        if errs:
            print("MANIFEST CHECK FAILED:")
            for e in errs:
                print("  ", e)
            print("基准样本被改动。确认无误后用 --force 重新固化（会改基线，需重跑基线）。")
            sys.exit(1)
        print("MANIFEST OK: %d samples, sha256 all match." % len(old["samples"]))
        return
    m = build()
    with io.open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump(m, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("WROTE %s (%d samples)" % (MANIFEST, len(m["samples"])))
    for s in m["samples"]:
        print("  %-20s %-14s GT=%s size=%s" %
              (s["file"], s["category"], s["has_gt"], s["jpeg_size"]))


if __name__ == "__main__":
    main()

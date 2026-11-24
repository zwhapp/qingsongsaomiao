# -*- coding: utf-8 -*-
"""数据集健康度检查：场景均衡 / 配对质量 / 人工转录覆盖 / CER分母可用性。

每次补采后跑，输出 health_report.json 与终端建议。只读数据，不改 manifest。
老 9 组无 scene 字段，按 note 关键词推断（仅统计用，不写回）。
"""
import os
import sys
import json
import collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pairlib as P

REPORT = os.path.join(P.HERE, "health_report.json")

# 从老样本 note 推断场景（只用于统计，不写回 manifest）
NOTE_SCENE = [
    ("表格", "table"), ("keystone", "table"), ("弯折", "bent"),
    ("图表", "chart"), ("复杂版面", "complex"), ("清晰", "clean"),
    ("细宋体", "clean"), ("正文", "text"), ("书页", "text"),
]


def infer_scene(s):
    if s.get("scene") in P.SCENES:
        return s["scene"]
    note = (s.get("note") or "")
    for kw, sc in NOTE_SCENE:
        if kw in note:
            return sc
    return "unknown"


def main():
    man = P.load_manifest()
    samples = man["samples"]
    scenes = collections.Counter(infer_scene(s) for s in samples)
    conf = collections.Counter(s.get("pair_confidence", {}).get("level", "?") for s in samples)
    with_manual = [s for s in samples if s.get("gt_text_manual", "").strip()]
    with_draft = [s for s in samples if os.path.exists(P.draft_path(s["id"]))]

    # 重复页检查
    hashes = collections.Counter()
    for s in samples:
        hashes[s.get("orig_sha256")] += 1
        hashes[s.get("wps_sha256")] += 1
    dup = sum(1 for h, c in hashes.items() if c > 1 and h)

    n = len(samples)
    clean_ratio = scenes.get("clean", 0) / n if n else 0
    strong_ratio = conf.get("strong", 0) / n if n else 0
    manual_ratio = len(with_manual) / n if n else 0

    warns = []
    if n < 100:
        warns.append("样本仅 %d 组，远低于数据驱动训练起步规模(历史 1600 对)，只适合做评测/验证。" % n)
    if clean_ratio > 0.5:
        warns.append("清晰页占比 %.0f%%>50%%，训练会压向零场塌缩——补采须增加弯折/反光/表格页。" % (clean_ratio * 100))
    if strong_ratio < 0.5:
        warns.append("强配对仅 %.0f%%，逐像素/特征级对齐样本不足。" % (strong_ratio * 100))
    if manual_ratio < 1.0:
        warns.append("人工转录覆盖 %.0f%%，只有已转录的 %d 组能当绝对 CER 分母。" %
                     (manual_ratio * 100, len(with_manual)))
    if dup:
        warns.append("检测到 %d 个重复哈希，可能存在重复页/数据泄露。" % dup)
    missing_scenes = [P.SCENE_ZH[s] for s in ["bent", "text", "table", "glare", "clean"]
                      if scenes.get(s, 0) == 0]
    if missing_scenes:
        warns.append("场景缺口: %s（补采应优先覆盖）。" % "、".join(missing_scenes))

    report = dict(
        dataset_id=man.get("dataset_id"), n=n,
        scene_distribution={P.SCENE_ZH.get(k, k): v for k, v in sorted(scenes.items())},
        confidence_distribution=dict(conf),
        manual_transcript=dict(filled=len(with_manual), drafts=len(with_draft), total=n,
                               usable_as_cer_denominator=len(with_manual)),
        duplicate_hashes=dup,
        warnings=warns,
        verdict="可用于评测/相对对比" if with_manual else "仅可作视觉参考，无绝对 CER 真值",
    )
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== real_pairs 健康度 ===")
    print("样本数:", n)
    print("场景:", {P.SCENE_ZH.get(k, k): v for k, v in sorted(scenes.items())})
    print("配对:", dict(conf))
    print("人工转录: %d/%d (绝对CER分母 %d 组), 草稿 %d 份" %
          (len(with_manual), n, len(with_manual), len(with_draft)))
    print("重复哈希:", dup)
    print("\n建议:")
    for w in warns:
        print(" -", w)
    print("\n总评:", report["verdict"])
    print("报告:", REPORT)


if __name__ == "__main__":
    main()

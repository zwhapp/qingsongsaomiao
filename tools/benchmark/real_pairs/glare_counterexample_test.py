# -*- coding: utf-8 -*-
"""glare 判据回归测试：p20/p21 反例，锁死"不得用 mean 判据"。

背景（2026-11-24 真机 preenh + jvmcheck 干净 A/B）：
  p20 mean=195.9  gain=-0.060  → glare 有益，应保留
  p21 mean=197.3  gain=+0.093  → glare 有害，应跳过
  两页 mean 只差 1.4，却需要相反处理。任何以 mean 为唯一输入的判据
  都会误伤其中之一（历史 std 判据同样被否决）。

  12 页全样本：8 有益/2 持平/2 小幅有损，净收益 0.735。
  结论已进包 v1.5.51-86：BW 模式无条件跳过 glare，不设 mean/std 阈值。

本测试不依赖真机，读固化数据断言下列不变量：
  1. p20/p21 人工真值齐备
  2. 固化数据与原始 A/B json 一致（若 json 在本地）
  3. mean 差 < 5（无法用 mean 区分）
  4. gain 符号相反且超噪声阈值 → mean 判据被否决
  5. 源码：BW 跳过 glare 生效、无 mean 硬阈值判据残留

用法:
  py -3.12 glare_counterexample_test.py
退出码: 0=PASS, 1=FAIL
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BWDUMP = os.path.join(os.path.dirname(HERE), "bw_dump")
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # real_pairs -> benchmark -> tools -> DocScanPro
ENHANCER = os.path.join(PROJ, "app", "src", "main", "java", "com", "openscan",
                        "docscan", "core", "ScanEnhancer.kt")
MANIFEST = os.path.join(HERE, "manifest.json")

# 固化反例数据。来源: bw_dump/glare_eval_album6.json（2026-11-24 实测，勿手改）
COUNTEREXAMPLES = {
    "pair20": dict(std=42.0, mean=195.9, cer_with=0.475, cer_without=0.535,
                   chars_with=311, chars_without=261, gain=-0.060, keep_glare=True),
    "pair21": dict(std=30.6, mean=197.3, cer_with=0.509, cer_without=0.416,
                   chars_with=294, chars_without=339, gain=0.093, keep_glare=False),
}
MEAN_MAX_GAP = 5.0    # mean 差 < 5 视为无法区分（实测 1.4）
GAIN_NOISE = 0.05     # |gain| > 0.05 才算有效信号（>0 跳过有益，<0 保留有益）


def check(name, ok, detail):
    print("  [%s] %-22s %s" % ("PASS" if ok else "FAIL", name, detail))
    return bool(ok)


def main():
    all_ok = True
    print("=== glare 反例回归测试: p20 vs p21 ===")

    # 1) 人工真值齐备
    man = json.load(open(MANIFEST, encoding="utf-8"))
    gt = {s["id"]: (s.get("gt_text_manual") or "").strip() for s in man["samples"]}
    for pid in COUNTEREXAMPLES:
        n = len(gt.get(pid, ""))
        all_ok &= check(pid + " 真值", n >= 200, "gt 字数=%d" % n)

    # 2) 固化数据与原始 json 交叉校验（json 存在时）
    jpath = os.path.join(BWDUMP, "glare_eval_album6.json")
    if os.path.exists(jpath):
        rows = {r["id"]: r for r in json.load(open(jpath, encoding="utf-8"))}
        for pid, c in COUNTEREXAMPLES.items():
            r = rows.get(pid, {})
            same = (abs(r.get("mean", 0) - c["mean"]) < 0.1 and
                    abs(r.get("gain", 0) - c["gain"]) < 0.001)
            all_ok &= check(pid + " 源数据一致", same,
                            "json mean=%.1f gain=%+.3f" %
                            (r.get("mean", 0), r.get("gain", 0)))
    else:
        print("  [SKIP] 原始 json 不在本地，跳过交叉校验（固化常量仍生效）")

    a, b = COUNTEREXAMPLES["pair20"], COUNTEREXAMPLES["pair21"]

    # 3) mean 无法区分
    gap = abs(a["mean"] - b["mean"])
    all_ok &= check("mean 无法区分", gap < MEAN_MAX_GAP,
                    "mean 差 %.1f < %.1f" % (gap, MEAN_MAX_GAP))

    # 4) gain 符号相反（p20 保留有益，p21 跳过有益）
    p20_ok = a["keep_glare"] and a["gain"] < -GAIN_NOISE
    p21_ok = (not b["keep_glare"]) and b["gain"] > GAIN_NOISE
    all_ok &= check("gain 符号相反", p20_ok and p21_ok,
                    "p20 %+.3f(保留) / p21 %+.3f(跳过)" % (a["gain"], b["gain"]))

    # 5) 核心不变量：mean 相近却需相反处理 → mean 判据禁用
    all_ok &= check("mean 判据否决", gap < MEAN_MAX_GAP and p20_ok and p21_ok,
                    "mean 差<%.1f 但 gain 反号，禁用 mean 判据" % MEAN_MAX_GAP)

    # 6) 源码：BW 跳过 glare 生效
    src = open(ENHANCER, encoding="utf-8").read()
    bw_skip = re.search(r"if\s*\(doGlare\s*&&\s*mode\s*!=\s*Mode\.BLACK_WHITE", src)
    all_ok &= check("BW 跳过 glare", bool(bw_skip),
                    "ScanEnhancer.kt 条件生效" if bw_skip else "未找到跳过条件")

    # 7) 源码：无 mean 硬阈值判据（形如 mean > 140 / mean<=0.5 等）
    bad = re.findall(r"\bmean\s*[<>=!]=?\s*\d+(?:\.\d+)?", src)
    all_ok &= check("无 mean 硬阈值", not bad,
                    "未发现" if not bad else "发现 %s" % bad[:3])

    print("=" * 56)
    print("RESULT: " + ("PASS" if all_ok else "FAIL"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

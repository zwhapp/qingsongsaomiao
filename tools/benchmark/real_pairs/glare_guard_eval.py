#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
glare 拦截判据验证（用新量尺 glare_newscale_all.json）。

机制：p12 掩膜 frac=0.495/range=54 —— 掩膜只覆盖空白纸面（灰度范围窄、无字），
remap 把纸面拉伸后 Sauvola 把变暗的纸面当墨，正文被淹没（肉眼见 pair12_with.png
上半页整段消失）。真高光页掩膜应覆盖文字，range 大。

候选判据：清晰页(std>=55) 且 掩膜内灰度范围窄(range<100) → 跳过 glare。
语义：清晰页上"窄范围掩膜"= 纸面误检，不是高光。

只做离线判据验证，不改 Kotlin。
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def evaluate(rows, min_std, max_range):
    hit, miss, false_hit = [], [], []
    for r in rows:
        g = r["glare"]
        harmful = r["gain"] > 0.05
        guard = g["applied"] == "true" and r["std"] >= min_std and g["range"] < max_range
        if guard and harmful:
            hit.append(r["id"])
        elif guard and not harmful:
            false_hit.append((r["id"], r["gain"]))
        elif not guard and harmful:
            miss.append((r["id"], r["gain"], r["std"], g["range"]))
    return hit, miss, false_hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(
        HERE, "_glare_gate_work", "glare_newscale_all.json"))
    args = ap.parse_args()
    rows = json.load(open(args.json, encoding="utf-8"))

    print("id       std  frac  range  inkFr   gain   harmful")
    print("-" * 56)
    for r in rows:
        g = r["glare"]
        print("%-8s %5.1f %5.3f %6.1f %6.3f %+6.3f   %s" % (
            r["id"], r["std"], g["frac"], g["range"], g["inkFrac"],
            r["gain"], "YES" if r["gain"] > 0.05 else "-"))

    print("\n=== 候选判据 std>=55 && range<100 ===")
    hit, miss, fh = evaluate(rows, 55, 100)
    print("  拦截有害页:", hit)
    print("  漏网有害页:", [(i, g) for i, g, _, _ in miss])
    print("  误拦无害页:", fh, "(跳过 glare 不伤图，可接受)")

    # 参数敏感性
    print("\n=== 参数敏感性 (min_std × max_range) ===")
    for std in (45, 50, 55, 60, 65):
        for rng in (70, 85, 100, 115):
            h, m, f = evaluate(rows, std, rng)
            print("  std>=%d range<%3d -> hit=%d miss=%d falsehit=%d" % (
                std, rng, len(h), len(m), len(f)))


if __name__ == "__main__":
    main()

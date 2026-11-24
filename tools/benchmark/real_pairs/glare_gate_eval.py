# -*- coding: utf-8 -*-
"""判断某一页是否应该跳过 glare 抑制（定判据用）。

对每页的真实 preenh（debug dump）跑两条**只差 glare 一步**的分支：
  - with   : suppressGlareCore → normalize → flatten → gray → 提白 → binarize
  - without:            (跳过 glare) → normalize → flatten → gray → 提白 → binarize
两条都由 jvmcheck 端侧同款函数生成，口径与 app 一致。

输出（每页）：
  - glare 字段：applied / frac / range / inkFrac
  - sharp 判据：std / mean（200x200 缩略图）
  - 两条分支 CER、字数（对照人工真值）
  - 增益 gain = CER_with - CER_without（>0 表示 glare 有害，应跳过）

用法：
  python glare_gate_eval.py --dump-dir ../bw_dump             # 自动扫 dump 目录里所有 pairNN_preenh.*
  python glare_gate_eval.py --dump-dir ../bw_dump --ids pair10 pair12
  python glare_gate_eval.py --dump-dir ../bw_dump --json out.json

前置：
  1) 样本已在 manifest.json 且有 gt_text_manual（transcribe.py 提交过）
  2) preenh 已用 debug 包 dump 到 dump-dir（pairNN_preenh.jpg/png）
  3) JAVA_HOME 已指向 JDK17，jvmcheck 可 gradlew run
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
PROJ = os.path.dirname(os.path.dirname(BENCH))  # tools/benchmark/real_pairs -> 工程根
JVMCHECK = os.path.join(PROJ, "tools", "jvmcheck")
MANIFEST = os.path.join(HERE, "manifest.json")
GRADLEW = os.path.join(PROJ, "gradlew.bat" if os.name == "nt" else "gradlew")

sys.path.insert(0, BENCH)
from ocr_util import cer, normalize, ocr_texts

import cv2
import numpy as np


def load_gt():
    m = json.load(open(MANIFEST, encoding="utf-8"))
    return {s["id"]: (s.get("gt_text_manual") or "").strip() for s in m["samples"]}


def find_preenh(dump_dir, pid):
    for ext in ("jpg", "jpeg", "png"):
        p = os.path.join(dump_dir, "%s_preenh.%s" % (pid, ext))
        if os.path.exists(p):
            return p
    return None


def sharp_stats(path):
    im = cv2.imread(path)
    if im is None:
        return None, None
    g = cv2.cvtColor(cv2.resize(im, (200, 200), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY)
    return float(g.std()), float(g.mean())


def run_branch(preenh, out, noglare):
    """调用 jvmcheck --bwnormal，返回 (stdout, ok)。noglare=True 跳过 glare。"""
    preenh = os.path.abspath(preenh)
    out = os.path.abspath(out)
    argline = "--bwnormal %s %s 0.22 %s" % (preenh, out, "1" if noglare else "0")
    args = [GRADLEW, "run", "--args=" + argline]
    r = subprocess.run(args, cwd=JVMCHECK, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    txt = (r.stdout or "") + (r.stderr or "")
    ok = os.path.exists(out) and "BUILD SUCCESSFUL" in txt
    return txt, ok


def parse_glare(stdout):
    applied = re.search(r"glare applied=(\w+)", stdout)
    frac = re.search(r"frac=([\d.]+)", stdout)
    rng = re.search(r"range=([\d.]+)", stdout)
    inkf = re.search(r"inkFrac=([\d.]+)", stdout)
    return dict(
        applied=(applied.group(1) if applied else "?"),
        frac=float(frac.group(1)) if frac else None,
        range=float(rng.group(1)) if rng else None,
        inkFrac=float(inkf.group(1)) if inkf else None,
    )


def cer_chars(bin_path, gt):
    im = cv2.imread(bin_path)
    if im is None or not gt:
        return None, 0
    hyp = "".join(ocr_texts(im))
    return round(cer(gt, hyp), 3), len(normalize(hyp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--work", default=os.path.join(HERE, "_glare_gate_work"))
    args = ap.parse_args()

    os.makedirs(args.work, exist_ok=True)
    gt = load_gt()

    # 自动发现 pairNN_preenh.* 或按 --ids
    if args.ids:
        pairs = args.ids
    else:
        pairs = []
        for p in glob.glob(os.path.join(args.dump_dir, "pair*_preenh.*")):
            m = re.search(r"(pair\d+)_preenh", os.path.basename(p))
            if m:
                pairs.append(m.group(1))
        pairs = sorted(set(pairs))

    if not pairs:
        print("没有找到 preenh。先用 debug 包 dump：")
        print("  DebugScanActivity --es path <图> --es mode BW --es dump 1")
        return

    rows = []
    print("%-8s %-5s %-5s %-6s %-6s %-6s %-9s %-9s %-7s" %
          ("id", "std", "mean", "applied", "frac", "inkFr", "CER带", "CER不带", "gain"))
    print("-" * 78)
    for pid in pairs:
        preenh = find_preenh(args.dump_dir, pid)
        if not preenh:
            print("%-8s 无 preenh" % pid)
            continue
        std, mean = sharp_stats(preenh)
        g = gt.get(pid, "")
        if not g:
            print("%-8s 无人工真值(先 transcribe)" % pid)
            continue

        out_on = os.path.join(args.work, "%s_with.png" % pid)
        out_off = os.path.join(args.work, "%s_noglare.png" % pid)
        for o in (out_on, out_off):
            if os.path.exists(o):
                os.remove(o)

        txt_on, ok_on = run_branch(preenh, out_on, noglare=False)
        gi = parse_glare(txt_on)
        txt_off, ok_off = run_branch(preenh, out_off, noglare=True)
        if not (ok_on and ok_off):
            print("%-8s jvmcheck 失败 on=%s off=%s" % (pid, ok_on, ok_off))
            continue

        c_on, n_on = cer_chars(out_on, g)
        c_off, n_off = cer_chars(out_off, g)
        gain = round(c_on - c_off, 3) if (c_on is not None and c_off is not None) else None
        print("%-8s %5.1f %5.1f %-6s %6s %6s %5.3f/%3d %5.3f/%3d %+.3f" %
              (pid, std, mean, gi["applied"],
               "%.2f" % gi["frac"] if gi["frac"] is not None else "?",
               "%.3f" % gi["inkFrac"] if gi["inkFrac"] is not None else "?",
               c_on, n_on, c_off, n_off, gain))
        rows.append(dict(id=pid, std=round(std, 1), mean=round(mean, 1),
                         glare=gi, cer_with=c_on, chars_with=n_on,
                         cer_without=c_off, chars_without=n_off, gain=gain))

    if rows:
        gains = [r["gain"] for r in rows if r["gain"] is not None]
        harmful = sum(1 for g in gains if g > 0.05)
        helpful = sum(1 for g in gains if g < -0.05)
        print("-" * 78)
        print("glare 有害(gain>+0.05): %d 页; 有益(gain<-0.05): %d 页; 持平: %d 页" %
              (harmful, helpful, len(gains) - harmful - helpful))

    if args.json:
        json.dump(rows, open(args.json, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("JSON ->", args.json)


if __name__ == "__main__":
    main()

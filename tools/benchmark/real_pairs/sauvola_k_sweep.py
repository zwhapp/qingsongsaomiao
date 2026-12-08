#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sauvola kWeak 扫描：验证「OCR 反馈挑参数」方向的 oracle 上限。

口径铁律：固定 preenh + 端侧同款 binarizeBlackWhite（jvmcheck --prechain
真跑 Kotlin）+ 固定末步 rapidocr CER。绝不跨口径横比。

若不同页最优 k 分散、且 oracle 明显优于默认 k=0.22 → OCR 反馈挑参有空间；
若各页最优都是 0.22 或 CER 曲线是噪声 → 当场证伪，不写 Kotlin。

用法：
  python sauvola_k_sweep.py --ids pair10 pair11 pair13 --ks 0.08 0.15 0.22 0.30 0.34
  python sauvola_k_sweep.py --all --json _glare_gate_work/sauvola_k_sweep.json
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
PROJ = os.path.dirname(os.path.dirname(BENCH))
JVMCK = os.path.join(PROJ, "tools", "jvmcheck")
GRADLEW = os.path.join(PROJ, "gradlew")
BWDUMP = os.path.join(BENCH, "bw_dump")
WORK = os.path.join(HERE, "_glare_gate_work", "ksweep")

sys.path.insert(0, BENCH)
from ocr_util import ocr_texts, cer, normalize as ocrnorm


def preenh_path(pid):
    for name in (pid + "_preenh.jpg", pid + "_preenh.png"):
        p = os.path.join(BWDUMP, name)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    return None


def run_jvmk(inp, out, kw):
    """调 jvmcheck --prechain 端侧同款 Sauvola。返回 ink 行或 None。"""
    # 用相对 jvmcheck cwd 的路径，避免 Windows JVM 不认 bash 的 /tmp
    rel_in = os.path.relpath(inp, JVMCK).replace("\\", "/")
    rel_out = os.path.relpath(out, JVMCK).replace("\\", "/")
    args = f"--prechain {rel_in} {rel_out} 1 1 2.6 {kw:.4f}"
    env = dict(os.environ)
    env["JAVA_HOME"] = "D:/Android/JDK17"
    bash = r"C:\Program Files\Git\bin\bash.exe"
    # gradlew 是 shell 脚本，Windows 下必须经 bash；路径转成 /c/... 形式
    gradlew_bash = GRADLEW.replace("\\", "/")
    gradlew_bash = "/" + gradlew_bash[0].lower() + gradlew_bash[2:]
    r = subprocess.run([bash, gradlew_bash, "run", "--args=" + args, "-q"],
                       cwd=JVMCK, env=env, capture_output=True, text=True, timeout=180)
    if not os.path.exists(out):
        print("  JVM FAIL:", (r.stdout + r.stderr)[-400:], file=sys.stderr)
        return None
    for line in (r.stdout + r.stderr).splitlines():
        if "ink=" in line and "prechain ->" in line:
            return line.strip()
    return "ok"


def mlkit_like_repair(bin_bgr):
    """模拟 OcrEngine.repairBinaryForOcr：二值图 2x2 闭运算接断笔 + 轻模糊抗锯齿。
    端侧真实 OCR 吃的是修复后的图；离线 rapidocr 也必须吃同款，否则口径不符。"""
    g = cv2.cvtColor(bin_bgr, cv2.COLOR_BGR2GRAY) if bin_bgr.ndim == 3 else bin_bgr.copy()
    inv = cv2.bitwise_not(g)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel)
    inv = cv2.GaussianBlur(inv, (0, 0), 0.8)
    out = cv2.bitwise_not(inv)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--ks", nargs="+", type=float,
                    default=[0.08, 0.12, 0.16, 0.20, 0.22, 0.26, 0.30, 0.34])
    ap.add_argument("--json", default=os.path.join(WORK, "sweep.json"))
    ap.add_argument("--repair", action="store_true", help="额外跑 ML Kit 同款修复后的 CER")
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))
    gtmap = {s["id"]: (s.get("gt_text_manual") or "") for s in manifest["samples"]}
    if args.all:
        ids = [pid for pid in sorted(gtmap) if preenh_path(pid)]
    else:
        ids = args.ids or ["pair10", "pair11", "pair13"]

    os.makedirs(WORK, exist_ok=True)
    results = {}
    for pid in ids:
        inp = preenh_path(pid)
        gt = gtmap.get(pid, "")
        if not inp or not gt:
            print("SKIP", pid, "no preenh/GT")
            continue
        print("\n=== %s ===" % pid, flush=True)
        row = {}
        for kw in args.ks:
            out = os.path.join(WORK, f"{pid}_k{kw:.2f}.png")
            info = run_jvmk(inp, out, kw)
            if info is None:
                continue
            img = cv2.imread(out)
            if img is None:
                print("  k=%.2f imread FAIL" % kw, flush=True)
                continue
            c_raw = cer(gt, "".join(ocr_texts(img)))
            entry = {"cer": round(c_raw, 4),
                     "chars": len(ocrnorm("".join(ocr_texts(img))))}
            if args.repair:
                c_rep = cer(gt, "".join(ocr_texts(mlkit_like_repair(img))))
                entry["cer_repair"] = round(c_rep, 4)
            row[f"{kw:.2f}"] = entry
            print("  k=%.2f  CER=%.4f  chars=%d%s" % (
                kw, c_raw, entry["chars"],
                "  repair=%.4f" % entry["cer_repair"] if args.repair else ""), flush=True)
        results[pid] = row

    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    json.dump(results, open(args.json, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    # oracle 汇总
    print("\n=== ORACLE 汇总（默认 0.22 vs 每页最优）===")
    for pid, row in results.items():
        if not row:
            continue
        base = row.get("0.22", {}).get("cer")
        best_k, best = min(((k, v["cer"]) for k, v in row.items()),
                           key=lambda kv: kv[1])
        if base is not None:
            print("  %-8s base=%.4f  best=%.4f@k%s  oracle_gain=%.4f" %
                  (pid, base, best, best_k, base - best))
    print("\nsaved ->", args.json)


if __name__ == "__main__":
    main()

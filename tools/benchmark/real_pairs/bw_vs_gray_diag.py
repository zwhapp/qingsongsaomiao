# -*- coding: utf-8 -*-
"""BW vs 灰度 同页逐行逐字差异诊断（只诊断，不进包）。

目的：真机实测 v90 黑白(341/514/511) 与灰度(352/535/505) 差 0~21 字，
全部来自二值化。此脚本把两侧 OCR 行按 WPS 行对齐，逐字列出 BW 相对
灰度/真值 多错/少认的字符，输出可直接裁图核对的行坐标。

用法：
  python bw_vs_gray_diag.py --id bent02
  python bw_vs_gray_diag.py --id bent02 --draw out.jpg   # 每行 bw|gray 上下堆叠
"""
import argparse
import difflib
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
from ocr_util import ocr_lines, normalize  # noqa: E402

EXPORTS = os.path.join(HERE, "device_run", "exports")
INCOMING = os.path.join(HERE, "incoming")

SAMPLES = {
    "bent01": ("batch_bent_book_01", "v90_bent01", "v90_bent01_gray"),
    "bent02": ("batch_bent_book_02", "v90_bent02", "v90_bent02_gray"),
    "bent03": ("batch_bent_book_03", "v90_bent03", "v90_bent03_gray"),
}


def load(sid):
    batch, bw_dir, gray_dir = SAMPLES[sid]
    bw = cv2.imread(os.path.join(EXPORTS, bw_dir, "bent_page.jpg"))
    gray = cv2.imread(os.path.join(EXPORTS, gray_dir, "bent_page.jpg"))
    wps = cv2.imread(os.path.join(INCOMING, batch, "wps.jpg"))
    for k, v in (("bw", bw), ("gray", gray), ("wps", wps)):
        if v is None:
            raise SystemExit(f"cannot read {k} for {sid}")
    return bw, gray, wps


def line_key(t):
    return normalize(t)


def match_lines(ref_lines, lines):
    """把 lines 按文本相似度贪心匹配到 ref_lines 的每个下标，返回 {ref_idx: line}。"""
    used = set()
    out = {}
    for ri, rt in enumerate(ref_lines):
        best, best_s = None, 0.0
        for li, ln in enumerate(lines):
            if li in used:
                continue
            s = difflib.SequenceMatcher(None, rt, line_key(ln[0]), autojunk=False).ratio()
            # 行首同字加权，避免相似模板行错配
            if rt and line_key(ln[0]) and rt[0] == line_key(ln[0])[0]:
                s += 0.15
            if s > best_s:
                best, best_s = li, s
        if best is not None and best_s >= 0.35:
            used.add(best)
            out[ri] = lines[best]
    return out


def char_errs(ref, hyp):
    """返回 [(op, ref_seg, hyp_seg)]，op 为 delete(漏)/replace(错)。"""
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    errs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("delete", "replace"):
            errs.append((tag, ref[i1:i2], hyp[j1:j2]))
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, choices=sorted(SAMPLES))
    ap.add_argument("--draw", default="")
    args = ap.parse_args()

    bw, gray, wps = load(args.id)
    # WPS 缩放对齐到 bw，便于裁同一坐标
    if wps.shape[:2] != bw.shape[:2]:
        wps = cv2.resize(wps, (bw.shape[1], bw.shape[0]), interpolation=cv2.INTER_AREA)

    lw = ocr_lines(wps)
    lb = ocr_lines(bw)
    lg = ocr_lines(gray)
    ref = [normalize(t) for t, _, _ in lw]
    mb = match_lines(ref, lb)
    mg = match_lines(ref, lg)

    tb = sum(len(normalize(t)) for t, _, _ in lb)
    tg = sum(len(normalize(t)) for t, _, _ in lg)
    print(f"=== {args.id}  wps={sum(len(r) for r in ref)}行{len(ref)}字  "
          f"bw={tb}字/{len(lb)}行  gray={tg}字/{len(lg)}行 ===")

    rows = []
    for ri, rt in enumerate(ref):
        b = mb.get(ri)
        g = mg.get(ri)
        eb = char_errs(rt, line_key(b[0])) if b else [("delete", rt, "")]
        eg = char_errs(rt, line_key(g[0])) if g else [("delete", rt, "")]
        if len(eb) == len(eg) and not eb:
            continue
        rows.append((ri, rt, b, g, eb, eg))

    print(f"\n有差异的行数: {len(rows)}")
    for ri, rt, b, g, eb, eg in rows:
        print(f"\n[行{ri:02d}] GT: {rt}")
        if b:
            print(f"   bw  : {b[0]}   score={b[1]:.2f}")
        else:
            print("   bw  : <未检出>")
        if g:
            print(f"   gray: {g[0]}   score={g[1]:.2f}")
        else:
            print("   gray: <未检出>")
        if eb:
            print("   bw 错漏: " + " | ".join(f"{o}:{a}->{c}" for o, a, c in eb))
        if eg:
            print("   gy 错漏: " + " | ".join(f"{o}:{a}->{c}" for o, a, c in eg))

    if args.draw:
        tiles = []
        for ri, rt, b, g, eb, eg in rows:
            src = b or g
            if src is None:
                continue
            box = np.array(src[2], dtype=np.float32)
            x0 = int(max(box[:, 0].min() - 6, 0)); x1 = int(min(box[:, 0].max() + 6, bw.shape[1]))
            y0 = int(max(box[:, 1].min() - 6, 0)); y1 = int(min(box[:, 1].max() + 6, bw.shape[0]))
            cb = bw[y0:y1, x0:x1]
            cg = gray[y0:y1, x0:x1]
            cw = wps[y0:y1, x0:x1]
            if cb.size == 0:
                continue
            h = max(cb.shape[0], cg.shape[0], cw.shape[0])
            def pad(m):
                m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) if m.ndim == 3 else m
                if m.shape[0] < h:
                    m = cv2.copyMakeBorder(m, 0, h - m.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=255)
                return m
            strip = np.hstack([pad(cw), np.full((h, 8), 128, np.uint8),
                               pad(cb), np.full((h, 8), 128, np.uint8), pad(cg)])
            cv2.putText(strip, f"row{ri} WPS|BW|GRAY", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1)
            tiles.append(strip)
            tiles.append(np.full((6, strip.shape[1]), 200, np.uint8))
        if tiles:
            wmax = max(t.shape[1] for t in tiles)
            tiles = [cv2.copyMakeBorder(t, 0, 0, 0, wmax - t.shape[1],
                                        cv2.BORDER_CONSTANT, value=255) for t in tiles]
            cv2.imwrite(args.draw, np.vstack(tiles))
            print("\nwrote", args.draw)


if __name__ == "__main__":
    main()

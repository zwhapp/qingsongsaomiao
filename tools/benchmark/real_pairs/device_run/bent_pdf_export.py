#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真机导出「可搜索 PDF」，用 app 内 ML Kit 的真实识别文字量做 BW/灰度 A/B。

为什么不用 rapidocr 量尺：rapidocr 整页检测会把长行截断（b02 行20 右半、
b03 行07 整行），量出来的「黑白比灰度少 11~21 字」有相当部分是量尺 artifact。
本脚本直接走产品的 OCR（ML Kit）→ PDF 文字层 → pypdf 抽字，测的是用户真会看到的识别结果。

用法：
  python bent_pdf_export.py --src <原图> --tag <输出子目录> --mode 黑白|灰度 [--serial ...]
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import time

import device_run as d

PUB_DIR = "/sdcard/Download/轻松扫描"


def log(*a):
    print(*a, flush=True)


def list_pdfs(serial):
    out = d.shell('ls -1 "%s" 2>/dev/null || true' % PUB_DIR, serial=serial, check=False)
    return [l.strip() for l in out.splitlines() if l.strip().lower().endswith(".pdf")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--serial", default=None)
    ap.add_argument("--mode", default="黑白")
    args = ap.parse_args()

    serial = args.serial
    if not serial:
        out = d.adb(["devices"], serial=None)
        lines = [l for l in out.splitlines() if "\tdevice" in l]
        if len(lines) != 1:
            raise RuntimeError("需要显式 --serial，当前在线设备: %s" % lines)
        serial = lines[0].split("\t")[0]

    before_pdfs = set(list_pdfs(serial))
    log("[pdf] 已有 PDF", len(before_pdfs), "个")

    stamp = datetime.datetime.now().strftime("%m%d%H%M%S")
    devdir = "/sdcard/Pictures/QssPdf_%s" % stamp
    d.shell('mkdir -p "%s"' % devdir, serial=serial)
    name = "qsspdf%s_orig.jpg" % stamp
    d.adb(["push", args.src, "%s/%s" % (devdir, name)], serial=serial)
    d.shell('am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE '
            '-d "file://%s/%s"' % (devdir, name), serial=serial)
    time.sleep(1.5)

    for perm in ("android.permission.CAMERA", "android.permission.READ_MEDIA_IMAGES"):
        d.shell("pm grant %s %s" % (d.PKG, perm), serial=serial, check=False)
    d.shell("am force-stop %s" % d.PKG, serial=serial)
    d.shell("am start -n %s/.MainActivity" % d.PKG, serial=serial)

    root = d.wait_text("从相册导入", timeout=60, serial=serial)
    d.click_text(root, "从相册导入", serial=serial)

    rows = d.media_rows(serial)
    ordered = sorted(rows, key=lambda r: int(r.get("date_added") or 0), reverse=True)
    target = {r.get("_display_name"): i for i, r in enumerate(ordered)}.get(name)
    if target is None:
        raise RuntimeError("媒体库未收录 " + name)
    for _ in range(12):
        cells = d.grid_cells(d.dump_ui(serial))
        if 0 <= target < len(cells):
            d.click_bounds(cells[target], serial)
            break
        d.shell("input swipe 540 1800 540 1450 300", serial=serial)
    else:
        raise RuntimeError("相册里找不到目标图")

    root = d.wait_text("已选 1 张", timeout=20, serial=serial)
    d.click_text(root, "添加", serial=serial)

    root = d.wait_text("开始识别", timeout=60, serial=serial)
    if args.mode and args.mode != "黑白":
        d.click_text(root, args.mode, serial=serial)
        log("[pdf] 增强模式:", args.mode)
    d.click_text(d.dump_ui(serial), "开始识别", serial=serial)
    d.wait_text("已扫描 1 页", timeout=900, serial=serial)
    d.click_text(d.dump_ui(serial), "完成保存", serial=serial)

    root = d.wait_text("图片", timeout=60, serial=serial)
    d.click_text(root, "PDF", serial=serial)
    time.sleep(0.5)
    root = d.dump_ui(serial)
    if not d.click_text(root, "导出可搜索 PDF", serial=serial):
        raise RuntimeError("找不到「导出可搜索 PDF」按钮")
    log("[pdf] 已触发导出（ML Kit 逐页识别中）…")
    d.wait_text("已导出", timeout=900, serial=serial)
    root = d.dump_ui(serial)
    if d.find_text(root, "知道了"):
        d.click_text(root, "知道了", serial=serial)

    new_pdfs = [p for p in list_pdfs(serial) if p not in before_pdfs]
    if not new_pdfs:
        raise RuntimeError("Download/轻松扫描 下没有新 PDF")
    newest = new_pdfs[-1]
    outdir = os.path.join(d.HERE, "exports", args.tag)
    os.makedirs(outdir, exist_ok=True)
    local = os.path.join(outdir, "doc.pdf")
    d.adb(["pull", '%s/%s' % (PUB_DIR, newest), local], serial=serial)
    sha = hashlib.sha256(open(local, "rb").read()).hexdigest()
    with open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(src=args.src, serial=serial, mode=args.mode,
                       resolution="ULTRA/4000", pdf=newest, sha256=sha),
                  f, ensure_ascii=False, indent=2)
    log("[pdf] 拉取完成 ->", local, "size=", os.path.getsize(local))


if __name__ == "__main__":
    main()

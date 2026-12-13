#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真机测 app 内 ML Kit 实际识别字数（BW vs 灰度的权威口径）。

不依赖 PDF 文字层：走「识别文字」按钮，弹窗标题副标直接显示「N 页 · 共 X 字」，
X = OcrEngine.charCount，即 ML Kit 返回的字符数。比 rapidocr 量尺更贴近产品，
也不受整页检测漏框影响。

用法：
  python bent_ocr_export.py --src <原图> --tag <输出目录> --mode 黑白|灰度 [--serial ...]
"""
import argparse
import datetime
import json
import os
import re
import time

import device_run as d


def log(*a):
    print(*a, flush=True)


def click_exact(root, label, serial=None):
    tb = d.find_text(root, label, contains=False)
    if not tb:
        raise RuntimeError("UI 中找不到按钮: %s" % label)
    for n in root.iter("node"):
        if n.get("clickable") != "true":
            continue
        b = d.bounds(n)
        if b and d.inside(b, tb):
            return d.click_bounds(b, serial=serial)
    return d.click_bounds(tb, serial=serial)


def ensure_searchable_switch_on(root, serial=None):
    """把「导出可搜索 PDF」开关拨到开（关着时副标为「仅嵌入图片…」）。"""
    if not d.find_text(root, "仅嵌入图片"):
        return False
    tb = d.find_text(root, "导出可搜索 PDF")
    ty0, ty1 = tb[1], tb[3]
    for n in root.iter("node"):
        b = d.bounds(n)
        if not b:
            continue
        cls = n.get("class", "") or ""
        if cls.endswith("Switch") or (n.get("clickable") == "true" and n.get("checkable") == "true"):
            if b[1] < ty1 and b[3] > ty0:
                d.click_bounds(b, serial=serial)
                log("[ocr] 已打开「可搜索 PDF」开关")
                return True
    return False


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

    stamp = datetime.datetime.now().strftime("%m%d%H%M%S")
    devdir = "/sdcard/Pictures/QssOcr_%s" % stamp
    d.shell('mkdir -p "%s"' % devdir, serial=serial)
    name = "qssocr%s_orig.jpg" % stamp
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
            d.click_bounds(cells[target], serial=serial)
            break
        d.shell("input swipe 540 1800 540 1450 300", serial=serial)
    else:
        raise RuntimeError("相册里找不到目标图")

    root = d.wait_text("已选 1 张", timeout=20, serial=serial)
    d.click_text(root, "添加", serial=serial)

    root = d.wait_text("开始识别", timeout=60, serial=serial)
    if args.mode and args.mode != "黑白":
        d.click_text(root, args.mode, serial=serial)
        log("[ocr] 增强模式:", args.mode)
    d.click_text(d.dump_ui(serial), "开始识别", serial=serial)
    d.wait_text("已扫描 1 页", timeout=900, serial=serial)
    d.click_text(d.dump_ui(serial), "完成保存", serial=serial)

    root = d.wait_text("图片", timeout=60, serial=serial)
    root = d.dump_ui(serial)
    ensure_searchable_switch_on(root, serial=serial)
    log("[ocr] 点「识别文字」:", click_exact(root, "识别文字", serial=serial))

    end = time.time() + 600
    count = None
    while time.time() < end:
        root = d.dump_ui(serial)
        for n in root.iter("node"):
            t = (n.get("text") or "")
            m = re.search(r"共\s*(\d+)\s*字", t)
            if m:
                count = int(m.group(1))
                break
        if count is not None:
            break
        time.sleep(1.5)
    if count is None:
        raise RuntimeError("识别结果面板未出现「共 N 字」")

    # 收集面板里的全文（按页签分块的 Text 节点）
    texts = [(n.get("text") or "") for n in root.iter("node")]
    full = max(texts, key=len)
    outdir = os.path.join(d.HERE, "exports", args.tag)
    os.makedirs(outdir, exist_ok=True)
    payload = dict(src=args.src, serial=serial, mode=args.mode, chars=count,
                   full_text_chars=len(re.sub(r"\s", "", full)), full_text=full)
    with open(os.path.join(outdir, "ocr.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    log("[ocr] ML Kit 字数 =", count, " 文本长度 =", payload["full_text_chars"], "->", outdir)


if __name__ == "__main__":
    main()

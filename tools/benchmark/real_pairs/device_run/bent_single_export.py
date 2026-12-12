#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单张弯页真机导出（复用 device_run.py 的 UI 函数）。

推送一张原图入相册 -> 相册导入(选最新1张) -> BW/ULTRA(4000) 识别 -> 保存 -> 导出图片 -> 拉回。
用于真机复验第二组弯页 BENT02 的右上黑三角（离线复刻与真机不等价，必须真机定性）。

用法：
  python bent_single_export.py --src <原图绝对路径> --tag <输出子目录名> [--serial <设备号>] [--mode 黑白]
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import time

import device_run as d


def log(*a):
    print(*a, flush=True)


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
    log("[bent] serial =", serial)

    stamp = datetime.datetime.now().strftime("%m%d%H%M%S")
    devdir = "/sdcard/Pictures/QssBent_%s" % stamp
    d.shell('mkdir -p "%s"' % devdir, serial=serial)
    name = "qssbent%s_orig.jpg" % stamp
    d.adb(["push", args.src, "%s/%s" % (devdir, name)], serial=serial)
    d.shell('am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE '
            '-d "file://%s/%s"' % (devdir, name), serial=serial)
    time.sleep(1.5)
    log("[bent] 已推送", name)

    # 权限 + 重启 app
    for perm in ("android.permission.CAMERA", "android.permission.READ_MEDIA_IMAGES"):
        d.shell("pm grant %s %s" % (d.PKG, perm), serial=serial, check=False)
    d.shell("am force-stop %s" % d.PKG, serial=serial)
    d.shell("am start -n %s/.MainActivity" % d.PKG, serial=serial)

    root = d.wait_text("从相册导入", timeout=60, serial=serial)
    d.click_text(root, "从相册导入", serial=serial)
    log("[bent] 已进入相册导入页")

    rows = d.media_rows(serial)
    ordered = sorted(rows, key=lambda r: int(r.get("date_added") or 0), reverse=True)
    rank = {r.get("_display_name"): i for i, r in enumerate(ordered)}
    target = rank[name]
    log("[bent] 目标相册排名 #%d" % target)
    for _ in range(12):
        cells = d.grid_cells(d.dump_ui(serial))
        if 0 <= target < len(cells):
            d.click_bounds(cells[target], serial)
            log("[bent] 已选中目标")
            break
        d.shell("input swipe 540 1800 540 1450 300", serial=serial)
    else:
        raise RuntimeError("目标图在相册排名 %d，滚动后仍未找到" % target)
    time.sleep(0.35)

    root = d.wait_text("已选 1 张", timeout=20, serial=serial)
    d.click_text(root, "添加", serial=serial)
    log("[bent] 已导入")

    root = d.wait_text("开始识别", timeout=60, serial=serial)
    if args.mode and args.mode != "黑白":
        d.click_text(root, args.mode, serial=serial)
        log("[bent] 切换增强模式:", args.mode)
    root = d.dump_ui(serial)
    d.click_text(root, "开始识别", serial=serial)
    log("[bent] 开始识别 1 页（%s / 超清 4000px）…" % args.mode)

    d.wait_text("已扫描 1 页", timeout=900, serial=serial)
    log("[bent] 识别完成")
    d.click_text(d.dump_ui(serial), "完成保存", serial=serial)

    d.wait_text("图片", timeout=60, serial=serial)
    before_max = max([int(r["_id"]) for r in d.media_rows(serial)] or [0])
    d.click_text(d.dump_ui(serial), "图片", serial=serial)
    log("[bent] 导出图片中…")
    d.wait_text("已导出", timeout=180, serial=serial)
    root = d.dump_ui(serial)
    if d.find_text(root, "知道了"):
        d.click_text(root, "知道了", serial=serial)

    time.sleep(1)
    rows = d.media_rows(serial)
    cand = [r for r in rows
            if re.match(r"page_\d+( \(\d+\))?\.jpg$", r.get("_display_name", ""))
            and int(r.get("_id", 0)) > before_max]
    if not cand:
        raise RuntimeError("未找到新导出的 page_*.jpg")
    cand.sort(key=lambda r: int(r["_id"]))
    fresh = cand[-1]  # 单页导出

    outdir = os.path.join(d.HERE, "exports", args.tag)
    os.makedirs(outdir, exist_ok=True)
    local = os.path.join(outdir, "bent_page.jpg")
    d.adb(["pull", fresh["_data"], local], serial=serial)
    sha = hashlib.sha256(open(local, "rb").read()).hexdigest()
    with open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(src=args.src, serial=serial, mode=args.mode,
                       resolution="ULTRA/4000", sha256=sha,
                       device_path=fresh["_data"]), f, ensure_ascii=False, indent=2)
    log("[bent] 拉取完成 ->", local, "size=", os.path.getsize(local))


if __name__ == "__main__":
    main()

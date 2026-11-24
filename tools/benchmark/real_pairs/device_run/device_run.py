#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真机跑 app 导出 pair10~13 输出（可先在模拟器演练）。

流程（全部通过 adb，无需手点）：
  install  安装当前 release APK（可选）
  prepare  推送 4 张原图到相册并触发媒体扫描（文件名带时间戳，避免与旧图混淆）
  export   相册按顺序导入 -> 黑白/超清(4000)识别 -> 保存 -> 导出图片 -> 拉回本地

用法：
  python device_run.py all      --serial <adb设备号>       # 一键全流程
  python device_run.py export   --serial <adb设备号>       # 已 push 过图片时
  python device_run.py install  --serial <adb设备号>       # 只装包

不传 --serial 时用当前唯一在线设备；若同时有模拟器和真机，必须显式指定。
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from xml.etree import ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = os.path.normpath(os.path.join(HERE, ".."))
ADB = "D:/Android/Sdk/platform-tools/adb.exe"
APK = "E:/WORKBUDDY/QINGSONGSCAN/QingSongScan-v1.5.50-85-release.apk"
PKG = "com.openscan.docscan"
STATE = os.path.join(HERE, "state.json")
MAPPING = os.path.join(HERE, "mapping.json")
PAIR_ORDER = ["pair10", "pair11", "pair12", "pair13"]


def log(*a):
    print(*a, flush=True)


def adb(args, serial=None, check=True):
    cmd = [ADB] + (["-s", serial] if serial else []) + list(args)
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if check and p.returncode != 0:
        raise RuntimeError("adb 失败: %s\n%s\n%s" % (
            " ".join(cmd), p.stdout.strip(), p.stderr.strip()))
    return p.stdout.strip()


def shell(cmd, serial=None, check=True):
    return adb(["shell", cmd], serial=serial, check=check)


def load_mapping():
    with open(MAPPING, encoding="utf-8") as f:
        m = json.load(f)
    return m


# ---------------- UI 层级工具 ----------------

def dump_ui(serial=None):
    for attempt in range(4):
        shell("uiautomator dump /sdcard/window.xml >/dev/null 2>&1",
              serial=serial, check=False)
        tmp = os.path.join(HERE, "_window.xml")
        adb(["pull", "/sdcard/window.xml", tmp], serial=serial, check=False)
        if os.path.exists(tmp) and os.path.getsize(tmp) > 100:
            try:
                root = ET.parse(tmp).getroot()
                return root
            except Exception:
                pass
        time.sleep(0.8)
    raise RuntimeError("uiautomator dump 失败")


def bounds(node):
    b = node.get("bounds")
    if not b:
        return None
    m = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", b)
    return tuple(int(x) for x in m.groups()) if m else None


def inside(outer, inner):
    return (outer[0] <= inner[0] and outer[1] <= inner[1] and
            outer[2] >= inner[2] and outer[3] >= inner[3])


def center(b):
    return ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)


def click_bounds(b, serial=None):
    x, y = center(b)
    shell("input tap %d %d" % (x, y), serial=serial)
    return x, y


def find_text(root, text, contains=True):
    for n in root.iter("node"):
        t = n.get("text") or ""
        if (text in t) if contains else (t == text):
            b = bounds(n)
            if b:
                return b
    return None


def click_text(root, text, contains=True, serial=None):
    tb = find_text(root, text, contains)
    if not tb:
        raise RuntimeError("UI 中找不到文字: %s" % text)
    # 优先点包含该文字的可点击父节点（Compose 卡片常见结构）
    for n in root.iter("node"):
        if n.get("clickable") == "true":
            b = bounds(n)
            if b and inside(b, tb):
                return click_bounds(b, serial)
    return click_bounds(tb, serial)


def wait_text(text, timeout=90, contains=True, serial=None, quiet=False):
    end = time.time() + timeout
    last = None
    while time.time() < end:
        root = dump_ui(serial)
        last = root
        if find_text(root, text, contains):
            return root
        time.sleep(1.0)
    raise RuntimeError("等待文字超时: %s" % text)


def grid_cells(root):
    cells = []
    for n in root.iter("node"):
        if n.get("clickable") != "true":
            continue
        b = bounds(n)
        if not b:
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        # 相册网格单元：约 340x340；排除返回/清空/添加等按钮
        if w >= 200 and h >= 200 and b[1] > 300 and b[1] < 2000:
            cells.append(b)
    cells.sort(key=lambda b: (b[1], b[0]))
    return cells


# ---------------- 各阶段 ----------------

def cmd_install(args):
    serial = args.serial
    apk = args.apk or APK
    if not os.path.exists(apk):
        raise RuntimeError("APK 不存在: " + apk)
    log("[install] 安装", apk)
    out = adb(["install", "-r", apk], serial=serial)
    log(out)
    ver = shell("dumpsys package %s | grep -E 'versionName|versionCode' | head -4" % PKG,
                serial=serial)
    log("[install] 已安装版本:\n" + ver)


def cmd_prepare(args):
    serial = args.serial
    mapping = load_mapping()
    stamp = datetime.datetime.now().strftime("%m%d%H%M%S")
    devdir = "/sdcard/Pictures/QssTest_%s" % stamp
    shell('mkdir -p "%s"' % devdir, serial=serial)

    names = {}
    for i, pid in enumerate(PAIR_ORDER, 1):
        idx = "%02d" % i
        info = mapping[idx]
        local = os.path.join(HERE, "images", info["file"])
        name = "qss%s_%s_%s_%s.jpg" % (stamp, idx, info["id"], info["scene"])
        adb(["push", local, "%s/%s" % (devdir, name)], serial=serial)
        names[pid] = name
        # DATE_ADDED 精度为秒，间隔 1.2s 保证相册排序唯一
        shell('am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE '
              '-d "file://%s/%s"' % (devdir, name), serial=serial)
        time.sleep(1.2)
        log("[prepare] 已推送", name)

    rows = media_rows(serial)
    mine = {r["_display_name"]: r for r in rows
            if r["_display_name"] in names.values()}
    missing = [n for n in names.values() if n not in mine]
    if missing:
        raise RuntimeError("媒体库未收录: %s" % missing)
    state = dict(stamp=stamp, devdir=devdir, names=names)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    log("[prepare] 4 张已入相册，state ->", STATE)
    for pid in PAIR_ORDER:
        log("   ", pid, "->", names[pid], "date_added=" + mine[names[pid]]["date_added"])


def media_rows(serial=None):
    out = adb(["shell", "content", "query",
               "--uri", "content://media/external/images/media",
               "--projection", "_id:_display_name:_data:date_added:relative_path"],
              serial=serial)
    rows = []
    for line in out.splitlines():
        if not line.startswith("Row:"):
            continue
        row = {}
        for k, v in re.findall(r"(\w+)=([^,]*)", line):
            row[k] = v.strip()
        rows.append(row)
    return rows


def clean_test_exports(serial, names):
    """清掉本轮测试 push 之后产生的 page_*.jpg 媒体记录，避免相册排名被旧导出顶掉。

    只删媒体库记录，不动手机里的实体文件；也不碰早于本轮 push 的用户导出。
    """
    rows = media_rows(serial)
    stamps = [int(r["date_added"]) for r in rows
              if r.get("_display_name") in set(names.values()) and r.get("date_added")]
    if not stamps:
        return
    threshold = min(stamps) - 5
    where = "date_added > %d AND _display_name LIKE 'page_%%'" % threshold
    shell("content delete --uri content://media/external/images/media "
          '--where "%s"' % where, serial=serial, check=False)
    log("[export] 已清理本轮测试产生的 page_* 媒体记录 (date_added > %d)" % threshold)


def cmd_export(args):
    serial = args.serial
    if not os.path.exists(STATE):
        raise RuntimeError("缺少 state.json，请先运行 prepare")
    with open(STATE, encoding="utf-8") as f:
        state = json.load(f)
    names = state["names"]
    clean_test_exports(serial, names)

    # 权限：相机也预授，避免启动弹窗挡住首页
    for perm in ("android.permission.CAMERA", "android.permission.READ_MEDIA_IMAGES"):
        shell("pm grant %s %s" % (PKG, perm), serial=serial, check=False)

    shell("am force-stop %s" % PKG, serial=serial)
    shell("am start -n %s/.MainActivity" % PKG, serial=serial)

    root = wait_text("从相册导入", timeout=60, serial=serial)
    click_text(root, "从相册导入", serial=serial)
    log("[export] 已进入相册导入页")

    # 相册按 DATE_ADDED DESC 排序，用媒体库排名定位网格单元
    rows = media_rows(serial)
    # 相册网格按 DATE_ADDED DESC 展示**所有**图片；排名必须在完整列表里算。
    # 只在本批 4 张内部排名会被之前导出的 page_*.jpg 顶掉，点错格子。
    ordered = sorted(rows, key=lambda r: int(r.get("date_added") or 0), reverse=True)
    rank = {r.get("_display_name"): i for i, r in enumerate(ordered)}

    for pid in PAIR_ORDER:
        target = rank[names[pid]]
        offset = 0
        for _ in range(12):
            cells = grid_cells(dump_ui(serial))
            idx = target - offset
            if 0 <= idx < len(cells):
                click_bounds(cells[idx], serial)
                log("[export] 选中", pid, "相册排名 #%d (滚动偏移 %d)" % (target, offset))
                break
            # 每次上滑约一行（3 个单元），继续找目标
            shell("input swipe 540 1800 540 1450 300", serial)
            offset += 3
        else:
            raise RuntimeError("%s 在相册排名 %d，滚动后仍未找到" % (pid, target))
        time.sleep(0.35)

    root = wait_text("已选 4 张", timeout=20, serial=serial)
    click_text(root, "添加", serial=serial)
    log("[export] 已导入，等待页面管理页")

    root = wait_text("开始识别", timeout=60, serial=serial)
    mode = getattr(args, "mode", None)
    if mode:
        if mode == "原图":
            # 第 5 个 chip 的文字被屏幕右缘裁掉，uiautomator 里 text=""；
            # 实测点击其可见点击区 (1040,520) 可切换（checked=true）。
            shell("input tap 1040 520", serial=serial)
            time.sleep(0.5)
            root2 = dump_ui(serial)
            chips = [n for n in root2.iter("node")
                     if n.get("clickable") == "true" and bounds(n)
                     and 430 < bounds(n)[1] < 610]
            last_checked = bool(chips) and chips[-1].get("checked") == "true"
            if not last_checked:
                raise RuntimeError("原图模式未选中（第 5 个 chip 未 checked）")
            log("[export] 切换增强模式: 原图（坐标点击，已校验）")
        else:
            click_text(root, mode, serial=serial)
            log("[export] 切换增强模式:", mode)
    click_text(root, "开始识别", serial=serial)
    log("[export] 开始识别 4 页（%s / 超清 4000px）…" % (mode or "黑白"))

    wait_text("已扫描 4 页", timeout=900, serial=serial)
    log("[export] 识别完成，保存文档")
    root = dump_ui(serial)
    click_text(root, "完成保存", serial=serial)

    root = wait_text("图片", timeout=60, serial=serial)
    # 记录导出前 MediaStore 最大 _id；手机上可能已有同名导出文件，
    # 必须靠“新插入的 _id”识别本次产物，不能只看文件名。
    before_max = max([int(r["_id"]) for r in media_rows(serial)] or [0])
    click_text(root, "图片", serial=serial)
    log("[export] 导出图片中…")
    wait_text("已导出", timeout=180, serial=serial)
    root = dump_ui(serial)
    if find_text(root, "知道了"):
        click_text(root, "知道了", serial=serial)

    pull_exports(serial, before_max=before_max,
                 mode=getattr(args, "mode", None) or "BLACK_WHITE")


def pull_exports(serial, before_max=0, mode="BLACK_WHITE"):
    """从手机媒体库拉取最新导出的 4 张 page_*.jpg（Windows 路径不能含冒号）。"""
    time.sleep(1)
    rows = media_rows(serial)
    candidates = [r for r in rows
                  if re.match(r"page_\d+( \(\d+\))?\.jpg$", r.get("_display_name", ""))]
    if before_max > 0:
        fresh = [r for r in candidates if int(r["_id"]) > before_max]
    else:
        # pull 模式没有导出前的 _id 快照：直接取最新 4 条，避免混入旧的同名导出
        fresh = sorted(candidates, key=lambda r: int(r["_id"]), reverse=True)[:4]
    if len(fresh) < 4:
        raise RuntimeError("媒体库中导出图不足 4 张: %s" %
                           [r.get("_display_name") for r in fresh])
    fresh.sort(key=lambda r: int(re.search(r"page_(\d+)", r["_display_name"]).group(1)))
    picked = fresh[:4]

    base_tag = re.sub(r"[^A-Za-z0-9_.-]", "_", serial or "device")
    mode_tags = {"BLACK_WHITE": "", "灰度": "gray", "原图": "original",
                 "去阴影": "deshadow", "去手写": "removeink"}
    suffix = mode_tags.get(mode, re.sub(r"[^A-Za-z0-9_.-]", "_", mode))
    tag = "%s_%s" % (base_tag, suffix) if suffix else base_tag
    outdir = os.path.join(HERE, "exports", tag)
    os.makedirs(outdir, exist_ok=True)
    manifest = []
    for page, r in enumerate(picked, 1):
        name = "page_%03d.jpg" % page
        local = os.path.join(outdir, name)
        adb(["pull", r["_data"], local], serial=serial)
        sha = hashlib.sha256(open(local, "rb").read()).hexdigest()
        manifest.append(dict(page=page, pair=PAIR_ORDER[page - 1],
                             file=name, device_path=r["_data"], sha256=sha))
        log("[export] 拉取", name, "->", PAIR_ORDER[page - 1])
    with open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(serial=serial, pk=PKG, mode=mode,
                       resolution="ULTRA/4000", pages=manifest),
                  f, ensure_ascii=False, indent=2)
    log("[export] 完成，输出目录:", outdir)


def cmd_pull(args):
    pull_exports(args.serial)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["install", "prepare", "export", "pull", "all"])
    ap.add_argument("--serial", default=None, help="adb devices 中的设备号")
    ap.add_argument("--apk", default=None)
    ap.add_argument("--mode", default=None,
                    help="增强模式：黑白/去阴影/去手写/灰度/原图；默认黑白")
    args = ap.parse_args()

    if args.cmd in ("install", "all"):
        cmd_install(args)
    if args.cmd in ("prepare", "all"):
        cmd_prepare(args)
    if args.cmd in ("export", "all"):
        cmd_export(args)
    if args.cmd == "pull":
        cmd_pull(args)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""把一组原图经 debug 包 dump 出 preenh（增强前全分辨率图），供 glare_gate_eval.py 用。

前提：
  - 真机已 adb 连接（无线调试 IP:端口）
  - 已安装 debug 包（com.openscan.docscan.debug，含 DebugScanActivity；
    dumpBitmap 已改 JPEG 避免大图 PNG 压缩 OOM）

用法：
  python dump_preenh.py --serial 192.168.0.110:37759 \
      --images ../real_pairs/images/pair10_orig.jpg ... \
      --out ../bw_dump
  # 输出 <out>/pair10_preenh.jpg 等

命名：输出文件名取输入文件名的 pairNN 前缀（pair10_orig.jpg -> pair10_preenh.jpg）。
"""
import argparse
import base64
import os
import re
import subprocess
import time

import cv2

DBG_PKG = "com.openscan.docscan.debug"
DBG_ACT = DBG_PKG + "/com.openscan.docscan.DebugScanActivity"
PRIVATE = "/data/user/0/%s/files" % DBG_PKG
SCANOUT = PRIVATE + "/scanout"


def sh(adb, serial, cmd, capture=True):
    args = [adb, "-s", serial, "shell", cmd]
    return subprocess.run(args, capture_output=capture,
                          text=True, encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adb", default="D:/Android/Sdk/platform-tools/adb.exe")
    ap.add_argument("--serial", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wait", type=int, default=90, help="每张最长等待秒数")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    sh(args.adb, args.serial, "input keyevent KEYCODE_WAKEUP")

    for img in args.images:
        m = re.search(r"(pair\d+)", os.path.basename(img))
        pid = m.group(1) if m else os.path.splitext(os.path.basename(img))[0]
        stem = "in_" + pid
        priv = "%s/%s.jpg" % (PRIVATE, stem)
        dump = "%s/%s_preenh.jpg" % (SCANOUT, stem)
        local = os.path.join(args.out, "%s_preenh.jpg" % pid)

        if not os.path.exists(img):
            print("[跳过] %s 本地不存在" % img)
            continue

        print("=== %s ===" % pid)
        # 1) push 到公共目录再 run-as 复制到私有 files（debug app 一定能读自己的 files）
        sh(args.adb, args.serial, "mkdir -p /sdcard/QssDbg")
        subprocess.run([args.adb, "-s", args.serial, "push", img,
                        "/sdcard/QssDbg/%s.jpg" % stem], capture_output=True)
        sh(args.adb, args.serial, "run-as %s cp /sdcard/QssDbg/%s.jpg %s" %
           (DBG_PKG, stem, priv))
        chk = sh(args.adb, args.serial, "run-as %s ls -l %s" % (DBG_PKG, priv))
        if "No such" in (chk.stdout or "") or not (chk.stdout or "").strip():
            print("  [失败] 复制到私有目录失败:", (chk.stdout or "").strip())
            continue

        # 2) 清旧 dump + 强启 activity
        sh(args.adb, args.serial, "run-as %s rm -f %s" % (DBG_PKG, dump))
        sh(args.adb, args.serial, "am force-stop %s" % DBG_PKG)
        time.sleep(1.5)
        sh(args.adb, args.serial,
           "am start -S -n %s --es path %s --es mode BW --es dump 1" %
           (DBG_ACT, priv))

        # 3) 等 dump 出现（JPEG 压缩快，但仍给足时间）
        found = False
        deadline = time.time() + args.wait
        while time.time() < deadline:
            r = sh(args.adb, args.serial, "run-as %s ls -l %s" % (DBG_PKG, dump))
            out = (r.stdout or "").strip()
            if "No such" not in out and out and " 0 " not in out:
                # 确认非空
                sz = re.search(r"\s(\d+)\s\d{4}-", out)
                if sz and int(sz.group(1)) > 10000:
                    found = True
                    break
            time.sleep(2)
        if not found:
            err = sh(args.adb, args.serial,
                     "run-as %s cat %s/error_global.txt" % (DBG_PKG, SCANOUT))
            print("  [失败] preenh 未产出。error:", (err.stdout or "")[:150])
            continue

        # 4) base64 拉回（非严格解码，容忍换行/CRLF）
        r = subprocess.run([args.adb, "-s", args.serial, "shell",
                            "run-as", DBG_PKG, "base64", dump],
                           capture_output=True)
        try:
            data = base64.b64decode(b"".join(r.stdout.split()))
        except Exception as e:
            print("  [失败] base64 解码:", e)
            continue
        with open(local, "wb") as f:
            f.write(data)
        im = cv2.imread(local)
        print("  保存 %s  %s  %d bytes" %
              (local, None if im is None else im.shape, len(data)))


if __name__ == "__main__":
    main()

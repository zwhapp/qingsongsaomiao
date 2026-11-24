# -*- coding: utf-8 -*-
# 运行: py -3.12 preflight_accept.py ...
#   注意: 不要用无参数的 `py` 或 `#!/usr/bin/env python3` shebang —— 本机 py launcher
#   的默认 `python3` 会选到 Astral/CPython3.12.15（无 cv2），必须用 -3.12 标签
#   （指向 Python3.12.10，装了 cv2/numpy）。
"""发布前图像质量验收门禁（打包后、对外发布前必过）。

设计原则（双门槛，避免门禁永久红灯或形同虚设）：
  1. 完整性（fail-closed）：模拟器不在线 / debug 版本不匹配 / dump 失败 /
     inlier 不足 / 图尺寸异常 → FAIL。任何"测不了"都按不通过处理。
  2. 回归（阻断）：current_lin / baseline_lin 必须落在基线 gate.linn_ratio_pass
     区间（默认 [0.5,1.2]）。>1.2=退化；<0.5=疑似量尺/样张/定位被改（防把
     测量错误当成"大改善"放过）。
  3. WPS 差距（仅报告）：current_lin / wps_lin 打印为 KNOWN GAP，不阻断。
     当前约 4.18x，差距在下半页曲率，用户已选 C 接受；曲率场跨样本误伤已否决。

模式：
  py -3.12 preflight_accept.py --version 1.5.48
      full：检查模拟器 → 必要时构建/安装同版本 debug → 跑 p2 dump → 量尺 → 判定。
  py -3.12 preflight_accept.py --from-dump PATH [--version 1.5.48]
      跳过模拟器，直接对已有 dump 图验收（快速复判/CI）。
  py -3.12 preflight_accept.py --selftest
      纯逻辑自检：注入 PASS / 退化 FAIL / 完整性 FAIL 三组，不依赖模拟器。

退出码：0=PASS，1=FAIL（阻断发布），2=配置/用法错误。
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))            # DocScanPro
BASELINE_PATH = os.path.join(HERE, "accept_baseline.json")
BENCH = os.path.join(ROOT, "tools", "benchmark", "real_20261121g")
ADB = "D:/Android/Sdk/platform-tools/adb.exe"
PKG = "com.openscan.docscan.debug"
ACT = PKG + "/com.openscan.docscan.DebugScanActivity"
SAMPLE = os.path.join(BENCH, "user_p2_rot.jpg")
REMOTE = "/data/local/tmp/gate_p2.jpg"
DUMP_LOCAL = os.path.join(BENCH, "gate_out.png")
GRADLE_KTS = os.path.join(ROOT, "app", "build.gradle.kts")

sys.path.insert(0, BENCH)

# 顶层导入：确保 cv2 / rms_robust 在模块加载时一次性解析，避免函数内延迟导入
# 在不同工作目录 / sys.path[0] 组合下出现不稳定（Windows py launcher 路径解析）。
try:
    import cv2 as _cv2
except ImportError as _e:  # pragma: no cover
    print("[FAIL] 依赖 cv2 不可用: %s (请用能 import cv2 的 Python 运行)" % _e)
    raise
import rms_robust as _rms


def info(m):
    print("[..] " + m)


def ok(m):
    print("[OK] " + m)


def warn(m):
    print("[!!] " + m)


def fail(m):
    print("[FAIL] " + m)


def load_baseline():
    with open(BASELINE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def decide(lin, inlier, baseline, structure=None):
    """纯判定函数（可单测）。返回 (verdict, items)。
    items: list of (category, ok, detail)。category ∈ 完整性/回归/报告。

    structure: 可选 dict(ink, cc25, white)，跨页通用的结构指标（无需 cy）。
    用于拦截"全白/黑楔/CC 腰斩"等灾难性回归——这类失败与几何无关，
    单看 lin 可能反而下降（如全白页 lin 很小），必须独立检查。
    """
    items = []
    g = baseline["gate"]
    lo, hi = g["lin_ratio_pass"]
    min_inl = g.get("min_inlier", 6)

    # 1) 完整性：inlier
    inl_ok = inlier >= min_inl
    items.append(("完整性", inl_ok,
                  "inlier=%d (min %d)" % (inlier, min_inl)))

    # 1b) 结构完整性（跨页通用，无需目标行 cy）。区间来自 v1.5.48-83
    # p2 系列真实 dump 实测（ink 0.059~0.064 / CC25 821~866 / white 0.936~0.941），
    # 取大余量只拦灾难，不做精细判定（避免误伤跨页差异）。
    struct_ok = True
    if structure is not None and "structure" in g:
        sg = g["structure"]
        badges = []
        for key, label in (("ink", "墨占比"), ("cc25", "CC数"), ("white", "白占比")):
            v = structure.get(key)
            rng = sg.get(key)
            if v is None or rng is None:
                continue
            good = rng[0] <= v <= rng[1]
            struct_ok = struct_ok and good
            badges.append("%s %.4g∈[%.3g,%.3g]%s" %
                          (label, v, rng[0], rng[1], "" if good else " ✗"))
        items.append(("结构", struct_ok, " ".join(badges) if badges else "(无数据)"))

    # 2) 回归阻断
    base_lin = baseline["target_line"]["lin"]
    ratio = lin / base_lin if base_lin > 0 else float("inf")
    if ratio > hi:
        reg_ok, reg_msg = False, "lin %.2f / 基线 %.2f = %.2fx > %.2f 回归退化" % (
            lin, base_lin, ratio, hi)
    elif ratio < lo:
        reg_ok, reg_msg = False, "lin %.2f / 基线 %.2f = %.2fx < %.2f 疑似量尺/样张/定位改变" % (
            lin, base_lin, ratio, lo)
    else:
        reg_ok, reg_msg = True, "lin %.2f / 基线 %.2f = %.2fx ∈ [%.2f,%.2f]" % (
            lin, base_lin, ratio, lo, hi)
    items.append(("回归", reg_ok, reg_msg))

    # 3) WPS 差距（仅报告，不参与 verdict）
    wps_lin = baseline["wps_reference"]["lin"]
    wr = lin / wps_lin if wps_lin > 0 else float("inf")
    items.append(("报告", True,
                  "vs WPS %.2f = %.2fx (KNOWN GAP, 不阻断)" % (wps_lin, wr)))

    verdict = "PASS" if (inl_ok and reg_ok and struct_ok) else "FAIL"
    return verdict, items, ratio, wr


def print_verdict(verdict, items, tag):
    print("=" * 60)
    print("  验收结论 [%s] : %s" % (tag, verdict))
    for cat, good, detail in items:
        mark = "OK  " if good else "FAIL"
        print("   [%s] %-4s %s" % (mark, cat, detail))
    print("=" * 60)


def adb(args, check=False, binary=False):
    cmd = [ADB] + args
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check and r.returncode != 0:
        raise RuntimeError("adb 失败: %s (%s)" % (" ".join(args),
                           r.stderr.decode("utf-8", "replace").strip()))
    return r.stdout if binary else r.stdout.decode("utf-8", "replace")


def adb_state():
    return adb(["get-state"]).strip()


def installed_version():
    out = adb(["shell", "dumpsys", "package", PKG])
    for line in out.splitlines():
        if "versionName=" in line:
            return line.split("versionName=", 1)[1].strip()
    return None


def gradle_version():
    import re
    src = open(GRADLE_KTS, "r", encoding="utf-8").read()
    m = re.search(r"versionName\s*=\s*\(project\.findProperty.*?\)\s*\?:\s*\"([^\"]+)\"", src)
    return m.group(1) if m else None


def build_install_debug(version):
    env = dict(os.environ)
    env["JAVA_HOME"] = "D:/Android/JDK17"
    info("构建 debug 包 (versionName=%s) ..." % version)
    r = subprocess.call([os.path.join(ROOT, "gradlew.bat"), "assembleDebug",
                         "-PversionName=" + version], cwd=ROOT, env=env)
    if r != 0:
        raise RuntimeError("assembleDebug 失败 (exit=%d)" % r)
    apks = []
    d = os.path.join(ROOT, "app", "build", "outputs", "apk", "debug")
    if os.path.isdir(d):
        apks = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".apk")]
    if not apks:
        raise RuntimeError("找不到 debug APK")
    apk = max(apks, key=os.path.getmtime)
    info("安装 debug 包 %s ..." % os.path.basename(apk))
    out = adb(["install", "-r", apk])
    if "Success" not in out:
        raise RuntimeError("adb install 失败: " + out.strip()[-200:])


def run_dump():
    info("推送 p2 样张并跑 dump ...")
    adb(["push", SAMPLE, REMOTE], check=True)
    adb(["shell", "run-as", PKG, "rm", "-rf", "files/scanout"])
    adb(["shell", "am", "force-stop", PKG])
    adb(["logcat", "-c"])
    adb(["shell", "am", "start", "-n", ACT,
         "--es", "path", REMOTE, "--es", "action", "full",
         "--es", "mode", "BW", "--es", "dewarp", "1",
         "--es", "dump", "1", "--ei", "target", "4000"], check=True)
    for i in range(60):                       # 最多 240s，实测 ~32s
        time.sleep(4)
        if "_DONE" in adb(["shell", "run-as", PKG, "ls", "files/scanout"]):
            info("dump 完成，耗时 ~%ds" % ((i + 1) * 4))
            break
    else:
        raise RuntimeError("等待 _DONE 超时")
    files = [f.strip() for f in adb(["shell", "run-as", PKG, "ls", "files/scanout"]).splitlines()
             if f.strip()]
    outname = next((f for f in files if f.endswith("_out.png")), None)
    if outname is None:
        raise RuntimeError("dump 无 *_out.png: %s" % files)
    data = adb(["exec-out", "run-as", PKG, "cat", "files/scanout/" + outname],
               check=True, binary=True)
    with open(DUMP_LOCAL, "wb") as f:
        f.write(data)
    ok("dump 输出: %s (%d B)" % (DUMP_LOCAL, len(data)))
    return DUMP_LOCAL


def structure_metrics(im):
    """跨页通用结构指标：墨占比 / 白占比 / 连通域数(面积≥25)。

    不依赖目标行位置，用于拦截全白页、黑楔吞页、CC 腰斩等几何量尺看不见的灾难。
    连通域用 uint8 二值图，与 rms_robust 候选筛选同口径。
    """
    ink = float((im < 128).mean())
    white = float((im > 240).mean())
    bw = (im < 128).astype("uint8")
    n, _, st, _ = _cv2.connectedComponentsWithStats(bw, 8)
    cc25 = int((st[1:, _cv2.CC_STAT_AREA] >= 25).sum()) if n > 1 else 0
    return dict(ink=ink, white=white, cc25=cc25)


def measure_dump(path, baseline):
    im = _cv2.imread(path, 0)
    if im is None:
        raise RuntimeError("读图失败: " + path)
    cy = int(round(baseline["target_line"]["cy"] * im.shape[0] / 4020))
    res = _rms.measure(im, cy, half=baseline["target_line"]["half"])
    if res is None:
        raise RuntimeError("量尺返回 none（候选/内点不足）: cy=%d" % cy)
    return res, cy, im.shape, structure_metrics(im)


def selftest():
    b = load_baseline()
    cases = [
        ("基线复现", b["target_line"]["lin"], b["target_line"]["inlier"], "PASS"),
        ("退化 1.5x", b["target_line"]["lin"] * 1.5, b["target_line"]["inlier"], "FAIL"),
        ("异样 0.3x", b["target_line"]["lin"] * 0.3, b["target_line"]["inlier"], "FAIL"),
        ("inlier 不足", b["target_line"]["lin"], 3, "FAIL"),
        ("全白页", b["target_line"]["lin"], b["target_line"]["inlier"], "FAIL",
         dict(ink=0.001, cc25=3, white=0.999)),
        ("黑楔吞页", b["target_line"]["lin"], b["target_line"]["inlier"], "FAIL",
         dict(ink=0.30, cc25=60, white=0.70)),
    ]
    all_ok = True
    for case in cases:
        name, lin, inl, expect = case[:4]
        struct = case[4] if len(case) > 4 else None
        v, items, _, _ = decide(lin, inl, b, struct)
        good = v == expect
        all_ok = all_ok and good
        print("  [%s] %-10s lin=%.2f inlier=%d → %s (期望 %s)" %
              ("OK" if good else "NO", name, lin, inl, v, expect))
    print("SELFTEST " + ("PASS" if all_ok else "FAIL"))
    return 0 if all_ok else 1


def main():
    ap = argparse.ArgumentParser(description="发布前图像质量验收门禁")
    ap.add_argument("--version", default=None, help="目标 versionName（full 模式必需）")
    ap.add_argument("--from-dump", default=None, help="直接验收已有 dump PNG，跳过模拟器")
    ap.add_argument("--selftest", action="store_true", help="纯逻辑自检，不依赖模拟器")
    args = ap.parse_args()

    b = load_baseline()
    if args.selftest:
        return selftest()

    if args.from_dump:
        # 相对路径基于工程根解析，保证从任意工作目录调用都稳定
        path = args.from_dump if os.path.isabs(args.from_dump) else os.path.join(ROOT, args.from_dump)
        info("--from-dump 模式: %s" % path)
    else:
        ver = args.version or gradle_version()
        if ver is None:
            fail("无法确定版本号：请传 --version 或修 build.gradle.kts")
            return 2
        if adb_state().strip() != "device":
            fail("模拟器不在线 (adb get-state != device) —— 完整性 fail-closed")
            return 1
        cur = installed_version()
        if cur != ver:
            info("debug 版本 %s ≠ 目标 %s，重建安装" % (cur, ver))
            try:
                build_install_debug(ver)
            except Exception as e:
                fail(str(e))
                return 1
        cur = installed_version()
        if cur != ver:
            fail("debug 版本校验失败: %s ≠ %s" % (cur, ver))
            return 1
        ok("模拟器在线，debug 版本 %s 匹配" % ver)
        try:
            path = run_dump()
        except Exception as e:
            fail("dump 失败: %s —— 完整性 fail-closed" % e)
            return 1

    try:
        res, cy, shape, struct = measure_dump(path, b)
    except Exception as e:
        fail("量尺失败: %s —— 完整性 fail-closed" % e)
        return 1
    expect_h = 4020
    if abs(shape[0] - expect_h) > 40:
        fail("图高 %d 与基线 %d 不符（样张/尺寸被改）—— 完整性 fail-closed" %
             (shape[0], expect_h))
        return 1
    ok("量尺: cy=%d shape=%s ang=%+.2f lin=%.2f quad=%.2f sag=%+.1f n=%d/%d" %
       (cy, shape, res["ang"], res["lin"], res["quad"], res["sag"],
        res["n"], res["n_all"]))
    ok("结构: ink=%.4f cc25=%d white=%.4f" %
       (struct["ink"], struct["cc25"], struct["white"]))

    verdict, items, ratio, wr = decide(res["lin"], res["n"], b, struct)
    print_verdict(verdict, items, args.from_dump or "full")
    if verdict == "FAIL":
        fail("发布门禁未通过：禁止对外发布。请检查回归/完整性项。")
        return 1
    ok("发布门禁通过。vs WPS %.2fx 为已知曲率差距（用户已选 C 接受），不阻断。" % wr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

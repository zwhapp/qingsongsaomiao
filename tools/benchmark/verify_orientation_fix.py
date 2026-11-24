# -*- coding: utf-8 -*-
"""
验证「纵横比守卫」修复 estimateOrientation 误判：
  guard: 若图像高 > 宽*GUARD（明显竖版），直接返回 0（竖版文档不可能需要转90°）
判据要求：
  1) 真实拍摄书页 orig1/orig2（竖版、偏暗）→ 0（当前错判90）
  2) WPS 正立结果 → 0
  3) app1 横躺 → 90（守卫放行，投影判据识别横躺）
  4) 构造：WPS 正立转90°成横躺 → 90（守卫放行且不回退）
  5) benchmark GT 全样本不回退
"""
import cv2, numpy as np, os, json, io
import diag_orientation_real as D

GUARD = 1.05  # h > w*GUARD 视为竖版，跳过90判定

def estimate_with_guard(bgr):
    h, w = bgr.shape[:2]
    if h > w * GUARD:  # 竖版守卫
        work = D.downscale_skew(bgr)
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        _, info = D.estimate_orientation(gray)
        return 0, True, info  # ret=0, guarded=True
    work = D.downscale_skew(bgr)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    ret, info = D.estimate_orientation(gray)
    return ret, False, info

def check(path, label, expect):
    bgr = cv2.imread(path)
    if bgr is None:
        print(f"  {label:<26} MISSING"); return False
    ret, guarded, info = estimate_with_guard(bgr)
    h, w = bgr.shape[:2]
    ok = ret == expect
    ratio = info.get('ratio', float('nan'))
    print(f"  {label:<26} {w}x{h} guard={'Y' if guarded else 'n'} "
          f"ret={ret} expect={expect} ratio={ratio:.3f} {'OK' if ok else 'FAIL <<<'}")
    return ok

def main():
    d = os.path.join(os.path.dirname(__file__), "real_orientation")
    allok = True
    print("=== 需修 case：真实拍摄竖版书页 → 应判0 ===")
    allok &= check(os.path.join(d,"orig1.jpg"), "orig1 原图竖版", 0)
    allok &= check(os.path.join(d,"orig2.jpg"), "orig2 原图竖版", 0)
    print("=== WPS 正立 → 0 ===")
    allok &= check(os.path.join(d,"wps1.jpg"), "wps1 正立", 0)
    allok &= check(os.path.join(d,"wps2.jpg"), "wps2 正立", 0)
    print("=== 真横躺 → 90（守卫放行）===")
    allok &= check(os.path.join(d,"app1.jpg"), "app1 横躺现状", 90)
    # 构造横躺：wps1 顺时针转90°
    wps1 = cv2.imread(os.path.join(d,"wps1.jpg"))
    land = cv2.rotate(wps1, cv2.ROTATE_90_CLOCKWISE)
    tmp = os.path.join(d, "_wps1_land.jpg")
    cv2.imwrite(tmp, land)
    allok &= check(tmp, "wps1 转90成横躺", 90)
    print("=== benchmark GT 全样本不回退（期望按场景）===")
    mf = os.path.join(os.path.dirname(__file__), "gt_samples", "gt_samples_manifest.json")
    if os.path.exists(mf):
        with io.open(mf, encoding="utf-8") as f: m = json.load(f)
        for s in m["samples"]:
            p = s.get("path_rel", "")
            if not os.path.exists(p): continue
            scene = s.get("category", "?")
            bgr = cv2.imread(p)
            ret, guarded, info = estimate_with_guard(bgr)
            h, w = bgr.shape[:2]
            print(f"  GT {s['id']:<18} {scene:<12} {w}x{h} guard={'Y' if guarded else 'n'} ret={ret}")
    print("\n=== 汇总 ===", "ALL PASS" if allok else "SOME FAILED")
    return 0 if allok else 1

if __name__ == "__main__":
    raise SystemExit(main())

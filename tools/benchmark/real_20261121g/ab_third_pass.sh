#!/bin/bash
# 同版本 A/B：rc=0 关第三程 / 默认开第三程，跑同一张原图并分别留档输出。
set -u
export MSYS_NO_PATHCONV=1
ADB="D:/Android/Sdk/platform-tools/adb.exe"
PKG="com.openscan.docscan.debug"
ACT="$PKG/com.openscan.docscan.DebugScanActivity"
ROOT="C:/Users/zwhco/WorkBuddy/2026-10-14-11-24-59/DocScanPro"
OUT="$ROOT/tools/benchmark/real_20261121g"
IMG="${1:-$OUT/orig.jpg}"
REMOTE="/data/local/tmp/ab_input.jpg"

run_one() {
  local tag="$1" rcval="$2"
  $ADB push "$IMG" "$REMOTE" >/dev/null 2>&1
  $ADB shell chmod 644 "$REMOTE" >/dev/null 2>&1
  $ADB shell "run-as $PKG rm -rf files/scanout" >/dev/null 2>&1
  $ADB shell am force-stop $PKG >/dev/null 2>&1
  $ADB logcat -c >/dev/null 2>&1
  local extra=""
  if [ "$rcval" = "0" ]; then extra="--es rc 0"; fi
  $ADB shell am start -n "$ACT" --es path "$REMOTE" --es action full --es mode BW --es dewarp 1 --es dump 1 --ei target 4000 $extra >/dev/null 2>&1
  local done=0
  for i in $(seq 1 150); do
    sleep 4
    if $ADB shell "run-as $PKG ls files/scanout/_DONE" 2>/dev/null | grep -q _DONE; then done=1; break; fi
  done
  [ "$done" -eq 0 ] && { echo "$tag TIMEOUT"; return 1; }
  local fname
  fname=$($ADB shell "run-as $PKG ls files/scanout" 2>/dev/null | tr -d '\r' | grep '_out.png$' | head -1)
  $ADB exec-out "run-as $PKG cat files/scanout/$fname" > "$OUT/ab_${tag}.png" 2>/dev/null
  echo "--- $tag logs ---"
  $ADB logcat -d -s DebugScan:I ScanPipeline:I 2>&1 | grep -E "第三程|两程展平采纳|OK " | tail -4
}

run_one "rc_off" 0
run_one "rc_on"  1
ls -la "$OUT"/ab_rc_*.png

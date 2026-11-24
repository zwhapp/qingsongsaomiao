#!/bin/bash
# 用 debug 包跑同一张原图，对比 dewarp 开/关的输出。
#   bash emu_variant.sh <dewarp 0|1> <tag>
set -u
export MSYS_NO_PATHCONV=1
ADB="D:/Android/Sdk/platform-tools/adb.exe"
PKG="com.openscan.docscan.debug"
ACT="$PKG/com.openscan.docscan.DebugScanActivity"
ROOT="C:/Users/zwhco/WorkBuddy/2026-10-14-11-24-59/DocScanPro"
OUT="$ROOT/tools/benchmark/real_20261120"
APK="$ROOT/app/build/outputs/apk/debug/QingSongScan-v1.5.26-62-debug.apk"
DEWARP="${1:-1}"
TAG="${2:-dw${DEWARP}}"
mkdir -p "$OUT"
S=$($ADB get-state 2>/dev/null | tr -d '\r')
if [ "$S" != "device" ]; then
  $ADB reconnect offline >/dev/null 2>&1
  sleep 3
  $ADB wait-for-device >/dev/null 2>&1
fi
$ADB install -r -d "$APK" 2>&1 | tail -1
$ADB shell "run-as $PKG rm -rf files/scanout" >/dev/null 2>&1
$ADB shell am force-stop $PKG >/dev/null 2>&1
$ADB logcat -c >/dev/null 2>&1
$ADB shell am start -n "$ACT" --es assets "p47.jpg" --es action "full" --es dewarp "$DEWARP" >/dev/null 2>&1
for i in $(seq 1 90); do
  sleep 4
  if $ADB shell "run-as $PKG ls files/scanout/_DONE" 2>/dev/null | grep -q _DONE; then
    echo "finish after $((i*4))s"
    break
  fi
done
for f in $($ADB shell "run-as $PKG ls files/scanout" 2>/dev/null | tr -d '\r'); do
  $ADB exec-out "run-as $PKG cat files/scanout/$f" > "$OUT/${TAG}_$f" 2>/dev/null
  echo "  ${TAG}_$f  $(stat -c %s "$OUT/${TAG}_$f" 2>/dev/null || echo 0) bytes"
done
$ADB logcat -d -s DebugScan:I ScanPipeline:I DocumentGeometry:I | tail -40

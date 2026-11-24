#!/bin/bash
# 在模拟器跑 p48 完整管线。用法: bash emu.sh <action full|quad> <tag>
set -u
export MSYS_NO_PATHCONV=1
ADB="D:/Android/Sdk/platform-tools/adb.exe"
PKG="com.openscan.docscan.debug"
ACT="$PKG/com.openscan.docscan.DebugScanActivity"
ROOT="C:/Users/zwhco/WorkBuddy/2026-10-14-11-24-59/DocScanPro"
OUT="$ROOT/tools/benchmark/real_20261120b"
APK="$ROOT/app/build/outputs/apk/debug/QingSongScan-v1.5.27-63-debug.apk"
ACTION="${1:-full}"; TAG="${2:-run}"
mkdir -p "$OUT"
S=$($ADB get-state 2>/dev/null | tr -d '\r')
if [ "$S" != "device" ]; then $ADB reconnect offline >/dev/null 2>&1; sleep 3; $ADB wait-for-device >/dev/null 2>&1; fi
$ADB install -r -d "$APK" 2>&1 | tail -1
$ADB shell "run-as $PKG rm -rf files/scanout" >/dev/null 2>&1
$ADB shell am force-stop $PKG >/dev/null 2>&1
$ADB logcat -c >/dev/null 2>&1
$ADB shell am start -n "$ACT" --es assets "p48.jpg" --es action "$ACTION" --es mode GRAY >/dev/null 2>&1
for i in $(seq 1 90); do
  sleep 4
  if $ADB shell "run-as $PKG ls files/scanout/_DONE" 2>/dev/null | grep -q _DONE; then echo "finish after $((i*4))s"; break; fi
done
for f in $($ADB shell "run-as $PKG ls files/scanout" 2>/dev/null | tr -d '\r'); do
  $ADB exec-out "run-as $PKG cat files/scanout/$f" > "$OUT/${TAG}_$f" 2>/dev/null
  echo "  ${TAG}_$f  $(stat -c %s "$OUT/${TAG}_$f" 2>/dev/null || echo 0) bytes"
done
$ADB logcat -d -s DebugScan:I ScanPipeline:I DocumentGeometry:I | tail -30

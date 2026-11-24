#!/bin/bash
# usage: bash emu.sh <tag> <asset> [BW|GRAYSCALE|ORIGINAL] [dewarp:0|1] [target]
set -u
export MSYS_NO_PATHCONV=1
ADB="D:/Android/Sdk/platform-tools/adb.exe"
PKG="com.openscan.docscan.debug"
ACT="$PKG/com.openscan.docscan.DebugScanActivity"
ROOT="C:/Users/zwhco/WorkBuddy/2026-10-14-11-24-59/DocScanPro"
OUT="$ROOT/tools/benchmark/real_20261121"
APK="$ROOT/app/build/outputs/apk/debug/QingSongScan-v1.5.39-75-debug.apk"
TAG="${1:-base}"; ASSET="${2:-p63.jpg}"; MODE="${3:-BW}"; DEWARP="${4:-1}"; TARGET="${5:-4000}"
S=$($ADB get-state 2>/dev/null | tr -d '\r')
if [ "$S" != "device" ]; then $ADB reconnect offline >/dev/null 2>&1; sleep 3; $ADB wait-for-device >/dev/null 2>&1; fi
$ADB install -r -d "$APK" 2>&1 | tail -1
$ADB shell "run-as $PKG rm -rf files/scanout" >/dev/null 2>&1
$ADB shell am force-stop $PKG >/dev/null 2>&1
$ADB logcat -c >/dev/null 2>&1
$ADB shell am start -n "$ACT" --es assets "$ASSET" --es action full --es mode "$MODE" --es dewarp "$DEWARP" --es dump 1 --ei target "$TARGET" >/dev/null 2>&1
for i in $(seq 1 200); do
  sleep 4
  if $ADB shell "run-as $PKG ls files/scanout/_DONE" 2>/dev/null | grep -q _DONE; then echo "finish after $((i*4))s"; break; fi
done
rm -f "$OUT/${TAG}_"*
for f in $($ADB shell "run-as $PKG ls files/scanout" 2>/dev/null | tr -d '\r'); do
  $ADB exec-out "run-as $PKG cat files/scanout/$f" > "$OUT/${TAG}_$f" 2>/dev/null
done
ls -la "$OUT/${TAG}_"* 2>/dev/null | awk '{print "  "$5, $9}'
echo '--- logs ---'
$ADB logcat -d -s DebugScan:I ScanPipeline:I | grep -E "quad|展平|两程|OK |FAIL|seed|收口" | tail -20

#!/bin/bash
# 用角度表场新版 debug APK 跑 p2 样本，dump 到新前缀，历史 up2_* 原地保留
set -u
export MSYS_NO_PATHCONV=1
ADB="D:/Android/Sdk/platform-tools/adb.exe"
PKG="com.openscan.docscan.debug"
ACT="$PKG/com.openscan.docscan.DebugScanActivity"
ROOT="C:/Users/zwhco/WorkBuddy/2026-10-14-11-24-59/DocScanPro"
OUT="$ROOT/tools/benchmark/real_20261121g"
IMG="$OUT/user_p2_rot.jpg"
REMOTE="/data/local/tmp/angtable_p2.jpg"
PREFIX="lac6_rawangle_"
S=$($ADB get-state 2>/dev/null | tr -d '\r')
if [ "$S" != "device" ]; then $ADB reconnect offline >/dev/null 2>&1; sleep 3; $ADB wait-for-device >/dev/null 2>&1; fi
$ADB push "$IMG" "$REMOTE" 2>&1 | tail -1
$ADB shell chmod 644 "$REMOTE" >/dev/null 2>&1
$ADB shell "run-as $PKG rm -rf files/scanout" >/dev/null 2>&1
$ADB shell am force-stop $PKG >/dev/null 2>&1
$ADB logcat -c >/dev/null 2>&1
$ADB shell am start -n "$ACT" --es path "$REMOTE" --es action full --es mode BW --es dewarp 1 --es dump 1 --ei target 4000 >/dev/null 2>&1
DONE=0
for i in $(seq 1 120); do
  sleep 4
  if $ADB shell "run-as $PKG ls files/scanout/_DONE" 2>/dev/null | grep -q _DONE; then echo "finish after $((i*4))s"; DONE=1; break; fi
done
[ "$DONE" -eq 0 ] && echo "TIMEOUT waiting _DONE"
for f in $($ADB shell "run-as $PKG ls files/scanout" 2>/dev/null | tr -d '\r'); do
  $ADB exec-out "run-as $PKG cat files/scanout/$f" > "$OUT/$PREFIX$f" 2>/dev/null
done
ls -la "$OUT/$PREFIX"* 2>/dev/null | awk '{print "  "$5, $9}'
echo '--- logs ---'
$ADB logcat -d -s DebugScan:I ScanPipeline:I | grep -E "quad|展平|两程|OK |FAIL|收口|角度" | tail -30

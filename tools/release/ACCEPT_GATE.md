# 发布前图像质量验收门禁（preflight_accept）

把 `rms_robust.py` 鲁棒量尺接入发布流水线：**打包后、对外发布前**自动在模拟器跑
p2 样张 dump 真实输出，量尺判定回归，FAIL 即中止发布。纯本地工具链，不动 app 算法。

## 一、文件与接线

- `preflight_accept.py`：门禁主体（三模式 full / --from-dump / --selftest）。
- `accept_baseline.json`：回归基线（v1.5.48-83 实测指标 + 判定阈值）。
- `release_all.py`：在 `guard(apk)` 之后、`github_release()` 之前调用门禁。
  - 默认执行；`--skip-accept` 显式跳过（醒目警告）；`--dry-run` 只打印计划。
  - 门禁 FAIL → `die(22)` → 中止，不推 GitHub/Gitee、不打 tag。

## 二、双门槛判定（避免门禁永久红灯或形同虚设）

| 类别 | 规则 | 是否阻断 |
|---|---|---|
| 完整性 | 模拟器在线 / debug 版本匹配 / dump 成功 / 图高≈4020 / inlier≥6 | **FAIL 即阻断**（fail-closed，测不了=不通过） |
| 结构（v1.5.49 新增） | 墨占比 0.035~0.10 / CC25 500~1400 / 白占比 0.88~0.98（跨页通用，无需 cy） | **FAIL 即阻断**，拦全白页/黑楔吞页/CC 腰斩 |
| 回归 | `current_lin / baseline_lin ∈ [0.5, 1.2]`；>1.2 退化，<0.5 疑似量尺/样张/定位被改 | **FAIL 即阻断** |
| WPS 差距 | `current_lin / wps_lin`，当前 4.18x | **仅报告 KNOWN GAP，不阻断** |

WPS 差距不阻断的原因：该差距是下半页曲率所致，曲率二次场跨样本会误伤弱弧度页与
表格页，已按铁律否决；用户已选 C 接受当前几何。若用它阻断，门禁会永久红灯。

## 三、运行方式（重要：必须用 `py -3.12`）

本机 py launcher 有两个 3.12：默认 `py` / `python3` 落到 Astral/CPython3.12.15
（**无 cv2**），`py -3.12` 才是装了 cv2 的 Python3.12.10。切勿用 shebang
`#!/usr/bin/env python3` 或无标签的 `py`（脚本已刻意去掉该 shebang）。

```bash
# 自检判定逻辑（不依赖模拟器）
py -3.12 tools/release/preflight_accept.py --selftest

# 直接复判已有 dump 图（快速/CI，跳过模拟器）
py -3.12 tools/release/preflight_accept.py --from-dump tools/benchmark/real_20261121g/gate_out.png

# full：模拟器在线 → 版本校验 → 必要时重建 debug → dump → 量尺 → 判定
py -3.12 tools/release/preflight_accept.py --version 1.5.48

# 发布流水线（含门禁）
py -3.12 tools/release/release_all.py --version 1.5.49 --dry-run   # 先看计划
py -3.12 tools/release/release_all.py --version 1.5.49             # 正式发布（含门禁）
```

退出码：0=PASS，1=FAIL（阻断发布），2=配置/用法错误。

## 四、验证记录（2026-11-23）

- `--selftest`：6/6 通过（基线复现 PASS；退化 1.5x / 异样 0.3x / inlier 不足 / 全白页 / 黑楔吞页 均 FAIL）。
  v1.5.49 增结构门：墨占比/CC25/白占比，阈值取 v1.5.48-83 p2 实测（0.0608/821/0.9392）的大余量。
- `--from-dump` 真实 dump 图：PASS，lin 5.22 / 1.00x，vs WPS 4.18x KNOWN GAP。
- `full` 模式：模拟器 28s dump，`gate_out.png` 量尺与基线逐位一致，PASS。
- FAIL 路径：注入基线 lin=17.4 使当前输出成 0.30x 异样 → FAIL、退出码 1，随后已恢复基线。
- `release_all.py --dry-run`：门禁计划打印在 guard 后、GitHub 前，未触发任何实际发布。
- 路径稳定性：从工程根与 tools/release 两目录运行均通过（相对路径基于 ROOT 解析）。

## 五、端到端拦截演练（2026-11-23，真实发布流水线）

不是 selftest、不是 dry-run：跑真实 `release_all.py`（非 dry-run、真实模拟器 dump、
真实 GitHub/Gitee 凭据在线），验证门禁确实在对外发布前挡住。

- 注入：临时把 `accept_baseline.json` 的 `target_line.lin` 由 5.22 改为 3.00
  （等价于当前输出相对基线退化 1.74x，走"回归退化阻断"规则）。
- 预检：`preflight_accept.py --from-dump` → FAIL，exit=1
  （完整性 OK / 回归 FAIL 1.74x>1.20 / WPS 差距仅报告）。
- 端到端：`py -3.12 tools/release/release_all.py --version 1.5.48 --code 83 --no-build`
  - 环境检查通过（gh 已登录、GITEE_TOKEN 32 字符）、守卫通过（68.2 MB 分发版）。
  - 门禁 full 模式真实跑模拟器 dump（36s），量尺 lin=5.22、inlier=19，与基线一致。
  - 判定 FAIL → `die(22)`，**exit=22**；日志停在 `[ERROR] 发布前验收门禁未通过`。
- 零副作用核验（演练前/后逐项 diff）：
  - GitHub Releases 列表不变（线上最新仍 v1.5.22，未创建 v1.5.48）。
  - 本地 `git tag -l` 不变（未打 tag、未推送）。
  - `E:/WORKBUDDY/QINGSONGSCAN/QingSongScan-v1.5.48-83-release.apk` SHA-256 不变
    （`dd2f98a5...f7e4`）。
  - `build.gradle.kts` versionCode 仍 83（`--code 83` 避免自动 +1 写回）。
  - 日志无 `GitHub Release 完成`/`Gitee Release 完成`/`全部完成` 等发布标记。
- 恢复：基线 lin 还原 5.22、dump 图还原；`--from-dump` 复验 PASS（1.00x），
  仅删除本次演练自建的 `.drillbak` 临时备份，未动任何历史产物。
- 完整终端日志：`tools/release/drill_block_20261123.log`。

## 六、后续维护

- 有新的、经用户肉眼确认的真实改善后，更新 `accept_baseline.json` 的 `target_line`
  指标（lin/ang/quad/sag/inlier）与 version，作为新回归基准。**不要**为迁就一次
  退化而放宽阈值。
- `gate.lin_ratio_pass` 默认 [0.5,1.2]；调整需有明确理由并记录。

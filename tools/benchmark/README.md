# 扫描算法 Benchmark（落地路线第一步）

把散落在 `tools/train/diag_*.py` 的验证口径收敛成一个可复现入口，用于裁决
"算法改动是否真的改进"。这是《扫描算法对标分析.html》第 4 节的第一步交付物。

## 运行环境（重要）

必须用带 cv2/litert 的解释器，不是默认的 `python3`：

```bash
PY=/c/Users/zwhco/.workbuddy/binaries/python/envs/default/Scripts/python.exe
```

依赖：`opencv-python` 5.1 / `numpy 2.5` / `ai-edge-litert 2.3` /
`rapidocr-onnxruntime 1.2.3`（OCR，自带中英文模型，CPU 可跑）。
OCR 类指标（CER / 高光区字符数 / dewarp 增益）已解锁，不再 pending。

## 三个脚本

| 脚本 | 作用 |
|---|---|
| `make_manifest.py` | 生成/校验自证 GT 样本清单（sha256 锁定） |
| `gen_gt_samples.py` | **生成 35 张渲染真值 GT 样本**（7 场景 ×5，真值四角来自透视 dst，含 OCR 真值文本） |
| `ocr_util.py` | rapidocr 封装 + CER 计算 |
| `dewarp.py` | 曲面展平：OCR 反馈闭环选锅底幅度（★ 采用）+ 几何版（对照，不推荐） |
| `gen_glare_pairs.py` | **生成 45 张配对式反光样本**（清晰页+受控高光，GT 沿用清晰页真值） |
| `glare.py` | P0 反光抑制：纯 CV（局部min池化检测+分位重映射），可移植 Kotlin |
| `run_benchmark.py` | 统一评测入口 + 基线锁定 + 回归对比 |
| `baselines/v1.5.21-57.json` | 旧基线（自证 GT，仅参考） |
| `baselines/v1.5.21-57-gtv1.json` | 真值 GT + OCR 指标基线（dewarp 前） |
| `baselines/v1.5.21-57-gtv2-dewarp.json` | 含 dewarp 闭环结果的基线 |
| `baselines/v1.5.21-57-gtv3-glare.json` | **当前基线**（含 P0 反光抑制） |

## 常用命令

```bash
# 校验基准样本未被改动
$PY tools/benchmark/make_manifest.py

# 跑一次看结果（含对拍图）
$PY tools/benchmark/run_benchmark.py

# 改动算法后，与基线对比裁决（核心用法）
$PY tools/benchmark/run_benchmark.py --compare v1.5.21-57

# 确认改进稳定后，锁定为新基线
$PY tools/benchmark/run_benchmark.py --save-baseline v1.5.22-58
```

## 指标口径与裁决议程

以 `/version` 无关；关键在**两个 IoU 列的区分**：

- **IoU vs GPL（有效裁决列）**：以 GPL 分割模型（`_model_dl/model.tflite`）作独立参考基准。
  GPL 因许可不可外发，但作**评估基准有效**。边界算法改动看这一列。
- **IoU vs GT（自证列，仅观察）**：GT 来自 `tools/train/real_labels.json`。
  经逐点核验，该 GT 与 TextSeedDetector 复刻输出偏差 <0.26px（256 空间），
  判定为**文本种子检测器回标**，非独立人工标注。因此 textseed 的该项≈1.0 属自证，
  **不可作为质量证据**。要消除此缺陷需补真正的人工标注 GT。

其余：
- `corner_err_pct`：4 角平均欧氏距离 / 短边（vs 同一自证 GT，仅供参考）。
- `skew`：合成旋转 -15° 回归的 |估计-GT| 绝对误差。A=现行 Hough，C=墨迹投影（改进候选）。
- `paper_uniformity`：去阴影后"空白区纸面 - 文字区纸面"落差（分块 P90 口径，越低越均匀）。
- `bin_black_cc`：二值化黑连通域数（越少笔画越连贯，须防过度糊化）。
- `gt_ocr`：渲染真值文本 vs rapidocr 的端到端 CER，按场景统计。
- `dewarp`：OCR 反馈闭环选锅底幅度后的 CER（before→after），详见下节。
- `pending_metrics`：方向正确率 / 端到端耗时——需真值标签或真机，未伪造。

## 当前基线值（v1.5.21-57）

| 指标 | gpl(基准) | v3(自研候选) | textseed(分发版实际) |
|---|---|---|---|
| IoU vs GPL | 1.000 | 0.665 | **0.837** |
| IoU vs GT（自证） | 0.838 | 0.691 | 0.999 |
| 命中率 | 5/5 | 4/5 | 5/5 |
| 均耗时(ms) | 94 | 1634 | 33 |

- 倾角合成回归误差：A(现行)=**0.40°**，C(墨迹)=1.50°（当前集样本少，A 反而更准，先如实记录）。
- 去阴影后纸面落差均值：**-0.51**（越低越均匀）。
- 二值化黑 CC（现行/迟滞）：book2 2619→1281、text_photo_full 1880→1454（迟滞显著更连贯）。

## 与项目铁律的关系

本 benchmark 是**评测**工具，不改动任何被测源码，不涉及 `sync_skew.py` / jvmcheck。
后续真正把某条算法写进 Kotlin 时，仍须走：离线量化跑赢基线 → `sync_skew.py` 逐字一致
→ `gradlew run` 桌面 JVM 真跑 → 再写 Kotlin。

## 真值 GT 集与 OCR（2026-11-18 新增）

自证 GT 缺陷已通过两条路径解决：

1. **渲染真值 GT**（`gt_samples/`，35 张）：用 `gen_synth` 的透视渲染链 + PIL 真实文字生成，
   四角取自透视变换目标角点 `dst`（渲染时精确已知），**不经过任何检测器** → 真正真值。
   覆盖 7 场景 ×5：clean / complex_bg / tilted / uneven_light / reflection / low_quality / curved。
   `gt_text` 为渲染所用文本，供 CER。
2. **OCR 引擎**：`pip install rapidocr-onnxruntime==1.2.3`（已装，自带中英文模型，CPU 可跑）。
   `ocr_util.py` 封装识别与 CER。原先 pending 的 `ocr_cer` / 高光区字符数已解锁，
   结果见基线的 `gt_ocr` 字段。

注意：GT 集文字字号经过校准（输出字高 ≥18px），否则 OCR 识不出会让 CER 被字号混淆。
旧的小字号版本备份在 `gt_samples_v0_smallfont/` 与 `baselines/*-smallfont.json`。

**有效裁决列更新**：边界算法改动看 `gt_boundary.*.iou`（渲染真值，最可信），
其次 `boundary.*.iou_vs_gpl`；`boundary.*.iou_vs_gt` 仍是自证列仅观察。

## 曲面展平 dewarp（2026-11-18 新增，P1）

**成果**：OCR 反馈闭环把曲面场景 CER 从 **0.435 → 0.000**（超额达成 0.1 目标），
其余 6 场景零误伤，全场景 CER 0.097 → 0.034。

**原理**：书页"锅底"变形 = 逐列垂直位移，抛物线场 `s(x)=amp·(1-(2x/w-1)²)`
（中间最大、两端为 0，单参数不过拟合）。对候选 amp∈{0,8,16,24,32} 各拉平一次，
用 OCR 反馈分（置信度×字数加权）选最优 amp。

**为什么用 OCR 闭环而非纯几何判据**（踩坑实录，见 dewarp.py 注释）：
- 逐带互相关 → 文字行垂直周期性导致跨行错锁；
- 相邻带累积 → 内容沿 x 变化使漂移，正常页也算出 60px 假曲率；
- 投影锐度判据 → np.roll 与 remap 口径不一致，且正常页文字排布也产生更高假增益，
  实测无法区分"真弯曲"与"正常页"（需修页 dyn 1.0 vs 正常页 dyn 25.8，完全重叠）。
- oracle 测试证明 amp=+18 能把 CER 0.84→0，即弯曲是真因、抛物线模型正确，
  缺的只是稳健的 amp 估计 → OCR 反馈闭环解决。

**代价**：每样本 5 次 OCR（离线 74s/35 张）。端侧集成须复用管线已有 OCR，
并控制在用户可接受时延内；真机验收前不写 Kotlin。

## 反光抑制 glare（2026-11-19 新增，P0）

**关键认知**：现有 5 张 reflection 样本的高光基本落在空白处、没盖住文字 → CER 0.044 是"假低"
（与之前字号失真是同类基准缺陷）。用配对式专项集重新验证后得到三个铁事实：
1. **rapidocr 对"信息仍在"的高光极鲁棒**：alpha≤0.7 时 CER 几乎不掉；
2. **信息物理丢失的高光不可逆**：alpha≥0.9 时对比度 105→11，文字被洗白，任何算法救不回；
3. 因此**反光抑制的价值指标是视觉对比度，不是 CER**（CER 在有用/无用两档都无区分度）。

**算法**（`glare.py`，纯 CV 可移植）：
- 核心判据：**局部 min 池化(15×15)** —— 高光把"最暗的墨"都抬亮（正常页文字区 ~26，
  高光区 ~157/192/221），可分性极强。先后试过 std 自适应、相对基线抬升、连通域面积等判据，
  均在真实复杂场景误判（详见 glare.py 注释与报告）。
- 恢复：掩膜内分位重映射（p5 墨→40、p95 纸→255），配信息丢失保护（跨度<13 跳过）
  + 噪声爆炸保护（墨占比>30% 回退）。全程不置纯白，遵守擦除铁律。
- **铁律合规**：纯图像局部统计、无 OCR 闭环 → 可用 `sync_skew.py` 逐字同步 + jvmcheck 真跑。

**结果**：受控轻中度高光下高光区文字对比度 **+72~88**（如 a0.7: 45→117）；
真实 35 张 GT 页 **0/35 CER 劣化**（即使掩膜偶尔圈大也只压暗不毁字）。

**边界**：信息丢失档（a≥0.9）跳过；合成配对集与真实反光有域差距，视觉收益须真机确认。

## 端侧集成状态（2026-11-19 已落地，编译通过）

用户选择 **glare + dewarp 都集成、dewarp 默认自动**。两个算法均已写入 Kotlin
并走完铁律（sync_skew.py 逐字一致 → gradlew run 桌面 JVM 真跑 → compileReleaseKotlin）：

| 算法 | 端侧位置 | jvmcheck | 真机待验 |
|---|---|---|---|
| glare（P0，纯 CV） | `ScanEnhancer.suppressGlareCore`，在除法去阴影**之前**调用；416 工作分辨率检测→增益上采样回原图，保色 | 3 用例：正常页不误伤 / 合成高光暗像素 0→1597 / 真实样本 frac=0.144 | 检测阈值在真实反光照片上的迁移性 |
| dewarp（P1，几何+OCR 闭环） | `DocumentGeometry.dewarpParabolaField/unwarpByField`（纯几何）+ `ScanPipeline.dewarpByOcrFeedback`（1200 工作图 × 5 次 OCR 选幅度，按字数打分）；管线步骤 1.8 默认自动 | 3 用例：抛物线场形状 / 弧线拉平锐度 3.2e7→5.5e8 / amp0 恒等 | OCR 时延（每页 +5 次识别）；1200 图字数可能饱和导致恒选 amp0 |

- **降级策略**：两者任一失败都 runCatching → 恒等返回 + warnings，绝不中断扫描。
  `Options.dewarp` 可关闭以省时延。
- **OCR 口径差异**：benchmark 用 rapidocr 的 Σ(置信度×字数)；端侧 ML Kit 无逐行
  置信度，退化为归一化字数。离线验证（字数口径 vs 置信度口径）在关键弯曲页
  （CER 0.84/0.70/0.63）均选中非零幅度并大幅降 CER；无弯曲页选 amp=0 不误伤。
- **尺度对齐**：benchmark 全部阈值在 416px 标定；glare 降采样到 416 工作图算增益，
  dewarp 幅度按 (工作图宽/416) 缩放，保证与 benchmark 同口径。

## 已知缺口（仍需真机/真人标注）

1. 真值 GT 是**合成渲染**（自有程序，无版权素材），与真实手机照片存在域差距；
   理想情况仍需补真人标注的真实照片 GT（尤其反光/曲面）。
2. 方向正确率（0/90/180）：GT 集当前仅 ±30° 倾斜，无横躺/倒立真值标签。
3. **真机验收**：glare 阈值迁移性、dewarp 的 +5 次 OCR 时延与字数饱和风险，
   均须真机 onStage 打点确认；模拟器无法验 ML Kit/TFLite 推理。
4. 端到端耗时：需真机 onStage 打点。

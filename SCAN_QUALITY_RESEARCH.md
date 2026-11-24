# 文档扫描输出效果优化：公开成果梳理、算法对比与可落地方案

> 面向「轻松扫描 QingSongScan / DocScanPro」发布版（合规版，v1.5.48-83 基线）
> 调研日期：2026-11-23。结论先行：**优先补「稳定性与一致性」的工程能力，几何展平不重开已否决方向。**

---

## 0. 结论摘要（先看这个）

1. WPS 公开资料只到"**透视剪裁 + 本地 TFLite + 云端 AI 的 AI 文本纠偏**"这一层，**没有公开算法细节或代码**。可借鉴的是它的**产品化思路**——取景框不等于成片框、检测低频+跟踪高频、拍后全分辨率精修、候选滞回与内容安全门。这些恰好是本 App 目前缺失、且**不碰核心几何算法**就能补的部分。
2. 学术/开源界近两年的主流是**深度几何模型**（DocTr/DocGeoNet/D2Dewarp），但模型大、需 GPU、许可与端侧 TFLite 崩溃问题，对本项目**不可落地**。真正可移植的是三类：
   - **低维参数整体优化**（cubic sheet / 控制点 + TPS / 文本行+线段联合优化）；
   - **鲁棒拟合**（Theil-Sen + MAD，本 App 已内置于裁边和量尺）；
   - **照度补偿 + 自适应二值化**（多项式背景拟合 / Sauvola 变体）。
3. 本 App 当前瓶颈**不是边缘检测或透视**，而是：下半页曲率（rms_robust lin 5.22 vs WPS 1.25，4.18×）、字顶断裂/碎片、右侧装订暗楔（已部分修复）。曲率方向**二次场跨样本误伤已按铁律否决**，不应重开。
4. 因此优化优先级应当是：
   - **P0 稳定性/一致性**（低风险、高确定收益，直接对标 WPS 的产品化做法）；
   - **P1 阴影噪声与文字清晰度**（有明确的离线/真机可验证指标）；
   - **P2 曲率自然度**（只在有跨样本可靠机制时小步试探，默认不动）。

---

## 1. WPS 公开成果梳理（含可信度标注）

### 1.1 官方公开口径（可信：功能层，算法层未公开）

| 能力 | WPS 公开说法 | 来源 | 算法层可得信息 |
|---|---|---|---|
| 透视剪裁 | 把歪视角拍的 PPT/纸面矫正为正视图，自动裁剪去背景，输出 PPT/表格/PDF/图片 | [WPS 安卓功能介绍](https://android.wps.cn/long-term/func-guide/scan-push.html)、[WPS 官方文章](https://www.wps.cn/learning/room/d/439) | 四边形透视变换（业界标准），**曲面原件会失效**——官方自己承认 |
| AI 文本纠偏 | 针对书本/装订合同等曲面，"基于本地 TensorFlow Lite 结合云端 AI"，称为 WPS 专利产品；消除页面弯曲、拉直文字、提升 OCR | 同上 + [ITBear 2019 报道](https://m.itbear.com.cn/html/2019-06/348349.html) | 只公开了**端云混合部署架构**，未公开网络结构、输入输出、训练数据 |
| PDF 歪斜纠正 | 基于 CV 透视校正与边缘检测，计算文本行水平基准线与纵向结构特征，**亚像素级纠偏**；90/180° 标准旋转；支持批量模板 | [WPS 365 技术介绍](https://365.wps.cn/content/722186fabbb3435f858d3587e8e658e2.html) | 文本行基准线 + 纵向结构特征；营销文案成分较重，指标不可直接采信 |
| 页面边裁/留白裁剪 | 逐像素边缘检测识别内容物理边界；中层 ML 做版式语义理解（红头、骑缝章、图框）；"智能推荐 + 人工确认"；分块加载/流式处理应对 600DPI | [WPS 365 边裁](https://365.wps.cn/content/9f8270af840b49f283bf3c9a5b95c112.html)、[留白裁剪](https://365.wps.cn/content/d00f81c14a0d4486a6b07b7ff2676042.html) | 三层结构（像素边缘 → 语义 → 人工确认）、大图分块，思路可直接借鉴 |

**关键判断**：WPS 的护城河是**端云混合的曲面展平模型 + 产品化稳定性**，不是某个公开的单点算法。公开资料没有给出可复现的几何公式，任何"复刻 WPS 算法"的说法都是臆测。

### 1.2 第三方逆向观察（可信：行为层推断）

GitHub 项目 [DavidTeam2008/scantool](https://github.com/DavidTeam2008/scantool) 的 [docs/22](https://github.com/DavidTeam2008/scantool/blob/main/docs/22-capture-envelope-tracking.md) 对 WPS 取景做了逐帧视频分析，推断：

- **取景框 ≠ 最终裁切框**：WPS 预览蓝框包围整摊/书外轮廓，输出却是干净单页 → 实时框是"拍摄包络"，成片质量靠**拍后**高分辨率拆页、边界精修、透视矫正。
- **检测 + 跟踪 + 拍后精修**：低频检测给绝对位置，高频跟踪（帧间运动/光流/单应传播）维持连续，显示层做低通/滞回，静帧上再精修。
- **状态机**：searching → acquiring → locked（稳定 250–400ms）；短时丢失保留 0.3–0.5s，不清框；候选切换需连续多帧确认。
- **内容安全门**：逐边包含门（取代只看面积），防止精修框把屏幕外内容扩回成片；禁止静默 `.fullImage` 回退。
- **WYSIWYG**：预览 FOV 必须等于检测/快门/成片域，否则框在屏幕外、成片多出内容。

> 这是第三方根据视频行为的推断，不是 WPS 官方文档。但作为工程方案参考很有价值，且**与本 App 现有痛点高度吻合**。

---

## 2. 网络算法范例对比

### 2.1 边界识别 / 四边形检测

| 方案 | 核心思路 | 优点 | 缺点/本项目适配性 |
|---|---|---|---|
| OpenCV 经典流水线（[OpenCV.js 官方博客](https://opencv.org/blog/smart-document-scanning-with-live-ocr-using-opencv-js/)、[示例](https://agentbus.sh/posts/how-to-build-document-scanner-with-opencv-and-perspective-transform)） | 灰度→GaussianBlur5→Canny(75,200)→findContours→`approxPolyDP(0.02·peri)` 取最大四边形→`getPerspectiveTransform` | 零依赖、快、实现简单 | 低对比/阴影/复杂背景易失败；**本 App 已有三级实现**（ML→文字种子→Canny 兜底），重复造轮子无意义 |
| 模糊集 + 形态学 SBTP（[Pattern Recognition 2005](https://www.sciencedirect.com/science/article/pii/S0262885605000119)） | 用字符笔画边界与端点提线索，不依赖高对比文档边界或段落格式 | 无边界也能纠偏，单行/单词也可处理 | 对文字密度/字体敏感；本 App 的文字种子检测器已是同类思路（笔画场→纸面生长），**可借鉴其"多模糊集鲁棒评分"而非整个替换** |
| Bezier 曲线回归 + TPS（[南京大学学报 2023](https://jns.nju.edu.cn/EN/Y2023/V59/I4/660)） | 检测网络回归 Bezier 控制点，边缘点算矩形模板，TPS 重映射 | 边缘拟合平滑，OCR 提升明显 | 需训练检测网络；TPS 计算量中等；本 App 合规版无 DNN 检测，**暂不落地** |
| YOLOv8 mask + 三次多项式网格（[DRCCBI, arXiv 2501.03145](https://arxiv.org/html/2501.03145v3), MIT） | DL 只做边界分割，CV 用三次多项式插值上下边构造 2D 网格 + 双三次 remap；392 张标注数据开源 | 边界精度高、OCR CER 0.0235、资源需求远低于端到端 DL；**代码开源** | 需引入 YOLOv8 模型（体积/许可/端侧推理）；本 App 模拟器 TFLite 崩溃、合规版不含 GPL 模型 → **只能借鉴其"低维多参数整体拟合 + 单次 remap"思想，不能照搬模型** |

### 2.2 展平 / 透视矫正

| 方案 | 自由度 / 方法 | 适用性 |
|---|---|---|
| [mzucker/page-dewarp](https://github.com/lmmx/page-dewarp)（cubic sheet） | 2 自由度三次样条 + 7~9 个 span，Powell 优化 | 项目历史已评估：**低维整体优化思路可取**，但直接套用需重建域匹配，风险高 |
| [Kil 2017 GCS](https://arxiv.org/abs/1704.06283)（PINTO0309/doc-dewarping 实现） | 文本行 + 线段联合优化低维柱面模型，纯 NumPy+OpenCV | 与本项目"角度表 + 行基线场"思路接近；可作为**跨样本闸门设计**参考 |
| DocTr / DocGeoNet / RectiNet / D2Dewarp（CVPR 2026 [笔记](https://github.com/zhaoyang97/Paper-Notes-en/blob/main/docs/CVPR2026/self_supervised/d2dewarp_dual_dimensions_geometric_representation_learning_based_document_image_.md)） | 3D/UV 场地形回归、双维度线监督 | 精度 SOTA 但需 15+GB GPU 训练/推理、端侧不可行；D2Dewarp 自述参数+FLOPs +40%，移动端受限 |
| 二次曲率场（本 App 历史原型） | `mapY = y − g·sag(y)·(1−u²)` | **已否决**：单页有效、跨样本误伤表格页/弱弧度页；不要重开 |

### 2.3 阴影 / 二值化

| 方案 | 公式要点 | 对本项目价值 |
|---|---|---|
| Niblack | `T=m+k·σ` | k 小笔画糊、k 大笔画断；不抗大光照变化，**不采用** |
| Sauvola | `T=m·[1+k(σ/R−1)]` | 本 App 现用（迟滞 strong/weak）；成熟、可调 |
| Wolf / Bradley / Nick（[对比综述](https://ijettjournal.org/assets/year/2016/volume-35/number-9/IJETT-V35P285.pdf)） | 归一化局部对比 / 积分图 / 改良 Niblack | 可作为离线 A/B 候选；**积分图 Bradley 适合加速大窗口** |
| 多项式照度曲面拟合 + 补偿（[Lu et al., SPIE](http://kaitman.free.fr/These/new/spie/meanshift/LuTan.pdf)） | 用整页空白区拟合光滑多项式背景，两轮平滑估计阴影，补偿后全局阈值 | **最可落地**：与本项目 `estimateBackground + divide + flattenResidual` 同思路，可改进"右侧装订暗楔"；无需新依赖 |

---

## 3. 当前 App 实现与典型问题（内部对齐）

**主管线**（`ScanPipeline.kt:123-421`，发布版合规路径）：

```
quad 检测（ML 缺席→文字种子 TextSeedDetector→Canny 三级兜底）
→ warpToRect 透视矫正（getPerspectiveTransform + cubic）
→ 倾斜端正（≥0.3°）→ 90° 转正（OCR 评分）
→ 裁暗边（trimDarkEdges / trimSlantedRightEdge）
→ 曲面展平 dewarpByLines（行基线场 + 扭转剪切场 + 角度表场 + 全页线性梯度场）
→ Lanczos 放大 → ScanEnhancer（照度归一化 + 迟滞 Sauvola + 2 轮闭包 + CC + 摩尔纹）
→ 二次端正 / OCR 180° 消歧 → USM / Lanczos4 输出
```

**已确认的典型问题与瓶颈**：

1. **曲率是真因**：目标行 `lin 5.22 / quad 3.43 / sag −11.3`，WPS `lin 1.25`（4.18×）；全页中位 lin 5.32 vs WPS 1.20。角度已拉平（+0.87°），差距在下半页弧度。
2. **字顶断裂/碎片**：旧 rms 14.4 中约 8 来自标点/碎片被当字顶；矩形 4×4 桥接能把 rms 降到 10.4，但密集小字 CC 腰斩（1448→741），**已否决**；现为椭圆 3×3。
3. **右侧装订暗楔**：闭包传播所致，64→2 轮已修（v1.5.47），肉眼 A/B 通过；但根因（弱阈值纸灰传播）仍在。
4. **几何反复试探已否决**：第四程固定网格更差、全页场增益放大肉眼差异极小、二次场跨样本误伤——按用户铁律均不打包。
5. **工程能力缺口**（本次可补）：单帧 quad 检测，无取景跟踪/滞回；无"检测域=成片域"的显式一致性门；无多页/多场景回归套件；无拍后全分辨率二次精修门禁。

---

## 4. 可落地优化方案（按优先级）

> 铁律前置：**先离线量化验证再写 Kotlin；核心算法改动打包前跑 jvmcheck；肉眼 A/B 优先于指标；历史产物不覆盖；只做发布版。**

### P0-1｜边界识别与裁剪稳定性：候选滞回 + 逐边包含门 + 拍后精修门禁

- **做什么**（借鉴 WPS 第三方逆向 + scantool 的 `CropConsistencyGate`）：
  1. quad 候选引入**滞回**：新候选连续 3 帧优于当前且 IoU/面积/中心连续，才允许切换；短时丢失保留上一有效框 0.3–0.5s。
  2. `warpToRect` 前加**逐边包含门**（容差 ~1%）：精修/检测框不得把取景框外内容纳入，取代只看面积。
  3. 立**内容安全门**：框边贴到标题/页码/表格/插图区域时拒裁并回退到保守框，而不是直接按检测框切。
  4. 相册批量路径统一用同一套 quad 质量评分，避免单拍与批量结果不一致。
- **预期效果**：框抖动与误裁显著下降；不会改变已验证的图像处理结果（lin 不变）。
- **验证指标**：候选身份切换 ≤1 次/5s；连续无框 ≤150ms；内容丢失 = 0（标题/页码/表格/插图）；背景残留 <5% 页边；`rms_robust lin/base ∈ [0.5,1.2]` 保持。
- **风险**：低。纯决策层，不动像素算法。

### P0-2｜输出一致性：多页多场景回归套件 + 发布门禁扩展

- **做什么**：把现有 `preflight_accept.py`（单 p2 样张）扩展为**多场景样本集**：清晰 A4、彩色书页、黑白书页、装订合同、表格页、曲面页各 ≥3 张。每页跑 `rms_robust`，记录 lin/ang/quad/sag/inlier；发布门禁从"单点比值"改为"每页均在阈值内 + 页间极差不超标"。
- **预期效果**：防止"修好一页、伤了另一页"；把已否决的跨样本误伤变成**自动拦截**而非事后发现。
- **验证指标**：每页 `lin/base ∈ [0.5,1.2]`；全页中位 lin ≤ 1.2×基线；页间 lin 极差 ≤ 2×；inlier ≥6；门禁退出码行为不变（FAIL 阻断）。
- **风险**：低。只加测试与门禁，不改 app。

### P1-1｜阴影与噪声：照度曲面拟合前置 + 装订暗楔局部保护

- **做什么**（借鉴 Lu et al. 多项式照度补偿）：
  1. 在 `estimateBackground` 前增加**整页多项式照度曲面估计**（利用页边空白区，两轮平滑），先做除法补偿，再做现有迟滞 Sauvola。
  2. 针对右侧装订暗楔：在闭包上下轮数固定 2 的前提下，对"低对比纸灰 + 靠边带状区"使用局部强阈值保护，避免把纸灰传播成墨。
  3. 保留现有 `SHARP_STD_MIN` 清晰页快速通道，避免在干净页上过度处理。
- **预期效果**：装订侧墨占比下降、字顶断裂减少；不引入新的几何变形。
- **验证指标**：右侧带墨占比（基线 11.33%）；目标行 rms_robust lin；CC 数 1448/766 ±20%；肉眼 A/B 字形无糊化/粘连。
- **风险**：中。必须先离线复现，再 jvmcheck，再模拟器肉眼 A/B。

### P1-2｜文字清晰度：条件式桥接 + 自适应 USM

- **做什么**：
  1. 桥接核**条件化**：仅在"稀疏小字区"（连通域平均面积低、字高小、密度低）使用更大的桥接结构；密集正文区保持椭圆 3×3。目标是把矩形 4×4 的 rms 收益用在真正碎片化的区域，而不让密集小字 CC 腰斩。
  2. USM 参数按清晰页判定自适应：清晰页降低 amount，模糊页维持 0.5/0.45；避免锐化边带与二值化互相放大。
- **预期效果**：碎片字顶减少，同时 CC 不跌出基线。
- **验证指标**：完整汉字占比、CC 数（1448/766 ±20%）、rms_robust lin、肉眼 A/B 字顶/笔画。
- **风险**：中。历史教训是"rms 变好但字形变糊"，必须肉眼优先。

### P2｜透视矫正自然度：低维整体优化的**受控**试探（默认不动）

- **做什么**：不重开已否决的全局二次场；只评估"**文本行 + 线段联合低维优化**"（Kil 2017 类）或"cubic sheet 低自由度整体拟合"，且必须满足：
  - 场自变量域与采样域一致（归一化 [0,1]）——对应历史坑"场拟合域=采样域"；
  - 单次 remap，避免二次插值；
  - 跨样本闸门：清晰页/表格页/弱弧度页零误伤才可进入真机。
- **预期效果**：若成功，下半页 sag 从 −11.3 降向 WPS 的 <1，rms gap 从 4.18× 缩小。
- **验证指标**：`rms_robust` 的 lin/quad/sag（目标行 + 全页 19 带）；跨样本零误伤；真机 A/B 肉眼确认。
- **风险**：**高**。历史上多次"量化有效、肉眼无效/更差"且跨样本误伤。**默认不落地**，只有前 P0/P1 全部完成且用户明确授权才小步试探。

### 明确不落地

- 端到端 DL dewarping（DocTr/DocGeoNet/D2Dewarp/DocMatcher）：需 GPU、模型许可/体积、端侧 TFLite 崩溃，且本项目合规版不含 GPL 模型。
- 直接照搬 DRCCBI 的 YOLOv8 检测：模型与许可证不符合合规版约束；**只借鉴其低维网格整体拟合思想**。
- 全局二次曲率场、第四程固定网格、矩形 4×4 全局桥接：历史已否决，勿重开。

---

## 5. 优化优先级总表

| 优先级 | 方向 | 覆盖用户关注点 | 预期收益 | 验证指标 | 风险 |
|---|---|---|---|---|---|
| P0-1 | 候选滞回 / 逐边包含门 / 拍后精修门 | 边界识别准确率、裁剪稳定性 | 高（抖动/误裁↓） | 切换≤1/5s、丢失=0、残留<5% | 低 |
| P0-2 | 多场景回归 + 门禁扩展 | 输出一致性 | 高（防跨页误伤） | 每页 lin/base∈[0.5,1.2]、极差≤2× | 低 |
| P1-1 | 照度曲面补偿 + 装订暗楔保护 | 阴影与噪声处理 | 中-高 | 墨占比、CC、rms、肉眼 | 中 |
| P1-2 | 条件式桥接 + 自适应 USM | 文字清晰度 | 中 | CC±20%、完整汉字占比、肉眼 | 中 |
| P2 | 低维整体几何优化 | 透视矫正自然度 | 潜在高但不确定 | lin/quad/sag、跨样本零误伤 | 高，默认不动 |

---

## 6. 参考来源（可点击）

**WPS 官方 / 报道**
- https://android.wps.cn/long-term/func-guide/scan-push.html
- https://www.wps.cn/learning/room/d/439
- https://m.itbear.com.cn/html/2019-06/348349.html
- https://365.wps.cn/content/722186fabbb3435f858d3587e8e658e2.html
- https://365.wps.cn/content/9f8270af840b49f283bf3c9a5b95c112.html

**第三方 WPS 行为逆向**
- https://github.com/DavidTeam2008/scantool/blob/main/docs/22-capture-envelope-tracking.md

**开源 / 论文**
- https://arxiv.org/html/2501.03145v3 （DRCCBI，MIT，2025）
- https://github.com/afanasyspb/DRCCBI.github.io
- https://github.com/lmmx/page-dewarp （cubic sheet）
- https://www.sciencedirect.com/science/article/pii/S0262885605000119 （SBTP）
- https://jns.nju.edu.cn/EN/Y2023/V59/I4/660 （Bezier + TPS）
- https://arxiv.org/pdf/1201.5227v1 （局部自适应阈值综述）
- http://kaitman.free.fr/These/new/spie/meanshift/LuTan.pdf （多项式照度补偿）
- https://opencv.org/blog/smart-document-scanning-with-live-ocr-using-opencv-js/ （经典流水线）
- https://github.com/zhaoyang97/Paper-Notes-en/blob/main/docs/CVPR2026/self_supervised/d2dewarp_dual_dimensions_geometric_representation_learning_based_document_image_.md （D2Dewarp / DL SOTA 对比）

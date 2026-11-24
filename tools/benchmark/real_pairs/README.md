# 真实拍摄原图 + WPS 成品配对集（v1）

整理日期：2026-11-24。由 `tools/benchmark/build_real_pairs.py` 从散落在
`real_20261120*` / `real_20261121*` 实验目录的 `orig.jpg` + `wps.jpg`
复制整理（原始文件原地保留、未改动）。

## 这批数据是什么

9 组「真实手机拍摄的文档原图 + 同一页在 WPS 里扫描处理得到的成品」配对。
原图均 1600 宽（同一设备/分辨率），内容各不相同（正文、表格 keystone、
复杂版面、清晰细宋体等），经 MD5 校验全部唯一，无重复页。

每组：
- `pairNN_orig.jpg` —— 原始拍摄照片
- `pairNN_wps.jpg`  —— WPS「拍照扫描」处理成品
- `manifest.json`   —— 逐组配对置信度(ORB inliers)、尺寸、哈希、WPS 成品 rapidocr 文本

配对置信度：`strong`(inliers≥22，5 组) 适合特征/像素级对齐；
`weak`(8~21，4 组) 只适合整体观感对比，不要做逐像素配准。

## ★ 真值适用边界（务必先读，否则会重蹈口径污染覆辙）

项目历史已两次证伪「WPS 输出 = 真值」，原因必须牢记：

1. **不能当几何展平真值**。2026-11-22 用 `calib_rig.py` 逐点核验发现：
   WPS 展平后的「更平」约**一半来自整页重新投影**（连带缩放/裁切/书脊带消失），
   不是单纯的曲率修正。用 WPS 成品反推「理想展平场」会把裁边效果误算成几何改善。
   几何展平路线（P2 二次场 + 第5版角度表网络）已独立验证到尽头，勿再用本数据集重启。

2. **不能当独立 OCR 文本真值**。`wps_text_ref` 是 rapidocr 从 WPS 成品读出的文本，
   是「机器可读结果」不是人工转录。它能用来测「处理后文本是否更可读」（相对比较），
   不能当作绝对 CER 的分母真值。目录里的 `*_detect.txt` 是 app 自己跑的 OCR，同为自证。

3. **能当什么（这才是本数据集的价值）**：
   - 二值化 / 去阴影 / 笔画清晰度的**视觉参考目标**——WPS 在这些维度确实做得好且可对齐；
   - 端到端增强效果的**相对对比基准**——同一原图，app 输出 vs WPS 成品，看哪个更接近「干净可读」；
   - 数据驱动优化（若将来重启）的**真实域输入**——比合成渲染图更接近真实拍摄纹理。

## 用这批数据做评测的正确口径

- 涉及增强/清晰度/二值化：**最终输出是二值图**，必须在二值图上量（不是灰度 MAE/对比度）。
  2026-11-24 去反光优化就是栽在这里：灰度 MAE −20% 看着很好，二值 OCR CER 反而 0.204→0.214 更差。
- 涉及几何：**不要**从 WPS 反推真值；历史可信口径只有单字连通域斜率 `glyphSlopesK`，
  且疑难页（表格/keystone 下半页）无可信信号。

## 将来真机补采规范（凑够数据驱动训练所需规模）

当前 9 组远不够训练（历史自研 1600 对起步）。补采时请按此规范，避免采到不能用数据：

1. **同时保存两份**：原始拍摄照片（关掉手机自带美化/AI 增强） + 同一页在 WPS 里
   「拍照扫描→文档模式」导出的成品。两者必须是同一页、同一次拍摄。
2. **场景均衡**：书脊弯折页、纯正文、表格、清晰印刷页、反光页各占一定比例，
   不要全是清晰页（否则又压向零场塌缩）。
3. **记录元数据**：拍摄设备、光照、是否有反光/弯折、页面类型，写进 manifest。
4. **配人工文本转录**（关键）：每组请人工录入正文文字到 `gt_text_manual`，
   这是唯一能当绝对 CER 分母的真值，rapidocr 提取的不能替代。
5. **验收**：用 `build_real_pairs.py` 的 ORB 置信度检查配对，weak/unmatched 的重拍或丢弃。

## 补采工作流（SOP）

拍照和人工转录是这个数据集唯一无法自动化的两步，必须人工完成。工具链保证其余环节
规范、可校验、防污染。目录结构：

```
real_pairs/
  incoming/<批次名>/{orig.jpg, wps.jpg, meta.json}   # 新拍照片放这里（每批一个子目录）
  images/pairNN_orig.jpg, pairNN_wps.jpg              # 入库后的正式图（脚本管理，勿手改）
  transcripts/pairNN.draft.txt                        # rapidocr 草稿（非真值）
  transcripts/pairNN.txt                              # 人工核对后的转录（你修改/提供）
  manifest.json                                       # 元数据 + gt_text_manual 真值
  health_report.json                                  # 健康度报告
```

**第 1 步：拍摄并放置**（人工）。每批一个子目录，关掉手机美化/AI 增强，保存同一页的
`orig.jpg`（原始照片）与 `wps.jpg`（WPS 拍照扫描成品），并写 `meta.json`：

```json
{"scene":"glare", "device":"iPhone15", "light":"室内顶光", "note":"书脊左弯且右侧反光"}
```

`scene` 必填，取值：`bent`(书脊弯折) / `text`(纯正文) / `table`(表格) / `glare`(反光) /
`complex`(复杂版面) / `chart`(图表) / `clean`(清晰印刷)。**先跑健康度报告看缺哪类场景再拍**，
不要全拍清晰页（会压向零场塌缩）。

**第 2 步：入库**（先预演再正式）：

```bash
cd tools/benchmark/real_pairs
python ingest_pairs.py --dry-run     # 检查配对/去重，不写入
python ingest_pairs.py               # 正式入库：分配 pairNN、复制图、生成草稿、追加 manifest
```

自动拦截：ORB inliers<8 的**不匹配**配对（确认是同一页后用 `--force` 纳入）、
与已有页 sha256 重复的页。弱配对(inliers 8~21)会警告，只可整体观感对比、不可逐像素对齐。

**第 3 步：人工转录**（关键，唯一绝对 CER 真值）：

```bash
python transcribe.py list            # 看哪些组待转录
python transcribe.py show pair10     # 显示成品图路径 + rapidocr 草稿，照图核对
```

把 `transcripts/pairNN.draft.txt` 复制为 `transcripts/pairNN.txt`，**边看 WPS 成品大图边逐字核对
修改**（草稿只是起点，rapidocr 会漏字/错字），然后提交：

```bash
python transcribe.py commit pair10 --file transcripts/pair10.txt --who 你的名字
python transcribe.py verify          # 批量一致性校验
```

校验会拦截：字数<20、与草稿一字不差（疑似直接复制）、字数骤变（疑似漏录/粘错）。
确认人工无误后可加 `--force` 提交。**任何情况下脚本都不会用 rapidocr 结果自动填
`gt_text_manual`**——编造的真值比空缺危害更大。

**第 4 步：健康度复核**：

```bash
python health_check.py
```

输出场景分布、配对质量、人工转录覆盖率、CER 分母可用组数、重复页与补采建议。

## 脚本清单

- `tools/benchmark/build_real_pairs.py` —— 初始数据集生成器（从历史实验目录整理，幂等）
- `tools/benchmark/real_pairs/pairlib.py` —— 共享工具（哈希/ORB配对/OCR/场景口径）
- `tools/benchmark/real_pairs/ingest_pairs.py` —— 新配对入库（配对校验+去重+均衡元数据）
- `tools/benchmark/real_pairs/transcribe.py` —— 人工转录录入与一致性校验
- `tools/benchmark/real_pairs/health_check.py` —— 数据集健康度与补采建议
- `tools/benchmark/real_pairs/manifest.json` —— 逐组元数据与真值边界（`gt_text_manual` 为唯一人工真值）

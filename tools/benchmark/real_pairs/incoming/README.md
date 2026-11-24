# 新配对放置区

每拍一组，在这里建一个子目录（名字随意，如 `batch01_p01`），放三个文件：

```
incoming/batch01_p01/
  orig.jpg      原始拍摄照片（关闭手机美化/AI增强）
  wps.jpg       同一页在 WPS「拍照扫描→文档模式」导出的成品
  meta.json     元数据，见下
```

`meta.json` 示例（scene 必填）：

```json
{"scene":"bent", "device":"iPhone15", "light":"室内顶光", "note":"书脊左侧明显弯折"}
```

scene 可选值：bent(书脊弯折) / text(纯正文) / table(表格) / glare(反光) /
complex(复杂版面) / chart(图表) / clean(清晰印刷)。

放好后回到上级目录执行：

```bash
python ingest_pairs.py --dry-run     # 先预演
python ingest_pairs.py               # 正式入库
```

## 本轮专项：补真实反光页（定「跳过 glare」判据用）

目标：凑齐 ≥3 组**真实实拍反光页**（已有 pair13 一组，还差 2~3 组），用来验证
「清晰浅灰页跳过 glare 抑制」这个判据不会误伤真反光页。

**必须满足的拍摄条件**（缺一不可，否则定不了判据）：

1. **高光要压在文字上**，不是只有空白纸面发亮。反光必须实际冲淡/洗白一部分字——
   这是「真反光（glare 有益）」和「pair12 那种清晰浅灰页（glare 有害）」的本质区别。
2. **同一页配 WPS 成品**：orig=反光实拍，wps=同页在 WPS「文档模式」去反光后的成品，
   作为人工转录真值的清晰来源（真值照 wps 抄，不照 orig）。
3. 至少覆盖 2 种反光强度（轻度局部高光 / 大面积强反光），角度 varied。
4. 关掉手机 AI 增强、HDR、美颜，保留原始反光。
5. 页面文字量 ≥200 字（够算 CER）。

目录命名用 `batch_glare2_01`、`batch_glare2_02`…（`scene` 填 `glare`），
meta.json 的 `note` 里注明「高光是否压字、反光强度、是否透光」。
放好后回上级目录跑 `ingest_pairs.py --dry-run` → `ingest_pairs.py` → `transcribe.py` 人工转录。

---

**拍摄前先看** `python health_check.py`。不要全拍清晰页——会导致训练压向零场塌缩。

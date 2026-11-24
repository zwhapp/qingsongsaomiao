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

**拍摄前先看** `python health_check.py`，优先补缺口场景（当前缺：反光页）。
不要全拍清晰页——会导致训练压向零场塌缩。

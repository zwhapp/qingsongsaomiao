package com.openscan.docscan.core

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min

/**
 * 文本种子 + 纸面亮度区域生长的文档区域检测（纯 OpenCV，无模型文件、无许可负担）。
 *
 * 两阶段：
 *   1) **文本种子** —— blackhat 提取比局部背景暗的细结构（=文字笔画）→
 *      高斯模糊得到"文字密度场" → 再阈值 + 形态学整形 → 连通域过滤，
 *      得到"文字聚集在哪"的掩码；
 *   2) **纸面生长** —— 在 15% 分辨率上做局部最大值（dilate）近似纸面光照场，
 *      取"亮度 ≥ 92% 局部纸面"的像素做连通域，选与文本种子重叠最大的那块，
 *      即为整张纸的轮廓 → 四边形拟合。
 *
 * 定位：检测链的**第二级**（第一级是 ML 分割，第三级是传统边缘检测）。
 *   · 自用版内置了 ML 模型，本检测器是 ML 未检出时的主力备份；
 *   · 合规版（v1.4.0，不打包模型）里它是第一级。
 * 为什么需要它：传统边缘检测依赖"文档边界是清晰直线"这一假设，对书页、
 * 花纹背景实测 2/5 直接失败。本检测器对单页场景实测与 ML 基准平均 IoU **0.786**、
 * 5/5 从不失败，耗时 ~30ms（grabCut 同等精度要 2.8s，快 75 倍）。
 *
 * 已知局限：摊开的书会把左右两页一并圈入（ML 模型按"单页文档"学习只圈一页），
 * 这正是 ML 优先的原因之一。用户可在裁剪界面拖角点修正，不影响可用性。
 * 另一局限：纯图片/无文字页面没有文本种子 → 返回 null → 回退传统边缘检测。
 *
 * 离线验证与参数依据：tools/train/compare3way.py（GPL / 重训 / 文本种子 三方对比，
 * 同时验证了"ML 优先"的排序）与 tools/alt_compare.py（grow_quad，ratio=0.92、
 * est=0.15，ratio 参数网格扫描 0.80~0.96 中 0.92 在精度与边界贴合上最优）。
 *
 * 线程安全：所有 Mat 均为方法局部变量，无可共享状态。
 */
class TextSeedDetector {

    var lastError: String? = null
        private set

    /**
     * 检测文档区域，返回四边形（原图坐标系）。
     *
     * @return 检测失败（画面中没有文字 / 没有可信纸面亮区）时返回 null，
     *         调用方应继续尝试下一级检测路径。
     */
    fun detectQuad(src: Bitmap): DocumentGeometry.Quad? {
        lastError = null
        // 参数都是按 ~1000px 页面调的，超长边先缩
        val scaled = maxOf(src.width, src.height) > WORK_MAX_EDGE
        val k = if (scaled) WORK_MAX_EDGE.toFloat() / maxOf(src.width, src.height) else 1f
        val work = if (scaled) {
            Bitmap.createScaledBitmap(
                src,
                max((src.width * k).toInt(), 1),
                max((src.height * k).toInt(), 1),
                true
            )
        } else src
        val scaleX = src.width.toDouble() / work.width
        val scaleY = src.height.toDouble() / work.height

        val gray = Mat()
        val bh = Mat()
        val strokes = Mat()
        val density = Mat()
        val blocks = Mat()
        val textMask = Mat(work.height, work.width, CvType.CV_8U)
        textMask.setTo(Scalar(0.0))
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        var kernel: org.opencv.core.Mat? = null
        try {
            val rgba = Mat()
            Utils.bitmapToMat(work, rgba)
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
            rgba.release()

            // ---------- 阶段 1：文本种子 ----------
            // blackhat：提取"比局部背景暗的小结构"，即文字笔画。
            // 15×15 核 ≈ 笔画尺度的两倍，只保留细暗结构、忽略大片阴影。
            kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(15.0, 15.0))
            Imgproc.morphologyEx(gray, bh, Imgproc.MORPH_BLACKHAT, kernel)
            kernel.release()
            Imgproc.threshold(bh, strokes, STROKE_THR, 255.0, Imgproc.THRESH_BINARY)

            // 文字密度场：笔画模糊成块，再阈值得到"文字聚集区"
            Imgproc.GaussianBlur(strokes, density, Size(61.0, 61.0), 0.0)
            Imgproc.threshold(density, blocks, DENSITY_THR, 255.0, Imgproc.THRESH_BINARY)
            kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(31.0, 31.0))
            Imgproc.morphologyEx(blocks, blocks, Imgproc.MORPH_CLOSE, kernel)
            Imgproc.morphologyEx(blocks, blocks, Imgproc.MORPH_OPEN, kernel)
            kernel.release()

            val w = work.width
            val h = work.height
            val imageArea = w.toDouble() * h

            val nBlocks = Imgproc.connectedComponentsWithStats(blocks, labels, stats, centroids, 8)
            val statBuf = IntArray(5)
            val blockLabels = ArrayList<Int>()
            for (i in 1 until nBlocks) {
                stats.get(i, 0, statBuf)
                if (statBuf[4] >= imageArea * MIN_BLOCK_AREA &&
                    statBuf[2] >= 10 && statBuf[3] >= 6
                ) blockLabels.add(i)
            }
            if (blockLabels.isEmpty()) {
                lastError = "未检测到文字块（纯图片页请手动框选）"
                return null
            }

            // 合成文本掩码：所有合格块按标签逐个 compare 再 or（块数少，开销可忽略）
            val eq = Mat()
            for (lab in blockLabels) {
                Core.compare(labels, Scalar(lab.toDouble()), eq, Core.CMP_EQ)
                Core.bitwise_or(textMask, eq, textMask)
            }
            eq.release()

            // ★ 立刻快照文字块的统计行。`labels`/`stats` 是两个复用的 Mat，
            //   下面纸面亮区的 connectedComponentsWithStats 会把它们整体覆盖成
            //   "纸面连通域"的统计；此前 dominantTextRect 直接读 stats，
            //   拿到的其实是纸面统计 —— 算出的 seed 是 0,0,312x24 这种垃圾，
            //   外扩把四边形推到画幅边缘，warp 等于没做（模拟器实测）。
            val blockRows = ArrayList<IntArray>(blockLabels.size)
            for (lab in blockLabels) {
                val r = IntArray(5)
                stats.get(lab, 0, r)
                blockRows.add(r)
            }

            // ---------- 阶段 2：纸面亮度区域生长 ----------
            // 光照场是低频信号：在 15% 分辨率上取局部最大值（dilate 9×9 ≈ 原图 60px）
            // 再放大回来，等效"每个位置周围最亮处的亮度"，即局部纸面。
            val estW = max((w * BG_EST_SCALE).toInt(), 8)
            val estH = max((h * BG_EST_SCALE).toInt(), 8)
            val small = Mat()
            Imgproc.resize(gray, small, Size(estW.toDouble(), estH.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            val paperSmall = Mat()
            kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(9.0, 9.0))
            Imgproc.dilate(small, paperSmall, kernel)
            kernel.release()
            small.release()
            Imgproc.GaussianBlur(paperSmall, paperSmall, Size(0.0, 0.0), 3.0)
            val paper = Mat()
            Imgproc.resize(paperSmall, paper, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            paperSmall.release()

            // pm = (gray >= paper × 0.92)。阈值取局部纸面的 92%：
            // 过低（0.8）会把纸面阴影边缘外的桌面也吞进来，过高（0.96）会把
            // 纸边卷曲的微暗区切掉。0.92 在参数网格扫描中精度最优。
            val g32 = Mat()
            gray.convertTo(g32, CvType.CV_32F)
            val thr = Mat()
            paper.convertTo(thr, CvType.CV_32F)
            paper.release()
            Core.multiply(thr, Scalar(PAPER_RATIO), thr)
            val paperMask = Mat()
            Core.compare(g32, thr, paperMask, Core.CMP_GE)
            g32.release()
            thr.release()

            val nRegions = Imgproc.connectedComponentsWithStats(paperMask, labels, stats, centroids, 8)
            paperMask.release()

            // 与文本种子重叠最大的亮连通域 = 纸面。
            // 一次遍历统计重叠（O(总像素)），避免逐连通域全图扫描的 O(块数×总像素)。
            val labelsArr = IntArray(w * h)
            labels.get(0, 0, labelsArr)
            val maskArr = ByteArray(w * h)
            textMask.get(0, 0, maskArr)
            val overlap = IntArray(nRegions)
            for (i in labelsArr.indices) {
                if (maskArr[i].toInt() != 0) overlap[labelsArr[i]]++
            }
            var best = -1
            var bestOv = 0
            for (i in 1 until nRegions) {
                stats.get(i, 0, statBuf)
                if (statBuf[4] < imageArea * MIN_REGION_AREA) continue
                if (overlap[i] > bestOv) {
                    bestOv = overlap[i]
                    best = i
                }
            }
            if (best < 0) {
                lastError = "纸面亮区与文字块无重叠"
                return null
            }
            // 纸面连通域的外接框（w 坐标）：右边收口要用它判断「是否已并入相邻页」
            val regionRow = IntArray(5)
            stats.get(best, 0, regionRow)

            val fg = Mat()
            Core.compare(labels, Scalar(best.toDouble()), fg, Core.CMP_EQ)
            kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(11.0, 11.0))
            Imgproc.morphologyEx(fg, fg, Imgproc.MORPH_CLOSE, kernel)
            kernel.release()

            val contours = ArrayList<MatOfPoint>()
            val fgClone = fg.clone()
            try {
                Imgproc.findContours(fgClone, contours, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
            } finally {
                fgClone.release()
            }
            if (contours.isEmpty()) {
                lastError = "纸面区域无轮廓"
                return null
            }
            val bestC = contours.maxByOrNull { Imgproc.contourArea(it) }
            val areaRatio = (bestC?.let { Imgproc.contourArea(it) } ?: 0.0) / imageArea
            if (bestC == null || areaRatio < MIN_QUAD_AREA || areaRatio > MAX_QUAD_AREA) {
                contours.forEach { it.release() }
                lastError = "纸面区域面积占比 %.1f%% 超出可信范围（10%%~97%%）".format(areaRatio * 100)
                return null
            }

            // 轮廓 → 四边形。
            // ★ 先按 eps 由小到大找「正好 4 个顶点」的近似：纸面轮廓常有 6 个
            //   顶点（页角卷曲多出两个），一上来就退回 minAreaRect 会把页面本来
            //   的斜边/梯形关系抹平，矫正后仍歪（模拟器实测：p36 顶点数 6 →
            //   外接矩形 → 输出文本框被横向压扁）。
            val c2f = MatOfPoint2f(*bestC.toArray())
            val approx = MatOfPoint2f()
            try {
                val peri = Imgproc.arcLength(c2f, true)
                var quad: DocumentGeometry.Quad? = null
                var firstN = 0
                var usedEps = 0.0
                for (eps in EPS_CANDIDATES) {
                    Imgproc.approxPolyDP(c2f, approx, eps * peri, true)
                    val p = approx.toArray()
                    firstN = p.size
                    if (p.size == 4) {
                        val q = DocumentGeometry.orderCorners(p)
                        // ★ v1.5.53 病态四边形拦截：弧形纸边（弯页/书册）逼近成 4 点时，
                        //   approxPolyDP 会把弧线中间点当成角点，orderCorners 的 x+y 对角
                        //   法则随之错序（把左下当右下、中上点当左下），warp 后整页拉成
                        //   放射状扇形、OCR 全废（真机 pair22：扇形 0 字，WPS 同页 352 字）。
                        //   判据 min(两条对角线)/max(四条边)：正常四边形对角线必 ≥ 边长，
                        //   12 页实测 ≥0.93；错序时对角线退化成短连线 ≈0.28。阈值 0.6
                        //   留足安全间隔。命中即放弃该 eps，继续放宽；全部命中则走 minAreaRect。
                        if (q != null && isQuadWellFormed(q)) {
                            quad = q
                            usedEps = eps
                            break
                        } else if (q != null) {
                            diag("病态四边形 eps=$eps 已拦截 diagRat=${"%.3f".format(quadDiagRatio(q))}")
                        }
                    }
                }
                if (quad == null && firstN in 5..12) {
                    val rect = Imgproc.minAreaRect(c2f)
                    val box = arrayOfNulls<org.opencv.core.Point>(4)
                    rect.points(box)
                    quad = DocumentGeometry.orderCorners(box.requireNoNulls())
                }
                if (quad == null) {
                    lastError = "纸面轮廓无法拟合四边形（顶点数=%d）".format(firstN)
                    return null
                }
                diag(
                    "work=${w}x$h 首顶点数=$firstN eps=$usedEps quad=${fmtQuad(quad)} " +
                        "area%=${"%.1f".format(quadArea(quad) / imageArea * 100)}"
                )
                // ★ 文本完整性兜底：纸面亮区常被页脚阴影/装订边切掉一块，拟合出的
                //   四边形会比真实纸面小，直接透视裁切就把最后一两行字切掉了
                //   （真机 p36：底边停在 2168，而正文排到 2234）。这里沿四边外法线
                //   把框撑到"覆盖全部主文本块 + 2% 余量"，只外扩不内缩。
                val seed = dominantTextRect(blockRows, imageArea)
                var safeQuad = if (seed != null) {
                    // ★ 必须夹回画面内：外扩后越界会让 isNearlyFullFrame() 判定成
                    //   "全图框"，整条矫正被丢弃（真机/模拟器实测：输出退化成原图）。
                    val raw = expandQuad(quad, seed, 0.02)
                    // ★ 垃圾 seed 拦截（真机 BENT02 弯页）：密排正文被密度场粘成
                    //   一个从顶到底的巨块，dominantTextRect 的 seed 占满整图高，
                    //   把已贴画幅顶的斜顶边往外推越界（tr y=84→-4），clamp 削平
                    //   后 warp 用 BORDER_REPLICATE 把画幅顶端的书封/桌面拉成右上
                    //   黑三角。三条件同时成立才回退 raw quad（12 页正常样本 0 命中）：
                    //     ① seed 贴上边界且占满图高（垃圾巨块）
                    //     ② quad 左上角已贴画幅顶（无空间再上推）
                    //     ③ expand 把顶边推出画幅（上越界 >1% 图高）
                    //   raw quad 不切字（BENT02 OCR 346 vs clamp 351，仅差 5 字），
                    //   右上黑占比 0.263→0.006。
                    val badSeedExpand = seed.y <= h * 0.01 &&
                        seed.height >= h * 0.98 &&
                        quad.tl.y <= h * 0.01 &&
                        raw.tl.y < -h * 0.01
                    val expanded = if (badSeedExpand) quad else clampQuad(raw, w, h)
                    diag(
                        "seed=${seed.x},${seed.y},${seed.width}x${seed.height} " +
                            "expanded=${fmtQuad(raw)} clamp=${fmtQuad(expanded)} " +
                            "badSeedExpand=$badSeedExpand " +
                            "area%=${"%.1f".format(quadArea(expanded) / imageArea * 100)}"
                    )
                    if (quadArea(expanded) > imageArea * 0.985) quad else expanded
                } else quad

                // ★ 右边收口：不切字、不吞相邻页。
                //   书摊开拍时主页面与相邻页亮度连成一片，纸面连通域会一直长到
                //   画幅右缘（真机 p36：右界 1597/1600，把相邻页的「三栈…」也框进来）。
                //   用 WPS 输出反解的基准（Tools/benchmark/real_enhance2/
                //   diag_crop_quad.py）：WPS 在 p36 上取的右界是 1483，正文右界
                //   1323 —— 即"正文 + 一点余量"，不是画幅边缘。
                val paperRight = (regionRow[0] + regionRow[2]).toDouble()
                val seedRight = seed?.let { (it.x + it.width).toDouble() } ?: paperRight
                if (paperRight >= w * 0.97) {
                    val prof = DocumentGeometry.paperColumnProfile(gray)
                    val seamR = DocumentGeometry.findSeamColumn(prof, 1, SEAM_MIN_GAIN)
                    if (seamR > 0) {
                        // ★ 余量自适应（v1.5.28）：seam 落在正文右界**左侧**时，说明
                        //   剖面里找到的"缝"其实是正文列间空白（假缝），相邻页的书沟
                        //   根本没检出来 —— 这种情况纸面连通域一直长到画幅右缘，若仍
                        //   用 6% 宽的大余量，右侧相邻页的零星字（真机 p48 的 M/17/准）
                        //   会被一并裁进来。收紧到 3%。反之 seam 在正文右界右侧（p36
                        //   真实书沟），保留 6% 余量，避免把页脚暗块重新露出来（收紧后
                        //   p36 底部墨 0.23%→1.27% 的回退教训）。
                        val marginRatio = if (seamR < seedRight) SEAM_MARGIN_TIGHT else SEAM_MARGIN_RATIO
                        val keepRatio = if (seamR < seedRight) SEAM_KEEP_TIGHT else SEAM_KEEP_RATIO
                        val target = min(
                            paperRight,
                            max(seamR.toDouble(), seedRight + marginRatio * w)
                        ).coerceAtMost((w - 1).toDouble())
                            .coerceAtLeast(seedRight + keepRatio * w)
                        val cur = max(safeQuad.tr.x, safeQuad.br.x)
                        if (target < cur - 1.0) {
                            diag("右边收口 %.0f → %.0f (seam=$seamR seedR=%.0f)".format(cur, target, seedRight))
                            safeQuad = DocumentGeometry.Quad(
                                safeQuad.tl,
                                org.opencv.core.Point(target, safeQuad.tr.y),
                                org.opencv.core.Point(target, safeQuad.br.y),
                                safeQuad.bl
                            )
                        }
                    }
                }
                return DocumentGeometry.Quad(
                    org.opencv.core.Point(safeQuad.tl.x * scaleX, safeQuad.tl.y * scaleY),
                    org.opencv.core.Point(safeQuad.tr.x * scaleX, safeQuad.tr.y * scaleY),
                    org.opencv.core.Point(safeQuad.br.x * scaleX, safeQuad.br.y * scaleY),
                    org.opencv.core.Point(safeQuad.bl.x * scaleX, safeQuad.bl.y * scaleY)
                )
            } finally {
                c2f.release()
                approx.release()
                contours.forEach { it.release() }
            }
        } finally {
            gray.release(); bh.release(); strokes.release(); density.release()
            blocks.release(); textMask.release(); labels.release()
            stats.release(); centroids.release(); kernel?.release()
        }
    }

    /**
     * 主文本块的外接矩形（工作图坐标）。
     *
     * 只统计"够大"的块：相邻页/书脊上零星几个字也会被 blackhat 抓到，若一并
     * 计入，外接矩形会被拉到画幅另一侧，外扩反而把相邻页又框回来。
     *
     * ★ 入参是**快照**（每块一行 [x,y,w,h,area]），不是 `stats` Mat ——
     *   那个 Mat 到这一步已经被纸面连通域的统计覆盖了。
     */
    private fun dominantTextRect(
        blockRows: List<IntArray>,
        imageArea: Double
    ): org.opencv.core.Rect? {
        if (blockRows.isEmpty()) return null
        // 注意：OpenCV Java 的 get(row, col) 返回的是 **1×1 矩阵**（double[1]），
        // 不是整行；当初写成 stats.get(i, 0)[4] 直接数组越界，异常被上游
        // runCatching 兜成"文本种子检测异常"，quad 恒为 null —— 模拟器上就是
        // "未检测到文档边缘，已按原图处理"。必须用 get(row, col, IntArray(5))，
        // 且 stats 是 CV_32S，传 DoubleArray 会抛 "data type is not compatible"。
        var maxArea = 0
        for (r in blockRows) if (r[4] > maxArea) maxArea = r[4]
        if (maxArea <= 0) return null
        // 只保留与最大块**同量级**的块。门槛 0.25 太松：画幅边缘那溜相邻页/书脊
        // 上的零星字（p36 实测只有主块的 21%）会被一起计入，外接矩形被拉到
        // x=0，随即"文本完整性外扩"把左边推到画幅边缘，整页被横向拉伸。
        val keepThr = max(maxArea * 0.40, imageArea * MIN_BLOCK_AREA * 0.5)
        var x0 = Int.MAX_VALUE
        var y0 = Int.MAX_VALUE
        var x1 = Int.MIN_VALUE
        var y1 = Int.MIN_VALUE
        for (r in blockRows) {
            if (r[4] < keepThr) continue
            x0 = min(x0, r[0])
            y0 = min(y0, r[1])
            x1 = max(x1, r[0] + r[2])
            y1 = max(y1, r[1] + r[3])
        }
        if (x1 <= x0 || y1 <= y0) return null
        return org.opencv.core.Rect(
            org.opencv.core.Point(x0.toDouble(), y0.toDouble()),
            org.opencv.core.Point(x1.toDouble(), y1.toDouble())
        )
    }

    /**
     * 沿四边外法线外扩四边形，直到把 [rect]（含 margin）完整包住；只扩不缩。
     *
     * ★ 只在**竖直方向**真正生效：横向外扩被夹回原四边形的 x 范围。
     *   原因是踩过的坑 —— 画幅边缘那一溜相邻页/书脊上的零星字也会被
     *   blackhat 抓成"文字块"，它们与主文本块被 31×31 闭运算粘成一个，
     *   seed 的左界因此变成 0，横向外扩就把框推到画幅边缘（p36 实测
     *   左 41 → 0），warp 后整页被横向拉伸、左缘多出一条暗带。
     *   真实踩过的切字问题是竖直的（页脚阴影把最后一两行切掉），
     *   横向由纸面连通域本身就能包住正文列。
     */
    private fun expandQuad(
        q: DocumentGeometry.Quad,
        rect: org.opencv.core.Rect,
        marginRatio: Double
    ): DocumentGeometry.Quad {
        val pts = arrayOf(q.tl, q.tr, q.br, q.bl)
        val corners = arrayOf(
            doubleArrayOf(rect.x.toDouble(), rect.y.toDouble()),
            doubleArrayOf((rect.x + rect.width).toDouble(), rect.y.toDouble()),
            doubleArrayOf((rect.x + rect.width).toDouble(), (rect.y + rect.height).toDouble()),
            doubleArrayOf(rect.x.toDouble(), (rect.y + rect.height).toDouble())
        )
        val cx = (q.tl.x + q.tr.x + q.br.x + q.bl.x) / 4.0
        val cy = (q.tl.y + q.tr.y + q.br.y + q.bl.y) / 4.0
        val span = min(
            max(max(q.tr.x - q.tl.x, q.br.x - q.bl.x), 1.0),
            max(max(q.bl.y - q.tl.y, q.br.y - q.tr.y), 1.0)
        )
        val margin = span * marginRatio
        val moved = Array(4) { org.opencv.core.Point(pts[it].x, pts[it].y) }
        for (round in 0 until 3) {
            var any = false
            for (e in 0 until 4) {
                val a = moved[e]
                val b = moved[(e + 1) % 4]
                var nx = b.y - a.y
                var ny = -(b.x - a.x)
                val len = kotlin.math.hypot(nx, ny)
                if (len < 1e-6) continue
                nx /= len
                ny /= len
                if (((a.x + b.x) / 2.0 - cx) * nx + ((a.y + b.y) / 2.0 - cy) * ny < 0) {
                    nx = -nx; ny = -ny
                }
                var maxDist = -Double.MAX_VALUE
                for (c in corners) {
                    val d = (c[0] - a.x) * nx + (c[1] - a.y) * ny
                    maxDist = max(maxDist, d)
                }
                val need = maxDist + margin
                if (need > 0.5) {
                    moved[e] = org.opencv.core.Point(a.x + nx * need, a.y + ny * need)
                    moved[(e + 1) % 4] = org.opencv.core.Point(b.x + nx * need, b.y + ny * need)
                    any = true
                }
            }
            if (!any) break
        }
        // 横向不许外扩：每个角点恢复原 x（保留页面左右边的原始倾斜关系）。
        // 若统一夹到 [xMin,xMax]，左/右边会被拉成竖直，页面在照片里的斜切就丢了。
        for (i in 0 until 4) {
            if (moved[i].x != pts[i].x) {
                moved[i] = org.opencv.core.Point(pts[i].x, moved[i].y)
            }
        }
        return DocumentGeometry.Quad(moved[0], moved[1], moved[2], moved[3])
    }

    /** 把四边形夹回 [0,w) × [0,h) 画面内。 */
    private fun clampQuad(
        q: DocumentGeometry.Quad,
        w: Int,
        h: Int
    ): DocumentGeometry.Quad {
        fun c(p: org.opencv.core.Point) = org.opencv.core.Point(
            p.x.coerceIn(0.0, (w - 1).toDouble()),
            p.y.coerceIn(0.0, (h - 1).toDouble())
        )
        return DocumentGeometry.Quad(c(q.tl), c(q.tr), c(q.br), c(q.bl))
    }

    /** 四边形面积（鞋带公式）。 */
    private fun quadArea(q: DocumentGeometry.Quad): Double {
        val xs = doubleArrayOf(q.tl.x, q.tr.x, q.br.x, q.bl.x)
        val ys = doubleArrayOf(q.tl.y, q.tr.y, q.br.y, q.bl.y)
        var s = 0.0
        for (i in 0 until 4) {
            val j = (i + 1) % 4
            s += xs[i] * ys[j] - xs[j] * ys[i]
        }
        return kotlin.math.abs(s) / 2.0
    }

    companion object {
        /** 调试开关：由 debug 入口打开，逐阶段输出中间量。 */
        @JvmStatic
        var verbose: Boolean = false

        /** 诊断行汇聚回调（debug 入口用它把过程写进结果文件，比 logcat 可靠）。 */
        @JvmStatic
        var trace: ((String) -> Unit)? = null

        private fun diag(msg: String) {
            if (!verbose) return
            android.util.Log.i("SeedDiag", msg)
            trace?.invoke(msg)
        }

        private fun fmtQuad(q: DocumentGeometry.Quad): String =
            "[%.0f,%.0f][%.0f,%.0f][%.0f,%.0f][%.0f,%.0f]".format(
                q.tl.x, q.tl.y, q.tr.x, q.tr.y, q.br.x, q.br.y, q.bl.x, q.bl.y
            )

        private fun qdist(a: org.opencv.core.Point, b: org.opencv.core.Point): Double =
            kotlin.math.hypot(a.x - b.x, a.y - b.y)

        /** 病态四边形指标：min(两条对角线) / max(四条边)。正常四边形 ≥0.93，错序 ≈0.28。 */
        private fun quadDiagRatio(q: DocumentGeometry.Quad): Double {
            val e = maxOf(
                qdist(q.tl, q.tr), qdist(q.tr, q.br),
                qdist(q.br, q.bl), qdist(q.bl, q.tl)
            )
            if (e < 1.0) return 0.0
            return minOf(qdist(q.tl, q.br), qdist(q.tr, q.bl)) / e
        }

        private fun isQuadWellFormed(q: DocumentGeometry.Quad): Boolean =
            quadDiagRatio(q) >= QUAD_MIN_DIAG_RATIO

        /** 病态四边形对角线/边长比下限，12 页实测正常页 ≥0.93，错序页 0.28。 */
        private const val QUAD_MIN_DIAG_RATIO = 0.6

        private const val WORK_MAX_EDGE = 1200
        /** 笔画提取阈值：blackhat 响应低于此值的视为背景。 */
        private const val STROKE_THR = 20.0

        /** 文字密度阈值：模糊后密度低于此值的不算文字块。 */
        private const val DENSITY_THR = 12.0

        /** 光照场估计分辨率（相对长图短边比例）。 */
        private const val BG_EST_SCALE = 0.15

        /** 纸面判定阈值：亮度 ≥ 局部纸面 × 此值才算纸面像素。 */
        private const val PAPER_RATIO = 0.92

        /** 文本块最小面积占比。 */
        private const val MIN_BLOCK_AREA = 0.004

        /** 纸面亮连通域最小面积占比。 */
        private const val MIN_REGION_AREA = 0.05

        /** 四边形可信面积区间。 */
        private const val MIN_QUAD_AREA = 0.10
        private const val MAX_QUAD_AREA = 0.97

        /** approxPolyDP 的 epsilon 候选（× 轮廓周长），按序找「正好 4 点」。 */
        private val EPS_CANDIDATES = doubleArrayOf(0.02, 0.03, 0.045, 0.06)

        /** 书沟台阶最小落差（灰阶），低于此值不算书沟。 */
        private const val SEAM_MIN_GAIN = 3.0

        /**
         * 右边目标位置 = 正文右界 + 此比例。
         *
         * 取值经过实测权衡：WPS 由输出反解的右界是 1483（正文 1323，余量 10%），
         * 但余量取 10% 会把右边推到纸面**物理边缘之外**，把书沟暗区和相邻页
         * 一起带进来 —— 模拟器 p36 实测右下角出现黑三角。取 6% 时落在
         * 1449 ≈ 纸面边缘，正文右边留白比 WPS 紧一点，但没有黑边。
         */
        private const val SEAM_MARGIN_RATIO = 0.06

        /** 假缝（相邻页书沟未检出）时收紧的余量：正文右界 + 3% 即可。 */
        private const val SEAM_MARGIN_TIGHT = 0.03

        /** 右边收口的硬下限：绝不允许切到正文（正文右界 + 此比例）。 */
        private const val SEAM_KEEP_RATIO = 0.03

        /** 假缝时收紧路径的硬下限（正文右界 + 2%）。 */
        private const val SEAM_KEEP_TIGHT = 0.02
    }
}

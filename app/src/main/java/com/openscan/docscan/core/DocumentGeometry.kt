package com.openscan.docscan.core

import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RectF
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * 文档几何处理：边缘检测、四边形拟合、透视矫正。
 *
 * 全程本地计算，不依赖网络与云端服务。
 */
object DocumentGeometry {

    /** 四边形四个角，顺序固定为：左上、右上、右下、左下。 */
    data class Quad(val tl: Point, val tr: Point, val br: Point, val bl: Point) {
        fun toArray(): Array<Point> = arrayOf(tl, tr, br, bl)

        fun toRectF(scale: Float = 1f): RectF {
            val left = min(min(tl.x, bl.x), min(tr.x, br.x)).toFloat() * scale
            val top = min(min(tl.y, tr.y), min(bl.y, br.y)).toFloat() * scale
            val right = max(max(tl.x, bl.x), max(tr.x, br.x)).toFloat() * scale
            val bottom = max(max(tl.y, tr.y), max(bl.y, br.y)).toFloat() * scale
            return RectF(left, top, right, bottom)
        }

        /** 鞋带公式面积（绝对值），用于内容安全门的面积比判定。 */
        fun area(): Double {
            val p = arrayOf(tl, tr, br, bl)
            var s = 0.0
            for (i in p.indices) {
                val j = (i + 1) % 4
                s += p[i].x * p[j].y - p[j].x * p[i].y
            }
            return kotlin.math.abs(s) * 0.5
        }

        companion object {
            fun fromRectF(r: RectF): Quad = Quad(
                Point(r.left.toDouble(), r.top.toDouble()),
                Point(r.right.toDouble(), r.top.toDouble()),
                Point(r.right.toDouble(), r.bottom.toDouble()),
                Point(r.left.toDouble(), r.bottom.toDouble())
            )

            /** 覆盖整幅图像的全幅四边形，作为检测失败时的兜底。 */
            fun full(width: Int, height: Int, inset: Double = 0.0): Quad {
                val dx = width * inset
                val dy = height * inset
                return Quad(
                    Point(dx, dy),
                    Point(width - 1 - dx, dy),
                    Point(width - 1 - dx, height - 1 - dy),
                    Point(dx, height - 1 - dy)
                )
            }
        }
    }

    /**
     * 在图像中寻找最可能的文档四边形。
     *
     * 流程：降采样 → 灰度 → 高斯模糊 → Canny 边缘 → 形态学闭运算连接断边
     *      → 轮廓提取 → 多边形逼近 → 按面积/凸性/矩形度打分取最优。
     *
     * 真实场景（书桌、桌布、杂物背景）远比合成图复杂：单一参数组合
     * 经常检不出。这里做**分级重试**——先从严，逐轮放宽，第一轮命中就用。
     *
     * @return 检测到的四边形（已映射回原图坐标系）；置信度不足时返回 null。
     */
    fun detectDocumentQuad(src: Bitmap): Quad? {
        // 从严到宽依次尝试。第一轮的参数能滤掉大部分误判；
        // 真实照片背景杂乱时，后几轮放宽 convex/矩形度要求换召回率。
        val stages = listOf(
            StageParams(cannyLow = 60.0, cannyHigh = 180.0, minScore = 0.28, requireConvex = true),
            StageParams(cannyLow = 40.0, cannyHigh = 120.0, minScore = 0.20, requireConvex = true),
            StageParams(cannyLow = 30.0, cannyHigh = 90.0, minScore = 0.14, requireConvex = false)
        )
        for (stage in stages) {
            val q = detectOnce(src, stage)
            if (q != null) return q
        }
        return null
    }

    /** 单轮检测参数。 */
    private data class StageParams(
        val cannyLow: Double,
        val cannyHigh: Double,
        val minScore: Double,
        val requireConvex: Boolean
    )

    private fun detectOnce(src: Bitmap, p: StageParams): Quad? {
        val work = downscaleForDetection(src)
        val scaleX = src.width.toDouble() / work.width
        val scaleY = src.height.toDouble() / work.height

        val rgba = Mat()
        val gray = Mat()
        val blurred = Mat()
        val edges = Mat()
        val closed = Mat()
        var kernel: Mat? = null

        try {
            Utils.bitmapToMat(work, rgba)
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)

            // 轻度模糊抑制纸张纹理噪点
            Imgproc.GaussianBlur(gray, blurred, Size(5.0, 5.0), 0.0)

            Imgproc.Canny(blurred, edges, p.cannyLow, p.cannyHigh, 3, true)

            // 闭运算把断开的纸张边缘连成完整轮廓
            kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
            Imgproc.morphologyEx(edges, closed, Imgproc.MORPH_CLOSE, kernel)
            Imgproc.dilate(closed, closed, kernel, Point(-1.0, -1.0), 1)

            val contours = ArrayList<MatOfPoint>()
            // findContours 会改写输入，所以传副本，副本用完立即释放
            val edgesForContours = closed.clone()
            try {
                Imgproc.findContours(
                    edgesForContours, contours, Mat(),
                    Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE
                )
            } finally {
                edgesForContours.release()
            }

            val imageArea = (work.width * work.height).toDouble()
            var best: Quad? = null
            var bestScore = 0.0

            try {
                for (contour in contours) {
                    val area = Imgproc.contourArea(contour)
                    // 文档应占据画面相当比例，过滤零星噪点
                    if (area < imageArea * MIN_AREA_RATIO) continue

                    val c2f = MatOfPoint2f(*contour.toArray())
                    val approx = MatOfPoint2f()
                    val convexCheck = MatOfPoint()
                    try {
                        val peri = Imgproc.arcLength(c2f, true)
                        Imgproc.approxPolyDP(c2f, approx, APPROX_EPSILON * peri, true)

                        val pts = approx.toArray()
                        if (pts.size == 4) {
                            if (!p.requireConvex || Imgproc.isContourConvex(convexCheck.also { it.fromArray(*pts) })) {
                                val ordered = orderCorners(pts)
                                val score = scoreQuad(ordered, imageArea, area)
                                if (score > bestScore) {
                                    bestScore = score
                                    best = ordered
                                }
                            }
                        } else if (pts.size in 5..12) {
                            // 翻开的书、有弧度的纸张边，逼近结果常不是 4 点而是 5~12 点。
                            // 用最小外接矩形兜底 —— 对"接近矩形"的轮廓这已足够好。
                            // 注意 RotatedRect 没有 toArray()，取角点用 points(Point[])。
                            val rect = Imgproc.minAreaRect(c2f)
                            val box = arrayOfNulls<Point>(4)
                            rect.points(box)
                            val quadPts = box.requireNoNulls()
                            if (!p.requireConvex || Imgproc.isContourConvex(convexCheck.also { it.fromArray(*quadPts) })) {
                                val ordered = orderCorners(quadPts)
                                val score = scoreQuad(ordered, imageArea, area) * 0.9
                                if (score > bestScore) {
                                    bestScore = score
                                    best = ordered
                                }
                            }
                        }
                    } finally {
                        approx.release()
                        c2f.release()
                        convexCheck.release()
                    }
                }
            } finally {
                // 未被采用的轮廓必须逐个释放，否则 native 内存持续增长
                contours.forEach { it.release() }
            }

            if (best == null || bestScore < p.minScore) return null

            // 映射回原图坐标
            return Quad(
                Point(best.tl.x * scaleX, best.tl.y * scaleY),
                Point(best.tr.x * scaleX, best.tr.y * scaleY),
                Point(best.br.x * scaleX, best.br.y * scaleY),
                Point(best.bl.x * scaleX, best.bl.y * scaleY)
            )
        } finally {
            rgba.release(); gray.release(); blurred.release()
            edges.release(); closed.release(); kernel?.release()
        }
    }

    /**
     * 按输入四点做透视变换，把倾斜拍摄的纸张拉正为规整矩形。
     *
     * 输出尺寸由四边形边长推算，保持原始长宽比，并限制最大边以免内存爆掉。
     */
    fun warpToRect(src: Bitmap, quad: Quad, maxEdge: Int = DEFAULT_MAX_EDGE): Bitmap {
        val srcMat = Mat()
        val dstMat = Mat()
        val srcPts = MatOfPoint2f(*quad.toArray())
        val dstPts = MatOfPoint2f()

        try {
            Utils.bitmapToMat(src, srcMat)

            val (outW, outH) = targetSize(quad, maxEdge)

            dstPts.fromArray(
                Point(0.0, 0.0),
                Point(outW - 1.0, 0.0),
                Point(outW - 1.0, outH - 1.0),
                Point(0.0, outH - 1.0)
            )

            val transform = Imgproc.getPerspectiveTransform(srcPts, dstPts)
            // 注意：OpenCV 的 Size 构造函数签名是 Size(double, double)，
            // 而 outW/outH 是 Int（targetSize 里做了 .toInt()）。
            // Kotlin 不会隐式把 Int 提升成 Double，必须显式 toDouble()，
            // 否则报 "Argument type mismatch: actual type is 'kotlin.Int', but 'kotlin.Double' was expected"。
            Imgproc.warpPerspective(
                srcMat, dstMat, transform, Size(outW.toDouble(), outH.toDouble()),
                Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE, Scalar(255.0, 255.0, 255.0)
            )
            transform.release()

            val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(dstMat, out)
            return out
        } finally {
            srcMat.release(); dstMat.release()
            srcPts.release(); dstPts.release()
        }
    }

    /** 根据四边形边长推算矫正后的输出尺寸。 */
    fun targetSize(quad: Quad, maxEdge: Int = DEFAULT_MAX_EDGE): Pair<Int, Int> {
        val widthTop = dist(quad.tl, quad.tr)
        val widthBottom = dist(quad.bl, quad.br)
        val heightLeft = dist(quad.tl, quad.bl)
        val heightRight = dist(quad.tr, quad.br)

        var outW = max(widthTop, widthBottom)
        var outH = max(heightLeft, heightRight)

        val longest = max(outW, outH)
        if (longest > maxEdge) {
            val k = maxEdge / longest
            outW *= k
            outH *= k
        }
        return Pair(max(outW.toInt(), 1), max(outH.toInt(), 1))
    }

    /**
     * 把任意四点归位为 左上/右上/右下/左下 顺序。
     *
     * 思路：
     *   · x+y 最小 → 左上；x+y 最大 → 右下（对角关系对任何凸四边形都成立）
     *   · 剩下两点用 y-x 区分：该值最小的偏上 → 右上；最大的偏下 → 左下
     *
     * 退化保护：若两次排序取到同一个点（四点共线或严重重合），
     * 说明这个四边形不可用，返回按角度排序的结果兜底。
     */
    fun orderCorners(pts: Array<Point>): Quad {
        val bySum = pts.sortedBy { it.x + it.y }
        val tl = bySum.first()
        val br = bySum.last()

        val remaining = pts.filter { it !== tl && it !== br }
        if (remaining.size != 2) {
            // 退化：按围绕质心的极角排序，保证顺序稳定
            return orderByAngle(pts)
        }

        val byDiff = remaining.sortedBy { it.y - it.x }
        val tr = byDiff.first()
        val bl = byDiff.last()

        // 若剩下两点无法区分上下（极窄或极扁的四边形），退回角度排序
        if (tr === bl) return orderByAngle(pts)

        return Quad(tl, tr, br, bl)
    }

    /** 按围绕质心的极角排序，作为退化情况的稳定兜底。 */
    private fun orderByAngle(pts: Array<Point>): Quad {
        val cx = pts.map { it.x }.average()
        val cy = pts.map { it.y }.average()
        // 屏幕坐标系 y 向下，用 -atan2 得到视觉上的顺时针顺序
        val sorted = pts.sortedBy { -kotlin.math.atan2(it.y - cy, it.x - cx) }
        // 旋转到以左上角开头
        val startIdx = sorted.indices.minByOrNull { sorted[it].x + sorted[it].y } ?: 0
        val rotated = List(sorted.size) { sorted[(startIdx + it) % sorted.size] }
        return Quad(rotated[0], rotated[1], rotated[2], rotated[3])
    }

    /**
     * 估计图像中文档的倾斜角（单位：度，正值 = 文字行向右下方倾斜）。
     *
     * ★ v1.5.3 起用"墨迹投影法"替换霍夫直线法。霍夫法的失效案例（真机 v1.5.2）：
     *   拍电脑屏幕上的斜报告，彩色原图上直线检测结果为 0°，输出整页斜 15°；
     *   同一内容在 PC 上却稳定检出 -15° —— 屏幕拍摄的摩尔纹/干扰线让真机上的
     *   霍夫投票偏离了文字方向。投影法只看「亮纸内部的深色笔画」这一最本质的
     *   信号，摩尔纹、JPEG 块效应、背景纹理都进不了墨迹掩膜。
     *
     * 方法：
     *   1. 纸面亮度 = 灰度 85 分位（与 ScanEnhancer 同口径）；
     *   2. 纸面区域 = 最大亮区连通域 → 闭运算填掉文字孔洞 → 腐蚀内缩排除纸边；
     *      ★ 必须先闭运算再腐蚀：直接腐蚀亮像素掩膜会把文字像素排除在
     *      区域外，墨迹掩膜恒空（离线第一版踩过的坑）；
     *   3. 墨迹 = 纸面区域内灰度 < 0.6×纸面 的像素（即文字笔画）；
     *   4. 对墨迹掩膜做 ±45° 旋转搜索，取「行投影高频残差方差」最大的角度。
     *      打分用高频残差而非 var/mean：文字行对齐时行投影呈尖锐周期峰，
     *      而 var/mean 在 ±45° 端有单调几何偏差（墨迹向对角带集中产生假峰，
     *      离线实测把合成斜 15° 的样本判成 +46°）。
     *
     * 只在长边 1000px 的小图上估计、400px 的掩膜上旋转搜索（约 56 次仿射），
     * 全程 ~100ms。
     *
     * 离线验证（tools/train/diag_skew_ink.py）：5 张真实基准图与霍夫旧版
     * 差 ≤2.1°；真机失败案例的黑白输出内容检出 -18.5°；合成旋转 -15°
     * 回归全部命中（±1.5°）。
     *
     * @return 倾斜角；画面里没有可辨认的文本文档时返回 0.0（不旋转）。
     */
    fun estimateSkewAngle(src: Bitmap): Double {
        val work = downscaleForSkew(src)
        val rgba = Mat()
        val gray = Mat()
        try {
            Utils.bitmapToMat(work, rgba)
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
            return estimateSkewFromGray(gray)
        } finally {
            rgba.release(); gray.release()
        }
    }

    /**
     * 墨迹投影法核心：输入**灰度图**，返回估计倾斜角（角度约定同上）。
     *
     * 纯 OpenCV、无 Android 依赖 —— tools/jvmcheck 在桌面 JVM 上以与
     * 本文件完全一致的函数文本真实运行本函数（tools/jvmcheck/sync_skew.py 校验）。
     * 背景：v1.5.3 的 reduce 调用把输出深度传到了 rtype 参数位，Python 端
     * 验证了算法逻辑但 Kotlin 代码从未真实执行，真机上 reduce 断言失败、
     * 自动端正被整段跳过 —— Kotlin 端 OpenCV 签名错误只有真实执行才能
     * 暴露，桌面 JVM 冒烟自此成为打包前置项。
     */
    fun estimateSkewFromGray(gray: Mat): Double {
        val ink = Mat()
        try {
            if (!textInkMask(gray, ink)) return 0.0

            // 400px 掩膜上做旋转搜索（分数对分辨率不敏感，纯性能考量）
            val small = Mat()
            try {
                val longest = max(ink.cols(), ink.rows())
                if (longest > 400) {
                    val k = 400.0 / longest
                    Imgproc.resize(
                        ink, small, Size(ink.cols() * k, ink.rows() * k),
                        0.0, 0.0, Imgproc.INTER_NEAREST
                    )
                } else {
                    ink.copyTo(small)
                }

                // 粗扫 ±45° 步长 3°，再在峰值 ±3° 内步长 0.25° 细化
                var bestAngle = 0.0
                var bestScore = -1.0
                var angle = -45.0
                while (angle <= 45.0) {
                    val s = projectionScore(small, angle)
                    if (s > bestScore) { bestScore = s; bestAngle = angle }
                    angle += 3.0
                }
                var fineAngle = bestAngle
                var fineScore = bestScore
                angle = bestAngle - 3.0
                while (angle <= bestAngle + 3.0) {
                    val s = projectionScore(small, angle)
                    if (s > fineScore) { fineScore = s; fineAngle = angle }
                    angle += 0.25
                }
                return fineAngle
            } finally {
                small.release()
            }
        } finally {
            ink.release()
        }
    }

    /**
     * 从灰度图构建「纸面内墨迹」掩膜（墨=255）。
     *
     * [estimateSkewFromGray] 与 [estimateOrientationFromGray] 共用的前置：
     *   1. 纸面亮度 = 灰度 85 分位（与 ScanEnhancer 同口径）；
     *   2. 纸面区域 = 最大亮区连通域 → 闭运算填掉文字孔洞 → 腐蚀内缩排除纸边；
     *      ★ 必须先闭运算再腐蚀：直接腐蚀亮像素掩膜会把文字像素排除在
     *      区域外，墨迹掩膜恒空（离线第一版踩过的坑）；
     *   3. 墨迹 = 纸面区域内灰度 < 0.6×纸面 的像素（即文字笔画）。
     *
     * @return false 表示画面里没有可辨认的文本文档（此时 [inkOut] 内容未定义）
     */
    private fun textInkMask(gray: Mat, inkOut: Mat): Boolean {
        val paper = percentileLevel(gray, 0.85)
        if (paper < 40.0) return false   // 几乎全黑，没有文档

        // 纸面区域：最大亮区 → 闭运算填文字孔洞 → 腐蚀内缩排除纸边过渡带
        val bright = Mat()
        Imgproc.threshold(gray, bright, paper * 0.75, 255.0, Imgproc.THRESH_BINARY)
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        var page: Mat? = null
        var interior: Mat? = null
        val inkInv = Mat()
        try {
            val n = Imgproc.connectedComponentsWithStats(bright, labels, stats, centroids)
            if (n <= 1) return false
            var bestLabel = 1
            var bestArea = 0.0
            for (i in 1 until n) {
                // stats 列：0=LEFT 1=TOP 2=WIDTH 3=HEIGHT 4=AREA
                val area = stats.get(i, Imgproc.CC_STAT_AREA)[0]
                if (area > bestArea) { bestArea = area; bestLabel = i }
            }
            page = Mat()
            Core.compare(labels, Scalar(bestLabel.toDouble()), page, Core.CMP_EQ)

            val closeK = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(25.0, 25.0))
            val erodeK = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(7.0, 7.0))
            Imgproc.morphologyEx(page, page, Imgproc.MORPH_CLOSE, closeK)
            interior = Mat()
            Imgproc.erode(page, interior, erodeK)
            closeK.release(); erodeK.release()

            // 墨迹：纸内深色笔画 = (gray < 0.6*paper) ∩ interior（min 即按位与）
            Imgproc.threshold(gray, inkInv, paper * 0.60, 255.0, Imgproc.THRESH_BINARY_INV)
            Core.min(inkInv, interior, inkOut)

            val inkCount = Core.countNonZero(inkOut)
            if (inkCount < 0.002 * gray.total()) return false   // 墨迹太少，不是文本文档
            return true
        } finally {
            bright.release(); labels.release(); stats.release(); centroids.release()
            page?.release(); interior?.release()
            inkInv.release()
        }
    }

    /**
     * 检测文档是否需要转 90°（页面横躺：原图竖直正向拍摄，矫正后却输出为
     * 横放的 landscape）。返回需要的四分之一转数：0 = 不转，90 = 转 90°。
     *
     * ★ 为什么 ±45° 的倾斜估计抓不到它：文字行竖直时（页面横躺），
     * 墨迹投影的最佳角度落在 ±45° 搜索窗之外，倾斜估计只会给出窗内的
     * 假峰或 0°。方向问题必须用 0°/90° 双假设分别打分：
     *   · score0  = 0° 中心 ±3° 细扫的最大投影分数
     *   · score90 = 90° 中心 ±3° 细扫的最大投影分数
     * 文字行对齐的方向残差方差大（尖锐周期峰），垂直方向是平滑单峰，
     * 因此 score90/score0 > [ORI_TURN_RATIO] 即判定页面横躺。
     *
     * 打分函数与倾斜估计共用 [projectionScore]（高频残差方差），掩膜构建
     * 共用 [textInkMask]。±90 两个方向投影分数相同（一个正立一个倒立），
     * 这里恒返回 +90，正倒由管线里的一次离线 OCR 裁决（见 ScanPipeline）。
     *
     * 离线验证（tools/train/diag_orientation.py，5 案例）：
     *   横躺书页 1.63 / 人为转 90° 5.39 → 判转；正常图最高仅 0.93 → 不转。
     */
    fun estimateOrientation(src: Bitmap): Int {
        val work = downscaleForSkew(src)
        val rgba = Mat()
        val gray = Mat()
        try {
            Utils.bitmapToMat(work, rgba)
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
            return estimateOrientationFromGray(gray)
        } finally {
            rgba.release(); gray.release()
        }
    }

    /** [estimateOrientation] 的纯 OpenCV 核心（tools/jvmcheck 同步校验）。 */
    fun estimateOrientationFromGray(gray: Mat): Int {
        // ★ 竖版守卫（真机书页整页竖排的根因修复）：
        //   warpToRect 已按 quad 把文档拉正，竖版页(h > w*ORI_PORTRAIT_GUARD)的
        //   文字行必然水平，任何情况下都不该转 90°。但原始拍摄书页偏暗
        //   (paper≈221)、书页弯曲成弧线行、背面透字、书脊竖线叠加，会让 90°
        //   方向的投影残差虚高（真机 ratio 1.75~2.18，远超 1.3 阈值），把正立
        //   书页误判横躺、旋转 90° —— 对照 WPS：其输出纯白底(paper=255)无此问题。
        //   守卫只拦截竖版；真横躺页(w≥h)照常走下方投影判据判 90°；横版文档
        //   (PPT/表格)虽 w>h，但其文字行水平，投影判据自然判 0，不受影响。
        if (gray.rows().toDouble() > gray.cols().toDouble() * ORI_PORTRAIT_GUARD) return 0

        val ink = Mat()
        val small = Mat()
        try {
            if (!textInkMask(gray, ink)) return 0

            val longest = max(ink.cols(), ink.rows())
            if (longest > 400) {
                val k = 400.0 / longest
                Imgproc.resize(
                    ink, small, Size(ink.cols() * k, ink.rows() * k),
                    0.0, 0.0, Imgproc.INTER_NEAREST
                )
            } else {
                ink.copyTo(small)
            }

            // ★ 边缘暗带守卫（表格误转 90° 的根因修复）：
            //   warp 后页面左/右边缘常残留一条贯通暗带（书脊/桌面/Quad 余量），
            //   旋转 90° 时这条竖带变成一整行墨迹，在投影残差里制造假峰，
            //   把 score90 抬到虚高（真机 pair11 表格 ratio 4.4 > 真横躺 3.6），
            //   于是横排文字的表格被误判横躺、整页转成竖排。
            //   边缘 2% 的墨迹清零后再打分：表格 ratio 4.4→0.28（判 0），
            //   真横躺页文字遍布纸内、不含边缘贯通带，ratio 不变（3.6→3.6）。
            val ex = (small.cols() * ORI_EDGE_INSET_FRAC).toInt()
            val ey = (small.rows() * ORI_EDGE_INSET_FRAC).toInt()
            if (ex > 0 && ey > 0 && 2 * ex < small.cols() && 2 * ey < small.rows()) {
                Mat(small, org.opencv.core.Rect(0, 0, small.cols(), ey)).setTo(Scalar(0.0))
                Mat(small, org.opencv.core.Rect(0, small.rows() - ey, small.cols(), ey)).setTo(Scalar(0.0))
                Mat(small, org.opencv.core.Rect(0, 0, ex, small.rows())).setTo(Scalar(0.0))
                Mat(small, org.opencv.core.Rect(small.cols() - ex, 0, ex, small.rows())).setTo(Scalar(0.0))
            }

            // 0° 假设：中心 ±3° 细扫（页面正立时文字行的真实角度就在这附近）
            var score0 = 0.0
            var angle = -3.0
            while (angle <= 3.0) {
                val s = projectionScore(small, angle)
                if (s > score0) score0 = s
                angle += 0.25
            }
            // 90° 假设：87~93° 细扫（页面横躺时文字行竖直，投影峰在 90° 附近）
            var score90 = 0.0
            angle = 87.0
            while (angle <= 93.0) {
                val s = projectionScore(small, angle)
                if (s > score90) score90 = s
                angle += 0.25
            }
            // 恒返回 +90：±90 投影分数相同，正倒由管线里的 OCR 裁决
            return if (score90 > ORI_TURN_RATIO * score0) 90 else 0
        } finally {
            ink.release(); small.release()
        }
    }

    /** 灰度直方图 [q] 分位（0~1）。O(256)，比排序快得多。 */
    private fun percentileLevel(gray: Mat, q: Double): Double {
        val hist = Mat()
        try {
            Imgproc.calcHist(
                listOf(gray), org.opencv.core.MatOfInt(0), Mat(), hist,
                org.opencv.core.MatOfInt(256), org.opencv.core.MatOfFloat(0f, 256f)
            )
            val target = gray.total() * q
            var acc = 0.0
            for (i in 0 until 256) {
                acc += hist.get(i, 0)[0]
                if (acc >= target) return i.toDouble()
            }
            return 255.0
        } finally {
            hist.release()
        }
    }

    /**
     * 墨迹掩膜旋转 [angleDeg] 度后按行求和，取「减去平滑基线后的残差方差」。
     * 文字行水平时行投影有尖锐周期峰（残差大）；任何几何性假峰（墨迹向
     * 对角带集中）都是平滑单峰（残差小）—— 用这一步滤掉 ±45° 端的退化。
     */
    private fun projectionScore(ink: Mat, angleDeg: Double): Double {
        val w = ink.cols()
        val h = ink.rows()
        val rad = Math.toRadians(angleDeg)
        val c = abs(kotlin.math.cos(rad))
        val s = abs(kotlin.math.sin(rad))
        val nw = (c * w + s * h).toInt() + 2
        val nh = (s * w + c * h).toInt() + 2
        val m = Imgproc.getRotationMatrix2D(Point(w / 2.0, h / 2.0), angleDeg, 1.0)
        val rot = Mat()
        val proj = Mat()
        val smooth = Mat()
        val resid = Mat()
        val mean = org.opencv.core.MatOfDouble()
        val std = org.opencv.core.MatOfDouble()
        try {
            m.put(0, 2, m.get(0, 2)[0] + nw / 2.0 - w / 2.0)
            m.put(1, 2, m.get(1, 2)[0] + nh / 2.0 - h / 2.0)
            Imgproc.warpAffine(
                ink, rot, m, Size(nw.toDouble(), nh.toDouble()),
                Imgproc.INTER_NEAREST, Core.BORDER_CONSTANT, Scalar(0.0)
            )
            // dim=1：每行求和 → 单列向量。
            // ★ 签名是 reduce(src, dst, dim, rtype, dtype)：第 4 参必须是 REDUCE_*，
            //   第 5 参才是输出深度。v1.5.3 曾把 CV_64F 传到 rtype 位（op=6 非法），
            //   真机上 reduce 直接断言失败，整个端正功能被跳过 —— 因为 Python 端
            //   (numpy) 验证了逻辑、Kotlin 代码却从未真跑过一次。此核心现已拆为
            //   estimateSkewFromGray（纯 OpenCV），由 tools/jvmcheck 在桌面 JVM
            //   用同一份函数文本真实运行后再打包。
            Core.reduce(rot, proj, 1, Core.REDUCE_SUM, org.opencv.core.CvType.CV_64F)
            val smoothRows = max(7, nh / 30)
            Imgproc.boxFilter(
                proj, smooth, org.opencv.core.CvType.CV_64F,
                Size(1.0, smoothRows.toDouble()), Point(-1.0, -1.0), true, Core.BORDER_REPLICATE
            )
            Core.subtract(proj, smooth, resid)
            Core.meanStdDev(resid, mean, std)
            val sd = std.get(0, 0)[0]
            return sd * sd
        } finally {
            m.release(); rot.release(); proj.release()
            smooth.release(); resid.release(); mean.release(); std.release()
        }
    }

    /**
     * 把图像旋转 [angleDeg] 度转正（配合 [estimateSkewAngle] 使用）。
     *
     * 角度符号约定：estimateSkewAngle 返回正值表示文字行向右下倾斜
     * （屏幕坐标系 y 向下，atan2 为正）。要把它转平需要把右侧抬起来，
     * 即视觉上的逆时针 —— Android Matrix.postRotate 正角度是顺时针，
     * 所以这里取负。
     *
     * 用 createBitmap(matrix) 自动扩张画布，旋转不会裁掉四角。
     */
    fun rotateToLevel(src: Bitmap, angleDeg: Double): Bitmap {
        if (abs(angleDeg) < 0.05) return src
        // 绕图像中心旋转（setRotate 带中心点），避免原点旋转的缺陷：
        // 原点旋转 + 固定画布时，±90°/180° 转正会把整张内容甩到画布
        // 之外（y'≤0 或 x'≤0），最终得到一张纯白空白页——这正是
        // "含表格横躺照片识别为空白" 的根因（warp 后 estimateOrientation
        // 判出 90° 转正，内容全部出界）。
        // 这里绕中心旋转，再用旋转后四角的包围盒算出刚好容纳内容的新
        // 画布尺寸，并把内容平移回非负坐标，内容一点不丢。
        val cx = src.width / 2.0f
        val cy = src.height / 2.0f
        val matrix = Matrix().apply { setRotate(-angleDeg.toFloat(), cx, cy) }
        // 旋转后四角坐标 → 包围盒
        val corners = floatArrayOf(
            0f, 0f,
            src.width.toFloat(), 0f,
            0f, src.height.toFloat(),
            src.width.toFloat(), src.height.toFloat()
        )
        matrix.mapPoints(corners)
        var minX = Float.MAX_VALUE; var maxX = -Float.MAX_VALUE
        var minY = Float.MAX_VALUE; var maxY = -Float.MAX_VALUE
        var i = 0
        while (i < corners.size) {
            val x = corners[i]; val y = corners[i + 1]
            if (x < minX) minX = x
            if (x > maxX) maxX = x
            if (y < minY) minY = y
            if (y > maxY) maxY = y
            i += 2
        }
        val outW = (maxX - minX).toInt().coerceAtLeast(1)
        val outH = (maxY - minY).toInt().coerceAtLeast(1)
        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(out)
        canvas.drawColor(android.graphics.Color.WHITE)
        // 把内容平移到画布内（抵消包围盒左上角的负偏移）
        matrix.postTranslate(-minX, -minY)
        canvas.drawBitmap(src, matrix, null)
        return out
    }

    /**
     * 裁掉矫正输出四周的"纸外暗带"，返回裁剪后的位图（无需裁剪时原样返回）。
     *
     * 问题来源：quad 比实际纸张略大（文本种子框偏大、ML 分割边缘松）时，
     * 纸外桌面进入矫正输出；加上端正/转正旋转的黑角（已改填白）。这些暗区
     * 在黑白二值化后变成黑斑、黑块、脏边——对比 WPS 的输出（只含纸面、
     * 背景纯白），观感差距主要在这。必须在**增强之前**裁：此时是彩色图，
     * 纸面亮、桌面暗，最可分；一旦二值化，桌面和墨迹都是黑的，无从区分。
     *
     * 算法（Mat 域核心在 [trimDarkEdgesRect]，jvmcheck 与桌面 OpenCV 同步验证）：
     * 对每一边从外向内按 2% 带宽扫描行/列平均亮度，显著暗于纸心（差 ≥45
     * 且绝对值 <105，桌面特征）才内缩；每边最多内缩 6%，总剩余 <60% 放弃。
     * 阈值刻意保守——误裁纸面内容比留一圈黑边糟糕得多。
     */
    fun trimDarkEdges(src: Bitmap): Bitmap {
        val m = Mat()
        val g = Mat()
        try {
            Utils.bitmapToMat(src, m)
            Imgproc.cvtColor(m, g, Imgproc.COLOR_RGBA2GRAY)
            val r = trimDarkEdgesRect(g) ?: return src
            return Bitmap.createBitmap(
                src, r[0], r[1], r[2] - r[0], r[3] - r[1]
            )
        } finally {
            m.release(); g.release()
        }
    }

    // ====================================================================
    // P1 曲面展平（dewarp）—— 纯几何部分（抛物线场 + remap 拉平）。
    // 幅度估计由管线的 OCR 反馈闭环决定（见 ScanPipeline），这里只负责按给定
    // 幅度生成场并做重采样。两个函数由 sync_skew.py 逐字同步到 jvmcheck，
    // 桌面 JVM 真跑验证重采样口径后再进包（与 tools/benchmark/dewarp.py 同源）。
    // ====================================================================

    /**
     * 生成"锅底"型逐列垂直位移场：中间最大、两端为 0 的抛物线。
     *
     * s(x) = amp * (1 - (2x/(w-1) - 1)^2)
     *
     * 书页弯曲的真实几何就是中间下凹、两端贴近平面的锅底形；单参数 amp
     * 不过拟合、不针对任何特定内容。s[x] > 0 表示该列内容需向下采样补偿。
     *
     * @param width 图像宽度（场长度 = width）
     * @param amp   中心最大位移（像素，>0）
     */
    fun dewarpParabolaField(width: Int, amp: Double): FloatArray {
        val field = FloatArray(width)
        if (width <= 1 || amp <= 0.0) return field
        val denom = (width - 1).toDouble()
        for (x in 0 until width) {
            val t = x.toDouble() / denom * 2.0 - 1.0   // -1 .. +1
            field[x] = (amp * (1.0 - t * t)).toFloat()
        }
        return field
    }

    /**
     * 按垂直位移场反向重采样拉平：out(x,y) = src(x, y + field[x])。
     *
     * 场长度须等于图像宽度，不足/超出按 0 处理。双线性插值 + 边界复制，
     * 与 benchmark dewarp.py 的 unwarp 完全同口径。原地不修改 [src]。
     *
     * ★ 逐列共享同一 map_x（=x）、逐行只需按 field 平移 map_y，用
     *   Imgproc.remap 一次完成，避免逐像素 JVM 循环在大图上的性能灾难。
     */
    fun unwarpByField(src: Mat, field: FloatArray): Mat {
        val h = src.rows()
        val w = src.cols()
        val out = Mat()
        if (w == 0 || h == 0) return out

        val mapX = Mat(h, w, org.opencv.core.CvType.CV_32F)
        val mapY = Mat(h, w, org.opencv.core.CvType.CV_32F)
        try {
            val xRow = FloatArray(w) { it.toFloat() }
            val yRow = FloatArray(w)
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val shift = if (x < field.size) field[x].toDouble() else 0.0
                    val yy = y + shift
                    yRow[x] = kotlin.math.max(0.0, kotlin.math.min((h - 1).toDouble(), yy)).toFloat()
                }
                mapX.put(y, 0, xRow)
                mapY.put(y, 0, yRow)
            }
            Imgproc.remap(
                src, out, mapX, mapY, Imgproc.INTER_LINEAR,
                Core.BORDER_REPLICATE, Scalar(255.0, 255.0, 255.0, 255.0)
            )
        } finally {
            mapX.release(); mapY.release()
        }
        return out
    }

    // ====================================================================
    // 行基线纠偏 + 曲面展平（v1.5.26 起替代 OCR 反馈选档）。
    //
    // 为什么换：OCR 反馈只看"识别字数"，平直页只要多认一两个字就会选中最小的
    // 非零幅度，把整页拉弯（真机实测：原图行曲率 0.55% → 输出 3.4%，弯曲放大
    // 6 倍）。文字行的几何形状本身就是最可靠的信号 —— 直接测"每一行在各竖条
    // 带上的墨迹重心"，跨条带取中值当行基线，残差即为需要补偿的位移场。
    //
    // 场模型：dy(x,y) = a(k) + b(k) * r(y)，k 为竖条带（x 方向线性插值），
    // r 为归一化行坐标。a 描述整体弯曲，b 描述上下端的弯曲差（页面卷曲时
    // 越靠近书口越明显），两者都做 3 点平滑并按图高限幅。
    // ====================================================================

    /** 行基线位移场（工作尺度）。 */
    data class LineField(
        val a: FloatArray,
        val b: FloatArray,
        val strips: Int,
        /** b[j] 拟合时用的行序号上限（rowBands.size-1），apply 必须按同一空间还原。 */
        val rows: Int,
        val workW: Int,
        val workH: Int,
        val textLeft: Int,
        val textRight: Int
    ) {
        /** 场最大位移（工作尺度像素）。 */
        fun maxShift(): Double {
            var m = 0.0
            for (i in a.indices) {
                m = max(m, abs(a[i].toDouble()) + abs(b[i].toDouble()))
            }
            return m
        }
    }

    /** 背景归一化后的自适应二值：对阴影/渐变不敏感，只保留笔画。 */
    fun lineInkMask(gray: Mat): Mat {
        val ink = Mat()
        val norm = Mat()
        val bg = Mat()
        try {
            val shorter = min(gray.cols(), gray.rows()).toDouble()
            val sigma = max(3.0, shorter * 0.02)
            Imgproc.GaussianBlur(gray, bg, Size(0.0, 0.0), sigma)
            Core.divide(gray, bg, norm, 255.0)
            var block = (shorter * 0.045).toInt()
            if (block < 21) block = 21
            if (block % 2 == 0) block += 1
            Imgproc.adaptiveThreshold(
                norm, ink, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                Imgproc.THRESH_BINARY_INV, block, 12.0
            )
            // 去掉细长直条（书脊线/表格线/边框）：它们跨整页竖直延伸，会把所在
            // 竖条带的墨迹重心整条拖偏，让位移场在该条带上出现几十像素的假位移
            // （真机第二轮残差实测因此从 11px 飙到 94px）。
            val h = ink.rows()
            val w = ink.cols()
            val labels = Mat()
            val stats = Mat()
            val centroids = Mat()
            try {
                val n = Imgproc.connectedComponentsWithStats(ink, labels, stats, centroids, 8)
                val eq = Mat()
                try {
                    for (i in 1 until n) {
                        val cw = stats.get(i, 2)[0]
                        val ch = stats.get(i, 3)[0]
                        val isVert = ch > h * 0.25 && cw <= max(6.0, w * 0.012)
                        val isHorz = cw > w * 0.5 && ch <= max(4.0, h * 0.006)
                        if (isVert || isHorz) {
                            Core.compare(labels, Scalar(i.toDouble()), eq, Core.CMP_EQ)
                            ink.setTo(Scalar(0.0), eq)
                        }
                    }
                } finally {
                    eq.release()
                }
            } finally {
                labels.release(); stats.release(); centroids.release()
            }
        } finally {
            bg.release(); norm.release()
        }
        return ink
    }

    /** 行投影切行：返回 [y0, y1) 列表。 */
    fun rowBands(ink: Mat): List<IntArray> {
        val h = ink.rows()
        val w = ink.cols()
        val out = ArrayList<IntArray>()
        if (h < 8 || w < 8) return out
        val proj = Mat()
        try {
            Core.reduce(ink, proj, 1, Core.REDUCE_SUM, org.opencv.core.CvType.CV_32S)
            val thr = max(4.0, w * 0.012)
            var y = 0
            while (y < h) {
                if (proj.get(y, 0)[0] > thr) {
                    val y0 = y
                    while (y < h && proj.get(y, 0)[0] > thr) y++
                    val len = y - y0
                    if (len >= 6 && len <= h * 0.10) out.add(intArrayOf(y0, y))
                } else {
                    y++
                }
            }
        } finally {
            proj.release()
        }
        return out
    }

    /** 正文列范围（只统计文字行带内的墨量，取最长连续段，避开零星字/边框）。 */
    fun textColumnRange(ink: Mat, bands: List<IntArray>, minRatio: Double = 0.12): IntArray? {
        val w = ink.cols()
        if (bands.isEmpty() || w < 8) return null
        val cols = IntArray(w)
        val buf = ByteArray(w)
        for (b in bands) {
            for (y in b[0] until b[1]) {
                ink.get(y, 0, buf)
                for (x in 0 until w) {
                    if (buf[x].toInt() != 0) cols[x]++
                }
            }
        }
        var maxv = 0
        for (v in cols) maxv = max(maxv, v)
        if (maxv <= 0) return null
        val thr = max(3, (maxv * minRatio).toInt())
        val gap = max(8, (w * 0.015).toInt())
        var bestA = -1
        var bestB = -1
        var i = 0
        while (i < w) {
            if (cols[i] > thr) {
                var last = i
                var j = i
                while (j < w) {
                    if (cols[j] > thr) {
                        last = j
                        j++
                    } else {
                        var k = j
                        while (k < w && k - last <= gap && cols[k] <= thr) k++
                        if (k < w && cols[k] > thr) {
                            j = k
                        } else {
                            break
                        }
                    }
                }
                if (bestA < 0 || last - i > bestB - bestA) {
                    bestA = i
                    bestB = last
                }
                i = max(j, i + 1)
            } else {
                i++
            }
        }
        if (bestA < 0) return null
        return intArrayOf(bestA, bestB)
    }

    /**
     * 估计行基线位移场。[gray] 应为工作尺度（长边 ≤ ~1200）的灰度图。
     * 行数不足 / 无正文时返回 null（调用方保持原样）。
     */
    fun estimateLineField(gray: Mat, strips: Int = LINE_STRIPS): LineField? {
        val h = gray.rows()
        val w = gray.cols()
        if (h < 60 || w < 60 || strips < 4) return null
        val ink = lineInkMask(gray)
        try {
            val bands = rowBands(ink)
            if (bands.size < 4) return null
            // ★ 阈值取 0.30（而不是 trimSeamBand 用的 0.12）：纸面左右边缘的
            //   暗带本身就会被 lineInkMask 当成"墨迹"，12% 阈值下剖面在 x=0
            //   处就有 79 个计数（真机 warped36，文本峰值 278），range 变成
            //   [0,1283]，于是左侧留白条带也被拿去拟合 —— 拟合出的是页边竖线
            //   而不是文字行基线，位移场 a 范围干到 [-24,+5.8]，把 0.43% 的
            //   曲率推到 0.90%。30% 阈值下 range 是 [274,1321]，留白条带被跳过。
            val range = textColumnRange(ink, bands, 0.30) ?: return null
            val edges = IntArray(strips + 1)
            for (j in 0..strips) edges[j] = (w.toDouble() * j / strips).toInt()

            val n = bands.size
            val cen = Array(n) { DoubleArray(strips) { Double.NaN } }
            val rowSums = Mat()
            try {
                for (i in 0 until n) {
                    val y0 = bands[i][0]
                    val y1 = bands[i][1]
                    val bandH = y1 - y0
                    if (bandH < 6) continue
                    for (j in 0 until strips) {
                        val sx0 = edges[j]
                        val sw = edges[j + 1] - sx0
                        if (sw < 8) continue
                        // 条带整块落在正文列之外（页边白区）时没有可信基线，
                        // 强行拟合只会拟合噪点（真机第二轮在这里炸到限幅）
                        if (edges[j + 1] < range[0] - w * 0.02 || sx0 > range[1] + w * 0.02) continue
                        val sub = ink.submat(y0, y1, sx0, sx0 + sw)
                        try {
                            Core.reduce(sub, rowSums, 1, Core.REDUCE_SUM, org.opencv.core.CvType.CV_32S)
                            var total = 0.0
                            var wsum = 0.0
                            for (yy in 0 until bandH) {
                                val v = rowSums.get(yy, 0)[0]
                                if (v > 0.0) {
                                    total += v
                                    wsum += v * yy
                                }
                            }
                            if (total >= 0.05 * sw * bandH) cen[i][j] = wsum / total + y0
                        } finally {
                            sub.release()
                        }
                    }
                }
            } finally {
                rowSums.release()
            }

            // 行基线：跨条带中值
            val base = DoubleArray(n) { Double.NaN }
            for (i in 0 until n) {
                val vals = ArrayList<Double>()
                for (j in 0 until strips) if (!cen[i][j].isNaN()) vals.add(cen[i][j])
                if (vals.isNotEmpty()) {
                    vals.sort()
                    base[i] = vals[vals.size / 2]
                }
            }
            var baseOk = 0
            for (i in 0 until n) if (!base[i].isNaN()) baseOk++
            if (baseOk < 4) return null

            // 逐条带线性拟合 dy = a + b * 行序号
            val a = FloatArray(strips)
            val b = FloatArray(strips)
            val ok = BooleanArray(strips)
            for (j in 0 until strips) {
                var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
                var cnt = 0
                for (i in 0 until n) {
                    if (cen[i][j].isNaN() || base[i].isNaN()) continue
                    val d = cen[i][j] - base[i]
                    sx += i; sy += d; sxx += i.toDouble() * i; sxy += i * d; cnt++
                }
                if (cnt >= 5) {
                    val den = cnt * sxx - sx * sx
                    if (abs(den) > 1e-6) {
                        b[j] = ((cnt * sxy - sx * sy) / den).toFloat()
                        a[j] = ((sy - b[j] * sx) / cnt).toFloat()
                        ok[j] = true
                    }
                }
            }
            var valid = 0
            for (v in ok) if (v) valid++
            if (valid < 3) return null
            // 缺失条带用相邻已测条带线性插值补
            for (j in 0 until strips) {
                if (ok[j]) continue
                var l = j - 1
                while (l >= 0 && !ok[l]) l--
                var r = j + 1
                while (r < strips && !ok[r]) r++
                if (l >= 0 && r < strips) {
                    val t = (j - l).toDouble() / (r - l)
                    a[j] = (a[l] * (1 - t) + a[r] * t).toFloat()
                    b[j] = (b[l] * (1 - t) + b[r] * t).toFloat()
                } else if (l >= 0) {
                    a[j] = a[l]; b[j] = b[l]
                } else if (r < strips) {
                    a[j] = a[r]; b[j] = b[r]
                }
            }

            // 3 点平滑 + 限幅
            val a2 = FloatArray(strips)
            val b2 = FloatArray(strips)
            for (j in 0 until strips) {
                val j0 = max(0, j - 1)
                val j1 = min(strips - 1, j + 1)
                a2[j] = (a[j0] * 0.25f + a[j] * 0.5f + a[j1] * 0.25f)
                b2[j] = (b[j0] * 0.25f + b[j] * 0.5f + b[j1] * 0.25f)
            }
            val lim = max(2.0, h * LINE_MAX_SHIFT_RATIO)
            val bLim = 2.0 * lim / max(1, n - 1)
            for (j in 0 until strips) {
                a2[j] = a2[j].coerceIn(-lim.toFloat(), lim.toFloat())
                b2[j] = b2[j].coerceIn(-bLim.toFloat(), bLim.toFloat())
            }
            return LineField(a2, b2, strips, max(1, n - 1), w, h, range[0], range[1])
        } finally {
            ink.release()
        }
    }

    /**
     * 按行基线场重采样拉平：out(x,y) = src(x, y + a(x) + b(x)·r(y))。
     * 分块构造 remap 表，避免整幅 float map 的内存在大图上翻倍。
     */
    fun applyLineField(src: Mat, f: LineField): Mat {
        val h = src.rows()
        val w = src.cols()
        val out = Mat()
        if (h == 0 || w == 0) return out
        val s = (w.toDouble() / f.workW + h.toDouble() / f.workH) / 2.0
        val ax = FloatArray(w)
        val bx = FloatArray(w)
        var maxAbs = 0.0
        for (x in 0 until w) {
            val p = x.toDouble() / w * f.strips - 0.5
            var j0 = kotlin.math.floor(p).toInt()
            if (j0 < 0) j0 = 0
            if (j0 > f.strips - 1) j0 = f.strips - 1
            val j1 = min(f.strips - 1, j0 + 1)
            val t = (p - j0).coerceIn(0.0, 1.0)
            ax[x] = ((f.a[j0] * (1 - t) + f.a[j1] * t) * s).toFloat()
            bx[x] = ((f.b[j0] * (1 - t) + f.b[j1] * t) * s).toFloat()
            maxAbs = max(maxAbs, abs(ax[x].toDouble()) + abs(bx[x].toDouble()) * (f.strips - 1))
        }
        // 分块构造 remap 表：整幅 float map 在 4000×3000 上要 96MB，分块后
        // 每块约 12MB。★ 两个必须注意的点：
        //   1) remap 的坐标是**相对传入子图**的，块内 mapY 必须减去块的起始行，
        //      否则第二块起全部越界被 BORDER_REPLICATE 复制成一条黑边（真机
        //      表现为下半页整块黑掉）；2) 块间要留 pad 行重叠，否则块边界的
        //      位移补偿会露一条接缝。
        val pad = min(h / 2, kotlin.math.ceil(maxAbs).toInt() + 4)
        val chunk = min(h, 1024)
        val cap = min(h, chunk + 2 * pad)
        val parts = ArrayList<Mat>()
        val mapX = Mat(cap, w, org.opencv.core.CvType.CV_32F)
        val mapY = Mat(cap, w, org.opencv.core.CvType.CV_32F)
        val xRow = FloatArray(w) { it.toFloat() }
        val yRow = FloatArray(w)
        try {
            var y0 = 0
            while (y0 < h) {
                val rows = min(chunk, h - y0)
                val sy0 = max(0, y0 - pad)
                val sy1 = min(h, y0 + rows + pad)
                val sh = sy1 - sy0
                for (yy in 0 until sh) {
                    val y = sy0 + yy
                    val r = if (h > 1) y.toDouble() / (h - 1) else 0.0
                    // ★ 必须与 estimateLineField 里 b[j] 的拟合自变量（行序号
                    //   0..n-1）同一空间。此前误用 strips-1（18）而实际行数
                    //   约 23，b 项被压缩、场形失真，真机曲率 0.43%→0.78%。
                    val ri = (r * f.rows).toFloat()
                    for (x in 0 until w) {
                        var ty = y + ax[x] + bx[x] * ri
                        if (ty < 0f) ty = 0f
                        if (ty > (h - 1).toFloat()) ty = (h - 1).toFloat()
                        yRow[x] = ty - sy0
                    }
                    mapX.put(yy, 0, xRow)
                    mapY.put(yy, 0, yRow)
                }
                val srcPart = src.submat(sy0, sy1, 0, w)
                val mx = if (sh == cap) mapX else mapX.submat(0, sh, 0, w)
                val my = if (sh == cap) mapY else mapY.submat(0, sh, 0, w)
                val part = Mat()
                try {
                    Imgproc.remap(
                        srcPart, part, mx, my,
                        Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE,
                        Scalar(255.0, 255.0, 255.0, 255.0)
                    )
                    val inner = part.submat(y0 - sy0, y0 - sy0 + rows, 0, w)
                    parts.add(inner.clone())
                    inner.release()
                } finally {
                    part.release()
                    srcPart.release()
                }
                y0 += rows
            }
            Core.vconcat(parts, out)
            return out
        } finally {
            for (p in parts) p.release()
            mapX.release(); mapY.release()
        }
    }

    /** 纸张亮度列剖面：每列取中段行的 90 分位（忽略文字，反映纸面亮度）。 */
    fun paperColumnProfile(gray: Mat): FloatArray {
        val h = gray.rows()
        val w = gray.cols()
        val out = FloatArray(w)
        if (h < 20 || w < 8) return out
        val y0 = (h * 0.12).toInt()
        val y1 = (h * 0.88).toInt()
        val step = max(1, (y1 - y0) / 48)
        val buf = FloatArray(((y1 - y0) / step) + 2)
        for (x in 0 until w) {
            var n = 0
            var y = y0
            while (y < y1) {
                buf[n++] = gray.get(y, x)[0].toFloat()
                y += step
            }
            if (n == 0) continue
            java.util.Arrays.sort(buf, 0, n)
            out[x] = buf[min(n - 1, (n * 0.9).toInt())]
        }
        return out
    }

    /**
     * 找书沟/页面台阶列：纸张亮度"先下陷后抬升"的位置。
     * [side] > 0 向右找（装订边在右），< 0 向左找。返回 -1 表示没找到。
     */
    fun findSeamColumn(profile: FloatArray, side: Int, minGain: Double): Int {
        val w = profile.size
        if (w < 60) return -1
        val rad = 6
        val p = FloatArray(w)
        for (x in 0 until w) {
            var sum = 0.0
            var wsum = 0.0
            for (d in -rad..rad) {
                val xx = x + d
                if (xx < 0 || xx >= w) continue
                val wt = kotlin.math.exp(-(d * d) / 8.0)
                sum += profile[xx] * wt
                wsum += wt
            }
            p[x] = (sum / wsum).toFloat()
        }
        var best = -1
        var bestGain = minGain
        if (side > 0) {
            val from = (w * 0.60).toInt()
            val to = (w * 0.97).toInt()
            for (x in from until to) {
                var dip = Float.MAX_VALUE
                for (d in -2..2) {
                    val xx = x + d
                    if (xx in 0 until w) dip = min(dip, p[xx])
                }
                var outer = 0f
                for (d in 5..11) {
                    val xx = x + d
                    if (xx in 0 until w) outer = max(outer, p[xx])
                }
                val gain = (outer - dip).toDouble()
                if (gain > bestGain) {
                    bestGain = gain
                    best = x
                }
            }
        } else {
            val from = (w * 0.40).toInt()
            val to = (w * 0.03).toInt()
            var x = from
            while (x > to) {
                var dip = Float.MAX_VALUE
                for (d in -2..2) {
                    val xx = x + d
                    if (xx in 0 until w) dip = min(dip, p[xx])
                }
                var outer = 0f
                for (d in 5..11) {
                    val xx = x - d
                    if (xx in 0 until w) outer = max(outer, p[xx])
                }
                val gain = (outer - dip).toDouble()
                if (gain > bestGain) {
                    bestGain = gain
                    best = x
                }
                x--
            }
        }
        return best
    }

    /**
     * 行弯曲度（展平自检闸门用），与离线 diag_curvature.py **同口径**。
     *
     * ★ 旧实现复用 [lineInkMask]（背景归一化 + 自适应阈值 + 无中值平滑），
     *   在书页照片上会把页边暗带算作墨迹、行带切分与最终黑白输出完全不同。
     *   真机 _w36_leveled 实测：旧口径报"1.78%→2.01%（恶化）"而拒绝展平，
     *   但同一对图用最终评估口径是"0.491%→0.285%（改善 42%）"——
     *   闸门把有效展平全挡掉了。现改为：Otsu → 行投影（0.003·w）→
     *   逐行顶端轮廓中值滤波（跨度 1/80）→ 二次拟合，取 |a|/全宽的中位数。
     * 合成水平线图返回 0；真机已纠偏页 0.49%，与离线评估一致。
     */
    fun lineCurvatureScore(gray: Mat): Double {
        val bw = Mat()
        try {
            Imgproc.threshold(
                gray, bw, 0.0, 255.0,
                Imgproc.THRESH_BINARY_INV + Imgproc.THRESH_OTSU
            )
            val h = bw.rows()
            val w = bw.cols()
            if (h < 16 || w < 64) return 0.0
            val proj = Mat()
            val buf = ByteArray(w)
            val scores = ArrayList<Double>()
            try {
                Core.reduce(bw, proj, 1, Core.REDUCE_SUM, org.opencv.core.CvType.CV_32S)
                val thr = max(3.0, w * 0.003) * 255.0
                var y = 0
                while (y < h) {
                    if (proj.get(y, 0)[0] <= thr) { y++; continue }
                    val y0 = y
                    while (y < h && proj.get(y, 0)[0] > thr) y++
                    val bandH = y - y0
                    if (bandH < 8 || bandH > h * 0.10) continue

                    val top = IntArray(w) { -1 }
                    for (yy in y0 until y) {
                        bw.get(yy, 0, buf)
                        for (x in 0 until w) {
                            if (buf[x].toInt() != 0 && top[x] < 0) top[x] = yy - y0
                        }
                    }
                    var x0 = -1
                    var x1 = -1
                    for (x in 0 until w) {
                        if (top[x] >= 0) {
                            if (x0 < 0) x0 = x
                            x1 = x
                        }
                    }
                    if (x0 < 0 || x1 - x0 < w * 0.30) continue
                    val span = (x1 - x0).toDouble()
                    val mid = (x0 + x1) / 2.0
                    val half = span / 2.0
                    val rad = max(1, (span / 80.0).toInt())
                    var su4 = 0.0; var su3 = 0.0; var su2 = 0.0; var su1 = 0.0; var s0 = 0.0
                    var su2y = 0.0; var suy = 0.0; var sy = 0.0
                    for (x in x0..x1) {
                        val vals = ArrayList<Int>(2 * rad + 1)
                        for (d in -rad..rad) {
                            val xx = x + d
                            if (xx in x0..x1 && top[xx] >= 0) vals.add(top[xx])
                        }
                        if (vals.isEmpty()) continue
                        vals.sort()
                        val v = vals[vals.size / 2].toDouble()
                        val u = (x - mid) / half
                        val u2 = u * u
                        su4 += u2 * u2; su3 += u2 * u; su2 += u2; su1 += u; s0 += 1.0
                        su2y += u2 * v; suy += u * v; sy += v
                    }
                    val det = su4 * (su2 * s0 - su1 * su1) -
                        su3 * (su3 * s0 - su1 * su2) + su2 * (su3 * su1 - su2 * su2)
                    if (abs(det) < 1e-9) continue
                    val detA = su2y * (su2 * s0 - su1 * su1) -
                        su3 * (suy * s0 - su1 * sy) + su2 * (suy * su1 - su2 * sy)
                    scores.add(abs(detA / det) / w)
                }
            } finally {
                proj.release()
            }
            if (scores.isEmpty()) return 0.0
            scores.sort()
            return scores[scores.size / 2]
        } finally {
            bw.release()
        }
    }

    // ====================================================================
    // P2 梯形扭转矫正（v1.5.29 起）。
    //
    // 为什么需要：行基线场 [estimateLineField] 对"弯曲"（行中段下凹的二次型）
    // 估计可靠，但对"扭转"（行斜率随 y 线性变化的剪切）估计不稳 —— 摊拍
    // 书页时页面绕竖轴的旋转让上行与下行反向倾斜，b(x) 的条带回归被短行 /
    // 页码 / 表格污染后会反向放大扭转（真机 p48：无展平斜率离散 0.031 →
    // 行基线场后 0.041，比不做还差；WPS 同页输出仅 0.015）。
    //
    // 方法（Leptonica 文本行去畸变 + Tian & Narasimhan CVPR'11"直接追踪
    // 文本行"思路）：在**行基线场之后的工作灰度**上直接测每条文本行的
    // 斜率 —— Otsu 二值 → 行投影切带 → 每带取逐列墨迹顶端轮廓（中值平滑）
    // → 稳健线性拟合。各行斜率 s(r) 拟合为 s0+s1·r，构成剪切位移场
    // dy = (s0+s1·r)·(x−w/2)，映射进 LineField 参数化（a[j]=(x_j−w/2)·s0，
    // b[j]=(x_j−w/2)·s1，rows=1）后与第一程场组合、复用 [applyLineField]
    // 一次重采样。闸门在 [planDewarp]：斜率离散改善 ≥30% 且曲率不回弹
    // 才采纳，宁可不做也不能做歪。
    // ====================================================================

    /**
     * 测量各行斜率：Otsu 二值 → 行投影切带 → 每带顶端轮廓中值平滑后稳健
     * 线性拟合（OLS 一次 → 残差 MAD 剔除 → 重拟合）。返回 [行中心y, 斜率tan]
     * 列表（与离线 proto_twist.py 的 measure_slopes 同口径 —— 闸门测的必须
     * 是评估量的本身）。
     */
    fun lineSlopes(gray: Mat): List<DoubleArray> {
        val out = ArrayList<DoubleArray>()
        val bw = Mat()
        try {
            Imgproc.threshold(
                gray, bw, 0.0, 255.0,
                Imgproc.THRESH_BINARY_INV + Imgproc.THRESH_OTSU
            )
            val h = bw.rows()
            val w = bw.cols()
            if (h < 16 || w < 64) return out
            val proj = Mat()
            val buf = ByteArray(w)
            try {
                Core.reduce(bw, proj, 1, Core.REDUCE_SUM, org.opencv.core.CvType.CV_32S)
                val thr = max(3.0, w * 0.003) * 255.0
                var y = 0
                while (y < h) {
                    if (proj.get(y, 0)[0] <= thr) { y++; continue }
                    val y0 = y
                    while (y < h && proj.get(y, 0)[0] > thr) y++
                    val bandH = y - y0
                    if (bandH < 8 || bandH > h * 0.10) continue

                    val top = IntArray(w) { -1 }
                    var inkCols = 0
                    for (yy in y0 until y) {
                        bw.get(yy, 0, buf)
                        for (x in 0 until w) {
                            if (buf[x].toInt() != 0 && top[x] < 0) {
                                top[x] = yy - y0
                                inkCols++
                            }
                        }
                    }
                    var x0 = -1
                    var x1 = -1
                    for (x in 0 until w) {
                        if (top[x] >= 0) {
                            if (x0 < 0) x0 = x
                            x1 = x
                        }
                    }
                    if (x0 < 0 || x1 - x0 < w * 0.25 || inkCols < w * 0.30) continue

                    // 先收集中值平滑后的轮廓点，再做两次拟合：
                    // 先 OLS，再按残差 MAD 剔除离群列重拟合
                    val span = x1 - x0
                    val rad = max(2, span / 60)
                    val ptsX = ArrayList<Double>()
                    val ptsV = ArrayList<Double>()
                    val vals = ArrayList<Int>(2 * rad + 1)
                    for (x in x0..x1) {
                        vals.clear()
                        for (d in -rad..rad) {
                            val xx = x + d
                            if (xx in x0..x1 && top[xx] >= 0) vals.add(top[xx])
                        }
                        if (vals.isEmpty()) continue
                        vals.sort()
                        ptsX.add(x.toDouble())
                        ptsV.add(vals[vals.size / 2].toDouble())
                    }
                    if (ptsX.size < 40) continue

                    var slope = 0.0
                    var intercept = 0.0
                    var madResid = java.lang.Double.MAX_VALUE
                    var keep = ptsX.size
                    for (pass in 0..1) {
                        var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0; var cnt = 0
                        for (i in ptsX.indices) {
                            val u = ptsX[i]
                            val v = ptsV[i]
                            if (pass == 1 && abs(v - (slope * u + intercept)) > 3.0 * madResid) continue
                            sx += u; sy += v; sxx += u * u; sxy += u * v; cnt++
                        }
                        val den = cnt * sxx - sx * sx
                        if (cnt < 40 || abs(den) < 1e-9) { keep = 0; break }
                        val k = (cnt * sxy - sx * sy) / den
                        intercept = (sy - k * sx) / cnt
                        if (pass == 0) {
                            // 残差绝对偏差中值（MAD）供第二遍剔除
                            val resids = ArrayList<Double>(ptsX.size)
                            for (i in ptsX.indices) {
                                resids.add(abs(ptsV[i] - (k * ptsX[i] + intercept)))
                            }
                            resids.sort()
                            madResid = resids[resids.size / 2] * 1.4826 + 1e-6
                        }
                        slope = k
                        keep = cnt
                    }
                    if (keep >= 40) out.add(doubleArrayOf((y0 + y) / 2.0, slope))
                }
            } finally {
                proj.release()
            }
        } finally {
            bw.release()
        }
        return out
    }

    /** 梯形扭转残余度量：各行斜率经中值±3MAD 截断后的标准差。行数不足返回 0。 */
    fun lineSlopeSpreadScore(gray: Mat): Double {
        val meas = lineSlopes(gray)
        if (meas.size < 4) return 0.0
        val s = meas.map { it[1] }.sorted()
        val med = s[s.size / 2]
        val devs = s.map { abs(it - med) }.sorted()
        val mad = devs[devs.size / 2] * 1.4826 + 1e-6
        var sum = 0.0
        for (v in s) {
            val c = (v).coerceIn(med - 3 * mad, med + 3 * mad)
            sum += (c - med) * (c - med)
        }
        return kotlin.math.sqrt(sum / s.size)
    }

    /**
     * 梯形扭转剪切场：dy = (s0+s1·clamp(r,rLo,rHi))·(x−w/2)。
     * r 在测得文本行范围外常数延拓，避免无证据区域把限幅预算吃掉。
     */
    data class TwistField(
        val s0: Float,
        val s1: Float,
        val rLo: Float,
        val rHi: Float,
        val workW: Int,
        val workH: Int
    ) {
        /** 给定输出宽度时的最大位移（像素）。 */
        fun maxShift(width: Int): Double {
            val smax = max(abs(s0 + s1 * rLo), abs(s0 + s1 * rHi))
            return smax * width / 2.0
        }
    }

    /**
     * 下半页标定角度表场：s(r)=tan(a(r))，a(r) 由分带角度扫描测得。
     * 只覆盖下半页（上半页近零），线性插值、页底平台延拓；斜率无量纲。
     */
    data class AngleTableField(
        val r: FloatArray,
        val slope: FloatArray,
        val workW: Int,
        val workH: Int
    ) {
        fun maxAbsSlope(): Float {
            var m = 0f
            for (v in slope) m = max(m, abs(v))
            return m
        }
    }

    /** dewarp 两程规划结果。 */
    data class DewarpPlan(
        /** 第一程行基线场（null = 未采纳）。 */
        val field: LineField?,
        /** 第二程梯形扭转剪切场（null = 未采纳）。 */
        val twist: TwistField?,
        val curvBefore: Double,
        val curvAfter: Double,
        val spreadBefore: Double,
        val spreadAfter: Double,
        val twistApplied: Boolean,
        val twistRejected: Boolean,
        /** v1.5.45：第二程用了全页线性梯度场（此时第四程逐行拉直须跳过，避免负作用叠加）。 */
        val fullPageTwist: Boolean = false,
        /** 下半页分带角度表场（单调倾角，单次 remap 与行基线场叠加）。 */
        val angleField: AngleTableField? = null
    )

    /**
     * 两程展平编排（纯 OpenCV，jvmcheck 同步验证）：
     *   第一程 = 行基线场（弯曲，曲率闸门）；
     *   第二程 = 梯形扭转剪切场（残余斜率离散，离散 + 曲率双闸门）。
     * 第二程在第一程结果上测量残余，最终用 [applyLineTwist] 一次重采样应用。
     */
    fun planDewarp(gray: Mat): DewarpPlan {
        val curv0 = lineCurvatureScore(gray)
        var fCur: LineField? = null
        var gCur = gray

        // ---- 第一程：行基线场（弯曲）----
        val f1 = estimateLineField(gray)
        var curvAfter = curv0
        if (f1 != null) {
            val bent = applyLineTwist(gray, f1, null)
            try {
                val curv1 = lineCurvatureScore(bent)
                if (curv0 <= 0.0 || curv1 < curv0 * DW_ACCEPT_CURV_RATIO) {
                    fCur = f1
                    curvAfter = curv1
                    gCur = bent
                }
            } finally {
                if (gCur !== bent) bent.release()
            }
        }

        // ---- 第二程：梯形扭转（剪切）----
        val spread0 = lineSlopeSpreadScore(gCur)
        var spreadAfter = spread0
        var twistApplied = false
        var twistRejected = false
        var fT: TwistField? = null
        var fullPage = false
        var angleApplied: AngleTableField? = null

        // ★ 下半页分带角度表场：先于全页线性场尝试。它只动下半页、按实测
        //   单调倾角表给剪切，比一条直线更贴合物理弯曲；闸门保证 p64 这类
        //   上下反号/底部翻号的 keystone 页不误伤（仍走原全页线性场）。
        val angleRows = estimateAngleBands(gray)
        val angleCandidate = angleTableFromBands(angleRows, gray.cols(), gray.rows())
        if (angleCandidate != null) {
            val spreadA0 = angleBandSpread(angleRows)
            val bentA = applyLineTwist(gray, fCur, null, angleCandidate)
            try {
                val rowsA = estimateAngleBands(bentA)
                val spreadA = angleBandSpread(rowsA)
                val maxA = rowsA.filter { it[0] >= 0.58 && it[0] <= 0.92 }
                    .maxOfOrNull { abs(it[1]) } ?: 99.0
                val curvA = lineCurvatureScore(bentA)
                val curvLimitA = max(
                    curv0 * DW_ACCEPT_CURV_RATIO * DW_TWIST_CURV_FACTOR * 1.6,
                    DW_TWIST_CURV_ABS * 1.6
                )
                // 页底带受页码/页面边缘干扰，单带残差会跳到 ±2.8°；用放宽的
                // 单带上限 + 整体 spread 减半双闸，避免被一个坏带否掉整页。
                if (spreadA < spreadA0 * 0.5 && maxA < 3.2 && curvA <= curvLimitA) {
                    angleApplied = angleCandidate
                    spreadAfter = spreadA
                    curvAfter = curvA
                    twistApplied = true
                    fullPage = true
                } else {
                    twistRejected = true
                }
            } finally {
                if (angleApplied == null) bentA.release()
            }
        }

        // ★ v1.5.45 全页线性梯度场（窄条件）：投影法漏检下半页 + 单字法强扭转 +
        //   上下半页斜率反向，三者同时满足才试。它直接给出跨全页的 s0+s1·r，
        //   不走常规 clamp 常数延拓那一套（那套会把下半页校正砍掉）。
        val fpField = if (angleApplied == null) estimateFullPageTwist(gCur) else null
        if (fpField != null) {
            val bentFp = applyLineTwist(gray, fCur, fpField)
            try {
                val spreadFp = lineSlopeSpreadScore(bentFp)
                val curvFp = lineCurvatureScore(bentFp)
                // 全页剪切场会把投影法行带的二次项轻微抬升（remap 插值副作用，
                // 并非真的把字拉弯），故曲率上限比常规 twist 放宽 1.6×；三重
                // 窄闸门已保证只有 keystone 页走到这里，放宽不会波及其他页。
                val curvLimitFp = max(curv0 * DW_ACCEPT_CURV_RATIO * DW_TWIST_CURV_FACTOR * 1.6,
                    DW_TWIST_CURV_ABS * 1.6)
                // 同样要求 spread 明显改善且曲率不回弹才采纳，避免窄条件误判。
                if (spreadFp < spread0 * DW_TWIST_ACCEPT_RATIO && curvFp <= curvLimitFp) {
                    fT = fpField
                    spreadAfter = spreadFp
                    curvAfter = curvFp
                    twistApplied = true
                    fullPage = true
                } else {
                    twistRejected = true
                }
            } finally {
                if (!twistApplied) bentFp.release()
            }
        } else if (angleApplied == null && spread0 > DW_TWIST_TRIGGER) {
            fT = estimateTwistField(gCur)
            if (fT != null) {
                val bent2 = applyLineTwist(gray, fCur, fT)
                try {
                    val spread1 = lineSlopeSpreadScore(bent2)
                    val curv2 = lineCurvatureScore(bent2)
                    // 曲率上限：不回弹过第一程闸门的 1.4 倍，且绝对值 ≤0.25%
                    val curvLimit = max(curv0 * DW_ACCEPT_CURV_RATIO * DW_TWIST_CURV_FACTOR,
                        DW_TWIST_CURV_ABS)
                    if (spread1 < spread0 * DW_TWIST_ACCEPT_RATIO && curv2 <= curvLimit) {
                        spreadAfter = spread1
                        curvAfter = curv2
                        twistApplied = true

                        // ---- 第二程扭转残差补偿（v1.5.33）----
                        // 单程剪切在"上下两块文字倾角相反且差距大"的页上会欠矫：
                        // 首程 s(r) 的 MAD 稳健拟合被多数下行拉向中位，强扭转的上行
                        // 权重不足（真机 p60：首程后 spread 0.021→0.013，上行仍
                        // 残留 +1.4°，WPS 同页 ~0°）。剪切场可线性叠加（s=s_a+s_b），
                        // 故在已矫结果上再测一次残差、累加到同一 TwistField，仍是
                        // 一次 remap。仅当残差仍超触发阈值且二次确实收敛（spread
                        // 继续下降、曲率不回弹）才采纳；p48/p58 首程已收敛则不触发。
                        if (spread1 > DW_TWIST_TRIGGER) {
                            val fT2 = estimateTwistField(bent2)
                            if (fT2 != null) {
                                val merged = TwistField(
                                    fT.s0 + fT2.s0, fT.s1 + fT2.s1,
                                    minOf(fT.rLo, fT2.rLo), maxOf(fT.rHi, fT2.rHi),
                                    fT.workW, fT.workH
                                )
                                val bent3 = applyLineTwist(gray, fCur, merged)
                                try {
                                    val spread2 = lineSlopeSpreadScore(bent3)
                                    val curv3 = lineCurvatureScore(bent3)
                                    if (spread2 < spread1 && curv3 <= curvLimit &&
                                        merged.maxShift(fT.workW) <= fT.workH * DW_TWIST_MAX_SHIFT_RATIO
                                    ) {
                                        fT = merged
                                        spreadAfter = spread2
                                        curvAfter = curv3
                                    }
                                } finally {
                                    bent3.release()
                                }
                            }
                        }
                    } else {
                        twistRejected = true
                        fT = null
                    }
                } finally {
                    if (!twistApplied) bent2.release()
                }
            }
        }
        if (gCur !== gray) gCur.release()
        return DewarpPlan(fCur, fT, curv0, curvAfter, spread0, spreadAfter,
            twistApplied, twistRejected, fullPage, angleApplied)
    }

    /**
     * 估计梯形扭转剪切场：各行斜率 s(r) 稳健拟合 s0+s1·r。
     * ★ r 在测得行范围外做**常数延拓**（clamp 到 [rLo,rHi]）而非线性外推：
     *   文本行只覆盖页面局部时（真机 p48 行仅到 r=0.64），线性外推会把
     *   无证据区域的剪切放大到 |s1|·Δr 的数倍，maxShift 被限幅砍半
     *   （实测增益 0.478），矫正强度不足导致闸门拒绝；clamp 后 p48 全强度
     *   矫正，斜率离散 0.036→0.007。行数不足 / 扭转不显著 / 超出限幅时返回 null。
     */
    fun estimateTwistField(gray: Mat): TwistField? {
        val h = gray.rows()
        val w = gray.cols()
        if (h < 60 || w < 60) return null
        val meas = lineSlopes(gray)
        if (meas.size < 4) return null
        // 行斜率跨行截断（中值±3MAD），拟合自变量取归一化行位置
        val slopes = meas.map { it[1] }.sorted()
        val med = slopes[slopes.size / 2]
        val mad = meas.map { abs(it[1] - med) }.sorted()[meas.size / 2] * 1.4826 + 1e-6
        var s0 = 0.0
        var s1 = 0.0
        var cnt = 0
        var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
        var rMin = 1.0
        var rMax = 0.0
        for ((yMid, k) in meas) {
            val kk = k.coerceIn(med - 3 * mad, med + 3 * mad)
            val r = if (h > 1) yMid / (h - 1).toDouble() else 0.0
            if (r < rMin) rMin = r
            if (r > rMax) rMax = r
            sx += r; sy += kk; sxx += r * r; sxy += r * kk; cnt++
        }
        if (cnt >= 4) {
            val den = cnt * sxx - sx * sx
            if (abs(den) > 1e-9) {
                s1 = (cnt * sxy - sx * sy) / den
                s0 = (sy - s1 * sx) / cnt
            }
        }
        // 常数延拓边界：测得行范围 ±0.05，clamp 进 [0,1]
        val rLo = max(0.0, rMin - DW_TWIST_R_MARGIN).coerceAtMost(1.0)
        val rHi = min(1.0, rMax + DW_TWIST_R_MARGIN).coerceAtLeast(0.0)
        if (rHi <= rLo) return null
        // 限幅：clamp 域两端剪切最陡 → 全场最大位移 = smax·w/2 ≤ h·DW_TWIST_MAX_SHIFT_RATIO。
        // 超出按比例整体缩小（保持剪切形状），缩完仍 <1px 说明扭转无实义。
        val smax = max(abs(s0 + s1 * rLo), abs(s0 + s1 * rHi))
        var maxShift = smax * w / 2.0
        val lim = max(2.0, h * DW_TWIST_MAX_SHIFT_RATIO)
        if (maxShift > lim) {
            val gain = lim / maxShift
            s0 *= gain
            s1 *= gain
            maxShift = lim
        }
        if (maxShift < 1.0 || abs(s1) * w / 2.0 < 0.5) return null
        return TwistField(
            s0.toFloat(), s1.toFloat(),
            rLo.toFloat(), rHi.toFloat(), w, h
        )
    }

    /**
     * 单字连通域行斜率测量（全页）。与投影法 [lineSlopes] 互补：投影法把整行
     * 墨迹连成带，表格/图表区行厚 >10%H 被跳过；单字法逐个取近方形字块，
     * 按 y 聚类成行，能在下半页图表区也测到字行斜率。
     * 返回 [行中心 y 归一, 斜率] 列表；Otsu 掩膜，字块宽高比 0.35~3.0、
     * 高 5~30px（工作图尺度）、行内跨度 ≥0.32W、每行 ≥8 字。
     */
    fun glyphSlopesK(gray: Mat): List<DoubleArray> {
        val out = ArrayList<DoubleArray>()
        val h = gray.rows()
        val w = gray.cols()
        if (h < 60 || w < 60) return out
        val bw = Mat()
        try {
            Imgproc.threshold(
                gray, bw, 0.0, 255.0,
                Imgproc.THRESH_BINARY_INV + Imgproc.THRESH_OTSU
            )
            val labels = Mat()
            val stats = Mat()
            val cents = Mat()
            val n = Imgproc.connectedComponentsWithStats(bw, labels, stats, cents)
            val gx = ArrayList<Double>()
            val gy = ArrayList<Double>()
            for (i in 1 until n) {
                val x = stats.get(i, 0)[0]
                val y = stats.get(i, 1)[0]
                val bwI = stats.get(i, 2)[0]
                val bh = stats.get(i, 3)[0]
                val area = stats.get(i, 4)[0]
                if (bh <= 0.0) continue
                val ar = bwI / bh
                if (area < 8.0 || ar < 0.35 || ar > 3.0) continue
                if (bh < 5.0 || bh > 30.0) continue
                if (y <= h * 0.05 || y + bh >= h * 0.98) continue
                gx.add(cents.get(i, 0)[0])
                gy.add(cents.get(i, 1)[0])
            }
            if (gx.size < 20) return out
            val order = gy.indices.sortedBy { gy[it] }
            val xs = DoubleArray(gx.size) { gx[order[it]] }
            val ys = DoubleArray(gy.size) { gy[order[it]] }
            // 按 y 聚类成行：相邻字中心 y 差 >8px 断行
            val groups = ArrayList<IntArray>()
            var start = 0
            for (k in 1 until ys.size) {
                if (ys[k] - ys[k - 1] > 8.0) {
                    groups.add(IntArray(k - start) { start + it })
                    start = k
                }
            }
            groups.add(IntArray(ys.size - start) { start + it })
            for (g in groups) {
                if (g.size < 8) continue
                var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
                var xmin = Double.MAX_VALUE; var xmax = -Double.MAX_VALUE
                for (idx in g) {
                    val xv = xs[idx]; val yv = ys[idx]
                    sx += xv; sy += yv; sxx += xv * xv; sxy += xv * yv
                    if (xv < xmin) xmin = xv
                    if (xv > xmax) xmax = xv
                }
                if (xmax - xmin < w * 0.32) continue
                val den = g.size * sxx - sx * sx
                if (abs(den) < 1e-9) continue
                val k = (g.size * sxy - sx * sy) / den
                val yMid = sy / g.size
                out.add(doubleArrayOf(yMid / (h - 1).toDouble(), k))
            }
        } finally {
            bw.release()
        }
        return out
    }

    /**
     * 全页线性梯度场估计（三重窄闸门）。满足全部条件才返回全页场：
     *   1) 投影法 rMax 与单字法 rMax 落差 ≥ [FPG_MIN_RGAP]（投影法漏检下半页）；
     *   2) 单字全页梯度 |s1| ≥ [FPG_MIN_GRAD]（真实强扭转，非噪声）；
     *   3) 上/下半页斜率符号相反且各自幅值 ≥ [FPG_MIN_HALF_SLOPE]（keystone）。
     * 限幅到 [FPG_MAX_SHIFT_RATIO]·H；否则返回 null（走常规 twist / 不动）。
     */
    fun estimateFullPageTwist(gray: Mat): TwistField? {
        val h = gray.rows()
        val w = gray.cols()
        if (h < 60 || w < 60) return null
        val projMeas = lineSlopes(gray)
        if (projMeas.size < 4) return null
        // lineSlopes 的 y 是像素坐标，glyphSlopesK 是归一化；统一到归一化域。
        val projRMax = projMeas.maxOf { it[0] } / (h - 1).toDouble()
        val glyph = glyphSlopesK(gray)
        if (glyph.size < 8) return null
        val glyphRMax = glyph.maxOf { it[0] }
        val gap = glyphRMax - projRMax
        if (gap < FPG_MIN_RGAP) return null
        // 全页稳健线性拟合：先剔除 |s|>0.5 的表格/图块异常行
        val good = glyph.filter { abs(it[1]) < 0.5 }
        if (good.size < 8) return null
        var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
        for (m in good) {
            val r = m[0]; val s = m[1]
            sx += r; sy += s; sxx += r * r; sxy += r * s
        }
        val den = good.size * sxx - sx * sx
        if (abs(den) < 1e-9) return null
        var s1 = (good.size * sxy - sx * sy) / den
        var s0 = (sy - s1 * sx) / good.size
        if (abs(s1) < FPG_MIN_GRAD) return null
        val upper = good.filter { it[0] < 0.5 }.map { it[1] }
        val lowerPts = good.filter { it[0] > 0.6 }
        if (upper.isEmpty() || lowerPts.isEmpty()) return null
        val medUpper = medianOf(upper.toDoubleArray())
        val lowerSlopes = lowerPts.map { it[1] }
        val medLower = medianOf(lowerSlopes.toDoubleArray())
        if (abs(medUpper) < FPG_MIN_HALF_SLOPE || abs(medLower) < FPG_MIN_HALF_SLOPE) return null
        if ((medUpper > 0) == (medLower > 0)) return null
        // ---- 全页场整体增益（v1.5.45c，借鉴 Kil2017 GCS 的低维参数化）----
        // v1.5.45b 只放大 s1、保留 s0，离线行带真值实测是错的：
        //   上半页 +0.0162 → +0.0180（反而恶化），下半页 -0.0326 → +0.0084（过矫）。
        // 根因：OLS 拟合出的 s0/s1 是一对耦合参数，只动其中一个会破坏整页斜率分布。
        // 开源经典算法（page_dewarp cubic sheet / Kil2017 GCS）都用低维参数整体
        // 优化，不做单参数手改。这里照此改为 s0/s1 同倍放大。
        // 行带真值扫描：gain=1.4 → up+0.0006/dn-0.0043；1.6 → -0.0001/-0.0014；
        // 1.8 → -0.0019/+0.0033。故取 1.6 为上限。反推公式在表格离群点下会
        // 高估（|medLower|=0.060 → 7.5×），靠上限夹到 1.6。
        val dnAbs = abs(medLower)
        if (dnAbs >= FPG_MIN_UNDERFIX) {
            var gain = dnAbs / FPG_TARGET_SLOPE
            if (gain > FPG_MAX_GAIN) gain = FPG_MAX_GAIN
            s0 *= gain
            s1 *= gain
        }
        // 限幅：最大位移 = max|s0+s1·r|·w/2 ≤ FPG_MAX_SHIFT_RATIO·h
        var smax = 0.0
        for (r in listOf(0.0, 1.0)) smax = max(smax, abs(s0 + s1 * r))
        val lim = FPG_MAX_SHIFT_RATIO * h
        val maxShift = smax * w / 2.0
        if (maxShift > lim) {
            val g = lim / maxShift
            s0 *= g; s1 *= g
        }
        if (abs(s1) * w / 2.0 < 1.0) return null
        return TwistField(
            s0.toFloat(), s1.toFloat(),
            0.0f, 1.0f, w, h
        )
    }

    /**
     * 分带角度扫描：旋转 ROI 使水平投影方差最大，返回 [r, 角度(度), 方差, 墨占比]。
     * 角度>0 表示行向右下倾斜（与 remap 源坐标 dy 同号）。
     * ★ v1.5.46：直接在原始 ROI 上测角，不再降采样到 240×60——该各向异性
     *   缩放会把斜率系统性放大 ~1.3 倍，导致角度表过矫翻号。
     */
    fun estimateAngleBands(gray: Mat): List<DoubleArray> {
        val out = ArrayList<DoubleArray>()
        val h = gray.rows()
        val w = gray.cols()
        if (h < 300 || w < 200) return out
        val bandH = max(40, kotlin.math.round(h * 0.10).toInt())
        val stepH = max(20, kotlin.math.round(h * 0.05).toInt())
        val x0 = (w * 0.05).toInt()
        val x1 = (w * 0.95).toInt()
        val proj = Mat()
        val rot = Mat()
        val mean = Mat()
        val std = Mat()
        var y0 = (h * 0.15).toInt()
        while (y0 + bandH <= h) {
            val roi = gray.submat(y0, y0 + bandH, x0, x1)
            val sw = roi.cols()
            val sh = roi.rows()
            val bw = Mat()
            try {
                // ★ v1.5.46：不再把 ROI 压到 240×60。该各向异性缩放（x 缩 ~0.376、
                //   y 缩 0.5）会把行斜率系统性放大 ~1.3 倍，角度表据此施加后下半页
                //   翻号过矫（端侧实测 V4 残差 −1.2°，真值应≈0）。直接在原始 ROI 上
                //   测角，端侧口径残差降到 ±0.4°、median 0.30°（报告 7.4 要求<0.5°）。
                Imgproc.threshold(
                    roi, bw, 0.0, 255.0,
                    Imgproc.THRESH_BINARY_INV + Imgproc.THRESH_OTSU
                )
                val ink = Core.countNonZero(bw).toDouble() / (bw.rows() * bw.cols()).toDouble()
                if (ink >= 0.008 && ink <= 0.55) {
                    var bestScore = -1.0
                    var bestAng = 0.0
                    for (ia in -60..60) {
                        val ang = ia * 0.1
                        val m = Imgproc.getRotationMatrix2D(
                            Point(sw / 2.0, sh / 2.0), ang, 1.0
                        )
                        Imgproc.warpAffine(
                            bw, rot, m, Size(sw.toDouble(), sh.toDouble()),
                            Imgproc.INTER_NEAREST, 0, Scalar(0.0)
                        )
                        Core.reduce(rot, proj, 1, Core.REDUCE_AVG, org.opencv.core.CvType.CV_64F)
                        val buf = DoubleArray(proj.rows())
                        proj.get(0, 0, buf)
                        var sum = 0.0
                        for (v in buf) sum += v
                        val mu = sum / buf.size
                        var sq2 = 0.0
                        for (v in buf) sq2 += (v - mu) * (v - mu)
                        val score = kotlin.math.sqrt(sq2 / buf.size)
                        if (score > bestScore) {
                            bestScore = score
                            bestAng = ang
                        }
                    }
                    val r = (y0 + bandH / 2.0) / (h - 1).toDouble()
                    out.add(doubleArrayOf(r, bestAng, bestScore, ink))
                }
            } finally {
                bw.release()
                roi.release()
            }
            y0 += stepH
        }
        proj.release(); rot.release(); mean.release(); std.release()
        return out
    }

    /** 下半页角度离散（MAD），用于角度表场的采纳闸门。 */
    fun angleBandSpread(rows: List<DoubleArray>): Double {
        val a = rows.filter { it[0] >= 0.58 && it[0] <= 0.92 && abs(it[1]) < 12.0 }
            .map { it[1] }.toDoubleArray()
        if (a.size < 3) return 99.0
        val med = medianOf(a)
        var s = 0.0
        for (v in a) s += abs(v - med)
        return s / a.size
    }

    /**
     * 由分带角度表生成下半页单调倾角场。满足全部闸门才返回：
     * 上半页近零、下半页同号且单调增强、无明显符号翻转、幅度≥1.5°。
     * 这套闸门专门避开 p64 那种"上正下负再翻正"的 keystone 页（走原全页线性场）。
     */
    fun angleTableFromBands(rows: List<DoubleArray>, w: Int, h: Int): AngleTableField? {
        if (rows.size < 6) return null
        // 上半页最多容忍 2 个孤立乱角带，且不得同号连续（真机 p2 的 r=0.20/0.25/0.30
        // 是 -3/-3.4/+6 混合乱角；keystone 页上半页连续同号 ±1~5°，在这里被挡住）。
        val upperSig = rows.filter { it[0] < 0.5 && abs(it[1]) >= 1.0 }
            .map { if (it[1] > 0) 1.0 else -1.0 }
        if (upperSig.size > 3 || (upperSig.size >= 2 && upperSig.all { it == upperSig[0] })) return null
        val medScore = medianOf(rows.map { it[2] }.toDoubleArray())
        val low = rows.filter {
            it[0] >= 0.58 && it[0] <= 0.92 && it[2] > medScore * 0.45 && it[3] < 0.28
        }
        if (low.size < 4) return null
        val sig = low.filter { abs(it[1]) >= 1.0 }
        if (sig.size < 3) return null
        val sign = if (sig[0][1] > 0) 1.0 else -1.0
        for (b in sig) if ((if (b[1] > 0) 1.0 else -1.0) != sign) return null
        for (i in 1 until low.size) {
            val a = low[i - 1][1]; val b = low[i][1]
            if (abs(a) >= 1.0 && abs(b) >= 1.0 &&
                (if (a > 0) 1.0 else -1.0) != (if (b > 0) 1.0 else -1.0)
            ) return null
        }
        if (low.maxOf { abs(it[1]) } < 1.5) return null
        val n3 = max(2, low.size / 3)
        fun meanAbs(list: List<DoubleArray>): Double = list.map { abs(it[1]) }.average()
        if (meanAbs(low.takeLast(n3)) < meanAbs(low.take(n3)) + 0.8) return null
        // 实测值 + 保序回归：下半页倾角物理上单调增强，相邻下降是测量噪声，
        // 合并成平台既不右移峰值（中值滤波的毛病）也不过冲。
        val angles = DoubleArray(low.size) { low[it][1] }
        var ii = 0
        while (ii < angles.size - 1) {
            if (angles[ii] > angles[ii + 1]) {
                var jj = ii + 1
                var acc = angles[ii] + angles[ii + 1]
                var cnt = 2
                while (jj < angles.size - 1 && acc / cnt > angles[jj + 1]) {
                    jj++
                    acc += angles[jj]
                    cnt++
                }
                val avg = acc / cnt
                for (k in ii..jj) angles[k] = avg
                ii = 0
            } else ii++
        }
        val rs = DoubleArray(angles.size + 2)
        val ss = DoubleArray(angles.size + 2)
        rs[0] = 0.52; ss[0] = 0.0
        for (i in angles.indices) {
            rs[i + 1] = low[i][0]
            ss[i + 1] = kotlin.math.tan(angles[i] * Math.PI / 180.0)
        }
        rs[rs.size - 1] = 1.0
        ss[ss.size - 1] = ss[ss.size - 2]
        return AngleTableField(
            FloatArray(rs.size) { rs[it].toFloat() },
            FloatArray(ss.size) { ss[it].toFloat() },
            w, h
        )
    }

    /**
     * 行基线场 + 梯形扭转场 + 下半页角度表场的组合重采样（单次 remap）：
     *   dy(x,y) = a(x)+b(x)·r·rows + (x−w/2)·(s0+s1·clamp(r, rLo, rHi) + sTable(r))。
     * 斜率无量纲、r 归一化，三场可直接在任何尺度上组合并一次重采样。
     * 任一场为 null 则忽略；分块构造 remap 表（与 applyLineField 同款）。
     */
    fun applyLineTwist(
        src: Mat, f: LineField?, t: TwistField?, a: AngleTableField? = null
    ): Mat {
        val h = src.rows()
        val w = src.cols()
        val out = Mat()
        if (h == 0 || w == 0 || (f == null && t == null && a == null)) return out
        val s = if (f != null) (w.toDouble() / f.workW + h.toDouble() / f.workH) / 2.0 else 0.0
        val ax = if (f != null) FloatArray(w) else null
        val bx = if (f != null) FloatArray(w) else null
        var maxAbs = 0.0
        if (f != null && ax != null && bx != null) {
            for (x in 0 until w) {
                val p = x.toDouble() / w * f.strips - 0.5
                var j0 = kotlin.math.floor(p).toInt()
                if (j0 < 0) j0 = 0
                if (j0 > f.strips - 1) j0 = f.strips - 1
                val j1 = min(f.strips - 1, j0 + 1)
                val tt = (p - j0).coerceIn(0.0, 1.0)
                ax[x] = ((f.a[j0] * (1 - tt) + f.a[j1] * tt) * s).toFloat()
                bx[x] = ((f.b[j0] * (1 - tt) + f.b[j1] * tt) * s).toFloat()
                maxAbs = max(maxAbs, abs(ax[x].toDouble()) + abs(bx[x].toDouble()) * (f.strips - 1))
            }
        }
        if (t != null) {
            maxAbs += (abs(t.s0.toDouble()) + abs(t.s1.toDouble())) * w / 2.0
        }
        if (a != null) maxAbs += a.maxAbsSlope().toDouble() * w / 2.0
        val pad = min(h / 2, kotlin.math.ceil(maxAbs).toInt() + 4)
        val chunk = min(h, 1024)
        val cap = min(h, chunk + 2 * pad)
        val parts = ArrayList<Mat>()
        val mapX = Mat(cap, w, org.opencv.core.CvType.CV_32F)
        val mapY = Mat(cap, w, org.opencv.core.CvType.CV_32F)
        val xRow = FloatArray(w) { it.toFloat() }
        val yRow = FloatArray(w)
        try {
            var y0 = 0
            while (y0 < h) {
                val rows = min(chunk, h - y0)
                val sy0 = max(0, y0 - pad)
                val sy1 = min(h, y0 + rows + pad)
                val sh = sy1 - sy0
                for (yy in 0 until sh) {
                    val y = sy0 + yy
                    val r = if (h > 1) y.toDouble() / (h - 1) else 0.0
                    val ri = if (f != null) (r * f.rows).toFloat() else 0f
                    val rc = if (t != null) r.coerceIn(t.rLo.toDouble(), t.rHi.toDouble()) else 0.0
                    val ts = if (t != null) t.s0 + t.s1 * rc.toFloat() else 0f
                    var ta = 0f
                    if (a != null && a.r.size >= 2) {
                        if (r <= a.r[0]) ta = a.slope[0]
                        else if (r >= a.r[a.r.size - 1]) ta = a.slope[a.slope.size - 1]
                        else {
                            var k = 1
                            while (k < a.r.size && a.r[k] < r) k++
                            val f01 = ((r - a.r[k - 1]) / (a.r[k] - a.r[k - 1])).toFloat()
                            ta = a.slope[k - 1] + (a.slope[k] - a.slope[k - 1]) * f01
                        }
                    }
                    val shear = ts + ta
                    for (x in 0 until w) {
                        var ty = y + (ax?.get(x) ?: 0f) + (bx?.get(x) ?: 0f) * ri +
                            shear * (x - w / 2.0).toFloat()
                        if (ty < 0f) ty = 0f
                        if (ty > (h - 1).toFloat()) ty = (h - 1).toFloat()
                        yRow[x] = ty - sy0
                    }
                    mapX.put(yy, 0, xRow)
                    mapY.put(yy, 0, yRow)
                }
                val srcPart = src.submat(sy0, sy1, 0, w)
                val mx = if (sh == cap) mapX else mapX.submat(0, sh, 0, w)
                val my = if (sh == cap) mapY else mapY.submat(0, sh, 0, w)
                val part = Mat()
                try {
                    Imgproc.remap(
                        srcPart, part, mx, my,
                        Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE,
                        Scalar(255.0, 255.0, 255.0, 255.0)
                    )
                    val inner = part.submat(y0 - sy0, y0 - sy0 + rows, 0, w)
                    parts.add(inner.clone())
                    inner.release()
                } finally {
                    part.release()
                    srcPart.release()
                }
                y0 += rows
            }
            Core.vconcat(parts, out)
            return out
        } finally {
            for (p in parts) p.release()
            mapX.release(); mapY.release()
        }
    }

    // ====================================================================
    // P3 残余曲率细展平（v1.5.41 起）。
    //
    // 为什么要第三程：两程展平的行基线场 dy=a(x)+b(x)·r 只是一条**斜平面**，
    // 描述不了"行中段相对两端下凹量随 y 二次变化"的柱面卷曲。翻拍摊开的书页
    // 下半页（尤其靠近书脊的正文/注释）残余曲率可达 2%~3%（WPS 同页 <0.2%）。
    // 直接把曲率 Gandhi 式加大又会拉坏表格/字（真机验证：曲率闸门虽"改善"，
    // 字符出现重影断裂）。故第三程：
    //   1) 用可切分长带的行带估计（splitLongBandsK）让测量覆盖下半页；
    //   2) 逐行测顶端轮廓的二次下凹量 c(y)，剔除离群后做三次稳健拟合；
    //   3) dy = -c(y)·(1-u²) 逐列重采样（u = 正文列归一化横坐标）；
    //   4) 双闸门：综合曲率改善 ≥20% 且上半页不恶化 >30%、最大位移 <2%H
    //      才采纳，否则原样返回 —— 宁可不做也不能做歪。
    // ====================================================================

    /**
     * 可切分长带的行带估计：先按绝对阈值找连续块，块高 > [maxFrac]·H 时用
     * 局部谷值二次切分。返回 [y0,y1) 列表。与普通 rowBands 的区别：弯曲页
     * 下半页文字投影连成一片（实测 642px），rowBands 的 ≤10%H 上限会整块丢弃，
     * 使曲率测量只看见上半页。
     */
    fun splitLongBandsK(ink: Mat, maxFrac: Double = 0.10, valleyRel: Double = 0.45): List<IntArray> {
        val h = ink.rows()
        val w = ink.cols()
        if (h < 8 || w < 8) return emptyList()
        val proj = Mat()
        val out = ArrayList<IntArray>()
        try {
            Core.reduce(ink, proj, 1, Core.REDUCE_SUM, org.opencv.core.CvType.CV_64F)
            // 5 点纵向平滑（等效 Python  GaussianBlur(1,9)）
            val sm = DoubleArray(h)
            for (y in 0 until h) {
                var s = 0.0
                var n = 0
                for (d in -2..2) {
                    val yy = y + d
                    if (yy in 0 until h) { s += proj.get(yy, 0)[0]; n++ }
                }
                sm[y] = s / n
            }
            val thr = max(4.0, w * 0.012)
            val maxLen = h * maxFrac
            var y = 0
            while (y < h) {
                if (sm[y] > thr) {
                    val y0 = y
                    while (y < h && sm[y] > thr) y++
                    val y1 = y
                    if (y1 - y0 <= maxLen) {
                        out.add(intArrayOf(y0, y1))
                    } else {
                        val sum = (y0 until y1).sumOf { sm[it] }
                        val vthr = sum / (y1 - y0) * valleyRel
                        val cut = ArrayList<Int>()
                        cut.add(y0)
                        for (yy in y0 + 3 until y1 - 3) {
                            if (sm[yy] <= vthr && sm[yy] <= sm[yy - 2] && sm[yy] <= sm[yy + 2] &&
                                yy - cut[cut.size - 1] >= 6
                            ) cut.add(yy)
                        }
                        cut.add(y1)
                        for (i in 0 until cut.size - 1) {
                            val a = cut[i]
                            val b = cut[i + 1]
                            if (b - a >= 6) out.add(intArrayOf(a, b))
                        }
                    }
                } else {
                    y++
                }
            }
        } finally {
            proj.release()
        }
        return out
    }

    /**
     * 逐行测中段下凹量：对每个行带取墨迹顶端轮廓，中值平滑后在正文列范围内
     * 二次拟合，返回 [行中心y, 二次系数cpx, x0, x1]。c>0 表示中段下凹。
     */
    fun rowCurvatureProfileK(gray: Mat, bands: List<IntArray>, range: IntArray): Array<DoubleArray> {
        val bw = Mat()
        val out = ArrayList<DoubleArray>()
        try {
            Imgproc.threshold(
                gray, bw, 0.0, 255.0,
                Imgproc.THRESH_BINARY_INV + Imgproc.THRESH_OTSU
            )
            val h = bw.rows()
            val w = bw.cols()
            val buf = ByteArray(w)
            for (b in bands) {
                val y0 = b[0]
                val y1 = b[1]
                val bh = y1 - y0
                if (bh < 8) continue
                val top = IntArray(w) { -1 }
                for (yy in y0 until y1) {
                    bw.get(yy, 0, buf)
                    for (x in 0 until w) {
                        if (buf[x].toInt() != 0 && top[x] < 0) top[x] = yy - y0
                    }
                }
                var xa = -1
                var xb = -1
                for (x in 0 until w) {
                    if (top[x] >= 0) { if (xa < 0) xa = x; xb = x }
                }
                if (xa < 0 || xb - xa < w * 0.30) continue
                val cx0 = maxOf(xa, range[0])
                val cx1 = minOf(xb, range[1])
                if (cx1 - cx0 < w * 0.20) continue
                val rad = max(1, (cx1 - cx0) / 60)
                var sx = 0.0; var sxx = 0.0; var sxxx = 0.0; var sxxxx = 0.0
                var sy = 0.0; var sxy = 0.0; var sxxy = 0.0
                var cnt = 0
                for (x in cx0..cx1) {
                    val vals = ArrayList<Int>(2 * rad + 1)
                    for (d in -rad..rad) {
                        val xx = x + d
                        if (xx in xa..xb && top[xx] >= 0) vals.add(top[xx])
                    }
                    if (vals.isEmpty()) continue
                    vals.sort()
                    val v = vals[vals.size / 2].toDouble()
                    val u = (x - (cx0 + cx1) / 2.0) / ((cx1 - cx0) / 2.0)
                    val u2 = u * u
                    sx += u; sxx += u2; sxxx += u2 * u; sxxxx += u2 * u2
                    sy += v; sxy += u * v; sxxy += u2 * v
                    cnt++
                }
                if (cnt < 30) continue
                // 正规方程解 c0+c1·u+c2·u²（3x3 高斯消元）
                val m = arrayOf(
                    doubleArrayOf(cnt.toDouble(), sx, sxx, sy),
                    doubleArrayOf(sx, sxx, sxxx, sxy),
                    doubleArrayOf(sxx, sxxx, sxxxx, sxxy)
                )
                if (!gaussSolve3(m)) continue
                out.add(doubleArrayOf((y0 + y1) / 2.0, m[2][3], cx0.toDouble(), cx1.toDouble()))
            }
        } finally {
            bw.release()
        }
        return out.toTypedArray()
    }

    /**
     * 与 [rowCurvatureProfileK] 测量口径完全相同，但使用调用方传入的固定行带。
     * 闸门必须用它比较 before/after：若两边各自自动切分，场把行拉平后行带集合
     * 会变化（实测 33→34），曲率统计口径随之改变，会把视觉上有效的场误判为恶化。
     */
    fun rowCurvatureFixedK(gray: Mat, bands: List<IntArray>, range: IntArray): Array<DoubleArray> {
        val bw = Mat()
        val out = ArrayList<DoubleArray>()
        try {
            Imgproc.threshold(
                gray, bw, 0.0, 255.0,
                Imgproc.THRESH_BINARY_INV + Imgproc.THRESH_OTSU
            )
            val w = bw.cols()
            val buf = ByteArray(w)
            for (b in bands) {
                val y0 = b[0]
                val y1 = b[1]
                if (y1 - y0 < 8) continue
                val top = IntArray(w) { -1 }
                for (yy in y0 until y1) {
                    bw.get(yy, 0, buf)
                    for (x in 0 until w) {
                        if (buf[x].toInt() != 0 && top[x] < 0) top[x] = yy - y0
                    }
                }
                var xa = -1
                var xb = -1
                for (x in 0 until w) {
                    if (top[x] >= 0) { if (xa < 0) xa = x; xb = x }
                }
                if (xa < 0 || xb - xa < w * 0.30) continue
                val cx0 = maxOf(xa, range[0])
                val cx1 = minOf(xb, range[1])
                if (cx1 - cx0 < w * 0.20) continue
                val rad = max(1, (cx1 - cx0) / 60)
                var sx = 0.0; var sxx = 0.0; var sxxx = 0.0; var sxxxx = 0.0
                var sy = 0.0; var sxy = 0.0; var sxxy = 0.0
                var cnt = 0
                for (x in cx0..cx1) {
                    val vals = ArrayList<Int>(2 * rad + 1)
                    for (d in -rad..rad) {
                        val xx = x + d
                        if (xx in xa..xb && top[xx] >= 0) vals.add(top[xx])
                    }
                    if (vals.isEmpty()) continue
                    vals.sort()
                    val v = vals[vals.size / 2].toDouble()
                    val u = (x - (cx0 + cx1) / 2.0) / ((cx1 - cx0) / 2.0)
                    val u2 = u * u
                    sx += u; sxx += u2; sxxx += u2 * u; sxxxx += u2 * u2
                    sy += v; sxy += u * v; sxxy += u2 * v
                    cnt++
                }
                if (cnt < 30) continue
                val m = arrayOf(
                    doubleArrayOf(cnt.toDouble(), sx, sxx, sy),
                    doubleArrayOf(sx, sxx, sxxx, sxy),
                    doubleArrayOf(sxx, sxxx, sxxxx, sxxy)
                )
                if (!gaussSolve3(m)) continue
                out.add(doubleArrayOf((y0 + y1) / 2.0, m[2][3], cx0.toDouble(), cx1.toDouble()))
            }
        } finally {
            bw.release()
        }
        return out.toTypedArray()
    }

    /** 3x3 高斯消元（原地解 m[i][3]）。 */
    private fun gaussSolve3(m: Array<DoubleArray>): Boolean {
        for (col in 0..2) {
            var piv = col
            for (r in col + 1..2) if (abs(m[r][col]) > abs(m[piv][col])) piv = r
            if (abs(m[piv][col]) < 1e-9) return false
            if (piv != col) {
                val t = m[piv]; m[piv] = m[col]; m[col] = t
            }
            for (r in col + 1..2) {
                val f = m[r][col] / m[col][col]
                for (c in col..3) m[r][c] -= f * m[col][c]
            }
        }
        for (r in 2 downTo 0) {
            var v = m[r][3]
            for (c in r + 1..2) v -= m[r][c] * m[c][3]
            m[r][3] = v / m[r][r]
        }
        return true
    }

    /** 三次最小二乘拟合 y=p0+p1·x+p2·x²+p3·x³，返回系数。点数不足返回 null。 */
    fun polyfit3K(xs: DoubleArray, ys: DoubleArray): DoubleArray? {
        if (xs.size < 6 || xs.size != ys.size) return null
        val m = Array(4) { DoubleArray(5) }
        for (i in xs.indices) {
            val x = xs[i]
            val y = ys[i]
            val pw = doubleArrayOf(1.0, x, x * x, x * x * x)
            for (a in 0..3) {
                for (b in 0..3) m[a][b] += pw[a] * pw[b]
                m[a][4] += pw[a] * y
            }
        }
        // 4x4 高斯消元
        for (col in 0..3) {
            var piv = col
            for (r in col + 1..3) if (abs(m[r][col]) > abs(m[piv][col])) piv = r
            if (abs(m[piv][col]) < 1e-9) return null
            if (piv != col) { val t = m[piv]; m[piv] = m[col]; m[col] = t }
            for (r in col + 1..3) {
                val f = m[r][col] / m[col][col]
                for (c in col..4) m[r][c] -= f * m[col][c]
            }
        }
        val co = DoubleArray(4)
        for (r in 3 downTo 0) {
            var v = m[r][4]
            for (c in r + 1..3) v -= m[r][c] * co[c]
            co[r] = v / m[r][r]
        }
        return co
    }

    /** 曲率综合度量：上/下半页 |c|/w 的中位。返回 [上, 下, 上行数, 下行数]。 */
    fun curvatureSplitK(prof: Array<DoubleArray>, h: Int, w: Int): DoubleArray {
        val up = ArrayList<Double>()
        val lo = ArrayList<Double>()
        for (p in prof) {
            val v = abs(p[1]) / w
            if (p[0] < h / 2.0) up.add(v) else lo.add(v)
        }
        up.sort(); lo.sort()
        return doubleArrayOf(
            if (up.isEmpty()) 0.0 else up[up.size / 2],
            if (lo.isEmpty()) 0.0 else lo[lo.size / 2],
            up.size.toDouble(), lo.size.toDouble()
        )
    }


    /**
     * 第三程残余曲率细展平主函数（纯 OpenCV，jvmcheck 同步验证）。
     * ★ 测量在长边 ≤[RC_WORK_EDGE] 的工作尺度做（与两程一致），避免全分辨率下
     *   lineInkMask 的绝对像素判据失配导致场失效；场按归一化 u 与 y 比例映射到
     *   全分辨率应用。不修改 [src]；双闸门不达标返回逐像素相同的 clone。
     */
    fun refineResidualCurvature(src: Mat): Mat {
        val h = src.rows()
        val w = src.cols()
        if (h < 60 || w < 60) return src.clone()
        // ★ 真机管线传入 ARGB→BGRA 四通道 Mat，而 lineInkMask 的 adaptiveThreshold
        //   只接受 CV_8UC1；测量路径统一转灰度，最终 remap 仍在原通道上做以保色。
        val gray = Mat()
        if (src.channels() == 1) {
            src.copyTo(gray)
        } else {
            val code = if (src.channels() == 3) Imgproc.COLOR_BGR2GRAY else Imgproc.COLOR_BGRA2GRAY
            Imgproc.cvtColor(src, gray, code)
        }
        // ---- 工作尺度测量 ----
        val scale = min(1.0, RC_WORK_EDGE.toDouble() / max(h, w))
        val wh = max(60, (h * scale).toInt())
        val ww = max(60, (w * scale).toInt())
        val work = Mat()
        if (scale < 1.0) {
            Imgproc.resize(gray, work, org.opencv.core.Size(ww.toDouble(), wh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        } else {
            gray.copyTo(work)
        }
        gray.release()
        try {
            val ink = lineInkMask(work)
            try {
                val bands = splitLongBandsK(ink)
                if (bands.size < 6) return src.clone()
                val range = textColumnRange(ink, bands, 0.30)
                if (range == null) return src.clone()
                val prof = rowCurvatureProfileK(work, bands, range)
                if (prof.size < 6) return src.clone()
                val before = curvatureSplitK(prof, wh, ww)

                // 三次稳健拟合：一次拟合后剔除残差离群
                var xs = DoubleArray(prof.size) { prof[it][0] }
                var ys = DoubleArray(prof.size) { prof[it][1] }
                val p1 = polyfit3K(xs, ys) ?: return src.clone()
                val res = DoubleArray(prof.size) { abs(prof[it][1] - polyval3K(p1, prof[it][0])) }
                val sortedRes = res.clone(); sortedRes.sort()
                val medRes = sortedRes[sortedRes.size / 2]
                val keep = BooleanArray(prof.size) { res[it] <= medRes * 3.0 + 1.0 }
                val kc = keep.count { it }
                if (kc < 6) return src.clone()
                xs = DoubleArray(kc); ys = DoubleArray(kc)
                var k = 0
                for (i in prof.indices) if (keep[i]) { xs[k] = prof[i][0]; ys[k] = prof[i][1]; k++ }
                val co = polyfit3K(xs, ys) ?: return src.clone()

                // 工作尺度逐行 c(y)：触发需 90 分位 ≥8px 且跨度 ≥12px
                val cfWork = DoubleArray(wh) { polyval3K(co, it.toDouble()) }
                val absSorted = DoubleArray(wh) { abs(cfWork[it]) }; absSorted.sort()
                val p90 = absSorted[(wh * 0.9).toInt().coerceIn(0, wh - 1)]
                if (p90 < RC_MIN_CURV_PX) return src.clone()
                var cMin = Double.MAX_VALUE
                var cMax = -Double.MAX_VALUE
                for (v in cfWork) { cMin = min(cMin, v); cMax = max(cMax, v) }
                if (cMax - cMin < RC_MIN_CURV_SPAN_PX) return src.clone()

                // 正文中列（工作尺度 → 归一化比例）
                var x0 = 0.0
                var x1 = 0.0
                for (p in prof) { x0 += p[2]; x1 += p[3] }
                x0 /= prof.size; x1 /= prof.size
                val midN = (x0 + x1) / (2.0 * ww)
                val halfN = max(0.05, (x1 - x0) / (2.0 * ww))

                // 闸门：在工作尺度把场应用到 work，比较曲率（省内存、口径一致）
                val workOut = applyCurvatureRemap(work, cfWork, midN, halfN, 1.0)
                val ink2 = lineInkMask(workOut)
                var improve = 0.0
                var upOk = false
                var afterUp = 0.0
                var afterDn = 0.0
                val accept = try {
                    val prof2 = rowCurvatureFixedK(workOut, bands, range)
                    val after = curvatureSplitK(prof2, wh, ww)
                    afterUp = after[0]; afterDn = after[1]
                    val sumBefore = before[0] + before[1]
                    val sumAfter = after[0] + after[1]
                    improve = if (sumBefore > 0) 1.0 - sumAfter / sumBefore else 0.0
                    upOk = after[0] <= before[0] * 1.30 + 1e-9
                    improve >= RC_MIN_IMPROVE && upOk
                } finally {
                    ink2.release()
                }
                workOut.release()
                if (!accept) {
                    return src.clone()
                }

                // ---- 全分辨率应用：c 按 y 比例插值并放大，u 归一化 ----
                val out = applyCurvatureRemap(src, cfWork, midN, halfN, 1.0 / scale)
                return out
            } finally {
                ink.release()
            }
        } finally {
            work.release()
        }
    }

    /**
     * 按工作尺度的 c(y) 曲线生成重采样。[full] 表示目标为全分辨率（c 幅度 ×1/scale）。
     * dy(y,x) = -c(y)·(1-u²)，u=(x/w-midN)/halfN，按图高限幅。
     */
    fun applyCurvatureRemap(
        src: Mat, cfWork: DoubleArray, midN: Double, halfN: Double, ampScale: Double
    ): Mat {
        val h = src.rows()
        val w = src.cols()
        val wh = cfWork.size
        val maxShift = max(2.0, h * RC_MAX_SHIFT_RATIO)
        val mapX = Mat(h, w, org.opencv.core.CvType.CV_32F)
        val mapY = Mat(h, w, org.opencv.core.CvType.CV_32F)
        val xRow = FloatArray(w) { it.toFloat() }
        val yRow = FloatArray(w)
        val absSorted = DoubleArray(wh) { abs(cfWork[it]) }; absSorted.sort()
        val refC = max(1.0, absSorted[wh / 2])
        try {
            for (y in 0 until h) {
                val wy = (y.toDouble() * (wh - 1) / max(1, h - 1)).coerceIn(0.0, (wh - 1).toDouble())
                val i0 = wy.toInt()
                val i1 = min(wh - 1, i0 + 1)
                val t = wy - i0
                val c = (cfWork[i0] * (1 - t) + cfWork[i1] * t) * ampScale
                // 幅度限幅按参考 c 的比例做，避免全分辨率下误伤
                val cap = maxShift * (abs(c) / refC / ampScale).coerceAtMost(1.0)
                val dy0 = (-c).coerceIn(-cap, cap)
                for (x in 0 until w) {
                    val u = (x.toDouble() / w - midN) / halfN
                    val shape = max(0.0, 1.0 - u * u)
                    val yy = y + dy0 * shape
                    yRow[x] = max(0.0, min((h - 1).toDouble(), yy)).toFloat()
                }
                mapX.put(y, 0, xRow)
                mapY.put(y, 0, yRow)
            }
            val out = Mat()
            Imgproc.remap(
                src, out, mapX, mapY,
                Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE,
                Scalar(255.0, 255.0, 255.0, 255.0)
            )
            return out
        } finally {
            mapX.release(); mapY.release()
        }
    }

    /** 三次多项式求值。 */
    fun polyval3K(co: DoubleArray, x: Double): Double {
        return co[0] + co[1] * x + co[2] * x * x + co[3] * x * x * x
    }

    // ====================================================================
    // 第四程：逐行拉直（对标 WPS 的横平竖直，替代失败的第三程碗状模型）
    // 根因：书页下部物理卷曲使文字行随 y 产生位置相关的倾斜（右端下坠/上翘），
    //       单一角度旋转与对称碗状场都无法表达。此处用形态学把同行字符连成行带，
    //       逐行测左右端墨迹中心高度差得到斜率，稳健拟合 k(y) 后生成全页剪切场。
    // 全部纯 OpenCV，可被 jvmcheck 逐字同步验证；多通道输入测量转灰度、应用保原通道。
    // ====================================================================

    /** 一条可信文字行带的测量结果：[ymid, 斜率, xL, xR, yL, yR]。 */
    data class LineSlopeK(
        val ymid: Double, val slope: Double,
        val xL: Double, val xR: Double, val yL: Double, val yR: Double
    )

    /** 二值墨迹：CLAHE 增强对比后 Otsu。输入单通道灰度。 */
    fun inkMaskLSK(gray: Mat): Mat {
        val cl = Mat()
        val bw = Mat()
        try {
            val clahe = Imgproc.createCLAHE(4.0, org.opencv.core.Size(12.0, 12.0))
            clahe.apply(gray, cl)
            Imgproc.threshold(
                cl, bw, 0.0, 255.0,
                Imgproc.THRESH_BINARY_INV + Imgproc.THRESH_OTSU
            )
            return bw.clone()
        } finally {
            cl.release(); bw.release()
        }
    }

    /** 行带集合：水平闭运算连接同行字符，按面积/宽高过滤。 */
    fun lineBandsLSK(bw: Mat): List<IntArray> {
        val r = Mat()
        val hkernel = Imgproc.getStructuringElement(
            Imgproc.MORPH_RECT, org.opencv.core.Size(maxOf(9, bw.cols() / 80).toDouble(), 1.0)
        )
        val vkernel = Imgproc.getStructuringElement(
            Imgproc.MORPH_RECT, org.opencv.core.Size(1.0, 3.0)
        )
        val labels = Mat()
        val stats = Mat()
        val cents = Mat()
        val out = ArrayList<IntArray>()
        try {
            Imgproc.morphologyEx(bw, r, Imgproc.MORPH_CLOSE, hkernel)
            Imgproc.morphologyEx(r, r, Imgproc.MORPH_CLOSE, vkernel)
            val n = Imgproc.connectedComponentsWithStats(r, labels, stats, cents, 8)
            val w = bw.cols()
            val h = bw.rows()
            for (i in 1 until n) {
                val x = stats.get(i, 0)[0].toInt()
                val y = stats.get(i, 1)[0].toInt()
                val ww = stats.get(i, 2)[0].toInt()
                val wh = stats.get(i, 3)[0].toInt()
                val area = stats.get(i, 4)[0].toInt()
                if (ww > w * 0.30 && wh in 6..55 && area > 250 && y + wh <= h) {
                    out.add(intArrayOf(y, y + wh, x, x + ww))
                }
            }
        } finally {
            r.release(); hkernel.release(); vkernel.release()
            labels.release(); stats.release(); cents.release()
        }
        return out.sortedBy { it[0] }
    }

    /** 测单条行带左右端墨迹中心的斜率。 */
    fun measureLineSlopeLSK(bw: Mat, band: IntArray): LineSlopeK? {
        val h = bw.rows()
        val w = bw.cols()
        val y0 = band[0]; val y1 = band[1]; val x0 = band[2]; val x1 = band[3]
        val yy0 = maxOf(0, y0 - 5)
        val yy1 = minOf(h, y1 + 5)
        // 逐列墨迹质量 mb[] 与该列的墨迹加权 y 累加 sy[]
        val mb = DoubleArray(w)
        val sy = DoubleArray(w)
        val rowBuf = ByteArray(w)
        for (yy in yy0 until yy1) {
            bw.get(yy, 0, rowBuf)
            for (x in x0 until minOf(x1, w)) {
                if (rowBuf[x].toInt() != 0) { mb[x] += 1.0; sy[x] += yy.toDouble() }
            }
        }
        val cols = ArrayList<Int>()
        for (x in x0 until minOf(x1, w)) if (mb[x] > 0) cols.add(x)
        if (cols.size < 40) return null
        val yc = DoubleArray(cols.size)
        for (k in cols.indices) yc[k] = sy[cols[k]] / mb[cols[k]]
        val lo = cols[0].toDouble()
        val hi = cols[cols.size - 1].toDouble()
        val span = hi - lo
        var lx = 0.0; var ly = 0.0; var ln = 0
        var rx = 0.0; var ry = 0.0; var rn = 0
        for (k in cols.indices) {
            val xv = cols[k].toDouble()
            if (xv < lo + 0.28 * span) { lx += xv; ly += yc[k]; ln++ }
            else if (xv > lo + 0.72 * span) { rx += xv; ry += yc[k]; rn++ }
        }
        if (ln < 6 || rn < 6) return null
        lx /= ln; ly /= ln; rx /= rn; ry /= rn
        val slope = (ry - ly) / (rx - lx)
        return LineSlopeK((y0 + y1) / 2.0, slope, lx, rx, ly, ry)
    }

    /** 二次多项式最小二乘拟合 y(x)，x 已归一化到 [0,1]。返回 [c0,c1,c2]。 */
    fun polyfit2K(xs: DoubleArray, ys: DoubleArray): DoubleArray? {
        if (xs.size < 3) return null
        var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0; var s4 = 0.0
        var t0 = 0.0; var t1 = 0.0; var t2 = 0.0
        for (i in xs.indices) {
            val x = xs[i]; val y = ys[i]
            val x2 = x * x
            s0 += 1; s1 += x; s2 += x2; s3 += x2 * x; s4 += x2 * x2
            t0 += y; t1 += x * y; t2 += x2 * y
        }
        val m = arrayOf(
            doubleArrayOf(s0, s1, s2, t0),
            doubleArrayOf(s1, s2, s3, t1),
            doubleArrayOf(s2, s3, s4, t2)
        )
        if (!gaussSolve3(m)) return null
        return doubleArrayOf(m[0][3], m[1][3], m[2][3])
    }

    /** 逐行拉直主函数：返回与 src 同尺寸同通道的校正图；失败/不达标返回 clone。 */
    fun lineStraighten(src: Mat): Mat {
        val h = src.rows()
        val w = src.cols()
        if (h < 60 || w < 60) return src.clone()
        // 工作尺度测量（限制内存与绝对像素阈值失配）
        val scale = min(1.0, RC_WORK_EDGE.toDouble() / max(h, w))
        val wh = max(60, (h * scale).toInt())
        val ww = max(60, (w * scale).toInt())
        val gray = Mat()
        if (src.channels() == 1) src.copyTo(gray)
        else Imgproc.cvtColor(
            src, gray,
            if (src.channels() == 3) Imgproc.COLOR_BGR2GRAY else Imgproc.COLOR_BGRA2GRAY
        )
        val work = Mat()
        if (scale < 1.0) Imgproc.resize(
            gray, work, org.opencv.core.Size(ww.toDouble(), wh.toDouble()),
            0.0, 0.0, Imgproc.INTER_AREA
        ) else gray.copyTo(work)
        gray.release()
        try {
            val bw = inkMaskLSK(work)
            val bands = lineBandsLSK(bw)
            val rows = ArrayList<LineSlopeK>()
            for (b in bands) measureLineSlopeLSK(bw, b)?.let { rows.add(it) }
            bw.release()
            if (rows.size < LS_MIN_ROWS) return src.clone()
            // ★拟合域必须与应用域一致：applyLineStraighten 用 ny=y/(h-1)、kBottom 用
            // ny=1，均为归一化 [0,1]；故这里 ys 也必须是归一化行位置，不能是像素 y。
            // 旧代码在像素域拟合（ys=ymid）却在归一化域应用，二次场退化成常量剪切，
            // 对"下半页斜率递增"无能为力 —— 用户多轮"没改善"的根因。
            val ys = DoubleArray(rows.size) { rows[it].ymid / wh }
            val sl = DoubleArray(rows.size) { rows[it].slope }
            // 稳健二次拟合：一次剔离群
            val co1 = polyfit2K(ys, sl) ?: return src.clone()
            val medRes = kotlin.math.abs(0.0).let {
                val res = DoubleArray(rows.size) { abs(sl[it] - (co1[0] + co1[1] * ys[it] + co1[2] * ys[it] * ys[it])) }
                res.sort(); res[res.size / 2]
            }
            val kx = ArrayList<Double>(); val ky = ArrayList<Double>()
            for (i in rows.indices) {
                val pred = co1[0] + co1[1] * ys[i] + co1[2] * ys[i] * ys[i]
                if (abs(sl[i] - pred) <= medRes * 2.5 + LS_RES_FLOOR) {
                    ky.add(ys[i]); kx.add(sl[i])
                }
            }
            if (kx.size < LS_MIN_ROWS) return src.clone()
            val co = polyfit2K(ky.toDoubleArray(), kx.toDoubleArray()) ?: return src.clone()
            // 场强闸门：底部斜率幅度不足则不改（平直页零误伤）
            val kBottom = co[0] + co[1] * 1.0 + co[2] * 1.0
            if (abs(kBottom) < LS_MIN_K) return src.clone()
            // 生成全页剪切场并应用。k=dy/dx 无量纲，(x-mid) 在全分辨率已按
            // 比例放大，dy 随之放大，故 ampScale 恒为 1（不再乘 1/scale）。
            return applyLineStraighten(src, co, 1.0)
        } finally {
            work.release()
        }
    }

    /** 按 k(y)=c0+c1·(y/h)+c2·(y/h)² 生成 dy=-(k·(x-mid)) 重采样。 */
    fun applyLineStraighten(src: Mat, co: DoubleArray, ampScale: Double): Mat {
        val h = src.rows()
        val w = src.cols()
        val mid = w / 2.0
        val cap = h * LS_MAX_SHIFT_RATIO
        val mapX = Mat(h, w, org.opencv.core.CvType.CV_32F)
        val mapY = Mat(h, w, org.opencv.core.CvType.CV_32F)
        val xRow = FloatArray(w) { it.toFloat() }
        val yRow = FloatArray(w)
        try {
            for (y in 0 until h) {
                val ny = y.toDouble() / max(1, h - 1)
                val k = (co[0] + co[1] * ny + co[2] * ny * ny) * ampScale
                for (x in 0 until w) {
                    val d = (-k * (x - mid)).coerceIn(-cap, cap)
                    yRow[x] = max(0.0, min((h - 1).toDouble(), y + d)).toFloat()
                }
                mapX.put(y, 0, xRow)
                mapY.put(y, 0, yRow)
            }
            val out = Mat()
            Imgproc.remap(
                src, out, mapX, mapY, Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE,
                Scalar(255.0, 255.0, 255.0, 255.0)
            )
            return out
        } finally {
            mapX.release(); mapY.release()
        }
    }

    // ---- 内部工具 ----

    private fun downscaleForSkew(src: Bitmap): Bitmap {
        val longest = max(src.width, src.height)
        if (longest <= SKEW_MAX_EDGE) return src
        val k = SKEW_MAX_EDGE.toFloat() / longest
        val w = max((src.width * k).toInt(), 1)
        val h = max((src.height * k).toInt(), 1)
        return Bitmap.createScaledBitmap(src, w, h, true)
    }

    private fun downscaleForDetection(src: Bitmap): Bitmap {
        val longest = max(src.width, src.height)
        if (longest <= DETECT_MAX_EDGE) return src
        val k = DETECT_MAX_EDGE.toFloat() / longest
        val w = max((src.width * k).toInt(), 1)
        val h = max((src.height * k).toInt(), 1)
        return Bitmap.createScaledBitmap(src, w, h, true)
    }

    private fun dist(a: Point, b: Point): Double = hypot(a.x - b.x, a.y - b.y)

    /** 打分：越接近整幅画面、越接近矩形、面积越大，得分越高。 */
    private fun scoreQuad(quad: Quad, imageArea: Double, contourArea: Double): Double {
        val wTop = dist(quad.tl, quad.tr)
        val wBottom = dist(quad.bl, quad.br)
        val hLeft = dist(quad.tl, quad.bl)
        val hRight = dist(quad.tr, quad.br)
        if (wTop < 1.0 || wBottom < 1.0 || hLeft < 1.0 || hRight < 1.0) return 0.0

        // 对边长度一致性
        val wRatio = min(wTop, wBottom) / max(wTop, wBottom)
        val hRatio = min(hLeft, hRight) / max(hLeft, hRight)
        val squareness = wRatio * hRatio

        val areaRatio = contourArea / imageArea
        return squareness * 0.6 + areaRatio * 0.4
    }

    /**
     * 按目标长边等比放大/缩小，使用 Lanczos4 插值。
     *
     * 用于"分辨率档位"里非整数倍的目标（例如 4000 → 6000 是 1.5 倍，
     * 超分模型只吃 2x/4x，这时用插值）。Lanczos4 在文字边缘的锐度
     * 明显优于默认的双线性，是纯 CPU 方案里性价比最高的。
     */
    fun resizeLanczos(src: Bitmap, targetLongEdge: Int): Bitmap {
        val curLong = maxOf(src.width, src.height)
        if (targetLongEdge <= 0 || curLong <= 0) return src
        val f = targetLongEdge.toDouble() / curLong
        val outW = (src.width * f).toInt().coerceAtLeast(1)
        val outH = (src.height * f).toInt().coerceAtLeast(1)
        if (outW == src.width && outH == src.height) return src

        val srcMat = Mat()
        val dstMat = Mat()
        try {
            Utils.bitmapToMat(src, srcMat)
            Imgproc.resize(
                srcMat, dstMat, Size(outW.toDouble(), outH.toDouble()),
                0.0, 0.0, Imgproc.INTER_LANCZOS4
            )
            val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(dstMat, out)
            return out
        } finally {
            srcMat.release(); dstMat.release()
        }
    }

    /**
     * [trimDarkEdges] 的 Mat 域核心：在灰度图上计算四周暗带的裁剪矩形。
     *
     * @return `[x0, y0, x1, y1]`（裁剪后区域，右/下开区间）；无需裁剪时返回 null。
     * 该函数与 jvmcheck/InkSkewCore.kt 同名函数**逐字一致**（sync_skew.py 校验），
     * 桌面 JVM 冒烟用例在 Main.kt「trimDarkEdgesRect 合成回归」一节。
     */
    fun trimDarkEdgesRect(gray: Mat): IntArray? {
        val w = gray.cols()
        val h = gray.rows()
        if (w < 40 || h < 40) return null
        val band = maxOf(4, minOf(w, h) / TRIM_BAND_DIV)
        val maxInset = minOf(w, h) * TRIM_MAX_INSET_NUM / 100
        val segs = maxInset / band
        if (segs <= 0) return null

        // 纸面参考亮度：中央 50%×50% 区域均值
        val center = Mat(gray, Rect(w / 4, h / 4, w / 2, h / 2))
        val cMean = Core.mean(center).`val`[0]
        center.release()

        var x0 = 0; var y0 = 0; var x1 = w; var y1 = h
        // top：从当前上边缘向下逐带扫描
        while (y0 + band <= maxInset) {
            val r = Mat(gray, Rect(0, y0, w, band))
            val m = Core.mean(r).`val`[0]
            r.release()
            if (m < TRIM_ABS_MAX && m < cMean - TRIM_REL_DIFF) y0 += band else break
        }
        // bottom
        while (h - y1 + band <= maxInset) {
            val r = Mat(gray, Rect(0, y1 - band, w, band))
            val m = Core.mean(r).`val`[0]
            r.release()
            if (m < TRIM_ABS_MAX && m < cMean - TRIM_REL_DIFF) y1 -= band else break
        }
        // left / right：行范围用已裁剪的 y0..y1，避免已被裁掉的暗区拉低均值
        while (x0 + band <= maxInset) {
            val r = Mat(gray, Rect(x0, y0, band, y1 - y0))
            val m = Core.mean(r).`val`[0]
            r.release()
            if (m < TRIM_ABS_MAX && m < cMean - TRIM_REL_DIFF) x0 += band else break
        }
        while (w - x1 + band <= maxInset) {
            val r = Mat(gray, Rect(x1 - band, y0, band, y1 - y0))
            val m = Core.mean(r).`val`[0]
            r.release()
            if (m < TRIM_ABS_MAX && m < cMean - TRIM_REL_DIFF) x1 -= band else break
        }

        // 弧形纸边二次内裁：上面的整带均值只能处理"整条都是桌面"的直边。
        // 真实纸张上/下边弯曲时，暗色桌面只占带内的 10%~30%，均值仍接近纸白，
        // 于是黑弧原样进入增强（真机 WPS 对拍样张：顶部 77% 宽黑弧、底部
        // 34% 宽黑弧、左侧 23% 高黑线全部漏裁）。这里在 ≤1000px 的工作图上
        // 找"贴边 + 薄而长 + 非实心"的暗连通域，只按它的实际侵入深度内裁：
        //   · 上/下弧：宽 ≥20%W、厚 ≤4%H、面积 ≥0.05%；
        //   · 左/右弧：高 ≥15%H、宽 ≤2%W、面积 ≥0.02%。
        // 填充率 ≤92% 用来排除贴边的实心表格线；正文每个字是独立连通域，
        // 也不会拼出一个 20% 宽的候选。裁剪而非把像素置白，不干扰 Sauvola。
        val rw = x1 - x0
        val rh = y1 - y0
        if (rw >= 40 && rh >= 40) {
            val roi = Mat(gray, Rect(x0, y0, rw, rh))
            val small = Mat()
            val dark = Mat()
            val labels = Mat()
            val stats = Mat()
            val centroids = Mat()
            try {
                val f = minOf(1.0, 1000.0 / maxOf(rw, rh))
                if (f < 1.0) {
                    Imgproc.resize(roi, small, Size(), f, f, Imgproc.INTER_AREA)
                } else {
                    roi.copyTo(small)
                }
                val darkThr = minOf(TRIM_ABS_MAX, cMean - TRIM_REL_DIFF).coerceAtLeast(1.0)
                Imgproc.threshold(small, dark, darkThr, 255.0, Imgproc.THRESH_BINARY_INV)
                val sw = small.cols()
                val sh = small.rows()
                val n = Imgproc.connectedComponentsWithStats(dark, labels, stats, centroids)
                var nx0 = 0; var ny0 = 0; var nx1 = sw; var ny1 = sh
                for (i in 1 until n) {
                    val x = stats.get(i, 0)[0]
                    val y = stats.get(i, 1)[0]
                    val cw = stats.get(i, 2)[0]
                    val ch = stats.get(i, 3)[0]
                    val area = stats.get(i, 4)[0]
                    if (cw < 1.0 || ch < 1.0) continue
                    val areaRatio = area / (sw.toDouble() * sh)
                    val fill = area / (cw * ch)
                    val curved = fill <= 0.92
                    val topArc = y == 0.0 && cw >= sw * 0.20 && ch <= sh * 0.04 &&
                        areaRatio >= 0.0005 && curved
                    val bottomArc = y + ch >= sh && cw >= sw * 0.20 && ch <= sh * 0.04 &&
                        areaRatio >= 0.0005 && curved
                    val leftArc = x == 0.0 && ch >= sh * 0.15 && cw <= sw * 0.02 &&
                        areaRatio >= 0.0002 && curved
                    val rightArc = x + cw >= sw && ch >= sh * 0.15 && cw <= sw * 0.02 &&
                        areaRatio >= 0.0002 && curved
                    if (topArc) ny0 = maxOf(ny0, (y + ch).toInt())
                    if (bottomArc) ny1 = minOf(ny1, y.toInt())
                    if (leftArc) nx0 = maxOf(nx0, (x + cw).toInt())
                    if (rightArc) nx1 = minOf(nx1, x.toInt())
                }
                if (nx0 > 0 || ny0 > 0 || nx1 < sw || ny1 < sh) {
                    val sx = rw.toDouble() / sw
                    val sy = rh.toDouble() / sh
                    val addX0 = kotlin.math.ceil(nx0 * sx).toInt()
                    val addY0 = kotlin.math.ceil(ny0 * sy).toInt()
                    val addX1 = kotlin.math.ceil((sw - nx1) * sx).toInt()
                    val addY1 = kotlin.math.ceil((sh - ny1) * sy).toInt()
                    x0 = minOf(x0 + addX0, maxInset)
                    y0 = minOf(y0 + addY0, maxInset)
                    x1 = maxOf(x1 - addX1, w - maxInset)
                    y1 = maxOf(y1 - addY1, h - maxInset)
                }
            } finally {
                roi.release(); small.release(); dark.release()
                labels.release(); stats.release(); centroids.release()
            }
        }

        if (x0 == 0 && y0 == 0 && x1 == w && y1 == h) return null
        // 剩余面积过小说明判据失真（几乎全是暗区），宁可保留也不裁
        if (x1 - x0 < w * TRIM_KEEP_NUM / 100 || y1 - y0 < h * TRIM_KEEP_NUM / 100) return null
        return intArrayOf(x0, y0, x1, y1)
    }

    /**
     * 斜边书沟清理：warp 输出的右边缘是一条斜直线，靠近这条边纸面会自然变暗
     * （装订侧阴影）。Sauvola 把这条暗带判成墨，二值化后成为一条黑色斜带，
     * 把每行最后一个字吞掉 —— 真机 v1.5.39（书页 `orig.jpg`）实测：增强前
     * 最后一个字清晰落在浅色纸面上，增强后却整列变黑。
     *
     * WPS 的做法是在二值化之前就沿这条斜边裁掉暗带（反解其输出：右界是一条
     * 斜率约 -0.024 的斜线，正文最后一字在其内侧 30px）。这里同样在**灰度域**
     * 沿斜边涂白一条窄带：
     *   1) 分 N 个水平带，每带取列中值（抑制文字笔画），从右向左找"连续高亮"
     *      的纸外填充起点 = 该带的页边 x；
     *   2) 用 RANSAC 之外的稳健中值斜率拟合这些点，得到页边直线 x = a·y + b；
     *   3) 每行的 [边 - inset, 边) 涂白，inset 只覆盖暗带（默认边内 ~12px，
     *      按图宽比例缩放），正文（边缘内 30px 以上）不受影响。
     *
     * 只在检测到足够多的有效边带（斜率稳定）时才动手，避免误伤满版图。
     * 输入是彩色/灰度 Bitmap，返回涂白后的新 Bitmap（无需修改时原样返回）。
     */
    fun trimSlantedRightEdge(src: Bitmap): Bitmap {
        val m = Mat()
        try {
            Utils.bitmapToMat(src, m)
            if (!deGutterCore(m)) return src
            val out = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(m, out)
            return out
        } finally {
            m.release()
        }
    }

    /**
     * 斜边书沟清理核心：输入彩色/灰度 Mat，原地沿右侧斜页边涂白窄带。
     * 纯 OpenCV，无 Android 依赖 —— 由 tools/jvmcheck 以同一份函数文本真跑。
     * @return true 表示实际涂白过（调用方据此决定是否重建 Bitmap）。
     */
    fun deGutterCore(img: Mat): Boolean {
        val w = img.cols()
        val h = img.rows()
        if (w < 80 || h < 80) return false

        val gray = Mat()
        try {
            if (img.channels() == 1) {
                img.copyTo(gray)
            } else {
                Imgproc.cvtColor(img, gray, Imgproc.COLOR_RGBA2GRAY)
            }

            // 1) 分带找页边 x
            val bands = SLANT_EDGE_BANDS
            val xs = DoubleArray(bands)
            val ys = DoubleArray(bands)
            var valid = 0
            for (bi in 0 until bands) {
                val ya = (h * (0.08 + 0.84 * bi / bands.toDouble())).toInt()
                val yb = (h * (0.08 + 0.84 * (bi + 1) / bands.toDouble())).toInt()
                if (yb <= ya) continue
                val band = Mat(gray, Rect(0, ya, w, yb - ya))
                val col = Mat()
                Core.reduce(band, col, 0, Core.REDUCE_AVG, org.opencv.core.CvType.CV_64F)
                band.release()
                val sm = Mat()
                Imgproc.GaussianBlur(col, sm, Size(1.0, 9.0), 0.0)
                col.release()
                val scanFrom = (w * SLANT_EDGE_SCAN_FRAC).toInt()
                var edge = w
                val arr = DoubleArray(sm.cols())
                sm.get(0, 0, arr)
                var x = scanFrom
                while (x < w - 20) {
                    if (arr[x] >= SLANT_EDGE_WHITE && arr[x + 15] >= SLANT_EDGE_WHITE) {
                        edge = x
                        break
                    }
                    x++
                }
                sm.release()
                if (edge < w * 0.999) {
                    // ★ 真书沟带必须"暗"：带内纸面中位亮度应明显低于普通纸白。
                    //   仅靠"右侧有白色填充"还不够 —— p58/p59/p60 的 warp 输出
                    //   右侧同样有白边，但其内侧是亮纸 + 小号数字（真内容），
                    //   误涂会切掉数字。真书沟样本带内中位 ~118~142，正常页
                    //   ~198~234，取 175 干净分开。
                    val gx = maxOf(0, edge - (w * SLANT_GUTTER_PROBE_FRAC).toInt())
                    val probe = Mat(gray, Rect(gx, ya, maxOf(1, edge - gx), yb - ya))
                    val probeMed = percentileLevel(probe, 0.5)
                    probe.release()
                    if (probeMed < SLANT_GUTTER_DARK_MAX) {
                        ys[valid] = ((ya + yb) / 2).toDouble()
                        xs[valid] = edge.toDouble()
                        valid++
                    }
                }
            }

            // 2) 至少需要 3 条有效边带。稳健拟合 x = slope*y + intercept。
            if (valid < 3) return false
            val vx = xs.copyOf(valid)   // 各带的页边 x
            val vy = ys.copyOf(valid)   // 各带的中心 y
            // robustSlope(a,b) 返回 db/da；传 (vy,vx) 得 dx/dy
            val slope = robustSlope(vy, vx)   // dx/dy
            if (kotlin.math.abs(slope) > 0.15) return false
            val intercepts = DoubleArray(valid) { vx[it] - slope * vy[it] }
            val intercept = medianOf(intercepts)

            // 3) 沿斜边做**渐变**压白：直接涂纯白会在"暗纸→白"之间造出高方差
            //   台阶，Sauvola 反而在台阶内侧把纸判成墨，形成黑带切掉最后一字。
            //   改为从 edge-ramp 到页边线性抬升到白（ramp 起点在正文之外），
            //   方差连续，二值化后最后一字完整、边缘干净（对标 WPS）。
            val ramp = (w * SLANT_EDGE_INSET_FRAC).toInt()
                .coerceIn(SLANT_EDGE_INSET_MIN, SLANT_EDGE_INSET_MAX)
            var painted = false
            for (y in 0 until h) {
                val e = (slope * y + intercept - ramp).toInt()
                    .coerceAtLeast(1).coerceAtMost(w)
                if (e < w) {
                    val n = w - e
                    var x = e
                    while (x < w) {
                        val v = SLANT_PAPER_BASE + (255.0 - SLANT_PAPER_BASE) * (x - e).toDouble() / n
                        if (img.channels() >= 3) {
                            img.put(y, x, v, v, v, 255.0)
                        } else {
                            img.put(y, x, v)
                        }
                        x++
                    }
                    painted = true
                }
            }
            return painted
        } finally {
            gray.release()
        }
    }

    /** 用中值斜率（Theil-Sen 近似）：取所有点对斜率的中值，抗离群点。 */
    private fun robustSlope(x: DoubleArray, y: DoubleArray): Double {
        val n = x.size
        if (n < 2) return 0.0
        val slopes = ArrayList<Double>(n * (n - 1) / 2)
        for (i in 0 until n) {
            for (j in i + 1 until n) {
                val dx = x[j] - x[i]
                if (kotlin.math.abs(dx) > 1e-6) slopes.add((y[j] - y[i]) / dx)
            }
        }
        if (slopes.isEmpty()) return 0.0
        slopes.sort()
        return slopes[slopes.size / 2]
    }

    private fun medianOf(v: DoubleArray): Double {
        val a = v.copyOf()
        a.sort()
        return a[a.size / 2]
    }

    // ---- trimSlantedRightEdge 阈值（与 jvmcheck 同步）----
    private const val SLANT_EDGE_BANDS = 9
    /** 从右侧多少比例开始扫描页边。 */
    private const val SLANT_EDGE_SCAN_FRAC = 0.75
    /** 判定"纸外填充白"的灰度阈值。 */
    private const val SLANT_EDGE_WHITE = 248.0
    /** 渐变压白带起点距页边的距离 = 图宽 × 此比例，夹在 MIN/MAX 之间。 */
    private const val SLANT_EDGE_INSET_FRAC = 0.015
    private const val SLANT_EDGE_INSET_MIN = 20
    private const val SLANT_EDGE_INSET_MAX = 72
    /** 渐变起点的纸面亮度（抬升到 255）。 */
    private const val SLANT_PAPER_BASE = 135.0
    /** 真书沟探测带宽度 = 图宽 × 此比例（查边缘内侧是否够暗）。 */
    private const val SLANT_GUTTER_PROBE_FRAC = 0.018
    /** 探测带中位亮度上限：低于它才算真书沟（正常亮纸页在此之上）。 */
    private const val SLANT_GUTTER_DARK_MAX = 175.0

    private const val APPROX_EPSILON = 0.02

    // ---- trimDarkEdgesRect 阈值（与 jvmcheck 同步）----
    /** 暗带绝对上限：灰度均值低于它才可能是桌面（纸面边缘阴影通常亮于此）。 */
    private const val TRIM_ABS_MAX = 105.0
    /** 暗带相对判据：比纸心均值暗至少这么多。 */
    private const val TRIM_REL_DIFF = 45.0
    /** 扫描带宽 = 短边的 1/TRIM_BAND_DIV（约 2%）。 */
    private const val TRIM_BAND_DIV = 50
    /** 每边最大内缩比例（%）。 */
    private const val TRIM_MAX_INSET_NUM = 6
    /** 裁剪后剩余边长低于原长的该百分比（%）即放弃裁剪。 */
    private const val TRIM_KEEP_NUM = 60
    private const val MIN_AREA_RATIO = 0.12
    private const val DETECT_MAX_EDGE = 1080

    // 4000：矫正输出默认上限。3000 时手机拍的书页（通常 4000 宽的传感器输出）
    // 被二次压到 3000，文字细节肉眼可见地变肉（真机反馈"分辨率偏低"）。
    // 4000×3000 ARGB_8888 约 48MB，主流设备可承受。
    // 需要更高时由 ScanPipeline 传入更大的 maxEdge（见分辨率档位）。
    const val DEFAULT_MAX_EDGE = 4000
    private const val SKEW_MAX_EDGE = 1000

    /** 90° 方向判定阈值：score90 / score0 超过它才转正。 */
    private const val ORI_TURN_RATIO = 1.3

    /**
     * 竖版守卫：h > w × 此值即认定页面正立（竖版），直接跳过 90° 判定。
     * 1.05 给近正方形页面留 5% 容差——这类页面文字行方向本就不该被投影判据
     * 的假峰左右。真机书页 h/w ≈ 1.5~1.8，远超阈值。
     */
    private const val ORI_PORTRAIT_GUARD = 1.05

    /**
     * 方向判定前从墨迹掩膜四边各内缩的比例，排除 warp 边缘贯通暗带造成的
     * 投影假峰（表格误转 90° 根因）。2% 足以吃掉 12px 级边缘带，又不伤正文。
     */
    private const val ORI_EDGE_INSET_FRAC = 0.02

    /** 行基线展平的竖条带数（18 条约等于每 55px 一条，兼顾弯曲分辨率与抗噪）。 */
    private const val LINE_STRIPS = 18

    /** 位移场上限：图高的 4%（超过这个量级已不是纸张弯曲，宁可不动）。 */
    private const val LINE_MAX_SHIFT_RATIO = 0.04

    // ---- P2 梯形扭转 / 两程展平编排（与 jvmcheck 同步）----

    /** 第一程曲率闸门：展平后须低于展平前的该比例才采纳。 */
    const val DW_ACCEPT_CURV_RATIO = 0.85

    /** 扭转触发：残余斜率离散（MAD 截断标准差）超过它才尝试第二程。 */
    const val DW_TWIST_TRIGGER = 0.010

    /** 扭转采纳闸门：斜率离散至少改善到该比例以下才采纳。 */
    const val DW_TWIST_ACCEPT_RATIO = 0.70

    /** 扭转后曲率上限 = curv0 × DW_ACCEPT_CURV_RATIO × 该因子。 */
    const val DW_TWIST_CURV_FACTOR = 1.4

    /** 扭转后曲率绝对上限（行弯曲度 0.25%）。 */
    const val DW_TWIST_CURV_ABS = 0.0025

    /** 扭转剪切场限幅：图高的该比例（剪切行程天然大于弯曲）。 */
    const val DW_TWIST_MAX_SHIFT_RATIO = 0.05

    /** 测得行范围外做常数延拓的边界余量（归一化页高）。 */
    const val DW_TWIST_R_MARGIN = 0.05

    // ---- 全页线性梯度场（v1.5.45，窄条件，与 jvmcheck 同步）----
    // 动机：p64 这类"上半页表格 / 下半页图表"的书页，投影法行带只检出上半页
    // (rMax≈0.49)，现有 twist 用 rHi=0.54 clamp 常数延拓 → 下半页 r>0.54 完全
    // 没有横向剪切校正，实测下半页斜率 -0.095 一直保留（WPS 用非线性展平拉到 0）。
    // 单字连通域法能在下半页也测到字行、拟合出全页梯度 s0+s1·r；但它在表格/图表
    // 区噪声大，必须三重闸门联合才启用，避免误伤 p36/p46/p47/p48/p58/p59。
    /** 单字法 rMax 与投影法 rMax 的落差下限：低于它说明投影法没漏检下半页。 */
    const val FPG_MIN_RGAP = 0.30
    /** 全页斜率梯度绝对值下限：低于它是噪声或平直页。 */
    const val FPG_MIN_GRAD = 0.15
    /** 上下半页斜率须符号相反（keystone 扭转特征）：各自幅值下限。 */
    const val FPG_MIN_HALF_SLOPE = 0.008
    /** 全页场位移上限（图高比例），比常规 twist 略松以容纳整页梯度。 */
    const val FPG_MAX_SHIFT_RATIO = 0.06
    /** 下半页欠矫判定：|下半页斜率中值| ≥ 该值才考虑增益放大。 */
    const val FPG_MIN_UNDERFIX = 0.015
    /** WPS 同区残余量级：增益反推的目标斜率（残差/该值=所需增益）。 */
    const val FPG_TARGET_SLOPE = 0.008
    /** 全页场整体增益上限：行带真值 1.6 最优，但曲率 0.0070 超采纳闸门 0.0057；1.5 在闸门内且残差≈0。 */
    const val FPG_MAX_GAIN = 1.5

    // ---- P3 残余曲率细展平（与 jvmcheck 同步）----
    /** 第三程位移上限：图高该比例（超过已不是纸张弯曲）。 */
    const val RC_MAX_SHIFT_RATIO = 0.02

    /** 第三程采纳闸门：综合曲率至少改善该比例。 */
    const val RC_MIN_IMPROVE = 0.20

    /** 第三程触发：|c(y)| 90 分位至少该像素数（低于此视为平直/噪声）。 */
    const val RC_MIN_CURV_PX = 8.0

    /** 第三程触发：c(y) 拟合曲线跨度至少该像素数。 */
    const val RC_MIN_CURV_SPAN_PX = 12.0

    /** 第三程测量工作图长边（与两程 DEWARP_WORK_EDGE 同量级）。 */
    const val RC_WORK_EDGE = 1200

    // ---- 第四程 逐行拉直（与 jvmcheck 同步）----
    /** 逐行拉直：至少测得该数量的可信行带才尝试。 */
    const val LS_MIN_ROWS = 6

    /** 逐行拉直：剔离群时叠加重差下限（斜率 px/px）。 */
    const val LS_RES_FLOOR = 0.004

    /** 逐行拉直：底部斜率幅度低于此值视为平直页，不校正。 */
    const val LS_MIN_K = 0.010

    /** 逐行拉直：位移上限为图高该比例。 */
    const val LS_MAX_SHIFT_RATIO = 0.025
}

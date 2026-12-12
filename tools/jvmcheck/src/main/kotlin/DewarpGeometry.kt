// ⚠️ 自动同步文件，勿手改。源：app/src/main/java/com/openscan/docscan/core/DewarpGeometry.kt
// 由 tools/jvmcheck/sync_dewarp.py 生成（仅替换 package 行）。
package inkcheck

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * 弯页曲面展平的**纯几何核心**：纸面 mask → 四边曲线 → Coons patch → remap。
 *
 * 刻意不引 android.*：这一段是全流程最容易翻车的地方（Mat 位深、submat 拷贝、
 * 分带 remap 的 map 尺寸、一维高斯核方向），必须能在桌面 JVM 上跑真代码验证，
 * 而不是等真机出图才发现。典型的 Kotlin/OpenCV 陷阱：
 *   · threshold 不改变位深（CV_32F 进 → CV_32F 出），给按字节读取的代码会崩；
 *   · 整幅 mapx/mapy 在 4000px 输入上要 ~77MB×2，真机直接 OOM；
 *   · copyTo(roi) 若尺寸/类型不匹配会静默 realloc，输出变全白。
 *
 * 上层（PaperDewarper）只负责 TFLite 推理和 Bitmap 转换。
 */
object DewarpGeometry {

    // ---- 门控阈值（9 样本标定：3/3 弯页触发、0/6 平页误触）----
    const val FG_MIN = 0.50f
    const val FG_MAX = 0.95f
    const val BEND_GAIN_MIN = 0.008f

    /** 分带行数：把峰值内存从 ~154MB 压到个位数 MB。 */
    private const val BAND_ROWS = 512

    class Pt(val x: Float, val y: Float)

    /** 四条边的采样：idx 是像素坐标，val 是该坐标上的边界值。 */
    class Edges(
        val leftIdx: FloatArray, val left: FloatArray,
        val rightIdx: FloatArray, val right: FloatArray,
        val topIdx: FloatArray, val top: FloatArray,
        val bottomIdx: FloatArray, val bottom: FloatArray
    )

    /** 门控通过后的展平方案。 */
    class Plan(
        val outW: Int,
        val outH: Int,
        val fgRatio: Float,
        val bendGain: Float,
        val quad: Array<Pt>,
        val edges: Edges
    ) {
        val describe: String
            get() = "fg=${"%.3f".format(fgRatio)} gain=${"%.4f".format(bendGain)} " +
                "quad=[%.0f,%.0f|%.0f,%.0f|%.0f,%.0f|%.0f,%.0f] → %dx%d".format(
                    quad[0].x, quad[0].y, quad[1].x, quad[1].y,
                    quad[2].x, quad[2].y, quad[3].x, quad[3].y, outW, outH
                )
    }

    /**
     * 判断 mask 是否为弯页，并给出输出尺寸。
     *
     * @param mask CV_8UC1，非零 = 纸面
     * @return null 表示不是弯页（或形不成可用四边形），调用方应完全回退旧路径
     */
    fun plan(mask: Mat, maxEdge: Int): Plan? {
        if (mask.type() != CvType.CV_8UC1) return null
        val w = mask.cols()
        val h = mask.rows()
        if (w < 64 || h < 64) return null

        val buf = ByteArray(w * h)
        mask.get(0, 0, buf)

        var fg = 0L
        for (b in buf) if (b.toInt() != 0) fg++
        val fgRatio = fg.toFloat() / (w * h)
        if (fgRatio < FG_MIN || fgRatio > FG_MAX) return null

        val edges = extractEdges(buf, w, h)

        val bendGain = curvatureGain(edges.bottomIdx, edges.bottom)
        if (bendGain < BEND_GAIN_MIN) return null

        val quad = quadFromEdges(edges, w, h) ?: return null

        val wTop = dist(quad[0], quad[1])
        val wBot = dist(quad[3], quad[2])
        val hL = dist(quad[0], quad[3])
        val hR = dist(quad[1], quad[2])
        var outW = max(wTop, wBot)
        var outH = max(hL, hR)
        if (outW < 32f || outH < 32f) return null
        val longest = max(outW, outH)
        if (longest > maxEdge) {
            val k = maxEdge / longest
            outW *= k
            outH *= k
        }
        return Plan(max(outW.toInt(), 16), max(outH.toInt(), 16), fgRatio, bendGain, quad, edges)
    }

    /**
     * 按 Plan 做 Coons remap。
     *
     * @param src 源图（任意通道，通常 RGBA）
     * @param mask 与 src 同尺寸的 CV_8UC1 纸面 mask，用于把纸面之外置白
     * @return 新 Mat，尺寸 outH×outW，类型同 src；调用方负责 release
     */
    fun remap(src: Mat, mask: Mat, plan: Plan): Mat {
        val outW = plan.outW
        val outH = plan.outH
        val e = plan.edges
        val quad = plan.quad

        val gw = oddKernel(min(e.topIdx.size, e.bottomIdx.size))
        val gh = oddKernel(min(e.leftIdx.size, e.rightIdx.size))

        val tSmooth = smooth(e.top, gw)
        val bSmooth = smooth(e.bottom, gw)
        val lSmooth = smooth(e.left, gh)
        val rSmooth = smooth(e.right, gh)

        val tl = quad[0]
        val tr = quad[1]
        val br = quad[2]
        val bl = quad[3]

        val denomW = if (outW > 1) (outW - 1).toFloat() else 1f
        val denomH = if (outH > 1) (outH - 1).toFloat() else 1f

        // 顶/底边界：x 线性铺开，y 取该 x 上的纸缘
        val xtTop = FloatArray(outW) { tl.x + (tr.x - tl.x) * it / denomW }
        val xtBot = FloatArray(outW) { bl.x + (br.x - bl.x) * it / denomW }
        val ytTop = FloatArray(outW) { interp(e.topIdx, tSmooth, xtTop[it]) }
        val ytBot = FloatArray(outW) { interp(e.bottomIdx, bSmooth, xtBot[it]) }

        // 左/右边界：y 线性铺开，x 取该 y 上的纸缘
        val ylLeft = FloatArray(outH) { tl.y + (bl.y - tl.y) * it / denomH }
        val ylRight = FloatArray(outH) { tr.y + (br.y - tr.y) * it / denomH }
        val xlLeft = FloatArray(outH) { interp(e.leftIdx, lSmooth, ylLeft[it]) }
        val xlRight = FloatArray(outH) { interp(e.rightIdx, rSmooth, ylRight[it]) }

        val dstMat = Mat(outH, outW, src.type(), Scalar(255.0, 255.0, 255.0, 255.0))
        var y0 = 0
        while (y0 < outH) {
            val y1 = min(y0 + BAND_ROWS, outH)
            val rows = y1 - y0
            val fx = FloatArray(rows * outW)
            val fy = FloatArray(rows * outW)
            for (y in y0 until y1) {
                val v = y / denomH
                val rowBase = (y - y0) * outW
                val leftAtY = xlLeft[y]
                val rightAtY = xlRight[y]
                val ylAtY = ylLeft[y]
                val yrAtY = ylRight[y]
                for (x in 0 until outW) {
                    val u = x / denomW
                    val blX = (1 - u) * (1 - v) * tl.x + u * (1 - v) * tr.x +
                        u * v * br.x + (1 - u) * v * bl.x
                    val blY = (1 - u) * (1 - v) * tl.y + u * (1 - v) * tr.y +
                        u * v * br.y + (1 - u) * v * bl.y
                    fx[rowBase + x] = (1 - v) * xtTop[x] + v * xtBot[x] +
                        (1 - u) * leftAtY + u * rightAtY - blX
                    fy[rowBase + x] = (1 - v) * ytTop[x] + v * ytBot[x] +
                        (1 - u) * ylAtY + u * yrAtY - blY
                }
            }
            val mx = Mat(rows, outW, CvType.CV_32F)
            val my = Mat(rows, outW, CvType.CV_32F)
            mx.put(0, 0, fx)
            my.put(0, 0, fy)

            val bandDst = Mat()
            Imgproc.remap(
                src, bandDst, mx, my,
                Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT,
                Scalar(255.0, 255.0, 255.0, 255.0)
            )

            // 纸面之外置白：书脊/桌面残影不该跟正文一起进输出
            val maskBand = Mat()
            Imgproc.remap(mask, maskBand, mx, my, Imgproc.INTER_NEAREST, Core.BORDER_CONSTANT, Scalar(0.0))
            val outside = Mat()
            Core.bitwise_not(maskBand, outside)
            val white = Mat(bandDst.size(), bandDst.type(), Scalar(255.0, 255.0, 255.0, 255.0))
            white.copyTo(bandDst, outside)

            white.release(); outside.release(); maskBand.release()
            mx.release(); my.release()

            val roi = dstMat.submat(y0, y1, 0, outW)
            if (roi.cols() != bandDst.cols() || roi.rows() != bandDst.rows() || roi.type() != bandDst.type()) {
                roi.release(); bandDst.release()
                dstMat.release()
                throw IllegalStateException(
                    "band roi 尺寸/类型不匹配：roi=${roi.cols()}x${roi.rows()}/${roi.type()} " +
                        "band=${bandDst.cols()}x${bandDst.rows()}/${bandDst.type()}"
                )
            }
            bandDst.copyTo(roi)
            roi.release()
            bandDst.release()
            y0 = y1
        }
        return dstMat
    }

    // ------------------------------------------------------------------
    // 边缘
    // ------------------------------------------------------------------

    /** 逐行取左右缘、逐列取上下缘；空行/空列直接不参与。 */
    fun extractEdges(buf: ByteArray, w: Int, h: Int): Edges {
        val lIdx = ArrayList<Float>(h)
        val lVal = ArrayList<Float>(h)
        val rIdx = ArrayList<Float>(h)
        val rVal = ArrayList<Float>(h)
        for (y in 0 until h) {
            val base = y * w
            var first = -1
            var last = -1
            for (x in 0 until w) {
                if (buf[base + x].toInt() != 0) {
                    if (first < 0) first = x
                    last = x
                }
            }
            if (first >= 0) {
                lIdx.add(y.toFloat()); lVal.add(first.toFloat())
                rIdx.add(y.toFloat()); rVal.add(last.toFloat())
            }
        }
        val tIdx = ArrayList<Float>(w)
        val tVal = ArrayList<Float>(w)
        val bIdx = ArrayList<Float>(w)
        val bVal = ArrayList<Float>(w)
        for (x in 0 until w) {
            var first = -1
            var last = -1
            var idx = x
            for (y in 0 until h) {
                if (buf[idx].toInt() != 0) {
                    if (first < 0) first = y
                    last = y
                }
                idx += w
            }
            if (first >= 0) {
                tIdx.add(x.toFloat()); tVal.add(first.toFloat())
                bIdx.add(x.toFloat()); bVal.add(last.toFloat())
            }
        }
        return Edges(
            lIdx.toFloatArray(), lVal.toFloatArray(),
            rIdx.toFloatArray(), rVal.toFloatArray(),
            tIdx.toFloatArray(), tVal.toFloatArray(),
            bIdx.toFloatArray(), bVal.toFloatArray()
        )
    }

    /**
     * 曲率增益 = (一次拟合残差 − 二次拟合残差) / 采样跨度。
     * 只取中间 76% 采样点，避开四角圆化/毛刺。
     */
    fun curvatureGain(idx: FloatArray, vals: FloatArray): Float {
        val n = idx.size
        if (n < 30) return 0f
        val lo = (n * 0.12).toInt()
        val hi = (n * 0.88).toInt()
        if (hi - lo < 20) return 0f
        val xs = FloatArray(hi - lo) { idx[lo + it] }
        val ys = FloatArray(hi - lo) { vals[lo + it] }
        val c1 = polyfit(xs, ys, 1) ?: return 0f
        val c2 = polyfit(xs, ys, 2) ?: return 0f
        var s1 = 0.0
        var s2 = 0.0
        for (i in xs.indices) {
            val x = xs[i].toDouble()
            val y = ys[i].toDouble()
            val p1 = c1[0] + c1[1] * x
            val p2 = c2[0] + c2[1] * x + c2[2] * x * x
            s1 += (p1 - y) * (p1 - y)
            s2 += (p2 - y) * (p2 - y)
        }
        val span = (xs.last() - xs.first()).toDouble()
        if (abs(span) < 1e-6) return 0f
        return ((sqrt(s1 / xs.size) - sqrt(s2 / xs.size)) / span).toFloat()
    }

    /** 最小二乘多项式拟合，返回低次→高次系数 [c0, c1, c2...]。 */
    fun polyfit(x: FloatArray, y: FloatArray, deg: Int): DoubleArray? {
        val n = x.size
        if (n < deg + 2) return null
        val m = deg + 1
        val a = Array(m) { DoubleArray(m + 1) }
        val pow = DoubleArray(2 * m)
        for (k in 0 until 2 * m) {
            var s = 0.0
            for (i in 0 until n) s += x[i].toDouble().pow(k)
            pow[k] = s
        }
        for (r in 0 until m) {
            for (c in 0 until m) a[r][c] = pow[r + c]
            var s = 0.0
            for (i in 0 until n) s += x[i].toDouble().pow(r) * y[i]
            a[r][m] = s
        }
        for (col in 0 until m) {
            var piv = col
            for (r in col + 1 until m) if (abs(a[r][col]) > abs(a[piv][col])) piv = r
            if (abs(a[piv][col]) < 1e-12) return null
            if (piv != col) {
                val t = a[piv]; a[piv] = a[col]; a[col] = t
            }
            val d = a[col][col]
            for (c in col..m) a[col][c] /= d
            for (r in 0 until m) {
                if (r == col) continue
                val f = a[r][col]
                if (f == 0.0) continue
                for (c in col..m) a[r][c] -= f * a[col][c]
            }
        }
        return DoubleArray(m) { a[it][m] }
    }

    /** 四条边各拟合直线，两两求交得 TL/TR/BR/BL。 */
    fun quadFromEdges(e: Edges, w: Int, h: Int): Array<Pt>? {
        val cL = fitLineMid(e.leftIdx, e.left, 0.10f, 0.90f) ?: return null
        val cR = fitLineMid(e.rightIdx, e.right, 0.10f, 0.90f) ?: return null
        val cT = fitLineMid(e.topIdx, e.top, 0.15f, 0.85f) ?: return null
        val cB = fitLineMid(e.bottomIdx, e.bottom, 0.15f, 0.85f) ?: return null
        val tl = intersect(cL, cT) ?: return null
        val tr = intersect(cR, cT) ?: return null
        val br = intersect(cR, cB) ?: return null
        val bl = intersect(cL, cB) ?: return null
        val lim = 0.35f
        for (p in arrayOf(tl, tr, br, bl)) {
            if (!p.x.isFinite() || !p.y.isFinite()) return null
            if (p.x < -w * lim || p.x > w * (1 + lim)) return null
            if (p.y < -h * lim || p.y > h * (1 + lim)) return null
        }
        return arrayOf(tl, tr, br, bl)
    }

    /** 取中间 [lo,hi] 区间拟合直线，返回 [b, m]（first = m·second + b）。 */
    fun fitLineMid(idx: FloatArray, vals: FloatArray, lo: Float, hi: Float): DoubleArray? {
        val n = idx.size
        if (n < 20) return null
        val a = (n * lo).toInt()
        val b = (n * hi).toInt()
        if (b - a < 15) return null
        val c = polyfit(idx.copyOfRange(a, b), vals.copyOfRange(a, b), 1) ?: return null
        return doubleArrayOf(c[0], c[1])
    }

    /** x = m1·y + b1 与 y = m2·x + b2 的交点。 */
    fun intersect(c1: DoubleArray, c2: DoubleArray): Pt? {
        val m1 = c1[1]; val b1 = c1[0]
        val m2 = c2[1]; val b2 = c2[0]
        val den = 1 - m1 * m2
        if (abs(den) < 1e-9) return null
        val x = (m1 * b2 + b1) / den
        val y = m2 * x + b2
        return Pt(x.toFloat(), y.toFloat())
    }

    // ------------------------------------------------------------------
    // 工具
    // ------------------------------------------------------------------

    private fun oddKernel(n: Int): Int = min(41, max(3, (n / 2) * 2 - 1))

    /** 一维高斯平滑（等价 cv2.GaussianBlur on (N,1)）。 */
    fun smooth(vals: FloatArray, k: Int): FloatArray {
        if (vals.size < 3) return vals.copyOf()
        val src = Mat(vals.size, 1, CvType.CV_32F)
        src.put(0, 0, vals)
        val dst = Mat()
        Imgproc.GaussianBlur(src, dst, Size(1.0, k.toDouble()), 0.0)
        val out = FloatArray(vals.size)
        dst.get(0, 0, out)
        src.release(); dst.release()
        return out
    }

    /** knots 升序线性插值。 */
    fun interp(knots: FloatArray, vals: FloatArray, q: Float): Float {
        val n = knots.size
        if (n == 0) return q
        if (n == 1) return vals[0]
        if (q <= knots[0]) return vals[0]
        if (q >= knots[n - 1]) return vals[n - 1]
        var lo = 0
        var hi = n - 1
        while (hi - lo > 1) {
            val mid = (lo + hi) ushr 1
            if (knots[mid] <= q) lo = mid else hi = mid
        }
        val dx = knots[hi] - knots[lo]
        if (abs(dx) < 1e-6f) return vals[lo]
        val t = (q - knots[lo]) / dx
        return vals[lo] * (1 - t) + vals[hi] * t
    }

    fun dist(a: Pt, b: Pt): Float {
        val dx = a.x - b.x
        val dy = a.y - b.y
        return sqrt(dx * dx + dy * dy)
    }
}

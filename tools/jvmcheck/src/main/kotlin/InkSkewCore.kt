package inkcheck

import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max

/**
 * ★★★ 本文件中的 estimateSkewFromGray / textInkMask / estimateOrientationFromGray /
 * projectionScore / percentileLevel / binarizeBlackWhite / sauvolaThreshold /
 * removeSmallComponents / estimateStrokeWidth / flattenResidual /
 * estimateBackgroundAt / percentile
 * 必须与 app 端（DocumentGeometry.kt / ScanEnhancer.kt）中的同名函数
 * **逐字一致**（sync_skew.py 在每次运行前校验，不一致即失败）。
 *
 * 修改算法时：先改 app 端源文件，再把同名函数原样复制过来。
 * 这里存在的唯一意义：让 Kotlin 端的 OpenCV 调用在桌面 JVM 上被真实执行 ——
 * v1.5.3 的教训：Python 复刻验证了算法逻辑，但 Kotlin 端的 API 签名错误
 * （Core.reduce 把 dtype 传到 rtype 位）只有真实执行才能暴露。
 */
import kotlin.math.min
object InkSkew {
    private fun estimateBackgroundAt(
        src: Mat,
        out: Mat,
        edge: Int,
        kDiv: Int,
        kMax: Int,
        sigmaDiv: Double
    ) {
        // ★ 在低分辨率上估计背景场。
        //   背景（光照）是低频信号，用 1/4 尺寸估计完全够，之后再放大回来
        //   —— 放大本身的插值就是一次平滑，正好替代原来昂贵的大 sigma 高斯。
        //   若直接在 4000px 上用 333px 形态学核 + sigma 166 高斯：
        //     · 形态学核 O(k²) 极慢；
        //     · GaussianBlur(ksize=0, sigma=166) 会自动生成约 997px 的核，
        //       单页要十几秒，完全不可用。
        //   降到 1000px 上估计后，核只有 ~83，整体快几十倍且更平滑。
        val longest = maxOf(src.cols(), src.rows())
        val small = Mat()
        val scaled = longest > edge
        try {
            if (scaled) {
                val f = edge.toDouble() / longest
                Imgproc.resize(src, small, Size(), f, f, Imgproc.INTER_AREA)
            } else {
                src.copyTo(small)
            }

            val sl = maxOf(small.cols(), small.rows())
            var k = (sl / kDiv).coerceIn(31, kMax)
            if (k % 2 == 0) k += 1

            val kernel = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE, Size(k.toDouble(), k.toDouble())
            )
            try {
                if (small.channels() == 3) {
                    val channels = ArrayList<Mat>(3)
                    Core.split(small, channels)
                    // 注意：这里绝对不能在循环内 release。
                    // Core.split 把三个通道分别写进 channels 里的 Mat，
                    // 循环里对每个 Mat 做完形态学闭运算与模糊后如果立刻 release()，
                    // 那么下面的 Core.merge 读到的就是已经释放的 native 缓冲 ——
                    // 结果要么抛异常，要么 merge 出一张损坏的背景图。
                    // 而异常会被 ScanPipeline 的 runCatching 吞掉并回退原图，
                    // 表现出来就是"去阴影没有任何效果"。
                    // 正确做法是在 merge 之后统一释放。
                    for (ch in channels) {
                        Imgproc.morphologyEx(ch, ch, Imgproc.MORPH_CLOSE, kernel)
                        // sigma 随核缩放但封顶：block 已经在低分辨率上，
                        // 不需要原来 k/2 那么大的 sigma
                        Imgproc.GaussianBlur(ch, ch, Size(0.0, 0.0), (k / sigmaDiv).coerceAtLeast(3.0))
                    }
                    Core.merge(channels, small)
                    channels.forEach { it.release() }
                } else {
                    Imgproc.morphologyEx(small, small, Imgproc.MORPH_CLOSE, kernel)
                    Imgproc.GaussianBlur(small, small, Size(0.0, 0.0), (k / sigmaDiv).coerceAtLeast(3.0))
                }
            } finally {
                kernel.release()
            }

            // 放大回原尺寸（插值即平滑）
            if (scaled) {
                Imgproc.resize(
                    small, out, Size(src.cols().toDouble(), src.rows().toDouble()),
                    0.0, 0.0, Imgproc.INTER_LINEAR
                )
            } else {
                small.copyTo(out)
            }

            // 防止背景为 0 导致后面除法出现 Inf/NaN
            Core.max(out, Scalar(1.0, 1.0, 1.0), out)
        } finally {
            small.release()
        }
    }

private const val BG_ESTIMATE_EDGE = 1000

private const val BG_K_DIV = 12

private const val BG_K_MAX = 151

private const val BG_SIGMA_DIV = 6.0

    fun binarizeBlackWhite(gray: Mat, out: Mat, kWeak: Double = BIN_K_WEAK) {
        val g32 = Mat()
        gray.convertTo(g32, org.opencv.core.CvType.CV_32F)

        val mean = Mat()
        val sq = Mat()
        val meanSq = Mat()
        val std = Mat()
        val tStrong = Mat()
        val tWeak = Mat()
        val strong = Mat()
        val weak = Mat()
        try {
            // 窗口 = 长边/65（4000px 页面 → 61px ≈ 1~2 个字），夹取 15~201。
            val longest = maxOf(gray.cols(), gray.rows())
            var win = (longest / 65).coerceIn(15, 201)
            if (win % 2 == 0) win += 1
            val kSize = Size(win.toDouble(), win.toDouble())

            Imgproc.boxFilter(g32, mean, org.opencv.core.CvType.CV_32F, kSize)
            Core.multiply(g32, g32, sq)
            Imgproc.boxFilter(sq, meanSq, org.opencv.core.CvType.CV_32F, kSize)

            // std = sqrt(max(meanSq - mean², 0))
            Core.multiply(mean, mean, sq)
            Core.subtract(meanSq, sq, std)
            Core.max(std, Scalar(0.0), std)
            val sqrtStd = Mat()
            Core.sqrt(std, sqrtStd)
            sqrtStd.copyTo(std)
            sqrtStd.release()

            // T(k) = mean*(1-k) + mean*std*k/R
            sauvolaThreshold(mean, std, tStrong, BIN_K_STRONG)
            sauvolaThreshold(mean, std, tWeak, kWeak)

            // strong / weak：g < T 即墨（compare/CMP_LT 输出 0/255）
            Core.compare(g32, tStrong, strong, Core.CMP_LT)
            Core.compare(g32, tWeak, weak, Core.CMP_LT)
        } finally {
            g32.release(); mean.release(); sq.release()
            meanSq.release(); std.release(); tStrong.release(); tWeak.release()
        }

        // 传递闭包：seed 从 strong 出发，迭代 dilate 后与 weak 求交。
        val seed = Mat()
        val grown = Mat()
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
        try {
            strong.copyTo(seed)
            var prevCount = -1
            // ★ v1.5.47：上限从 64 轮收紧到 2 轮。原上限会把「弱阈值 ∩ 强种子邻域」
            //   沿纸面灰度一路传播：右侧装订阴影处的纸灰虽高于强阈值，却低于弱
            //   阈值，64 轮后整条暗带被判成墨（真机 p2 吞掉每行最后一字）。
            //   字内 1~2px 断笔只需 1~2 轮即可缝合；实测 2 轮与 64 轮的目标行
            //   rms 完全相同（14.39），但右侧带墨占比 13.76%→11.33%，
            //   肉眼 A/B 黑楔消失、行末最后一字完整。
            for (i in 0 until 2) {
                Imgproc.dilate(seed, grown, kernel)
                Core.min(grown, weak, grown)   // 0/255 掩膜的 min 即按位与
                val cnt = Core.countNonZero(grown)
                grown.copyTo(seed)
                if (cnt == prevCount) break    // 收敛 = 闭包完成
                prevCount = cnt
            }
            // seed 是「墨=255」（compare/CMP_LT 的自然输出），反转为约定极性：
            // 纸=255 / 墨=0。★ v1.5.5 首版漏了这一步 —— 输出黑纸白字，
            // 且 CC 去噪在错误极性下完全失效。由 jvmcheck 的 Python 对拍用例
            // 抓住（黑占比 84.5% vs 基线 15.5%）。
            Core.bitwise_not(seed, out)
        } finally {
            seed.release(); grown.release(); kernel.release()
            strong.release(); weak.release()
        }

        // CC 面积去噪替代 median3：清孤立噪点（墨掩膜里的小前景块），不伤细笔画。
        // 顺带估算平均笔画宽度，供摩尔纹滤波确定核上限（v1.5.8）。
        var strokeW = 10.0
        val inkMask = Mat()
        try {
            Core.bitwise_not(out, inkMask)   // 墨=255
            removeSmallComponents(inkMask, BIN_MIN_AREA)
            Core.bitwise_not(inkMask, out)
            strokeW = estimateStrokeWidth(inkMask)
        } finally {
            inkMask.release()
        }

        // 开-闭滤波去摩尔纹（v1.5.6，用户反馈"屏幕拍摄黑白输出波纹状细线"）：
        // 屏摄的低幅摩尔纹在**亮度上与文字不可分**（实测波纹区局部 std≈66 vs
        // 文字区 65，diag_moire_sep.py），调阈值/预中值都无效 —— 只能按形态
        // 结构区分：波纹是 1~3px 的暗细线，文字笔画粗得多。close 删除宽度
        // 小于核的暗细线，open 恢复笔画间的白间隙，核随分辨率缩放。
        //
        // ★ v1.5.8（用户反馈"黑白处理后笔画断续严重"，影印小字文档）：
        // close 对"宽度 < 核"的暗线一视同仁 —— 细笔画也是暗细线！分辨率
        // 核（4000px → 4）对大字文档无伤，但对笔画只有 2~3px 的小字页会把
        // 笔画整条删断。因此核上限改为 min(分辨率核, 笔画宽度-1)：
        // 笔画越细核越小，细到 <4px（估宽 ≤3）直接跳过滤波 —— 宁可保留
        // 摩尔纹也不吃笔画。粗笔画页（屏摄报告等）核不变，去纹能力不受影响。
        val resK = (maxOf(out.cols(), out.rows()) / 1000).coerceIn(3, 6)
        val moireK = minOf(resK, (strokeW - 1.0).toInt()).coerceIn(1, 6)
        if (moireK >= 3) {
            val moireKern = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE, Size(moireK.toDouble(), moireK.toDouble())
            )
            try {
                Imgproc.morphologyEx(out, out, Imgproc.MORPH_OPEN, moireKern)
                Imgproc.morphologyEx(out, out, Imgproc.MORPH_CLOSE, moireKern)
            } finally {
                moireKern.release()
            }
        }

        // 贴边黑带清理（v1.5.8，影印书页真机反馈输出顶部有实心黑带）：
        // 矫正框比纸边大一圈时，框外的深色桌布/垫布二值化后成为贴边实心黑带。
        // 三条件同时满足才清理 —— 正文笔画（块黑密度 P95 仅 0.21）和页内插图
        // 都不可能同时「贴边 + 横跨 ≥95% 画幅 + 面积 ≥0.5%」：
        //   1. 黑色连通域贴画幅边缘；
        //   2. 横带（宽 ≥95%W 且厚 ≥1%H）或竖带（高 ≥95%H 且宽 ≥1%W）；
        //   3. 面积 ≥ 0.5% 画幅。
        removeBorderBands(out)

        // ★ v1.5.35（真机 p61 对拍 WPS 两轮反馈"顶部仍有乱纹"）：乱纹清理必须
        // 在桥接 close **之前**执行。v70 的实机输出证明：3×3 close 把顶部乱纹与
        // 首行正文粘连成一个巨型连通域（实测 2171×320px、面积 11.8 万），旧的
        // 「行带」判据面对合并后的大块只能见 h=318/墨占比 0.215 → STOP，零清理。
        // 在 close 之前乱纹仍是独立小 CC，按形状判据可精准擦除。详见注释。
        removeSpeckleRows(out)

        // 页尾纸外桌面乱纹清理（v1.5.38）：先定最后一个文字样 CC，空白带之后
        // 的稀疏碎块整片涂白，恢复 WPS 那种干净页脚。必须在桥接之前执行。
        removeNoiseTail(out)

        // 墨内微隙桥接（v1.5.9）：墨极性 3×3 close 只填墨内部的 1~2px 空隙，
        // 对细笔画的断裂是"缝合"而不是"删除"（纸极性 close 会删细线，极性
        // 不能反）。随后重做 CC 去噪清掉桥接引入的噪点粘连。
        // 离线标定（diag_printpage.py）：normal/sharp/screen/text_photo 四档
        // 黑占比变化 ≤0.1%，CC 一致下降 1~5%，无糊化副作用。
        val bridgeInk = Mat()
        try {
            Core.bitwise_not(out, bridgeInk)
            // ★ v1.5.47：桥接核仍用椭圆 3×3。试过矩形 4×4：对大字号页能把
            //   量尺 rms 14.4→10.4，但在 jvmcheck 的密集小字样本上把相邻字
            //   粘成一团（CC 1449→741、765→457，跌出 ±20% 基线），
            //   违反「不伤字形」铁律，故不落地。
            val k3 = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(3.0, 3.0))
            try {
                Imgproc.morphologyEx(bridgeInk, bridgeInk, Imgproc.MORPH_CLOSE, k3)
            } finally {
                k3.release()
            }
            removeSmallComponents(bridgeInk, BIN_MIN_AREA)
            Core.bitwise_not(bridgeInk, out)
        } finally {
            bridgeInk.release()
        }
    }

    private fun removeBorderBands(binimg: Mat) {
        val w = binimg.cols()
        val h = binimg.rows()
        val ink = Mat()
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        try {
            Core.bitwise_not(binimg, ink)   // 墨=255
            val n = Imgproc.connectedComponentsWithStats(ink, labels, stats, centroids)

            // 典型字高（v1.5.26）：取所有"像字"连通域高度的中位数。用于区分
            // 单个汉字（宽高约 0.8~1.3×medH）和页面下缘外的背景暗块（≥1.5×）。
            val heights = ArrayList<Double>()
            for (i in 1 until n) {
                val a = stats.get(i, 4)[0]
                val ch = stats.get(i, 3)[0]
                if (a >= 60.0 && ch >= h * 0.004 && ch <= h * 0.08) heights.add(ch)
            }
            val medH = if (heights.size >= 12) {
                heights.sort()
                heights[heights.size / 2]
            } else 0.0

            val remove = BooleanArray(n)
            var any = false
            // 顶部书脊暗带的下沿（v1.5.36）：带内的横向短划多为**独立**小 CC，
            // 只删大边框会留下满屏乱纹。命中 topBand 后把整条带自顶向下全清。
            var topBandBottom = 0
            for (i in 1 until n) {
                // stats 列：0=LEFT 1=TOP 2=WIDTH 3=HEIGHT 4=AREA
                val x = stats.get(i, 0)[0]
                val y = stats.get(i, 1)[0]
                val cw = stats.get(i, 2)[0]
                val ch = stats.get(i, 3)[0]
                val area = stats.get(i, 4)[0]
                val touches = x == 0.0 || y == 0.0 || x + cw >= w || y + ch >= h
                val fill = if (cw > 0.0 && ch > 0.0) area / (cw * ch) else 1.0

                // 页面下缘外的背景暗块（v1.5.26）：书页弯曲/相邻页在二值图里
                // 形成**不贴画幅边**的近方形大块，旧的 bottomArc 只管贴边薄弧，
                // innerArc 又要求宽 ≥20%画幅，两者都漏。真机形态（work 输出尺度）：
                //   p36 右下 L 形块 135×121（字高 58 的 2.3×）；
                //   p46 左下撕裂块 137×257、中间碎块 197×154 / 84×111（字高 65）。
                // 单个汉字宽高都是 0.8~1.3×medH，页码块同样 ≤1.3×，
                // 所以用 "宽或高 ≥1.5×medH 且块高 ≥1×medH" 可干净分开。
                // 校验：2 张 WPS 黄金页 + 2 张小字号 text_photo 零误伤；
                // 面积门槛不能降到 0.00012·wh —— 小字号页的标点会被误删。
                // v1.5.26b 分档：扫描大图（字高 ≥30px）的页外碎片可能只有
                //   半行字高（真机 p36 93×35，medH=58），放宽到 0.5×medH 才清得掉；
                //   小字号图（medH<30）的标点正好落在这个区间，必须保持 1×medH，
                //   同时面积门槛维持 0.0002，否则横排标点会被误删。
                val largeType = medH >= 30.0
                val minBlobH = if (largeType) 0.5 * medH else medH
                val minBlobArea = w * h * if (largeType) 0.00012 else 0.0002
                val bottomBlob = medH > 0.0 && y >= h * 0.85 &&
                    kotlin.math.max(cw, ch) >= 1.5 * medH && ch >= minBlobH &&
                    fill <= 0.60 && area >= minBlobArea
                if (bottomBlob) {
                    remove[i] = true
                    any = true
                    continue
                }

                // 内部细长伪影线（v1.5.23，真机书页照片）：弯曲书页的页边/书脊
                // 被 quad 框进画面内部，二值化后成细长黑线，**不贴画幅边缘**，
                // 旧判据因 touches=false 直接跳过。真机样本形态：
                //   底弧 cw=44%W/ch=3%H/fill=0.17，紧贴最后一行正文上方；
                //   书脊竖线 cw=10px/ch=14%H/fill=0.67。
                // 正文不可能形成这种极端长宽比（字块 fill 0.41~0.78、近方形），
                // 离线在 3 张 WPS 黄金正常页 0 误伤、真机样本精准命中 2 条。
                // ★ 只清"独立连通域"的伪影线：与正文粘连的弧线（fill 更高、
                //   已并入大字块）不动，避免伤字——那类须在几何裁边阶段根治。
                // v1.5.24：大弯曲页的底弧整块高 6.3%H（弧两端下垂 + 中间污迹），
                // 旧 5%H 上限漏检；放宽到 8%H 并按 fill≤0.22 收紧补偿。
                // 校验：3 张 WPS 黄金页仍 0 命中，p46 橡胶页 22614px 底弧整块命中。
                // v1.5.27：innerArc 必须限定在页面下部。真机 p47（合同扫描件）
                // 的正文行带被手写波浪下划线连成一个 1846×154、fill=0.17 的
                // 连通域，形态与底部暗弧完全一致，旧规则整行删除造成大面积掉字。
                // 正文行都在上部 2/3；底部暗弧/撕裂块在 y≥0.80H。取 0.70 兼顾。
                val innerArc = !touches && y >= h * INNER_ARC_MIN_Y_RATIO &&
                    cw >= w * 0.20 && ch <= h * 0.08 &&
                    fill <= 0.22 && area >= w * h * 0.0005
                val innerVert = !touches && ch >= h * 0.12 && cw <= w * 0.012 &&
                    fill <= 0.85 && area >= w * h * 0.0003
                // 贴左边缘的装订阴影带（v1.5.32，真机 p60）：弯曲书页的装订缝
                // 在二值图里不是细线，而是一条 x≈0、宽 3~4%W、纵贯全页 93%H 的
                // 低填充波浪带（实测 x=4/w=104/h=3733/fill=0.19，面积 0.76%画幅）。
                // 旧 innerVert 要求 cw≤1.2%W，这类宽阴影带漏检；而 leftArc 又要求
                // 贴边且 fill≤0.92 但 ch 无下限、会被正文误判风险限制不敢放宽。
                // 本判据用「不贴边 + 纵贯 ≥30%H + 高宽比≥8 + 靠左 6%W + 低填充」
                // 五重收紧：正文/表格/页码列都不可能同时满足（纵贯全页 + fill≤0.45）。
                // 离线在 p36/p46/p47/p48/p58/p59 六页零命中，p60 精准命中 1 条。
                val gutterBand = !touches && ch >= h * 0.30 && ch >= cw * 8.0 &&
                    x <= w * 0.02 && x + cw <= w * 0.06 &&
                    fill <= 0.45 && area >= w * h * 0.0001
                if (innerArc || innerVert || gutterBand) {
                    remove[i] = true
                    any = true
                    continue
                }

                if (!touches) continue
                val horizontal = area >= w * h * 0.005 && cw >= w * 0.95 && ch >= h * 0.005
                val vertical = area >= w * h * 0.005 && ch >= h * 0.95 && cw >= w * 0.005

                // ★ v1.5.36（真机 p61 对拍 WPS 三轮"顶部乱纹"的根因）：原书页顶端
                // 的书脊/封面暗带被 quad 框进画面，二值化后是一个贴顶边、横跨
                // 94.6%W、高 8.4%H、fill 仅 0.167 的低填充巨型 CC，内部夹大量
                // 横向短划 —— 这才是用户看到的"乱纹"，而非散落污渍。旧判据两
                // 头落空：horizontal 要 ≥95%W（差 0.4%），topArc 要 ≤4%H（超
                // 一倍）。补一条"贴顶 + 宽 ≥80%W + 厚 3%~15%H + 低填充 + 面积
                // ≥0.4%画幅"判据。真文字行不可能连成横跨 80% 画幅的单一 CC；
                // 灰底表头/整页插图填充率远高于 0.5。离线在桥接前执行点对 8 页
                // 验证：p61 精准命中 1 条，p36/p46/p47/p48/p58/p59/p60 零命中。
                val topBand = y == 0.0 && cw >= w * 0.80 &&
                    ch >= h * 0.03 && ch <= h * 0.15 &&
                    fill <= 0.50 && area >= w * h * 0.004

                // 弯曲纸边残留的弧线/细边不需要横跨 95% 画幅。真机 WPS 对拍
                // 样张中：顶弧仅 77% 宽/0.40% 面积、底弧 34% 宽/0.17%、
                // 左边线 23% 高/0.055%，旧判据全部漏掉。补充"贴边 + 薄长 +
                // 非实心"判据；fill≤92% 避免误删贴边实心表格线，正文的
                // 独立字块也无法形成这种横跨 20% 画幅的单一连通域。
                val curved = fill <= 0.92
                val topArc = y == 0.0 && cw >= w * 0.20 && ch <= h * 0.04 &&
                    area >= w * h * 0.0005 && curved
                val bottomArc = y + ch >= h && cw >= w * 0.20 && ch <= h * 0.04 &&
                    area >= w * h * 0.0005 && curved
                val leftArc = x == 0.0 && ch >= h * 0.15 && cw <= w * 0.02 &&
                    area >= w * h * 0.0002 && curved
                val rightArc = x + cw >= w && ch >= h * 0.15 && cw <= w * 0.02 &&
                    area >= w * h * 0.0002 && curved
                if (horizontal || vertical || topBand || topArc || bottomArc ||
                    leftArc || rightArc) {
                    remove[i] = true
                    any = true
                    if (topBand) topBandBottom = maxOf(topBandBottom, (y + ch).toInt())
                }
            }

            // 竖线碎片合并（v1.5.25）：书脊线常被文字行截断成几段，单段高度
            // 不足 0.12H 而漏检。把 x 中心相近的独立窄竖条按高度累加，
            // 总高 ≥ 0.12H 即整组清除（同页表格细线也被这样打断的可能性极低：
            // 候选要求 fill ≤ 0.85 且宽 ≤ 1.2%W）。p36 真机样本：9x187 + 10x272
            // → 合并 0.239H 整条清除；3 张 WPS 黄金页无任何窄竖条候选，零误伤。
            run {
                val cand = ArrayList<DoubleArray>()   // xCenter, y0, y1, idx
                for (i in 1 until n) {
                    // 已由 innerVert 单独判中的段也要收进候选：书脊线常只被
                    // 判中较长的一段，剩下短的必须靠合并补齐，否则整条清不净。
                    val x = stats.get(i, 0)[0]
                    val y = stats.get(i, 1)[0]
                    val cw = stats.get(i, 2)[0]
                    val ch = stats.get(i, 3)[0]
                    val area = stats.get(i, 4)[0]
                    val touches = x == 0.0 || y == 0.0 || x + cw >= w || y + ch >= h
                    if (touches) continue
                    val fill = if (cw > 0.0 && ch > 0.0) area / (cw * ch) else 1.0
                    if (cw <= w * 0.012 && fill <= 0.85 && ch >= h * 0.03 &&
                        area >= w * h * 0.0001
                    ) {
                        cand.add(doubleArrayOf(x + cw / 2.0, y, y + ch, i.toDouble()))
                    }
                }
                cand.sortBy { it[0] }
                var gi = 0
                while (gi < cand.size) {
                    var gj = gi
                    var totalH = 0.0
                    while (gj < cand.size &&
                        kotlin.math.abs(cand[gj][0] - cand[gi][0]) <= w * 0.01
                    ) {
                        totalH += cand[gj][2] - cand[gj][1]
                        gj++
                    }
                    if (gj - gi >= 2 && totalH >= h * 0.12) {
                        for (k in gi until gj) remove[cand[k][3].toInt()] = true
                        any = true
                    }
                    gi = gj
                }
            }
            if (!any) return
            val labRow = IntArray(w)
            val row = ByteArray(w)
            for (y in 0 until h) {
                if (y < topBandBottom) {
                    // 书脊带整条清零：连大 CC 内的独立短划一并去掉（WPS 的裁边效果）
                    java.util.Arrays.fill(row, 0.toByte())
                    ink.put(y, 0, row)
                    continue
                }
                labels.get(y, 0, labRow)
                ink.get(y, 0, row)
                var changed = false
                for (x in 0 until w) {
                    val l = labRow[x]
                    if (l != 0 && remove[l]) {
                        row[x] = 0        // 删除 = 墨清零（黑带变白）
                        changed = true
                    }
                }
                if (changed) ink.put(y, 0, row)
            }
            Core.bitwise_not(ink, binimg)
        } finally {
            ink.release(); labels.release(); stats.release(); centroids.release()
        }
    }

    private fun removeSpeckleRows(binimg: Mat) {
        val w = binimg.cols()
        val h = binimg.rows()
        val scanLimit = kotlin.math.min(h, kotlin.math.ceil(h * SPECK_TOP_FRAC).toInt())
        if (scanLimit <= 0) return
        val ink = Mat()
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        try {
            Core.bitwise_not(binimg, ink)   // 墨=255
            val n = Imgproc.connectedComponentsWithStats(ink, labels, stats, centroids)
            // stats 列：0=LEFT 1=TOP 2=WIDTH 3=HEIGHT 4=AREA —— 宽扁小碎块正是乱纹形态
            var clearedAny = false
            for (i in 1 until n) {
                val x0 = stats.get(i, 0)[0]
                val y0 = stats.get(i, 1)[0]
                val cw = stats.get(i, 2)[0]
                val chh = stats.get(i, 3)[0]
                val area = stats.get(i, 4)[0]
                if (y0 + chh > scanLimit) continue          // CC 必须完全位于顶部带内
                if (chh > SPECK_HMAX || cw < SPECK_WMIN) continue
                val fill = if (cw > 0.0 && chh > 0.0) area / (cw * chh) else 1.0
                if (fill > SPECK_FILL_MAX) continue
                // 命中乱纹：整框涂白（CC 外接框内其余像素本就是纸白）
                val zero = ByteArray(kotlin.math.ceil(cw).toInt())
                for (yy in kotlin.math.floor(y0).toInt() until kotlin.math.ceil(y0 + chh).toInt()) {
                    ink.put(yy, kotlin.math.floor(x0).toInt(), zero)
                }
                clearedAny = true
            }
            if (!clearedAny) return
            Core.bitwise_not(ink, binimg)
        } finally {
            ink.release(); labels.release(); stats.release(); centroids.release()
        }
    }

    private fun removeNoiseTail(binimg: Mat) {
        val w = binimg.cols()
        val h = binimg.rows()
        if (w < 40 || h < 40) return
        val ink = Mat()
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        try {
            Core.bitwise_not(binimg, ink)   // 墨=255
            val n = Imgproc.connectedComponentsWithStats(ink, labels, stats, centroids)
            val hMin = h * TAIL_TEXT_H_FRAC
            val aMin = h * TAIL_TEXT_AREA_FRAC
            var lastTextBottom = -1.0
            for (i in 1 until n) {
                val cw = stats.get(i, 2)[0]
                val ch = stats.get(i, 3)[0]
                val area = stats.get(i, 4)[0]
                if (ch < hMin || area < aMin) continue
                val fill = if (cw > 0.0 && ch > 0.0) area / (cw * ch) else 1.0
                if (fill < TAIL_TEXT_FILL_MIN) continue
                val bottom = stats.get(i, 1)[0] + ch
                if (bottom > lastTextBottom) lastTextBottom = bottom
            }
            if (lastTextBottom < 0.0) return

            val rowInk = IntArray(h)
            val row = ByteArray(w)
            for (y in 0 until h) {
                ink.get(y, 0, row)
                var c = 0
                for (x in 0 until w) if (row[x] != 0.toByte()) c++
                rowInk[y] = c
            }
            val blank = kotlin.math.max(2, (w * 0.005).toInt())
            val gap = kotlin.math.max(20, (h * TAIL_GAP_FRAC).toInt())
            var y = lastTextBottom.toInt()
            var tailStart = -1
            while (y < h) {
                if (rowInk[y] <= blank) {
                    val s = y
                    while (y < h && rowInk[y] <= blank) y++
                    if (y - s >= gap) {
                        tailStart = y
                        break
                    }
                } else {
                    y++
                }
            }
            if (tailStart < 0 || h - tailStart < h * TAIL_MIN_H_FRAC) return
            var tailInk = 0L
            for (yy in tailStart until h) tailInk += rowInk[yy].toLong()
            val density = tailInk.toDouble() / ((h - tailStart).toDouble() * w.toDouble())
            if (density <= 0.0 || density > TAIL_MAX_DENSITY) return
            val zero = ByteArray(w)
            for (yy in tailStart until h) ink.put(yy, 0, zero)
            Core.bitwise_not(ink, binimg)
        } finally {
            ink.release(); labels.release(); stats.release(); centroids.release()
        }
    }

    private fun estimateStrokeWidth(inkMask: Mat): Double {
        val small = Mat()
        try {
            val longest = maxOf(inkMask.cols(), inkMask.rows())
            val f = if (longest > 800) 800.0 / longest else 1.0
            if (f < 1.0) {
                Imgproc.resize(
                    inkMask, small, Size(inkMask.cols() * f, inkMask.rows() * f),
                    0.0, 0.0, Imgproc.INTER_AREA
                )
                Imgproc.threshold(small, small, 127.0, 255.0, Imgproc.THRESH_BINARY)
            } else {
                inkMask.copyTo(small)
            }
            if (Core.countNonZero(small) == 0) return 10.0
            val dist = Mat()
            try {
                Imgproc.distanceTransform(small, dist, Imgproc.DIST_L2, 3)
                val mean = Core.mean(dist, small).`val`[0]
                return mean * 4.0
            } finally {
                dist.release()
            }
        } finally {
            small.release()
        }
    }

    private fun sauvolaThreshold(mean: Mat, std: Mat, out: Mat, k: Double) {
        val t2 = Mat()
        try {
            Core.multiply(mean, std, t2, k / BIN_R)
            Core.multiply(mean, Scalar(1.0 - k), out)
            Core.add(out, t2, out)
        } finally {
            t2.release()
        }
    }

    private fun removeSmallComponents(mask: Mat, minArea: Int) {
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        try {
            val n = Imgproc.connectedComponentsWithStats(mask, labels, stats, centroids)
            if (n <= 1) return
            // stats 列：0=LEFT 1=TOP 2=WIDTH 3=HEIGHT 4=AREA
            val small = BooleanArray(n)
            var any = false
            for (i in 1 until n) {
                if (stats.get(i, Imgproc.CC_STAT_AREA)[0] < minArea) {
                    small[i] = true
                    any = true
                }
            }
            if (!any) return
            val w = mask.cols()
            val labRow = IntArray(w)
            val row = ByteArray(w)
            for (y in 0 until mask.rows()) {
                labels.get(y, 0, labRow)
                mask.get(y, 0, row)
                var changed = false
                for (x in 0 until w) {
                    val l = labRow[x]
                    if (l != 0 && small[l]) {
                        row[x] = 0        // 删除 = 前景清零
                        changed = true
                    }
                }
                if (changed) mask.put(y, 0, row)
            }
        } finally {
            labels.release(); stats.release(); centroids.release()
        }
    }

    fun eraseColoredInk(bgr: Mat) {
        val channels = ArrayList<Mat>(3)
        Core.split(bgr, channels)
        val r = channels[2]
        val g = channels[1]
        val b = channels[0]
        val maxc = Mat()
        val minc = Mat()
        val chroma = Mat()
        val sat = Mat()
        val sat8 = Mat()
        val colored = Mat()
        val satOk = Mat()
        val bright = Mat()
        val filled = Mat()
        try {
            // chroma = max - min
            Core.max(r, g, maxc)
            Core.max(maxc, b, maxc)
            Core.min(r, g, minc)
            Core.min(minc, b, minc)
            Core.subtract(maxc, minc, chroma)

            // sat = chroma / max（0~1）：归一化是逐通道除法，chroma 与 max 同倍
            // 放大、比值近似不变 —— 用它挡住"暖黄纸"与"暗部放大"两类误报
            val maxcF = Mat()
            val chromaF = Mat()
            try {
                maxc.convertTo(maxcF, org.opencv.core.CvType.CV_32F)
                Core.max(maxcF, Scalar(1.0), maxcF)
                chroma.convertTo(chromaF, org.opencv.core.CvType.CV_32F)
                Core.divide(chromaF, maxcF, sat)
            } finally {
                maxcF.release(); chromaF.release()
            }
            Core.multiply(sat, Scalar(255.0), sat)
            sat.convertTo(sat8, org.opencv.core.CvType.CV_8U)

            // 彩色 = 色度够高 且 饱和度够高 且 不是太暗（避免误删带色偏的印刷黑字）
            Imgproc.threshold(chroma, colored, INK_CHROMA_THRESH, 255.0, Imgproc.THRESH_BINARY)
            Imgproc.threshold(sat8, satOk, INK_SAT_THRESH * 255.0, 255.0, Imgproc.THRESH_BINARY)
            Core.min(colored, satOk, colored)   // 0/255 掩膜的 min = 按位与
            Imgproc.threshold(maxc, bright, INK_VALUE_THRESH, 255.0, Imgproc.THRESH_BINARY)
            Core.min(colored, bright, colored)

            // 连通域过滤：把要保留的大色块从掩膜清掉，只留手写/荧光笔待擦
            filterColoredComponents(colored, maxOf(bgr.cols(), bgr.rows()))

            // ★ 擦除用"形态学闭运算填充"而不是纯白：直接置 255 会抬高局部均值
            //   → Sauvola 阈值随之上移 → 反而把更多像素判成墨（实测 book2 黑占比
            //   7.05%→9.40%，jvmcheck 无损性对拍抓住）。闭运算（先膨胀后腐蚀）
            //   用邻域最大值填掉比核窄的暗笔迹 —— 填进去的就是周围纸色；且对
            //   均匀纸面是**恒等变换**（邻域同值，取 max 再取 min 仍是原值），
            //   所以纸面误判不会造成任何扰动。
            //   （曾试"大核高斯模糊当填充源"：核一大就把整片结构抹平，
            //   text_photo 反而被推高到 0.693%；inpaint 在 OpenCV Java 里属于
            //   photo 模块而非 imgproc，不可用，故用形态学闭运算。）
            var k = (maxOf(bgr.cols(), bgr.rows()) / INK_CLOSE_DIV).coerceIn(3, 41)
            if (k % 2 == 0) k += 1
            val closeKern = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE, Size(k.toDouble(), k.toDouble())
            )
            try {
                Imgproc.morphologyEx(bgr, filled, Imgproc.MORPH_CLOSE, closeKern)
            } finally {
                closeKern.release()
            }
            filled.copyTo(bgr, colored)
        } finally {
            maxc.release(); minc.release(); chroma.release(); sat.release()
            sat8.release(); colored.release(); satOk.release()
            bright.release(); filled.release()
            channels.forEach { it.release() }
        }
    }

    fun eraseMaskedRegion(bgr: Mat, mask: Mat) {
        val dil = Mat()
        val filled = Mat()
        var dilKern: Mat? = null
        var closeKern: Mat? = null
        try {
            val longEdge = maxOf(bgr.cols(), bgr.rows())
            var dk = (longEdge / INK_MASK_DIL_DIV).coerceIn(3, 41)
            if (dk % 2 == 0) dk += 1
            dilKern = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE, Size(dk.toDouble(), dk.toDouble())
            )
            Imgproc.dilate(mask, dil, dilKern)

            var k = (longEdge / INK_CLOSE_DIV).coerceIn(3, 41)
            if (k % 2 == 0) k += 1
            closeKern = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE, Size(k.toDouble(), k.toDouble())
            )
            Imgproc.morphologyEx(bgr, filled, Imgproc.MORPH_CLOSE, closeKern)
            filled.copyTo(bgr, dil)
        } finally {
            dil.release(); filled.release()
            dilKern?.release(); closeKern?.release()
        }
    }

    private fun filterColoredComponents(mask: Mat, longEdge: Int) {
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        try {
            val n = Imgproc.connectedComponentsWithStats(mask, labels, stats, centroids)
            if (n <= 1) return
            val w = mask.cols()
            val h = mask.rows()
            // 面积阈值随分辨率缩放：在 4000px 长边基准上取 INK_KEEP_AREA_BASE，
            // 其它分辨率按 (longEdge/4000)² 缩放（面积 ∝ 像素²）。
            val f = longEdge / 4000.0
            val minArea = (f * f * INK_KEEP_AREA_BASE).toInt().coerceAtLeast(1)
            // 先一次性收集要保留的标签，再单遍扫描清掩膜（避免逐组件全图扫描）
            val keep = BooleanArray(n)
            var anyKeep = false
            for (i in 1 until n) {
                // stats 列：0=LEFT 1=TOP 2=WIDTH 3=HEIGHT 4=AREA
                val area = stats.get(i, Imgproc.CC_STAT_AREA)[0]
                val cw = stats.get(i, Imgproc.CC_STAT_WIDTH)[0]
                val ch = stats.get(i, Imgproc.CC_STAT_HEIGHT)[0]
                val boxArea = cw * ch
                val fill = if (boxArea > 0) area / boxArea else 0.0
                val aspect = if (cw > 0 && ch > 0) maxOf(cw, ch) / minOf(cw, ch) else 0.0
                val preserve = area >= minArea && fill >= INK_KEEP_FILL && aspect <= INK_KEEP_ASPECT
                if (preserve) { keep[i] = true; anyKeep = true }
            }
            if (!anyKeep) return
            val labRow = IntArray(w)
            val mrow = ByteArray(w)
            for (y in 0 until h) {
                labels.get(y, 0, labRow)
                mask.get(y, 0, mrow)
                var changed = false
                for (x in 0 until w) {
                    val l = labRow[x]
                    if (l != 0 && keep[l]) { mrow[x] = 0; changed = true }
                }
                if (changed) mask.put(y, 0, mrow)
            }
        } finally {
            labels.release(); stats.release(); centroids.release()
        }
    }

private const val BIN_K_STRONG = 0.34

private const val BIN_K_WEAK = 0.22

private const val BIN_R = 128.0

private const val BIN_MIN_AREA = 4

private const val INNER_ARC_MIN_Y_RATIO = 0.70

private const val SPECK_TOP_FRAC = 0.08

private const val SPECK_HMAX = 8

private const val SPECK_WMIN = 25.0

private const val SPECK_FILL_MAX = 0.6

private const val TAIL_TEXT_H_FRAC = 0.0075

private const val TAIL_TEXT_AREA_FRAC = 0.05

private const val TAIL_TEXT_FILL_MIN = 0.50

private const val TAIL_GAP_FRAC = 0.012

private const val TAIL_MIN_H_FRAC = 0.015

private const val TAIL_MAX_DENSITY = 0.15

private const val INK_CHROMA_THRESH = 75.0

private const val INK_SAT_THRESH = 0.38

private const val INK_VALUE_THRESH = 45.0

private const val INK_CLOSE_DIV = 180

private const val INK_MASK_DIL_DIV = 200

private const val INK_KEEP_AREA_BASE = 1600

private const val INK_KEEP_FILL = 0.5

private const val INK_KEEP_ASPECT = 3.0

    private fun flattenResidual(bgr: Mat) {
        val f32 = Mat()
        val field = Mat()
        val gain = Mat()
        val fieldGray = Mat()
        val field8 = Mat()
        val small = Mat()
        val out = Mat()
        try {
            bgr.convertTo(f32, org.opencv.core.CvType.CV_32F)
            estimateBackgroundAt(
                f32, field, RESIDUAL_EDGE, RESIDUAL_K_DIV, RESIDUAL_K_MAX, RESIDUAL_SIGMA_DIV
            )

            // 纸面代表亮度 = 背景场的 85 分位（缩略图上统计，开销可忽略）
            Imgproc.cvtColor(field, fieldGray, Imgproc.COLOR_BGR2GRAY)
            fieldGray.convertTo(field8, org.opencv.core.CvType.CV_8U)
            Imgproc.resize(field8, small, Size(160.0, 160.0), 0.0, 0.0, Imgproc.INTER_AREA)
            val p = percentile(small, RESIDUAL_PAPER_PERCENTILE)
            if (p <= 1.0) return

            // gain = P85 / 局部场，逐点算；保证纸面最亮的部分（≈P85）不动，
            // 只有被文字/阴影拉低的地方被提起来
            Core.divide(p, field, gain)
            Core.max(gain, Scalar(1.0, 1.0, 1.0), gain)
            Core.min(gain, Scalar(RESIDUAL_MAX_GAIN, RESIDUAL_MAX_GAIN, RESIDUAL_MAX_GAIN), gain)

            Core.multiply(f32, gain, out)
            out.convertTo(bgr, org.opencv.core.CvType.CV_8U)
        } finally {
            f32.release(); field.release(); gain.release()
            fieldGray.release(); field8.release(); small.release(); out.release()
        }
    }

private const val RESIDUAL_EDGE = 600

private const val RESIDUAL_K_DIV = 8

private const val RESIDUAL_K_MAX = 151

private const val RESIDUAL_SIGMA_DIV = 8.0

private const val RESIDUAL_MAX_GAIN = 2.6

private const val RESIDUAL_PAPER_PERCENTILE = 85.0

    private fun percentile(gray8: Mat, p: Double): Double {
        val n = gray8.rows() * gray8.cols()
        if (n <= 0) return 0.0
        val buf = ByteArray(n)
        gray8.get(0, 0, buf)

        val hist = IntArray(256)
        for (b in buf) hist[b.toInt() and 0xFF]++

        val target = n * (p / 100.0)
        var acc = 0.0
        for (i in 0 until 256) {
            acc += hist[i]
            if (acc >= target) return i.toDouble()
        }
        return 255.0
    }

    fun suppressGlareCore(bgr: Mat): GlareInfo {
        val h = bgr.rows()
        val w = bgr.cols()
        if (w < GLARE_MINPOOL_KSIZE * 2 || h < GLARE_MINPOOL_KSIZE * 2) {
            return GlareInfo(false, skip = "too_small")
        }

        // 尺度对齐：benchmark 在 416px 图上标定全部阈值/核；端侧矫正输出可达
        // 4000px，直接在原图上用 15px 核视野只及 1/10，会把字间隙误判为高光。
        // 因此先降采样到长边 ≤ 416 的工作图，算掩膜/分位/增益，再上采样增益
        // 回原尺寸。416px 输入时缩放=1，与 benchmark 逐像素同口径（jvmcheck
        // 直接喂 glare_pairs/gt_samples 的 416 图对拍）。
        val scale = minOf(1.0, GLARE_WORK_EDGE.toDouble() / maxOf(w, h))
        val workW = maxOf(GLARE_MINPOOL_KSIZE * 2, (w * scale).toInt())
        val workH = maxOf(GLARE_MINPOOL_KSIZE * 2, (h * scale).toInt())
        val work = Mat()
        val resized = workW != w || workH != h
        if (resized) Imgproc.resize(bgr, work, Size(workW.toDouble(), workH.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        else bgr.copyTo(work)
        var workReleased = false

        val gray = Mat()
        val localMin = Mat()
        val cand = Mat()
        val mask = Mat()
        var kMin: Mat? = null
        var kClose: Mat? = null
        var kOpen: Mat? = null
        try {
            Imgproc.cvtColor(work, gray, Imgproc.COLOR_BGR2GRAY)

            // 1) 局部 min 池化：腐蚀(全 1 矩形核) = 取窗口最小值。
            //    高光把"最暗的墨"都抬亮 → 窗口最小值显著升高。
            kMin = Imgproc.getStructuringElement(
                Imgproc.MORPH_RECT, Size(GLARE_MINPOOL_KSIZE.toDouble(), GLARE_MINPOOL_KSIZE.toDouble())
            )
            Imgproc.erode(gray, localMin, kMin)
            Imgproc.threshold(localMin, cand, GLARE_MINPOOL, 255.0, Imgproc.THRESH_BINARY)

            // 2) 形态学整理：闭运算连成片 → 开运算去孤立噪点。
            kClose = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE, Size(GLARE_CLOSE_KSIZE.toDouble(), GLARE_CLOSE_KSIZE.toDouble())
            )
            kOpen = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE, Size(GLARE_OPEN_KSIZE.toDouble(), GLARE_OPEN_KSIZE.toDouble())
            )
            Imgproc.morphologyEx(cand, mask, Imgproc.MORPH_CLOSE, kClose)
            Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_OPEN, kOpen)

            val frac = Core.countNonZero(mask).toDouble() / (workW.toDouble() * workH.toDouble())
            if (frac < GLARE_MIN_FRAC) {
                work.release(); workReleased = true
                return GlareInfo(false, frac = frac, skip = "low_frac")
            }

            // 3) 掩膜内灰度分位（直方图 O(256)）。
            val hist = glareMaskHistogram(gray, mask)
            val lo = glarePercentile(hist, GLARE_LO_Q)
            val hi = glarePercentile(hist, GLARE_HI_Q)
            val range = hi - lo
            if (range < GLARE_MIN_RANGE) {
                work.release(); workReleased = true
                return GlareInfo(false, frac = frac, remapRange = range, skip = "information_lost")
            }

            // 4) 重映射 + 噪声爆炸保护：墨占比 = 掩膜内重映射后 < 110 的比例。
            //    重映射单调，g < lo + (110-40)*(hi-lo)/(255-40) 即判为墨。
            val inkCut = lo + (110.0 - GLARE_LO_VAL) * range / (GLARE_HI_VAL - GLARE_LO_VAL)
            var inkCount = 0
            for (v in 0 until minOf(256, inkCut.toInt() + 1)) inkCount += hist[v]
            val totalMask = Core.countNonZero(mask).toDouble()
            val inkFrac = inkCount.toDouble() / maxOf(1.0, totalMask)
            if (inkFrac > GLARE_MAX_INK_FRAC) {
                work.release(); workReleased = true
                return GlareInfo(false, frac = frac, remapRange = range, inkFrac = inkFrac, skip = "noise_explosion")
            }

            // 5) 羽化掩膜 + 按增益作用到 BGR 三通道（保色）。
            val feather = Mat()
            val remapGray = Mat()
            val gain = Mat()
            try {
                Imgproc.GaussianBlur(mask, feather, Size(0.0, 0.0), GLARE_FEATHER_SIGMA)
                feather.convertTo(feather, org.opencv.core.CvType.CV_32F)
                Core.divide(feather, Scalar(255.0), feather)   // 0..1 权重

                // remap = clip((gray - lo) * (255-40)/(hi-lo) + 40)
                val g32 = Mat()
                try {
                    gray.convertTo(g32, org.opencv.core.CvType.CV_32F)
                    Core.subtract(g32, Scalar(lo), remapGray)
                    Core.multiply(remapGray, Scalar((GLARE_HI_VAL - GLARE_LO_VAL) / range), remapGray)
                    Core.add(remapGray, Scalar(GLARE_LO_VAL), remapGray)
                    Core.min(remapGray, Scalar(255.0), remapGray)
                    Core.max(remapGray, Scalar(0.0), remapGray)
                    // gain = (1-f) + f * remap/gray，gray 下限 1 防除零
                    val denom = Mat()
                    try {
                        Core.max(g32, Scalar(1.0), denom)
                        Core.divide(remapGray, denom, gain)
                        Core.subtract(gain, Scalar(1.0), gain)
                        Core.multiply(gain, feather, gain)
                        Core.add(gain, Scalar(1.0), gain)
                    } finally {
                        denom.release()
                    }
                } finally {
                    g32.release()
                }

                // 增益图是工作分辨率（≤416）；放大回原尺寸后线性插值，
                // 高光区本就是大块平滑区域，插值不会引入硬边。
                val gainFull = Mat()
                try {
                    if (resized) {
                        Imgproc.resize(gain, gainFull, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
                    } else {
                        gain.copyTo(gainFull)
                    }
                    val channels = ArrayList<Mat>(3)
                    try {
                        Core.split(bgr, channels)
                        for (ch in channels) {
                            val f32 = Mat()
                            try {
                                ch.convertTo(f32, org.opencv.core.CvType.CV_32F)
                                Core.multiply(f32, gainFull, f32)
                                Core.min(f32, Scalar(255.0), f32)
                                Core.max(f32, Scalar(0.0), f32)
                                f32.convertTo(ch, org.opencv.core.CvType.CV_8U)
                            } finally {
                                f32.release()
                            }
                        }
                        Core.merge(channels, bgr)
                    } finally {
                        channels.forEach { it.release() }
                    }
                } finally {
                    gainFull.release()
                }
            } finally {
                feather.release(); remapGray.release(); gain.release()
            }

            work.release(); workReleased = true
            return GlareInfo(true, frac = frac, remapRange = range, inkFrac = inkFrac)
        } finally {
            gray.release(); localMin.release(); cand.release(); mask.release()
            kMin?.release(); kClose?.release(); kOpen?.release()
            if (!workReleased) work.release()
        }
    }

    private fun glareMaskHistogram(gray: Mat, mask: Mat): IntArray {
        val hist = IntArray(256)
        val w = gray.cols()
        val grow = ByteArray(w)
        val mrow = ByteArray(w)
        for (y in 0 until gray.rows()) {
            gray.get(y, 0, grow)
            mask.get(y, 0, mrow)
            for (x in 0 until w) {
                if ((mrow[x].toInt() and 0xFF) != 0) hist[grow[x].toInt() and 0xFF]++
            }
        }
        return hist
    }

    private fun glarePercentile(hist: IntArray, p: Double): Double {
        var total = 0
        for (c in hist) total += c
        if (total <= 0) return 0.0
        val target = total * (p / 100.0)
        var acc = 0.0
        for (v in hist.indices) {
            acc += hist[v]
            if (acc >= target) return v.toDouble()
        }
        return 255.0
    }

private const val GLARE_WORK_EDGE = 416

private const val GLARE_MINPOOL_KSIZE = 15

private const val GLARE_MINPOOL = 110.0

private const val GLARE_MIN_FRAC = 0.003

private const val GLARE_CLOSE_KSIZE = 15

private const val GLARE_OPEN_KSIZE = 2

private const val GLARE_FEATHER_SIGMA = 7.0

private const val GLARE_LO_Q = 5.0

private const val GLARE_HI_Q = 95.0

private const val GLARE_LO_VAL = 40.0

private const val GLARE_HI_VAL = 255.0

private const val GLARE_MIN_RANGE = 13.0

private const val GLARE_MAX_INK_FRAC = 0.30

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

    fun angleBandSpread(rows: List<DoubleArray>): Double {
        val a = rows.filter { it[0] >= 0.58 && it[0] <= 0.92 && abs(it[1]) < 12.0 }
            .map { it[1] }.toDoubleArray()
        if (a.size < 3) return 99.0
        val med = medianOf(a)
        var s = 0.0
        for (v in a) s += abs(v - med)
        return s / a.size
    }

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

    fun polyval3K(co: DoubleArray, x: Double): Double {
        return co[0] + co[1] * x + co[2] * x * x + co[3] * x * x * x
    }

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

private const val SLANT_EDGE_BANDS = 9

private const val SLANT_EDGE_SCAN_FRAC = 0.75

private const val SLANT_EDGE_WHITE = 248.0

private const val SLANT_EDGE_INSET_FRAC = 0.015

private const val SLANT_EDGE_INSET_MIN = 20

private const val SLANT_EDGE_INSET_MAX = 72

private const val SLANT_PAPER_BASE = 135.0

private const val SLANT_GUTTER_PROBE_FRAC = 0.018

private const val SLANT_GUTTER_DARK_MAX = 175.0

private const val TRIM_ABS_MAX = 105.0

private const val TRIM_REL_DIFF = 45.0

private const val TRIM_BAND_DIV = 50

private const val TRIM_MAX_INSET_NUM = 6

private const val TRIM_KEEP_NUM = 60

private const val ORI_TURN_RATIO = 1.3

private const val ORI_PORTRAIT_GUARD = 1.05

private const val ORI_EDGE_INSET_FRAC = 0.02

private const val LINE_STRIPS = 18

private const val LINE_MAX_SHIFT_RATIO = 0.04

const val DW_ACCEPT_CURV_RATIO = 0.85

const val DW_TWIST_TRIGGER = 0.010

const val DW_TWIST_ACCEPT_RATIO = 0.70

const val DW_TWIST_CURV_FACTOR = 1.4

const val DW_TWIST_CURV_ABS = 0.0025

const val DW_TWIST_MAX_SHIFT_RATIO = 0.05

const val DW_TWIST_R_MARGIN = 0.05

const val FPG_MIN_RGAP = 0.30

const val FPG_MIN_GRAD = 0.15

const val FPG_MIN_HALF_SLOPE = 0.008

const val FPG_MAX_SHIFT_RATIO = 0.06

const val FPG_MIN_UNDERFIX = 0.015

const val FPG_TARGET_SLOPE = 0.008

const val FPG_MAX_GAIN = 1.5

const val RC_MAX_SHIFT_RATIO = 0.02

const val RC_MIN_IMPROVE = 0.20

const val RC_MIN_CURV_PX = 8.0

const val RC_MIN_CURV_SPAN_PX = 12.0

const val RC_WORK_EDGE = 1200

const val LS_MIN_ROWS = 6

const val LS_RES_FLOOR = 0.004

const val LS_MIN_K = 0.010

const val LS_MAX_SHIFT_RATIO = 0.025

data class GlareInfo(
    val applied: Boolean,
    val frac: Double = 0.0,
    val remapRange: Double = 0.0,
    val inkFrac: Double = 0.0,
    val skip: String = ""
)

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

    data class LineSlopeK(
        val ymid: Double, val slope: Double,
        val xL: Double, val xR: Double, val yL: Double, val yR: Double
    )

    fun normalizeForSmoke(src: Mat, out: Mat) {
        val bg = Mat()
        try {
            estimateBackgroundAt(src, bg, BG_ESTIMATE_EDGE, BG_K_DIV, BG_K_MAX, BG_SIGMA_DIV)
            Core.divide(src, bg, out, 255.0)
        } finally {
            bg.release()
        }
        flattenResidual(out)
    }

    /** 测试包装：暴露 private [removeBorderBands] 给桌面冒烟用例。 */
    fun removeBorderBandsForTest(binimg: Mat) = removeBorderBands(binimg)
    /** 测试包装：暴露 private [removeNoiseTail]。 */
    fun removeNoiseTailForTest(binimg: Mat) = removeNoiseTail(binimg)
}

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

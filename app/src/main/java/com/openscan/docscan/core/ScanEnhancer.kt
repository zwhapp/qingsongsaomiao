package com.openscan.docscan.core

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * 反光抑制结果（P0）。[applied]=是否实际改动了图像；其余为诊断字段，
 * 供 UI/自检展示"检测到高光占比、重映射跨度、回退原因"。
 */
data class GlareInfo(
    val applied: Boolean,
    val frac: Double = 0.0,
    val remapRange: Double = 0.0,
    val inkFrac: Double = 0.0,
    val skip: String = ""
)

/**
 * 扫描增强：去阴影、黑白二值化、灰度增强。
 *
 * 核心思路是"背景估计 + 光照归一分除"，这也是商业扫描 App 去阴影的通用做法：
 *   1. 大核形态学闭运算估计纸张背景亮度场（抹掉文字，只留光照）
 *   2. 用背景场对原图做除法归一化 → 消除渐变阴影与不均匀光照
 *   3. 按目标效果做对比度拉伸 / 自适应二值化
 *
 * 相对固定阈值方案，这里在暗光、手机阴影、纸张发黄等场景下表现稳定得多。
 */
object ScanEnhancer {

    /** 增强模式。 */
    enum class Mode {
        /** 不去阴影，仅做轻微对比度优化。 */
        ORIGINAL,

        /** 去阴影彩色：保留色彩与印章，去掉光照不均。 */
        DE_SHADOW,

        /** 黑白文档：自适应二值化，适合纯文字的合同、票据。 */
        BLACK_WHITE,

        /** 灰度：去阴影后转灰阶，体积小、层次保留好。 */
        GRAYSCALE,

        /** 去手写：擦除彩色笔迹与荧光笔，输出黑白二值（保留印章/Logo 等印刷大色块）。 */
        REMOVE_INK
    }

    /**
     * 按指定模式增强图像。所有处理在本地完成。
     *
     * @param src       输入位图（通常已做透视矫正）
     * @param mode      目标效果
     * @return 处理后的位图，新对象，调用方负责回收
     */
    fun enhance(src: Bitmap, mode: Mode, doGlare: Boolean = true): Bitmap {
        if (mode == Mode.ORIGINAL) return applySimpleContrast(src)

        val rgba = Mat()
        val bgr = Mat()
        val background = Mat()
        val normalized = Mat()

        var kernel: Mat? = null
        try {
            Utils.bitmapToMat(src, rgba)
            Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)

            // v1.5.31：判据页面是否"清晰且均匀"。必须在反光抑制之前读原始 bgr ——
            // 抑制会削掉高光、改变灰度分布。只对 BW 模式生效。
            val sharpPage = mode == Mode.BLACK_WHITE && isSharpCleanPage(bgr)

            // P0 反光抑制：必须在除法去阴影之前做 —— 高光是加性饱和，
            // 除法（乘性模型）救不回被冲淡的墨，只会把整片高光一起抬亮。
            // 纯 CV、无 OCR 闭环；未检测到可信高光时是恒等变换。
            // ★ v1.5.31 精调：清晰页的高光重映射会把纸灰 200 压到 151（p59
            // 实测 lo=166/hi=246），相当于全页二次加暗。薄宋体的横细线被
            // Sauvola 闭包整体长粗，OCR 反而出错（"盐类"→"益类"、
            // "持续被腐蚀"→"特续校鸡蚀"）。清晰页本就没有信息丢失型高光，
            // 直接跳过抑制，保留原始灰度分层，笔画恢复 WPS 的细宋体观感。
            // ★ v1.5.51：BW 模式默认跳过反光抑制。12 页真实样本干净 A/B 证实
            // suppressGlareCore 对 OCR 弊大于利（8 页有益/2 页持平/2 页小幅有损，
            // 总收益 0.814 vs 损失 0.079，净降 CER 0.061）。且 mean 判据不成立：
            // p20(mean195.9) glare 有益 -0.060、p21(mean197.3) 有害 +0.093，
            // 纸面均值差 1.4 却符号相反，任何阈值都会误伤。灰度/去阴影模式保留
            // 原有抑制逻辑（那些模式不做 Sauvola 二值化，不会被闭包糊字）。
            if (doGlare && mode != Mode.BLACK_WHITE && !sharpPage) suppressGlareCore(bgr)

            estimateBackground(bgr, background)

            // 背景归一化：dst = src / background * 255
            // 这一步把"纸张受光"这个乘性干扰去掉，留下干净的反射率图像
            Core.divide(bgr, background, normalized, 255.0)

            // ★ 二级平坦化：第一级背景核再大也填不平"成段文字块"。
            //   4000px 页面上第一级等效核约 333px，恰好和一段正文（含行间留白）
            //   同量级 —— 形态学闭运算填不掉它，背景场被文字本身拉低，
            //   除法之后整块偏灰发深。这正是真机反馈的
            //   "去阴影后文字部分背景颜色深"。
            //   这里再用一个更小分辨率、更大等效核（≈500px@4000）估计一次残余
            //   背景场，把纸面在整页上压平。实测纸面落差：
            //     book2      13.4 → 0.2
            //     text_photo  8.5 → 0.4   （tools/two_scale_test.py 可复跑）
            //   放在 when 之前，三种非原图模式（去阴影/灰度/黑白）都受益。
            flattenResidual(normalized)

            when (mode) {
                Mode.DE_SHADOW -> {
                    // 纸面提白：把 85 分位亮度拉到接近纯白。
                    // 二级平坦化后纸面已在 245 上下，这一步只做最后几级的收口，
                    // 防止个别页（暗光拍摄）整体停在中灰。
                    liftPaperWhite(normalized)
                    Core.add(normalized, Scalar(COLOR_LIFT, COLOR_LIFT, COLOR_LIFT), normalized)
                    // CLAHE 提升局部对比：文字块密集区的背景也能被拉白，
                    // 笔画与背景的分离更清楚
                    applyLocalContrastBgr(normalized)
                    applyUnsharpMask(normalized, amount = 0.5)
                }
                Mode.GRAYSCALE -> {
                    val gray = Mat()
                    Imgproc.cvtColor(normalized, gray, Imgproc.COLOR_BGR2GRAY)
                    liftPaperWhiteGray(gray)
                    applyLocalContrast(gray)
                    Imgproc.cvtColor(gray, normalized, Imgproc.COLOR_GRAY2BGR)
                    gray.release()
                }
                Mode.BLACK_WHITE -> {
                    val gray = Mat()
                    if (sharpPage) {
                        // v1.5.30 高对比清晰页：跳过激进去阴影（背景除法+二级平坦化
                        // 会把本已清晰的文字对比压失真），v1.5.31 连高光重映射一起
                        // 跳过，直接用原始灰度做 Sauvola，并用更严格的弱阈值收住
                        // 闭包，保住细宋体的横细竖粗。
                        Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
                        binarizeBlackWhite(gray, gray, SHARP_K_WEAK)
                    } else {
                        Imgproc.cvtColor(normalized, gray, Imgproc.COLOR_BGR2GRAY)
                        liftPaperWhiteGray(gray)
                        binarizeBlackWhite(gray, gray)
                    }
                    Imgproc.cvtColor(gray, normalized, Imgproc.COLOR_GRAY2BGR)
                    gray.release()
                }
                Mode.REMOVE_INK -> {
                    // 两层擦除：颜色法（彩色笔迹/荧光笔，无需模型）+ ML 掩码
                    // （黑色/蓝黑手写，与印刷同色只能靠模型）。掩码要先于
                    // 颜色擦除获取 —— 彩色墨还在时模型能看到全部笔迹。
                    // 模型缺失/推理失败时 segment 返回 null，优雅降级为纯
                    // 颜色法（即 v1.5.13 行为）。共享链已在 when 之前完成。
                    val hwMask = HandwritingRemover.segment(normalized)
                    eraseColoredInk(normalized)
                    if (hwMask != null) {
                        eraseMaskedRegion(normalized, hwMask)
                        hwMask.release()
                    }
                    val gray = Mat()
                    Imgproc.cvtColor(normalized, gray, Imgproc.COLOR_BGR2GRAY)
                    liftPaperWhiteGray(gray)
                    binarizeBlackWhite(gray, gray)
                    Imgproc.cvtColor(gray, normalized, Imgproc.COLOR_GRAY2BGR)
                    gray.release()
                }
                Mode.ORIGINAL -> Unit
            }

            val outRgba = Mat()
            Imgproc.cvtColor(normalized, outRgba, Imgproc.COLOR_BGR2RGBA)
            val out = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(outRgba, out)
            outRgba.release()
            return out
        } finally {
            rgba.release(); bgr.release(); background.release(); normalized.release()
            kernel?.release()
        }
    }

    /**
     * 高对比清晰页判据（v1.5.30）：拍摄清晰、纸面均匀的印刷页（尤其细宋体），
     * 激进去阴影（背景除法 + 二级平坦化）会把本已清晰的文字对比压失真，
     * Sauvola 闭包随即把细笔画长粗成黑体（真机 p59：CER 0.094、字 410/439；
     * 跳过去阴影直接二值化可达 CER 0.009、字 437/439，视觉等同 WPS 细宋体）。
     *
     * 判据用缩略图灰度标准差：清晰页文字/背景分离度高 → std 大。实测
     * （4000 档 preenh 缩到 200 宽）：清晰页 27.7，一般/阴影页 21~24。
     * 取 [SHARP_STD_MIN] 作门槛；只有超过它才走快速通道，避免误伤暗光/阴影页。
     */
    private fun isSharpCleanPage(src: Mat): Boolean {
        val small = Mat()
        val gray = Mat()
        try {
            Imgproc.resize(src, small, Size(200.0, 200.0), 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.cvtColor(small, gray, Imgproc.COLOR_BGR2GRAY)
            val std = org.opencv.core.MatOfDouble()
            val avg = org.opencv.core.MatOfDouble()
            Core.meanStdDev(gray, avg, std)
            val s = std.toArray()
            val a = avg.toArray()
            val sharp = s.isNotEmpty() && a.isNotEmpty() &&
                s[0] >= SHARP_STD_MIN && a[0] >= SHARP_LUM_MIN
            std.release(); avg.release()
            return sharp
        } finally {
            small.release(); gray.release()
        }
    }

    /**
     * 用大核形态学闭运算估计背景光照场（默认参数：第一级去光照）。
     *
     * 核的选取是这个算法最关键的一处：
     *   · 核太小 → 文字块填不平，背景估计被文字拉低 → 归一化后
     *     **文字所在区域的背景发深**；
     *   · 核太大 → 跟不上阴影/弯曲的渐变，暗角去不掉。
     *
     * ★ 之前核上限写死 151，对真机矫正后的 4000px 页面远远不够：
     *   long边/25 = 160，被夹到 151，一个 151px 的核在 4000px 页面上填不平
     *   任何成段文字，于是文字区背景整片偏灰。
     */
    fun estimateBackground(src: Mat, out: Mat) {
        estimateBackgroundAt(src, out, BG_ESTIMATE_EDGE, BG_K_DIV, BG_K_MAX, BG_SIGMA_DIV)
    }

    /**
     * 背景/低频场估计的通用实现（[estimateBackground] 与 [flattenResidual] 共用）。
     *
     * @param edge      估计用的工作分辨率上限（长边）。背景是低频信号，降采样估计足够。
     * @param kDiv      形态学核 = 工作分辨率长边 / kDiv。
     * @param kMax      核上限，防止超大页面上核失控。
     * @param sigmaDiv  高斯 sigma = 核 / sigmaDiv。
     */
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

    /** 背景估计的工作分辨率上限（长边）。 */
    private const val BG_ESTIMATE_EDGE = 1000

    /** 第一级背景核除数：核 = 长边 / 12。 */
    private const val BG_K_DIV = 12

    /** 第一级背景核上限。 */
    private const val BG_K_MAX = 151

    /** 第一级背景高斯 sigma 除数。 */
    private const val BG_SIGMA_DIV = 6.0

    /**
     * 文档二值化：**迟滞 Sauvola**（双阈值 + 连通传递）。
     * 纯 OpenCV、无 Android 依赖 —— 由 tools/jvmcheck 桌面 JVM 真实执行（sync 校验）。
     *
     * 背景（v1.5.5，用户反馈"黑白+超清下笔画间断缺失"，屏幕拍摄的细体字最严重）：
     * 旧方案 = 单阈值 Sauvola(k=0.28) + medianBlur(3)，有两个结构性伤害：
     *   · **medianBlur(3) 对 1~2px 细笔画是灾难**——3×3 中值里细线像素是少数派，
     *     会被当作孤立噪声抹掉或打断。当年注释只防了形态学开运算，其实 median 同样伤细线；
     *   · 单一 k 值两难：k 大背景净但笔画弱段丢失（断），k 小背景脏。
     *
     * 迟滞二值化（类比 Canny 的双阈值）同时解决两者：
     *   strong = g < T(k=0.34)   —— 确定是墨（背景噪点几乎进不来）
     *   weak   = g < T(k=0.18)   —— 可能是墨（淡笔画、笔画弱段都抓到）
     *   输出   = weak 中与 strong 连通的像素（传递闭包）
     * 断掉的笔画只要有任意一段足够实，就会通过连通性把整段弱墨迹救回来；
     * 而孤立的背景噪点因为没有种子，仍然进不了结果。
     *
     * 传递闭包用「迭代膨胀 ∩ weak」实现：3×3 每轮扩 1px，countNonZero 不再
     * 增长即收敛（= 8 连通闭包，与 connectedComponents 语义一致，但全程
     * native 向量化，无逐像素循环）。
     *
     * 去噪用 **CC 面积过滤**（<4px 的黑连通域删掉）替代 median3：
     * 同样能清掉孤立噪点，但绝不伤及细笔画整线。
     *
     * 离线 A/B（tools/train/diag_bin_hyst.py，四案例）：
     *   黑连通域个数（同等场景下越少 = 笔画越连贯）
     *     屏幕报告(主案例)  839 → 791，字明显更实
     *     book2 书页      2620 → 1228（-53%）
     *     text_photo 小字  1881 → 1604，脚注小字从断裂虚线变完整清晰
     *     photo           2098 → 1679，无糊块、无大面积涂黑
     * 放大对比图：tools/train/_bin_v2/cmp_*.jpg
     *
     * @param gray 输入灰度图（8U）
     * @param out  输出二值图（8U，纸面 255 / 墨迹 0），可与 gray 同一对象
     * @param kWeak 弱阈值系数。清晰细笔画页用较小值（如 0.08）防止闭包把笔画长粗；
     *              默认 [BIN_K_WEAK] 适配一般拍摄页。
     */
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

    /**
     * 清理 [binimg]（纸=255/墨=0）中贴画幅边缘的横/竖实心黑带 → 强制白。
     * 判据见 [binarizeBlackWhite] 尾部注释。标定（diag_printpage.py）：
     * 影印书页清除顶部背景带 1 条；text_photo 的照片边缘背景带同步被清
     * （15.80%→12.86%，方向正确）；screen 报告零变化；正文零误伤。
     */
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

    /**
     * 页面顶部乱纹连通域清理（v1.5.35，真机 p61 对拍 WPS 两轮反馈）。原张扫描件
     * 顶部常有浅淡的污渍/压印，二值化后被忠实保留成宽扁的小碎块横排，视觉上就
     * 是"乱纹"。★ v70 实机教训：本函数旧版挂在桥接 close 之后，close 把乱纹与
     * 首行正文粘连成一个巨型 CC（实测 2171×320px、面积 11.8 万），任何"行带/独立
     * CC"判据面对合并后的大块都只能 STOP —— 零清理。因此调用点移到 close 之前，
     * 此时乱纹仍是逐个独立的连通域，按形状判据精准擦除：在自顶向下前
     * SPECK_TOP_FRAC 页面高度内，满足
     *   高 ≤ SPECK_HMAX(8px) && 宽 ≥ SPECK_WMIN(25px) && 填充率 ≤ SPECK_FILL_MAX(0.6)
     * 的独立 CC 整框涂白。真文字行（4000px 尺度字高约 40px）高度远超 8px；灰底
     * 表头（实测墨占比 ~59%）与整页插图也不可能同时"高 ≤8 + 填充 ≤0.6"。
     * 离线标定（real_20261120f，桥接前真状态 = 实机输出腐蚀 k3 还原）：p61 顶部
     * 乱纹 CC 命中 50 个/擦除墨 1428px，正文区零误伤（bodyΔ=0），残留在带内大块
     * 里属桥接粘连部分；p36~p60 回归无变化。
     */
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

    /**
     * 页尾噪声清理（v1.5.38，真机新样张对拍 WPS）：拍摄时四边形框比纸张下边
     * 大一圈，纸外木质桌面进入画面，二值化后在页脚/页码下方形成一整片横向
     * 短划乱纹。它不是贴边实心黑带（removeBorderBands 够不到），也不是宽扁
     * 独立 CC（removeSpeckleRows 够不到）——桌面噪声是上千个 3~6px 碎块，
     * 夹少量 fill≈0.3 的大碎块，而正文/脚注字块 fill≈0.4~0.8、字高约 40px
     * （4000px 尺度）。据此：先找全页最后一个"文字样 CC"（高/面积/填充率
     * 三重判据），再在其下找一段足够长的空白行带，带后直到页底的整片墨
     * （密度 ≤15% 且不含文字样 CC）判定为纸外噪声，整片涂白，与 WPS 的
     * 裁边结果一致。阈值必须让页码小字（13×35、area≈300、fill≈0.6）也
     * 算文字 —— 首版 area 下限 480 把页码误判为噪声一起清掉，已在 jvmcheck
     * 合成用例加回归。真机 p62：最后文字（页码）y=3411，空白带后 y≥3504
     * 全清（62014px）；p36~p61 回归仅清掉极少噪点，正文零误伤。
     */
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

    /**
     * 估算墨掩膜的平均笔画宽度（像素）。
     *
     * 距离变换：每个墨像素到最近背景的距离，宽度 w 的笔画内部距离呈
     * 三角分布（0 ~ w/2，均值 ≈ w/4），故估宽 = 掩膜内距离均值 × 4。
     * 在 ≤800px 的缩略图上算，开销可忽略；估宽偏保守（略微低估），
     * 对"宁可少去纹、不可删笔画"的目标正好合适。
     */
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

    /** T = mean*(1-k) + mean*std*k/R，写入 [out]。 */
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

    /**
     * 删除前景掩膜（前景 255 / 背景 0）中面积小于 [minArea] 的连通域。
     * 按行整行读写像素（native 行拷贝 + JVM 循环），4000×3000 约 100~200ms。
     */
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

    /**
     * 去手写：把画面里的彩色笔迹 / 荧光笔（[Mode.REMOVE_INK]）擦成纸白，
     * 同时尽量保留印刷彩色大色块（红色印章、蓝色 Logo 等）。
     *
     * 判定（颜色法，OpenCV 基础算子，由 tools/jvmcheck 桌面 JVM 真跑校验）：
     *   1. 色度 chroma = max(r,g,b) - min(r,g,b)：彩色像素色度高，纸/黑字≈0；
     *   2. 排除"带色偏的暗印刷字"：要求最大通道 > [INK_VALUE_THRESH]；
     *   3. 连通域区分：用"面积 ≥ 阈值 且 实心度 fill ≥ 阈 且 长宽比 aspect ≤ 阈"
     *      三条件同时成立才保留为印刷大色块（印章/Logo）；手写笔迹、荧光笔条
     *      因不够"紧凑+够大"被擦除（见 [filterColoredComponents]）。
     *
     * 已知局限：叠在黑字上的荧光笔会连同下面黑字一起被擦掉（半透明荧光层
     * 无法只剥离而保留其下黑字），v1 先如此，后续可换透明层检测。
     *
     * @param bgr 已做背景归一 + 二级平坦化的 BGR 图（in-place 修改）
     */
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

    /**
     * 去手写 ML 层：把 [mask]（255=手写笔迹）标记的区域用纸色填掉。
     *
     * 填充方式与 [eraseColoredInk] 相同 —— 形态学闭运算结果填回（邻域最大值
     * = 周围纸色，对均匀纸面恒等），保证对未误判区域零扰动。
     *
     * 掩码膨胀：ML 掩码在 256x256 上推理再放大回原尺寸，边界有约
     * (长边/256) 量化误差，且下采样可能吃掉笔画边缘一两个像素，故按
     * [INK_MASK_DIL_DIV] 比例膨胀一圈，宁可多擦一点纸也不能留半个笔画
     * （残留半截笔画在二值化后比整条更扎眼）。
     *
     * @param bgr   已做背景归一 + 二级平坦化的 BGR 图（in-place 修改）
     * @param mask  与 bgr 同尺寸的 CV_8U 掩码（255=手写，来自 HandwritingRemover）
     */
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

    /**
     * 在彩色掩膜 [mask]（255=彩色，0=非彩色）上做连通域分析，把"应保留的
     * 印刷色块"从掩膜里清掉（置 0），只留下要擦除的手写/荧光笔。
     *
     * 保留判据（见 [eraseColoredInk]）：三项须**同时**满足
     *   · 面积 ≥ [INK_KEEP_AREA_BASE]（随分辨率按 (longEdge/4000)² 缩放，挡掉小笔点）；
     *   · 实心度 fill ≥ [INK_KEEP_FILL]（挡掉稀疏笔划）；
     *   · 长宽比 aspect ≤ [INK_KEEP_ASPECT]（挡掉细长/荧光笔条）。
     * 细长荧光笔条、稀疏笔划、短粗笔点因不满足"紧凑+够大"而被擦除；只有
     * 紧凑实心且够大的印刷块（印章/Logo）才保留。
     */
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

    /** 迟滞强阈值：确定是墨。k 大 → 阈值低 → 只有足够深的笔画才算种子。 */
    private const val BIN_K_STRONG = 0.34

    /** 迟滞弱阈值：可能是墨。k 小 → 阈值高 → 淡笔画、笔画弱段都抓到。 */
    private const val BIN_K_WEAK = 0.22

    // ---- v1.5.30 高对比清晰页快速通道 ----
    /** 缩略图灰度标准差门槛：超过它判为拍摄清晰的印刷页（实测清晰页 27.7，阴影页 ≤24）。 */
    private const val SHARP_STD_MIN = 26.0

    /** 附加亮度门槛：排除整体偏暗页（暗光页 std 可能虚高）。 */
    private const val SHARP_LUM_MIN = 180.0

    /** 清晰页专用弱阈值：更严格，防止 Sauvola 闭包把细宋体长粗成黑体。 */
    private const val SHARP_K_WEAK = 0.08

    /** Sauvola 标准差动态范围归一值（8bit 灰度理论最大标准差的一半）。 */
    private const val BIN_R = 128.0

    /** CC 去噪面积下限：孤立噪点通常 1~2px，4px 起删绝不伤笔画。 */
    private const val BIN_MIN_AREA = 4

    /** innerArc 只清理页面下部暗弧；上部正文行带可能被下划线连成同形态块。 */
    private const val INNER_ARC_MIN_Y_RATIO = 0.70

    /** 乱纹扫描区：自顶向下最多扫描页面高度的这个比例。 */
    private const val SPECK_TOP_FRAC = 0.08

    /** 乱纹 CC 高度上限（像素）：4000px 尺度真文字行高约 40px，远超此值不会命中。 */
    private const val SPECK_HMAX = 8

    /** 乱纹 CC 宽度下限（像素）：污渍碎块横向成排才像乱纹，孤立小点不动。 */
    private const val SPECK_WMIN = 25.0

    /** 乱纹 CC 填充率上限：宽扁稀疏的压印/污渍特征；实写字与灰底表头填充率高。 */
    private const val SPECK_FILL_MAX = 0.6

    /** 尾部噪声：文字样 CC 的高度下限（页高比例，4000px → 30px）。 */
    private const val TAIL_TEXT_H_FRAC = 0.0075

    /** 尾部噪声：文字样 CC 的面积下限（页高比例，4000px → 200px，页码小字也够）。 */
    private const val TAIL_TEXT_AREA_FRAC = 0.05

    /** 尾部噪声：文字样 CC 的填充率下限（桌面木纹碎块 fill≈0.2~0.3，页码 fill≈0.6）。 */
    private const val TAIL_TEXT_FILL_MIN = 0.50

    /** 尾部噪声：正文与噪声之间空白行带的最小高度（页高比例，4000px → 48px）。 */
    private const val TAIL_GAP_FRAC = 0.012

    /** 尾部噪声：可清尾部的最小高度（页高比例，4000px → 60px）。 */
    private const val TAIL_MIN_H_FRAC = 0.015

    /** 尾部噪声：整片墨的平均密度上限，真内容行远高于此值。 */
    private const val TAIL_MAX_DENSITY = 0.15

    /**
     * 去手写：色度下限，chroma = max(r,g,b) - min(r,g,b)。
     * 标定（tools/train/diag_ink_chroma.py）：真实纸面归一化后 P95 色度仅
     * 31~57，而彩色笔迹 ≥80（圆珠笔最暗的"黑蓝"也有 80）—— 取 75 落在两者
     * 之间的空隙里。★ 首版取 28 误把暖黄纸判成彩色，实测 book2 黑占比
     * 被推高 2.35%，由 jvmcheck 无损性对拍抓住。
     */
    private const val INK_CHROMA_THRESH = 75.0

    /**
     * 去手写：饱和度下限，sat = chroma / max（0~1）。
     * 归一化是逐通道除法，chroma 与 max 同倍放大、比值近似不变，故 sat 能
     * 挡住"暖黄纸"（sat≈0.16）与"暗部放大"这两类误报；彩色笔迹 sat ≥0.41
     * （最淡的粉色荧光笔），故取 0.38 保留全部常见笔迹。
     */
    private const val INK_SAT_THRESH = 0.38

    /** 去手写：最大通道亮度阈值，排除带色偏但很暗的印刷黑字（避免误删）。 */
    private const val INK_VALUE_THRESH = 45.0

    /**
     * 去手写：擦除填充的形态学核除数，闭运算核 = 长边 / 该值（夹取 3~41，取奇）。
     * 核要大于笔画宽度才能把整条笔迹填平；笔画宽度随分辨率等比变化，
     * 故取长边的固定比例即可自适应（4000px 页面 → 22，预览 2000px → 11）。
     */
    private const val INK_CLOSE_DIV = 180

    /** 去手写：ML 掩码膨胀比例，膨胀核 = 长边 / 该值（夹取 3~41）。
     *  256 空间掩码放大回原尺寸有约长边/256 的量化误差，按此比例多膨胀
     *  一圈（3300px 页面 ≈ 17px）盖住笔画边缘，宁多擦纸不留半截笔画。 */
    private const val INK_MASK_DIL_DIV = 200

    /** 去手写：长边 4000px 基准下的"保留大色块"面积下限（像素）。 */
    private const val INK_KEEP_AREA_BASE = 1600

    /** 去手写：实心度阈值，fill=面积/外接框面积，高于即视为实心印刷块。 */
    private const val INK_KEEP_FILL = 0.5

    /** 去手写：长宽比阈值，太扁（荧光笔条/短粗笔点）视为手写予以擦除。 */
    private const val INK_KEEP_ASPECT = 3.0

    /** CLAHE 限制对比度自适应直方图均衡，提升局部层次。 */
    private fun applyLocalContrast(gray: Mat) {
        val clahe = Imgproc.createCLAHE(CLAHE_CLIP, Size(8.0, 8.0))
        try {
            clahe.apply(gray, gray)
        } finally {
            clahe.collectGarbage()
        }
    }

    /** 彩色版 CLAHE：按 Lab 的 L 通道做，避免直接分通道均衡造成色偏。 */
    private fun applyLocalContrastBgr(bgr: Mat) {
        val lab = Mat()
        val channels = ArrayList<Mat>(3)
        try {
            Imgproc.cvtColor(bgr, lab, Imgproc.COLOR_BGR2Lab)
            Core.split(lab, channels)
            if (channels.size == 3) {
                val clahe = Imgproc.createCLAHE(CLAHE_CLIP, Size(8.0, 8.0))
                try {
                    clahe.apply(channels[0], channels[0])
                } finally {
                    clahe.collectGarbage()
                }
            }
            Core.merge(channels, lab)
            Imgproc.cvtColor(lab, bgr, Imgproc.COLOR_Lab2BGR)
        } finally {
            channels.forEach { it.release() }
            lab.release()
        }
    }

    /**
     * 纸面提白（彩色）：把代表纸面的高百分位亮度拉到接近纯白。
     *
     * 归一化后纸面通常停在 230~245 而不是 255，整页观感"灰、暗"。
     * 只在需要提亮时生效，绝不压暗（压暗会让正常曝光的照片反而变灰）。
     * 分位取 85：90 分位常被局部反光/纸面高光顶到 245+ 使提白几乎不触发
     * （实测 90 分位时 scale≈1.03，肉眼无感）；85 分位更贴近"整页纸面"，
     * 能给出可见但不夸张的增益。倍率封顶 [LIFT_MAX_GAIN] 防止过曝。
     */
    private fun liftPaperWhite(bgr: Mat) {
        val gray = Mat()
        val small = Mat()
        try {
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            // 用缩略图算分位，省时且足够代表整页
            Imgproc.resize(gray, small, Size(160.0, 160.0), 0.0, 0.0, Imgproc.INTER_AREA)
            val p = percentile(small, PAPER_PERCENTILE)
            if (p <= 1.0) return
            val gain = (PAPER_TARGET / p).coerceAtMost(LIFT_MAX_GAIN)
            if (gain > 1.0) {
                Core.multiply(bgr, Scalar(gain, gain, gain), bgr)
            }
        } finally {
            gray.release(); small.release()
        }
    }

    /** 纸面提白（灰度版）。 */
    private fun liftPaperWhiteGray(gray: Mat) {
        val small = Mat()
        try {
            Imgproc.resize(gray, small, Size(160.0, 160.0), 0.0, 0.0, Imgproc.INTER_AREA)
            val p = percentile(small, PAPER_PERCENTILE)
            if (p <= 1.0) return
            val gain = (PAPER_TARGET / p).coerceAtMost(LIFT_MAX_GAIN)
            if (gain > 1.0) {
                Core.multiply(gray, Scalar(gain), gray)
            }
        } finally {
            small.release()
        }
    }

    /**
     * 二级平坦化：把"文字密集处纸面偏深"的残余低频不均压平。
     *
     * 为什么第一级不够：第一级背景核 ≈ 长边/12（4000px 页面 → 333px），
     * 而一段正文连同行间留白本身就有几百 px 见方，形态学闭运算填不平它，
     * 于是背景场在文字块处被拉低百分之几，除法后整块偏灰發深。
     *
     * 做法：在 [RESIDUAL_EDGE] 分辨率上再用更大的等效核（≈500px@4000px）
     * 估计一次残余场，然后 **只做单向提亮**：
     *     gain = clamp(P85(场) / 局部场, 1.0, [RESIDUAL_MAX_GAIN])
     *     out  = in × gain
     * 白化仍由后续 liftPaperWhite 收口，这里只负责"把整页纸面压到同一亮度"。
     *
     * ★ v1.5.7（用户反馈"文字背景黑色阴影很重"）：分子从「页均值」改为
     * **背景场的 85 分位**（与 liftPaperWhite 同口径的"纸面代表亮度"）。
     * 页均值会被大片正文/插图拉低——文字越密，基准越低，压平越不彻底；
     * P85 是纸面本身，文字密集处的局部场（被文字拉低到 P85 以下）得到
     * 充分的提升，而阴影暗角（局部场远低于纸面亮度）的提升幅度也随之
     * 增大，因此上限从 1.5 放宽到 2.2。纯平坦、无目标白点，暗光下的
     * 深色整页不会被强制提白（分子随图自适应，这正是相对固定 245 目标
     * 方案的优势，tools/train/_shadow/shadow_ab.jpg 的 C 方案对比）。
     * 下限取 1.0 表示"绝不压暗"——已经够白的页不会被反向拉灰。
     *
     * 实测（tools/train/diag_shadow_flat.py，纸面 P85）：
     *   bookpage 250 / book2 252 / photo 255，与旧方案一致、无回归；
     *   阴影重灾区（横躺书页暗角）纸面明显更白更均匀。
     */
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

    /** 二级平坦化的工作分辨率上限（长边）。比第一级更低：要处理的是更粗的低频。 */
    private const val RESIDUAL_EDGE = 600

    /** 二级核除数：600/8 = 75，等效到 4000px 页面约 500px 核。 */
    private const val RESIDUAL_K_DIV = 8

    /** 二级核上限（工作分辨率上）。 */
    private const val RESIDUAL_K_MAX = 151

    /** 二级高斯 sigma 除数。 */
    private const val RESIDUAL_SIGMA_DIV = 8.0

    /**
     * 二级平坦化的最大增益。只提亮不压暗，故下限恒为 1.0。
     * v1.5.7 分子改为 P85 后暗角提升幅度变大，上限从 1.5 放宽到 2.2；
     * v1.5.8 真机反馈影印书页（边缘阴影深）仍偏灰，进一步放宽到 2.6。
     */
    private const val RESIDUAL_MAX_GAIN = 2.6

    /** 二级平坦化取"纸面代表亮度"的分位（与 liftPaperWhite 同口径）。 */
    private const val RESIDUAL_PAPER_PERCENTILE = 85.0

    /**
     * 求 8 位单通道图的 p 分位灰度。
     *
     * 自己数直方图，不用 Imgproc.calcHist —— 后者的 Java 签名要求
     * MatOfInt / MatOfFloat 包装类，为一次 256 桶统计绕这一圈不值得，
     * 而且直方图本身就是 O(n + 256)，比排序快。
     * 输入是 160×160 的缩略图（25600 像素），开销可以忽略。
     */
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

    /** USM 反锐化掩膜，amount 越大边缘越硬。 */
    private fun applyUnsharpMask(mat: Mat, amount: Double) {
        val blurred = Mat()
        Imgproc.GaussianBlur(mat, blurred, Size(0.0, 0.0), 1.2)
        Core.addWeighted(mat, 1.0 + amount, blurred, -amount, 0.0, mat)
        blurred.release()
    }

    /**
     * ★ 已随 v1.5.5 移除 medianBlur 去噪（removeSaltNoise）：
     * 3×3 中值会把 1~2px 细笔画当孤立噪声抹掉/打断（屏幕拍摄细体字断裂的
     * 主因之一），孤立噪点改由 binarizeBlackWhite 的 CC 面积过滤清理。
     */

    // ====================================================================
    // P0 反光抑制（glare）—— 纯 OpenCV，无 Android/OCR 依赖。
    // 与 tools/benchmark/glare.py 同算法；核心函数由 sync_skew.py 逐字同步到
    // jvmcheck/InkSkewCore.kt，桌面 JVM 真跑验证后才进包。
    //
    // 核心洞察：塑封高光是加性抬亮（黑字 50→200、纸面 255），信息在轻中度时
    // 仍在，只是对比度被压到几乎不可见。除法去阴影是乘性模型，救不了加性高光。
    // 最本质的判据 = 局部 min 池化：正常页文字区 ~26，高光区 ~157/192/221，
    // 可分性极强，天然不会把正常笔画/暗角误判为高光。
    // ====================================================================

    /**
     * 反光抑制主入口（原地修改 [bgr]，3 通道 8U）。
     *
     * 流程（与 glare.py 一致，仅通道处理改为保色增益以适应彩色去阴影模式）：
     *   1. 灰度化 → 局部 min 池化(15×15) > [GLARE_MINPOOL] 得候选掩膜；
     *   2. 闭运算(15) 连片 → 开运算(2) 去孤立噪点；高光占比 < [GLARE_MIN_FRAC]
     *      视为无高光，恒等返回；
     *   3. 掩膜内灰度 p5/p95 分位，跨度 < [GLARE_MIN_RANGE] 视为信息物理丢失，
     *      跳过（拉伸只会放大噪声）；
     *   4. 分位重映射 p5→40 / p95→255；重映射后掩膜内墨占比 >
     *      [GLARE_MAX_INK_FRAC] 视为噪声爆炸，回退；
     *   5. 掩膜高斯羽化(sigma=[GLARE_FEATHER_SIGMA])，按"重映射/原灰"增益等比
     *      作用于 BGR 三通道 —— 压暗被抬亮的墨，同时保留色彩（与 Python 版
     *      输出灰度不同，这是端侧保色适配；灰度图下两者数值完全一致）。
     *
     * ★ 全程不把任何像素置纯白 255（遵守擦除铁律：抬均值 → Sauvola 阈值上移
     *   → 误判更多墨）；全部来自图像自身局部统计，无生成器参数/OCR 闭环。
     *
     * @return 诊断信息；[GlareInfo.applied]=false 表示未改动图像。
     */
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

    /** 统计掩膜内灰度直方图（256 桶）。 */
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

    /** 直方图 p 分位（p 为百分数，如 5.0）。 */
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

    /** 原图模式的保守对比度拉伸，只做轻微自动色阶。 */
    private fun applySimpleContrast(src: Bitmap): Bitmap {
        val out = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(out)
        val paint = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
        val cm = android.graphics.ColorMatrix(
            floatArrayOf(
                1.06f, 0f, 0f, 0f, -4f,
                0f, 1.06f, 0f, 0f, -4f,
                0f, 0f, 1.06f, 0f, -4f,
                0f, 0f, 0f, 1f, 0f
            )
        )
        paint.colorFilter = android.graphics.ColorMatrixColorFilter(cm)
        canvas.drawBitmap(src, 0f, 0f, paint)
        return out
    }

    // ---- P0 反光抑制阈值（与 tools/benchmark/glare.py 一致，sync_skew 校验）----
    /** 检测工作图长边上限：benchmark 全部阈值在 416px 标定，大图先降到此尺度。 */
    private const val GLARE_WORK_EDGE = 416
    /** 局部 min 池化核（像素），相对工作图。 */
    private const val GLARE_MINPOOL_KSIZE = 15
    /** 局部 min > 此值 → 该处墨被高光抬亮（正常页文字区 ~26）。 */
    private const val GLARE_MINPOOL = 110.0
    /** 高光占比下限，低于此值视为无高光（防误伤干净页）。 */
    private const val GLARE_MIN_FRAC = 0.003
    /** 掩膜闭运算核（连片）。 */
    private const val GLARE_CLOSE_KSIZE = 15
    /** 掩膜开运算核（去孤立噪点）。 */
    private const val GLARE_OPEN_KSIZE = 2
    /** 掩膜羽化 sigma（避免边界硬切）。 */
    private const val GLARE_FEATHER_SIGMA = 7.0
    /** 重映射低/高分位（墨锚点 / 纸锚点）。 */
    private const val GLARE_LO_Q = 5.0
    private const val GLARE_HI_Q = 95.0
    /** 低分位→暗墨（非纯黑，避免噪声爆炸）；高分位→纸白。 */
    private const val GLARE_LO_VAL = 40.0
    private const val GLARE_HI_VAL = 255.0
    /** 分位跨度低于此值视为信息已物理丢失，跳过。 */
    private const val GLARE_MIN_RANGE = 13.0
    /** 重映射后墨占比超此值视为噪声爆炸，回退。 */
    private const val GLARE_MAX_INK_FRAC = 0.30

    /** 彩色去阴影时把整体亮度提一点，避免画面偏灰。 */
    private const val COLOR_LIFT = 3.0

    /** CLAHE 的对比度裁剪限值。2.5 偏强，2.0 在文档上去噪更稳。 */
    private const val CLAHE_CLIP = 2.0

    /** 纸面提白的目标亮度。留 3 级余量避免纯白溢出。 */
    private const val PAPER_TARGET = 252.0

    /** 代表"纸面"的分位。85 比 90/97 更贴近整页纸面（高光不易带偏）。 */
    private const val PAPER_PERCENTILE = 85.0

    /** 提白/白平衡的最大增益。超过这个值会把纸面噪点放大成麻点。 */
    private const val LIFT_MAX_GAIN = 1.25

    /**
     * 供 UI 展示的模式列表。
     *
     * ★ v1.5.20：黑白提前到第一个——默认效果，扫描文档最常用。
     */
    fun availableModes(): List<Mode> = listOf(
        Mode.BLACK_WHITE, Mode.DE_SHADOW, Mode.REMOVE_INK, Mode.GRAYSCALE, Mode.ORIGINAL
    )
}

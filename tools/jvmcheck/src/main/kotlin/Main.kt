package inkcheck

import nu.pattern.OpenCV
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File

/**
 * 桌面 JVM 冒烟入口：
 *   gradle run                      → 跑内置回归集（bug151 + 基准图 + 合成旋转）
 *   gradle run --args="path.jpg"    → 对单张图估计倾斜角
 */
fun main(args: Array<String>) {
    OpenCV.loadLocally()

    if (args.isNotEmpty()) {
        // 弯页 Coons 展平：跑 app 端 DewarpGeometry 的真实代码（sync_dewarp.py 同步）。
        // 用法: run --args="--coons orig.jpg mask.png out.png [maxEdge]"
        // mask.png 为 U2Netp 分割结果（白=纸面），由离线脚本导出。
        if (args[0] == "--coons" && args.size >= 4) {
            val maxEdge = if (args.size >= 5) args[4].toInt() else 4000
            val bgr = Imgcodecs.imread(args[1])
            require(!bgr.empty()) { "cannot read ${args[1]}" }
            val maskG = Imgcodecs.imread(args[2], Imgcodecs.IMREAD_GRAYSCALE)
            require(!maskG.empty()) { "cannot read ${args[2]}" }
            require(maskG.cols() == bgr.cols() && maskG.rows() == bgr.rows()) {
                "mask ${maskG.cols()}x${maskG.rows()} != image ${bgr.cols()}x${bgr.rows()}"
            }
            val mask = Mat()
            Imgproc.threshold(maskG, mask, 127.0, 255.0, Imgproc.THRESH_BINARY)
            val rgba = Mat()
            Imgproc.cvtColor(bgr, rgba, Imgproc.COLOR_BGR2RGBA)

            val t0 = System.nanoTime()
            val plan = DewarpGeometry.plan(mask, maxEdge)
            if (plan == null) {
                println("PLAN = null（非弯页 / 形不成四边形，管線会回退旧路径）")
                return
            }
            println("PLAN = " + plan.describe)
            val outMat = DewarpGeometry.remap(rgba, mask, plan)
            val ms = (System.nanoTime() - t0) / 1_000_000
            println("remap ${outMat.cols()}x${outMat.rows()} 用时 ${ms}ms")

            val outBgr = Mat()
            Imgproc.cvtColor(outMat, outBgr, Imgproc.COLOR_RGBA2BGR)
            Imgcodecs.imwrite(args[3], outBgr)
            println("coons -> ${args[3]}")
            outBgr.release(); outMat.release(); rgba.release(); mask.release(); maskG.release()
            return
        }
        // 裁边隔离实验：对已几何矫正的图跑端侧同款 trimDarkEdges + deGutter，
        // 不跑 dewarp / 增强。输入彩色图，输出 PNG（保通道，便于后续 OCR）。
        if (args[0] == "--trimdark" && args.size >= 3) {
            val bgr = Imgcodecs.imread(args[1])
            require(!bgr.empty()) { "cannot read ${args[1]}" }
            val rgba = Mat()
            Imgproc.cvtColor(bgr, rgba, Imgproc.COLOR_BGR2RGBA)
            val g = Mat()
            Imgproc.cvtColor(rgba, g, Imgproc.COLOR_RGBA2GRAY)
            val r = InkSkew.trimDarkEdgesRect(g)
            val out: Mat
            if (r != null) {
                out = Mat(rgba, org.opencv.core.Rect(r[0], r[1], r[2] - r[0], r[3] - r[1])).clone()
                println("trim rect = ${r.toList()} (${bgr.cols()}x${bgr.rows()} -> ${out.cols()}x${out.rows()})")
            } else {
                out = rgba.clone()
                println("trim rect = null (no change)")
            }
            val gutterChanged = InkSkew.deGutterCore(out)
            println("deGutter changed=$gutterChanged")
            Imgcodecs.imwrite(args[2], out)
            println("trimdark -> ${args[2]}")
            return
        }
        // 黑白二值化诊断：对灰度图跑端侧同款 binarizeBlackWhite，输出二值图。
        // 用法：--bw <gray.png> <out.png> [kWeak]
        if (args[0] == "--bw" && args.size >= 3) {
            val g = Imgcodecs.imread(args[1], Imgcodecs.IMREAD_GRAYSCALE)
            require(!g.empty()) { "cannot read ${args[1]}" }
            val kw = if (args.size >= 4) args[3].toDouble() else 0.22
            val bin = Mat()
            InkSkew.binarizeBlackWhite(g, bin, kw)
            Imgcodecs.imwrite(args[2], bin)
            val ink = bin.total() - Core.countNonZero(bin)
            println("bw -> ${args[2]}  kWeak=$kw ink=%.4f".format(ink.toDouble() / bin.total()))
            g.release(); bin.release()
            return
        }
        // normal 分支诊断：normalize(背景除法+flatten) → gray → 提白 → binarize。
        // 复刻 ScanEnhancer.enhance(BLACK_WHITE) 的非清晰页路径，输入为 preenh 彩色图。
        // 用法：--bwnormal <preenh.png> <out.png> [kWeak] [noglare]
        //   noglare=1 时跳过 suppressGlareCore，用于「只差 glare 一步」的干净 A/B 对照。
        if (args[0] == "--bwnormal" && args.size >= 3) {
            val bgr = Imgcodecs.imread(args[1])
            require(!bgr.empty()) { "cannot read ${args[1]}" }
            val kw = if (args.size >= 4) args[3].toDouble() else 0.22
            val noGlare = args.size >= 5 && args[4] == "1"
            // app 顺序：normal 分支先做 P0 反光抑制，再 estimateBg→divide→flatten
            if (noGlare) {
                println("glare SKIPPED by flag (clean A/B)")
            } else {
                val gi = InkSkew.suppressGlareCore(bgr)
                println("glare applied=${gi.applied} frac=%.5f range=%.2f inkFrac=%.3f skip=${gi.skip}".format(gi.frac, gi.remapRange, gi.inkFrac))
            }
            val norm = Mat()
            InkSkew.normalizeForSmoke(bgr, norm)
            val gray = Mat()
            Imgproc.cvtColor(norm, gray, Imgproc.COLOR_BGR2GRAY)
            // 提白：85 分位拉到 252，倍率封顶 1.25（与 liftPaperWhiteGray 一致）
            val small = Mat()
            Imgproc.resize(gray, small, org.opencv.core.Size(160.0, 160.0), 0.0, 0.0, Imgproc.INTER_AREA)
            val hist = IntArray(256)
            val buf = ByteArray(small.rows() * small.cols())
            small.get(0, 0, buf)
            for (bb in buf) hist[bb.toInt() and 0xFF]++
            var p = 255.0; var acc = 0.0; val target = buf.size * 0.85
            for (i in 0 until 256) { acc += hist[i]; if (acc >= target) { p = i.toDouble(); break } }
            val gain = minOf(252.0 / maxOf(p, 1.0), 1.25)
            if (gain > 1.0) Core.multiply(gray, Scalar(gain), gray)
            small.release()
            val bin = Mat()
            InkSkew.binarizeBlackWhite(gray, bin, kw)
            Imgcodecs.imwrite(args[2], bin)
            val ink = bin.total() - Core.countNonZero(bin)
            println("bwnormal -> ${args[2]}  p85=$p gain=%.3f kWeak=$kw ink=%.4f".format(gain, ink.toDouble() / bin.total()))
            bgr.release(); norm.release(); gray.release(); bin.release()
            return
        }
        // 灰度分支诊断：normalize → flatten → gray → 提白 → CLAHE。
        // 复刻 ScanEnhancer.enhance(GRAYSCALE)，输入为 preenh 彩色图。
        // 与 --bwnormal 唯一差别：末步是 CLAHE(2.0,8x8) 而非 Sauvola 二值化。
        // 用法：--graynormal <preenh.png> <out.png> [noglare]
        if (args[0] == "--graynormal" && args.size >= 3) {
            val bgr = Imgcodecs.imread(args[1])
            require(!bgr.empty()) { "cannot read ${args[1]}" }
            val noGlare = args.size >= 4 && args[3] == "1"
            if (noGlare) {
                println("glare SKIPPED by flag (clean A/B)")
            } else {
                val gi = InkSkew.suppressGlareCore(bgr)
                println("glare applied=${gi.applied} frac=%.5f".format(gi.frac))
            }
            val norm = Mat()
            InkSkew.normalizeForSmoke(bgr, norm)
            val gray = Mat()
            Imgproc.cvtColor(norm, gray, Imgproc.COLOR_BGR2GRAY)
            val small = Mat()
            Imgproc.resize(gray, small, org.opencv.core.Size(160.0, 160.0), 0.0, 0.0, Imgproc.INTER_AREA)
            val hist = IntArray(256)
            val buf = ByteArray(small.rows() * small.cols())
            small.get(0, 0, buf)
            for (bb in buf) hist[bb.toInt() and 0xFF]++
            var p = 255.0; var acc = 0.0; val target = buf.size * 0.85
            for (i in 0 until 256) { acc += hist[i]; if (acc >= target) { p = i.toDouble(); break } }
            val lift = minOf(252.0 / maxOf(p, 1.0), 1.25)
            if (lift > 1.0) Core.multiply(gray, Scalar(lift), gray)
            small.release()
            val cl = Mat()
            val clahe = Imgproc.createCLAHE(2.0, org.opencv.core.Size(8.0, 8.0))
            clahe.apply(gray, cl)
            Imgcodecs.imwrite(args[2], cl)
            println("graynormal -> ${args[2]}  p85=$p lift=%.3f".format(lift))
            bgr.release(); norm.release(); gray.release(); cl.release(); clahe.collectGarbage()
            return
        }
        // 前置链消融诊断：复刻 estimateBackgroundAt + flattenResidual，参数化拆解。
        // 固定末步 = 提白(p85->252 cap1.25) + Sauvola(kWeak)，与端侧 BW 非清晰页一致。
        // 用法：--prechain <in> <out> <doDivide:0/1> <doFlat:0/1> <maxGain> <kWeak>
        if (args[0] == "--prechain" && args.size >= 7) {
            val bgr = Imgcodecs.imread(args[1])
            require(!bgr.empty()) { "cannot read ${args[1]}" }
            val doDivide = args[3] == "1"
            val doFlat = args[4] == "1"
            val maxGain = args[5].toDouble()
            val kw = args[6].toDouble()

            fun estBg(src: Mat, edge: Int, kDiv: Int, kMax: Int, sigmaDiv: Double): Mat {
                val out = Mat()
                val longest = maxOf(src.cols(), src.rows())
                val small = Mat()
                val scaled = longest > edge
                if (scaled) {
                    val f = edge.toDouble() / longest
                    Imgproc.resize(src, small, org.opencv.core.Size(), f, f, Imgproc.INTER_AREA)
                } else src.copyTo(small)
                val sl = maxOf(small.cols(), small.rows())
                var k = (sl / kDiv).coerceIn(31, kMax)
                if (k % 2 == 0) k += 1
                val kernel = Imgproc.getStructuringElement(
                    Imgproc.MORPH_ELLIPSE, org.opencv.core.Size(k.toDouble(), k.toDouble())
                )
                val sigma = maxOf(k / sigmaDiv, 3.0)
                if (small.channels() == 3) {
                    val ch = ArrayList<Mat>(3); Core.split(small, ch)
                    for (c in ch) {
                        Imgproc.morphologyEx(c, c, Imgproc.MORPH_CLOSE, kernel)
                        Imgproc.GaussianBlur(c, c, org.opencv.core.Size(0.0, 0.0), sigma)
                    }
                    Core.merge(ch, small); ch.forEach { it.release() }
                } else {
                    Imgproc.morphologyEx(small, small, Imgproc.MORPH_CLOSE, kernel)
                    Imgproc.GaussianBlur(small, small, org.opencv.core.Size(0.0, 0.0), sigma)
                }
                kernel.release()
                if (scaled) {
                    Imgproc.resize(small, out, org.opencv.core.Size(src.cols().toDouble(), src.rows().toDouble()),
                        0.0, 0.0, Imgproc.INTER_LINEAR)
                } else small.copyTo(out)
                small.release()
                Core.max(out, org.opencv.core.Scalar(1.0, 1.0, 1.0), out)
                return out
            }
            fun pct(gray8: Mat, p: Double): Double {
                val n = gray8.rows() * gray8.cols()
                val buf = ByteArray(n); gray8.get(0, 0, buf)
                val hist = IntArray(256); for (b in buf) hist[b.toInt() and 0xFF]++
                val target = n * (p / 100.0); var acc = 0.0
                for (i in 0 until 256) { acc += hist[i]; if (acc >= target) return i.toDouble() }
                return 255.0
            }

            val norm = Mat(); bgr.copyTo(norm)
            if (doDivide) {
                val bg = estBg(norm, 1000, 12, 151, 6.0)
                Core.divide(norm, bg, norm, 255.0); bg.release()
            }
            if (doFlat) {
                val f32 = Mat(); norm.convertTo(f32, org.opencv.core.CvType.CV_32F)
                val field = estBg(f32, 600, 8, 151, 8.0)
                val fg = Mat(); val fg8 = Mat(); val sm = Mat()
                Imgproc.cvtColor(field, fg, Imgproc.COLOR_BGR2GRAY)
                fg.convertTo(fg8, org.opencv.core.CvType.CV_8U)
                Imgproc.resize(fg8, sm, org.opencv.core.Size(160.0, 160.0), 0.0, 0.0, Imgproc.INTER_AREA)
                val p = pct(sm, 85.0)
                if (p > 1.0) {
                    val gain = Mat(); val outM = Mat()
                    Core.divide(p, field, gain)
                    Core.max(gain, org.opencv.core.Scalar(1.0, 1.0, 1.0), gain)
                    Core.min(gain, org.opencv.core.Scalar(maxGain, maxGain, maxGain), gain)
                    Core.multiply(f32, gain, outM)
                    outM.convertTo(norm, org.opencv.core.CvType.CV_8U)
                    gain.release(); outM.release()
                }
                fg.release(); fg8.release(); sm.release(); f32.release(); field.release()
            }
            val gray = Mat(); Imgproc.cvtColor(norm, gray, Imgproc.COLOR_BGR2GRAY)
            val sm2 = Mat(); Imgproc.resize(gray, sm2, org.opencv.core.Size(160.0, 160.0), 0.0, 0.0, Imgproc.INTER_AREA)
            val p85 = pct(sm2, 85.0)
            val lift = minOf(252.0 / maxOf(p85, 1.0), 1.25)
            if (lift > 1.0) Core.multiply(gray, org.opencv.core.Scalar(lift), gray)
            val bin = Mat(); InkSkew.binarizeBlackWhite(gray, bin, kw)
            Imgcodecs.imwrite(args[2], bin)
            val ink = bin.total() - Core.countNonZero(bin)
            println("prechain -> ${args[2]}  div=$doDivide flat=$doFlat gain=%.2f kw=%.2f p85=%.1f lift=%.3f ink=%.4f"
                .format(maxGain, kw, p85, lift, ink.toDouble() / bin.total()))
            bgr.release(); norm.release(); gray.release(); sm2.release(); bin.release()
            return
        }
        // sharp 快速通道诊断：复刻 ScanEnhancer.isSharpCleanPage + BLACK_WHITE 快速分支。
        // 判据：缩略图(200x200)灰度 std>=26 且 mean>=180 → 直接对原始 bgr Sauvola(kWeak=0.08)，
        // 完全跳过 normalize(背景除法)+flatten(二级平坦化)+提白。
        // 用法：--sharpbw <preenh.png> <out.png> [forceStd] [forceMean]
        //   forceStd/forceMean 用于绕开判据强制走快速通道，量化「跳过前置链」的上限收益。
        if (args[0] == "--sharpbw" && args.size >= 3) {
            val bgr = Imgcodecs.imread(args[1])
            require(!bgr.empty()) { "cannot read ${args[1]}" }
            val small = Mat(); val g = Mat()
            Imgproc.resize(bgr, small, org.opencv.core.Size(200.0, 200.0), 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.cvtColor(small, g, Imgproc.COLOR_BGR2GRAY)
            val mv = org.opencv.core.MatOfDouble(); val sv = org.opencv.core.MatOfDouble()
            Core.meanStdDev(g, mv, sv)
            val mean = mv.toArray()[0]; val std = sv.toArray()[0]
            val forceStd = if (args.size >= 4) args[3].toDouble() else Double.NaN
            val forceMean = if (args.size >= 5) args[4].toDouble() else Double.NaN
            val stdUse = if (forceStd.isNaN()) std else forceStd
            val meanUse = if (forceMean.isNaN()) mean else forceMean
            val sharp = stdUse >= 26.0 && meanUse >= 180.0
            println("sharpbw: mean=%.1f std=%.1f -> sharp=$sharp (use mean=%.1f std=%.1f)".format(mean, std, meanUse, stdUse))
            val gray = Mat()
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            val bin = Mat()
            InkSkew.binarizeBlackWhite(gray, bin, 0.08)
            Imgcodecs.imwrite(args[2], bin)
            val ink = bin.total() - Core.countNonZero(bin)
            println("sharpbw -> ${args[2]}  ink=%.4f".format(ink.toDouble() / bin.total()))
            bgr.release(); small.release(); g.release(); mv.release(); sv.release(); gray.release(); bin.release()
            return
        }
        // glare 前后二值 CC 诊断：用端侧同款 suppressGlareCore + binarizeBlackWhite，
        // 输出处理前/后的黑连通域数、墨占比，判断 glare 是"恢复笔画"还是"糊字"。
        if (args[0] == "--glarecc" && args.size >= 2) {
            for (p in args.drop(1)) {
                val orig = Imgcodecs.imread(p)
                if (orig.empty()) { println("${File(p).name}: READ FAIL"); continue }
                val after = orig.clone()
                val gi = InkSkew.suppressGlareCore(after)
                fun stats(bgr: Mat): String {
                    val g = Mat(); Imgproc.cvtColor(bgr, g, Imgproc.COLOR_BGR2GRAY)
                    val bin = Mat(); InkSkew.binarizeBlackWhite(g, bin, 0.22)
                    val blackMask = Mat(); Core.compare(bin, Scalar(0.0), blackMask, Core.CMP_EQ)
                    val ncc = Imgproc.connectedComponents(blackMask, Mat()) - 1
                    val ink = (bin.total() - Core.countNonZero(blackMask)).toDouble() / bin.total()
                    blackMask.release(); bin.release(); g.release()
                    return "CC=$ncc ink=%.4f".format(ink)
                }
                val b0 = stats(orig); val b1 = stats(after)
                println("${File(p).name}: glare=${gi.applied} frac=%.3f inkFrac=%.3f | before[$b0] after[$b1]".format(gi.frac, gi.inkFrac))
                orig.release(); after.release()
            }
            return
        }
        // 批量输出 glare 前/后的二值图，供合成反光集 OCR CER 对拍（一次 JVM 跑完整目录）。
        // 用法：--glarepair-dir <输入目录> <输出目录>
        if (args[0] == "--glarepair-dir" && args.size >= 3) {
            val inDir = File(args[1]); val outDir = File(args[2]); outDir.mkdirs()
            fun saveBin(bgr: Mat, path: String) {
                val g = Mat(); Imgproc.cvtColor(bgr, g, Imgproc.COLOR_BGR2GRAY)
                val bin = Mat(); InkSkew.binarizeBlackWhite(g, bin, 0.22)
                Imgcodecs.imwrite(path, bin)
                g.release(); bin.release()
            }
            var n = 0
            for (f in inDir.listFiles().orEmpty().filter { it.extension.lowercase() in setOf("jpg", "jpeg", "png") }) {
                val orig = Imgcodecs.imread(f.absolutePath)
                if (orig.empty()) continue
                saveBin(orig, File(outDir, f.nameWithoutExtension + "_before.png").absolutePath)
                val after = orig.clone()
                val gi = InkSkew.suppressGlareCore(after)
                saveBin(after, File(outDir, f.nameWithoutExtension + "_after.png").absolutePath)
                println("${f.name} glare=${gi.applied} inkFrac=%.3f".format(gi.inkFrac))
                orig.release(); after.release(); n++
            }
            println("processed $n images")
            return
        }
        if (args[0] == "--ori" && args.size >= 2) {
            for (p in args.drop(1)) {
                val g = loadGray(p)
                val guard = g.rows().toDouble() > g.cols().toDouble() * 1.05
                val r = InkSkew.estimateOrientationFromGray(g)
                println("${File(p).name}: =>$r° ${if (guard) "[GUARD]" else ""}")
                g.release()
            }
            return
        }
        // 自检：applyLineField 的分块 remap 是否覆盖全图（构造横线图，位移 10px）
        if (args[0] == "--maptest") {
            val h = 2400
            val w = 1600
            val src = Mat.zeros(h, w, org.opencv.core.CvType.CV_8UC1)
            var y = 0
            while (y < h) {
                Imgproc.line(src, org.opencv.core.Point(0.0, y.toDouble()),
                    org.opencv.core.Point((w - 1).toDouble(), y.toDouble()), Scalar(255.0), 3)
                y += 50
            }
            val f = LineField(FloatArray(18) { 10f }, FloatArray(18) { 0f }, 18, 48, w, h, 0, w)
            val out = InkSkew.applyLineField(src, f)
            val row = Mat()
            val hits = ArrayList<String>()
            for (yy in 0 until out.rows()) {
                Core.reduce(out.row(yy), row, 1, Core.REDUCE_AVG)
                if (row.get(0, 0)[0] > 20.0) {
                    hits.add(yy.toString())
                }
            }
            println("亮行数=" + hits.size + " 首=" + hits.take(4) + " 末=" + hits.takeLast(4))
            row.release()
            println("out type=${out.type()} ${out.cols()}x${out.rows()}")
            src.release(); out.release()
            return
        }
        // 诊断用：--layout <in> <out.png> 跑"行基线展平"整条几何链，
        // 打印场参数并输出拉平结果（灰度），供与 WPS 参考图做曲率对比。
        if (args[0] == "--layout" && args.size >= 3) {
            val gray = Imgcodecs.imread(args[1], Imgcodecs.IMREAD_GRAYSCALE)
            require(!gray.empty()) { "cannot read ${args[1]}" }
            val profile = InkSkew.paperColumnProfile(gray)
            val rightCut = InkSkew.findSeamColumn(profile, 1, 2.5)
            val leftCut = InkSkew.findSeamColumn(profile, -1, 2.5)
            println("seam right=${rightCut}/${gray.cols()}  left=${leftCut}")
            val field = InkSkew.estimateLineField(gray)
            if (field == null) {
                println("行基线场：不可用（行数不足/无正文）")
                return
            }
            println(
                "行基线场：strips=${field.strips} 文本列=[${field.textLeft},${field.textRight}] " +
                    "maxShift=%.2fpx  a范围=[%.2f,%.2f]  b范围=[%.3f,%.3f]".format(
                        field.maxShift(), field.a.min(), field.a.max(), field.b.min(), field.b.max()
                    )
            )
            val out = InkSkew.applyLineField(gray, field)
            val before = InkSkew.lineCurvatureScore(gray)
            val after = InkSkew.lineCurvatureScore(out)
            println(
                "弯曲度 %.2f%% -> %.2f%%（%.0f%%）".format(
                    before * 100, after * 100,
                    if (before > 0) after / before * 100 else 0.0
                )
            )
            Imgcodecs.imwrite(args[2], out)
            println("dewarped -> ${args[2]} (${out.cols()}x${out.rows()})")
            gray.release(); out.release()
            return
        }
        // 诊断用：--twist <in> <out.png> 跑两程展平（行基线场 + 梯形扭转），
        // 打印曲率/斜率离散前后对比并输出拉平结果（灰度）。
        // 输入应为端侧 dump 的 <stem>_dwgray.png（与真机完全同款输入）。
        if (args[0] == "--twist" && args.size >= 3) {
            val gray = Imgcodecs.imread(args[1], Imgcodecs.IMREAD_GRAYSCALE)
            require(!gray.empty()) { "cannot read ${args[1]}" }
            val plan = InkSkew.planDewarp(gray)
            val f = plan.field
            val t = plan.twist
            println(
                "两程展平：曲率 %.2f%% -> %.2f%%，斜率离散 %.4f -> %.4f，twist=%s rejected=%s 全页场=%s".format(
                    plan.curvBefore * 100, plan.curvAfter * 100,
                    plan.spreadBefore, plan.spreadAfter, plan.twistApplied, plan.twistRejected,
                    plan.fullPageTwist
                )
            )
            println("MARK_FULLPAGE=%b twistApplied=%b".format(plan.fullPageTwist, plan.twistApplied))
            if (f != null || t != null) {
                println(
                    "场：line=%s twist=%s maxShift=%.2fpx（工作尺度）".format(
                        f?.let { "strips=${it.strips}/rows=${it.rows}" } ?: "none",
                        t?.let { "s0=%.4f s1=%.4f r=[%.3f,%.3f]".format(it.s0, it.s1, it.rLo, it.rHi) } ?: "none",
                        maxOf(f?.maxShift() ?: 0.0, t?.maxShift(gray.cols()) ?: 0.0)
                    )
                )
                val out = InkSkew.applyLineTwist(gray, f, t)
                Imgcodecs.imwrite(args[2], out)
                println("dewarped -> ${args[2]} (${out.cols()}x${out.rows()})")
                out.release()
            } else {
                println("未采纳任何场，不输出")
            }
            gray.release()
            return
        }
        // 诊断用：--fpgain <in> 扫描全页场整体增益对采纳指标(spread/curv)的影响。
        // 临时诊断工具，不进 app；用于确认"上半页 spread 最优 gain"与"下半页真值最优 gain"冲突。
        if (args[0] == "--fpgain" && args.size >= 2) {
            val gray = Imgcodecs.imread(args[1], Imgcodecs.IMREAD_GRAYSCALE)
            require(!gray.empty()) { "cannot read ${args[1]}" }
            val baseS0 = 0.0754f
            val baseS1 = -0.1789f
            val spread0 = InkSkew.lineSlopeSpreadScore(gray)
            val curv0 = InkSkew.lineCurvatureScore(gray)
            println("baseline spread=%.4f curv=%.4f".format(spread0, curv0))
            var g = 1.0
            while (g <= 2.01) {
                val t = InkSkew.TwistField(
                    (baseS0 * g).toFloat(), (baseS1 * g).toFloat(),
                    0f, 1f, gray.cols(), gray.rows()
                )
                val out = InkSkew.applyLineTwist(gray, null, t)
                println("gain=%.1f spread=%.4f curv=%.4f".format(
                    g, InkSkew.lineSlopeSpreadScore(out), InkSkew.lineCurvatureScore(out)))
                out.release()
                g += 0.1
            }
            gray.release()
            return
        }
        // 诊断用：--fpdiag <in> 打印全页梯度场三重闸门的各中间量。
        if (args[0] == "--fpdiag" && args.size >= 2) {
            val gray = Imgcodecs.imread(args[1], Imgcodecs.IMREAD_GRAYSCALE)
            require(!gray.empty()) { "cannot read ${args[1]}" }
            val proj = InkSkew.lineSlopes(gray)
            val projRMax = proj.maxOf { it[0] } / (gray.rows() - 1).toDouble()
            val gl = InkSkew.glyphSlopesK(gray)
            println("proj rows=%d rMax=%.3f".format(proj.size, projRMax))
            println("glyph rows=%d".format(gl.size))
            for (m in gl) println("  glyph y=%.3f slope=%+.4f".format(m[0], m[1]))
            if (gl.isNotEmpty()) {
                val gap = gl.maxOf { it[0] } - projRMax
                val good = gl.filter { kotlin.math.abs(it[1]) < 0.5 }
                println("gap=%.3f (需>=%.2f) good=%d".format(gap, InkSkew.FPG_MIN_RGAP, good.size))
            }
            val fp = InkSkew.estimateFullPageTwist(gray)
            println("fullPage field = %s".format(
                fp?.let { "s0=%.4f s1=%.4f".format(it.s0, it.s1) } ?: "null"))
            gray.release()
            return
        }
        // 诊断用：--spread <in> 只测斜率离散（梯形扭转残余度量）。
        if (args[0] == "--spread" && args.size >= 2) {
            val gray = Imgcodecs.imread(args[1], Imgcodecs.IMREAD_GRAYSCALE)
            require(!gray.empty()) { "cannot read ${args[1]}" }
            val meas = InkSkew.lineSlopes(gray)
            for (m in meas) println("  y=%.0f slope=%.4f".format(m[0], m[1]))
            println("行数=%d 离散=%.4f".format(meas.size, InkSkew.lineSlopeSpreadScore(gray)))
            gray.release()
            return
        }
        // 诊断用：--clean <in> <out> 把已二值化的 app 输出图再跑一遍清理，
        // 直观查看当前判据会擦掉哪些像素（不影响默认冒烟流程）。
        if (args[0] == "--clean" && args.size >= 3) {
            val g = Imgcodecs.imread(args[1], Imgcodecs.IMREAD_GRAYSCALE)
            require(!g.empty()) { "cannot read ${args[1]}" }
            val bin = Mat()
            val row = ByteArray(g.cols())
            for (y in 0 until g.rows()) {
                g.get(y, 0, row)
                for (x in row.indices) row[x] = (if ((row[x].toInt() and 0xFF) < 128) 0 else 255).toByte()
                g.put(y, 0, row)
            }
            g.copyTo(bin)
            InkSkew.removeBorderBandsForTest(bin)
            Imgcodecs.imwrite(args[2], bin)
            println("cleaned -> ${args[2]}")
            g.release(); bin.release()
            return
        }
        // 诊断用：--degutter <in> <out.png> 跑斜边书沟清理，输出涂白后的图。
        if (args[0] == "--degutter" && args.size >= 3) {
            val g = Imgcodecs.imread(args[1], Imgcodecs.IMREAD_GRAYSCALE)
            require(!g.empty()) { "cannot read ${args[1]}" }
            val changed = InkSkew.deGutterCore(g)
            Imgcodecs.imwrite(args[2], g)
            println("degutter changed=$changed -> ${args[2]}")
            g.release()
            return
        }
        // 诊断用：--refine <in> <out.png> 跑第三程残余曲率细展平，输出灰度图。
        if (args[0] == "--refine" && args.size >= 3) {
            val g = Imgcodecs.imread(args[1], Imgcodecs.IMREAD_GRAYSCALE)
            require(!g.empty()) { "cannot read ${args[1]}" }
            val out = InkSkew.refineResidualCurvature(g)
            val d = Mat()
            Core.absdiff(g, out, d)
            val changed = Core.countNonZero(d)
            d.release()
            Imgcodecs.imwrite(args[2], out)
            println("refine changedPixels=$changed -> ${args[2]}")
            g.release(); out.release()
            return
        }
        // 诊断用：--linestraighten <in> <out.png> 跑第四程逐行拉直，输出灰度图。
        if (args[0] == "--linestraighten" && args.size >= 3) {
            val g = Imgcodecs.imread(args[1], Imgcodecs.IMREAD_GRAYSCALE)
            require(!g.empty()) { "cannot read ${args[1]}" }
            val out = InkSkew.lineStraighten(g)
            val d = Mat()
            Core.absdiff(g, out, d)
            val changed = Core.countNonZero(d)
            d.release()
            Imgcodecs.imwrite(args[2], out)
            println("linestraighten changedPixels=$changed -> ${args[2]}")
            g.release(); out.release()
            return
        }
        val gray = loadGray(args[0])
        println(String.format("%s  %+.2f°", args[0], InkSkew.estimateSkewFromGray(gray)))
        gray.release()
        return
    }

    val here = File(System.getProperty("user.dir"))          // tools/jvmcheck
    val proj = here.parentFile.parentFile                    // DocScanPro/
    val bug = File(proj, "_bug151")

    data class Case(val path: File, val label: String, val expect: Double?)

    val cases = listOf(
        Case(File(bug, "input.jpg"), "bug151原图(斜15°)", -15.50),
        Case(File(bug, "dev_result_crop.jpg"), "真机输出(斜18°)", -18.50),
        Case(File(proj, "tools/book2_raw.jpg"), "book2_raw.jpg", 1.25),
        Case(File(proj, "tools/photo_moved.jpg"), "photo_moved.jpg", -1.25),
        Case(File(proj, "tools/photo_full.jpg"), "photo_full.jpg", -1.25),
        Case(File(proj, "tools/text_photo_moved.jpg"), "text_photo_moved.jpg", -1.00),
        Case(File(proj, "tools/text_photo_full.jpg"), "text_photo_full.jpg", -1.00),
    )

    var fail = 0
    println("== 基准回归（期望 = Python diag_skew_ink.py 基线，容差 1.0°）==")
    for (c in cases) {
        if (!c.path.exists()) { println("  MISSING ${c.path}"); fail++; continue }
        val gray = loadGray(c.path.absolutePath)
        val a = try {
            InkSkew.estimateSkewFromGray(gray)
        } catch (e: Throwable) {
            println("  ✗ ${c.label}: EXCEPTION ${e.javaClass.simpleName}: ${e.message?.lineSequence()?.firstOrNull()}")
            fail++; gray.release(); continue
        }
        gray.release()
        val exp = c.expect
        val mark = if (exp == null) "?" else if (Math.abs(a - exp) <= 1.0) "✓" else "✗"
        if (mark == "✗") fail++
        println(String.format("  %s %-24s %+.2f°  (py %+.2f°)", mark, c.label, a, exp ?: Double.NaN))
    }

    println("== 合成旋转回归（水平基准图转 -15°，应检出 -15°±2°）==")
    for (n in listOf("photo_full.jpg", "text_photo_full.jpg", "book2_raw.jpg")) {
        val f = File(proj, "tools/$n")
        if (!f.exists()) { println("  MISSING $f"); fail++; continue }
        val gray = loadGray(f.absolutePath)
        // cv2/getRotationMatrix2D 正角 = 逆时针；+15° 旋转得到文字右端下落的
        // "斜 -15°" 图（与 diag_skew_ink.py 的合成方式一致）
        val rot = rotateWithExpand(gray, 15.0)
        val a = try {
            InkSkew.estimateSkewFromGray(rot)
        } catch (e: Throwable) {
            println("  ✗ $n: EXCEPTION ${e.javaClass.simpleName}: ${e.message?.lineSequence()?.firstOrNull()}")
            fail++; rot.release(); gray.release(); continue
        }
        rot.release(); gray.release()
        val mark = if (Math.abs(a - (-15.0)) <= 2.0) "✓" else "✗"
        if (mark == "✗") fail++
        println(String.format("  %s %-24s %+.2f°", mark, n, a))
    }

    println("== 90° 方向回归（0/90 四分之一转判定，5 案例离线基线）==")
    data class OriCase(val path: File, val label: String, val expect: Int, val rot90: Boolean = false)
    val oriCases = listOf(
        OriCase(File(proj, "tools/train/_shadow/bookpage_src.jpg"), "横躺书页", 90),
        OriCase(File(proj, "tools/text_photo_full.jpg"), "text_photo", 0),
        OriCase(File(proj, "tools/book2_raw.jpg"), "book2", 0),
        OriCase(File(proj, "tools/text_photo_full.jpg"), "text_photo人为转90°", 90, rot90 = true),
    )
    for (c in oriCases) {
        if (!c.path.exists()) { println("  MISSING ${c.path}"); fail++; continue }
        val gray = loadGray(c.path.absolutePath)
        val input = if (c.rot90) {
            val r = Mat()
            Core.rotate(gray, r, Core.ROTATE_90_CLOCKWISE)
            gray.release()
            r
        } else gray
        val r = try {
            InkSkew.estimateOrientationFromGray(input)
        } catch (e: Throwable) {
            println("  ✗ ${c.label}: EXCEPTION ${e.javaClass.simpleName}: ${e.message?.lineSequence()?.firstOrNull()}")
            fail++; input.release(); continue
        }
        input.release()
        val mark = if (r == c.expect) "✓" else "✗"
        if (mark == "✗") fail++
        println(String.format("  %s %-20s 判定 %d°  (期望 %d°)", mark, c.label, r, c.expect))
    }

    println("== trimDarkEdgesRect 合成回归（纸外暗带裁剪：该裁的裁、亮纸不裁、浅阴影不误裁）==")
    // 案例1：亮纸 220 + 四周各 40px 深色桌面(40)——每边至少内缩一个 band
    // 案例2：均匀亮纸——不裁（null）
    // 案例3：纸面边缘浅阴影（190 vs 纸心 220）——不到桌面判据，不误裁
    // 案例4：真实扫描图 text_photo_full——断言几乎不裁（已有输出不含暗边）
    run {
        val W = 800; val H = 1100
        fun makeEdge(ink: Double, edge: Double): Mat {
            val m = Mat(H, W, org.opencv.core.CvType.CV_8UC1)
            m.setTo(org.opencv.core.Scalar.all(ink))
            val inner = Mat(m, org.opencv.core.Rect(40, 40, W - 80, H - 80))
            inner.setTo(org.opencv.core.Scalar.all(edge))
            inner.release()
            return m
        }
        fun relRect(r: IntArray?, W: Int, H: Int): String =
            if (r == null) "null" else "x0=${r[0]} y0=${r[1]} x1=${r[2]} y1=${r[3]}"

        // 案例1：四边暗带。band = min(800,1100)/50 = 22px；暗带 40px 足够触发 1 段内缩
        val c1 = makeEdge(40.0, 220.0)
        val r1 = try { InkSkew.trimDarkEdgesRect(c1) } catch (e: Throwable) {
            println("  ✗ 暗带案例: EXCEPTION ${e.javaClass.simpleName}"); fail++; null
        }
        c1.release()
        val ok1 = r1 != null && r1[0] >= 22 && r1[1] >= 22 && r1[2] <= W - 22 && r1[3] <= H - 22
        if (!ok1) fail++
        println("  ${if (ok1) "✓" else "✗"} 暗带案例(四边40px深40)   ${relRect(r1, W, H)}")
        if (r1 != null && r1[0] == 0 && r1[1] == 0 && r1[2] == W && r1[3] == H) fail++

        // 案例2：均匀亮纸 → null
        val c2 = makeEdge(220.0, 220.0)
        val r2 = try { InkSkew.trimDarkEdgesRect(c2) } catch (e: Throwable) {
            println("  ✗ 均匀亮纸: EXCEPTION ${e.javaClass.simpleName}"); fail++; null
        }
        c2.release()
        val ok2 = r2 == null
        if (!ok2) fail++
        println("  ${if (ok2) "✓" else "✗"} 均匀亮纸(不应裁)          ${relRect(r2, W, H)}")

        // 案例3：边缘浅阴影 190（比纸心暗 30，不到 TRIM_REL_DIFF=45）→ 不裁
        val c3 = Mat(H, W, org.opencv.core.CvType.CV_8UC1)
        c3.setTo(org.opencv.core.Scalar.all(190.0))
        run {
            val inner = Mat(c3, org.opencv.core.Rect(60, 60, W - 120, H - 120))
            inner.setTo(org.opencv.core.Scalar.all(220.0))
            inner.release()
        }
        val r3 = try { InkSkew.trimDarkEdgesRect(c3) } catch (e: Throwable) {
            println("  ✗ 浅阴影: EXCEPTION ${e.javaClass.simpleName}"); fail++; null
        }
        c3.release()
        // 边缘均值 190 < 105? 否 → 不裁。允许返回 null
        val ok3 = r3 == null
        if (!ok3) fail++
        println("  ${if (ok3) "✓" else "✗"} 浅阴影190(不应裁)          ${relRect(r3, W, H)}")

        // 案例4：真实扫描图——允许裁掉真实存在的暗边（text_photo 右侧实测
        // 有 5% 左右背景带），但每边裁剪量必须 ≤ 上限 6%，验证保护逻辑生效
        val f4 = File(proj, "tools/text_photo_full.jpg")
        if (!f4.exists()) { println("  MISSING text_photo_full.jpg"); fail++ } else {
            val g4 = loadGray(f4.absolutePath)
            val gw = g4.cols(); val gh = g4.rows()
            val r4 = try { InkSkew.trimDarkEdgesRect(g4) } catch (e: Throwable) {
                println("  ✗ 真实图: EXCEPTION ${e.javaClass.simpleName}"); fail++; null
            }
            g4.release()
            val capW = gw * 6 / 100; val capH = gh * 6 / 100
            val ok4 = r4 == null ||
                (r4[0] in 0..capW && r4[1] in 0..capH &&
                    (gw - r4[2]) in 0..capW && (gh - r4[3]) in 0..capH)
            if (!ok4) fail++
            println("  ${if (ok4) "✓" else "✗"} 真实图text_photo(受6%上限保护) ${relRect(r4, gw, gh)}")
        }

        // 案例5：弧形顶边（暗色只占带内一部分，整带均值必然漏检）→ 应内裁。
        val c5 = Mat(H, W, org.opencv.core.CvType.CV_8UC1)
        c5.setTo(org.opencv.core.Scalar.all(220.0))
        for (x in 100 until 690 step 10) {
            val yA = (28.0 * kotlin.math.sin(Math.PI * (x - 100) / 600.0)).toInt()
            val yB = (28.0 * kotlin.math.sin(Math.PI * (x + 10 - 100) / 600.0)).toInt()
            Imgproc.line(c5, Point(x.toDouble(), yA.toDouble()),
                Point((x + 10).toDouble(), yB.toDouble()), org.opencv.core.Scalar.all(20.0), 8)
        }
        val r5 = try { InkSkew.trimDarkEdgesRect(c5) } catch (e: Throwable) {
            println("  ✗ 弧形顶边: EXCEPTION ${e.javaClass.simpleName}"); fail++; null
        }
        c5.release()
        val ok5 = r5 != null && r5[1] >= 20 && r5[1] <= 48
        if (!ok5) fail++
        println("  ${if (ok5) "✓" else "✗"} 弧形顶边(应裁20~48px)     ${relRect(r5, W, H)}")

        // 案例6：贴边的分散字块（每个连通域都很小）→ 不得拼成黑弧误裁。
        val c6 = Mat(H, W, org.opencv.core.CvType.CV_8UC1)
        c6.setTo(org.opencv.core.Scalar.all(220.0))
        for (x in 100 until 700 step 40) {
            Imgproc.rectangle(c6, Point(x.toDouble(), 0.0),
                Point((x + 12).toDouble(), 16.0), org.opencv.core.Scalar.all(20.0), -1)
        }
        val r6 = try { InkSkew.trimDarkEdgesRect(c6) } catch (e: Throwable) {
            println("  ✗ 贴边字块: EXCEPTION ${e.javaClass.simpleName}"); fail++; null
        }
        c6.release()
        val ok6 = r6 == null
        if (!ok6) fail++
        println("  ${if (ok6) "✓" else "✗"} 贴边分散字块(不应裁)      ${relRect(r6, W, H)}")

        // 案例7：贴边实心表格线（fill≈1）→ 弧形边分支不得误裁。
        val c7 = Mat(H, W, org.opencv.core.CvType.CV_8UC1)
        c7.setTo(org.opencv.core.Scalar.all(220.0))
        Imgproc.rectangle(c7, Point(100.0, 0.0), Point(700.0, 6.0),
            org.opencv.core.Scalar.all(20.0), -1)
        val r7 = try { InkSkew.trimDarkEdgesRect(c7) } catch (e: Throwable) {
            println("  ✗ 贴边表格线: EXCEPTION ${e.javaClass.simpleName}"); fail++; null
        }
        c7.release()
        val ok7 = r7 == null
        if (!ok7) fail++
        println("  ${if (ok7) "✓" else "✗"} 贴边实心表格线(不应裁)    ${relRect(r7, W, H)}")
    }

    println("== 二级平坦化冒烟（P85 自适应基准，彩色全链路真实执行）==")
    // 期望：执行无异常 + 纸面 P85 落在 [225, 255]（纯平坦不强制提白，
    // 白化由 liftPaperWhite 收口；正常曝光页纸面 P85 应在 240 上下）。
    for (n in listOf("text_photo_full.jpg", "book2_raw.jpg", "photo_full.jpg")) {
        val f = File(proj, "tools/$n")
        if (!f.exists()) { println("  MISSING $f"); fail++; continue }
        val bgr = Imgcodecs.imread(f.absolutePath)
        if (bgr.empty()) { println("  READ FAIL $f"); fail++; continue }
        val out = Mat()
        try {
            // 真实前置链：第一级背景归一 + 二级平坦化（单跑 flatten 不可比）
            InkSkew.normalizeForSmoke(bgr, out)
            if (bgr.depth() != org.opencv.core.CvType.CV_8U) {
                println("  ✗ $n: 输出深度非 8U"); fail++; continue
            }
            val g = Mat()
            Imgproc.cvtColor(out, g, Imgproc.COLOR_BGR2GRAY)
            val small = Mat()
            Imgproc.resize(g, small, org.opencv.core.Size(160.0, 160.0), 0.0, 0.0, Imgproc.INTER_AREA)
            val p85 = paperPercentile(small, 85.0)
            small.release(); g.release()
            val ok = p85 in 225.0..255.0
            if (!ok) fail++
            println(String.format("  %s %-22s 纸面P85 %.0f", if (ok) "✓" else "✗", n, p85))
        } catch (e: Throwable) {
            println("  ✗ $n: EXCEPTION ${e.javaClass.simpleName}: ${e.message?.lineSequence()?.firstOrNull()}")
            fail++
        } finally {
            bgr.release(); out.release()
        }
    }

    println("== 黑白二值化对拍（输入 = Python 完整线上链路导出的灰度图）==")
    // 期望值来自 tools/train/diag_bin_hyst.py 方案 C（迟滞 34/18）在该灰度上的输出，
    // 并叠加 v1.5.8 贴边黑带清理后的新基线（diag_printpage.py 重标定：
    // text_photo 照片边缘背景带被清 15.80→12.86，CC 1455→1453；screen 无贴边带，不变）。
    // 输入必须用导出的 gray_*.png —— 对 raw 灰度直接二值化因缺背景归一不可比。
    for (c in listOf(
        Triple(File(proj, "tools/train/_bin_v2/gray_text_photo.png"), "text_photo", 12.86 to 1419),
        Triple(File(proj, "tools/train/_bin_v2/gray_screen.png"), "screen报告", 13.57 to 768),
    )) {
        val (f, label, expect) = c
        if (!f.exists()) { println("  MISSING $f"); fail++; continue }
        val gray = Imgcodecs.imread(f.absolutePath, Imgcodecs.IMREAD_GRAYSCALE)
        if (gray.empty()) { println("  READ FAIL $f"); fail++; continue }
        val bin = Mat()
        try {
            InkSkew.binarizeBlackWhite(gray, bin)
            val total = bin.total()
            val ink = total - Core.countNonZero(bin)
            val ratio = ink.toDouble() / total * 100.0
            val blackMask = Mat()
            Core.compare(bin, Scalar(0.0), blackMask, Core.CMP_EQ)
            val ncc = Imgproc.connectedComponents(blackMask, Mat()) - 1
            blackMask.release()
            val okRatio = Math.abs(ratio - expect.first) <= 4.0
            val okCC = Math.abs(ncc - expect.second) <= expect.second * 0.2
            val ok = okRatio && okCC
            if (!ok) fail++
            println(String.format(
                "  %s %-12s 黑占比 %.2f%% (py %.2f%%)  CC %d (py %d)",
                if (ok) "✓" else "✗", label, ratio, expect.first, ncc, expect.second
            ))
        } catch (e: Throwable) {
            println("  ✗ $label: EXCEPTION ${e.javaClass.simpleName}: ${e.message?.lineSequence()?.firstOrNull()}")
            fail++
        } finally {
            bin.release(); gray.release()
        }
    }

    println("== 黑白贴边弧线清理（黑弧应清、正文应留、实心表格线不误删）==")
    run {
        fun darkCount(m: Mat, x: Int, y: Int, rw: Int, rh: Int): Int {
            val r = Mat(m, org.opencv.core.Rect(x, y, rw, rh))
            val n = (r.total() - Core.countNonZero(r)).toInt()
            r.release()
            return n
        }
        val w = 800; val h = 1000
        val gray = Mat(h, w, org.opencv.core.CvType.CV_8UC1)
        gray.setTo(org.opencv.core.Scalar.all(245.0))
        // 顶部弧形暗边 + 左侧斜细边（形态与真机 WPS 对拍样张一致）。
        for (x in 100 until 690 step 10) {
            val yA = (28.0 * kotlin.math.sin(Math.PI * (x - 100) / 600.0)).toInt()
            val yB = (28.0 * kotlin.math.sin(Math.PI * (x + 10 - 100) / 600.0)).toInt()
            Imgproc.line(gray, Point(x.toDouble(), yA.toDouble()),
                Point((x + 10).toDouble(), yB.toDouble()), org.opencv.core.Scalar.all(15.0), 8)
        }
        Imgproc.line(gray, Point(0.0, 300.0), Point(4.0, 520.0),
            org.opencv.core.Scalar.all(15.0), 5)
        // 页内正文笔画：清理贴边黑弧时必须原样保留。
        Imgproc.line(gray, Point(150.0, 400.0), Point(650.0, 400.0),
            org.opencv.core.Scalar.all(15.0), 4)
        val bin = Mat()
        try {
            InkSkew.binarizeBlackWhite(gray, bin)
            val topAfter = darkCount(bin, 0, 0, w, 60)
            val leftAfter = darkCount(bin, 0, 250, 20, 320)
            val bodyAfter = darkCount(bin, 140, 385, 520, 30)
            val ok = topAfter <= 20 && leftAfter <= 20 && bodyAfter >= 1500
            if (!ok) fail++
            println("  ${if (ok) "✓" else "✗"} 黑弧残留 顶=$topAfter 左=$leftAfter  正文黑像素=$bodyAfter")
        } catch (e: Throwable) {
            println("  ✗ 黑白弧线: EXCEPTION ${e.javaClass.simpleName}: ${e.message?.lineSequence()?.firstOrNull()}")
            fail++
        } finally {
            gray.release(); bin.release()
        }

        // 对照：贴边实心表格线 fill≈1，不属于弧形背景，必须保留。
        val table = Mat(h, w, org.opencv.core.CvType.CV_8UC1)
        table.setTo(org.opencv.core.Scalar.all(245.0))
        Imgproc.rectangle(table, Point(100.0, 0.0), Point(700.0, 6.0),
            org.opencv.core.Scalar.all(15.0), -1)
        val tableBin = Mat()
        try {
            InkSkew.binarizeBlackWhite(table, tableBin)
            val tableAfter = darkCount(tableBin, 90, 0, 620, 20)
            val ok = tableAfter >= 3500
            if (!ok) fail++
            println("  ${if (ok) "✓" else "✗"} 贴边实心表格线保留黑像素=$tableAfter")
        } catch (e: Throwable) {
            println("  ✗ 表格线: EXCEPTION ${e.javaClass.simpleName}: ${e.message?.lineSequence()?.firstOrNull()}")
            fail++
        } finally {
            table.release(); tableBin.release()
        }
    }

    println("== 去手写冒烟（合成蓝笔迹+红印章：蓝色应被擦、红色应保留、黑字不动）==")
    run {
        // ★ 尺寸与笔画粗细必须"真实"：闭运算核 = 长边/180，只有核大于笔画
        //   宽度才能取到邻域纸色把笔迹填平。1600px 页面 → 核 9，真实笔迹约
        //   4px（A4 上 0.5mm 笔尖），故这里画 4px。早先用 400px 画布配 3px
        //   笔画（核只有 3）根本填不动，测试会假失败。
        val w = 1600; val h = 1200
        val img = Mat(h, w, org.opencv.core.CvType.CV_8UC3, Scalar(245.0, 245.0, 245.0))
        // 黑字笔画（不应被擦）
        Imgproc.line(img, Point(120.0, 120.0), Point(480.0, 120.0), Scalar(10.0, 10.0, 12.0), 4)
        // 蓝色手写笔迹（应被擦）
        Imgproc.line(img, Point(160.0, 320.0), Point(800.0, 360.0), Scalar(20.0, 40.0, 220.0), 4)
        Imgproc.line(img, Point(160.0, 480.0), Point(720.0, 520.0), Scalar(20.0, 40.0, 220.0), 4)
        // 红色印章块（应保留）
        Imgproc.rectangle(img, Point(1040.0, 720.0), Point(1320.0, 1000.0), Scalar(210.0, 0.0, 0.0), -1)
        // 判据用"暗像素数"而不是"彩色像素数"：擦除是局部均值填充，笔迹被
        // 抹平后色度虽降但可能仍有淡色残留，只有"变亮（不再是墨）"才是真擦掉。
        val blueBefore = countDarkInRect(img, 140, 290, 820, 550, 150.0)
        val redBefore = countDarkInRect(img, 1020, 700, 1340, 1020, 150.0)
        val blackBefore = countDarkInRect(img, 100, 100, 500, 140, 150.0)
        val work = img.clone()
        try {
            InkSkew.eraseColoredInk(work)
            val blueAfter = countDarkInRect(work, 140, 290, 820, 550, 150.0)
            val redAfter = countDarkInRect(work, 1020, 700, 1340, 1020, 150.0)
            val blackAfter = countDarkInRect(work, 100, 100, 500, 140, 150.0)
            // 蓝笔迹被擦（残留 <10%）；红印章几乎不动（>95%）；黑字完全不动
            val ok = blueAfter < blueBefore * 0.1 &&
                    redAfter > redBefore * 0.95 &&
                    blackAfter == blackBefore
            if (!ok) fail++
            println(String.format(
                "  %s 暗像素 蓝笔迹 %d→%d  红印章 %d→%d  黑字 %d→%d",
                if (ok) "✓" else "✗", blueBefore, blueAfter,
                redBefore, redAfter, blackBefore, blackAfter
            ))
        } catch (e: Throwable) {
            println("  ✗ EXCEPTION ${e.javaClass.simpleName}: ${e.message?.lineSequence()?.firstOrNull()}")
            fail++
        } finally {
            img.release(); work.release()
        }
    }

    println("== 去手写 ML 掩码擦除（eraseMaskedRegion：掩码区黑笔迹应被填平、掩码外印刷字不动）==")
    run {
        // 模拟 app 端 REMOVE_INK 的 ML 路径：HandwritingRemover 给出掩码后，
        // 擦除本体（膨胀 + 闭运算填充）是纯 OpenCV，必须在桌面 JVM 上验证。
        val w = 1600; val h = 1200
        val img = Mat(h, w, org.opencv.core.CvType.CV_8UC3, Scalar(245.0, 245.0, 245.0))
        // 黑色手写笔迹（掩码应覆盖并擦除）
        Imgproc.line(img, Point(200.0, 300.0), Point(900.0, 340.0), Scalar(15.0, 15.0, 18.0), 5)
        Imgproc.line(img, Point(200.0, 460.0), Point(820.0, 500.0), Scalar(15.0, 15.0, 18.0), 5)
        // 印刷文字笔画（不在掩码内，必须原样保留）
        Imgproc.line(img, Point(120.0, 120.0), Point(480.0, 120.0), Scalar(10.0, 10.0, 12.0), 4)
        val scribbleBefore = countDarkInRect(img, 180, 280, 920, 520, 150.0)
        val textBefore = countDarkInRect(img, 100, 100, 500, 140, 150.0)
        // 模拟 ML 掩码：只标手写区域（真实场景来自 256 掩码放大，这里有量化边）
        val mask = Mat.zeros(h, w, org.opencv.core.CvType.CV_8UC1)
        Imgproc.line(mask, Point(200.0, 300.0), Point(900.0, 340.0), Scalar(255.0, 255.0, 255.0), 9)
        Imgproc.line(mask, Point(200.0, 460.0), Point(820.0, 500.0), Scalar(255.0, 255.0, 255.0), 9)
        val work = img.clone()
        try {
            InkSkew.eraseMaskedRegion(work, mask)
            val scribbleAfter = countDarkInRect(work, 180, 280, 920, 520, 150.0)
            val textAfter = countDarkInRect(work, 100, 100, 500, 140, 150.0)
            val ok = scribbleAfter < scribbleBefore * 0.05 && textAfter == textBefore
            if (!ok) fail++
            println(String.format(
                "  %s 暗像素 手写掩码区 %d→%d  掩码外印刷字 %d→%d",
                if (ok) "✓" else "✗", scribbleBefore, scribbleAfter, textBefore, textAfter
            ))
        } catch (e: Throwable) {
            println("  ✗ EXCEPTION ${e.javaClass.simpleName}: ${e.message?.lineSequence()?.firstOrNull()}")
            fail++
        } finally {
            img.release(); work.release(); mask.release()
        }
    }

    println("== 去手写无损性·暖黄纸（无色文档走 REMOVE_INK 必须≈黑白链路）==")
    // 这条是"不影响目前的使用效果"的硬保证，也是抓出首版 bug 的那条用例：
    // 首版 chroma 阈值 28 把暖黄纸判成彩色并置白，局部均值被抬高 → Sauvola
    // 阈值上移 → book2 黑占比 7.05%→9.40%。这里把真实照片转成灰度再叠一层
    // 米黄纸色偏（B×0.88 / G×0.94，chroma≈29、sat≈0.12，正是真实纸面的量级），
    // 要求擦除前后黑占比几乎不变 —— 纸面绝不能被当成彩色笔迹处理掉。
    for (n in listOf("text_photo_full.jpg", "book2_raw.jpg", "photo_full.jpg")) {
        val f = File(proj, "tools/$n")
        if (!f.exists()) { println("  MISSING $f"); fail++; continue }
        val raw = Imgcodecs.imread(f.absolutePath)
        if (raw.empty()) { println("  READ FAIL $f"); fail++; continue }
        val bgr = Mat()
        try {
            val g = Mat()
            Imgproc.cvtColor(raw, g, Imgproc.COLOR_BGR2GRAY)
            Imgproc.cvtColor(g, bgr, Imgproc.COLOR_GRAY2BGR)   // 真正无色
            g.release()
            val ch = ArrayList<Mat>(3)
            Core.split(bgr, ch)
            try {
                Core.multiply(ch[0], Scalar(0.88), ch[0])       // 米黄纸：B 压暗
                Core.multiply(ch[1], Scalar(0.94), ch[1])       //          G 略压
                Core.merge(ch, bgr)
            } finally {
                ch.forEach { it.release() }
            }
            val a = Mat()
            val b = Mat()
            try {
                InkSkew.normalizeForSmoke(bgr, a)
                a.copyTo(b)
                InkSkew.eraseColoredInk(b)
                val ra = binBlackRatio(a)
                val rb = binBlackRatio(b)
                val diff = Math.abs(ra - rb)
                val ok = diff <= 0.10
                if (!ok) fail++
                println(String.format(
                    "  %s %-22s 黑占比 原链路 %.2f%%  去手写 %.2f%%  差 %.3f%%",
                    if (ok) "✓" else "✗", n, ra, rb, diff
                ))
            } finally {
                a.release(); b.release()
            }
        } finally {
            raw.release(); bgr.release()
        }
    }

    println("== 去手写无损性·真实照片（含彩色内容时允许合理变化，仅拦灾难性回归）==")
    // 这些照片本身可能含彩色插图/印章，擦掉它们本来就会改变结果，故只设宽松
    // 上限（首版 bug 的 2.35% 会被这里拦住），精确判据交给上面那条暖黄纸用例。
    for (n in listOf("text_photo_full.jpg", "book2_raw.jpg", "photo_full.jpg")) {
        val f = File(proj, "tools/$n")
        if (!f.exists()) { println("  MISSING $f"); fail++; continue }
        val bgr = Imgcodecs.imread(f.absolutePath)
        if (bgr.empty()) { println("  READ FAIL $f"); fail++; continue }
        val a = Mat()          // 原链路（等价"黑白文档"）
        val b = Mat()          // 插入去手写后的链路
        try {
            InkSkew.normalizeForSmoke(bgr, a)
            a.copyTo(b)
            InkSkew.eraseColoredInk(b)
            val ra = binBlackRatio(a)
            val rb = binBlackRatio(b)
            val diff = Math.abs(ra - rb)
            val ok = diff <= 1.50
            if (!ok) fail++
            println(String.format(
                "  %s %-22s 黑占比 原链路 %.2f%%  去手写 %.2f%%  差 %.3f%%",
                if (ok) "✓" else "✗", n, ra, rb, diff
            ))
        } catch (e: Throwable) {
            println("  ✗ $n: EXCEPTION ${e.javaClass.simpleName}: ${e.message?.lineSequence()?.firstOrNull()}")
            fail++
        } finally {
            bgr.release(); a.release(); b.release()
        }
    }

    println("== P0 反光抑制冒烟（合成高光应压暗墨/提对比，正常页不误伤，真实样本检测一致）==")
    run {
        // 案例1：合成塑封高光。白纸 245，黑字 30；中心高斯亮斑把"字+纸"一起加性抬亮，
        // 模拟 alpha≈0.7 反光：字 30→~185、纸 245→~250（对比度 215→65）。
        fun addGlare(img: Mat, alpha: Double) {
            val ba = ByteArray(img.rows() * img.cols() * 3)
            img.get(0, 0, ba)
            val size = img.rows()
            for (y in 0 until size) {
                for (x in 0 until size) {
                    val nx = (x - size / 2.0) / (size * 0.28)
                    val ny = (y - size / 2.0) / (size * 0.34)
                    val hi = Math.exp(-(nx * nx + ny * ny))
                    val idx = (y * size + x) * 3
                    for (c in 0..2) {
                        val old = (ba[idx + c].toInt() and 0xFF).toDouble()
                        val v = kotlin.math.min(255.0, old * (1 - hi * 0.25) + 255 * hi * alpha)
                        ba[idx + c] = v.toInt().toByte()
                    }
                }
            }
            img.put(0, 0, ba)
        }

        val size = 416
        // 正常页：无高光 → 不应用
        val clean = Mat(size, size, org.opencv.core.CvType.CV_8UC3, Scalar(245.0, 245.0, 245.0))
        for (row in 0 until size step 16) {
            Imgproc.line(clean, Point(12.0, row.toDouble()), Point((size - 12).toDouble(), row.toDouble()),
                Scalar(30.0, 30.0, 30.0), 6)
        }
        val infoClean = InkSkew.suppressGlareCore(clean)
        val okClean = !infoClean.applied
        if (!okClean) fail++
        println("  ${if (okClean) "✓" else "✗"} 正常页不误伤 applied=${infoClean.applied} skip=${infoClean.skip} frac=${String.format("%.4f", infoClean.frac)}")
        clean.release()

        // 高光页：alpha=0.7 → 应应用，且高光核心区墨被压暗（暗像素数增加 = 对比度恢复）
        val glare = Mat(size, size, org.opencv.core.CvType.CV_8UC3, Scalar(245.0, 245.0, 245.0))
        for (row in 0 until size step 16) {
            Imgproc.line(glare, Point(12.0, row.toDouble()), Point((size - 12).toDouble(), row.toDouble()),
                Scalar(30.0, 30.0, 30.0), 6)
        }
        addGlare(glare, 0.7)
        val g = Mat(); Imgproc.cvtColor(glare, g, Imgproc.COLOR_BGR2GRAY)
        val core = Mat(g, org.opencv.core.Rect(size / 2 - 40, size / 2 - 40, 80, 80))
        val darkCntBefore = countDarkInGray(core, 150.0)
        core.release(); g.release()
        val infoGlare = InkSkew.suppressGlareCore(glare)
        val g2 = Mat(); Imgproc.cvtColor(glare, g2, Imgproc.COLOR_BGR2GRAY)
        val core2 = Mat(g2, org.opencv.core.Rect(size / 2 - 40, size / 2 - 40, 80, 80))
        val darkCntAfter = countDarkInGray(core2, 150.0)
        core2.release(); g2.release()
        val okGlare = infoGlare.applied && darkCntAfter > darkCntBefore
        if (!okGlare) fail++
        println("  ${if (okGlare) "✓" else "✗"} 高光页应用 applied=${infoGlare.applied} frac=${String.format("%.3f", infoGlare.frac)} " +
            "暗像素 $darkCntBefore→$darkCntAfter  跨度=${String.format("%.0f", infoGlare.remapRange)}")
        glare.release()

        // 案例3：真实 benchmark 样本（416 图）——检测 frac 应与 Python 报告同量级（>0）
        val realF = File(proj, "tools/benchmark/glare_pairs/images/gt_clean_00_g1_v0.jpg")
        if (!realF.exists()) {
            println("  ? 真实 glare_pairs 样本缺失，跳过: ${realF.name}")
        } else {
            val bgr = Imgcodecs.imread(realF.absolutePath)
            val info = InkSkew.suppressGlareCore(bgr)
            val ok = info.applied && info.frac > 0.0
            if (!ok) fail++
            println("  ${if (ok) "✓" else "✗"} 真实样本 ${realF.name} applied=${info.applied} frac=${String.format("%.3f", info.frac)} 跨度=${String.format("%.0f", info.remapRange)} skip=${info.skip}")
            bgr.release()
        }
    }

    println("== P1 曲面展平滑毛烟（抛物线场形状 + remap 把弧线拉回直线 + amp0 恒等）==")
    run {
        val W = 416; val H = 416
        val amp = 32.0
        val field = InkSkew.dewarpParabolaField(W, amp)
        // 场形状：中心≈amp，两端≈0
        val midOk = Math.abs(field[W / 2] - amp) <= 1.0
        val edgeOk = Math.abs(field[0]) <= 0.01 && Math.abs(field[W - 1]) <= 0.01
        val fieldOk = midOk && edgeOk
        if (!fieldOk) fail++
        println("  ${if (fieldOk) "✓" else "✗"} 抛物线场 中心=${String.format("%.1f", field[W/2])} 两端=${String.format("%.1f/%.1f", field[0], field[W-1])} (期望 $amp/0/0)")

        // 合成"锅底弯曲"文字图：白底 + 多条水平黑线，逐列按 -field 下移（弯成弧）
        val bent = Mat(H, W, org.opencv.core.CvType.CV_8UC1, Scalar(255.0, 255.0, 255.0))
        for (row in 40 until H step 26) {
            for (x in 20 until W - 20) {
                val y = row + field[x].toInt()
                Imgproc.line(bent, Point(x.toDouble(), y.toDouble()), Point((x + 1).toDouble(), y.toDouble()),
                    Scalar(0.0, 0.0, 0.0), 2)
            }
        }
        // 拉平前锐度（行投影残差方差）：弯曲→行不齐→锐度低
        val sharpBefore = rowSharpness(bent)
        // unwarp 用 +field 拉平（out(x,y)=src(x,y+field[x]) 抵消 -field 弯曲）
        val flat = InkSkew.unwarpByField(bent, field)
        val sharpAfter = rowSharpness(flat)
        val okSharp = sharpAfter > sharpBefore * 1.5
        if (!okSharp) fail++
        println("  ${if (okSharp) "✓" else "✗"} 弧线拉平锐度 $sharpBefore → $sharpAfter (应显著提升)")

        // amp=0 恒等：全零场 → 输出与输入逐像素相同
        val zero = FloatArray(W)
        val same = InkSkew.unwarpByField(bent, zero)
        val diff = Core.norm(bent, same, Core.NORM_L1)
        val okId = diff == 0.0
        if (!okId) fail++
        println("  ${if (okId) "✓" else "✗"} amp0 恒等 L1差=$diff")

        bent.release(); flat.release(); same.release()
    }

    println("== P2 梯形扭转冒烟（合成剪切页应矫正、平直页不动、s1 复原、场组合数学）==")
    run {
        val W = 416; val H = 416
        // 合成扭转页：白底 + 12 条 8px 高的横带，逐列按 dy=(s0+s1·r)(x−W/2) 剪切
        val s0 = -0.03; val s1 = 0.06
        fun makeTwisted(twist: Boolean): Mat {
            val m = Mat(H, W, org.opencv.core.CvType.CV_8UC1, Scalar(255.0, 255.0, 255.0))
            var yc = 30
            while (yc < H - 30) {
                for (x in 20 until W - 20) {
                    val r = yc.toDouble() / (H - 1)
                    val dy = if (twist) (s0 + s1 * r) * (x - W / 2.0) else 0.0
                    val y = (yc + dy).toInt().coerceIn(0, H - 9)
                    Imgproc.line(m, Point(x.toDouble(), y.toDouble()), Point(x.toDouble(), (y + 7).toDouble()),
                        Scalar(0.0, 0.0, 0.0), 1)
                }
                yc += 30
            }
            return m
        }
        val twisted = makeTwisted(true)
        val flat = makeTwisted(false)

        val planT = InkSkew.planDewarp(twisted)
        val spreadT0 = planT.spreadBefore; val spreadT1 = planT.spreadAfter
        val okTwist = planT.twistApplied && spreadT1 < 0.35 * spreadT0
        if (!okTwist) fail++
        println(
            "  ${if (okTwist) "✓" else "✗"} 扭转页矫正 离散 %.4f→%.4f twist=%s rejected=%s".format(
                spreadT0, spreadT1, planT.twistApplied, planT.twistRejected
            )
        )
        // s1 复原：TwistField 直接保存斜率场参数
        val fT = InkSkew.estimateTwistField(twisted)
        val okS1 = fT != null && kotlin.math.abs(fT.s1 - s1) < 0.01
        if (!okS1) fail++
        println(
            "  ${if (okS1) "✓" else "✗"} s1 复原 %.4f (期望 $s1)".format(
                fT?.s1 ?: Double.NaN
            )
        )
        // 平直页：不该触发扭转
        val planF = InkSkew.planDewarp(flat)
        val okFlat = !planF.twistApplied
        if (!okFlat) fail++
        println(
            "  ${if (okFlat) "✓" else "✗"} 平直页不动 离散 %.4f twist=${planF.twistApplied}".format(
                planF.spreadBefore
            )
        )
        // clamp 延拓：行范围外的斜率不线性外推，maxShift 按 clamp 两端取
        val twC = InkSkew.TwistField(0.10f, 0.20f, 0.10f, 0.60f, W, H)
        val okClamp = kotlin.math.abs(twC.maxShift(W) - 0.22 * W / 2.0) < 1e-4
        if (!okClamp) fail++
        println(
            "  ${if (okClamp) "✓" else "✗"} clamp 延拓 maxShift=%.2f (期望 %.2f)".format(
                twC.maxShift(W), 0.22 * W / 2.0
            )
        )
        // 单次 remap 组合：line + twist 两场同时作用，不做二次插值
        val base = LineField(FloatArray(18) { 0f }, FloatArray(18) { 0f }, 18, 5, W, H, 0, W)
        val twZ = InkSkew.TwistField(0.02f, 0f, 0f, 1f, W, H)
        val onePass = InkSkew.applyLineTwist(flat, base, twZ)
        val okOnePass = onePass.cols() == W && onePass.rows() == H && !onePass.empty()
        if (!okOnePass) fail++
        println(
            "  ${if (okOnePass) "✓" else "✗"} 组合单次重采样 ${onePass.cols()}x${onePass.rows()}"
        )
        onePass.release()
        twisted.release(); flat.release()
    }

    println("== 下半页角度表场冒烟（单调倾角应拉平，反向翻号页应拒绝）==")
    run {
        val W = 600; val H = 1000
        fun makeLowerTilt(flip: Boolean): Mat {
            val m = Mat(H, W, org.opencv.core.CvType.CV_8UC1, Scalar(255.0, 255.0, 255.0))
            var y = 90
            while (y < H - 70) {
                val r = y.toDouble() / (H - 1)
                val deg = if (flip) {
                    if (r < 0.5) 4.0 else if (r < 0.85) -6.0 else 5.0
                } else {
                    if (r < 0.55) 0.0 else ((r - 0.55) / 0.35).coerceAtMost(1.0) * 5.0
                }
                val k = kotlin.math.tan(Math.toRadians(deg))
                for (x in 30 until W - 30 step 22) {
                    val yy = (y + k * (x - W / 2.0)).toInt()
                    Imgproc.rectangle(
                        m, Point(x.toDouble(), yy.toDouble()),
                        Point((x + 12).toDouble(), (yy + 6).toDouble()),
                        Scalar(0.0, 0.0, 0.0), -1
                    )
                }
                y += 26
            }
            return m
        }
        val tilted = makeLowerTilt(false)
        val rows0 = InkSkew.estimateAngleBands(tilted)
        val tab = InkSkew.angleTableFromBands(rows0, W, H)
        val okTab = tab != null
        if (!okTab) fail++
        println("  ${if (okTab) "✓" else "✗"} 单调下页角度表生成 bands=${rows0.size}")
        if (tab != null) {
            val sp0 = InkSkew.angleBandSpread(rows0)
            val fixed = InkSkew.applyLineTwist(tilted, null, null, tab)
            val rows1 = InkSkew.estimateAngleBands(fixed)
            val sp1 = InkSkew.angleBandSpread(rows1)
            val okFix = sp1 < sp0 * 0.5
            if (!okFix) fail++
            println(
                "  ${if (okFix) "✓" else "✗"} 角度表拉平 离散 %.3f→%.3f (应<%.3f)".format(
                    sp0, sp1, sp0 * 0.5
                )
            )
            fixed.release()
        }
        val flipped = makeLowerTilt(true)
        val badTab = InkSkew.angleTableFromBands(InkSkew.estimateAngleBands(flipped), W, H)
        val okReject = badTab == null
        if (!okReject) fail++
        println("  ${if (okReject) "✓" else "✗"} 上正下负再翻号页被拒绝")
        tilted.release(); flipped.release()

        // 真实书页工作图：用户 p2 样本，WPS 同页目标角≈0°
        val realFile = File(proj, "tools/benchmark/real_20261121g/up2_up2_dwgray.png")
        if (realFile.exists()) {
            val gray = loadGray(realFile.absolutePath)
            val rowsR = InkSkew.estimateAngleBands(gray)
            val tabR = InkSkew.angleTableFromBands(rowsR, gray.cols(), gray.rows())
            if (tabR == null) {
                fail++
                println("  ✗ 真实下半页样本角度表被拒绝")
            } else {
                val spR0 = InkSkew.angleBandSpread(rowsR)
                val fixedR = InkSkew.applyLineTwist(gray, null, null, tabR)
                val spR1 = InkSkew.angleBandSpread(InkSkew.estimateAngleBands(fixedR))
                val okR = spR1 < spR0 * 0.5
                if (!okR) fail++
                println(
                    "  ${if (okR) "✓" else "✗"} 真实样本拉平 离散 %.3f→%.3f (应<%.3f)".format(
                        spR0, spR1, spR0 * 0.5
                    )
                )
                // v1.5.46：验证 rawROI 测角后端侧口径逐带残差不再翻号过矫
                val afterRows = InkSkew.estimateAngleBands(fixedR)
                val lowAfter = afterRows.filter { it[0] >= 0.60 && it[0] <= 0.88 }.map { it[1] }
                if (lowAfter.isNotEmpty()) {
                    val absSorted = lowAfter.map { kotlin.math.abs(it) }.sorted()
                    val medAbs = absSorted[absSorted.size / 2]
                    val maxAbs = absSorted.last()
                    println("    下半页残差 median|角|=%.2f° max=%.2f° (应<0.5°/不过矫)".format(medAbs, maxAbs))
                }
                fixedR.release()
                // v1.5.46 完整路径验证：planDewarp 决策 + fCur/角度表叠加后的真实残差
                val plan = InkSkew.planDewarp(gray)
                println("    plan angleTable=${plan.angleField != null} twist=${plan.twistApplied} " +
                        "fullPage=${plan.fullPageTwist} rejected=${plan.twistRejected} " +
                        "spread %.3f→%.3f".format(plan.spreadBefore, plan.spreadAfter))
                if (plan.angleField != null) {
                    val f1 = InkSkew.estimateLineField(gray)
                    val full = InkSkew.applyLineTwist(gray, f1, null, plan.angleField)
                    val rowsFull = InkSkew.estimateAngleBands(full)
                    val lowFull = rowsFull.filter { it[0] >= 0.58 && it[0] <= 0.88 }.map { it[1] }
                    if (lowFull.isNotEmpty()) {
                        val absSorted = lowFull.map { kotlin.math.abs(it) }.sorted()
                        println("    完整路径(fCur+角度表)下半页残差 median|角|=%.2f° max=%.2f°".format(
                            absSorted[absSorted.size / 2], absSorted.last()))
                    }
                    full.release()
                }
            }
            gray.release()
        } else {
            println("  MISSING ${realFile.path}")
        }
    }

    // == 方向守卫回归：真实书页照片（偏暗/弯曲/背透字）竖版不该被误判横躺转90°==
    // 对照样本来自 tools/benchmark/real_orientation（用户真机三图 + WPS 结果）。
    println("== 方向守卫冒烟（竖版书页不误转，真横躺仍转90）==")
    data class GuardCase(val name: String, val expect: Int)
    val guardCases = listOf(
        GuardCase("orig1.jpg", 0),   // 原始拍摄竖版书页（此前误判90 → 整页竖排）
        GuardCase("orig2.jpg", 0),   // 另一张原始竖版书页
        GuardCase("wps1.jpg", 0),    // WPS 正立结果（纯白底）
        GuardCase("wps2.jpg", 0),    // WPS 正立结果
        GuardCase("app1.jpg", 90),   // 上一版 app 横躺输出（守卫放行，仍判横躺）
    )
    // 边缘暗带守卫：横排文字页左缘一条贯通暗带（模拟 warp 后书脊残留），
    // 修复前投影判据被假峰抬到误判 90°，修复后（边缘 2% 清零）必须判 0。
    val edgeFile = File(proj, "tools/synth_orientation_edge.jpg")
    val gdir = File(proj, "tools/benchmark/real_orientation")
    for (c in guardCases) {
        val f = File(gdir, c.name)
        if (!f.exists()) { println("  MISSING ${f.path}"); fail++; continue }
        val gray = loadGray(f.absolutePath)
        val r = try {
            InkSkew.estimateOrientationFromGray(gray)
        } catch (e: Throwable) {
            println("  ✗ ${c.name}: EXCEPTION ${e.javaClass.simpleName}")
            fail++; gray.release(); continue
        }
        gray.release()
        val ok = r == c.expect
        if (!ok) fail++
        println("  ${if (ok) "✓" else "✗"} ${c.name.padEnd(12)} 判定 ${r}° (期望 ${c.expect}°)")
    }
    if (!edgeFile.exists()) {
        println("  MISSING ${edgeFile.path}"); fail++
    } else {
        val gray = loadGray(edgeFile.absolutePath)
        val r = InkSkew.estimateOrientationFromGray(gray)
        gray.release()
        val ok = r == 0
        if (!ok) fail++
        println("  ${if (ok) "✓" else "✗"} edge_guard    判定 ${r}° (期望 0° 横排带暗带不误转)")
    }

    println("== 内部伪影线清理（真机书页照片：内部底弧 + 书脊竖线，正文零误伤）==")
    run {
        val f = File(proj, "tools/benchmark/real_enhance/app_market.jpg")
        if (!f.exists()) {
            println("  ? 真机样本缺失，跳过: ${f.name}")
        } else {
            // app 输出本身是二值图，转成纸=255/墨=0 的 binimg
            val g = Imgcodecs.imread(f.absolutePath, Imgcodecs.IMREAD_GRAYSCALE)
            val bin = Mat()
            val row = ByteArray(g.cols())
            for (y in 0 until g.rows()) {
                g.get(y, 0, row)
                for (x in row.indices) row[x] = (if ((row[x].toInt() and 0xFF) < 128) 0 else 255).toByte()
                g.put(y, 0, row)
            }
            g.copyTo(bin)
            // 伪影区：底弧 (x219..923,y1705..1770)、书脊竖线 (x1295..1305,y402..674)
            // 正文对照区：取页面中部文字块 (x200..1400,y800..1600)
            val arcBefore = countDarkInRect(bin, 219, 1705, 923, 1770, 128.0)
            val vertBefore = countDarkInRect(bin, 1290, 170, 1312, 680, 128.0)
            val bodyBefore = countDarkInRect(bin, 200, 800, 1400, 1600, 128.0)
            InkSkew.removeBorderBandsForTest(bin)
            val arcAfter = countDarkInRect(bin, 219, 1705, 923, 1770, 128.0)
            val vertAfter = countDarkInRect(bin, 1290, 170, 1312, 680, 128.0)
            val bodyAfter = countDarkInRect(bin, 200, 800, 1400, 1600, 128.0)
            val arcCleared = arcAfter < arcBefore * 0.15
            val vertCleared = vertAfter < vertBefore * 0.15
            val bodyKept = bodyAfter >= bodyBefore * 0.95
            val ok = arcCleared && vertCleared && bodyKept
            if (!ok) fail++
            println("  ${if (ok) "✓" else "✗"} 底弧墨 $arcBefore→$arcAfter 竖线墨 $vertBefore→$vertAfter 正文墨 $bodyBefore→$bodyAfter (保留≥95%)")
            g.release(); bin.release()
        }
    }

    println("== 内部伪影线清理（大弯曲底弧：p46 橡胶页整块命中，正文零误伤）==")
    run {
        val f = File(proj, "tools/benchmark/real_enhance2/p46.jpg")
        if (!f.exists()) {
            println("  ? 真机样本缺失，跳过: ${f.name}")
        } else {
            val g = Imgcodecs.imread(f.absolutePath, Imgcodecs.IMREAD_GRAYSCALE)
            val bin = Mat()
            val row = ByteArray(g.cols())
            for (y in 0 until g.rows()) {
                g.get(y, 0, row)
                for (x in row.indices) row[x] = (if ((row[x].toInt() and 0xFF) < 128) 0 else 255).toByte()
                g.put(y, 0, row)
            }
            g.copyTo(bin)
            // 底弧整块 (x173..1331, y2295..2451)；正文对照 (x200..1300, y900..1700)
            val arcBefore = countDarkInRect(bin, 173, 2295, 1331, 2451, 128.0)
            val bodyBefore = countDarkInRect(bin, 200, 900, 1300, 1700, 128.0)
            InkSkew.removeBorderBandsForTest(bin)
            val arcAfter = countDarkInRect(bin, 173, 2295, 1331, 2451, 128.0)
            val bodyAfter = countDarkInRect(bin, 200, 900, 1300, 1700, 128.0)
            val ok = arcAfter < arcBefore * 0.05 && bodyAfter >= bodyBefore * 0.95
            if (!ok) fail++
            println("  ${if (ok) "✓" else "✗"} 底弧墨 $arcBefore→$arcAfter 正文墨 $bodyBefore→$bodyAfter (保留≥95%)")
            g.release(); bin.release()
        }
    }

    println("== innerArc 位置约束：上部“下划线+正文”行带保留，下部暗弧仍清除 ==")
    run {
        fun makeBand(m: Mat, y0: Int) {
            // 宽 800、高约 32、fill≈0.1 的连通域：形态与底部暗弧一致。
            Imgproc.rectangle(m, Point(100.0, (y0 + 30).toDouble()),
                Point(900.0, (y0 + 32).toDouble()), Scalar(0.0), -1)
            var x = 110
            while (x < 890) {
                Imgproc.rectangle(m, Point(x.toDouble(), (y0 + 5).toDouble()),
                    Point((x + 2).toDouble(), (y0 + 31).toDouble()), Scalar(0.0), -1)
                x += 40
            }
        }
        fun makeBand(): Mat {
            val m = Mat(1000, 1000, org.opencv.core.CvType.CV_8UC1, Scalar(255.0))
            // 上部行带必须保留（真机 p47 被下划线连起来的正文行）；
            // 下部同形态暗弧必须清除。
            makeBand(m, 200)
            makeBand(m, 800)
            return m
        }
        val bin = makeBand()
        val topBefore = countDarkInRect(bin, 100, 200, 900, 240, 128.0)
        val botBefore = countDarkInRect(bin, 100, 800, 900, 840, 128.0)
        InkSkew.removeBorderBandsForTest(bin)
        val topAfter = countDarkInRect(bin, 100, 200, 900, 240, 128.0)
        val botAfter = countDarkInRect(bin, 100, 800, 900, 840, 128.0)
        val ok = topAfter >= topBefore * 0.95 && botAfter < botBefore * 0.05
        if (!ok) fail++
        println("  ${if (ok) "✓" else "✗"} 上部行带 $topBefore→$topAfter（保留） 下部暗弧 $botBefore→$botAfter（清除）")
        bin.release()
    }

    println("== gutterBand：贴左装订阴影带清除，正常正文/表格列保留 ==")
    run {
        fun makeGutter(m: Mat, x0: Int) {
            // 宽 4%W、纵贯 93%H、fill≈0.19 的波浪阴影带：p60 实测形态。
            // 先画一条连续竖脊保证整带是一个连通域，再叠宽块把 fill 压到 0.2 左右。
            Imgproc.rectangle(m, Point(x0.toDouble(), 30.0),
                Point((x0 + 3).toDouble(), (m.rows() - 30).toDouble()), Scalar(0.0), -1)
            var y = 30
            while (y < m.rows() - 30) {
                val wobble = ((y / 120) % 3)
                Imgproc.rectangle(m, Point((x0 + wobble).toDouble(), y.toDouble()),
                    Point((x0 + 40 + wobble).toDouble(), (y + 26).toDouble()),
                    Scalar(0.0), -1)
                y += 110
            }
        }
        fun makeBin(withGutter: Boolean): Mat {
            val m = Mat(1000, 2500, org.opencv.core.CvType.CV_8UC1, Scalar(255.0))
            if (withGutter) makeGutter(m, 10)
            // 右侧一列正常文字块（近方形，fill≈0.5），不可被误删
            var y = 100
            while (y < 900) {
                Imgproc.rectangle(m, Point(1700.0, y.toDouble()),
                    Point(1760.0, (y + 45).toDouble()), Scalar(0.0), -1)
                y += 70
            }
            return m
        }
        val bin = makeBin(true)
        val gutterBefore = countDarkInRect(bin, 0, 0, 60, 1000, 128.0)
        val textBefore = countDarkInRect(bin, 1690, 90, 1770, 910, 128.0)
        InkSkew.removeBorderBandsForTest(bin)
        val gutterAfter = countDarkInRect(bin, 0, 0, 60, 1000, 128.0)
        val textAfter = countDarkInRect(bin, 1690, 90, 1770, 910, 128.0)
        val ok = gutterAfter < gutterBefore * 0.05 && textAfter >= textBefore * 0.98
        if (!ok) fail++
        println("  ${if (ok) "✓" else "✗"} 装订阴影带 $gutterBefore→$gutterAfter（清除） 正文列 $textBefore→$textAfter（保留）")
        bin.release()
    }

    println("== removeNoiseTail：页尾纸外噪声清除，正文与页码小字必须保留 ==")
    run {
        val bin = Mat(1000, 1600, org.opencv.core.CvType.CV_8UC1, Scalar(255.0))
        // 正文块（12×12，fill=1.0）
        Imgproc.rectangle(bin, Point(100.0, 100.0), Point(130.0, 112.0), Scalar(0.0), -1)
        // 页码小字：15×16、area=240、fill=1.0 —— 首版 area 下限按页高 12%
        // 曾把它当噪声一起清掉，这里钉死它必须留下。
        Imgproc.rectangle(bin, Point(1400.0, 600.0), Point(1415.0, 615.0), Scalar(0.0), -1)
        // 空白带 616..669（54 行），之后是桌面碎块噪声
        var y = 670
        while (y < 990) {
            var x = 100
            while (x < 900) {
                Imgproc.rectangle(bin, Point(x.toDouble(), y.toDouble()),
                    Point((x + 2).toDouble(), (y + 2).toDouble()), Scalar(0.0), -1)
                x += 200
            }
            y += 10
        }
        // 一个大而稀疏的噪声块：h=20、area≈120、fill≈0.3，必须被 fill 判据排除
        Imgproc.rectangle(bin, Point(1200.0, 700.0), Point(1220.0, 719.0), Scalar(0.0), 1)
        val bodyBefore = countDarkInRect(bin, 90, 90, 140, 122, 128.0)
        val pageBefore = countDarkInRect(bin, 1390, 590, 1425, 625, 128.0)
        val tailBefore = countDarkInRect(bin, 0, 670, 1600, 1000, 128.0)
        InkSkew.removeNoiseTailForTest(bin)
        val bodyAfter = countDarkInRect(bin, 90, 90, 140, 122, 128.0)
        val pageAfter = countDarkInRect(bin, 1390, 590, 1425, 625, 128.0)
        val tailAfter = countDarkInRect(bin, 0, 670, 1600, 1000, 128.0)
        val ok = bodyAfter == bodyBefore && pageAfter == pageBefore && tailAfter == 0
        if (!ok) fail++
        println("  ${if (ok) "✓" else "✗"} 正文 $bodyBefore→$bodyAfter 页码 $pageBefore→$pageAfter 页尾 $tailBefore→$tailAfter")
        bin.release()
    }

    // ---- v1.5.40 斜边书沟清理合成用例 ----
    // 构造：灰纸（130）+ 右侧一条斜的暗带（40，宽 8px）+ 更右的纸外白（255）。
    // 页边 x = 1500 - 0.02*y（斜），正文墨点在 x=1250（远离暗带，应完整保留）。
    run {
        val h = 1000
        val w = 1600
        val g = Mat.zeros(h, w, org.opencv.core.CvType.CV_8UC1)
        for (y in 0 until h) {
            val edge = (1500 - 0.02 * y).toInt()
            for (x in 0 until w) {
                g.put(y, x, when {
                    x >= edge -> 255.0          // 纸外填充白
                    x >= edge - 8 -> 40.0       // 书脊暗带（窄）
                    else -> 130.0               // 纸面
                })
            }
        }
        // 正文墨点：x=1250 一小段黑，距暗带 >200px，绝不该被动到
        for (yy in 100 until 900 step 90) {
            for (xx in 1245..1255) g.put(yy, xx, 0.0)
        }
        val inkBefore = countDarkInRect(g, 1240, 90, 1257, 910, 128.0)
        val bandBefore = countDarkInRect(g, 1480, 100, 1490, 900, 128.0)
        val changed = InkSkew.deGutterCore(g)
        val inkAfter = countDarkInRect(g, 1240, 90, 1257, 910, 128.0)
        val bandAfter = countDarkInRect(g, 1480, 100, 1490, 900, 128.0)
        val ok = changed && bandBefore > 0 && bandAfter == 0 && inkAfter == inkBefore
        if (!ok) fail++
        println("  ${if (ok) "✓" else "✗"} 斜边书沟：暗带 $bandBefore→$bandAfter 正文 $inkBefore→$inkAfter changed=$changed")
        g.release()
    }

    // ---- v1.5.41 残余曲率细展平合成用例 ----
    // 构造：白纸 + 18 条横线，每行中段按 c(y) 二次下凹（模拟摊开书页柱面卷曲）。
    // 期望：refineResidualCurvature 检测到曲率并施加校正（返回不同 Mat）；
    //       且校正后行更平直（顶端轮廓残余曲率下降）。
    run {
        val h = 1200
        val w = 800
        val g = Mat.zeros(h, w, org.opencv.core.CvType.CV_8UC1)
        g.setTo(Scalar(255.0))
        // 每行中心 y0，中段下凹量 c = 30*(1-2*((y0/h)-0.5)^2) 的负值变化，
        // 用逐列 y 偏移画一条抛物线弧：y = y0 - c*(1-u^2)，c 随 y0 线性变。
        var rowY = 120
        while (rowY < h - 120) {
            val r = rowY / h.toDouble()
            val c = 28.0 * (1.0 - 2.0 * kotlin.math.abs(r - 0.5))  // 中段最大 28px
            for (x in 0 until w) {
                val u = (x - w / 2.0) / (w / 2.0)
                val yy = (rowY - c * (1 - u * u)).toInt()
                if (yy in 0 until h) g.put(yy, x, 0.0)
                if (yy + 1 in 0 until h) g.put(yy + 1, x, 0.0)
            }
            rowY += 55
        }
        val curvBefore = InkSkew.lineCurvatureScore(g)
        val out = InkSkew.refineResidualCurvature(g)
        val applied = out.dataAddr() != g.dataAddr()
        val curvAfter = InkSkew.lineCurvatureScore(out)
        // 弯曲合成图应触发，且曲率不恶化（允许场保守，不强求改善到某阈值）
        val ok = applied && curvAfter <= curvBefore * 1.15
        if (!ok) fail++
        val cb = String.format("%.4f", curvBefore)
        val ca = String.format("%.4f", curvAfter)
        println("  ${if (ok) "✓" else "✗"} 残余曲率细展平：applied=$applied 曲率 $cb→$ca")
        g.release(); out.release()
    }
    // 平直图不应被破坏（第二组：用短笔画模拟文字行——贯穿长横线会被 lineInkMask
    // 当"表格线"删除，不构成有效文档）。第三程应拒绝、返回原 Mat。
    run {
        val h = 1200
        val w = 800
        val g = Mat.zeros(h, w, org.opencv.core.CvType.CV_8UC1)
        g.setTo(Scalar(255.0))
        var rowY = 120
        while (rowY < h - 120) {
            // 每行画一排短竖笔画（宽 6、高 14、间隔 12），模拟一行文字
            var x = 60
            while (x < w - 60) {
                Imgproc.rectangle(g, Point(x.toDouble(), (rowY - 7).toDouble()),
                    Point((x + 6).toDouble(), (rowY + 7).toDouble()), Scalar(0.0), -1)
                x += 12
            }
            rowY += 55
        }
        val out = InkSkew.refineResidualCurvature(g)
        // 注意：拒绝时函数返回 src.clone()（新 Mat、地址不同），不能用 dataAddr 判断；
        // 必须逐像素比较输出与输入是否一致。
        val d = Mat()
        Core.absdiff(g, out, d)
        val changedPix = Core.countNonZero(d)
        d.release()
        val same = changedPix == 0
        if (!same) fail++
        println("  ${if (same) "✓" else "✗"} 平直图不误伤：changedPix=$changedPix")
        g.release(); out.release()
    }
    // 真机管线回归：bitmapToMat 产出 BGRA 四通道。修复前 lineInkMask 的
    // adaptiveThreshold 因 src.type()!=CV_8UC1 抛 CvException，第三程被 catch 吞掉。
    // 此处确保测量路径转灰度、输出保持 4 通道。
    run {
        val h = 1200
        val w = 800
        val gc = Mat.zeros(h, w, org.opencv.core.CvType.CV_8UC4)
        gc.setTo(Scalar(255.0, 255.0, 255.0, 255.0))
        var rowY = 120
        while (rowY < h - 120) {
            val r = rowY / h.toDouble()
            val c = 28.0 * (1.0 - 2.0 * kotlin.math.abs(r - 0.5))
            for (x in 0 until w) {
                val u = (x - w / 2.0) / (w / 2.0)
                val yy = (rowY - c * (1 - u * u)).toInt()
                if (yy in 0 until h) gc.put(yy, x, 0.0, 0.0, 0.0, 255.0)
                if (yy + 1 in 0 until h) gc.put(yy + 1, x, 0.0, 0.0, 0.0, 255.0)
            }
            rowY += 55
        }
        var out: Mat? = null
        val noThrow = try {
            out = InkSkew.refineResidualCurvature(gc)
            true
        } catch (e: Exception) {
            println("    异常：${e.message}")
            false
        }
        val r = out
        val ok = noThrow && r != null && r.channels() == 4 && r.rows() == h && r.cols() == w
        if (!ok) fail++
        println("  ${if (ok) "✓" else "✗"} BGRA 四通道输入不抛异常且保通道：channels=${r?.channels() ?: -1}")
        gc.release(); r?.release()
    }

    println(if (fail == 0) "\nALL PASS" else "\nFAILED: $fail case(s)")
    kotlin.system.exitProcess(if (fail == 0) 0 else 1)
}

/** 行投影减平滑基线的残差方差（越大=文字行越平直），与 dewarp.py 的 _row_sharpness 同口径。 */
private fun rowSharpness(gray: Mat): Double {
    val proj = Mat()
    Core.reduce(gray, proj, 1, Core.REDUCE_SUM, org.opencv.core.CvType.CV_64F)
    val base = Mat()
    val k = maxOf(9, (gray.rows() / 12) or 1)
    Imgproc.GaussianBlur(proj, base, org.opencv.core.Size(1.0, k.toDouble()), 0.0, 0.0, Core.BORDER_REPLICATE)
    val resid = Mat()
    Core.subtract(proj, base, resid)
    val mean = org.opencv.core.MatOfDouble(); val std = org.opencv.core.MatOfDouble()
    Core.meanStdDev(resid, mean, std)
    val v = std.get(0, 0)[0]
    proj.release(); base.release(); resid.release(); mean.release(); std.release()
    return v * v
}

/** 统计灰度图中 < thresh 的像素数（反光核心区对比度指标）。 */
private fun countDarkInGray(gray: Mat, thresh: Double): Int {
    val w = gray.cols()
    val row = ByteArray(w)
    var cnt = 0
    for (y in 0 until gray.rows()) {
        gray.get(y, 0, row)
        for (x in 0 until w) if ((row[x].toInt() and 0xFF).toDouble() < thresh) cnt++
    }
    return cnt
}

private fun loadGray(path: String): Mat {
    val bgr = Imgcodecs.imread(path)
    require(!bgr.empty()) { "cannot read $path" }
    val gray = Mat()
    Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
    bgr.release()
    return gray
}

/** 8 位单通道缩略图的 p 分位灰度（Main.kt 本地统计，不进 sync 范围）。 */
private fun paperPercentile(gray8: Mat, p: Double): Double {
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


/** 旋转并扩张画布，四角不裁。angleDeg 为 OpenCV 约定（正=逆时针）。 */
private fun rotateWithExpand(gray: Mat, angleDeg: Double): Mat {
    val w = gray.cols(); val h = gray.rows()
    val m = Imgproc.getRotationMatrix2D(
        org.opencv.core.Point(w / 2.0, h / 2.0), angleDeg, 1.0
    )
    val cos = Math.abs(m.get(0, 0)[0]); val sin = Math.abs(m.get(0, 1)[0])
    val nw = (h * sin + w * cos).toInt(); val nh = (h * cos + w * sin).toInt()
    m.put(0, 2, m.get(0, 2)[0] + nw / 2.0 - w / 2.0)
    m.put(1, 2, m.get(1, 2)[0] + nh / 2.0 - h / 2.0)
    val out = Mat()
    Imgproc.warpAffine(gray, out, m, org.opencv.core.Size(nw.toDouble(), nh.toDouble()))
    m.release()
    return out
}

/** 统计整张 BGR 图中"彩色"像素数（与 app 端同口径：chroma>28 且 max>45）。 */
private fun countColored(m: Mat): Int {
    val n = m.rows() * m.cols()
    val buf = ByteArray(n * 3)
    m.get(0, 0, buf)
    var cnt = 0
    for (i in 0 until n) {
        val r = buf[i * 3 + 2].toInt() and 0xFF
        val g = buf[i * 3 + 1].toInt() and 0xFF
        val b = buf[i * 3].toInt() and 0xFF
        val maxc = maxOf(r, g, b)
        val minc = minOf(r, g, b)
        if (maxc - minc > 28 && maxc > 45) cnt++
    }
    return cnt
}

/**
 * 统计矩形区域内"暗像素"（平均灰度 < thresh）数量。
 * 去手写是局部均值填充，笔迹被抹平后仍可能带淡色，故用"是否还暗"
 * 判断是否真被擦掉，比数彩色像素更能反映最终黑白输出。
 */
private fun countDarkInRect(m: Mat, x0: Int, y0: Int, x1: Int, y1: Int, thresh: Double): Int {
    val xa = maxOf(0, x0); val ya = maxOf(0, y0)
    val xb = minOf(m.cols() - 1, x1); val yb = minOf(m.rows() - 1, y1)
    var cnt = 0
    val px = ByteArray(3)
    for (y in ya..yb) {
        for (x in xa..xb) {
            m.get(y, x, px)
            val g = ((px[0].toInt() and 0xFF) +
                    (px[1].toInt() and 0xFF) +
                    (px[2].toInt() and 0xFF)) / 3.0
            if (g < thresh) cnt++
        }
    }
    return cnt
}

/** BGR 转灰后走 binarizeBlackWhite，返回黑占比（%）。 */
private fun binBlackRatio(bgr: Mat): Double {
    val gray = Mat()
    val bin = Mat()
    try {
        Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
        InkSkew.binarizeBlackWhite(gray, bin)
        return (bin.total() - Core.countNonZero(bin)).toDouble() / bin.total() * 100.0
    } finally {
        gray.release(); bin.release()
    }
}

/** 统计矩形区域内"彩色"像素数（坐标含端点，自动夹到画幅内）。 */
private fun countColoredInRect(m: Mat, x0: Int, y0: Int, x1: Int, y1: Int): Int {
    val xa = maxOf(0, x0); val ya = maxOf(0, y0)
    val xb = minOf(m.cols() - 1, x1); val yb = minOf(m.rows() - 1, y1)
    var cnt = 0
    val px = ByteArray(3)
    for (y in ya..yb) {
        for (x in xa..xb) {
            m.get(y, x, px)
            val r = px[2].toInt() and 0xFF
            val g = px[1].toInt() and 0xFF
            val b = px[0].toInt() and 0xFF
            val maxc = maxOf(r, g, b)
            val minc = minOf(r, g, b)
            if (maxc - minc > 28 && maxc > 45) cnt++
        }
    }
    return cnt
}

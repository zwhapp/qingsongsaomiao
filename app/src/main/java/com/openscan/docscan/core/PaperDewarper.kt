package com.openscan.docscan.core

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.opencv.android.Utils
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer

/**
 * 弯页曲面展平：U2Netp 纸面分割 → 四边弧线 Coons patch 插值 → remap 拉平。
 *
 * 为什么需要它：透视校正只能直化四角外框，救不了"书页竖直方向弯成锅底"
 * 这种非线性物理形变；更糟的是传统四角检测在强弧边书页上会把右缘判成一条
 * 内斜直线，直接把最右侧 200+px 正文切掉（真机三组弯页实测）。这里改用
 * 逐像素纸面显著性分割拿到**真实**纸缘弧线，再用 Coons 曲面插值把四条边界
 * 曲线围成的区域均匀映射到矩形 —— 内部弯曲也一起展平。
 * 离线三组对标 WPS：350/539/508 vs 352/536/507。
 *
 * 模型：u2netp（U^2-Net 官方轻量版），Apache-2.0，可随合规版分发。
 *   · 输入 [1,320,320,3] float32 NHWC，ImageNet 均值方差归一化
 *   · 输出 [1,320,320,1] float32，min-max 归一化后按 0.5 二值化
 *   · 4.36MB（ONNX→TFLite fp32，与 ONNX 逐像素 IoU 1.000）
 *   · 复用 app 已内置的 TFLite 运行时，**不新增任何 so**
 *
 * ★ 必须门控：平页上 U2Netp 会欠分割，强行 Coons 会把正常页拉坏
 *   （离线 pair11 CER 0.355→0.708）。判据在 [DewarpGeometry.plan]。
 *
 * 线程安全：单实例单 Interpreter，[dewarpIfBent] 加锁串行。
 */
class PaperDewarper(private val appContext: Context) {

    private var interpreter: Interpreter? = null

    /** 上次失败原因。null 表示本轮成功或尚未运行。 */
    var lastError: String? = null
        private set

    /** assets 缺模型（打包失误）时为 true。 */
    var modelMissing: Boolean = false
        private set

    /** 上次门控结论，供自检/日志用。 */
    var lastPlan: DewarpGeometry.Plan? = null
        private set

    private fun obtainInterpreter(): Interpreter? {
        interpreter?.let { return it }
        return runCatching {
            Interpreter(loadModel(), Interpreter.Options().setNumThreads(4)).also {
                // 只 new 不 allocate 的话，某些机型要等第一次 invoke 才暴露
                // 算子不支持，故障点会漂到业务线程里，很难定位。
                it.allocateTensors()
                interpreter = it
            }
        }.onFailure { e ->
            if (e is java.io.FileNotFoundException) modelMissing = true
            lastError = e.message ?: e.javaClass.simpleName
            Log.w(TAG, "纸面分割模型加载失败，弯页展平不可用", e)
        }.getOrNull()
    }

    private fun loadModel(): MappedByteBuffer {
        // openFd 要求 assets 条目未压缩，build.gradle.kts 已配 noCompress += "tflite"
        return runCatching {
            appContext.assets.openFd(MODEL_ASSET).use { fd ->
                fd.createInputStream().use { input ->
                    val tmp = File(appContext.cacheDir, MODEL_ASSET)
                    FileOutputStream(tmp).use { output -> input.copyTo(output) }
                    tmp.inputStream().channel.map(
                        java.nio.channels.FileChannel.MapMode.READ_ONLY, 0, tmp.length()
                    )
                }
            }
        }.getOrElse { e ->
            Log.w(TAG, "assets.openFd 失败，回退到流式解压", e)
            val tmp = File(appContext.cacheDir, MODEL_ASSET)
            appContext.assets.open(MODEL_ASSET).use { input ->
                FileOutputStream(tmp).use { output -> input.copyTo(output) }
            }
            java.io.RandomAccessFile(tmp, "r").use { raf ->
                raf.channel.map(
                    java.nio.channels.FileChannel.MapMode.READ_ONLY, 0, raf.length()
                )
            }
        }
    }

    /**
     * 若判定为弯页则返回展平后的位图；平页 / 模型不可用 / 任一环节失败返回 null。
     *
     * 返回位图由调用方回收。调用方拿到非 null 时应**跳过**原四边形透视校正 ——
     * 展平已把纸面拉成正矩形，再套一遍错误的内斜 quad 只会重新切掉正文。
     *
     * @param maxEdge 输出长边上限（与 warpToRect 同语义）
     */
    @Synchronized
    fun dewarpIfBent(src: Bitmap, maxEdge: Int): Bitmap? {
        val eng = obtainInterpreter() ?: return null
        lastError = null
        lastPlan = null

        val mask = runCatching { segmentPaper(src, eng) }.getOrElse { e ->
            lastError = e.message
            Log.w(TAG, "纸面分割失败", e)
            return null
        } ?: return null

        val srcMat = Mat()
        try {
            val plan = DewarpGeometry.plan(mask, maxEdge)
            if (plan == null) {
                Log.i(TAG, "非弯页或形不成可用四边形，跳过展平（回退常规几何）")
                return null
            }
            lastPlan = plan
            Log.i(TAG, "弯页展平：" + plan.describe)

            Utils.bitmapToMat(src, srcMat)
            val outMat = DewarpGeometry.remap(srcMat, mask, plan)
            try {
                val out = Bitmap.createBitmap(outMat.cols(), outMat.rows(), Bitmap.Config.ARGB_8888)
                Utils.matToBitmap(outMat, out)
                return out
            } finally {
                outMat.release()
            }
        } catch (e: Throwable) {
            lastError = e.message ?: e.javaClass.simpleName
            Log.w(TAG, "Coons 展平失败，回退原路径", e)
            return null
        } finally {
            srcMat.release()
            mask.release()
        }
    }

    /** 跑 U2Netp，返回原图尺寸的二值纸面 mask（CV_8UC1，255=纸面）。 */
    private fun segmentPaper(src: Bitmap, eng: Interpreter): Mat {
        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        val small = Bitmap.createScaledBitmap(src, INPUT_SIZE, INPUT_SIZE, true)
        try {
            small.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        } finally {
            if (small !== src) small.recycle()
        }

        // NHWC float32，ImageNet 归一化（与 rembg / 离线脚本一致）
        val input = ByteBuffer.allocateDirect(4 * INPUT_SIZE * INPUT_SIZE * 3)
            .order(ByteOrder.nativeOrder())
        for (p in pixels) {
            input.putFloat(((p shr 16 and 0xFF) / 255.0f - 0.485f) / 0.229f)
            input.putFloat(((p shr 8 and 0xFF) / 255.0f - 0.456f) / 0.224f)
            input.putFloat(((p and 0xFF) / 255.0f - 0.406f) / 0.225f)
        }
        input.rewind()

        // 输出必须是四维 Java 结构 float[1][320][320][1]，否则 run() 抛形状不匹配
        val out = Array(1) { Array(INPUT_SIZE) { Array(INPUT_SIZE) { FloatArray(1) } } }
        eng.run(input, out)

        var lo = Float.MAX_VALUE
        var hi = -Float.MAX_VALUE
        for (y in 0 until INPUT_SIZE) {
            val row = out[0][y]
            for (x in 0 until INPUT_SIZE) {
                val v = row[x][0]
                if (v < lo) lo = v
                if (v > hi) hi = v
            }
        }
        val span = if (hi - lo > 1e-8f) hi - lo else 1f

        val small32 = Mat(INPUT_SIZE, INPUT_SIZE, CvType.CV_32F)
        val flat = FloatArray(INPUT_SIZE * INPUT_SIZE)
        for (y in 0 until INPUT_SIZE) {
            val row = out[0][y]
            val base = y * INPUT_SIZE
            for (x in 0 until INPUT_SIZE) flat[base + x] = (row[x][0] - lo) / span
        }
        small32.put(0, 0, flat)

        val prob = Mat()
        Imgproc.resize(
            small32, prob,
            Size(src.width.toDouble(), src.height.toDouble()),
            0.0, 0.0, Imgproc.INTER_LINEAR
        )
        small32.release()

        // threshold 不改位深：CV_32F 进 → CV_32F 出，必须显式转 8 位
        val mask = Mat()
        Imgproc.threshold(prob, mask, 0.5, 255.0, Imgproc.THRESH_BINARY)
        prob.release()
        if (mask.type() != CvType.CV_8UC1) {
            val m8 = Mat()
            mask.convertTo(m8, CvType.CV_8U)
            mask.release()
            return m8
        }
        return mask
    }

    fun release() {
        interpreter?.close()
        interpreter = null
    }

    companion object {
        private const val TAG = "PaperDewarper"
        const val MODEL_ASSET = "u2netp_paper.tflite"
        private const val INPUT_SIZE = 320
    }
}

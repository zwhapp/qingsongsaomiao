package com.openscan.docscan

import android.app.Activity
import android.graphics.Bitmap
import android.os.Bundle
import android.util.Log
import com.openscan.docscan.core.OpenCvLoader
import com.openscan.docscan.core.ScanEnhancer
import com.openscan.docscan.core.ScanPipeline
import kotlinx.coroutines.runBlocking
import java.io.File
import java.io.FileOutputStream

/**
 * 仅存在于 debug 源集的批处理入口，用来在模拟器/真机上跑**真实管线**回归。
 *
 *   adb shell am start -n com.openscan.docscan.debug/com.openscan.docscan.DebugScanActivity \
 *       --es assets p36.jpg,p46.jpg --es action quad
 *
 * 参数：
 *   --es asset  单个图片名（assets/scanin/ 下的文件名）
 *   --es assets 逗号分隔的多个文件名 —— 一次启动处理完，避免反复 am start
 *               把模拟器拖到 offline
 *   --es path   设备上的绝对路径（与 asset 二选一）
 *   --es action quad  只跑四边形检测；quad+both 检测后再跑整条管线
 *   --es mode   BW（默认）/ GRAY / ORIG
 *   --es dewarp 0 关闭曲面展平
 *   --es target 目标长边（默认 4000）
 *
 * 输出目录 = [getFilesDir]/scanout（**应用内部目录**）。踩过的坑：
 * /sdcard/Android/data/<pkg> 下的文件对 adb shell（uid 2000）和 `run-as` 都是
 * Permission denied，取不回来；内部目录可以用 `adb exec-out run-as <pkg> cat`
 * 直接读出。
 *
 * release 包不含本类（src/debug 不参与 release 构建）。
 */
class DebugScanActivity : Activity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val single = intent.getStringExtra("asset")
        val multi = intent.getStringExtra("assets")
        val path = intent.getStringExtra("path")
        val names: List<String> = when {
            !multi.isNullOrBlank() -> multi.split(',').map { it.trim() }.filter { it.isNotEmpty() }
            !single.isNullOrBlank() -> listOf(single)
            !path.isNullOrBlank() -> emptyList()
            else -> emptyList()
        }
        if (names.isEmpty() && path.isNullOrBlank()) {
            Log.e(TAG, "缺少 --es asset / --es assets / --es path")
            finish()
            return
        }
        val modeName = intent.getStringExtra("mode") ?: "BW"
        val dewarp = intent.getStringExtra("dewarp") != "0"
        val target = intent.getIntExtra("target", 4000)
        val action = intent.getStringExtra("action") ?: "full"
        val dump = intent.getStringExtra("dump") == "1"
        // ★ 内部目录：外部 /sdcard/Android/data 下的文件 adb 取不回来
        val outDir = File(filesDir, "scanout").apply { mkdirs() }

        Thread {
            try {
                val ok = runBlocking { OpenCvLoader.ensureLoaded() }
                // debug 包一律打开检测器逐阶段日志（tag=SeedDiag）
                com.openscan.docscan.core.TextSeedDetector.verbose = true
                val traceSink = StringBuilder()
                com.openscan.docscan.core.TextSeedDetector.trace = { traceSink.appendLine(it) }
                Log.i(TAG, "opencv=$ok action=$action mode=$modeName dewarp=$dewarp target=$target dump=$dump")
                val pipeline = ScanPipeline(applicationContext)
                if (dump) pipeline.debugDumpDir = outDir
                pipeline.debugDisableThirdPass = intent.getStringExtra("rc") == "0"
                val mode = when (modeName) {
                    "ORIG" -> ScanEnhancer.Mode.ORIGINAL
                    "GRAY" -> ScanEnhancer.Mode.GRAYSCALE
                    else -> ScanEnhancer.Mode.BLACK_WHITE
                }
                val targets: List<Pair<String, Bitmap>> = if (names.isEmpty()) {
                    listOf(File(path!!).name to runBlocking { pipeline.loadBitmap(File(path)) })
                } else {
                    names.map { n ->
                        val bmp = android.graphics.BitmapFactory.decodeStream(assets.open("scanin/$n"))
                            ?: throw IllegalStateException("asset 解码失败：$n")
                        n to bmp
                    }
                }
                for ((name, src) in targets) {
                    val t0 = System.currentTimeMillis()
                    val stem = name.substringBeforeLast('.')
                    if (dump) pipeline.debugDumpStem = stem
                    val diag = StringBuilder()
                    try {
                        if (action == "quad" || action == "both") {
                            traceSink.clear()
                            val out = runBlocking { pipeline.detectQuad(src) }
                            val q = out.quad
                            val line = "QUAD detail=${out.detail} quad=" + (q?.let {
                                "[%.1f,%.1f][%.1f,%.1f][%.1f,%.1f][%.1f,%.1f]".format(
                                    it.tl.x, it.tl.y, it.tr.x, it.tr.y, it.br.x, it.br.y, it.bl.x, it.bl.y
                                )
                            } ?: "null") + " src=${src.width}x${src.height}"
                            Log.i(TAG, "$name $line")
                            diag.appendLine(line)
                            runCatching { diag.appendLine("SEED " + traceSink.toString().trim()) }
                        }
                        if (action != "quad") {
                            val result = runBlocking {
                                pipeline.process(
                                    src,
                                    ScanPipeline.Options(
                                        quad = null,
                                        enhance = mode,
                                        targetLongEdge = target,
                                        dewarp = dewarp
                                    )
                                ) { _, _ -> }
                            }
                            val outFile = File(outDir, stem + "_out.png")
                            FileOutputStream(outFile).use {
                                result.bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)
                            }
                            val ms = System.currentTimeMillis() - t0
                            val okLine = "OK ${result.bitmap.width}x${result.bitmap.height} ${ms}ms " +
                                "quad=${result.appliedQuad != null} " +
                                "warn=${result.warnings.joinToString("|")}"
                            Log.i(TAG, "$name $okLine")
                            diag.appendLine(okLine)
                        }
                    } catch (t: Throwable) {
                        Log.e(TAG, "$name FAIL", t)
                        diag.appendLine("FAIL ${t::class.java.simpleName}: ${t.message}")
                        runCatching { File(outDir, "error_$stem.txt").writeText(t.stackTraceToString()) }
                    }
                    File(outDir, "${stem}_detect.txt").writeText(diag.toString())
                }
                File(outDir, "_DONE").writeText("ok")
            } catch (t: Throwable) {
                Log.e(TAG, "FAIL global", t)
                runCatching {
                    File(outDir, "error_global.txt").writeText(t.stackTraceToString())
                    File(outDir, "_DONE").writeText("fail")
                }
            } finally {
                runOnUiThread { finish() }
            }
        }.start()
    }

    private companion object {
        const val TAG = "DebugScan"
    }
}

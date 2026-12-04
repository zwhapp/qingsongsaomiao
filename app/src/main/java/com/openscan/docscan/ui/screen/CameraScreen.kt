package com.openscan.docscan.ui.screen

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.os.SystemClock
import android.util.Size
import androidx.activity.compose.BackHandler
import androidx.camera.core.Camera
import androidx.camera.core.CameraControl
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.FlashOff
import androidx.compose.material.icons.filled.FlashOn
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.openscan.docscan.core.CaptureAdvisor
import com.openscan.docscan.data.DocumentStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.Executor
import java.util.concurrent.Executors

/**
 * 拍照界面（连拍模式）。
 *
 * ★ v1.5.20 连拍统一识别：拍一张只是把原图存进 [ScanSession] 待处理队列，
 * **不做任何识别/矫正/增强**——不再每拍一张就跳裁剪页卡几秒。用户拍完
 * 所有页后点「完成拍摄」，在页面管理页一次性批量处理。
 *
 * 取景框与成像范围严格一致：preview 用 FIT_CENTER 显示传感器完整画面
 * （letterbox 上下留黑边），取景框按同一 4:3 区域绘制。旧实现用
 * FILL_CENTER 把预览画面放大裁切，用户看到的框比实际成像范围小，
 * 拍到的内容永远比框里多一圈。
 */
@Composable
fun CameraScreen(
    onBack: () -> Unit,
    onFinish: () -> Unit,
    onOpenPages: () -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var imageCapture by remember { mutableStateOf<ImageCapture?>(null) }
    var torchOn by remember { mutableStateOf(false) }
    var isSaving by remember { mutableStateOf(false) }
    var errorText by remember { mutableStateOf<String?>(null) }
    var showBackConfirm by remember { mutableStateOf(false) }

    // 拍摄引导：实时提示「管线事后修不回来」的拍摄问题（反光/过暗/过曝/太远）
    var hint by remember { mutableStateOf<CaptureAdvisor.Hint?>(null) }
    var cameraControl by remember { mutableStateOf<CameraControl?>(null) }
    var cameraProvider by remember { mutableStateOf<ProcessCameraProvider?>(null) }

    val store = remember { DocumentStore(context) }
    val executor = remember { ContextCompat.getMainExecutor(context) }
    // 分析线程：单线程串行，避免多帧并发抢 CPU 影响快门的成像质量
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }

    // 待处理队列变化时自动重组，角标实时更新
    val pendingCount = ScanSession.pendingCount
    val processedCount = ScanSession.pageCount

    // 有未保存内容时，退出相机必须先确认，防止误触返回丢失已拍内容
    val hasUnsaved = pendingCount > 0 || processedCount > 0
    fun requestBack() {
        if (hasUnsaved) showBackConfirm = true else onBack()
    }
    BackHandler(enabled = true) { requestBack() }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
    ) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                val previewView = PreviewView(ctx).apply {
                    // FIT_CENTER：完整显示传感器 4:3 画面（上下 letterbox），
                    // 保证取景框内 = 实际成像范围。FILL_CENTER 会放大裁切，
                    // 所见远小于所得。
                    scaleType = PreviewView.ScaleType.FIT_CENTER
                    implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                }
                bindCamera(
                    context = ctx,
                    lifecycleOwner = lifecycleOwner,
                    previewView = previewView,
                    executor = executor,
                    analysisExecutor = analysisExecutor,
                    onCaptureReady = { imageCapture = it },
                    onBound = { provider, camera ->
                        cameraProvider = provider
                        cameraControl = camera.cameraControl
                    },
                    onHint = { hint = it }
                )
                previewView
            }
        )

        // 取景辅助框：与实际预览区同一 4:3 矩形（预览 FIT_CENTER 后
        // 宽占满、高 = 宽×4/3，上下留黑）
        Box(
            modifier = Modifier.fillMaxSize(),
            contentAlignment = Alignment.Center
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(4f / 3f)
                    .padding(horizontal = 24.dp)
                    .border(
                        width = if (hint != null) 2.dp else 1.dp,
                        color = if (hint != null) {
                            GuideAmber.copy(alpha = 0.95f)
                        } else {
                            Color.White.copy(alpha = 0.5f)
                        },
                        shape = RoundedCornerShape(12.dp)
                    )
            )
        }

        // 顶部栏
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 8.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            IconButton(onClick = { requestBack() }) {
                Icon(
                    imageVector = Icons.AutoMirrored.Filled.ArrowBack,
                    contentDescription = "返回",
                    tint = Color.White
                )
            }
            Spacer(Modifier.weight(1f))

            // 角标：已拍（待处理）+ 已处理页数，点击直接进入页面管理
            if (pendingCount > 0 || processedCount > 0) {
                Surface(
                    color = Color.Black.copy(alpha = 0.55f),
                    shape = RoundedCornerShape(50),
                    modifier = Modifier.clickable(onClick = onOpenPages)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = if (pendingCount > 0) {
                                "已拍 $pendingCount 页待处理"
                            } else {
                                "已处理 $processedCount 页"
                            },
                            style = MaterialTheme.typography.labelLarge,
                            color = Color.White
                        )
                        Spacer(Modifier.width(6.dp))
                        Icon(
                            imageVector = Icons.Filled.Check,
                            contentDescription = "查看已扫描页面",
                            tint = Color.White,
                            modifier = Modifier.size(16.dp)
                        )
                    }
                }
                Spacer(Modifier.width(6.dp))
            }

            IconButton(onClick = { torchOn = !torchOn }) {
                Icon(
                    imageVector = if (torchOn) Icons.Filled.FlashOn else Icons.Filled.FlashOff,
                    contentDescription = "闪光灯",
                    tint = if (torchOn) Color(0xFFFFD166) else Color.White
                )
            }
        }

        // 底部控制区
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(bottom = 26.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            // 实时拍摄引导：只在真出问题时出现，避免刷屏干扰取景
            hint?.let { h ->
                Surface(
                    color = GuideAmber,
                    shape = RoundedCornerShape(50),
                    modifier = Modifier.padding(horizontal = 20.dp)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = Icons.Filled.Warning,
                            contentDescription = null,
                            tint = Color.Black,
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(Modifier.width(6.dp))
                        Text(
                            text = hintText(h),
                            style = MaterialTheme.typography.labelLarge,
                            color = Color.Black,
                            textAlign = TextAlign.Center
                        )
                    }
                }
                Spacer(Modifier.height(14.dp))
            }

            errorText?.let { msg ->
                Surface(
                    color = MaterialTheme.colorScheme.errorContainer,
                    shape = RoundedCornerShape(10.dp),
                    modifier = Modifier.padding(horizontal = 34.dp, vertical = 6.dp)
                ) {
                    Text(
                        text = msg,
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onErrorContainer,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)
                    )
                }
                Spacer(Modifier.height(12.dp))
            }

            Text(
                text = if (pendingCount > 0) {
                    "已拍 $pendingCount 页，拍完后点「完成」统一识别"
                } else {
                    "纸张完整入框、尽量平整；垫深色背景可减少背面透字"
                },
                style = MaterialTheme.typography.bodyMedium,
                color = Color.White.copy(alpha = 0.85f),
                textAlign = TextAlign.Center,
                modifier = Modifier.padding(horizontal = 40.dp)
            )

            Spacer(Modifier.height(18.dp))

            ShutterButton(
                enabled = imageCapture != null && !isSaving,
                loading = isSaving,
                onClick = {
                    val capture = imageCapture ?: return@ShutterButton
                    isSaving = true
                    errorText = null
                    takePhoto(
                        context = context,
                        capture = capture,
                        executor = executor,
                        store = store,
                        onSuccess = {
                            // 只入队，不跳转、不识别——连拍继续
                            isSaving = false
                        },
                        onError = { e ->
                            isSaving = false
                            errorText = "拍摄失败：${e.message ?: "未知错误"}"
                        }
                    )
                }
            )

            // 「完成拍摄」：拍满收工，去页面管理页统一识别
            if (pendingCount > 0) {
                Spacer(Modifier.height(14.dp))
                Button(
                    onClick = onFinish,
                    enabled = !isSaving,
                    shape = RoundedCornerShape(12.dp)
                ) {
                    Icon(Icons.Filled.Check, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("完成拍摄（$pendingCount 页）")
                }
            }
        }
    }

    // 手电筒联动：真正控制 CameraControl
    LaunchedEffect(torchOn, cameraControl) {
        runCatching { cameraControl?.enableTorch(torchOn) }
    }

    DisposableEffect(Unit) {
        onDispose {
            // 退出取景必须解绑：bindToLifecycle 绑的是 Activity 生命周期，
            // 不解绑会在离开界面后继续开着相机和分析线程掉电。
            runCatching { cameraProvider?.unbindAll() }
            analysisExecutor.shutdown()
        }
    }

    // 退出确认：有已拍未处理 / 已处理的页面时，防止误触返回丢失
    if (showBackConfirm) {
        AlertDialog(
            onDismissRequest = { showBackConfirm = false },
            title = { Text("退出拍摄") },
            text = {
                Text(
                    buildString {
                        append("当前有 ")
                        append(pendingCount)
                        append(" 页待处理")
                        if (processedCount > 0) {
                            append("、")
                            append(processedCount)
                            append(" 页已处理")
                        }
                        append("。退出后这些内容不会保存，确定要丢弃吗？")
                    }
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    showBackConfirm = false
                    ScanSession.clear()
                    onBack()
                }) {
                    Text("丢弃并退出", color = MaterialTheme.colorScheme.error)
                }
            },
            dismissButton = {
                TextButton(onClick = { showBackConfirm = false }) { Text("继续拍摄") }
            }
        )
    }
}

@Composable
private fun ShutterButton(
    enabled: Boolean,
    loading: Boolean,
    onClick: () -> Unit
) {
    Box(
        modifier = Modifier
            .size(76.dp)
            .background(
                color = if (enabled) Color.White else Color.White.copy(alpha = 0.4f),
                shape = CircleShape
            )
            .border(4.dp, Color.White.copy(alpha = 0.5f), CircleShape),
        contentAlignment = Alignment.Center
    ) {
        if (loading) {
            CircularProgressIndicator(
                modifier = Modifier.size(28.dp),
                color = MaterialTheme.colorScheme.primary,
                strokeWidth = 3.dp
            )
        } else {
            IconButton(onClick = onClick, enabled = enabled) {
                Box(
                    modifier = Modifier
                        .size(60.dp)
                        .background(
                            color = if (enabled) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                Color.Gray
                            },
                            shape = CircleShape
                        )
                )
            }
        }
    }
}

// ---------------- CameraX 绑定与拍摄 ----------------

@SuppressLint("UnsafeOptInUsageError")
@Suppress("DEPRECATION")
private fun bindCamera(
    context: Context,
    lifecycleOwner: androidx.lifecycle.LifecycleOwner,
    previewView: PreviewView,
    executor: Executor,
    analysisExecutor: Executor,
    onCaptureReady: (ImageCapture) -> Unit,
    onBound: (ProcessCameraProvider, Camera) -> Unit,
    onHint: (CaptureAdvisor.Hint?) -> Unit
) {
    val future = ProcessCameraProvider.getInstance(context)
    future.addListener({
        val provider = future.get()

        val preview = Preview.Builder()
            // 锁死 4:3，与取景框 aspectRatio 一致，保证所见即所得
            .setTargetAspectRatio(androidx.camera.core.AspectRatio.RATIO_4_3)
            .build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }

        val capture = ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
            .setFlashMode(ImageCapture.FLASH_MODE_AUTO)
            .setJpegQuality(95)
            .build()

        // 引导分析流：只要最新帧，640×480 够算亮度/高光/纸面占比
        val analysis = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setTargetResolution(Size(640, 480))
            .build()

        // 分析线程私有状态：单线程串行访问，无需同步
        var lastMs = 0L
        var candidate: CaptureAdvisor.Hint? = null
        var streak = 0

        analysis.setAnalyzer(analysisExecutor) { proxy ->
            try {
                val now = SystemClock.elapsedRealtime()
                if (now - lastMs >= ANALYZE_INTERVAL_MS) {
                    lastMs = now
                    val plane = proxy.planes[0]
                    val buf = plane.buffer
                    val data = ByteArray(buf.remaining())
                    buf.get(data)
                    val snap = CaptureAdvisor.analyze(
                        data, proxy.width, proxy.height, plane.rowStride
                    )
                    // 去抖：同一提示连续 2 帧才生效，避免高光边缘一闪一闪
                    if (snap.hint == candidate) {
                        streak++
                    } else {
                        candidate = snap.hint
                        streak = 1
                    }
                    if (streak >= 2) {
                        val stable = candidate
                        executor.execute { onHint(stable) }
                    }
                }
            } catch (_: Throwable) {
                // 引导失败绝不能影响拍摄本身
            } finally {
                proxy.close()
            }
        }

        provider.unbindAll()
        // 优先三路并发（预览 + 拍照 + 引导分析）；个别老机型不支持时退回两路，
        // 放弃引导也要保证能拍——拍摄是主功能，引导只是增益。
        val camera = runCatching {
            provider.bindToLifecycle(
                lifecycleOwner,
                CameraSelector.DEFAULT_BACK_CAMERA,
                preview,
                capture,
                analysis
            )
        }.getOrElse {
            runCatching {
                provider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    capture
                )
            }.getOrNull()
        }
        if (camera != null) {
            onCaptureReady(capture)
            onBound(provider, camera)
        }
    }, executor)
}

/** 引导分析节流间隔：约 4.5 帧/秒，够跟手又不抢快门的算力 */
private const val ANALYZE_INTERVAL_MS = 220L

/** 引导高亮色：取景框描边与提示条统一用这个琥珀色，在任意画面下都醒目 */
private val GuideAmber = Color(0xFFFFC233)

private fun hintText(hint: CaptureAdvisor.Hint): String = when (hint) {
    CaptureAdvisor.Hint.GLARE -> "有反光：换个角度，或用手挡一下光源"
    CaptureAdvisor.Hint.TOO_DARK -> "画面偏暗：开灯或打开补光"
    CaptureAdvisor.Hint.OVEREXPOSED -> "画面过曝：避开强光直射"
    CaptureAdvisor.Hint.TOO_FAR -> "纸张太小：靠近一点再拍"
}

private fun takePhoto(
    context: Context,
    capture: ImageCapture,
    executor: Executor,
    store: DocumentStore,
    onSuccess: () -> Unit,
    onError: (Throwable) -> Unit
) {
    val target = store.newCaptureFile()

    capture.takePicture(
        ImageCapture.OutputFileOptions.Builder(target).build(),
        executor,
        object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                // 修正 EXIF 方向，然后**只入队**：识别统一放在拍完所有页之后
                runCatching {
                    normalizeOrientation(target)
                    ScanSession.enqueuePending(target)
                }.onFailure {
                    onError(it)
                    return
                }
                onSuccess()
            }

            override fun onError(exception: ImageCaptureException) {
                onError(exception)
            }
        }
    )
}

/** 按 EXIF 旋转角度把位图摆正并覆盖保存。 */
private fun normalizeOrientation(file: File) {
    val exif = androidx.exifinterface.media.ExifInterface(file.absolutePath)
    val orientation = exif.getAttributeInt(
        androidx.exifinterface.media.ExifInterface.TAG_ORIENTATION,
        androidx.exifinterface.media.ExifInterface.ORIENTATION_NORMAL
    )
    val degrees = when (orientation) {
        androidx.exifinterface.media.ExifInterface.ORIENTATION_ROTATE_90 -> 90f
        androidx.exifinterface.media.ExifInterface.ORIENTATION_ROTATE_180 -> 180f
        androidx.exifinterface.media.ExifInterface.ORIENTATION_ROTATE_270 -> 270f
        else -> 0f
    }
    if (degrees == 0f) return

    val bmp = BitmapFactory.decodeFile(file.absolutePath) ?: return
    val matrix = Matrix().apply { postRotate(degrees) }
    val rotated = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
    java.io.FileOutputStream(file).use { fos ->
        rotated.compress(Bitmap.CompressFormat.JPEG, 95, fos)
    }
    if (rotated !== bmp) bmp.recycle()
    rotated.recycle()
}

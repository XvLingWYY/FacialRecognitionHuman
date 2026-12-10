package com.example.facialrecognitionhuman.camera

import android.content.Context
import android.content.ContextWrapper
import androidx.activity.ComponentActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import android.util.Size
import androidx.core.content.ContextCompat
import com.example.facialrecognitionhuman.core.FramePermits
import com.example.facialrecognitionhuman.core.FrameResult
import com.example.facialrecognitionhuman.core.MetricsCollector
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import com.example.facialrecognitionhuman.ipc.FrameProcessor
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * 前置摄像头预览 + 帧分析管线。
 *
 * 线程分工（答辩要点）：
 *  - camera-analysis：CameraX 回调线程，只做许可申请和 ImageProxy 接管
 *  - inference-worker-N：真正的推理线程池
 *  - 主线程：只渲染，不碰模型
 *
 * 生命周期：bindToLifecycle 跟随 Activity，切后台自动释放相机，回前台自动恢复。
 */
@Composable
fun CameraPreview(
    modifier: Modifier = Modifier,
    permits: FramePermits,
    metrics: MetricsCollector,
    mirrorEnabled: Boolean,
    liveThreshold: () -> Float,
    bufferReuse: () -> Boolean,
    processorProvider: () -> FrameProcessor?,
    templates: () -> List<FaceTemplate>,
    inferenceThreads: Int = 2,
    onFrame: (FrameResult) -> Unit,
) {
    val context = LocalContext.current
    val activity = remember(context) { context.findActivity() }

    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    val mirrorState = rememberUpdatedState(mirrorEnabled)
    val frameCallback = rememberUpdatedState(onFrame)
    val threadCountState = rememberUpdatedState(inferenceThreads)
    val templatesState = rememberUpdatedState(templates)
    val processorState = rememberUpdatedState(processorProvider)
    val liveThresholdState = rememberUpdatedState(liveThreshold)
    val bufferReuseState = rememberUpdatedState(bufferReuse)

    // 线程数参与 key：改线程数会重建相机绑定，这是"配置切换"的正确语义
    DisposableEffect(activity, inferenceThreads) {
        if (activity == null) return@DisposableEffect onDispose { }

        val analysisExecutor: ExecutorService =
            Executors.newSingleThreadExecutor { runnable -> Thread(runnable, "camera-analysis") }
        // 名字要能区分出是第几个 worker，否则 /proc 里全是同名，抽屉看不出谁在跑；
        // 又必须短于 15 字符，Linux 的 comm 字段会截断
        val workerSeq = java.util.concurrent.atomic.AtomicInteger(0)
        val worker: ExecutorService =
            Executors.newFixedThreadPool(threadCountState.value) { runnable ->
                Thread(runnable, "inference-w${workerSeq.incrementAndGet()}")
            }

        var provider: ProcessCameraProvider? = null
        var disposed = false
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            if (disposed) return@addListener
            val cameraProvider = runCatching { future.get() }.getOrNull() ?: return@addListener
            provider = cameraProvider

            val preview = Preview.Builder()
                .build()
                .also { it.setSurfaceProvider(previewView.surfaceProvider) }

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setTargetResolution(Size(640, 480))
                .build()

            analysis.setAnalyzer(
                analysisExecutor,
                FaceAnalyzer(
                    processorProvider = processorState.value,
                    worker = worker,
                    permits = permits,
                    metrics = metrics,
                    mirror = { mirrorState.value },
                    liveThreshold = { liveThresholdState.value() },
                    bufferReuse = { bufferReuseState.value() },
                    templates = templatesState.value,
                    onResult = { frame -> frameCallback.value(frame) },
                )
            )

            runCatching {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    activity,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    preview,
                    analysis,
                )
            }
        }, ContextCompat.getMainExecutor(context))

        onDispose {
            disposed = true
            runCatching { provider?.unbindAll() }
            analysisExecutor.shutdown()
            worker.shutdown()
        }
    }

    AndroidView(factory = { previewView }, modifier = modifier)
}

private fun Context.findActivity(): ComponentActivity? {
    var current: Context = this
    while (current is ContextWrapper) {
        if (current is ComponentActivity) return current
        current = current.baseContext
    }
    return null
}

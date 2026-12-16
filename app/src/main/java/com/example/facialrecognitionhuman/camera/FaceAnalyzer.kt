package com.example.facialrecognitionhuman.camera

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.compose.ui.geometry.Offset
import com.example.facialrecognitionhuman.core.BoxTracker
import com.example.facialrecognitionhuman.core.FaceGeometry
import com.example.facialrecognitionhuman.core.FaceHit
import com.example.facialrecognitionhuman.core.FramePermits
import com.example.facialrecognitionhuman.core.FrameResult
import com.example.facialrecognitionhuman.core.LivenessStabilizer
import com.example.facialrecognitionhuman.core.MetricsCollector
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import com.example.facialrecognitionhuman.ipc.FrameProcessor
import com.example.facialrecognitionhuman.ml.StageTiming
import java.util.concurrent.ExecutorService
import kotlin.math.min

/**
 * 相机帧分析器。
 *
 * 线程分工：
 *  - analyze() 跑在 camera-analysis 线程，只做许可申请 + 像素接管 + 立刻归还 buffer
 *  - 真正的推理丢到 inference-worker 线程池
 *  - UI 主线程不碰模型
 *
 * 像素拷贝是必要代价：不拷就得一直占着 ImageProxy，CameraX 会阻塞后续帧，
 * 在途任务就永远只有 1 个，Semaphore 限流也就失去意义。这一处同时也是
 * 要求里"减少无效拷贝 / 缓冲区复用"的优化切入点。
 */
class FaceAnalyzer(
    private val processorProvider: () -> FrameProcessor?,
    private val worker: ExecutorService,
    private val permits: FramePermits,
    private val metrics: MetricsCollector,
    private val mirror: () -> Boolean,
    private val liveThreshold: () -> Float,
    private val templates: () -> List<FaceTemplate>,
    private val onResult: (FrameResult) -> Unit,
    /**
     * 系统侧优化开关：像素缓冲是否复用（由上层传入，运行时可切）。
     *
     * 关闭时每帧新建 IntArray(w*h)（1.2MB）+ ByteArray(w*h*4)（4.7MB），
     * 高帧率下每秒产生数百 MB 垃圾，GC 会把丢帧率顶上去。
     * 开启后从池里借还，稳态下不再分配。
     */
    private val bufferReuse: () -> Boolean,
) : ImageAnalysis.Analyzer {

    private val tracker = BoxTracker()
    private val stabilizer = LivenessStabilizer(requiredFrames = 3)

    @Volatile
    private var sequence = 0L

    private val pixelPool = ArrayDeque<IntArray>()
    private val bytePool = ArrayDeque<ByteArray>()
    private val poolLock = Any()

    /** 保护 tracker / stabilizer 这两个非线程安全的状态容器。 */
    private val stateLock = Any()

    private fun acquireInts(size: Int): IntArray = synchronized(poolLock) {
        while (pixelPool.isNotEmpty()) {
            val arr = pixelPool.removeLast()
            if (arr.size == size) return arr
        }
        IntArray(size)
    }

    private fun releaseInts(arr: IntArray) {
        synchronized(poolLock) { if (pixelPool.size < 4) pixelPool.addLast(arr) }
    }

    private fun acquireBytes(size: Int): ByteArray = synchronized(poolLock) {
        while (bytePool.isNotEmpty()) {
            val arr = bytePool.removeLast()
            if (arr.size == size) return arr
        }
        ByteArray(size)
    }

    private fun releaseBytes(arr: ByteArray) {
        synchronized(poolLock) { if (bytePool.size < 4) bytePool.addLast(arr) }
    }

    override fun analyze(image: ImageProxy) {
        val arriveNanos = System.nanoTime()
        if (!permits.tryAcquire()) {
            // 没拿到许可 = 消费者跟不上，直接丢帧
            image.close()
            return
        }
        val permitNanos = System.nanoTime()

        val seq = ++sequence
        val width = image.width
        val height = image.height
        val rotation = image.imageInfo.rotationDegrees

        val reuse = bufferReuse()
        val count = width * height
        val pixels = if (reuse) acquireInts(count) else IntArray(count)
        val bytes = if (reuse) acquireBytes(count * 4) else ByteArray(count * 4)

        val copied = try {
            copyRgbaToPixels(image, width, height, pixels, bytes)
            true
        } catch (t: Throwable) {
            false
        } finally {
            image.close()
            // ByteArray 只在拷贝阶段用，出了这段就能还
            if (reuse) releaseBytes(bytes)
        }

        if (!copied) {
            if (reuse) releaseInts(pixels)
            permits.release()
            return
        }

        try {
            worker.execute {
                val workStartNanos = System.nanoTime()
                try {
                    process(seq, width, height, rotation, pixels, arriveNanos, permitNanos, workStartNanos)
                } catch (t: Throwable) {
                    // 异常路径也要放许可，否则一次崩溃就锁死整条管线
                } finally {
                    if (reuse) releaseInts(pixels)
                    permits.release()
                }
            }
        } catch (t: Throwable) {
            if (reuse) releaseInts(pixels)
            permits.release()
        }
    }

    private fun process(
        seq: Long,
        width: Int,
        height: Int,
        rotation: Int,
        pixels: IntArray,
        arriveNanos: Long,
        permitNanos: Long,
        workStartNanos: Long,
    ) {
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.setPixels(pixels, 0, width, 0, 0, width, height)
        val rotated = rotate(bitmap, rotation)
        val rotW = rotated.width
        val rotH = rotated.height

        val timing = StageTiming()
        val processor = processorProvider() ?: return
        val inferStart = System.nanoTime()
        val inferences = processor.process(rotated, seq, templates(), timing)
        val inferMs = (System.nanoTime() - inferStart) / 1_000_000

        // 随帧结果直接取本帧最大脸的特征与 softmax，不读任何共享的"最近一帧"字段
        val largest = inferences.maxByOrNull { it.box.width() * it.box.height() }
        val largestEmbedding = largest?.embedding
        val largestSoftmax = largest?.livenessSoftmax

        val isMirror = mirror()
        val threshold = liveThreshold()

        // tracker 与 stabilizer 内部是普通 HashMap / 可变 List，不是线程安全的。
        // 推理已无锁并行，多个 worker 会同时走到这里（pipeline 并行、跟踪与防抖都在其外），
        // 并发访问会数据错乱。这里只把这两步（很短的纯内存操作）串行化，不影响推理并行度。
        val hits = synchronized(stateLock) {
            val centers = inferences.map {
                Offset(it.box.centerX() / rotW, it.box.centerY() / rotH)
            }
            val trackIds = tracker.assign(centers)
            stabilizer.prune(trackIds.toSet())

            inferences.mapIndexed { index, inf ->
                val trackId = trackIds[index]
                val liveOk = stabilizer.stabilize(trackId, inf.liveScore >= threshold)
                FaceHit(
                    trackId = trackId,
                    box = FaceGeometry.rotatedRectToNormalized(inf.box, rotW, rotH, isMirror),
                    landmarks = (0 until 5).map { p ->
                        FaceGeometry.rotatedPointToNormalized(
                            inf.landmarks[p * 2],
                            inf.landmarks[p * 2 + 1],
                            rotW,
                            rotH,
                            isMirror,
                        )
                    },
                    detectScore = inf.detectScore,
                    name = if (liveOk) inf.name else null,
                    similarity = if (liveOk) inf.similarity else 0f,
                    livenessOk = liveOk,
                    livenessScore = inf.liveScore,
                )
            }
        }

        val e2eMs = (System.nanoTime() - arriveNanos) / 1_000_000
        val permitWaitMs = (permitNanos - arriveNanos) / 1_000_000
        val queueWaitMs = (workStartNanos - permitNanos) / 1_000_000
        metrics.onFrameCompleted(
            e2eMs = e2eMs,
            detectMs = timing.detect,
            livenessMs = timing.live,
            recognizeMs = timing.recognize,
            faceCount = hits.size,
            permitWaitMs = permitWaitMs,
            queueWaitMs = queueWaitMs,
            inferMs = inferMs,
        )

        onResult(
            FrameResult(
                seq = seq,
                faces = hits,
                imageWidth = rotW,
                imageHeight = rotH,
                rotation = 0, // 已在管道内旋转完成，后续一律按正向图处理
                mirror = isMirror,
                detectMs = timing.detect,
                livenessMs = timing.live,
                recognizeMs = timing.recognize,
                e2eMs = e2eMs,
                permitWaitMs = permitWaitMs,
                queueWaitMs = queueWaitMs,
                inferMs = inferMs,
                largestEmbedding = largestEmbedding,
                livenessSoftmax = largestSoftmax,
            )
        )
    }

    private fun rotate(src: Bitmap, degrees: Int): Bitmap {
        if (degrees % 360 == 0) return src
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        val out = Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
        if (out !== src) src.recycle()
        return out
    }

    /**
     * RGBA_8888 -> ARGB int 数组。
     * 摄像头 plane 的 rowStride 常大于 width*4，必须按行拷，不能整块 get。
     */
    private fun copyRgbaToPixels(
        image: ImageProxy,
        width: Int,
        height: Int,
        out: IntArray,
        bytes: ByteArray,
    ) {
        val plane = image.planes[0]
        val buffer = plane.buffer
        val rowStride = plane.rowStride

        if (rowStride == width * 4) {
            buffer.rewind()
            buffer.get(bytes, 0, width * height * 4)
            for (i in 0 until width * height) {
                val p = i * 4
                out[i] = ((bytes[p + 3].toInt() and 0xFF) shl 24) or
                    ((bytes[p].toInt() and 0xFF) shl 16) or
                    ((bytes[p + 1].toInt() and 0xFF) shl 8) or
                    (bytes[p + 2].toInt() and 0xFF)
            }
        } else {
            val row = ByteArray(rowStride)
            for (y in 0 until height) {
                buffer.position(y * rowStride)
                val len = min(rowStride, buffer.remaining())
                buffer.get(row, 0, len)
                val base = y * width
                for (x in 0 until width) {
                    val p = x * 4
                    out[base + x] = ((row[p + 3].toInt() and 0xFF) shl 24) or
                        ((row[p].toInt() and 0xFF) shl 16) or
                        ((row[p + 1].toInt() and 0xFF) shl 8) or
                        (row[p + 2].toInt() and 0xFF)
                }
            }
        }
    }
}

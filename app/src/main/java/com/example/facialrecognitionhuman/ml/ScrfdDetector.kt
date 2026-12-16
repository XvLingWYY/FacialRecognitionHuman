package com.example.facialrecognitionhuman.ml

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

/** 检测结果，坐标是"正向图"像素（已旋转到竖屏方向，未镜像）。 */
class Detection(
    val box: RectF,
    /** 5 个关键点：左眼、右眼、鼻尖、左嘴角、右嘴角 */
    val landmarks: FloatArray,
    val score: Float,
)

/**
 * SCRFD-500M-KPS 检测器。
 *
 * 输入 [1,3,640,640]，9 个输出（实地解析确认）：
 *   score: 12800x1 / 3200x1 / 800x1   （stride 8/16/32，每位置 2 anchor）
 *   bbox : 12800x4 / 3200x4 / 800x4   （ltrb 距离，单位是 stride）
 *   kps  : 12800x10 / 3200x10 / 800x10（5 点 xy 偏移，单位是 stride）
 *
 * 预处理 letterbox 到 640 保持长宽比，归一化 (x-127.5)/128。
 */
class ScrfdDetector(modelPath: String) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(
        modelPath,
        OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
    )

    private val inputName: String = session.inputNames.first()

    /** 模型输出的 key 与顺序：ORT 保证顺序与模型定义一致。 */
    private val outputNames: List<String> = session.outputNames.toList()

    /**
     * 检测输入边长。运行时可在 640 / 320 之间切换，用于「输入分辨率」对照实验：
     * 320 的算力约为 640 的 1/4，代价是小脸召回下降。
     * 模型输入是动态维度 [1,3,?,?]，同一个 session 两种尺寸都能跑。
     */
    @Volatile
    var inputSize: Int = 640

    private val strides = intArrayOf(8, 16, 32)
    private val scoreThreshold = 0.5f
    private val nmsThreshold = 0.4f

    /**
     * 每次 detect 独占一份的局部缓冲（从 [scratchPool] 借还）。
     * 多个 worker 并发调用时各拿各的，不共享字段，所以不需要锁。
     * 缓冲按最大边长分配，切到 320 时只用前半段，避免每帧重新分配。
     */
    private class Scratch {
        val inputBuffer: FloatBuffer = FloatBuffer.allocate(3 * SCRFD_MAX_SIZE * SCRFD_MAX_SIZE)
        val pixels = IntArray(SCRFD_MAX_SIZE * SCRFD_MAX_SIZE)
        val canvasPaint = Paint(Paint.FILTER_BITMAP_FLAG)

        /** letterbox 画布随 inputSize 重建；只在切换瞬间发生，不是每帧。 */
        var letterboxed: Bitmap? = null
        var letterboxedSize = 0

        fun letterboxFor(size: Int): Bitmap {
            val current = letterboxed
            if (current != null && letterboxedSize == size) return current
            val created = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
            letterboxed = created
            letterboxedSize = size
            if (current != null && !current.isRecycled) current.recycle()
            return created
        }

        fun release() {
            letterboxed?.let { if (!it.isRecycled) it.recycle() }
            letterboxed = null
        }
    }

    private val scratchPool = ScratchPool(
        create = { Scratch() },
        dispose = { it.release() },
    )

    fun detect(rotated: Bitmap): List<Detection> {
        val srcW = rotated.width
        val srcH = rotated.height
        if (srcW <= 0 || srcH <= 0) return emptyList()

        // 快照一次，避免中途被别的线程切换尺寸导致前后不一致
        val size = inputSize

        // 每次调用独占一份局部缓冲（从池里借还），并发调用互不覆盖，无需加锁
        return scratchPool.use { scratch -> detectWith(rotated, size, scratch) }
    }

    private fun detectWith(rotated: Bitmap, size: Int, scratch: Scratch): List<Detection> {
        val srcW = rotated.width
        val srcH = rotated.height

        // ---- letterbox ----
        val scale = min(size.toFloat() / srcW, size.toFloat() / srcH)
        val drawW = (srcW * scale).toInt().coerceAtLeast(1)
        val drawH = (srcH * scale).toInt().coerceAtLeast(1)
        val padX = (size - drawW) / 2f
        val padY = (size - drawH) / 2f

        val letterboxBitmap = scratch.letterboxFor(size)
        val canvas = Canvas(letterboxBitmap)
        canvas.drawColor(0xFF000000.toInt())
        canvas.drawBitmap(
            rotated,
            android.graphics.Rect(0, 0, srcW, srcH),
            RectF(padX, padY, padX + drawW, padY + drawH),
            scratch.canvasPaint,
        )

        // ---- NCHW ----
        val pixels = scratch.pixels
        val inputBuffer = scratch.inputBuffer
        letterboxBitmap.getPixels(pixels, 0, size, 0, 0, size, size)
        inputBuffer.rewind()
        val plane = size * size
        for (c in 0..2) {
            val shift = when (c) { 0 -> 16; 1 -> 8; else -> 0 }
            val base = c * plane
            for (i in 0 until plane) {
                val v = (pixels[i] ushr shift) and 0xFF
                inputBuffer.put(base + i, (v - 127.5f) / 128f)
            }
        }

        // 缓冲是 640 预分配的，切到 320 时用 limit 截出前 3*plane 个元素
        val view = inputBuffer.duplicate().apply {
            position(0)
            limit(3 * plane)
        }
        val tensor = OnnxTensor.createTensor(
            env,
            view,
            longArrayOf(1, 3, size.toLong(), size.toLong()),
        )

        val raw = ArrayList<Detection>()
        try {
            session.run(mapOf(inputName to tensor)).use { result ->
                // 按输出形状归类：shape[1] 区分 1/4/10，shape[0] 区分 stride
                val scores = HashMap<Int, FloatArray>()
                val bboxes = HashMap<Int, FloatArray>()
                val kpss = HashMap<Int, FloatArray>()

                for (i in outputNames.indices) {
                    val out = result.get(i) as? OnnxTensor ?: continue
                    val shape = out.info.shape
                    val count = shape[0].toInt()
                    val width = shape[1].toInt()
                    val stride = anchorsToStride(count, size) ?: continue
                    val fb = out.floatBuffer
                    val arr = FloatArray(count * width)
                    fb.get(arr)
                    fb.rewind()
                    when (width) {
                        1 -> scores[stride] = arr
                        4 -> bboxes[stride] = arr
                        10 -> kpss[stride] = arr
                    }
                }

                for (stride in strides) {
                    val s = scores[stride] ?: continue
                    val b = bboxes[stride] ?: continue
                    val k = kpss[stride]

                    // 有的导出带 sigmoid、有的是 raw logits。概率不可能越过 [0,1]，
                    // 用它做一次判据，两种导出都能正确解码。
                    val rawScore = scores[8] ?: scores[16] ?: scores[32]
                    var applySigmoid = false
                    if (rawScore != null) {
                        var mn = rawScore[0]
                        var mx = rawScore[0]
                        for (v in rawScore) {
                            if (v < mn) mn = v
                            if (v > mx) mx = v
                        }
                        applySigmoid = mx > 1.0001f || mn < -0.0001f
                    }

                    val fw = size / stride
                    val fh = size / stride
                    val perCell = if (fw * fh == 0) 1 else s.size / (fw * fh)

                    for (idx in s.indices) {
                        val conf = if (applySigmoid) {
                            (1f / (1f + kotlin.math.exp(-s[idx].toDouble()))).toFloat()
                        } else {
                            s[idx]
                        }
                        if (conf < scoreThreshold) continue

                        val cell = idx / perCell
                        val anchor = idx % perCell
                        val cx = (cell % fw) * stride.toFloat()
                        val cy = (cell / fw) * stride.toFloat()

                        val bi = idx * 4
                        val x1 = cx - b[bi + 0] * stride
                        val y1 = cy - b[bi + 1] * stride
                        val x2 = cx + b[bi + 2] * stride
                        val y2 = cy + b[bi + 3] * stride

                        val lm = FloatArray(10)
                        if (k != null) {
                            val ki = idx * 10
                            for (p in 0 until 5) {
                                lm[p * 2 + 0] = cx + k[ki + p * 2 + 0] * stride
                                lm[p * 2 + 1] = cy + k[ki + p * 2 + 1] * stride
                            }
                        }

                        // 反 letterbox 回正向图坐标
                        raw += Detection(
                            box = RectF(
                                (x1 - padX) / scale,
                                (y1 - padY) / scale,
                                (x2 - padX) / scale,
                                (y2 - padY) / scale,
                            ),
                            landmarks = FloatArray(10) {
                                if (it % 2 == 0) (lm[it] - padX) / scale else (lm[it] - padY) / scale
                            },
                            score = conf,
                        )
                    }
                }
            }
        } finally {
            tensor.close()
        }

        return nms(raw)
    }

    /** 只有输入 640 时这个映射才成立；anchors 数 = (640/stride)^2 * 2。 */
    private fun anchorsToStride(anchors: Int, size: Int): Int? {
        for (stride in strides) {
            val cells = size / stride
            if (cells * cells * 2 == anchors) return stride
        }
        return null
    }

    private fun nms(input: List<Detection>): List<Detection> {
        if (input.isEmpty()) return input
        val sorted = input.sortedByDescending { it.score }
        val kept = ArrayList<Detection>(sorted.size)
        val suppressed = BooleanArray(sorted.size)
        for (i in sorted.indices) {
            if (suppressed[i]) continue
            kept += sorted[i]
            for (j in i + 1 until sorted.size) {
                if (suppressed[j]) continue
                if (iou(sorted[i].box, sorted[j].box) > nmsThreshold) suppressed[j] = true
            }
        }
        return kept
    }

    private fun iou(a: RectF, b: RectF): Float {
        val ix1 = max(a.left, b.left)
        val iy1 = max(a.top, b.top)
        val ix2 = min(a.right, b.right)
        val iy2 = min(a.bottom, b.bottom)
        val iw = ix2 - ix1
        val ih = iy2 - iy1
        if (iw <= 0 || ih <= 0) return 0f
        val inter = iw * ih
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union <= 0f) 0f else inter / union
    }

    override fun close() {
        runCatching { session.close() }
        scratchPool.close()
    }
}

private const val SCRFD_MAX_SIZE = 640

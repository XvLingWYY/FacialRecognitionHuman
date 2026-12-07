package com.example.facialrecognitionhuman.ml

import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.sqrt

/** Bitmap -> NCHW FloatBuffer，供两个小模型共用。 */
internal object TensorPrep {
    /**
     * @param bgr true 时按 BGR 排通道。原版 Silent-Face 用 cv2.imread（BGR）直接 ToTensor，
     *            所以活体模型必须喂 BGR；EdgeFace 训练用的是 RGB。
     */
    fun toNchw(
        bitmap: Bitmap,
        buffer: FloatBuffer,
        pixels: IntArray,
        mean: Float,
        std: Float,
        bgr: Boolean = false,
    ) {
        val w = bitmap.width
        val h = bitmap.height
        val plane = w * h
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        buffer.rewind()
        for (c in 0..2) {
            val shift = if (bgr) {
                when (c) { 0 -> 0; 1 -> 8; else -> 16 }
            } else {
                when (c) { 0 -> 16; 1 -> 8; else -> 0 }
            }
            val base = c * plane
            for (i in 0 until plane) {
                val v = (pixels[i] ushr shift) and 0xFF
                buffer.put(base + i, (v - mean) / std)
            }
        }
    }
}

/**
 * EdgeFace 特征提取。
 *
 * 输入 data [1,3,112,112]，输出 fc1 [1,512]（实地解析确认）。
 * 预处理 (x-127.5)/127.5，输出做 L2 归一化后即可直接用余弦相似度比较。
 *
 * 说明：要求推荐 EdgeFace-XXS，但公开的 XXS 只有 .pt、没有 onnx 权重，
 * 这里用同系列 EdgeFace-S。接口完全一致，换成 XXS 的 onnx 只需替换 assets 文件。
 */
class EdgeFaceEmbedder(modelPath: String) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(
        modelPath,
        OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
    )
    private val inputName: String = session.inputNames.first()

    private val size = 112
    // 同 LivenessDetector：必须堆上 buffer，direct buffer 会被 ORT 读成 0
    private val buffer: FloatBuffer = FloatBuffer.allocate(3 * size * size)
    private val pixels = IntArray(size * size)

    fun embed(aligned: Bitmap): FloatArray? {
        if (aligned.width != size || aligned.height != size) return null

        TensorPrep.toNchw(aligned, buffer, pixels, mean = 127.5f, std = 127.5f)
        val tensor = OnnxTensor.createTensor(
            env, buffer, longArrayOf(1, 3, size.toLong(), size.toLong())
        )
        return try {
            session.run(mapOf(inputName to tensor)).use { result ->
                val out = result.get(0) as OnnxTensor
                val fb = out.floatBuffer
                val vec = FloatArray(fb.remaining())
                fb.get(vec)
                l2Normalize(vec)
            }
        } catch (t: Throwable) {
            null
        } finally {
            tensor.close()
        }
    }

    private fun l2Normalize(v: FloatArray): FloatArray {
        var sum = 0f
        for (x in v) sum += x * x
        val norm = sqrt(sum)
        if (norm > 1e-6f) {
            for (i in v.indices) v[i] /= norm
        }
        return v
    }

    override fun close() {
        runCatching { session.close() }
    }
}

/**
 * MiniFASNetV2 活体检测。
 *
 * 输入 [batch,3,80,80]，输出 [batch,3] 三分类（实地解析确认）。
 * 类别顺序为 1=真人 / 2=打印攻击 / 3=屏幕重放，取 index 1 的概率作为活体分。
 *
 * 预处理按原版 Silent-Face 的 ToTensor 语义（像素 /255）。
 */
class LivenessDetector(modelPath: String) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(
        modelPath,
        OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(1)
            // 该模型由 torch 导出为 opset 18，开启 ALL_OPT 后输出退化成常数，
            // 与输入无关（黑图/白图/真人输出完全相同）。关掉图优化可恢复正常。
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT)
        }
    )
    private val inputName: String = session.inputNames.first()

    private val size = 80
    // 必须是堆上 FloatBuffer：ORT 1.20 的 createTensor(env, FloatBuffer, shape)
    // 对 allocateDirect 的 buffer 读不到内容，会把全 0 送进模型（实测踩过）。
    private val buffer: FloatBuffer = FloatBuffer.allocate(3 * size * size)
    private val pixels = IntArray(size * size)

    @Volatile
    private var debugPrints = 5

    /** 最近一次的 softmax 三类概率，调试抽屉里展示，方便真机标定阈值。 */
    @Volatile
    var lastSoftmax: FloatArray = FloatArray(3)
        private set

    /**
     * 哪个输出下标代表"真人"。原版 Silent-Face 约定 1=真人（1/2/3 = 真人/打印/重放），
     * 实测在正确预处理下也是 1：真人数码照 p1=0.959，黑图 p1=0.008。
     *
     * 注意：如果预处理错了（例如把 0-255 归一化成 [0,1]），模型会退化成常数输出
     * [0,0,1]，那时无论选哪个下标都看不出问题，只会看到"所有人都被判成同一类"。
     */
    @Volatile
    var realClassIndex: Int = 1

    /**
     * 返回真人概率 0..1；推理失败返回 -1。
     *
     * 关键：**不做归一化**，直接送 0-255 原始像素，且通道顺序 RGB。
     * 模型第一层 BN 的 running_var ≈ 923，说明训练输入就是 0-255 量级；
     * 按 [0,1] 送进去会把 BN 输出压成常数，模型只能靠最后的 bias 猜，
     * 结果是任何画面都给同一个答案（实测黑图/白图/真人的 logits 几乎相同）。
     */
    fun liveScore(face80: Bitmap): Float {
        TensorPrep.toNchw(face80, buffer, pixels, mean = 0f, std = 1f, bgr = false)
        val tensor = OnnxTensor.createTensor(
            env, buffer, longArrayOf(1, 3, size.toLong(), size.toLong())
        )
        return try {
            session.run(mapOf(inputName to tensor)).use { result ->
                val out = result.get(0) as OnnxTensor
                val fb = out.floatBuffer
                val logits = FloatArray(fb.remaining())
                fb.get(logits)
                if (logits.size < 3) return -1f
                // softmax
                var maxV = logits[0]
                for (v in logits) if (v > maxV) maxV = v
                var sum = 0f
                for (i in logits.indices) {
                    logits[i] = kotlin.math.exp(logits[i] - maxV)
                    sum += logits[i]
                }
                if (sum <= 0f) -1f else {
                    lastSoftmax = floatArrayOf(
                        logits[0] / sum, logits[1] / sum, logits[2] / sum
                    )
                    if (debugPrints > 0) {
                        debugPrints--
                        android.util.Log.i(
                            "LivenessDetector",
                            "softmax=[%.4f, %.4f, %.4f] realIndex=$realClassIndex".format(
                                logits[0] / sum, logits[1] / sum, logits[2] / sum
                            )
                        )
                    }
                    val idx = realClassIndex.coerceIn(0, 2)
                    logits[idx] / sum
                }
            }
        } catch (t: Throwable) {
            -1f
        } finally {
            tensor.close()
        }
    }

    /** 调试用：把送进模型的三个通道采样点打出来，确认张量不是空的。 */
    fun debugTensorSample(face80: Bitmap): FloatArray {
        TensorPrep.toNchw(face80, buffer, pixels, mean = 0f, std = 1f, bgr = false)
        val plane = size * size
        return floatArrayOf(
            buffer.get(0), buffer.get(plane / 2), buffer.get(plane),
            buffer.get(plane * 2), buffer.get(plane * 2 + plane / 2),
        )
    }

    override fun close() {
        runCatching { session.close() }
    }
}

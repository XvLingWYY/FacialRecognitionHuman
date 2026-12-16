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
     * @param bgr true 时按 BGR 排通道。两个模型的官方实现都用 `cv2.imread` 取图（BGR）
     *            后直接送网络，通路里没有 RGB 转换，所以生产路径都是 bgr = true。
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

/** 一个模型尺寸对应的一份调用独占缓冲（NCHW 张量 + 取像素数组）。 */
internal class NchwScratch(size: Int) {
    val buffer: FloatBuffer = FloatBuffer.allocate(3 * size * size)
    val pixels: IntArray = IntArray(size * size)
}

/**
 * EdgeFace 特征提取。
 *
 * 输入 data [1,3,112,112]，输出 fc1 [1,512]，输出做 L2 归一化后即可用余弦比较。
 *
 * 关键：**这个 onnx 图内部已经带了 (x-127.5)/127.5** —— 图首两个节点就是
 * `Sub(data, 127.5)` 和 `Div(..., 127.5)`。所以外部必须送 0-255 原始像素、BGR 通道序。
 * 再在外面归一化一次会把所有输入压成近似同一个向量：不同人余弦 0.98、纯色图也是 0.99，
 * 识别彻底失效 —— 而"自己匹配自己"仍然恒为 1.0，所以自匹配测试发现不了。
 * 送 0-255 后才有区分度：不同人 0.00~0.18、纯白图 0.11，同一人换背景仍为 1.00。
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
    // 同 LivenessDetector：必须堆上 buffer，direct buffer 会被 ORT 读成 0。
    // 每次调用借一份独占缓冲，多个推理线程并发时不互相覆盖。
    private val scratchPool = ScratchPool(create = { NchwScratch(size) })

    fun embed(aligned: Bitmap): FloatArray? {
        if (aligned.width != size || aligned.height != size) return null

        return scratchPool.use { scratch ->
            // 0-255 原始像素、BGR：图内已经做过 (x-127.5)/127.5，这里不能再归一化
            TensorPrep.toNchw(aligned, scratch.buffer, scratch.pixels, mean = 0f, std = 1f, bgr = true)
            val tensor = OnnxTensor.createTensor(
                env, scratch.buffer, longArrayOf(1, 3, size.toLong(), size.toLong())
            )
            try {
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
        scratchPool.close()
    }
}

/**
 * MiniFASNetV2 活体检测。
 *
 * 输入 [batch,3,80,80]，输出 [batch,3] 三分类。
 *
 * 预处理三项，任何一项改动都要重跑 `LivenessInputTest`：
 *  - 量级：0-255 原始像素，**不做 /255**。本模型 `conv1.bn.running_var` 均值 = 923.7，
 *    训练输入就是 0-255 量级；送 0-1 会让三类输出退化成常数（黑图/真人都是 [0,0,0.99]）。
 *  - 通道序：**BGR**。官方 Silent-Face 用 `cv2.imread` 取图后直接 `ToTensor`，
 *    整条通路没有 RGB 转换。送 RGB 时真人类分数会整体掉 0.15~0.27
 *    （同一张真机真人脸：BGR 0.917 / RGB 0.645）。
 *  - 尺寸：人脸框宽高各外扩 2.7 倍后拉伸到 80×80，见 [FaceAlign.cropSquare]。
 *
 * 类别顺序（由本 assets 里的 onnx 实测，ONNX 导出不会改变官方权重的顺序）：
 *  - index 0：另一类攻击，本实验未单独构造样本
 *  - index 1：打印攻击 —— 数字人脸图/翻拍照片落在这里（实测 0.87）
 *  - index 2：真人 —— 真机前摄实测 LIVE 0.98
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
    // 每次调用借一份独占缓冲，多个推理线程并发时不互相覆盖。
    private val scratchPool = ScratchPool(create = { NchwScratch(size) })

    @Volatile
    private var debugPrints = 5

    /**
     * 最近一次（本线程）的 softmax 三类概率，按线程隔离：
     * 推理线程读到的就是它自己刚算出来的那一次，调试和标定才不会串帧。
     */
    private val softmaxLocal = ThreadLocal.withInitial { FloatArray(3) }
    val lastSoftmax: FloatArray get() = softmaxLocal.get()!!

    /**
     * 哪个输出下标代表"真人"。
     *
     * 固定为 2：真机前摄实测真人脸时第 3 项稳定最高（0.98），而同一模型对数字人脸图
     * 给的是第 2 项（0.87）—— 两者是不同类别，说明值 2 不是被误判样本带偏的结果。
     * 换模型文件（换权重或重新导出）必须重跑 `LivenessInputTest` 复核，
     * 该测试会断言数字人脸图在 realClassIndex 上低于阈值。
     */
    @Volatile
    var realClassIndex: Int = 2

    /**
     * 返回真人概率 0..1；推理失败返回 -1。
     *
     * 关键：**不做归一化**，直接送 0-255 原始像素，且通道序为 BGR（与官方 cv2 通路一致）。
     * 模型第一层 BN 的 running_var 均值 ≈ 923，说明训练输入就是 0-255 量级；
     * 按 [0,1] 送进去会把 BN 输出压成常数，模型只能靠最后的 bias 猜，
     * 结果是任何画面都给同一个答案（实测黑图/白图/真人的 logits 几乎相同）。
     *
     * @param bgr 仅供 `LivenessInputTest` 做通道序对照，生产路径保持默认 true。
     */
    fun liveScore(face80: Bitmap, bgr: Boolean = true): Float = scratchPool.use { scratch ->
        TensorPrep.toNchw(face80, scratch.buffer, scratch.pixels, mean = 0f, std = 1f, bgr = bgr)
        val tensor = OnnxTensor.createTensor(
            env, scratch.buffer, longArrayOf(1, 3, size.toLong(), size.toLong())
        )
        try {
            session.run(mapOf(inputName to tensor)).use { result ->
                val out = result.get(0) as OnnxTensor
                val fb = out.floatBuffer
                val logits = FloatArray(fb.remaining())
                fb.get(logits)
                if (logits.size < 3) {
                    -1f
                } else {
                    // softmax
                    var maxV = logits[0]
                    for (v in logits) if (v > maxV) maxV = v
                    var sum = 0f
                    for (i in logits.indices) {
                        logits[i] = kotlin.math.exp(logits[i] - maxV)
                        sum += logits[i]
                    }
                    if (sum <= 0f) {
                        -1f
                    } else {
                        val sm = lastSoftmax
                        sm[0] = logits[0] / sum
                        sm[1] = logits[1] / sum
                        sm[2] = logits[2] / sum
                        if (debugPrints > 0) {
                            debugPrints--
                            android.util.Log.i(
                                "LivenessDetector",
                                "softmax=[%.4f, %.4f, %.4f] realIndex=$realClassIndex".format(
                                    sm[0], sm[1], sm[2]
                                )
                            )
                        }
                        val idx = realClassIndex.coerceIn(0, 2)
                        logits[idx] / sum
                    }
                }
            }
        } catch (t: Throwable) {
            -1f
        } finally {
            tensor.close()
        }
    }

    /** 调试用：把送进模型的三个通道采样点打出来，确认张量不是空的。 */
    fun debugTensorSample(face80: Bitmap): FloatArray = scratchPool.use { scratch ->
        TensorPrep.toNchw(face80, scratch.buffer, scratch.pixels, mean = 0f, std = 1f, bgr = true)
        val plane = size * size
        floatArrayOf(
            scratch.buffer.get(0), scratch.buffer.get(plane / 2), scratch.buffer.get(plane),
            scratch.buffer.get(plane * 2), scratch.buffer.get(plane * 2 + plane / 2),
        )
    }

    override fun close() {
        runCatching { session.close() }
        scratchPool.close()
    }
}

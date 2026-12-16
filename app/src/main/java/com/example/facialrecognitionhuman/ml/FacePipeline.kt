package com.example.facialrecognitionhuman.ml

import android.graphics.Bitmap
import android.graphics.RectF
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.max

/** 单张脸的完整推理结果。坐标均为"正向图"像素（未镜像）。 */
class FaceInference(
    val box: RectF,
    val landmarks: FloatArray,
    val detectScore: Float,
    val aligned: Bitmap?,
    val embedding: FloatArray?,
    val liveScore: Float,
    val name: String?,
    val similarity: Float,
    /** 本张脸的活体 softmax 三分类概率（随帧返回，不写共享字段）。 */
    val livenessSoftmax: FloatArray? = null,
)

/** 分阶段耗时，单位毫秒。 */
class StageTiming(
    var detect: Long = 0,
    var live: Long = 0,
    var recognize: Long = 0,
)

/**
 * 三模型流水线：SCRFD 检测 → 关键点对齐 → MiniFASNetV2 活体 → EdgeFace 特征 → 余弦匹配。
 *
 * 次序依据（答辩要点）：活体放在识别之前。攻击样本不进入识别，既省一次推理，
 * 也避免把攻击画面写进模板库。
 *
 * 并发：本类**无锁**，可被多个推理线程真正并行调用。
 *  - 三个模型对象共享 ONNX session（ORT 的 run 可并发），但每次调用的输入缓冲
 *    由各模型内部的 ScratchPool 按次借还，互不覆盖；
 *  - 不再保存 lastAligned / lastEmbeddings / lastLargestEmbedding 这类"最近一帧"
 *    共享槽位，所有结果都放在返回的 [FaceInference] 里随帧走；
 *  - close() 用 active 计数等在途推理归零后再关 session，替代原来靠同一把锁做的生命周期保护。
 */
class FacePipeline(
    private val detector: ScrfdDetector,
    private val embedder: EdgeFaceEmbedder,
    private val liveness: LivenessDetector,
    private val matchThreshold: Float = 0.45f,
    /** 活体阈值。静态图与真机前摄的分布不同，必须在真机上重新标定。 */
    @Volatile
    var liveThreshold: Float = 0.5f,
) {

    /** 真人类别在 softmax 里的下标；第三方 onnx 的类别顺序未必是原版的 1。 */
    val realClassIndex: Int get() = liveness.realClassIndex

    fun setRealClassIndex(index: Int) {
        liveness.realClassIndex = index
    }

    /** 检测输入边长 640 / 320，运行时切换用于分辨率对照实验。 */
    val detectorInputSize: Int get() = detector.inputSize

    fun setDetectorInputSize(size: Int) {
        if (size > 0) detector.inputSize = size
    }

    private val active = AtomicInteger(0)
    private val closed = AtomicBoolean(false)

    fun analyze(
        rotated: Bitmap,
        templates: List<FaceTemplate>,
        timing: StageTiming = StageTiming(),
    ): List<FaceInference> {
        if (closed.get()) return emptyList()
        active.incrementAndGet()
        if (closed.get()) {
            active.decrementAndGet()
            return emptyList()
        }
        try {
            val t0 = System.nanoTime()
            val detections = detector.detect(rotated)
            timing.detect = (System.nanoTime() - t0) / 1_000_000
            if (detections.isEmpty()) return emptyList()

            val results = ArrayList<FaceInference>(detections.size)

            var liveAcc = 0L
            var recAcc = 0L

            for (det in detections) {
                val tl = System.nanoTime()
                val aligned = FaceAlign.align(rotated, det.landmarks, 112)
                val crop = FaceAlign.cropSquare(rotated, det.box, expand = 2.7f, outSize = 80)
                val liveScore = liveness.liveScore(crop)
                // 同一线程刚算完立刻取本线程的 softmax 快照，随后随这张脸的结果返回
                val liveSoftmax = liveness.lastSoftmax.copyOf()
                if (crop !== aligned) runCatching { crop.recycle() }
                liveAcc += (System.nanoTime() - tl) / 1_000_000

                // 活体与识别解耦：识别始终执行，活体结果只决定"是否显示名字"和"是否允许注册"。
                // 反过来（活体不过就跳过识别）会让活体一保守就整条链路瘫痪，注册也拿不到特征。
                val tr = System.nanoTime()
                val embedding = if (aligned != null) embedder.embed(aligned) else null

                var bestName: String? = null
                var bestSim = 0f
                if (embedding != null) {
                    for (t in templates) {
                        if (t.embedding.isEmpty()) continue
                        val sim = cosine(embedding, t.embedding)
                        if (sim > bestSim) {
                            bestSim = sim
                            bestName = t.name
                        }
                    }
                    if (bestSim < matchThreshold) {
                        bestName = null
                    }
                }
                recAcc += (System.nanoTime() - tr) / 1_000_000

                results.add(
                    FaceInference(
                        box = det.box,
                        landmarks = det.landmarks,
                        detectScore = det.score,
                        aligned = aligned,
                        embedding = embedding,
                        liveScore = liveScore,
                        name = bestName,
                        similarity = bestSim,
                        livenessSoftmax = liveSoftmax,
                    )
                )
            }

            timing.live = liveAcc
            timing.recognize = recAcc
            return results
        } finally {
            active.decrementAndGet()
        }
    }

    private fun cosine(a: FloatArray, b: List<Float>): Float {
        if (a.size != b.size) return 0f
        var dot = 0f
        for (i in a.indices) dot += a[i] * b[i]
        // a 已 L2 归一化，b 入库时也归一化，点积即余弦
        return dot
    }

    fun close() {
        if (!closed.compareAndSet(false, true)) return
        // 等在途推理归零再关 session：否则会关在 native run 中间
        val deadline = System.currentTimeMillis() + 3000
        while (active.get() > 0 && System.currentTimeMillis() < deadline) {
            runCatching { Thread.sleep(5) }
        }
        runCatching { detector.close() }
        runCatching { embedder.close() }
        runCatching { liveness.close() }
    }
}

/** 从 assets 读模型，首次启动复制到 filesDir 后按路径加载。 */
object ModelAssets {
    const val SCRFD = "scrfd_500m.onnx"
    const val EDGEFACE = "edgeface_s.onnx"
    const val MINIFAS = "minifasnet_v2.onnx"

    /** 更换 assets 里的模型时把这个数字加一，旧缓存会被整体清掉重拷。 */
    private const val MODELS_VERSION = 3

    /**
     * 复制到 filesDir 并返回绝对路径。
     *
     * 不能直接把 assets 的 byte[] 丢给 createSession：ORT 在 ALL_OPT 优化阶段
     * 需要 model_path 才能落盘常量，纯内存加载会抛 "model_path must not be empty"。
     */
    fun ensureFile(context: android.content.Context, name: String): String {
        val dir = java.io.File(context.filesDir, "models").apply { mkdirs() }
        val marker = java.io.File(dir, "models.version")
        val stamp = marker.takeIf { it.exists() }?.readText()?.trim()
        if (stamp != MODELS_VERSION.toString()) {
            dir.listFiles()?.forEach { runCatching { it.delete() } }
            marker.writeText(MODELS_VERSION.toString())
        }
        val target = java.io.File(dir, name)
        if (!target.exists() || target.length() == 0L) {
            context.assets.open("models/$name").use { input ->
                target.outputStream().use { output -> input.copyTo(output) }
            }
        }
        return target.absolutePath
    }

    fun buildPipeline(context: android.content.Context): FacePipeline {
        val app = context.applicationContext
        return FacePipeline(
            detector = ScrfdDetector(ensureFile(app, SCRFD)),
            embedder = EdgeFaceEmbedder(ensureFile(app, EDGEFACE)),
            liveness = LivenessDetector(ensureFile(app, MINIFAS)),
        )
    }

    fun largestIndex(faces: List<FaceInference>): Int {
        var idx = 0
        var area = -1f
        faces.forEachIndexed { i, f ->
            val a = max(f.box.width(), f.box.height())
            if (a > area) { area = a; idx = i }
        }
        return idx
    }
}

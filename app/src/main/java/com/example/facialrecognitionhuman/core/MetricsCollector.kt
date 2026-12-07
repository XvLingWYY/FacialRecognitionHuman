package com.example.facialrecognitionhuman.core

/**
 * 性能指标快照。UI 每 200ms 取一次，不要逐帧刷新文字 —— 那是白白的重组开销。
 */
data class MetricsSnapshot(
    val analysisFps: Float = 0f,
    val faceCount: Int = 0,
    val detectMs: Long = 0,
    val livenessMs: Long = 0,
    val recognizeMs: Long = 0,
    val e2eP50: Long = 0,
    val e2eP95: Long = 0,
    /** 事件链等待：帧到达→许可、许可→worker 开始、推理本体 */
    val permitWaitMs: Long = 0,
    val queueWaitMs: Long = 0,
    val inferMs: Long = 0,
)

/**
 * 有效分析 FPS、丢帧率、端到端 P50/P95。
 * 只统计"分析完成"的帧，所以是有效分析 FPS，不是相机帧率 —— 两者要分开展示。
 */
class MetricsCollector(private val windowSize: Int = 64) {

    private val e2eWindow = LongArray(windowSize)
    private var head = 0
    private var filled = 0

    private val frameTimes = ArrayDeque<Long>()

    @Volatile
    private var lastDetectMs = 0L

    @Volatile
    private var lastLivenessMs = 0L

    @Volatile
    private var lastRecognizeMs = 0L

    @Volatile
    private var lastFaceCount = 0

    @Volatile
    private var lastPermitWaitMs = 0L

    @Volatile
    private var lastQueueWaitMs = 0L

    @Volatile
    private var lastInferMs = 0L

    fun onFrameCompleted(
        e2eMs: Long,
        detectMs: Long,
        livenessMs: Long,
        recognizeMs: Long,
        faceCount: Int,
        permitWaitMs: Long = 0,
        queueWaitMs: Long = 0,
        inferMs: Long = 0,
        now: Long = System.nanoTime() / 1_000_000,
    ) {
        synchronized(this) {
            e2eWindow[head] = e2eMs
            head = (head + 1) % windowSize
            if (filled < windowSize) filled++

            frameTimes.addLast(now)
            while (frameTimes.isNotEmpty() && now - frameTimes.first() > 1000) {
                frameTimes.removeFirst()
            }
            lastDetectMs = detectMs
            lastLivenessMs = livenessMs
            lastRecognizeMs = recognizeMs
            lastFaceCount = faceCount
            lastPermitWaitMs = permitWaitMs
            lastQueueWaitMs = queueWaitMs
            lastInferMs = inferMs
        }
    }

    fun snapshot(): MetricsSnapshot = synchronized(this) {
        val p50: Long
        val p95: Long
        if (filled == 0) {
            p50 = 0; p95 = 0
        } else {
            val sorted = e2eWindow.copyOf(filled)
            sorted.sort()
            p50 = sorted[((filled - 1) * 0.50).toInt()]
            p95 = sorted[((filled - 1) * 0.95).toInt()]
        }
        MetricsSnapshot(
            analysisFps = frameTimes.size.toFloat(),
            faceCount = lastFaceCount,
            detectMs = lastDetectMs,
            livenessMs = lastLivenessMs,
            recognizeMs = lastRecognizeMs,
            e2eP50 = p50,
            e2eP95 = p95,
            permitWaitMs = lastPermitWaitMs,
            queueWaitMs = lastQueueWaitMs,
            inferMs = lastInferMs,
        )
    }

    fun reset() = synchronized(this) {
        head = 0
        filled = 0
        frameTimes.clear()
        lastDetectMs = 0
        lastLivenessMs = 0
        lastRecognizeMs = 0
        lastFaceCount = 0
        lastPermitWaitMs = 0
        lastQueueWaitMs = 0
        lastInferMs = 0
    }
}

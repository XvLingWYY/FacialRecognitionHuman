package com.example.facialrecognitionhuman.ipc

import android.graphics.Bitmap
import android.graphics.RectF
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import com.example.facialrecognitionhuman.ml.FaceInference
import com.example.facialrecognitionhuman.ml.FacePipeline
import com.example.facialrecognitionhuman.ml.StageTiming
import java.io.ByteArrayOutputStream

/**
 * 推理后端抽象。单进程直接调 pipeline，双进程走 Binder，
 * [FaceAnalyzer] 只认这个接口，切换不用改相机代码。
 */
interface FrameProcessor {
    val label: String
    fun process(
        rotated: Bitmap,
        seq: Long,
        templates: List<FaceTemplate>,
        timing: StageTiming,
    ): List<FaceInference>

    /** 最近一帧最大脸的特征向量，注册用。 */
    fun lastEmbedding(): FloatArray?
}

class LocalFrameProcessor(private val pipeline: FacePipeline) : FrameProcessor {
    override val label: String = "单进程"
    override fun process(
        rotated: Bitmap,
        seq: Long,
        templates: List<FaceTemplate>,
        timing: StageTiming,
    ): List<FaceInference> = pipeline.analyze(rotated, templates, timing)

    override fun lastEmbedding(): FloatArray? = pipeline.lastLargestEmbedding
}

/**
 * 双进程路径：把帧压成 JPEG 再走 Binder。
 *
 * 为什么不传整幅 RGBA：640x480 RGBA 是 1.2MB，超过 Binder 的 1MB 事务上限会抛
 * TransactionTooLargeException。JPEG q70 约 40KB，代价是压缩时间 —— 这个代价
 * 正好可以拿来做"跨进程传输数据"的优化讨论。
 */
class RemoteFrameProcessor(private val client: InferenceClient) : FrameProcessor {

    override val label: String = "双进程"

    override fun process(
        rotated: Bitmap,
        seq: Long,
        templates: List<FaceTemplate>,
        timing: StageTiming,
    ): List<FaceInference> {
        client.syncTemplates(templates)

        val jpeg = ByteArrayOutputStream(64 * 1024).use { stream ->
            rotated.compress(Bitmap.CompressFormat.JPEG, 70, stream)
            stream.toByteArray()
        }
        val reply = client.infer(jpeg, rotated.width, rotated.height, 0, seq)
            ?: return emptyList()

        // 服务端活着但这一帧失败（解码/推理异常）：错误码已在客户端计数，
        // 这里只需保证不把空结果当"画面里没人脸"混过去 —— 两者在抽屉里分开显示。
        if (reply.errorCode != FaceReply.OK) return emptyList()

        timing.detect = reply.detectMs
        timing.live = reply.liveMs
        timing.recognize = reply.recognizeMs

        val w = rotated.width.toFloat().coerceAtLeast(1f)
        val h = rotated.height.toFloat().coerceAtLeast(1f)
        // faces / landmarks 在反序列化后都可能是 null（异常路径或版本不匹配），
        // 直接索引会整帧崩掉，这里先过滤掉不完整的回包
        return (reply.faces ?: emptyArray())
            .filter { it != null && (it.landmarks?.size ?: 0) >= 10 }
            .map { p ->
                val lm = p.landmarks!!
                FaceInference(
                    box = RectF(p.left * w, p.top * h, p.right * w, p.bottom * h),
                    landmarks = FloatArray(10) {
                        if (it % 2 == 0) lm[it] * w else lm[it] * h
                    },
                detectScore = p.detectScore,
                aligned = null,
                embedding = null,
                liveScore = p.liveScore,
                name = p.name,
                similarity = p.similarity,
            )
        }
    }

    override fun lastEmbedding(): FloatArray? = client.lastEmbedding()
}

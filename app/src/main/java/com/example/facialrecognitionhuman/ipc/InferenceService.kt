package com.example.facialrecognitionhuman.ipc

import android.app.Service
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.IBinder
import android.os.Process
import android.os.SystemClock
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import com.example.facialrecognitionhuman.ml.FacePipeline
import com.example.facialrecognitionhuman.ml.ModelAssets
import com.example.facialrecognitionhuman.ml.StageTiming

/**
 * 独立推理进程（android:process=":inference"）。
 *
 * 三个 ONNX session 全在这个进程里，主进程一行模型代码都不跑 ——
 * 这样才有"主进程 / 推理进程"的真实对比，也能演示推理进程被杀掉后主进程的表现。
 */
class InferenceService : Service() {

    private lateinit var pipeline: FacePipeline

    @Volatile
    private var templates: List<FaceTemplate> = emptyList()

    private val binder = object : IFaceInference.Stub() {

        override fun infer(
            jpeg: ByteArray?,
            width: Int,
            height: Int,
            rotation: Int,
            seq: Long,
            clientSendMs: Long,
        ): FaceReply {
            val recvMs = SystemClock.elapsedRealtime()
            val reply = FaceReply()
            reply.requestId = seq
            reply.serverPid = Process.myPid()
            reply.clientSendMs = clientSendMs
            reply.serverRecvMs = recvMs

            if (jpeg == null || jpeg.isEmpty()) {
                reply.errorCode = FaceReply.ERR_DECODE
                reply.errorMessage = "空帧"
                return reply
            }

            val begin = SystemClock.elapsedRealtime()
            val bitmap: Bitmap = try {
                BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size)
                    ?: run {
                        reply.errorCode = FaceReply.ERR_DECODE
                        reply.errorMessage = "JPEG 解码返回 null"
                        return reply
                    }
            } catch (t: Throwable) {
                reply.errorCode = FaceReply.ERR_DECODE
                reply.errorMessage = t.javaClass.simpleName
                return reply
            }

            return try {
                val timing = StageTiming()
                val results = pipeline.analyze(bitmap, templates, timing)

                val w = bitmap.width.toFloat().coerceAtLeast(1f)
                val h = bitmap.height.toFloat().coerceAtLeast(1f)
                reply.faces = Array(results.size) { i ->
                    val f = results[i]
                    FaceParcel().apply {
                        left = f.box.left / w
                        top = f.box.top / h
                        right = f.box.right / w
                        bottom = f.box.bottom / h
                        landmarks = FloatArray(10) {
                            if (it % 2 == 0) f.landmarks[it] / w else f.landmarks[it] / h
                        }
                        detectScore = f.detectScore
                        liveScore = f.liveScore
                        name = f.name
                        similarity = f.similarity
                    }
                }
                reply.detectMs = timing.detect
                reply.liveMs = timing.live
                reply.recognizeMs = timing.recognize
                // 随本次应答回传面积最大那张脸的特征，注册时直接用这一帧的值
                val largest = results.maxByOrNull { it.box.width() * it.box.height() }
                reply.largestEmbedding = largest?.embedding
                reply.serverElapsedMs = SystemClock.elapsedRealtime() - begin
                reply
            } catch (t: Throwable) {
                reply.errorCode = FaceReply.ERR_INFER
                reply.errorMessage = t.javaClass.simpleName
                reply.serverElapsedMs = SystemClock.elapsedRealtime() - begin
                reply
            } finally {
                runCatching { bitmap.recycle() }
            }
        }

        override fun updateTemplates(names: Array<String>?, embeddings: FloatArray?, dims: IntArray?) {
            if (names == null || embeddings == null || dims == null) {
                templates = emptyList()
                return
            }
            val list = ArrayList<FaceTemplate>(names.size)
            var offset = 0
            for (i in names.indices) {
                val d = dims.getOrElse(i) { 0 }
                if (d <= 0 || offset + d > embeddings.size) {
                    offset += d
                    continue
                }
                val vec = ArrayList<Float>(d)
                for (k in 0 until d) vec.add(embeddings[offset + k])
                list.add(FaceTemplate(name = names[i], embedding = vec))
                offset += d
            }
            templates = list
        }

        override fun serverPid(): Int = Process.myPid()

        override fun killSelf() {
            // 故障演练：模拟推理进程被系统回收 / 崩溃
            Process.killProcess(Process.myPid())
        }
    }

    override fun onCreate() {
        super.onCreate()
        // session 初始化约 1 秒，放在 bind 之前完成；bindService 本身是异步的，不会卡 UI
        pipeline = ModelAssets.buildPipeline(this)
    }

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onDestroy() {
        runCatching { pipeline.close() }
        super.onDestroy()
    }
}

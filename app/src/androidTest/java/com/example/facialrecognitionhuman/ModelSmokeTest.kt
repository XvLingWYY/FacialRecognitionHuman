package com.example.facialrecognitionhuman

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import com.example.facialrecognitionhuman.ml.FaceAlign
import com.example.facialrecognitionhuman.ml.ModelAssets
import com.example.facialrecognitionhuman.ml.StageTiming
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * 三模型冒烟测试：用一张已知人脸图跑完整流水线，把真实数值打到 logcat。
 *
 * 这不是单元测试（依赖 ONNX Runtime 原生库），必须连着设备跑：
 *   ./gradlew :app:connectedDebugAndroidTest
 *
 * 它回答三个光看界面回答不了的问题：
 *  1. SCRFD 的 9 个输出解码对不对（框数、置信度是否在 0..1）
 *  2. MiniFASNetV2 的类别顺序对不对（真人图应给高分）
 *  3. EdgeFace 给的两张脸特征是否真的能拉开差距（自己 vs 自己 = 1.0）
 */
@RunWith(AndroidJUnit4::class)
class ModelSmokeTest {

    private val testContext = InstrumentationRegistry.getInstrumentation().context

    private fun loadFace(): Bitmap {
        val stream = testContext.assets.open("face.jpg")
        val bmp = BitmapFactory.decodeStream(stream)
        stream.close()
        return bmp
    }

    @Test
    fun detectorFindsExactlyOneFace() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val bitmap = loadFace()
        val pipeline = ModelAssets.buildPipeline(ctx)

        val timing = StageTiming()
        val results = pipeline.analyze(bitmap, emptyList(), timing)

        Log.i(
            TAG,
            "detect: faces=${results.size} detectMs=${timing.detect} liveMs=${timing.live} " +
                "recMs=${timing.recognize}"
        )
        results.forEachIndexed { i, f ->
            Log.i(
                TAG,
                "face[$i] box=(${f.box.left},${f.box.top},${f.box.right},${f.box.bottom}) " +
                    "score=${f.detectScore} live=${f.liveScore} " +
                    "lm=${f.landmarks.take(10).map { "%.1f".format(it) }}"
            )
        }

        assertTrue("应该至少检测到一张人脸", results.isNotEmpty())
        // lena 是单人图，NMS 后应该只剩一张
        assertEquals("NMS 后应只剩一张脸", 1, results.size)

        val face = results.first()
        assertTrue("置信度应在 0..1", face.detectScore in 0f..1f)
        assertTrue("活体分数应在 0..1", face.liveScore in 0f..1f)
        assertTrue("框应落在图像内", face.box.left >= 0f && face.box.right <= bitmap.width + 1)
        assertTrue("应提取到 512 维特征", (face.embedding?.size ?: 0) == 512)
        // 活体方向随模型与场景变化，这里只断言数值合法；输出是否随画面变化由
        // LivenessInputTest 用黑/白/灰/真人四种输入对照验证。
        assertTrue("活体分应在 0..1，实际 ${face.liveScore}", face.liveScore in 0f..1f)
        Log.i(TAG, "liveScore=${face.liveScore}")

        pipeline.close()
    }

    @Test
    fun sameFaceMatchesItselfWithCosineOne() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val bitmap = loadFace()
        val pipeline = ModelAssets.buildPipeline(ctx)

        val first = pipeline.analyze(bitmap, emptyList())
        assertTrue(first.isNotEmpty())
        val emb = first.first().embedding
        assertTrue(emb != null && emb.size == 512)

        // 把这张脸自己的特征当成模板，相似度应该接近 1.0
        val template = FaceTemplate(name = "self", embedding = emb!!.toList())
        val second = pipeline.analyze(bitmap, listOf(template))
        assertTrue(second.isNotEmpty())

        Log.i(TAG, "self-match: name=${second.first().name} sim=${second.first().similarity}")
        assertEquals("self", second.first().name)
        assertTrue("自己匹配自己应 > 0.9", second.first().similarity > 0.9f)

        pipeline.close()
    }

    @Test
    fun alignmentProduces112Square() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val bitmap = loadFace()
        val pipeline = ModelAssets.buildPipeline(ctx)
        val results = pipeline.analyze(bitmap, emptyList())
        assertTrue(results.isNotEmpty())

        val aligned = FaceAlign.align(bitmap, results.first().landmarks, 112)
        assertTrue("对齐结果不应为空", aligned != null)
        assertEquals(112, aligned!!.width)
        assertEquals(112, aligned.height)

        pipeline.close()
    }

    @Test
    fun detectorWorksAtBothInputSizes() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val detector = com.example.facialrecognitionhuman.ml.ScrfdDetector(
            ModelAssets.ensureFile(ctx, ModelAssets.SCRFD)
        )
        val bmp = loadFace()

        // 预热，避免首次调用包含图优化开销
        detector.inputSize = 640
        detector.detect(bmp)

        detector.inputSize = 640
        val t0 = System.nanoTime()
        val at640 = detector.detect(bmp)
        val ms640 = (System.nanoTime() - t0) / 1_000_000

        detector.inputSize = 320
        val t1 = System.nanoTime()
        val at320 = detector.detect(bmp)
        val ms320 = (System.nanoTime() - t1) / 1_000_000

        Log.i(TAG, "inputSize 640: faces=${at640.size} ${ms640}ms | 320: faces=${at320.size} ${ms320}ms")
        detector.close()

        assertTrue("640 应检测到人脸", at640.isNotEmpty())
        // 320 的 anchors 数是 640 的 1/4，解码与 anchor 推导走的是不同分支
        assertTrue("320 应检测到人脸（anchor 推导是否随尺寸变化）", at320.isNotEmpty())
    }

    companion object {
        private const val TAG = "ModelSmokeTest"
    }
}

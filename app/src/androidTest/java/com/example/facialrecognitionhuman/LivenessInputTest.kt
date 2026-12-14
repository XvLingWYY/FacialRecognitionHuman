package com.example.facialrecognitionhuman

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.facialrecognitionhuman.ml.FaceAlign
import com.example.facialrecognitionhuman.ml.LivenessDetector
import com.example.facialrecognitionhuman.ml.ModelAssets
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * 活体输入诊断：如果模型对所有输入都给同一个答案，说明张量没进模型，
 * 这时候纠结阈值和类别索引都是白费。
 *
 * 判据：
 *  - 黑图 / 白图 / 真人脸 三者的 softmax 若完全一致 → 输入管线断了
 *  - 三者的张量采样值若完全相同 → 像素拷贝断了
 */
@RunWith(AndroidJUnit4::class)
class LivenessInputTest {

    private val testContext = InstrumentationRegistry.getInstrumentation().context
    private val targetContext = InstrumentationRegistry.getInstrumentation().targetContext

    private fun face(): Bitmap {
        val stream = testContext.assets.open("face.jpg")
        val bmp = BitmapFactory.decodeStream(stream)
        stream.close()
        return bmp
    }

    @Test
    fun differentInputsMustProduceDifferentOutputs() {
        val modelFile = ModelAssets.ensureFile(targetContext, ModelAssets.MINIFAS)
        val f = java.io.File(modelFile)
        Log.i(TAG, "model path=$modelFile exists=${f.exists()} length=${f.length()}")
        val detector = LivenessDetector(modelFile)

        val black = Bitmap.createBitmap(80, 80, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.BLACK)
        }
        val white = Bitmap.createBitmap(80, 80, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.WHITE)
        }
        val gray = Bitmap.createBitmap(80, 80, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(128, 128, 128))
        }

        // 从真人图里按 2.7 倍裁剪出活体模型的输入
        val src = face()
        val box = android.graphics.RectF(207f, 186f, 356f, 392f)
        val crop = FaceAlign.cropSquare(src, box, 2.7f, 80)
        // 记录裁剪图的亮度，确认不是全黑
        var sum = 0L
        val px = IntArray(80 * 80)
        crop.getPixels(px, 0, 80, 0, 0, 80, 80)
        for (p in px) {
            sum += (Color.red(p) + Color.green(p) + Color.blue(p)) / 3
        }
        val meanLuma = sum / px.size

        val cases = listOf("black" to black, "white" to white, "gray" to gray, "crop" to crop)
        val results = ArrayList<Pair<String, String>>()
        for ((name, bmp) in cases) {
            val sample = detector.debugTensorSample(bmp)
            val score = detector.liveScore(bmp)
            val sm = detector.lastSoftmax
            val line = "%-5s tensor=[%.3f, %.3f, %.3f, %.3f, %.3f] softmax=[%.4f, %.4f, %.4f] score=%.4f"
                .format(
                    name, sample[0], sample[1], sample[2], sample[3], sample[4],
                    sm[0], sm[1], sm[2], score
                )
            Log.i(TAG, line)
            results.add(name to "%.6f/%.6f/%.6f".format(sm[0], sm[1], sm[2]))
        }
        Log.i(TAG, "crop meanLuma=$meanLuma")

        // ---- 通道序对照：生产路径是 BGR（官方 cv2 通路），RGB 只作反例 ----
        val prodScore = detector.liveScore(crop, bgr = true)
        val prodSoft = detector.lastSoftmax.copyOf()
        val rgbScore = detector.liveScore(crop, bgr = false)
        val rgbSoft = detector.lastSoftmax.copyOf()
        Log.i(
            TAG,
            "通道序 BGR(生产): score=%.4f softmax=[%.4f, %.4f, %.4f]".format(
                prodScore, prodSoft[0], prodSoft[1], prodSoft[2]
            )
        )
        Log.i(
            TAG,
            "通道序 RGB(反例): score=%.4f softmax=[%.4f, %.4f, %.4f]".format(
                rgbScore, rgbSoft[0], rgbSoft[1], rgbSoft[2]
            )
        )

        // 真人裁剪图不能是全黑
        assertTrue("裁剪图平均亮度 $meanLuma，可能根本没画上内容", meanLuma > 10)

        // 黑图与白图的输出必须有区别，否则张量没进模型
        assertTrue(
            "黑图和白图输出完全一致，说明输入没有传进模型",
            results[0].second != results[1].second
        )

        // 钉住 realClassIndex：face.jpg 是数字图，必须在"真人"类上拿不到高分。
        // 把 realClassIndex 误设成 1（该图在 1 上是 0.87）时这条会立刻失败。
        assertTrue(
            "数字人脸图在 realClassIndex=${detector.realClassIndex} 上得到 $prodScore，" +
                "应远低于活体阈值 0.5 —— 检查类别索引与通道序是否被改动",
            prodScore < 0.5f
        )

        detector.close()
    }

    companion object {
        private const val TAG = "LivenessInputTest"
    }
}

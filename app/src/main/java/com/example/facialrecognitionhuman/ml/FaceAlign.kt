package com.example.facialrecognitionhuman.ml

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import kotlin.math.max

/**
 * 人脸对齐与裁剪工具。
 *
 * 对齐用 ArcFace 的 5 点标准模板做相似变换（旋转 + 等比缩放 + 平移），
 * 这是识别模型能正常工作的前提，也是要求里"基于关键点完成人脸对齐"的落点。
 */
object FaceAlign {

    /** ArcFace 112x112 五点模板：左眼、右眼、鼻尖、左嘴角、右嘴角。 */
    private val dstPoints = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f,
    )

    private const val COUNT = 5

    /**
     * 用 5 点求 src->dst 的相似变换矩阵（最小二乘）：
     *   x' = a*x - b*y + tx
     *   y' = b*x + a*y + ty
     */
    fun similarityMatrix(src: FloatArray): Matrix? {
        if (src.size < COUNT * 2) return null

        var mx = 0f; var my = 0f; var dx = 0f; var dy = 0f
        for (i in 0 until COUNT) {
            mx += src[i * 2]; my += src[i * 2 + 1]
            dx += dstPoints[i * 2]; dy += dstPoints[i * 2 + 1]
        }
        mx /= COUNT; my /= COUNT; dx /= COUNT; dy /= COUNT

        var sxx = 0f; var sxy = 0f; var den = 0f
        for (i in 0 until COUNT) {
            val x = src[i * 2] - mx
            val y = src[i * 2 + 1] - my
            val xd = dstPoints[i * 2] - dx
            val yd = dstPoints[i * 2 + 1] - dy
            sxx += x * xd + y * yd
            sxy += x * yd - y * xd
            den += x * x + y * y
        }
        if (den < 1e-6f) return null

        val a = sxx / den
        val b = sxy / den
        val tx = dx - (a * mx - b * my)
        val ty = dy - (b * mx + a * my)

        return Matrix().apply {
            setValues(
                floatArrayOf(
                    a, -b, tx,
                    b, a, ty,
                    0f, 0f, 1f,
                )
            )
        }
    }

    /** 按 5 点把原图对齐成 112x112。 */
    fun align(src: Bitmap, landmarks: FloatArray, outSize: Int = 112): Bitmap? {
        val matrix = similarityMatrix(landmarks) ?: return null
        return runCatching {
            Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
                .let { if (it.width == outSize && it.height == outSize) it else scale(it, outSize) }
        }.getOrNull()
    }

    fun scale(src: Bitmap, size: Int): Bitmap {
        val out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        Canvas(out).drawBitmap(
            src,
            Rect(0, 0, src.width, src.height),
            RectF(0f, 0f, size.toFloat(), size.toFloat()),
            Paint(Paint.FILTER_BITMAP_FLAG),
        )
        return out
    }

    /**
     * 按框中心裁一块正方形并缩放。活体模型要求人脸约占输入的一半，
     * 所以裁剪边长取框长边的 [expand] 倍（原版 Silent-Face 用 2.7）。
     *
     * 超出图像部分填黑，不缩小裁剪范围 —— 一旦把范围 clamp 到图内，
     * 人脸的占比就变了，活体模型会直接判为攻击。
     */
    fun cropSquare(src: Bitmap, box: RectF, expand: Float, outSize: Int): Bitmap {
        val cx = box.centerX()
        val cy = box.centerY()
        val side = max(box.width(), box.height()) * expand
        if (side <= 1f) return Bitmap.createBitmap(outSize, outSize, Bitmap.Config.ARGB_8888)

        val scale = outSize / side
        val originX = cx - side / 2f
        val originY = cy - side / 2f

        val out = Bitmap.createBitmap(outSize, outSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(0xFF000000.toInt())
        val matrix = Matrix().apply {
            setValues(
                floatArrayOf(
                    scale, 0f, -originX * scale,
                    0f, scale, -originY * scale,
                    0f, 0f, 1f,
                )
            )
        }
        canvas.drawBitmap(src, matrix, Paint(Paint.FILTER_BITMAP_FLAG))
        return out
    }
}

package com.example.facialrecognitionhuman.core

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import kotlin.math.max
import kotlin.math.min

/**
 * 坐标映射。这块是"预览画框"最容易错的地方，集中放一个文件里。
 *
 * 三层坐标：
 *  1. buffer 坐标：ImageProxy 原始像素，横屏尺寸（如 1280x720）
 *  2. 正向归一化坐标：按 rotation 旋转到竖屏方向后再除以尺寸，范围 0..1
 *  3. View 坐标：PreviewView 按 FILL_CENTER 裁剪放大后的像素
 */
object FaceGeometry {

    /** 旋转后的正向图像尺寸。 */
    fun rotatedSize(imageWidth: Int, imageHeight: Int, rotation: Int): Pair<Float, Float> =
        if (rotation % 180 == 0) {
            imageWidth.toFloat() to imageHeight.toFloat()
        } else {
            imageHeight.toFloat() to imageWidth.toFloat()
        }

    /** buffer 像素点 -> 正向图像像素点。 */
    private fun rotatePoint(x: Float, y: Float, w: Float, h: Float, rotation: Int): Offset =
        when (rotation) {
            90 -> Offset(h - y, x)
            180 -> Offset(w - x, h - y)
            270 -> Offset(y, w - x)
            else -> Offset(x, y)
        }

    /**
     * buffer 矩形 -> 正向归一化矩形。
     * mirror 为 true 时在 X 方向翻转（前摄预览是镜像的，框必须跟着翻）。
     */
    fun bufferRectToNormalized(
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        imageWidth: Int,
        imageHeight: Int,
        rotation: Int,
        mirror: Boolean,
    ): Rect {
        val w = imageWidth.toFloat()
        val h = imageHeight.toFloat()
        val rotW: Float
        val rotH: Float
        if (rotation % 180 == 0) {
            rotW = w; rotH = h
        } else {
            rotW = h; rotH = w
        }

        val p1 = rotatePoint(left, top, w, h, rotation)
        val p2 = rotatePoint(right, bottom, w, h, rotation)

        var nx1 = min(p1.x, p2.x) / rotW
        var nx2 = max(p1.x, p2.x) / rotW
        val ny1 = min(p1.y, p2.y) / rotH
        val ny2 = max(p1.y, p2.y) / rotH

        if (mirror) {
            val a = 1f - nx2
            val b = 1f - nx1
            nx1 = a
            nx2 = b
        }
        return Rect(
            left = nx1.coerceIn(0f, 1f),
            top = ny1.coerceIn(0f, 1f),
            right = nx2.coerceIn(0f, 1f),
            bottom = ny2.coerceIn(0f, 1f),
        )
    }

    /**
     * 正向图像素矩形 -> 正向归一化矩形（含镜像翻转）。
     * 检测是直接在旋转后的图上跑的，所以走这条捷径，不必再回 buffer 坐标。
     */
    fun rotatedRectToNormalized(
        rect: android.graphics.RectF,
        rotatedWidth: Int,
        rotatedHeight: Int,
        mirror: Boolean,
    ): Rect {
        val rw = rotatedWidth.toFloat().coerceAtLeast(1f)
        val rh = rotatedHeight.toFloat().coerceAtLeast(1f)
        var nx1 = (rect.left / rw).coerceIn(0f, 1f)
        var nx2 = (rect.right / rw).coerceIn(0f, 1f)
        val ny1 = (rect.top / rh).coerceIn(0f, 1f)
        val ny2 = (rect.bottom / rh).coerceIn(0f, 1f)
        if (mirror) {
            val a = 1f - nx2
            val b = 1f - nx1
            nx1 = a
            nx2 = b
        }
        return Rect(nx1, ny1, nx2, ny2)
    }

    fun rotatedPointToNormalized(
        x: Float,
        y: Float,
        rotatedWidth: Int,
        rotatedHeight: Int,
        mirror: Boolean,
    ): Offset {
        val rw = rotatedWidth.toFloat().coerceAtLeast(1f)
        val rh = rotatedHeight.toFloat().coerceAtLeast(1f)
        var nx = (x / rw).coerceIn(0f, 1f)
        val ny = (y / rh).coerceIn(0f, 1f)
        if (mirror) nx = 1f - nx
        return Offset(nx, ny)
    }

    /** 同一套逻辑作用于点，用于关键点。 */
    fun bufferPointToNormalized(
        x: Float,
        y: Float,
        imageWidth: Int,
        imageHeight: Int,
        rotation: Int,
        mirror: Boolean,
    ): Offset {
        val w = imageWidth.toFloat()
        val h = imageHeight.toFloat()
        val rotW: Float
        val rotH: Float
        if (rotation % 180 == 0) {
            rotW = w; rotH = h
        } else {
            rotW = h; rotH = w
        }
        val p = rotatePoint(x, y, w, h, rotation)
        var nx = p.x / rotW
        val ny = p.y / rotH
        if (mirror) nx = 1f - nx
        return Offset(nx.coerceIn(0f, 1f), ny.coerceIn(0f, 1f))
    }

    /**
     * 正向归一化矩形 -> View 像素矩形。
     * PreviewView 默认 FILL_CENTER：按较大缩放比铺满，多出来的部分裁掉并居中。
     */
    fun normalizedToView(
        norm: Rect,
        imageWidth: Int,
        imageHeight: Int,
        rotation: Int,
        viewWidth: Float,
        viewHeight: Float,
    ): Rect {
        if (viewWidth <= 0f || viewHeight <= 0f || imageWidth <= 0 || imageHeight <= 0) return Rect.Zero
        val (rotW, rotH) = rotatedSize(imageWidth, imageHeight, rotation)
        val scale = max(viewWidth / rotW, viewHeight / rotH)
        val dx = (viewWidth - rotW * scale) / 2f
        val dy = (viewHeight - rotH * scale) / 2f
        return Rect(
            left = norm.left * rotW * scale + dx,
            top = norm.top * rotH * scale + dy,
            right = norm.right * rotW * scale + dx,
            bottom = norm.bottom * rotH * scale + dy,
        )
    }

    fun normalizedPointToView(
        norm: Offset,
        imageWidth: Int,
        imageHeight: Int,
        rotation: Int,
        viewWidth: Float,
        viewHeight: Float,
    ): Offset {
        val (rotW, rotH) = rotatedSize(imageWidth, imageHeight, rotation)
        val scale = max(viewWidth / rotW, viewHeight / rotH)
        val dx = (viewWidth - rotW * scale) / 2f
        val dy = (viewHeight - rotH * scale) / 2f
        return Offset(norm.x * rotW * scale + dx, norm.y * rotH * scale + dy)
    }
}

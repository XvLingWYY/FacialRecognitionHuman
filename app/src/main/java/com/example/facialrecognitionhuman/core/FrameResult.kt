package com.example.facialrecognitionhuman.core

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect

/**
 * 一帧内单张人脸的全部结果。
 * 所有坐标都是"正向图像归一化坐标"，范围 0..1，与 View 尺寸无关 ——
 * 这样旋转屏幕、Activity 重建都不会让框错位。
 */
data class FaceHit(
    val trackId: Int,
    val box: Rect,
    val landmarks: List<Offset> = emptyList(),
    val detectScore: Float = 0f,
    /** null 表示未匹配到任何模板，即"未知" */
    val name: String? = null,
    val similarity: Float = 0f,
    val livenessOk: Boolean = false,
    val livenessScore: Float = 0f,
)

/**
 * 一帧的完整结果，UI 只订阅它。
 * 性能字段单位均为毫秒，由分析线程填好，UI 不重新测量。
 */
data class FrameResult(
    val seq: Long = 0,
    val faces: List<FaceHit> = emptyList(),
    /** ImageProxy 原始尺寸（未旋转） */
    val imageWidth: Int = 0,
    val imageHeight: Int = 0,
    /** 顺时针旋转角度，0/90/180/270 */
    val rotation: Int = 0,
    /** 预览是否做前摄镜像 */
    val mirror: Boolean = true,
    val detectMs: Long = 0,
    val livenessMs: Long = 0,
    val recognizeMs: Long = 0,
    val e2eMs: Long = 0,
    /** 帧到达到拿到 Semaphore 许可的等待 */
    val permitWaitMs: Long = 0,
    /** 许可到 worker 线程真正开始处理的排队等待 */
    val queueWaitMs: Long = 0,
    /** 推理本体耗时（不含排队与拷贝） */
    val inferMs: Long = 0,
    /** 本帧面积最大那张脸的特征向量，注册时直接用本帧的值，不取"最近一次"共享槽位 */
    val largestEmbedding: FloatArray? = null,
    /** 本帧面积最大那张脸的活体 softmax，调试抽屉展示 */
    val livenessSoftmax: FloatArray? = null,
)

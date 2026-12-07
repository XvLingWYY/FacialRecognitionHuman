package com.example.facialrecognitionhuman.data.model

import kotlinx.serialization.Serializable
import java.util.UUID

/**
 * 一条人脸模板。
 * embedding 预留给 EdgeFace 特征向量（512 维），未接模型时为空列表。
 */
@Serializable
data class FaceTemplate(
    val id: String = UUID.randomUUID().toString(),
    val name: String,
    val embedding: List<Float> = emptyList(),
    val createdAt: Long = System.currentTimeMillis()
)

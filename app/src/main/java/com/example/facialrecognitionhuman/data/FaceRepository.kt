package com.example.facialrecognitionhuman.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.json.Json

private val Context.faceDataStore: DataStore<Preferences> by preferencesDataStore(name = "face_templates")

/**
 * 人脸模板仓库。整表以一段 JSON 存在单个 Preferences key 里。
 *
 * 注意两点：
 * 1. DataStore 对同一文件只允许一个实例，所以这里必须是单例；
 * 2. 增删都在 edit{} 内部基于盘上当前值做读改写，避免并发覆盖。
 *
 * 识别侧通过 [templates] 订阅最新快照，删除后立即失效，不要另存静态 list。
 */
class FaceRepository private constructor(private val context: Context) {

    private val json = Json { ignoreUnknownKeys = true }
    private val listSerializer = ListSerializer(FaceTemplate.serializer())
    private val key = stringPreferencesKey("templates_json")

    private val _templates = MutableStateFlow<List<FaceTemplate>>(emptyList())
    val templates: StateFlow<List<FaceTemplate>> = _templates.asStateFlow()

    /** 进程启动时读一次，之后靠 StateFlow 传播。 */
    suspend fun load() {
        val prefs = context.faceDataStore.data.first()
        _templates.value = decode(prefs[key])
    }

    /**
     * 写入一条模板。
     *
     * 按 **id 或 name** 去重：name 是身份标识，同名视为同一人重新录入。
     * 只按 id 去重是错的 —— FaceTemplate 的 id 每次注册都新生成 UUID，
     * 同名再注册会变成两条记录，而界面上提示的是"已覆盖"。
     */
    suspend fun upsert(template: FaceTemplate) {
        context.faceDataStore.edit { prefs ->
            val next = decode(prefs[key])
                .filterNot { it.id == template.id || it.name == template.name }
                .plus(template)
            prefs[key] = json.encodeToString(listSerializer, next)
            publish(next)
        }
    }

    suspend fun remove(id: String) {
        context.faceDataStore.edit { prefs ->
            val next = decode(prefs[key]).filterNot { it.id == id }
            prefs[key] = json.encodeToString(listSerializer, next)
            publish(next)
        }
    }

    suspend fun removeByName(name: String) {
        context.faceDataStore.edit { prefs ->
            val next = decode(prefs[key]).filterNot { it.name == name }
            prefs[key] = json.encodeToString(listSerializer, next)
            publish(next)
        }
    }

    suspend fun clear() {
        context.faceDataStore.edit { prefs ->
            prefs[key] = json.encodeToString(listSerializer, emptyList())
            publish(emptyList())
        }
    }

    fun findByName(name: String): FaceTemplate? =
        _templates.value.firstOrNull { it.name == name }

    private fun publish(next: List<FaceTemplate>) {
        _templates.value = next
    }

    private fun decode(raw: String?): List<FaceTemplate> {
        if (raw.isNullOrBlank()) return emptyList()
        return runCatching { json.decodeFromString(listSerializer, raw) }.getOrElse { emptyList() }
    }

    companion object {
        @Volatile
        private var instance: FaceRepository? = null

        fun get(context: Context): FaceRepository =
            instance ?: synchronized(this) {
                instance ?: FaceRepository(context.applicationContext).also { instance = it }
            }
    }
}

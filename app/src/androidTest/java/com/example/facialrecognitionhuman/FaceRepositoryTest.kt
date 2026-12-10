package com.example.facialrecognitionhuman

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.facialrecognitionhuman.data.FaceRepository
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith

/**
 * 模板库写入语义。
 *
 * 曾经的真实 bug：FaceTemplate.id 每次注册都是新 UUID，而 upsert 只按 id 去重，
 * 于是同名注册两次会在库里留下两条同名记录，界面上却提示"已覆盖"。
 * 这里把它钉住。
 */
@RunWith(AndroidJUnit4::class)
class FaceRepositoryTest {

    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    private fun embedding(seed: Float) = List(512) { seed }

    @Test
    fun sameNameOverwritesInsteadOfDuplicating() = runBlocking {
        val repo = FaceRepository.get(context)
        repo.clear()

        repo.upsert(FaceTemplate(name = "张三", embedding = embedding(0.1f)))
        repo.upsert(FaceTemplate(name = "张三", embedding = embedding(0.2f)))

        val list = repo.templates.value
        assertEquals("同名注册应只剩一条", 1, list.size)
        assertEquals("应保留后写入的那条", 0.2f, list[0].embedding[0], 0.0001f)
    }

    @Test
    fun differentNamesCoexist() = runBlocking {
        val repo = FaceRepository.get(context)
        repo.clear()

        repo.upsert(FaceTemplate(name = "甲", embedding = embedding(0.1f)))
        repo.upsert(FaceTemplate(name = "乙", embedding = embedding(0.3f)))

        assertEquals("不同名字应共存", 2, repo.templates.value.size)
        repo.clear()
    }
}

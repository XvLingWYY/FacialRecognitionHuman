package com.example.facialrecognitionhuman.core

import androidx.compose.ui.geometry.Offset
import kotlin.math.abs

/**
 * 极简框跟踪：用上一帧的框中心做就近匹配，给每张脸一个稳定的 trackId。
 *
 * 只解决一个问题：多张脸同时出现在画面里时，每张脸的活体防抖状态不能串。
 * 不引入卡尔曼/IOU 跟踪 —— 这个精度够用，代码 30 行。
 */
class BoxTracker(private val maxDistance: Float = 0.25f) {

    private var prevCenters: List<Offset> = emptyList()
    private var prevIds: List<Int> = emptyList()
    private var nextId = 0

    fun assign(centers: List<Offset>): List<Int> {
        if (centers.isEmpty()) {
            prevCenters = emptyList()
            prevIds = emptyList()
            return emptyList()
        }

        val result = IntArray(centers.size) { -1 }
        val usedPrev = BooleanArray(prevCenters.size)

        val pairs = ArrayList<Pair<Int, Int>>(centers.size * prevCenters.size)
        for (i in centers.indices) {
            for (j in prevCenters.indices) {
                if (abs(centers[i].x - prevCenters[j].x) + abs(centers[i].y - prevCenters[j].y) <= maxDistance) {
                    pairs += i to j
                }
            }
        }
        pairs.sortBy { (i, j) -> (centers[i] - prevCenters[j]).getDistance() }

        for ((i, j) in pairs) {
            if (result[i] != -1 || usedPrev[j]) continue
            result[i] = prevIds[j]
            usedPrev[j] = true
        }

        for (i in result.indices) {
            if (result[i] == -1) result[i] = nextId++
        }

        prevCenters = centers
        prevIds = result.toList()
        return result.toList()
    }
}

/**
 * 活体标签防抖：连续 [requiredFrames] 帧结论一致才翻转。
 * 对应要求里"对连续帧进行适度稳定处理"，不额外缓存分数做中位数。
 */
class LivenessStabilizer(private val requiredFrames: Int = 3) {

    private class State(var live: Boolean, var flip: Int)

    private val states = HashMap<Int, State>()

    fun stabilize(trackId: Int, rawLive: Boolean): Boolean {
        val state = states.getOrPut(trackId) { State(rawLive, 0) }
        if (rawLive == state.live) {
            state.flip = 0
        } else {
            state.flip++
            if (state.flip >= requiredFrames) {
                state.live = rawLive
                state.flip = 0
            }
        }
        return state.live
    }

    /** 人脸离开画面后清掉状态，避免 HashMap 无限增长。 */
    fun prune(activeIds: Set<Int>) {
        states.keys.retainAll(activeIds)
    }

    fun reset() = states.clear()
}

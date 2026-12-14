package com.example.facialrecognitionhuman.core

import android.os.SystemClock
import java.io.File

/**
 * 指定进程及其各线程的 CPU 占用（口径：占满一个核 = 100%）。
 *
 * 为什么不用 `Debug.threadCpuTimeNanos()`：那玩意返回的是"当前线程从启动到现在的
 * 累计 CPU 毫秒"，不是占用率，而且只覆盖主线程。要回答"CPU 负载多少、4 个推理
 * 线程是不是在抢锁"，只能看每个线程的时间增量。
 *
 * 实现：遍历 `/proc/<pid>/task/<tid>/stat` 取 utime+stime（单位 tick，USER_HZ=100
 * 即 10ms），两次采样差分得到该窗口内的占用率。同 UID 的进程可以互读 /proc，
 * 所以双进程时传 `:inference` 的 pid 也能采样 —— 这是"双进程 CPU"能对得上的前提。
 *
 * 注意线程名来自 `/proc/<pid>/task/<tid>/comm`，内核会截断到 15 字符。
 */
class CpuMeter(private val pid: Int = android.os.Process.myPid()) {

    data class ThreadUsage(val tid: Int, val name: String, val percent: Float)

    data class Snapshot(
        val processPercent: Float,
        val threads: List<ThreadUsage>,
        val coreCount: Int,
    )

    private val coreCount: Int = Runtime.getRuntime().availableProcessors()

    private var prevAt = 0L
    private var prevThreads = emptyMap<Int, Long>()
    private var cached = Snapshot(0f, emptyList(), coreCount)
    private val nameCache = HashMap<Int, String>()

    /** 构造在 UI 线程上，记下主线程 tid：它的 comm 是包名，会被内核截断成半截。 */
    private val uiTid = android.os.Process.myTid()

    /** 只有采样自身进程时才用 UI-main 这个别名；采别的进程时 tid 会撞车。 */
    private val selfPid = android.os.Process.myPid()

    private val taskDir = File("/proc/$pid/task")

    /** UI 是 300ms 轮询，这里做 800ms 节流：窗口太短时 tick 精度（10ms）会放大误差。 */
    @Synchronized
    fun sample(now: Long = SystemClock.elapsedRealtime()): Snapshot {
        if (prevAt != 0L && now - prevAt < 800) return cached

        val current = readThreadCpuMs()
        if (current.isEmpty()) return cached

        val snapshot: Snapshot
        val dt = (now - prevAt).toFloat().coerceAtLeast(1f)
        if (prevAt == 0L) {
            // 第一次没有基准，先只建立基线
            snapshot = Snapshot(0f, emptyList(), coreCount)
        } else {
            var totalDelta = 0L
            val list = ArrayList<ThreadUsage>(current.size)
            for ((tid, ms) in current) {
                val prev = prevThreads[tid] ?: continue
                val delta = ms - prev
                if (delta <= 0) continue
                totalDelta += delta
                val percent = delta / dt * 100f
                if (percent >= 0.5f) list.add(ThreadUsage(tid, nameOf(tid), percent))
            }
            list.sortByDescending { it.percent }
            snapshot = Snapshot(totalDelta / dt * 100f, list, coreCount)
        }

        prevAt = now
        prevThreads = current
        cached = snapshot
        return snapshot
    }

    /** 所有线程的 utime+stime 之和，单位毫秒。 */
    private fun readThreadCpuMs(): Map<Int, Long> {
        val files = taskDir.listFiles() ?: return emptyMap()
        val map = HashMap<Int, Long>(files.size)
        for (entry in files) {
            val tid = entry.name.toIntOrNull() ?: continue
            val ms = readStatMs(File(entry, "stat")) ?: continue
            map[tid] = ms
        }
        return map
    }

    /**
     * 解析 /proc/<pid>/task/<tid>/stat。
     * 第二列是 `(comm)`，里面可能带空格和括号，所以从最后一个 ')' 之后再切字段。
     * comm 之后的字段序号：0=state … 11=utime、12=stime。
     */
    private fun readStatMs(file: File): Long? = runCatching {
        val text = file.readText()
        val close = text.lastIndexOf(')')
        if (close < 0 || close + 2 >= text.length) return null
        val rest = text.substring(close + 2).split(' ')
        if (rest.size < 13) return null
        val utime = rest[11].toLong()
        val stime = rest[12].toLong()
        (utime + stime) * 10L // USER_HZ = 100 -> 10ms per tick
    }.getOrNull()

    private fun nameOf(tid: Int): String {
        if (pid == selfPid && tid == uiTid) return "UI-main"
        nameCache[tid]?.let { return it }
        val name = runCatching {
            File(taskDir, "$tid/comm").readText().trim()
        }.getOrNull()?.takeIf { it.isNotEmpty() } ?: "tid-$tid"
        // 线程会不断结束，缓存只保留最近的，避免无限增长
        if (nameCache.size > 64) nameCache.clear()
        nameCache[tid] = name
        return name
    }
}

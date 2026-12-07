package com.example.facialrecognitionhuman.core

import java.util.concurrent.Semaphore
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * 按"帧"计许可的生产者—消费者控制。
 *
 * 相机回调是生产者，推理线程池是消费者。一帧占一个许可，帧内多张脸串行处理完才释放 ——
 * 不能按人脸计许可，否则 3 张脸的一帧就把许可耗光，相机端整片丢帧。
 */
class FramePermits(initialLimit: Int = 2) {

    private val semaphore = Semaphore(initialLimit, true)

    @Volatile
    var limit: Int = initialLimit
        private set

    private val inFlightCounter = AtomicInteger(0)
    private val processedCounter = AtomicLong(0)
    private val droppedCounter = AtomicLong(0)

    val inFlight: Int get() = inFlightCounter.get()
    val available: Int get() = semaphore.availablePermits()
    val processed: Long get() = processedCounter.get()
    val dropped: Long get() = droppedCounter.get()

    fun tryAcquire(): Boolean {
        if (!semaphore.tryAcquire()) {
            droppedCounter.incrementAndGet()
            return false
        }
        inFlightCounter.incrementAndGet()
        return true
    }

    /** 必须在 finally 里调用，异常和超时路径都要走到。 */
    fun release() {
        inFlightCounter.decrementAndGet()
        processedCounter.incrementAndGet()
        semaphore.release()
    }

    /**
     * 改上限用于"有/无限流"对照实验。
     * 扩大用量增量 release，缩小时吞掉多余许可；不重建实例，在途任务的 release 才不会漏到另一个计数器上。
     */
    @Synchronized
    fun setLimit(newLimit: Int) {
        val delta = newLimit - limit
        if (delta > 0) {
            semaphore.release(delta)
        } else if (delta < 0) {
            var need = -delta
            while (need > 0 && semaphore.tryAcquire()) need--
        }
        limit = newLimit
    }

    fun resetCounters() {
        processedCounter.set(0)
        droppedCounter.set(0)
    }
}

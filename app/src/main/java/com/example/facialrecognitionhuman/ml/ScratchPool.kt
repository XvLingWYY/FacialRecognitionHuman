package com.example.facialrecognitionhuman.ml

import java.util.concurrent.ConcurrentLinkedQueue

/**
 * 按次借还的临时缓冲池。
 *
 * 每个并发推理调用从池里借到一份**独占**的局部缓冲，用完归还，因此多个 worker
 * 同时推理时不会互相覆盖输入。池空时直接新建（不阻塞），归还数量就是最大并发度；
 * 不需要每线程一份 ONNX session，session 本身可以并发 run。
 */
internal class ScratchPool<T : Any>(
    private val create: () -> T,
    private val dispose: (T) -> Unit = {},
) {
    private val idle = ConcurrentLinkedQueue<T>()

    @Volatile
    private var closed = false

    fun <R> use(block: (T) -> R): R {
        val s = idle.poll() ?: create()
        try {
            return block(s)
        } finally {
            if (closed) runCatching { dispose(s) } else idle.offer(s)
        }
    }

    fun close() {
        closed = true
        while (true) {
            val s = idle.poll() ?: break
            runCatching { dispose(s) }
        }
    }
}

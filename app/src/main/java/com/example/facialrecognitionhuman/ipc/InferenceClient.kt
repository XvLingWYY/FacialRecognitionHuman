package com.example.facialrecognitionhuman.ipc

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.example.facialrecognitionhuman.data.model.FaceTemplate

/**
 * 主进程侧的 Binder 客户端。
 *
 * 记录 IPC 请求次数、平均时延、失败次数和服务 PID —— 状态页直接展示这些数字，
 * 也是"单进程 vs 双进程"对照实验的数据来源。
 */
class InferenceClient(private val context: Context) {

    @Volatile
    private var binder: IFaceInference? = null

    var connected by mutableStateOf(false)
        private set
    var serverPid by mutableStateOf(0)
        private set
    var ipcCalls by mutableStateOf(0L)
        private set
    var ipcFailures by mutableStateOf(0L)
        private set
    var ipcLastMs by mutableStateOf(0L)
        private set
    var ipcAvgMs by mutableStateOf(0L)
        private set
    var ipcTimeouts by mutableStateOf(0L)
        private set

    /** Binder 是同步调用，没法直接设超时，所以放到可取消的 Future 里等。 */
    private val callExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread(r, "ipc-call")
    }
    private val timeoutMs = 2000L

    private var bound = false
    private var lastTemplateSignature: String = ""

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            binder = IFaceInference.Stub.asInterface(service)
            bound = true
            connected = true
            serverPid = runCatching { binder?.serverPid() ?: 0 }.getOrDefault(0)
            lastTemplateSignature = ""
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            // 推理进程被杀或崩溃会走到这里
            binder = null
            connected = false
            serverPid = 0
            lastTemplateSignature = ""
        }
    }

    fun bind() {
        if (bound) return
        val intent = Intent(context, InferenceService::class.java)
        runCatching {
            context.bindService(intent, connection, Context.BIND_AUTO_CREATE)
            bound = true
        }
    }

    fun unbind() {
        if (!bound) return
        runCatching { context.unbindService(connection) }
        bound = false
        binder = null
        connected = false
        serverPid = 0
        lastTemplateSignature = ""
    }

    fun infer(jpeg: ByteArray, width: Int, height: Int, rotation: Int, seq: Long): FaceReply? {
        val b = binder ?: return null
        val t0 = System.nanoTime()
        val future = callExecutor.submit<FaceReply?> {
            b.infer(jpeg, width, height, rotation, seq)
        }
        return try {
            val reply = future.get(timeoutMs, java.util.concurrent.TimeUnit.MILLISECONDS)
            val ms = (System.nanoTime() - t0) / 1_000_000
            ipcCalls += 1
            // 调用成功即说明链路可用：失败时把 connected 置过 false，这里要能自愈
            connected = true
            ipcLastMs = ms
            ipcAvgMs = if (ipcCalls == 1L) ms else (ipcAvgMs * (ipcCalls - 1) + ms) / ipcCalls
            reply
        } catch (t: java.util.concurrent.TimeoutException) {
            // 服务端卡死或进程假死：放弃这一帧，计入超时
            future.cancel(true)
            ipcTimeouts += 1
            ipcFailures += 1
            null
        } catch (t: Throwable) {
            // DeadObjectException / TransactionTooLargeException 都算失败
            ipcFailures += 1
            connected = false
            null
        }
    }

    /** 模板变过才推，避免每帧都跨进程传一遍向量。 */
    fun syncTemplates(templates: List<FaceTemplate>) {
        val b = binder ?: return
        val signature = templates.joinToString("|") { "${it.id}:${it.embedding.size}" }
        if (signature == lastTemplateSignature) return

        val names = Array(templates.size) { templates[it].name }
        val dims = IntArray(templates.size) { templates[it].embedding.size }
        val total = dims.sum()
        val flat = FloatArray(total)
        var offset = 0
        for (t in templates) {
            for (v in t.embedding) {
                if (offset < total) flat[offset++] = v
            }
        }
        runCatching {
            b.updateTemplates(names, flat, dims)
            lastTemplateSignature = signature
        }
    }

    fun lastEmbedding(): FloatArray? {
        val b = binder ?: return null
        return runCatching {
            b.lastEmbedding()?.takeIf { it.isNotEmpty() }
        }.getOrNull()
    }

    fun refreshPid() {
        serverPid = runCatching { binder?.serverPid() ?: 0 }.getOrDefault(0)
    }

    /** 故障演练：让推理进程自杀。 */
    fun killService() {
        runCatching { binder?.killSelf() }
        connected = false
        serverPid = 0
    }

    /** 断连后重新拉起服务。 */
    fun reconnect() {
        unbind()
        ipcFailures = 0
        bind()
    }

    /**
     * 彻底释放：解绑并关掉调用线程池。
     *
     * 之前只 unbind 不关线程池，每次「单进程→双进程」都会新建一个 InferenceClient，
     * 切 N 次就留下 N 个 ipc-call 线程。另外这个池只有一条线程，一旦某次 Binder
     * 调用卡死（Binder 不响应中断，cancel 也救不回来），后续所有请求都会排队超时。
     */
    fun close() {
        unbind()
        runCatching { callExecutor.shutdownNow() }
    }
}

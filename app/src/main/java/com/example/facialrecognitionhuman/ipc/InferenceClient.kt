package com.example.facialrecognitionhuman.ipc

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import android.os.SystemClock
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

/**
 * 主进程侧的 Binder 客户端。
 *
 * 除了请求次数和平均时延，还把 **一次 IPC 拆成四段**，回答「644ms 里传输占多少」：
 *
 * ```
 * submit ──①本地排队──▶ dispatch ──②去程──▶ 服务端收到 ──③推理──▶ 服务端返回 ──④回程──▶ 客户端
 * ```
 *
 * ①②④ 都是 IPC 本身的开销（其中 ① 是本进程单线程调用队列），③ 是模型推理，
 * 两者混在一起看就会把推理时间误读成通信开销。
 *
 * 时间基准统一用 `SystemClock.elapsedRealtime()`：它是设备启动以来的毫秒数，
 * 同一台设备上所有进程共用，跨进程相减才有意义。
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

    /** 服务端主动报的异常次数与最近一次错误码（0 正常）。 */
    var remoteErrors by mutableStateOf(0L)
        private set
    var lastRemoteError by mutableStateOf(0)
        private set

    /** 断连次数：包含进程被杀（onServiceDisconnected）与绑定失效（onBindingDied）。 */
    var disconnects by mutableStateOf(0L)
        private set

    /** 最近一次 IPC 的四段分解，单位 ms，四项之和 ≈ [ipcLastMs]。 */
    var lastQueueMs by mutableStateOf(0L)
        private set
    var lastOutMs by mutableStateOf(0L)
        private set
    var lastServerMs by mutableStateOf(0L)
        private set
    var lastBackMs by mutableStateOf(0L)
        private set

    /**
     * Binder 调用是同步阻塞的，放到线程池里等以支持超时取消。
     * 用可扩容池而不是单线程：否则双进程下所有请求都排在一条队里，推理线程池再大也并行不起来；
     * 实际并发度由主进程的推理线程数与 FramePermits 上限约束。命名从 ipc-call-1 起递增，
     * 便于在调试抽屉的线程列表里区分同名的多个调用线程。
     */
    private val callSeq = AtomicLong(0)
    private val callExecutor = java.util.concurrent.Executors.newCachedThreadPool { r ->
        Thread(r, "ipc-call-${callSeq.incrementAndGet()}")
    }

    /** 保护 IPC 统计字段：多个 ipc-call 线程会同时完成并写回计数。 */
    private val statLock = Any()

    /**
     * 超时。默认 2s；把在途任务放宽到 16 帧时排队会顶到 2s 以上，
     * 必须同步放宽，否则每一次请求都超时，对照实验只能测到错误。
     */
    @Volatile
    private var timeoutMs = 2000L

    private var bound = false
    private var lastTemplateSignature: String = ""

    /** 用户主动要连（不是在断开过程中），用于决定 onBindingDied 后是否自动重连。 */
    @Volatile
    private var shouldStayBound = false

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            binder = IFaceInference.Stub.asInterface(service)
            connected = true
            serverPid = runCatching { binder?.serverPid() ?: 0 }.getOrDefault(0)
            lastTemplateSignature = ""
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            // 推理进程被杀或崩溃会走到这里（binder 线程回调）
            binder = null
            connected = false
            serverPid = 0
            lastTemplateSignature = ""
            disconnects += 1
        }

        /**
         * 绑定对象失效但进程还在（例如服务被替换、应用被强制停止后重启）。
         * 这时旧连接不可再用，必须重新 bindService；BIND_AUTO_CREATE 只保证拉起进程，
         * 不会自动修复已失效的绑定 —— 不实现这个回调，界面会永久停在「已断开」。
         */
        override fun onBindingDied(name: ComponentName?) {
            binder = null
            connected = false
            serverPid = 0
            lastTemplateSignature = ""
            bound = false
            disconnects += 1
            if (shouldStayBound) bind()
        }

        /** 服务在 bind 时直接返回 null（onBind 返回 null），属于配置错误。 */
        override fun onNullBinding(name: ComponentName?) {
            binder = null
            connected = false
            serverPid = 0
            bound = false
            ipcFailures += 1
        }
    }

    fun bind() {
        if (bound) return
        val intent = Intent(context, InferenceService::class.java)
        runCatching {
            context.bindService(intent, connection, Context.BIND_AUTO_CREATE)
            bound = true
            shouldStayBound = true
        }
    }

    fun unbind() {
        shouldStayBound = false
        if (!bound) return
        runCatching { context.unbindService(connection) }
        bound = false
        binder = null
        connected = false
        serverPid = 0
        lastTemplateSignature = ""
    }

    fun setTimeoutMs(ms: Long) {
        timeoutMs = ms
    }

    fun infer(jpeg: ByteArray, width: Int, height: Int, rotation: Int, seq: Long): FaceReply? {
        val b = binder ?: return null
        val submitMs = SystemClock.elapsedRealtime()
        val dispatchMs = AtomicLong(0L)
        val future = callExecutor.submit<FaceReply?> {
            // 真正开始执行（离开本地队列）的时刻
            dispatchMs.set(SystemClock.elapsedRealtime())
            b.infer(jpeg, width, height, rotation, seq, submitMs)
        }
        return try {
            val reply = future.get(timeoutMs, TimeUnit.MILLISECONDS)
            val doneMs = SystemClock.elapsedRealtime()
            val rtt = doneMs - submitMs

            synchronized(statLock) {
                ipcCalls += 1
                connected = true
                ipcLastMs = rtt
                ipcAvgMs = if (ipcCalls == 1L) rtt else (ipcAvgMs * (ipcCalls - 1) + rtt) / ipcCalls

                val dispatch = dispatchMs.get().takeIf { it > 0L } ?: submitMs
                val out = (reply.serverRecvMs - dispatch).coerceAtLeast(0L)
                val server = reply.serverElapsedMs.coerceAtLeast(0L)
                lastQueueMs = (dispatch - submitMs).coerceAtLeast(0L)
                lastOutMs = out
                lastServerMs = server
                // 回程 = 总耗时 - 已知三段；服务端没回填时间戳时会算偏大，这里不掩饰
                lastBackMs = (rtt - lastQueueMs - out - server).coerceAtLeast(0L)

                if (reply.errorCode != FaceReply.OK) {
                    // 服务端活着但这一帧处理失败：不是 IPC 故障，单独计数，
                    // 否则「没人脸」和「服务崩了」会混成同一个数字
                    remoteErrors += 1
                    lastRemoteError = reply.errorCode
                }
            }
            reply
        } catch (t: java.util.concurrent.TimeoutException) {
            // 服务端卡死或进程假死：放弃这一帧，计入超时
            future.cancel(true)
            synchronized(statLock) {
                ipcTimeouts += 1
                ipcFailures += 1
            }
            null
        } catch (t: Throwable) {
            // DeadObjectException / TransactionTooLargeException 都算失败
            synchronized(statLock) {
                ipcFailures += 1
                connected = false
            }
            null
        }
    }

    /** 模板变过才推，避免每帧都跨进程传一遍向量；并发 worker 会把调用串起来，但只包住 Binder 推送本身。 */
    @Synchronized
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
     * 只 unbind 不关线程池的话，每次「单进程→双进程」都会新建一个 InferenceClient，
     * 切 N 次就留下 N 个 ipc-call 线程。另外这个池只有一条线程，一旦某次 Binder
     * 调用卡死（Binder 不响应中断，cancel 也救不回来），后续所有请求都会排队超时。
     */
    fun close() {
        unbind()
        runCatching { callExecutor.shutdownNow() }
    }
}

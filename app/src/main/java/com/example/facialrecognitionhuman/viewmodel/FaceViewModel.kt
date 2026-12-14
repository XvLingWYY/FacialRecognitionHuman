package com.example.facialrecognitionhuman.viewmodel

import android.app.Application
import android.content.Context
import android.os.Process
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.facialrecognitionhuman.core.FramePermits
import com.example.facialrecognitionhuman.core.FrameResult
import com.example.facialrecognitionhuman.core.MetricsCollector
import com.example.facialrecognitionhuman.data.FaceRepository
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import com.example.facialrecognitionhuman.ipc.FrameProcessor
import com.example.facialrecognitionhuman.ipc.InferenceClient
import com.example.facialrecognitionhuman.ipc.LocalFrameProcessor
import com.example.facialrecognitionhuman.ipc.RemoteFrameProcessor
import com.example.facialrecognitionhuman.ml.FacePipeline
import com.example.facialrecognitionhuman.ml.ModelAssets
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * 推理服务状态。
 *
 * 用于在切换单/双进程时给界面一个初值；运行期的实时连接状态、PID、IPC 计数
 * 一律取自 [InferenceClient]，避免两份状态各说各话。
 */
data class ServiceState(
    val mode: String = "单进程",
    val connected: Boolean = false,
    val pid: Int = Process.myPid(),
    val ipcCalls: Long = 0,
    val ipcAvgMs: Long = 0,
    val modelReady: Boolean = false,
)

/**
 * 全局状态容器。
 *
 * 挂在 ViewModel 上而不是 remember 里：旋转屏幕或进后台回来时 Activity 会重建，
 * 但 ViewModel 存活，三个 ONNX session 不用重新加载（省 1~2 秒），
 * 双进程开关、活体阈值、IPC 计数也不会被重置。
 *
 * 单帧结果只有一份 [frame]，三个界面都订阅它，不做各自缓存。
 */
class FaceViewModel(application: Application) : AndroidViewModel(application) {

    private val appContext: Context = application.applicationContext

    val repository: FaceRepository = FaceRepository.get(appContext)
    val permits: FramePermits = FramePermits(2)
    val metrics: MetricsCollector = MetricsCollector()

    private val _frame = MutableStateFlow<FrameResult?>(null)
    val frame: StateFlow<FrameResult?> = _frame.asStateFlow()

    /** 三个 ONNX session 都建好后才有值；为 null 时相机不绑分析器。 */
    var pipeline by mutableStateOf<FacePipeline?>(null)
        private set

    var modelError by mutableStateOf<String?>(null)
        private set

    /** 单进程路径：直接在本进程调 pipeline。 */
    private var localProcessor: LocalFrameProcessor? = null

    /** 双进程路径：推理在 :inference 进程，靠 Binder 通信。 */
    var client by mutableStateOf<InferenceClient?>(null)
        private set

    private var remoteProcessor: RemoteFrameProcessor? = null

    var dualProcess by mutableStateOf(false)
        private set

    /** FaceAnalyzer 每帧调用它，所以切模式立即生效，不用重建相机。 */
    val processorProvider: () -> FrameProcessor? = {
        if (dualProcess) remoteProcessor else localProcessor
    }

    val templatesProvider: () -> List<FaceTemplate> = { repository.templates.value }

    /** 前摄预览是镜像的，检测框必须跟着翻 x。固定开启，不作为可选项。 */
    val mirrorEnabled: Boolean = true

    /** 模型侧优化：检测输入边长 640 / 320。 */
    var detectInputSize by mutableStateOf(640)
        private set

    /** 系统侧优化：像素缓冲复用。 */
    var bufferReuse by mutableStateOf(true)
        private set

    fun updateDetectInputSize(size: Int) {
        detectInputSize = size
        pipeline?.setDetectorInputSize(size)
    }

    fun updateBufferReuse(enabled: Boolean) {
        bufferReuse = enabled
    }

    var inferenceThreads by mutableStateOf(2)
        private set

    /** 活体判定阈值。静态图与真机前摄分布不同，真机上要重新标定。 */
    var liveThreshold by mutableStateOf(0.5f)
        private set

    /** 最近一次活体 softmax 三概率（真人/打印/重放），仅单进程路径有值。 */
    val livenessSoftmax: FloatArray? get() = pipeline?.livenessSoftmax

    var serviceState by mutableStateOf(ServiceState())
        private set

    /** 在 IO 线程建 session（读 20MB 模型 + 初始化，主线程做会卡住启动）。 */
    suspend fun loadModels() {
        if (pipeline != null) return
        try {
            val built = withContext(Dispatchers.IO) { ModelAssets.buildPipeline(appContext) }
            pipeline = built
            localProcessor = LocalFrameProcessor(built)
            modelError = null
            serviceState = serviceState.copy(modelReady = true)
        } catch (t: Throwable) {
            pipeline = null
            localProcessor = null
            modelError = t.message ?: t.javaClass.simpleName
            serviceState = serviceState.copy(modelReady = false)
        }
    }

    /** 切到双进程：主进程释放模型，真正的推理全部交给 :inference 进程。 */
    fun enableDualProcess() {
        if (dualProcess) return
        val c = InferenceClient(appContext)
        client = c
        remoteProcessor = RemoteFrameProcessor(c)
        dualProcess = true
        c.setTimeoutMs(if (permits.limit > 4) 8000L else 2000L)
        c.bind()

        // 释放主进程的 session，否则"双进程省内存"这个结论站不住
        localProcessor = null
        val old = pipeline
        pipeline = null
        if (old != null) {
            CoroutineScope(Dispatchers.IO).launch { runCatching { old.close() } }
        }

        serviceState = serviceState.copy(mode = "双进程", connected = true, pid = 0)
    }

    fun disableDualProcess() {
        if (!dualProcess) return
        client?.close()
        client = null
        remoteProcessor = null
        dualProcess = false
        serviceState = serviceState.copy(
            mode = "单进程",
            connected = false,
            pid = Process.myPid(),
            ipcCalls = 0,
            ipcAvgMs = 0,
        )
        // 主进程重新加载模型
        CoroutineScope(Dispatchers.Main).launch { loadModels() }
    }

    /** 注册用的特征向量：单进程取 pipeline，双进程问服务端。 */
    fun lastEmbedding(): FloatArray? =
        processorProvider()?.lastEmbedding()

    fun onFrame(result: FrameResult) {
        _frame.value = result
    }

    fun changeInferenceThreads(count: Int) {
        // 线程池在相机绑定期创建，改这里只影响下一次重建（改线程数会重建相机绑定）
        inferenceThreads = count
    }

    /**
     * 调整在途任务上限。
     *
     * 2 帧是有界配置；16 帧是"宽松"配置，用来对照无限流时排队延迟与丢帧率的变化。
     * 放宽时必须同步放宽 IPC 超时：16 帧排在单线程调用队列里，总等待会远超 2s，
     * 不调就会把"排队"测成"超时"。
     */
    fun setPermitLimit(limit: Int) {
        permits.setLimit(limit)
        client?.setTimeoutMs(if (limit > 4) 8000L else 2000L)
    }

    fun updateLiveThreshold(value: Float) {
        liveThreshold = value
        pipeline?.liveThreshold = value
    }

    fun updateService(state: ServiceState) {
        serviceState = state
    }

    init {
        // ViewModel 只创建一次，模型与模板库都在这里加载
        viewModelScope.launch {
            repository.load()
            loadModels()
        }
    }

    override fun onCleared() {
        super.onCleared()
        runCatching { client?.close() }
        val toClose = pipeline
        pipeline = null
        localProcessor = null
        if (toClose != null) {
            CoroutineScope(Dispatchers.IO).launch { runCatching { toClose.close() } }
        }
    }
}

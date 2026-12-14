package com.example.facialrecognitionhuman.ui.pages

import android.os.Process
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.facialrecognitionhuman.core.MetricsSnapshot
import com.example.facialrecognitionhuman.viewmodel.FaceViewModel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * 调试抽屉：进程 / IPC / 线程 / 信号量明细 + 实验开关。
 *
 * 不单独占一个 tab —— 演示时点开讲，讲完收起，不挤占相机画面。
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DebugSheet(
    state: FaceViewModel,
    onDismiss: () -> Unit,
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val scope = rememberCoroutineScope()

    var snapshot by remember { mutableStateOf(MetricsSnapshot()) }
    var available by remember { mutableStateOf(0) }
    var inFlight by remember { mutableStateOf(0) }
    var processed by remember { mutableStateOf(0L) }
    var dropped by remember { mutableStateOf(0L) }
    var limit by remember { mutableStateOf(state.permits.limit) }
    var heapUsedMb by remember { mutableStateOf(0L) }
    var heapMaxMb by remember { mutableStateOf(0L) }
    var pssMb by remember { mutableStateOf(0L) }
    var uiCpuMs by remember { mutableStateOf(0L) }
    val cpuMeter = remember { com.example.facialrecognitionhuman.core.CpuMeter() }
    var cpuPercent by remember { mutableStateOf(0f) }
    var cpuThreads by remember { mutableStateOf<List<com.example.facialrecognitionhuman.core.CpuMeter.ThreadUsage>>(emptyList()) }
    var coreCount by remember { mutableStateOf(0) }

    // 双进程：推理进程的资源必须单独采，否则「进程 CPU / PSS」只覆盖主进程
    val context = LocalContext.current
    var remotePssMb by remember { mutableStateOf(0L) }
    var remoteCpuPercent by remember { mutableStateOf(-1f) }
    var remoteCpuThreads by remember { mutableStateOf<List<com.example.facialrecognitionhuman.core.CpuMeter.ThreadUsage>>(emptyList()) }

    LaunchedEffect(Unit) {
        var remoteMeter: com.example.facialrecognitionhuman.core.CpuMeter? = null
        var remoteMeterPid = 0
        while (true) {
            snapshot = state.metrics.snapshot()
            available = state.permits.available
            inFlight = state.permits.inFlight
            processed = state.permits.processed
            dropped = state.permits.dropped
            limit = state.permits.limit

            val rt = Runtime.getRuntime()
            heapUsedMb = (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024)
            heapMaxMb = rt.maxMemory() / (1024 * 1024)
            runCatching {
                val info = android.os.Debug.MemoryInfo()
                android.os.Debug.getMemoryInfo(info)
                pssMb = info.totalPss / 1024L
                uiCpuMs = android.os.Debug.threadCpuTimeNanos() / 1_000_000

                val cpu = cpuMeter.sample()
                cpuPercent = cpu.processPercent
                cpuThreads = cpu.threads
                coreCount = cpu.coreCount
            }

            val remotePid = if (state.dualProcess) (state.client?.serverPid ?: 0) else 0
            if (remotePid > 0) {
                if (remoteMeter == null || remoteMeterPid != remotePid) {
                    remoteMeter = com.example.facialrecognitionhuman.core.CpuMeter(remotePid)
                    remoteMeterPid = remotePid
                }
                val rs = remoteMeter.sample()
                remoteCpuPercent = rs.processPercent
                remoteCpuThreads = rs.threads
                remotePssMb = pssOf(context, remotePid)
            } else {
                remoteCpuPercent = -1f
                remoteCpuThreads = emptyList()
                remotePssMb = 0L
            }
            delay(300)
        }
    }

    val dual = state.dualProcess
    val client = state.client
    val remotePidForUi = if (dual) (client?.serverPid ?: 0) else 0

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
    ) {
        Column(
            Modifier
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp)
                .padding(bottom = 24.dp)
        ) {

            SectionTitle("进程与 IPC")
            InfoRow("运行模式", if (dual) "双进程" else "单进程")
            InfoRow("主进程 PID", Process.myPid().toString())
            InfoRow(
                "推理进程 PID",
                if (dual) (client?.serverPid?.takeIf { it > 0 }?.toString() ?: "—") else "同主进程",
            )
            InfoRow(
                "服务连接",
                if (!dual) "未启用" else if (client?.connected == true) "已连接" else "已断开",
            )
            InfoRow("IPC 请求次数", (client?.ipcCalls ?: 0).toString())
            InfoRow("IPC 最近 / 平均时延", "${client?.ipcLastMs ?: 0} / ${client?.ipcAvgMs ?: 0} ms")
            InfoRow(
                "  └ 本地排队 / 去程 / 推理 / 回程",
                "${client?.lastQueueMs ?: 0} / ${client?.lastOutMs ?: 0} / " +
                    "${client?.lastServerMs ?: 0} / ${client?.lastBackMs ?: 0} ms",
            )
            InfoRow("IPC 失败 / 超时", "${client?.ipcFailures ?: 0} / ${client?.ipcTimeouts ?: 0}")
            InfoRow("推理进程断连次数", (client?.disconnects ?: 0).toString())
            InfoRow(
                "服务端异常 / 最近错误码",
                "${client?.remoteErrors ?: 0} / ${errorName(client?.lastRemoteError ?: 0)}",
            )

            SectionTitle("线程")
            InfoRow("相机帧分析线程", "camera-analysis（1）")
            InfoRow("推理线程池", "inference-worker × ${state.inferenceThreads}")
            InfoRow("UI 主线程", "只渲染，不做推理")

            Row(
                modifier = Modifier.fillMaxWidth().padding(top = 2.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                listOf(1, 2, 4).forEach { n ->
                    FilterChip(
                        selected = state.inferenceThreads == n,
                        onClick = { state.changeInferenceThreads(n) },
                        label = { Text("$n 线程", fontSize = 12.sp) },
                    )
                }
            }

            SectionTitle("信号量 / 队列")
            InfoRow("许可 可用/上限", "$available / $limit")
            InfoRow("在途推理任务", inFlight.toString())
            InfoRow("已处理帧", processed.toString())
            InfoRow("丢帧数", dropped.toString())
            InfoRow("有效分析 FPS", "%.1f".format(snapshot.analysisFps))
            InfoRow("端到端 P50 / P95", "${snapshot.e2eP50} / ${snapshot.e2eP95} ms")

            SectionTitle("I/O 事件链（各环节等待）")
            InfoRow("帧到达 → 拿到许可", "${snapshot.permitWaitMs} ms")
            InfoRow("许可 → worker 开始", "${snapshot.queueWaitMs} ms")
            InfoRow("推理本体", "${snapshot.inferMs} ms")

            SectionTitle("资源")
            InfoRow("Java 堆 已用/上限", "$heapUsedMb / $heapMaxMb MB")
            InfoRow("主进程 PSS", "$pssMb MB")
            if (dual) {
                InfoRow(
                    "推理进程 PSS",
                    if (remotePidForUi > 0) "$remotePssMb MB" else "—（未连接）",
                )
                InfoRow(
                    "双进程 PSS 合计",
                    if (remotePidForUi > 0) "${pssMb + remotePssMb} MB" else "—",
                )
            }
            InfoRow(
                "主进程 CPU",
                if (cpuPercent <= 0f) "采集中…"
                else "%.0f%%（%.1f 核 / %d 核）".format(cpuPercent, cpuPercent / 100f, coreCount),
            )
            if (dual) {
                InfoRow(
                    "推理进程 CPU",
                    when {
                        remotePidForUi <= 0 -> "—（未连接）"
                        remoteCpuPercent < 0f -> "采集中…"
                        else -> "%.0f%%（%.1f 核）".format(remoteCpuPercent, remoteCpuPercent / 100f)
                    },
                )
                InfoRow(
                    "双进程 CPU 合计",
                    if (remoteCpuPercent < 0f) "—"
                    else "%.0f%%".format(cpuPercent + remoteCpuPercent),
                )
            }
            uiCpuMs.let { InfoRow("主线程累计 CPU", "$it ms") }

            // 双进程时线程列表指的是推理进程：主进程只有一个 camera-analysis + UI，
            // 想看"几个 worker 在抢锁"必须看 :inference 那边。
            val showRemoteThreads = dual && remoteCpuThreads.isNotEmpty()
            val shownThreads = if (showRemoteThreads) remoteCpuThreads else cpuThreads
            if (shownThreads.isNotEmpty()) {
                InfoRow(
                    if (showRemoteThreads) "推理进程活跃线程（近 0.8s）" else "活跃线程（近 0.8s）",
                    "",
                )
                shownThreads.take(6).forEach { t ->
                    InfoRow("  ${t.name}#${t.tid}", "%.0f%%".format(t.percent))
                }
            }

            SectionTitle("阶段耗时")
            InfoRow("检测", "${snapshot.detectMs} ms")
            InfoRow("活体", "${snapshot.livenessMs} ms")
            InfoRow("识别", "${snapshot.recognizeMs} ms")
            val softmax = state.livenessSoftmax
            if (softmax != null && softmax.size >= 3) {
                InfoRow(
                    "活体 softmax（真人/打印/重放）",
                    "[%.3f, %.3f, %.3f]".format(softmax[0], softmax[1], softmax[2]),
                )
            }

            SectionTitle("活体阈值（真机需重新标定）")
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Slider(
                    value = state.liveThreshold,
                    onValueChange = { state.updateLiveThreshold(it) },
                    valueRange = 0.1f..0.9f,
                    modifier = Modifier.weight(1f),
                )
                Text(
                    "%.2f".format(state.liveThreshold),
                    fontSize = 12.sp,
                    fontFamily = FontFamily.Monospace,
                )
            }

            SectionTitle("扩展优化（选做三）")
            Text(
                "模型侧：检测输入分辨率；系统侧：像素缓冲复用。各自独立开关，便于优化前后对照。",
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Row(
                modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                listOf(640, 320).forEach { size ->
                    FilterChip(
                        selected = state.detectInputSize == size,
                        // 双进程时检测模型在 :inference 里，主进程这个开关改不到它
                        enabled = !state.dualProcess,
                        onClick = { state.updateDetectInputSize(size) },
                        label = { Text("检测 $size", fontSize = 12.sp) },
                    )
                }
                Text(
                    if (state.dualProcess) "双进程下不可调" else "当前 ${state.detectInputSize}",
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            SwitchRow(
                label = "像素缓冲复用（关闭 = 每帧新建约 6MB）",
                checked = state.bufferReuse,
                onChange = { state.updateBufferReuse(it) },
            )

            SectionTitle("实验开关")
            SwitchRow(
                label = "双进程模式（推理在 :inference）",
                checked = dual,
                onChange = { on ->
                    if (on) state.enableDualProcess() else state.disableDualProcess()
                },
            )
            SwitchRow(
                label = "限流：2 帧（有界）⇄ 16 帧（宽松，当前 ${state.permits.limit}）",
                checked = state.permits.limit <= 4,
                onChange = { on ->
                    if (on) state.setPermitLimit(2) else state.setPermitLimit(16)
                },
            )
            Text(
                "16 帧也是有限值，只是排队更长：用来观察「放宽在途上限后排队延迟上升、" +
                    "丢帧下降」这组对照。它不是无限流，超时会同步放宽到 8s。",
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(top = 4.dp),
            )

            SectionTitle("故障演练")
            Row(
                modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                TextButton(
                    enabled = dual && client?.connected == true,
                    onClick = { client?.killService() },
                ) { Text("杀掉推理进程") }
                TextButton(
                    enabled = dual && client?.connected != true,
                    onClick = { client?.reconnect() },
                ) { Text("重连") }
            }

            Row(
                modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                TextButton(onClick = {
                    state.permits.resetCounters()
                    state.metrics.reset()
                }) { Text("清零计数") }
                TextButton(onClick = {
                    scope.launch {
                        state.repository.clear()
                        sheetState.hide()
                        onDismiss()
                    }
                }) { Text("清空人脸库") }
            }
        }
    }
}

/** 读指定进程的 PSS（KB→MB）。同 UID 的进程可以互相查询，双进程时靠它统计 :inference。 */
private fun pssOf(context: android.content.Context, pid: Int): Long {
    val am = context.getSystemService(android.app.ActivityManager::class.java) ?: return 0L
    return runCatching {
        am.getProcessMemoryInfo(intArrayOf(pid)).firstOrNull()?.totalPss?.div(1024L) ?: 0L
    }.getOrDefault(0L)
}

/** 把服务端错误码翻成人话，答辩时不用现场背。 */
private fun errorName(code: Int): String = when (code) {
    0 -> "正常"
    1 -> "解码失败"
    2 -> "推理异常"
    else -> "未知($code)"
}

@Composable
private fun SectionTitle(text: String) {
    Column {
        HorizontalDivider(Modifier.padding(top = 8.dp))
        Text(
            text = text,
            fontSize = 12.sp,
            fontWeight = FontWeight.Medium,
            color = MaterialTheme.colorScheme.primary,
            modifier = Modifier.padding(top = 12.dp, bottom = 6.dp),
        )
    }
}

@Composable
private fun InfoRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 3.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(label, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(
            value,
            fontSize = 12.sp,
            fontFamily = FontFamily.Monospace,
            color = MaterialTheme.colorScheme.onSurface,
        )
    }
}

@Composable
private fun SwitchRow(label: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(label, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Switch(checked = checked, onCheckedChange = onChange)
    }
}

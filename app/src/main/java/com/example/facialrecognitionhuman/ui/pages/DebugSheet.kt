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
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.facialrecognitionhuman.core.MetricsSnapshot
import com.example.facialrecognitionhuman.ui.FaceViewModel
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

    LaunchedEffect(Unit) {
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
            }
            delay(300)
        }
    }

    val dual = state.dualProcess
    val client = state.client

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
            InfoRow("IPC 失败 / 超时", "${client?.ipcFailures ?: 0} / ${client?.ipcTimeouts ?: 0}")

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
            InfoRow("进程 PSS", "$pssMb MB")
            InfoRow("本线程累计 CPU", "$uiCpuMs ms")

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

            SectionTitle("活体：真人类别索引")
            Text(
                "第三方 onnx 的类别顺序不一定保留原版的 1=真人。按下面三个概率判断，" +
                    "真人应落在最大的那个；选错了就会把真人判成攻击。",
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Row(
                modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                listOf(0, 1, 2).forEach { i ->
                    FilterChip(
                        selected = state.realClassIndex == i,
                        onClick = { state.updateRealClassIndex(i) },
                        label = { Text("real = $i", fontSize = 12.sp) },
                    )
                }
                Text(
                    "当前 ${state.realClassIndex}",
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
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

            SectionTitle("实验开关")
            SwitchRow(
                label = "双进程模式（推理在 :inference）",
                checked = dual,
                onChange = { on ->
                    if (on) state.enableDualProcess() else state.disableDualProcess()
                },
            )
            SwitchRow(
                label = "预览坐标镜像（前摄必须开）",
                checked = state.mirrorEnabled,
                onChange = { state.setMirror(it) },
            )
            SwitchRow(
                label = "限流：有界 ${state.permits.limit} 帧 / 关闭限流",
                checked = state.permits.limit <= 4,
                onChange = { on ->
                    if (on) state.setPermitLimit(2) else state.setPermitLimit(16)
                },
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

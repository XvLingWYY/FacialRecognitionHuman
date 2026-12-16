package com.example.facialrecognitionhuman.ui.pages

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.facialrecognitionhuman.camera.CameraPreview
import com.example.facialrecognitionhuman.core.FrameResult
import com.example.facialrecognitionhuman.core.MetricsSnapshot
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import com.example.facialrecognitionhuman.ui.FaceOverlay
import com.example.facialrecognitionhuman.viewmodel.FaceViewModel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * 实时页：预览 + 框内标签 + 运行指标条 + 注册输入。
 * 指标条点击可拉起调试抽屉（进程/线程/信号量明细和实验开关）。
 *
 * 竖屏：预览在上（weight 撑满剩余高度），指标条、注册区、提示依次在下。
 * 横屏：左右分栏，预览占左栏，指标条与注册区挪到右栏可滚动面板，
 *       底部控件不再和预览抢高度，隐私提示也重新显示。
 */
@Composable
fun RealtimePage(
    state: FaceViewModel,
    onOpenDebug: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val frame by state.frame.collectAsState()
    val scope = rememberCoroutineScope()
    val dual = state.dualProcess
    val client = state.client
    val isLandscape = isLandscapeLayout()

    var snapshot by remember { mutableStateOf(MetricsSnapshot()) }
    var permitsAvailable by remember { mutableStateOf(0) }
    var inFlight by remember { mutableStateOf(0) }
    var dropped by remember { mutableStateOf(0L) }
    var processed by remember { mutableStateOf(0L) }

    // rememberSaveable：切到人脸库再切回来，没提交的名字还在
    var nameInput by rememberSaveable { mutableStateOf("") }
    var hint by remember { mutableStateOf<String?>(null) }
    var hintIsError by remember { mutableStateOf(false) }

    // 指标 5Hz 刷新，不跟着帧走
    LaunchedEffect(Unit) {
        while (true) {
            snapshot = state.metrics.snapshot()
            permitsAvailable = state.permits.available
            inFlight = state.permits.inFlight
            dropped = state.permits.dropped
            processed = state.permits.processed
            delay(200)
        }
    }

    LaunchedEffect(hint) {
        if (hint != null) {
            delay(3000)
            hint = null
        }
    }

    fun register() {
        val current = state.frame.value
        val ready = state.pipeline != null || state.dualProcess
        val name = nameInput.trim()

        fun err(msg: String) {
            hint = msg
            hintIsError = true
        }

        if (!ready) {
            err("模型尚未就绪")
            return
        }
        if (name.isEmpty()) {
            err("请先输入名字")
            return
        }
        if (current == null || current.faces.isEmpty()) {
            err("画面中没有人脸")
            return
        }
        if (current.faces.size > 1) {
            err("检测到 ${current.faces.size} 张脸，注册时只能保留一张")
            return
        }

        // 取面积最大的那张的活体状态（与最近一次推理结果对齐）
        val faces = current.faces
        val idx = faces.indices.maxByOrNull {
            faces[it].box.width * faces[it].box.height
        } ?: 0
        if (!faces[idx].livenessOk) {
            err("活体未通过，拒绝用这张画面注册")
            return
        }
        // 取本帧结果里面积最大那张脸的 embedding，避免并行推理时读到别的帧
        val embedding = current.largestEmbedding
        if (embedding == null || embedding.isEmpty()) {
            err("特征提取失败，请正对镜头再试")
            return
        }

        val duplicated = state.repository.findByName(name) != null
        scope.launch {
            state.repository.upsert(FaceTemplate(name = name, embedding = embedding.toList()))
            nameInput = ""
            hint = if (duplicated) "「$name」已存在，已覆盖原模板" else "已注册「$name」"
            hintIsError = false
        }
    }

    val serviceMode = if (dual) "双进程" else "单进程"
    val servicePid = if (dual) (client?.serverPid ?: 0) else android.os.Process.myPid()
    val serviceConnected = !dual || (client?.connected == true)
    val modelReady = state.serviceState.modelReady || dual

    if (isLandscape) {
        Row(modifier = modifier.fillMaxSize()) {
            CameraStage(
                state = state,
                frame = frame,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight(),
            )
            RealtimeControls(
                snapshot = snapshot,
                permitsAvailable = permitsAvailable,
                permitLimit = state.permits.limit,
                inFlight = inFlight,
                dropped = dropped,
                processed = processed,
                serviceMode = serviceMode,
                servicePid = servicePid,
                serviceConnected = serviceConnected,
                modelReady = modelReady,
                hint = hint,
                hintIsError = hintIsError,
                nameInput = nameInput,
                onNameChange = { nameInput = it },
                onRegister = { register() },
                onOpenDebug = onOpenDebug,
                modifier = Modifier
                    .weight(0.55f)
                    .fillMaxHeight()
                    // 横屏高度有限，输入法弹起时右栏可滚动，注册按钮不会被裁掉
                    .verticalScroll(rememberScrollState()),
            )
        }
    } else {
        Column(modifier = modifier.fillMaxSize()) {
            CameraStage(
                state = state,
                frame = frame,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
            )
            RealtimeControls(
                snapshot = snapshot,
                permitsAvailable = permitsAvailable,
                permitLimit = state.permits.limit,
                inFlight = inFlight,
                dropped = dropped,
                processed = processed,
                serviceMode = serviceMode,
                servicePid = servicePid,
                serviceConnected = serviceConnected,
                modelReady = modelReady,
                hint = hint,
                hintIsError = hintIsError,
                nameInput = nameInput,
                onNameChange = { nameInput = it },
                onRegister = { register() },
                onOpenDebug = onOpenDebug,
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}

/** 相机画面区域：预览 + 叠加层，或模型加载/错误占位。 */
@Composable
private fun CameraStage(
    state: FaceViewModel,
    frame: FrameResult?,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier.background(Color.Black),
    ) {
        if (state.pipeline != null || state.dualProcess) {
            CameraPreview(
                modifier = Modifier.fillMaxSize(),
                permits = state.permits,
                metrics = state.metrics,
                mirrorEnabled = state.mirrorEnabled,
                liveThreshold = { state.liveThreshold },
                bufferReuse = { state.bufferReuse },
                processorProvider = state.processorProvider,
                templates = state.templatesProvider,
                inferenceThreads = state.inferenceThreads,
                onFrame = state::onFrame,
            )
            FaceOverlay(
                frame = frame,
                modifier = Modifier.fillMaxSize(),
            )
        } else {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    if (state.modelError == null) {
                        CircularProgressIndicator(Modifier.padding(bottom = 12.dp))
                        Text("正在加载三个模型…", fontSize = 13.sp, color = Color.White)
                    } else {
                        Text(
                            "模型加载失败",
                            fontSize = 15.sp,
                            color = MaterialTheme.colorScheme.error,
                        )
                        Text(
                            state.modelError ?: "",
                            fontSize = 12.sp,
                            textAlign = TextAlign.Center,
                            color = Color.White.copy(alpha = 0.7f),
                            modifier = Modifier.padding(horizontal = 32.dp, vertical = 8.dp),
                        )
                        Text(
                            "请确认 assets/models 下有 scrfd_500m.onnx / edgeface_s.onnx / minifasnet_v2.onnx",
                            fontSize = 11.sp,
                            textAlign = TextAlign.Center,
                            color = Color.White.copy(alpha = 0.5f),
                            modifier = Modifier.padding(horizontal = 32.dp),
                        )
                    }
                }
            }
        }
    }
}

/** 指标条 + 提示 + 注册输入 + 隐私说明。竖屏在预览下方，横屏在右栏。 */
@Composable
private fun RealtimeControls(
    snapshot: MetricsSnapshot,
    permitsAvailable: Int,
    permitLimit: Int,
    inFlight: Int,
    dropped: Long,
    processed: Long,
    serviceMode: String,
    servicePid: Int,
    serviceConnected: Boolean,
    modelReady: Boolean,
    hint: String?,
    hintIsError: Boolean,
    nameInput: String,
    onNameChange: (String) -> Unit,
    onRegister: () -> Unit,
    onOpenDebug: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(modifier = modifier) {
        StatusPanel(
            snapshot = snapshot,
            permitsAvailable = permitsAvailable,
            permitLimit = permitLimit,
            inFlight = inFlight,
            dropped = dropped,
            processed = processed,
            serviceMode = serviceMode,
            servicePid = servicePid,
            serviceConnected = serviceConnected,
            modelReady = modelReady,
            onOpenDebug = onOpenDebug,
        )

        if (hint != null) {
            Text(
                text = hint,
                color = if (hintIsError) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary,
                fontSize = 12.sp,
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 2.dp),
            )
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            OutlinedTextField(
                value = nameInput,
                onValueChange = onNameChange,
                singleLine = true,
                placeholder = { Text("输入名字", fontSize = 13.sp) },
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                modifier = Modifier.weight(1f),
            )
            Button(onClick = onRegister) { Text("注册") }
        }

        Text(
            text = "注册的人脸特征只保存在本机，不上传；请仅录入本人或已获授权的人脸。",
            fontSize = 10.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(start = 12.dp, end = 12.dp, bottom = 4.dp),
        )

        Spacer(Modifier.height(4.dp))
    }
}

/**
 * 常显指标条：三行，点开进调试抽屉。
 * 这里只放"随时想看到"的数字；配置开关和 IPC 明细在抽屉里。
 */
@Composable
private fun StatusPanel(
    snapshot: MetricsSnapshot,
    permitsAvailable: Int,
    permitLimit: Int,
    inFlight: Int,
    dropped: Long,
    processed: Long,
    serviceMode: String,
    servicePid: Int,
    serviceConnected: Boolean,
    modelReady: Boolean,
    onOpenDebug: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(MaterialTheme.colorScheme.surfaceVariant)
            .padding(horizontal = 12.dp, vertical = 6.dp),
    ) {
        Text(
            text = "FPS %.1f · 端到端 %dms · 丢帧 %d · 已处理 %d"
                .format(snapshot.analysisFps, snapshot.e2eP50, dropped, processed),
            fontSize = 11.sp,
            fontWeight = FontWeight.Medium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            text = "检测 %d · 活体 %d · 识别 %d ms · 脸数 %d"
                .format(snapshot.detectMs, snapshot.livenessMs, snapshot.recognizeMs, snapshot.faceCount),
            fontSize = 11.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                text = "$serviceMode · pid $servicePid · 在途 $inFlight/$permitLimit · 许可 $permitsAvailable · " +
                    when {
                        !serviceConnected -> "服务已断开"
                        modelReady -> "模型就绪"
                        else -> "模型加载中"
                    },
                fontSize = 11.sp,
                color = if (!serviceConnected) MaterialTheme.colorScheme.error
                else MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.weight(1f),
            )
            Text(
                text = "明细 ›",
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.primary,
                modifier = Modifier
                    .padding(start = 8.dp)
                    .clickable { onOpenDebug() },
            )
        }
    }
}

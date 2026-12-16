# FacialRecognitionHuman

《操作系统》综合实验 —— 基于 Android 的前置摄像头人脸检测、识别与活体检测。
三个深度学习模型全部在设备端 ONNX Runtime 上运行，不联网。

## 环境要求

| 项 | 版本 |
|---|---|
| Android Studio | 与工程实际一致 |
| Gradle / AGP | Gradle 9.6 / AGP 9.5.3 |
| Kotlin | 2.2.10 |
| compileSdk / targetSdk | 37 |
| minSdk | 33（Android 13） |
| JDK | 25（Android Studio 自带 jbr） |
| 推理后端 | ONNX Runtime Android 1.20.0 |
| ABI | arm64-v8a |

编译：

```bash
export JAVA_HOME="D:/Program Files/Android/Android Studio/jbr"
./gradlew :app:assembleDebug
```

产物：`app/build/outputs/apk/debug/app-debug.apk`

> 如果 Gradle 卡在依赖解析，加 `--offline` 用本地缓存。

## 三个模型

模型文件放在 `app/src/main/assets/models/`，随 APK 一起打包。

| 模型 | 文件 | 输入 | 输出 | 来源 |
|---|---|---|---|---|
| SCRFD-500M-KPS 人脸检测 | `scrfd_500m.onnx` | `[1,3,?,?]`（动态，默认 640，可切 320） | 9 个：3×stride(8/16/32) 的 score / bbox / kps | huggingface `kasireddy08/SCRFD_500m` |
| EdgeFace-S 特征提取 | `edgeface_s.onnx` | `[1,3,112,112]` | `fc1 [1,512]` | huggingface `subhashhhhhh/lumen-faces-edgeface` |
| MiniFASNetV2 活体 | `minifasnet_v2.onnx` | `[1,3,80,80]` | `[1,3]`（真人/打印/重放） | 官方 `2.7_80x80_MiniFASNetV2.pth` 用 torch 转 opset 11 |

**与要求的差异，如实说明**：要求推荐 EdgeFace-XXS，但官方只发布了 `.pt` 权重，没有公开 ONNX。
这里使用同系列 EdgeFace-S，输入输出接口完全一致（112×112 → 512 维），换成 XXS 的 onnx 只需替换 assets 文件，代码无需改动。

许可：EdgeFace 为 CC-BY-NC-SA-4.0，仅用于教学实验，不得商用。

## 数据流

```
相机 (CameraX, 640x480 RGBA)
  → camera-analysis 线程：Semaphore 申请许可 + 像素接管 + 立刻归还 ImageProxy
  → inference-worker 线程池：旋转 → SCRFD 检测 → 5 点对齐(112) → MiniFASNetV2 活体 → EdgeFace 特征 → 余弦匹配
  → StateFlow 单帧结果
  → UI 只渲染（Canvas 画框 + 关键点 + 框内标签）
```

活体排在识别之前（先裁块判活体，再对齐提特征），但**活体的结论不切断识别**：
识别始终执行，活体只决定「是否显示名字」与「是否允许注册」。这样做是因为活体分数逐帧会抖，
逐帧门控会让真人遇到反光/逆光就丢名字；攻击帧的阻断放在 UI 与注册闸口，不靠少跑一次推理。
代价是攻击帧也会多跑一次 512 维推理，约 12 ms，占端到端 2.7%。

## 操作系统机制落点（答辩对照）

| 要求 | 代码位置 |
|---|---|
| 双进程 + Binder IPC | `ipc/InferenceService.kt`（`android:process=":inference"`）、`ipc/IFaceInference.aidl`、`ipc/InferenceClient.kt` |
| 线程分工 | `camera/CameraPreview.kt`（`camera-analysis` / `inference-w1`…，默认 1 个推理 worker）；抽屉「资源」里能逐个看到线程名与 CPU 占比 |
| Semaphore 生产者—消费者 | `core/FramePermits.kt`（按帧计许可，满则丢帧，`finally` 必释放） |
| 信号量动态状态 | 调试抽屉：许可可用/上限、在途任务、已处理帧、丢帧数 |
| IPC 请求编号/时间/PID/异常 | `FaceReply.requestId / clientSendMs / serverRecvMs / serverElapsedMs / serverPid / errorCode` |
| IPC 时延四段分解 | 抽屉「进程与 IPC」：本地排队 / 去程 / 服务端推理 / 回程，四项相加 ≈ 总时延 |
| 异常状态 | 抽屉「服务端异常 / 最近错误码」：`0 正常 / 1 解码失败 / 2 推理异常`，与「没有人脸」分开计数 |
| 故障隔离演练 | 抽屉「杀掉推理进程」；实现 `onServiceDisconnected` + `onBindingDied` + `onNullBinding`，断连次数可数 |
| 单/双进程对比 | 调试抽屉「双进程模式」开关；切双进程时主进程主动释放 session |
| I/O 事件链 | 三段独立计时：帧到达→拿到许可、许可→worker 开始、推理本体；抽屉「I/O 事件链」展示 |
| 资源指标 | 抽屉「资源」：主进程与 `:inference` 各自的 PSS、CPU%（读 `/proc/<pid>/task/*/stat` 差分）及活跃线程 CPU%，双进程时另有合计 |
| 知情同意 | 实时页注册区下方固定提示：特征仅存本机、只录本人或已授权人脸；`allowBackup=false`，特征不进云备份 |

## 架构

| 层 | 实现 |
|---|---|
| UI | Compose + `Scaffold` + `NavigationBar` + **`NavHost`**（navigation-compose），两个 destination：`realtime` / `gallery` |
| 状态 | `FaceViewModel`（AndroidViewModel）：持 `mutableStateOf` 与 `StateFlow`，加载模型、驱动状态；旋转不重建 session |
| 数据 | `FaceRepository` + **DataStore**（Preferences，整表 JSON 序列化到单个 key），非 Room |
| 相机/推理 | `camera/` 与 `ml/` 不属于 MVVM 三层，由 ViewModel 持有 pipeline、CameraPreview 绑定生命周期 |

底部 tab 用 `popUpTo(startDestination) { saveState = true }` + `launchSingleTop` + `restoreState`，
既不会把两页堆成越来越长的返回栈，切回来又能恢复各自的滚动位置与未提交输入。

## 界面

- **实时**：前置预览，框内左上角显示「名字 + 相似度」「LIVE/SPOOF + 分数」；下方三行常显指标（FPS、端到端、丢帧、三阶段耗时、进程 PID、在途/许可）；再下是注册输入框。
- **人脸库**：全部已录入名字，右侧 X 删除，DataStore 持久化。
- **调试抽屉**：点指标条右侧「明细 ›」拉起，含进程/IPC/线程/信号量明细和实验开关。

## 摄像头 I/O 事件链

要求里让画出分层链路，这里把它落到具体代码与可观测点上：

```
硬件事件 / 驱动
  └─ Sensor 行中断、DMA 写入 buffer
        │  （应用层不可见，需内核 trace / Perfetto 的 camera 分类）
        ▼
Camera HAL / cameraserver（独立系统进程）
        │  BufferQueue 出队
        ▼
CameraX / Camera2 框架
        │  ImageAnalysis.STRING_KEEP_ONLY_LATEST
        ▼
应用回调  FaceAnalyzer.analyze()                 ← t0 帧到达
        │  FramePermits.tryAcquire()               ← t1 拿到许可（许可满则丢帧）
        │  copyRgbaToPixels() + image.close()
        ▼
任务投递  inference-worker 线程池                 ← t2 真正开始执行
        │  （t1→t2 即"许可 → worker 开始"的排队等待）
        ▼
模型推理  FacePipeline.analyze()                  ← t3→t4 检测/活体/识别
        ▼
UI 更新   StateFlow → Compose Canvas 重绘
```

三段等待（t0→t1、t1→t2、t3→t4）都在调试抽屉的「I/O 事件链」里实时显示；`e2eMs` 是 t0→结果回调的总时长。

> 普通应用拿不到硬件 IRQ 轨迹，也不能自己写中断服务程序。这里分析的是**中断驱动 I/O 的可观测路径**：硬件中断 → 驱动 → HAL → 框架回调 → 应用任务调度，越靠下的层只能在 Perfetto 里看到。

## 扩展优化（选做三）

两项优化都做成了**运行时开关**（调试抽屉「扩展优化」区），可以在同一台设备上交替切换做前后对照，不用重编。

| | 实现 | 关掉时 | 测什么 |
|---|---|---|---|
| 模型侧：检测输入分辨率 | SCRFD 输入 640 ↔ 320（模型输入是动态维度 `[1,3,?,?]`，同一 session 两种尺寸都能跑，anchor 推导随尺寸变化） | 640 | 检测延迟、端到端、小脸召回 |
| 系统侧：像素缓冲复用 | `IntArray`/`ByteArray` 从池里借还 | 每帧新建约 6MB（1.2MB 像素 + 4.7MB 拷贝缓冲） | 丢帧数、有效 FPS、PSS、P50/P95 |

模拟器上的一次快速对照（单张 512×512 单人图，预热后）：

```
inputSize 640: faces=1  50ms
inputSize 320: faces=1  17ms      ← 约 3 倍，未丢脸
```

> 这只是链路正确的证据，**不能当实验数据**。真机上 320 的小脸召回可能下降，必须用同一场景（同距离、同光照）分别在两种设置下测量并记录误检/漏检。

采集顺序建议：先开基线（640 + 复用关）跑 60 秒记录状态条与抽屉数值，再逐项切换，每档都清一次计数（抽屉「清零计数」）。

## 实测记录

以下数据来自 **x86_64 Android 模拟器**，仅用于确认链路正确性，不能当验收数据 —— 真机数据必须在固定机型上重新采集。

三模型冒烟测试（`./gradlew :app:connectedDebugAndroidTest`，输入为 assets 里一张 512×512 正面人脸图）：

```
detect: faces=1  detectMs=58  liveMs=6  recMs=9
face[0] box=(207.1, 186.5, 356.2, 392.2)  score=0.8097
        5 关键点 = (269.5,269.4)(334.2,271.5)(313.0,318.6)(270.6,346.3)(319.1,347.9)
self-match: name=self  sim≈1.000
softmax=[0.0001, 0.8731, 0.1268]   realClassIndex=2 → liveScore=0.127
```

- SCRFD 解码与 NMS 正确：单人图 NMS 后恰好 1 张脸，置信度 0.81，5 点落位合理。
- 识别：同一张脸与自己的模板余弦≈1.00，**但自匹配为 1.0 并不能证明特征可用** —— 特征退化成常数时它同样是 1.0。
  真正的判据是新增的 `embeddingMustDependOnInput`：人脸与纯白图的余弦必须 < 0.5（实测 0.11）。
- 活体：**这张数字图片被判为"打印攻击"（第 2 项 0.873）**，而真机前摄的真人第 3 项（index 2）主导，因此 `realClassIndex` 固定为 2。

  > 这恰好是一个可用的"误判/局限"样例：反欺骗模型看的是成像纹理，把数字图片判成打印攻击是符合预期的；但同一张图在屏幕翻拍场景下也可能被误判。

  四种输入（黑/白/灰/真人）给出四种不同输出，说明张量确实参与计算：黑 0.008、白 0.304、灰 0.248、真人 0.873（第 2 项）。

活体这块踩过三个坑，识别模型还有一个二次归一化的坑，都写进「已知限制」，换模型时务必重跑 `LivenessInputTest` 与 `embeddingMustDependOnInput`。

双进程（`/proc` 实测）：

```
主进程   pid 20879  com.example.facialrecognitionhuman
推理进程 pid 21001  com.example.facialrecognitionhuman:inference
状态条：双进程 · pid 21001 · 端到端 116~129ms · 检测 53~65ms
杀掉推理进程后 → 断连次数 +1 → 系统重新拉起 21085 → 客户端 onBindingDied/onServiceConnected 自动重连
```

抽屉里能同时看到主进程与 `:inference` 的 PSS、CPU% 与合计值 —— 单看主进程会漏掉模型占的那一份内存。

## 如何验证

```bash
# 三模型冒烟测试（需要连着设备/模拟器）
./gradlew :app:connectedDebugAndroidTest

# 看 IPC 与进程
adb shell ps -A | grep facialrecognition
```

真机首次运行请依次确认：
1. 预览画面正常，人脸框位置左右与画面一致。框与脸左右错位（偏离约等于脸到中线距离的两倍）说明镜像处理与这台设备的 PreviewView 行为不符，改 `FaceViewModel.mirrorEnabled`。
2. 框内标签贴着框内左上角，不出界。
3. 真人站在镜头前，框内应显示 `LIVE 0.xx`（`realClassIndex` 已按真机实测固定为 2）。若真人仍被判 SPOOF，看抽屉里的 `活体 softmax`：真人时第 3 项应明显最大，若三项不随画面变化则说明输入没进模型，按「已知限制 1」排查。
4. 单人、正对镜头，输入名字点注册 → 人脸库出现该名字 → 回到实时页应能认出名字与相似度。

## 已知限制

1. **活体预处理有三个坑，且症状都一样：任何画面都输出同一个常数（通常 `[0,0,1]`）**，看起来像"模型把所有人都判成攻击"，实际是输入根本没进模型。
   - 归一化：MiniFASNetV2 必须送 **0-255 原始像素**，不能 `/255`。判据是模型第一层 `bn1.running_var ≈ 923` —— 训练输入就是 0-255 量级，归一化会把第一层 BN 输出压成常数。
   - 缓冲区：ORT 1.20 的 `createTensor(env, FloatBuffer, shape)` **读不到 `allocateDirect` 的 buffer**，会静默送 0 进模型。必须用 `FloatBuffer.allocate()` 堆内存。
   - 图格式：torch 新导出器（opset 18）产出的图在 ORT 1.20 上也会退化成常数；用 `dynamo=False` 重新导出成 opset 11 正常。
   - 排查方法：`LivenessInputTest` 用黑/白/灰/真人四种输入跑一遍，输出必须互不相同，否则就是上面三条之一。
2. **识别模型的二次归一化**：`edgeface_s.onnx` 图首自带 `Sub(127.5)` 与 `Div(127.5)`，
   所以外部必须送 **0-255 原始像素 + BGR**。若再按训练脚本做一次 `(x-127.5)/127.5`，
   所有输入会被压成近似同一个向量 —— 不同人余弦 0.98、纯白图 0.99，等于"谁都能认成谁"。
   危险之处在于**自匹配仍然恒为 1.0**，只有拿"无关图像"做反例才能发现；
   现在由 `embeddingMustDependOnInput` 钉住（人脸 vs 纯白图必须 < 0.5）。
3. **双进程逐帧走 JPEG q70**（约 40KB），是为了避开 Binder 1MB 事务上限；整幅 RGBA 是 1.2MB 会抛 `TransactionTooLargeException`。压缩开销计入端到端延迟。
4. **推理已无锁并行**：`FacePipeline` 去掉了 `synchronized`，三个模型类的输入缓冲改为按次借还的 `ScratchPool`（每次调用独占一份局部缓冲，并发互不覆盖），`lastAligned`/`lastEmbeddings`/`lastLargestEmbedding` 等“最近一帧”共享槽位已删除，注册特征与 softmax 都随帧结果（`FrameResult`）返回；`close()` 用 active 计数等在途推理归零后再关 session。ONNX session 共享即可并发 `run`，不需要每线程一份 session。推理线程池默认 **1**（串行基线），调试抽屉可切 2/4 做线程对照；双进程的 `ipc-call` 也改为可扩容线程池，否则请求仍会排成一条队。
5. **故障演练**中杀掉推理进程后，Android 会因 `BIND_AUTO_CREATE` 立刻重建服务，所以状态条上的"服务已断开"只闪一两帧。
   要看稳定的证据请读抽屉里的**断连次数**（`onServiceDisconnected` / `onBindingDied` 各计一次），它不受重连速度影响。
6. **限流开关只有 2 帧与 16 帧两档**，16 帧不是"无限流"，只是把排队拉长到能看出延迟上升；放宽时 IPC 超时同步从 2s 调到 8s，否则测到的是超时而不是排队。
7. **APK 同时包含 arm64-v8a 与 x86_64**（便于模拟器验证），release 验收版应只留 arm64 以减小体积。
8. **未完成**：Perfetto/Profiler 抓取、各对照实验的真机原始数据。这些必须在固定真机上采集，代码里没有伪造任何数字。

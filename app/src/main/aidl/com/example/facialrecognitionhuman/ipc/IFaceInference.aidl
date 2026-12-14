package com.example.facialrecognitionhuman.ipc;

import com.example.facialrecognitionhuman.ipc.FaceReply;

/**
 * 主进程 -> 推理进程的 Binder 接口。
 *
 * infer 只传 JPEG 压缩后的帧（640x480 约 40KB），不传整幅 RGBA。
 * 整帧 RGBA 是 1.2MB，直接过 Binder 会撞上 1MB 事务上限。
 */
interface IFaceInference {

    /**
     * 送一帧做检测+活体+识别，返回结果与服务端耗时。
     *
     * @param clientSendMs 客户端发出时刻（SystemClock.elapsedRealtime，全设备同一时钟）。
     *        服务端回填收到时刻，两边相减即可把「去程传输」与「本地排队」分开。
     */
    FaceReply infer(in byte[] jpeg, int width, int height, int rotation, long seq, long clientSendMs) = 1;

    /** 主进程模板库变化后推给服务端，embeddings 按 dims 分段拼接。 */
    void updateTemplates(in String[] names, in float[] embeddings, in int[] dims) = 2;

    /** 最近一次推理中最大那张脸的特征向量，注册用。空数组表示没有。 */
    float[] lastEmbedding() = 3;

    /** 服务端进程 PID，状态页要展示。 */
    int serverPid() = 4;

    /** 仅用于故障演练：让推理进程自杀，验证断连后的提示与重连。 */
    void killSelf() = 5;
}

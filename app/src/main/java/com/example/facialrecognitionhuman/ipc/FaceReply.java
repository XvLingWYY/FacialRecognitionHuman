package com.example.facialrecognitionhuman.ipc;

import android.os.Parcel;
import android.os.Parcelable;

/**
 * 一次 IPC 推理的完整应答。
 *
 * 除结果外还带四类证据，用于「记录请求编号、发送/接收时间、进程 PID 和异常状态」：
 *  - requestId / serverPid         请求编号与处理进程
 *  - clientSendMs / serverRecvMs   发送与接收时刻（同一 elapsedRealtime 时钟）
 *  - serverElapsedMs               服务端推理本体耗时
 *  - errorCode / errorMessage      异常状态：0 正常，非 0 见下方常量
 */
public class FaceReply implements Parcelable {

    /** 正常返回（包括「画面里没有人脸」这种合法结果）。 */
    public static final int OK = 0;
    /** JPEG 解码失败或入参为空。 */
    public static final int ERR_DECODE = 1;
    /** 推理过程抛异常。 */
    public static final int ERR_INFER = 2;

    public long requestId;
    public int serverPid;
    public long serverElapsedMs;
    public long clientSendMs;
    public long serverRecvMs;
    public int errorCode = OK;
    public String errorMessage;
    public long detectMs;
    public long liveMs;
    public long recognizeMs;
    public FaceParcel[] faces = new FaceParcel[0];
    /** 本帧面积最大那张脸的 512 维特征（注册用），随应答一起回传，避免"最近一次"串帧。 */
    public float[] largestEmbedding;

    public FaceReply() {
    }

    protected FaceReply(Parcel in) {
        requestId = in.readLong();
        serverPid = in.readInt();
        serverElapsedMs = in.readLong();
        clientSendMs = in.readLong();
        serverRecvMs = in.readLong();
        errorCode = in.readInt();
        errorMessage = in.readString();
        detectMs = in.readLong();
        liveMs = in.readLong();
        recognizeMs = in.readLong();
        faces = in.createTypedArray(FaceParcel.CREATOR);
        if (faces == null) faces = new FaceParcel[0];
        largestEmbedding = in.createFloatArray();
    }

    public static final Creator<FaceReply> CREATOR = new Creator<FaceReply>() {
        @Override
        public FaceReply createFromParcel(Parcel in) {
            return new FaceReply(in);
        }

        @Override
        public FaceReply[] newArray(int size) {
            return new FaceReply[size];
        }
    };

    @Override
    public void writeToParcel(Parcel dest, int flags) {
        dest.writeLong(requestId);
        dest.writeInt(serverPid);
        dest.writeLong(serverElapsedMs);
        dest.writeLong(clientSendMs);
        dest.writeLong(serverRecvMs);
        dest.writeInt(errorCode);
        dest.writeString(errorMessage);
        dest.writeLong(detectMs);
        dest.writeLong(liveMs);
        dest.writeLong(recognizeMs);
        dest.writeTypedArray(faces, flags);
        dest.writeFloatArray(largestEmbedding);
    }

    @Override
    public int describeContents() {
        return 0;
    }
}

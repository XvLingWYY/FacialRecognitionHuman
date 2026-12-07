package com.example.facialrecognitionhuman.ipc;

import android.os.Parcel;
import android.os.Parcelable;

/**
 * 一次 IPC 推理的完整应答。
 * 除了结果，还带服务端 PID 和分段耗时 —— 这两项是答辩时要展示的 IPC 证据。
 */
public class FaceReply implements Parcelable {

    public long requestId;
    public int serverPid;
    public long serverElapsedMs;
    public long detectMs;
    public long liveMs;
    public long recognizeMs;
    public FaceParcel[] faces = new FaceParcel[0];

    public FaceReply() {
    }

    protected FaceReply(Parcel in) {
        requestId = in.readLong();
        serverPid = in.readInt();
        serverElapsedMs = in.readLong();
        detectMs = in.readLong();
        liveMs = in.readLong();
        recognizeMs = in.readLong();
        faces = in.createTypedArray(FaceParcel.CREATOR);
        if (faces == null) faces = new FaceParcel[0];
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
        dest.writeLong(detectMs);
        dest.writeLong(liveMs);
        dest.writeLong(recognizeMs);
        dest.writeTypedArray(faces, flags);
    }

    @Override
    public int describeContents() {
        return 0;
    }
}

package com.example.facialrecognitionhuman.ipc;

import android.os.Parcel;
import android.os.Parcelable;

/**
 * 跨进程传输的单张人脸结果。
 * 坐标是正向图归一化坐标（0..1），已经算好镜像，主进程直接拿来画框。
 */
public class FaceParcel implements Parcelable {

    public float left;
    public float top;
    public float right;
    public float bottom;
    public float[] landmarks = new float[10];
    public float detectScore;
    public float liveScore;
    public String name;
    public float similarity;

    public FaceParcel() {
    }

    protected FaceParcel(Parcel in) {
        left = in.readFloat();
        top = in.readFloat();
        right = in.readFloat();
        bottom = in.readFloat();
        landmarks = in.createFloatArray();
        detectScore = in.readFloat();
        liveScore = in.readFloat();
        name = in.readString();
        similarity = in.readFloat();
    }

    public static final Creator<FaceParcel> CREATOR = new Creator<FaceParcel>() {
        @Override
        public FaceParcel createFromParcel(Parcel in) {
            return new FaceParcel(in);
        }

        @Override
        public FaceParcel[] newArray(int size) {
            return new FaceParcel[size];
        }
    };

    @Override
    public void writeToParcel(Parcel dest, int flags) {
        dest.writeFloat(left);
        dest.writeFloat(top);
        dest.writeFloat(right);
        dest.writeFloat(bottom);
        dest.writeFloatArray(landmarks);
        dest.writeFloat(detectScore);
        dest.writeFloat(liveScore);
        dest.writeString(name);
        dest.writeFloat(similarity);
    }

    @Override
    public int describeContents() {
        return 0;
    }
}

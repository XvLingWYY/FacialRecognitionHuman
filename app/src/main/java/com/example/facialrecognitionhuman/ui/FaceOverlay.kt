package com.example.facialrecognitionhuman.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.layout
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.border
import com.example.facialrecognitionhuman.core.FaceGeometry
import com.example.facialrecognitionhuman.core.FaceHit
import com.example.facialrecognitionhuman.core.FrameResult
import kotlin.math.roundToInt

private val ColorLiveOk = Color(0xFF2E7D32)
private val ColorLiveFail = Color(0xFFC62828)
private val ColorUnknown = Color(0xFF546E7A)

/**
 * 预览上的框、关键点和标签。
 *
 * 标签贴在框内左上角，再用 Modifier.layout 把实际测量出的尺寸 clamp 进画面 ——
 * 不靠猜文字宽度，也不会有标签被裁掉的情况。
 */
@Composable
fun FaceOverlay(
    frame: FrameResult?,
    modifier: Modifier = Modifier,
) {
    if (frame == null || frame.faces.isEmpty()) {
        Box(modifier)
        return
    }

    BoxWithConstraints(modifier) {
        val viewW = constraints.maxWidth.toFloat()
        val viewH = constraints.maxHeight.toFloat()

        Canvas(Modifier.fillMaxSize()) {
            frame.faces.forEach { face ->
                val rect = FaceGeometry.normalizedToView(
                    norm = face.box,
                    imageWidth = frame.imageWidth,
                    imageHeight = frame.imageHeight,
                    rotation = frame.rotation,
                    viewWidth = size.width,
                    viewHeight = size.height,
                )
                val color = face.color()
                drawRect(
                    color = color,
                    topLeft = rect.topLeft,
                    size = Size(rect.width, rect.height),
                    style = Stroke(width = 2.dp.toPx()),
                )
                face.landmarks.forEach { kp ->
                    val p = FaceGeometry.normalizedPointToView(
                        norm = kp,
                        imageWidth = frame.imageWidth,
                        imageHeight = frame.imageHeight,
                        rotation = frame.rotation,
                        viewWidth = size.width,
                        viewHeight = size.height,
                    )
                    drawCircle(color = color, radius = 2.5.dp.toPx(), center = p)
                }
            }
        }

        frame.faces.forEach { face ->
            val rect = FaceGeometry.normalizedToView(
                norm = face.box,
                imageWidth = frame.imageWidth,
                imageHeight = frame.imageHeight,
                rotation = frame.rotation,
                viewWidth = viewW,
                viewHeight = viewH,
            )
            FaceTag(
                face = face,
                anchorX = rect.left + 4.dp.value,
                anchorY = rect.top + 4.dp.value,
                viewWidth = viewW,
                viewHeight = viewH,
            )
        }
    }
}

@Composable
private fun FaceTag(
    face: FaceHit,
    anchorX: Float,
    anchorY: Float,
    viewWidth: Float,
    viewHeight: Float,
) {
    val nameColor = face.color()
    Column(
        modifier = Modifier
            .layout { measurable, constraints ->
                val placeable = measurable.measure(constraints)
                val x = anchorX.roundToInt().coerceIn(0, (viewWidth - placeable.width).roundToInt().coerceAtLeast(0))
                val y = anchorY.roundToInt().coerceIn(0, (viewHeight - placeable.height).roundToInt().coerceAtLeast(0))
                layout(placeable.width, placeable.height) { placeable.place(x, y) }
            }
    ) {
        Text(
            text = buildString {
                append(face.name ?: "未知")
                if (face.name != null) append(' ').append("%.2f".format(face.similarity))
            },
            color = Color.White,
            fontSize = 11.sp,
            fontWeight = FontWeight.Medium,
            modifier = Modifier
                .clip(RoundedCornerShape(3.dp))
                .background(nameColor)
                .padding(horizontal = 5.dp, vertical = 1.dp),
        )
        Text(
            text = buildString {
                if (face.livenessOk) {
                    append("LIVE %.2f".format(face.livenessScore))
                } else {
                    append("SPOOF %.2f".format(face.livenessScore))
                }
                // 检测置信度按要求的四项展示之一
                append(" · det %.2f".format(face.detectScore))
            },
            color = face.color(),
            fontSize = 10.sp,
            modifier = Modifier
                .padding(top = 2.dp)
                .clip(RoundedCornerShape(3.dp))
                .background(Color.Black.copy(alpha = 0.55f))
                .border(0.5.dp, face.color(), RoundedCornerShape(3.dp))
                .padding(horizontal = 5.dp, vertical = 1.dp),
        )
    }
}

/** 统一配色：活体不过=红，认出来=绿，其余=灰。多脸时不按人分配颜色。 */
private fun FaceHit.color(): Color = when {
    !livenessOk -> ColorLiveFail
    name != null -> ColorLiveOk
    else -> ColorUnknown
}

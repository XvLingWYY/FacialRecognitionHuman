package com.example.facialrecognitionhuman.ui.pages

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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.facialrecognitionhuman.data.model.FaceTemplate
import com.example.facialrecognitionhuman.viewmodel.FaceViewModel
import kotlinx.coroutines.launch

/**
 * 人脸库：列出全部已录入名字，右侧 X 删除。
 * 订阅 StateFlow，删除后列表和识别用到的模板快照同时失效。
 *
 * 竖屏：标题栏在上，名单在下。
 * 横屏：左右分栏，左栏是库概要和说明，右栏是名单列表。
 */
@Composable
fun GalleryPage(
    state: FaceViewModel,
    modifier: Modifier = Modifier,
) {
    val templates by state.repository.templates.collectAsState()
    val scope = rememberCoroutineScope()
    val onRemove: (String) -> Unit = { id ->
        scope.launch { state.repository.remove(id) }
    }

    if (isLandscapeLayout()) {
        Row(modifier = modifier.fillMaxSize()) {
            GallerySummary(
                count = templates.size,
                modifier = Modifier
                    .weight(0.55f)
                    .fillMaxHeight()
                    .padding(horizontal = 20.dp, vertical = 16.dp),
            )
            VerticalDivider()
            GalleryList(
                templates = templates,
                onRemove = onRemove,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight(),
            )
        }
    } else {
        Column(modifier = modifier.fillMaxSize()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text("已录入 ${templates.size} 人", fontSize = 15.sp, fontWeight = FontWeight.Medium)
                if (templates.isNotEmpty()) {
                    Text(
                        text = "余弦阈值 0.45",
                        fontSize = 11.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
            HorizontalDivider()
            GalleryList(
                templates = templates,
                onRemove = onRemove,
                modifier = Modifier.fillMaxSize(),
            )
        }
    }
}

/** 横屏左栏：库概要 + 说明。 */
@Composable
private fun GallerySummary(
    count: Int,
    modifier: Modifier = Modifier,
) {
    Column(modifier = modifier) {
        Text("人脸库", fontSize = 18.sp, fontWeight = FontWeight.Medium)
        Spacer(Modifier.height(12.dp))
        Text("已录入 $count 人", fontSize = 15.sp, fontWeight = FontWeight.Medium)
        if (count > 0) {
            Text(
                text = "余弦阈值 0.45",
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(top = 2.dp),
            )
        }
        Spacer(Modifier.height(16.dp))
        Text(
            text = "特征只保存在本机，不上传。删除后该模板立即失效，实时页不再识别出对应名字。",
            fontSize = 12.sp,
            lineHeight = 18.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

/** 名单列表 / 空状态，竖屏与横屏右栏共用。 */
@Composable
private fun GalleryList(
    templates: List<FaceTemplate>,
    onRemove: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    if (templates.isEmpty()) {
        Box(modifier, contentAlignment = Alignment.Center) {
            Text(
                "还没有录入任何人脸\n到实时页输入名字后点注册",
                fontSize = 13.sp,
                textAlign = TextAlign.Center,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    } else {
        LazyColumn(modifier) {
            items(templates, key = { it.id }) { template ->
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 16.dp, end = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = template.name,
                        fontSize = 15.sp,
                        modifier = Modifier
                            .weight(1f)
                            .padding(vertical = 14.dp),
                    )
                    IconButton(onClick = { onRemove(template.id) }) {
                        Icon(
                            imageVector = Icons.Default.Close,
                            contentDescription = "删除 ${template.name}",
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
            }
        }
    }
}

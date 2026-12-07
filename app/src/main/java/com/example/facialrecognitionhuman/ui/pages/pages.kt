package com.example.facialrecognitionhuman.ui.pages

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Face
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.facialrecognitionhuman.ui.FaceViewModel

/**
 * 两页 + 一个调试抽屉。
 * 切到人脸库时实时页会被销毁，相机随之释放；切回来重新绑定 —— 这是有意的，不在两边同时占着相机。
 */
@Composable
fun MainCompose() {
    // ViewModel 跨配置变更存活：旋转屏幕不会重载模型、不清空计数
    val state: FaceViewModel = viewModel()
    var tab by remember { mutableIntStateOf(0) }
    var showDebug by remember { mutableStateOf(false) }

    // 没上 NavHost，但切页同样要保住各页自己的可保存状态（列表滚动位置、未提交的输入）。
    // 每页离开组合时 remember 会被丢弃，只有 rememberSaveable 的内容会被这个 holder 收好。
    val tabStateHolder = rememberSaveableStateHolder()

    Scaffold(
        bottomBar = {
            NavigationBar {
                NavigationBarItem(
                    selected = tab == 0,
                    onClick = { tab = 0 },
                    icon = { Icon(Icons.Default.Videocam, contentDescription = null) },
                    label = { Text("实时") },
                )
                NavigationBarItem(
                    selected = tab == 1,
                    onClick = { tab = 1 },
                    icon = { Icon(Icons.Default.Face, contentDescription = null) },
                    label = { Text("人脸库") },
                )
            }
        }
    ) { innerPadding ->
        Box(Modifier.fillMaxSize().padding(innerPadding)) {
            // key 用 tab：切走时保存、切回时恢复；相机不受影响，仍随 DisposableEffect 释放重绑
            tabStateHolder.SaveableStateProvider(tab) {
                when (tab) {
                    0 -> RealtimePage(
                        state = state,
                        onOpenDebug = { showDebug = true },
                    )
                    else -> GalleryPage(state = state)
                }
            }
        }
    }

    if (showDebug) {
        DebugSheet(state = state, onDismiss = { showDebug = false })
    }
}

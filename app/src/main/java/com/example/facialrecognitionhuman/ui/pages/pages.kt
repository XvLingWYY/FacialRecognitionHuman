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
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import com.example.facialrecognitionhuman.ui.AppState

/**
 * 两页 + 一个调试抽屉。
 * 切到人脸库时实时页会被销毁，相机随之释放；切回来重新绑定 —— 这是有意的，不在两边同时占着相机。
 */
@Composable
fun MainCompose() {
    val context = LocalContext.current
    val state = remember { AppState(context.applicationContext) }
    var tab by remember { mutableIntStateOf(0) }
    var showDebug by remember { mutableStateOf(false) }

    LaunchedEffect(Unit) {
        state.repository.load()
        state.loadModels()
    }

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
            when (tab) {
                0 -> RealtimePage(
                    state = state,
                    onOpenDebug = { showDebug = true },
                )
                else -> GalleryPage(state = state)
            }
        }
    }

    if (showDebug) {
        DebugSheet(state = state, onDismiss = { showDebug = false })
    }
}

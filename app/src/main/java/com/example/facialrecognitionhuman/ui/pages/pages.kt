package com.example.facialrecognitionhuman.ui.pages

import android.content.res.Configuration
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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.NavHostController
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.example.facialrecognitionhuman.viewmodel.FaceViewModel

/** 路由表。集中一处，避免字符串散落。 */
private object Route {
    const val REALTIME = "realtime"
    const val GALLERY = "gallery"
}

/**
 * 两页 + 一个调试抽屉，由 NavHost 承载。
 *
 * 切到人脸库时实时页会离开组合，相机随之释放；切回来重新绑定 —— 这是有意的，
 * 不在两边同时占着相机。
 *
 * 底部 tab 的切换用 popUpTo(startDestination) + restoreState，保证：
 * 1. 不会把两页堆成一个越来越长的返回栈；
 * 2. 切回来能恢复各页自己的可保存状态（列表滚动位置、未提交的输入）。
 */
@Composable
fun MainCompose() {
    // ViewModel 跨配置变更存活：旋转屏幕不会重载模型、不清空计数
    val state: FaceViewModel = viewModel()
    val navController = rememberNavController()
    var showDebug by remember { mutableStateOf(false) }

    val backStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = backStackEntry?.destination?.route

    Scaffold(
        bottomBar = {
            NavigationBar {
                NavigationBarItem(
                    selected = currentRoute == Route.REALTIME,
                    onClick = { navController.switchTab(Route.REALTIME) },
                    icon = { Icon(Icons.Default.Videocam, contentDescription = null) },
                    label = { Text("实时") },
                )
                NavigationBarItem(
                    selected = currentRoute == Route.GALLERY,
                    onClick = { navController.switchTab(Route.GALLERY) },
                    icon = { Icon(Icons.Default.Face, contentDescription = null) },
                    label = { Text("人脸库") },
                )
            }
        }
    ) { innerPadding ->
        NavHost(
            navController = navController,
            startDestination = Route.REALTIME,
            modifier = Modifier.padding(innerPadding),
        ) {
            composable(Route.REALTIME) {
                RealtimePage(
                    state = state,
                    onOpenDebug = { showDebug = true },
                )
            }
            composable(Route.GALLERY) {
                GalleryPage(state = state)
            }
        }
    }

    if (showDebug) {
        DebugSheet(state = state, onDismiss = { showDebug = false })
    }
}

/**
 * 横屏判定。两个页面横屏时都改为左右分栏，竖屏保持上下堆叠。
 * 以系统 configuration 的 orientation 为准，与 PreviewView / Activity 的旋转口径一致。
 */
@Composable
internal fun isLandscapeLayout(): Boolean =
    LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE

/**
 * tab 式跳转：回退到起始目的地并保存它的状态，同一目的不重复入栈。
 * 不这么写的话，来回点两页会把返回栈堆到几十层，返回键要按几十次才能退出。
 */
private fun NavHostController.switchTab(route: String) {
    navigate(route) {
        popUpTo(graph.findStartDestination().id) { saveState = true }
        launchSingleTop = true
        restoreState = true
    }
}

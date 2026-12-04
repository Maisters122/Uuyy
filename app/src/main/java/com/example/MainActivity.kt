package com.example

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.SystemClock
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.service.DetectorCoordinator
import com.example.service.DetectorSessionState
import com.example.service.GestureDetectorService
import com.example.ui.MainViewModel
import com.example.ui.screens.DetectorScreen
import com.example.ui.theme.GestoCamTheme
import kotlinx.coroutines.Job
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.selects.select
import kotlinx.coroutines.withTimeoutOrNull

class MainActivity : ComponentActivity() {
  companion object {
    const val ACTION_START_FROM_TILE = "com.example.action.START_FROM_TILE"
  }

  private var pendingTileStart by mutableStateOf(false)
  private var awaitingTileServiceMoveBack by mutableStateOf(false)
  private var tileStartJob: Job? = null

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    queueTileStartIfNeeded(intent)
    enableEdgeToEdge()
    setContent {
      GestoCamTheme(darkTheme = true) {
        GestoCamApp(suppressAutoStart = pendingTileStart || awaitingTileServiceMoveBack)
      }
    }
  }

  override fun onNewIntent(intent: Intent) {
    super.onNewIntent(intent)
    setIntent(intent)
    queueTileStartIfNeeded(intent)
  }

  override fun onResume() {
    super.onResume()
    if (pendingTileStart) {
      pendingTileStart = false
      intent?.action = null
      val hasCam =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
          PackageManager.PERMISSION_GRANTED
      if (hasCam) {
        DetectorCoordinator.setUserStoppedDetector(false)
        DetectorCoordinator.reportCameraError(null)
        if (GestureDetectorService.start(this)) {
          awaitingTileServiceMoveBack = true
          tileStartJob?.cancel()
          tileStartJob =
            lifecycleScope.launch {
              val startMs = SystemClock.elapsedRealtime()
              val started =
                withTimeoutOrNull(9000L) {
                  coroutineScope {
                    val outcomeDeferred = async {
                      val terminal =
                        DetectorCoordinator.sessionState.first { st ->
                          ((st is DetectorSessionState.Active || st is DetectorSessionState.ScreenSleep) &&
                            DetectorCoordinator.isBackgroundServiceRunning.value) ||
                            st is DetectorSessionState.Error
                        }
                      terminal !is DetectorSessionState.Error
                    }
                    val nonYieldTimeoutDeferred = async {
                      delay(4500L)
                      while (
                        (DetectorCoordinator.sessionState.value is DetectorSessionState.Yielded ||
                          DetectorCoordinator.sessionState.value is DetectorSessionState.Binding) &&
                          SystemClock.elapsedRealtime() - startMs < 8800L
                      ) {
                        delay(250L)
                      }
                      val curState = DetectorCoordinator.sessionState.value
                      (curState is DetectorSessionState.Active ||
                        curState is DetectorSessionState.ScreenSleep) &&
                        DetectorCoordinator.isBackgroundServiceRunning.value
                    }
                    try {
                      select {
                        outcomeDeferred.onAwait { it }
                        nonYieldTimeoutDeferred.onAwait { it }
                      }
                    } finally {
                      outcomeDeferred.cancel()
                      nonYieldTimeoutDeferred.cancel()
                    }
                  }
                } == true
              if (started && !isFinishing) {
                val moved = moveTaskToBack(true)
                if (!moved) {
                  awaitingTileServiceMoveBack = false
                  DetectorCoordinator.setSuppressForegroundRebind(false)
                }
              } else {
                awaitingTileServiceMoveBack = false
                DetectorCoordinator.setSuppressForegroundRebind(false)
                GestureDetectorService.stop(this@MainActivity)
                DetectorCoordinator.setBackgroundServiceRunning(false)
                DetectorCoordinator.setUserStoppedDetector(true)
                if (DetectorCoordinator.cameraError.value == null) {
                  DetectorCoordinator.reportCameraError(getString(R.string.error_bg_camera_start))
                }
              }
            }
        } else {
          awaitingTileServiceMoveBack = false
          DetectorCoordinator.setSuppressForegroundRebind(false)
          DetectorCoordinator.setUserStoppedDetector(true)
          DetectorCoordinator.setBackgroundServiceRunning(false)
          DetectorCoordinator.reportCameraError(getString(R.string.error_bg_camera_start))
        }
      } else {
        awaitingTileServiceMoveBack = false
        DetectorCoordinator.setSuppressForegroundRebind(false)
      }
    }
  }

  override fun onStop() {
    super.onStop()
    awaitingTileServiceMoveBack = false
    DetectorCoordinator.setSuppressForegroundRebind(false)
  }

  override fun onDestroy() {
    tileStartJob?.cancel()
    tileStartJob = null
    if (isFinishing && !isChangingConfigurations) {
      DetectorCoordinator.setSuppressForegroundRebind(false)
      DetectorCoordinator.shutdownIfNoServiceRunning(applicationContext)
    }
    super.onDestroy()
  }

  private fun queueTileStartIfNeeded(intent: Intent?) {
    if (intent?.action == ACTION_START_FROM_TILE) {
      pendingTileStart = true
      awaitingTileServiceMoveBack = true
      DetectorCoordinator.setSuppressForegroundRebind(true)
    }
  }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun GestoCamApp(
  suppressAutoStart: Boolean = false,
  viewModel: MainViewModel = viewModel(),
) {
  val uiState by viewModel.uiState.collectAsStateWithLifecycle()
  val context = LocalContext.current
  val lifecycleOwner = LocalLifecycleOwner.current
  val activityLifecycleOwner = (context as? androidx.lifecycle.LifecycleOwner) ?: lifecycleOwner
  val latestUiState by rememberUpdatedState(uiState)

  DisposableEffect(lifecycleOwner) {
    val observer = LifecycleEventObserver { _, event ->
      if (event == Lifecycle.Event.ON_RESUME) {
        viewModel.refreshAccessibilityStatus()
        val hasCam =
          ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        if (!hasCam && (latestUiState.isBackgroundRunning || latestUiState.isDetectorActive)) {
          viewModel.stopForegroundDetector(activityLifecycleOwner)
        }
      }
    }
    lifecycleOwner.lifecycle.addObserver(observer)
    onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
  }

  BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
    val isWideLayout = maxWidth >= 720.dp

    Scaffold(
      modifier = Modifier.fillMaxSize(),
      contentWindowInsets = WindowInsets.safeDrawing,
      containerColor = MaterialTheme.colorScheme.background,
      topBar = {
        CenterAlignedTopAppBar(
          title = { Text(text = "GestoCam", style = MaterialTheme.typography.titleLarge) },
          colors =
            TopAppBarDefaults.centerAlignedTopAppBarColors(
              containerColor = MaterialTheme.colorScheme.background,
              titleContentColor = MaterialTheme.colorScheme.onBackground,
            ),
        )
      },
    ) { innerPadding ->
      DetectorScreen(
        uiState = uiState,
        isWideLayout = isWideLayout,
        suppressAutoStart = suppressAutoStart,
        onStartDetector = viewModel::startForegroundDetector,
        onAutoStartDetector = { owner ->
          viewModel.startForegroundDetector(owner, isAutoStart = true)
        },
        onStopDetector = viewModel::stopForegroundDetector,
        onToggleSoftPause = viewModel::toggleSoftPause,
        onToggleBackground = viewModel::toggleBackgroundService,
        onDownloadHandModel = viewModel::downloadHandModel,
        onCancelDownloadHandModel = viewModel::cancelHandModelDownload,
        modifier = Modifier.fillMaxSize().padding(innerPadding),
      )
    }
  }
}

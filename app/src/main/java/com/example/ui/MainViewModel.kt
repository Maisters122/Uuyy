package com.example.ui

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.viewModelScope
import com.example.model.DetectorTelemetry
import com.example.service.DetectorCoordinator
import com.example.service.GestureControlAccessibilityService
import com.example.service.GestureDetectorService
import com.example.vision.HandModelManager
import com.example.vision.HandModelState
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn

data class MainUiState(
  val telemetry: DetectorTelemetry = DetectorTelemetry(),
  val isDetectorActive: Boolean = false,
  val isBackgroundRunning: Boolean = false,
  val isCameraYielded: Boolean = false,
  val isCameraTransitioning: Boolean = false,
  val userStoppedDetector: Boolean = false,
  val isAccessibilityEnabled: Boolean = false,
  val cameraError: String? = null,
  val handModelState: HandModelState = HandModelState.NotInstalled,
  val isStateHydrated: Boolean = false,
)

class MainViewModel(application: Application) : AndroidViewModel(application) {
  private val appContext = application.applicationContext
  private val _accessibilitySettingsFlag = MutableStateFlow(false)

  private val detectorStateFlow =
    combine(
      DetectorCoordinator.telemetry,
      DetectorCoordinator.isDetectorActive,
      DetectorCoordinator.isBackgroundServiceRunning,
      DetectorCoordinator.cameraError,
    ) { telemetry, active, bgRunning, cameraError ->
      DetectorSnapshot(telemetry, active, bgRunning, cameraError)
    }

  private val detectorFlagsFlow =
    combine(
      DetectorCoordinator.isCameraYielded,
      DetectorCoordinator.userStoppedDetector,
      DetectorCoordinator.isCameraTransitioning,
    ) { yielded, stopped, transitioning ->
      Triple(yielded, stopped, transitioning)
    }

  private val accessibilityFlow =
    combine(
      GestureControlAccessibilityService.isConnected,
      _accessibilitySettingsFlag,
    ) { connected, settingsEnabled ->
      connected || settingsEnabled
    }

  val uiState: StateFlow<MainUiState> =
    combine(
        detectorStateFlow,
        detectorFlagsFlow,
        accessibilityFlow,
        HandModelManager.state,
      ) { detector, flags, accessibilityEnabled, modelState ->
        val (isCameraYielded, userStoppedDetector, isCameraTransitioning) = flags
        MainUiState(
          telemetry = detector.telemetry,
          isDetectorActive = detector.isDetectorActive,
          isBackgroundRunning = detector.isBackgroundRunning,
          isCameraYielded = isCameraYielded,
          isCameraTransitioning = isCameraTransitioning,
          userStoppedDetector = userStoppedDetector,
          isAccessibilityEnabled = accessibilityEnabled,
          cameraError = detector.cameraError,
          handModelState = modelState,
          isStateHydrated = true,
        )
      }
      .stateIn(
        scope = viewModelScope,
        started = SharingStarted.Eagerly,
        initialValue = MainUiState(),
      )

  private data class DetectorSnapshot(
    val telemetry: DetectorTelemetry,
    val isDetectorActive: Boolean,
    val isBackgroundRunning: Boolean,
    val cameraError: String?,
  )

  init {
    DetectorCoordinator.ensureInitialized(appContext)
    refreshAccessibilityStatus()
  }

  fun refreshAccessibilityStatus() {
    _accessibilitySettingsFlag.value =
      GestureControlAccessibilityService.isServiceEnabledInSettings(appContext)
  }

  fun startForegroundDetector(lifecycleOwner: LifecycleOwner, isAutoStart: Boolean = false) {
    if (DetectorCoordinator.isBackgroundServiceRunning.value) return
    if (isAutoStart && DetectorCoordinator.userStoppedDetector.value) return
    DetectorCoordinator.setUserStoppedDetector(false)
    DetectorCoordinator.bindCamera(
      context = appContext,
      lifecycleOwner = lifecycleOwner,
      includePreview = true,
    )
  }

  fun stopForegroundDetector(lifecycleOwner: LifecycleOwner) {
    DetectorCoordinator.setUserStoppedDetector(true)
    if (DetectorCoordinator.isBackgroundServiceRunning.value) {
      GestureDetectorService.stop(appContext)
    } else {
      DetectorCoordinator.unbindCamera(context = appContext, lifecycleOwner = lifecycleOwner)
    }
  }

  fun toggleBackgroundService(enable: Boolean) {
    if (enable) {
      DetectorCoordinator.setUserStoppedDetector(false)
      val started = GestureDetectorService.start(appContext)
      if (!started) {
        DetectorCoordinator.setBackgroundServiceRunning(false)
        DetectorCoordinator.reportCameraError(
          "No se pudo iniciar el servicio en segundo plano (verifica permisos)."
        )
      }
    } else {
      if (!DetectorCoordinator.isDetectorActive.value) {
        DetectorCoordinator.setUserStoppedDetector(true)
      }
      GestureDetectorService.stop(appContext)
    }
  }

  fun toggleSoftPause() {
    DetectorCoordinator.toggleUserSoftPause()
  }

  fun downloadHandModel() {
    DetectorCoordinator.downloadHandModel(appContext)
  }

  fun cancelHandModelDownload() {
    DetectorCoordinator.cancelHandModelDownload(appContext)
  }
}

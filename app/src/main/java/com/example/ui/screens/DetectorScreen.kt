package com.example.ui.screens

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AccessibilityNew
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Layers
import androidx.compose.material.icons.rounded.NotificationsActive
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.PowerSettingsNew
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.R
import com.example.data.GesturePreferencesRepository
import com.example.model.GestureType
import com.example.ui.MainUiState
import com.example.ui.components.CameraHudView
import com.example.ui.components.icon
import com.example.ui.theme.LocalGestoColors
import com.example.vision.HandModelState

@Composable
fun DetectorScreen(
  uiState: MainUiState,
  isWideLayout: Boolean,
  suppressAutoStart: Boolean = false,
  onStartDetector: (LifecycleOwner) -> Unit,
  onAutoStartDetector: (LifecycleOwner) -> Unit = onStartDetector,
  onStopDetector: (LifecycleOwner) -> Unit,
  onToggleSoftPause: () -> Unit,
  onToggleBackground: (Boolean) -> Unit,
  onDownloadHandModel: () -> Unit,
  onCancelDownloadHandModel: () -> Unit = {},
  modifier: Modifier = Modifier,
) {
  val context = LocalContext.current
  val lifecycleOwner = LocalLifecycleOwner.current
  val activityLifecycleOwner = (context as? LifecycleOwner) ?: lifecycleOwner

  var hasCameraPermission by remember {
    mutableStateOf(
      ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
        PackageManager.PERMISSION_GRANTED
    )
  }

  var hasNotificationPermission by remember {
    mutableStateOf(
      if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) ==
          PackageManager.PERMISSION_GRANTED
      } else {
        true
      }
    )
  }

  var showAccessibilityDialog by rememberSaveable { mutableStateOf(false) }
  var showNotificationDeniedDialog by rememberSaveable { mutableStateOf(false) }
  var pendingBackgroundAfterCameraPerm by rememberSaveable { mutableStateOf(false) }
  var pendingNotificationFlow by rememberSaveable { mutableStateOf(false) }

  val notificationLauncher =
    rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
      pendingNotificationFlow = false
      hasNotificationPermission = granted
      if (granted) {
        if (hasCameraPermission) {
          onToggleBackground(true)
        }
      } else {
        showNotificationDeniedDialog = true
      }
    }

  val cameraLauncher =
    rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
      hasCameraPermission = granted
      val wantsBg = pendingBackgroundAfterCameraPerm
      pendingBackgroundAfterCameraPerm = false
      if (granted) {
        if (wantsBg) {
          if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && !hasNotificationPermission) {
            pendingNotificationFlow = true
            notificationLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
          } else {
            onToggleBackground(true)
          }
        } else {
          onStartDetector(activityLifecycleOwner)
        }
      }
    }

  DisposableEffect(lifecycleOwner) {
    val observer = LifecycleEventObserver { _, event ->
      if (event == Lifecycle.Event.ON_RESUME) {
        hasCameraPermission =
          ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        hasNotificationPermission =
          if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) ==
              PackageManager.PERMISSION_GRANTED
          } else {
            true
          }
      }
    }
    lifecycleOwner.lifecycle.addObserver(observer)
    onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
  }

  LaunchedEffect(
    hasCameraPermission,
    suppressAutoStart,
    pendingNotificationFlow,
    showNotificationDeniedDialog,
    uiState.isStateHydrated,
    uiState.isDetectorActive,
    uiState.isBackgroundRunning,
    uiState.isCameraTransitioning,
    uiState.isCameraYielded,
    uiState.cameraError,
    uiState.userStoppedDetector,
  ) {
    if (
      uiState.isStateHydrated &&
        hasCameraPermission &&
        !suppressAutoStart &&
        !pendingNotificationFlow &&
        !showNotificationDeniedDialog &&
        !uiState.isDetectorActive &&
        !uiState.isBackgroundRunning &&
        !uiState.isCameraTransitioning &&
        !uiState.isCameraYielded &&
        uiState.cameraError == null &&
        !uiState.userStoppedDetector
    ) {
      onAutoStartDetector(activityLifecycleOwner)
    }
  }

  if (showAccessibilityDialog) {
    AlertDialog(
      onDismissRequest = { showAccessibilityDialog = false },
      icon = {
        Icon(
          imageVector = Icons.Rounded.AccessibilityNew,
          contentDescription = null,
          tint = MaterialTheme.colorScheme.primary,
        )
      },
      title = { Text(stringResource(R.string.dialog_accessibility_title)) },
      text = { Text(stringResource(R.string.dialog_accessibility_body)) },
      confirmButton = {
        Button(
          onClick = {
            showAccessibilityDialog = false
            context.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
          },
          modifier = Modifier.testTag("open_accessibility_settings_button"),
        ) {
          Text(stringResource(R.string.action_go_to_settings))
        }
      },
      dismissButton = {
        TextButton(onClick = { showAccessibilityDialog = false }) {
          Text(stringResource(R.string.action_cancel))
        }
      },
    )
  }

  if (showNotificationDeniedDialog) {
    AlertDialog(
      onDismissRequest = { showNotificationDeniedDialog = false },
      icon = {
        Icon(
          imageVector = Icons.Rounded.NotificationsActive,
          contentDescription = null,
          tint = LocalGestoColors.current.amberPulse,
        )
      },
      title = { Text(stringResource(R.string.dialog_notification_denied_title)) },
      text = { Text(stringResource(R.string.dialog_notification_denied_body)) },
      confirmButton = {
        Button(
          onClick = {
            showNotificationDeniedDialog = false
            context.startActivity(
              Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
                data = Uri.fromParts("package", context.packageName, null)
              }
            )
          },
          modifier = Modifier.testTag("open_notification_settings_button"),
        ) {
          Text(stringResource(R.string.action_open_settings))
        }
      },
      dismissButton = {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          TextButton(
            onClick = { showNotificationDeniedDialog = false },
            modifier = Modifier.testTag("cancel_background_notif_button"),
          ) {
            Text(stringResource(R.string.action_cancel))
          }
          TextButton(
            onClick = {
              showNotificationDeniedDialog = false
              if (hasCameraPermission) {
                onToggleBackground(true)
              }
            },
            modifier = Modifier.testTag("continue_background_without_notif_button"),
          ) {
            Text(stringResource(R.string.action_continue_anyway))
          }
        }
      },
    )
  }

  val toggleBackgroundHandler: (Boolean) -> Unit = { enable ->
    if (!hasCameraPermission) {
      if (enable) {
        pendingBackgroundAfterCameraPerm = true
        cameraLauncher.launch(Manifest.permission.CAMERA)
      }
    } else if (
      enable &&
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
        !hasNotificationPermission
    ) {
      pendingNotificationFlow = true
      notificationLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
    } else {
      onToggleBackground(enable)
    }
  }

  val needsSetup =
    !uiState.isAccessibilityEnabled || uiState.handModelState !is HandModelState.Ready

  val startOrAllowAction = {
    if (!hasCameraPermission) {
      pendingBackgroundAfterCameraPerm = false
      cameraLauncher.launch(Manifest.permission.CAMERA)
    } else {
      onStartDetector(activityLifecycleOwner)
    }
  }

  val scrollState = rememberScrollState()

  if (isWideLayout) {
    Row(
      modifier = modifier.fillMaxSize().padding(horizontal = 20.dp, vertical = 10.dp),
      horizontalArrangement = Arrangement.spacedBy(20.dp),
    ) {
      val wideLeftScrollState = rememberScrollState()
      Column(
        modifier = Modifier.weight(1.05f).verticalScroll(wideLeftScrollState),
        verticalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        CameraHudView(
          isDetectorActive = uiState.isDetectorActive,
          hasCameraPermission = hasCameraPermission,
          isBackgroundRunning = uiState.isBackgroundRunning,
          isCameraYielded = uiState.isCameraYielded,
          telemetry = uiState.telemetry,
          cameraError = uiState.cameraError,
          modifier = Modifier.fillMaxWidth().aspectRatio(4f / 3f),
          allowPreviewAttach = !suppressAutoStart,
          mirrorHorizontal = true,
        )

        CameraActionButtonsRow(
          uiState = uiState,
          hasCameraPermission = hasCameraPermission,
          onStartOrAllow = startOrAllowAction,
          onStopDetector = { onStopDetector(activityLifecycleOwner) },
          onToggleSoftPause = onToggleSoftPause,
        )

        BackgroundControlCard(
          uiState = uiState,
          hasNotificationPermission = hasNotificationPermission,
          onToggleBackground = toggleBackgroundHandler,
        )
      }

      Column(
        modifier = Modifier.weight(0.95f).verticalScroll(scrollState),
        verticalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        if (needsSetup) {
          SetupChecklistCard(
            isAccessibilityEnabled = uiState.isAccessibilityEnabled,
            handModelState = uiState.handModelState,
            onOpenAccessibility = { showAccessibilityDialog = true },
            onDownloadHandModel = onDownloadHandModel,
            onCancelDownloadHandModel = onCancelDownloadHandModel,
          )
        }
        GestureReferenceCard()
      }
    }
  } else {
    Box(modifier = modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
      Column(
        modifier =
          Modifier.fillMaxWidth()
            .widthIn(max = 600.dp)
            .verticalScroll(scrollState)
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        CameraHudView(
          isDetectorActive = uiState.isDetectorActive,
          hasCameraPermission = hasCameraPermission,
          isBackgroundRunning = uiState.isBackgroundRunning,
          isCameraYielded = uiState.isCameraYielded,
          telemetry = uiState.telemetry,
          cameraError = uiState.cameraError,
          modifier = Modifier.fillMaxWidth().aspectRatio(16f / 9f),
          allowPreviewAttach = !suppressAutoStart,
          mirrorHorizontal = true,
        )

        CameraActionButtonsRow(
          uiState = uiState,
          hasCameraPermission = hasCameraPermission,
          onStartOrAllow = startOrAllowAction,
          onStopDetector = { onStopDetector(activityLifecycleOwner) },
          onToggleSoftPause = onToggleSoftPause,
        )

        if (needsSetup) {
          SetupChecklistCard(
            isAccessibilityEnabled = uiState.isAccessibilityEnabled,
            handModelState = uiState.handModelState,
            onOpenAccessibility = { showAccessibilityDialog = true },
            onDownloadHandModel = onDownloadHandModel,
            onCancelDownloadHandModel = onCancelDownloadHandModel,
          )
        }

        BackgroundControlCard(
          uiState = uiState,
          hasNotificationPermission = hasNotificationPermission,
          onToggleBackground = toggleBackgroundHandler,
        )

        GestureReferenceCard()

        Spacer(modifier = Modifier.height(4.dp))
      }
    }
  }
}

@Composable
private fun SetupChecklistCard(
  isAccessibilityEnabled: Boolean,
  handModelState: HandModelState,
  onOpenAccessibility: () -> Unit,
  onDownloadHandModel: () -> Unit,
  onCancelDownloadHandModel: () -> Unit,
) {
  val gestoColors = LocalGestoColors.current
  val hasModelError = handModelState is HandModelState.Error
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    shape = RoundedCornerShape(18.dp),
    border =
      BorderStroke(
        1.dp,
        if (hasModelError) MaterialTheme.colorScheme.error.copy(alpha = 0.65f)
        else gestoColors.amberPulse.copy(alpha = 0.5f),
      ),
    modifier = Modifier.testTag("setup_checklist_card"),
  ) {
    Column(
      modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 12.dp),
      verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
      if (!isAccessibilityEnabled) {
        Row(
          modifier = Modifier.fillMaxWidth(),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Icon(
            imageVector = Icons.Rounded.AccessibilityNew,
            contentDescription = null,
            tint = gestoColors.amberPulse,
            modifier = Modifier.size(20.dp),
          )
          Spacer(modifier = Modifier.width(10.dp))
          Column(modifier = Modifier.weight(1f)) {
            Text(
              text = stringResource(R.string.accessibility_missing_title),
              style = MaterialTheme.typography.titleSmall,
            )
            Text(
              text = stringResource(R.string.accessibility_missing_desc),
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
          Spacer(modifier = Modifier.width(8.dp))
          FilledTonalButton(
            onClick = onOpenAccessibility,
            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
            modifier = Modifier.heightIn(min = 48.dp).testTag("setup_accessibility_button"),
          ) {
            Text(stringResource(R.string.action_activate), style = MaterialTheme.typography.labelMedium)
          }
        }
      }

      if (!isAccessibilityEnabled && handModelState !is HandModelState.Ready) {
        HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.4f))
      }

      if (handModelState !is HandModelState.Ready) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
          Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Icon(
              imageVector = Icons.Rounded.AutoAwesome,
              contentDescription = null,
              tint =
                if (hasModelError) MaterialTheme.colorScheme.error
                else MaterialTheme.colorScheme.primary,
              modifier = Modifier.size(20.dp),
            )
            Spacer(modifier = Modifier.width(10.dp))
            Column(modifier = Modifier.weight(1f)) {
              Text(
                text = stringResource(R.string.neural_21p_title),
                style = MaterialTheme.typography.titleSmall,
              )
              Text(
                text =
                  when (handModelState) {
                    is HandModelState.Downloading ->
                      stringResource(
                        R.string.neural_21p_downloading,
                        (handModelState.progress * 100).toInt(),
                      )
                    is HandModelState.WaitingWifi ->
                      stringResource(R.string.neural_21p_preparing)
                    is HandModelState.Error -> handModelState.message
                    else -> stringResource(R.string.neural_21p_preparing)
                  },
                style = MaterialTheme.typography.bodySmall,
                color =
                  if (hasModelError) MaterialTheme.colorScheme.error
                  else MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
            Spacer(modifier = Modifier.width(8.dp))
            if (handModelState is HandModelState.Downloading) {
              TextButton(
                onClick = onCancelDownloadHandModel,
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                modifier = Modifier.heightIn(min = 48.dp).testTag("cancel_download_21p_button"),
              ) {
                Icon(
                  imageVector = Icons.Rounded.Close,
                  contentDescription = stringResource(R.string.action_cancel),
                  modifier = Modifier.size(16.dp),
                )
                Spacer(modifier = Modifier.width(4.dp))
                Text(stringResource(R.string.action_cancel), style = MaterialTheme.typography.labelSmall)
              }
            } else {
              Button(
                onClick = onDownloadHandModel,
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                modifier = Modifier.heightIn(min = 48.dp).testTag("quick_install_21p_button"),
              ) {
                Text(
                  text =
                    if (hasModelError) stringResource(R.string.action_retry)
                    else stringResource(R.string.action_download),
                  style = MaterialTheme.typography.labelMedium,
                )
              }
            }
          }
          if (handModelState is HandModelState.Downloading) {
            LinearProgressIndicator(
              progress = { handModelState.progress.coerceIn(0f, 1f) },
              modifier = Modifier.fillMaxWidth().height(5.dp).clip(RoundedCornerShape(50)),
            )
          }
        }
      }
    }
  }
}

@Composable
private fun CameraActionButtonsRow(
  uiState: MainUiState,
  hasCameraPermission: Boolean,
  onStartOrAllow: () -> Unit,
  onStopDetector: () -> Unit,
  onToggleSoftPause: () -> Unit,
) {
  val gestoColors = LocalGestoColors.current
  Row(
    modifier = Modifier.fillMaxWidth(),
    horizontalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    if (!uiState.isDetectorActive) {
      Button(
        onClick = onStartOrAllow,
        enabled = !uiState.isCameraTransitioning,
        modifier = Modifier.weight(1f).height(50.dp).testTag("toggle_detector_button"),
        shape = RoundedCornerShape(16.dp),
      ) {
        Icon(
          imageVector = if (!hasCameraPermission) Icons.Rounded.Videocam else Icons.Rounded.PlayArrow,
          contentDescription = null,
          modifier = Modifier.size(20.dp),
        )
        Spacer(modifier = Modifier.width(8.dp))
        Text(
          text =
            when {
              uiState.isCameraTransitioning -> stringResource(R.string.detector_preparing_camera)
              !hasCameraPermission -> stringResource(R.string.detector_allow_camera)
              else -> stringResource(R.string.detector_start)
            },
          style = MaterialTheme.typography.titleSmall,
        )
      }
    } else {
      Button(
        onClick = onToggleSoftPause,
        modifier = Modifier.weight(1f).height(50.dp).testTag("soft_pause_button"),
        shape = RoundedCornerShape(16.dp),
        colors =
          if (uiState.telemetry.isUserSoftPaused) {
            ButtonDefaults.buttonColors(
              containerColor = gestoColors.signalGreen,
              contentColor = MaterialTheme.colorScheme.onSecondary,
            )
          } else {
            ButtonDefaults.buttonColors(
              containerColor = MaterialTheme.colorScheme.primaryContainer,
              contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
            )
          },
      ) {
        Icon(
          imageVector =
            if (uiState.telemetry.isUserSoftPaused) Icons.Rounded.PlayArrow
            else Icons.Rounded.Pause,
          contentDescription = null,
          modifier = Modifier.size(20.dp),
        )
        Spacer(modifier = Modifier.width(8.dp))
        Text(
          text =
            if (uiState.telemetry.isUserSoftPaused) stringResource(R.string.detector_resume)
            else stringResource(R.string.detector_pause),
          style = MaterialTheme.typography.titleSmall,
        )
      }

      FilledTonalButton(
        onClick = onStopDetector,
        enabled = !uiState.isCameraTransitioning,
        modifier = Modifier.height(50.dp).testTag("stop_detector_button"),
        shape = RoundedCornerShape(16.dp),
        colors =
          ButtonDefaults.filledTonalButtonColors(
            containerColor = MaterialTheme.colorScheme.errorContainer,
            contentColor = MaterialTheme.colorScheme.onErrorContainer,
          ),
      ) {
        Icon(
          imageVector = Icons.Rounded.PowerSettingsNew,
          contentDescription = null,
          modifier = Modifier.size(18.dp),
        )
        Spacer(modifier = Modifier.width(6.dp))
        Text(
          text = stringResource(R.string.detector_stop),
          style = MaterialTheme.typography.labelLarge,
        )
      }
    }
  }
}

@Composable
private fun BackgroundControlCard(
  uiState: MainUiState,
  hasNotificationPermission: Boolean,
  onToggleBackground: (Boolean) -> Unit,
) {
  val gestoColors = LocalGestoColors.current
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
    shape = RoundedCornerShape(18.dp),
    border =
      BorderStroke(
        1.dp,
        if (uiState.isBackgroundRunning) gestoColors.signalGreen.copy(alpha = 0.5f)
        else MaterialTheme.colorScheme.outline.copy(alpha = 0.6f),
      ),
  ) {
    Row(
      modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 10.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      Box(
        modifier =
          Modifier.size(38.dp)
            .clip(CircleShape)
            .background(
              if (uiState.isBackgroundRunning) gestoColors.signalGreenContainer
              else MaterialTheme.colorScheme.surface
            ),
        contentAlignment = Alignment.Center,
      ) {
        Icon(
          imageVector = Icons.Rounded.Layers,
          contentDescription = null,
          tint =
            if (uiState.isBackgroundRunning) gestoColors.signalGreen
            else MaterialTheme.colorScheme.primary,
        )
      }
      Spacer(modifier = Modifier.width(12.dp))
      Column(modifier = Modifier.weight(1f)) {
        Text(
          text = stringResource(R.string.bg_control_title),
          style = MaterialTheme.typography.titleSmall,
        )
        Text(
          text =
            when {
              uiState.isBackgroundRunning && !hasNotificationPermission ->
                stringResource(R.string.bg_control_active_minimal)
              uiState.isBackgroundRunning -> stringResource(R.string.bg_control_active_minimal)
              uiState.isAccessibilityEnabled -> stringResource(R.string.bg_control_idle)
              else -> stringResource(R.string.bg_control_requires_accessibility)
            },
          style = MaterialTheme.typography.bodySmall,
          color =
            if (uiState.isBackgroundRunning && !hasNotificationPermission) gestoColors.amberPulse
            else MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
      Switch(
        checked = uiState.isBackgroundRunning,
        onCheckedChange = onToggleBackground,
        modifier = Modifier.testTag("background_service_switch"),
      )
    }
  }
}

@Composable
private fun GestureReferenceCard() {
  val gestures = GestureType.MINIMALIST_ACTIVE
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    shape = RoundedCornerShape(18.dp),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
    modifier = Modifier.testTag("gesture_guide_card"),
  ) {
    Column(
      modifier = Modifier.fillMaxWidth().padding(14.dp),
      verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
      Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(
          text = stringResource(R.string.gesture_guide_title),
          style = MaterialTheme.typography.titleSmall,
        )
        Text(
          text = stringResource(R.string.gesture_guide_subtitle),
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }

      gestures.forEachIndexed { index, gesture ->
        val action = GesturePreferencesRepository.defaultActionFor(gesture)
        Row(
          modifier =
            Modifier.fillMaxWidth()
              .padding(vertical = 2.dp)
              .testTag("gesture_guide_row_${gesture.name.lowercase()}"),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Surface(
            color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f),
            shape = CircleShape,
            modifier = Modifier.size(36.dp),
          ) {
            Box(contentAlignment = Alignment.Center) {
              Icon(
                imageVector = gesture.icon(),
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(18.dp),
              )
            }
          }
          Spacer(modifier = Modifier.width(12.dp))
          Column(modifier = Modifier.weight(1f)) {
            Text(
              text = action.displayName,
              style = MaterialTheme.typography.titleSmall,
              fontWeight = FontWeight.SemiBold,
            )
            Text(
              text = gesture.description,
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
        }
        if (index < gestures.lastIndex) {
          HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.35f))
        }
      }
    }
  }
}

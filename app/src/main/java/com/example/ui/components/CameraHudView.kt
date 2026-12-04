package com.example.ui.components

import android.os.SystemClock
import androidx.camera.core.Preview
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Cameraswitch
import androidx.compose.material.icons.rounded.Gesture
import androidx.compose.material.icons.rounded.Sensors
import androidx.compose.material.icons.rounded.VideocamOff
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.R
import com.example.data.GesturePreferencesRepository
import com.example.model.DetectorTelemetry
import com.example.model.GestureType
import com.example.model.PipelineStage
import com.example.service.DetectorCoordinator
import com.example.ui.theme.LocalGestoColors
import kotlinx.coroutines.delay

@Composable
fun CameraHudView(
  isDetectorActive: Boolean,
  hasCameraPermission: Boolean,
  isBackgroundRunning: Boolean,
  isCameraYielded: Boolean = false,
  telemetry: DetectorTelemetry,
  cameraError: String?,
  modifier: Modifier = Modifier,
  allowPreviewAttach: Boolean = true,
  mirrorHorizontal: Boolean = true,
) {
  val gestoColors = LocalGestoColors.current
  val primaryColor = MaterialTheme.colorScheme.primary
  val secondaryColor = gestoColors.signalGreen
  val amberColor = gestoColors.amberPulse

  var showGestureBanner by remember { mutableStateOf(false) }
  var bannerLabel by remember { mutableStateOf<String?>(null) }
  var bannerGesture by remember { mutableStateOf<GestureType?>(null) }
  var lastShownBannerElapsedMs by remember { mutableLongStateOf(telemetry.lastDetectionElapsedMs) }
  var lastShownBannerTs by remember { mutableLongStateOf(telemetry.lastDetectionTimestamp) }

  LaunchedEffect(isDetectorActive) {
    if (!isDetectorActive) {
      showGestureBanner = false
    }
  }

  LaunchedEffect(
    telemetry.lastDetectionTimestamp,
    telemetry.lastDetectionElapsedMs,
    isDetectorActive,
  ) {
    if (!isDetectorActive) {
      showGestureBanner = false
      return@LaunchedEffect
    }
    val elapsed = telemetry.lastDetectionElapsedMs
    val ts = telemetry.lastDetectionTimestamp
    val detected = telemetry.lastDetectedGesture
    val customName = telemetry.lastCustomGestureName
    val isFresh =
      if (elapsed > 0L) {
        val ageMs = SystemClock.elapsedRealtime() - elapsed
        elapsed > lastShownBannerElapsedMs && ageMs in 0L..2500L
      } else {
        val ageMs = System.currentTimeMillis() - ts
        ts > lastShownBannerTs && ageMs in 0L..2500L
      }
    if ((detected != null || customName != null) && isFresh) {
      if (elapsed > 0L) lastShownBannerElapsedMs = elapsed
      lastShownBannerTs = ts
      bannerGesture = detected
      bannerLabel =
        customName
          ?: detected?.let { GesturePreferencesRepository.defaultActionFor(it).displayName }
          ?: detected?.displayName
      showGestureBanner = true
      delay(1300L)
      showGestureBanner = false
    }
  }

  val animatedHold by
    animateFloatAsState(
      targetValue = telemetry.holdProgress,
      animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
      label = "holdProgress",
    )

  val statusDotColor =
    when {
      !isDetectorActive -> Color(0xFF6B7785)
      telemetry.isUserSoftPaused -> amberColor
      telemetry.pipelineStage == PipelineStage.REFRACTORY -> primaryColor
      else -> secondaryColor
    }

  Box(
    modifier =
      modifier
        .clip(RoundedCornerShape(24.dp))
        .background(Color(0xFF060A0F))
        .border(
          width = 1.5.dp,
          brush =
            Brush.linearGradient(
              colors =
                if (isDetectorActive) {
                  listOf(primaryColor.copy(alpha = 0.7f), secondaryColor.copy(alpha = 0.45f))
                } else {
                  listOf(gestoColors.hudBorder, gestoColors.hudBorder.copy(alpha = 0.5f))
                }
            ),
          shape = RoundedCornerShape(24.dp),
        )
  ) {
    if (hasCameraPermission && isDetectorActive && (cameraError == null || isCameraYielded)) {
      val lifecycleOwner = LocalLifecycleOwner.current
      var previewViewRef by remember { mutableStateOf<PreviewView?>(null) }
      var lastAttachedProvider by remember {
        mutableStateOf<Preview.SurfaceProvider?>(null)
      }

      AndroidView(
        modifier = Modifier.fillMaxSize(),
        factory = { ctx ->
          PreviewView(ctx).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            previewViewRef = this
            if (
              allowPreviewAttach &&
                lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
            ) {
              val sp = surfaceProvider
              lastAttachedProvider = sp
              DetectorCoordinator.attachPreviewSurface(sp)
            }
          }
        },
        update = { previewView ->
          previewViewRef = previewView
          if (
            allowPreviewAttach &&
              lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
          ) {
            val sp = previewView.surfaceProvider
            if (lastAttachedProvider !== sp) {
              lastAttachedProvider = sp
              DetectorCoordinator.attachPreviewSurface(sp)
            }
          } else if (!allowPreviewAttach && lastAttachedProvider != null) {
            lastAttachedProvider = null
            DetectorCoordinator.attachPreviewSurface(null)
          }
        },
      )

      DisposableEffect(lifecycleOwner, allowPreviewAttach) {
        val observer = LifecycleEventObserver { _, event ->
          when (event) {
            Lifecycle.Event.ON_START -> {
              if (allowPreviewAttach) {
                previewViewRef?.let { view ->
                  val sp = view.surfaceProvider
                  if (lastAttachedProvider !== sp) {
                    lastAttachedProvider = sp
                    DetectorCoordinator.attachPreviewSurface(sp)
                  }
                }
              }
            }
            Lifecycle.Event.ON_STOP -> {
              if (lastAttachedProvider != null) {
                lastAttachedProvider = null
                DetectorCoordinator.attachPreviewSurface(null)
              }
            }
            else -> Unit
          }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
          lifecycleOwner.lifecycle.removeObserver(observer)
          if (lastAttachedProvider != null) {
            lastAttachedProvider = null
            DetectorCoordinator.attachPreviewSurface(null)
          }
        }
      }

      Canvas(modifier = Modifier.fillMaxSize().clipToBounds()) {
        val w = size.width
        val h = size.height
        val srcW = (if (telemetry.frameWidth > 0) telemetry.frameWidth else 480).toFloat()
        val srcH = (if (telemetry.frameHeight > 0) telemetry.frameHeight else 640).toFloat()
        val previewScale = maxOf(w / srcW, h / srcH)
        val drawnW = srcW * previewScale
        val drawnH = srcH * previewScale
        val offsetX = (w - drawnW) * 0.5f
        val offsetY = (h - drawnH) * 0.5f
        fun mapX(nx: Float): Float =
          offsetX + (if (mirrorHorizontal) nx else (1f - nx)) * drawnW
        fun mapY(ny: Float): Float = offsetY + ny * drawnH

        // Subtle corner framing brackets
        val bracketLen = 22.dp.toPx()
        val inset = 14.dp.toPx()
        val bracketColor = primaryColor.copy(alpha = 0.45f)
        val strokeW = 2.dp.toPx()
        drawLine(bracketColor, Offset(inset, inset), Offset(inset + bracketLen, inset), strokeW)
        drawLine(bracketColor, Offset(inset, inset), Offset(inset, inset + bracketLen), strokeW)
        drawLine(
          bracketColor,
          Offset(w - inset, inset),
          Offset(w - inset - bracketLen, inset),
          strokeW,
        )
        drawLine(
          bracketColor,
          Offset(w - inset, inset),
          Offset(w - inset, inset + bracketLen),
          strokeW,
        )
        drawLine(
          bracketColor,
          Offset(inset, h - inset),
          Offset(inset + bracketLen, h - inset),
          strokeW,
        )
        drawLine(
          bracketColor,
          Offset(inset, h - inset),
          Offset(inset, h - inset - bracketLen),
          strokeW,
        )
        drawLine(
          bracketColor,
          Offset(w - inset, h - inset),
          Offset(w - inset - bracketLen, h - inset),
          strokeW,
        )
        drawLine(
          bracketColor,
          Offset(w - inset, h - inset),
          Offset(w - inset, h - inset - bracketLen),
          strokeW,
        )

        // Crisp 21-point hand skeleton (only raised hand is tracked)
        val pts = telemetry.handPoints
        if (pts.size == 21) {
          for ((a, b) in telemetry.handConnections) {
            if (a in pts.indices && b in pts.indices) {
              drawLine(
                color = secondaryColor.copy(alpha = 0.85f),
                start = Offset(mapX(pts[a].x), mapY(pts[a].y)),
                end = Offset(mapX(pts[b].x), mapY(pts[b].y)),
                strokeWidth = 2.4.dp.toPx(),
                cap = StrokeCap.Round,
              )
            }
          }
          pts.forEachIndexed { idx, pt ->
            val pos = Offset(mapX(pt.x), mapY(pt.y))
            val isTip = idx == 4 || idx == 8 || idx == 12 || idx == 16 || idx == 20
            val jointColor =
              when {
                idx == 0 -> amberColor
                isTip -> primaryColor
                else -> secondaryColor
              }
            drawCircle(
              color = Color.White.copy(alpha = 0.92f),
              radius = (if (isTip) 4.6f else 3.4f).dp.toPx(),
              center = pos,
            )
            drawCircle(
              color = jointColor,
              radius = (if (isTip) 3.2f else 2.2f).dp.toPx(),
              center = pos,
            )
          }
        } else if (pts.isNotEmpty()) {
          val pos = Offset(mapX(pts.last().x), mapY(pts.last().y))
          drawCircle(
            color = secondaryColor.copy(alpha = 0.22f),
            radius = 20.dp.toPx(),
            center = pos,
          )
          drawCircle(
            color = secondaryColor.copy(alpha = 0.85f),
            radius = 12.dp.toPx(),
            center = pos,
            style = Stroke(width = 2.dp.toPx()),
          )
        }

        // Open palm hold progress ring
        if (animatedHold > 0.05f) {
          val arcSize = 84.dp.toPx()
          val topLeft = Offset((w - arcSize) / 2f, (h - arcSize) / 2f)
          drawArc(
            color = secondaryColor,
            startAngle = -90f,
            sweepAngle = 360f * animatedHold,
            useCenter = false,
            topLeft = topLeft,
            size = Size(arcSize, arcSize),
            style = Stroke(width = 5.dp.toPx(), cap = StrokeCap.Round),
          )
        }
      }

      if (isCameraYielded && cameraError != null) {
        Column(
          modifier = Modifier.fillMaxSize().background(Color(0xD9060A0F)).padding(24.dp),
          verticalArrangement = Arrangement.Center,
          horizontalAlignment = Alignment.CenterHorizontally,
        ) {
          Box(
            modifier =
              Modifier.size(58.dp)
                .clip(CircleShape)
                .background(MaterialTheme.colorScheme.surfaceVariant),
            contentAlignment = Alignment.Center,
          ) {
            Icon(
              imageVector = Icons.Rounded.Cameraswitch,
              contentDescription = null,
              tint = amberColor,
              modifier = Modifier.size(28.dp),
            )
          }
          Spacer(modifier = Modifier.height(12.dp))
          Text(
            text = cameraError,
            style = MaterialTheme.typography.titleMedium,
            color = MaterialTheme.colorScheme.onSurface,
            textAlign = TextAlign.Center,
          )
        }
      }
    } else {
      Column(
        modifier = Modifier.fillMaxSize().padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
      ) {
        Box(
          modifier =
            Modifier.size(64.dp)
              .clip(CircleShape)
              .background(MaterialTheme.colorScheme.surfaceVariant),
          contentAlignment = Alignment.Center,
        ) {
          Icon(
            imageVector =
              if (hasCameraPermission) Icons.Rounded.Cameraswitch else Icons.Rounded.VideocamOff,
            contentDescription = null,
            tint = primaryColor,
            modifier = Modifier.size(32.dp),
          )
        }
        Spacer(modifier = Modifier.height(14.dp))
        Text(
          text =
            when {
              cameraError != null -> cameraError
              !hasCameraPermission -> stringResource(R.string.hud_camera_required)
              else -> stringResource(R.string.hud_standby_title)
            },
          style = MaterialTheme.typography.titleMedium,
          color = MaterialTheme.colorScheme.onSurface,
          textAlign = TextAlign.Center,
        )
        Spacer(modifier = Modifier.height(6.dp))
        Text(
          text =
            if (!hasCameraPermission) {
              stringResource(R.string.hud_camera_required_desc)
            } else {
              stringResource(R.string.hud_standby_desc)
            },
          style = MaterialTheme.typography.bodyMedium,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
          textAlign = TextAlign.Center,
        )
      }
    }

    // Minimalist Top Status Bar (only 2 clean pills)
    Row(
      modifier = Modifier.fillMaxWidth().padding(14.dp).align(Alignment.TopCenter),
      horizontalArrangement = Arrangement.SpaceBetween,
      verticalAlignment = Alignment.CenterVertically,
    ) {
      Surface(
        color = Color(0xCC0B1118),
        shape = RoundedCornerShape(50),
        border = BorderStroke(1.dp, Color.White.copy(alpha = 0.14f)),
        modifier = Modifier.testTag("hud_status_pill"),
      ) {
        Row(
          modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Box(modifier = Modifier.size(8.dp).clip(CircleShape).background(statusDotColor))
          Spacer(modifier = Modifier.width(6.dp))
          val stageLabel =
            when {
              !isDetectorActive -> stringResource(R.string.hud_stage_paused)
              telemetry.isUserSoftPaused -> stringResource(R.string.hud_stage_soft_paused)
              isBackgroundRunning -> stringResource(R.string.hud_stage_background_short)
              else -> stringResource(R.string.hud_stage_ready)
            }
          Text(
            text = stageLabel,
            style = MaterialTheme.typography.labelSmall,
            color = Color.White,
          )
        }
      }

      if (isDetectorActive) {
        val handStatusLabel =
          when {
            telemetry.isUserSoftPaused -> stringResource(R.string.hud_status_silenced)
            telemetry.egoMotionSuppressed -> stringResource(R.string.hud_status_imu_stabilizing)
            telemetry.activeStaticHandPose != null -> telemetry.activeStaticHandPose
            telemetry.handPoints.isNotEmpty() -> stringResource(R.string.hud_status_hand_visible)
            else -> stringResource(R.string.hud_status_searching_hand)
          }
        val pillTint =
          if (telemetry.egoMotionSuppressed || telemetry.isUserSoftPaused) amberColor
          else primaryColor
        Surface(
          color = Color(0xCC0B1118),
          shape = RoundedCornerShape(50),
          border = BorderStroke(1.dp, Color.White.copy(alpha = 0.14f)),
          modifier = Modifier.testTag("hud_hand_pill"),
        ) {
          Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Icon(
              imageVector = Icons.Rounded.Sensors,
              contentDescription = null,
              tint = pillTint,
              modifier = Modifier.size(14.dp),
            )
            Spacer(modifier = Modifier.width(5.dp))
            Text(
              text = handStatusLabel,
              style = MaterialTheme.typography.labelSmall,
              color = pillTint,
            )
          }
        }
      }
    }

    // Center-Bottom Animated Trigger Banner
    AnimatedVisibility(
      visible = showGestureBanner && bannerLabel != null,
      enter = fadeIn() + scaleIn(initialScale = 0.85f),
      exit = fadeOut() + scaleOut(targetScale = 0.9f),
      modifier =
        Modifier.align(Alignment.BottomCenter)
          .padding(bottom = 16.dp)
          .testTag("gesture_trigger_banner"),
    ) {
      bannerLabel?.let { label ->
        Surface(
          color = secondaryColor.copy(alpha = 0.92f),
          shape = RoundedCornerShape(50),
          shadowElevation = 6.dp,
        ) {
          Row(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Icon(
              imageVector = bannerGesture?.icon() ?: Icons.Rounded.Gesture,
              contentDescription = null,
              tint = Color(0xFF002110),
              modifier = Modifier.size(18.dp),
            )
            Spacer(modifier = Modifier.width(8.dp))
            Text(
              text = label,
              style = MaterialTheme.typography.labelLarge,
              fontWeight = FontWeight.Bold,
              color = Color(0xFF002110),
            )
          }
        }
      }
    }
  }
}

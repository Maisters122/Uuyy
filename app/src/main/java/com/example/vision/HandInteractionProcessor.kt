package com.example.vision

import android.os.SystemClock
import com.example.model.CalibrationSettings
import com.example.model.DetectionSource
import com.example.model.DetectorTelemetry
import com.example.model.DeviceAction
import com.example.model.GestureType
import com.example.model.NormalizedPoint
import com.example.model.NormalizedRect
import com.example.model.PipelineStage
import kotlin.math.max

internal data class NormalizedHandFrame(
  val source: DetectionSource,
  val smoothX: Float,
  val smoothY: Float,
  val avgZ: Float = 0f,
  val palmSpan: Float = 0.2f,
  val wristAngleDeg: Float = 0f,
  val wristAngleRad: Float = 0f,
  val fingerCount: Int = 5,
  val pinchRatio: Float = 1f,
  val isPinched: Boolean = false,
  val isOpenPinch: Boolean = true,
  val pinchDistanceCm: Float? = null,
  val hasPinchDistance: Boolean = true,
  val enforcePalmHoldFingerGate: Boolean = true,
  val staticPose: GestureType? = null,
  val stableStaticGesture: GestureType? = null,
  val airPushDetected: Boolean = false,
  val pinchConfidence: Float = 0.94f,
  val speed: Float = 0f,
)

/**
 * Minimalist single-hand MediaPipe interaction processor focused strictly on the 5 hand gestures:
 * - SWIPE_RIGHT (hand moves right) -> Turn page
 * - SWIPE_LEFT (hand moves left) -> Back
 * - PINCH_TAP (thumb + index quick pinch) -> Home
 * - AIR_PUSH (open palm pushed toward camera) -> Overview / Recents
 * - PALM_HOLD (open palm held steady) -> Play / Pause video
 */
internal class HandInteractionProcessor(
  private val actionForGestureProvider: (GestureType) -> DeviceAction,
  private val onGestureDetected: (RawGestureDetection) -> Unit,
  initialSoftPaused: Boolean = false,
  private val onSoftPauseChanged: (Boolean) -> Unit = {},
) {
  companion object {
    const val WATCHDOG_INTERVAL_MS = 260L
    private const val HAND_MISSING_FILTER_GRACE_MS = 160L
    private const val PINCH_TAP_MIN_DWELL_MS = 45L
    private const val PINCH_TAP_MAX_DWELL_MS = 600L
  }

  private val stateLock = Any()

  private val handXFilter = OneEuroFilter(minCutoff = 1.4f, beta = 3.5f)
  private val handYFilter = OneEuroFilter(minCutoff = 1.4f, beta = 3.5f)
  private val kinematicsFsm = GestureKinematicsFsm()

  @Volatile private var lastAnalyzedAtMs = 0L
  private var fpsWindowStartMs = SystemClock.elapsedRealtime()
  private var fpsFrameCount = 0
  @Volatile private var currentFps = 0

  @Volatile
  var currentStage: PipelineStage =
    if (initialSoftPaused) PipelineStage.SLEEP_USER_PAUSED else PipelineStage.ACTIVE_TRACKING
    private set

  private var lastTriggerAtMs = Long.MIN_VALUE / 4
  private val perGestureLastTriggerMs = mutableMapOf<GestureType, Long>()

  @Volatile
  var isUserSoftPaused: Boolean = initialSoftPaused
    private set

  // Pinch release tracking
  private var pinchWasOpen = false
  private var pinchClosedStartMs = 0L
  private var pinchFired = false
  private var handMissingSinceMs = 0L

  // Shared telemetry snapshot state
  @Volatile var latestHandPoints: List<NormalizedPoint> = emptyList()
  @Volatile var latestPrimaryHandSide: String? = null
  @Volatile var latestHandConnections: List<Pair<Int, Int>> = emptyList()
  @Volatile var latestIsMediaPipeActive: Boolean = false
  @Volatile var latestPredictedRoi: NormalizedRect? = null
  @Volatile var latestStaticPoseLabel: String? = null
  @Volatile var latestFingerCount: Int? = null
  @Volatile var latestWristAngleDeg: Float = 0f
  @Volatile var latestHandDepthZ: Float = 0f
  @Volatile var latestHoldProgress: Float = 0f
  @Volatile var latestPinchRatio: Float = 1f
  @Volatile var latestPinchDistanceCm: Float? = null
  @Volatile var latestPeakVelocity: Float = 0f
  @Volatile var latestMeanLuma: Float = 0.5f
  @Volatile var latestEgoSuppressed: Boolean = false
  @Volatile var lastDetectedGesture: GestureType? = null
  @Volatile var lastDetectedTimestamp: Long = 0L
  @Volatile var lastDetectedElapsedMs: Long = 0L
  @Volatile var latestFrameWidth: Int = 0
  @Volatile var latestFrameHeight: Int = 0

  fun lastAnalyzedTimeMs(): Long = lastAnalyzedAtMs

  fun updateFrameMetrics(width: Int, height: Int, egoSuppressed: Boolean) {
    synchronized(stateLock) {
      latestFrameWidth = width
      latestFrameHeight = height
      latestEgoSuppressed = egoSuppressed
    }
  }

  fun updateMeanLuma(meanLuma: Float) {
    synchronized(stateLock) {
      latestMeanLuma = meanLuma
    }
  }

  fun setMediaPipeActive(active: Boolean) {
    synchronized(stateLock) {
      latestIsMediaPipeActive = active
    }
  }

  fun updatePredictedRoi(roi: NormalizedRect?) {
    synchronized(stateLock) {
      latestPredictedRoi = roi
    }
  }

  fun onMediaPipeTransientMiss() {
    synchronized(stateLock) {
      latestPredictedRoi = null
      latestStaticPoseLabel = null
    }
  }

  fun clearMediaPipeMissTelemetry() {
    synchronized(stateLock) {
      latestPredictedRoi = null
      latestPrimaryHandSide = null
      latestPinchDistanceCm = null
      latestStaticPoseLabel = null
      latestFingerCount = null
    }
  }

  fun updateMediaPipeTelemetry(
    points21: List<NormalizedPoint>,
    handSide: String?,
    connections: List<Pair<Int, Int>>,
    staticPoseLabel: String?,
    fingerCount: Int,
    wristAngleDeg: Float,
    avgZ: Float,
    pinchRatio: Float,
    pinchDistanceCm: Float?,
    handTipX: Float,
    handTipY: Float,
    speed: Float,
    nowMs: Long,
  ) {
    synchronized(stateLock) {
      latestHandPoints = points21
      latestPrimaryHandSide = handSide
      latestHandConnections = connections
      latestStaticPoseLabel = staticPoseLabel
      latestFingerCount = fingerCount
      latestWristAngleDeg = wristAngleDeg
      latestHandDepthZ = avgZ
      latestPinchRatio = pinchRatio
      latestPinchDistanceCm = pinchDistanceCm
      handXFilter.filter(handTipX, nowMs)
      handYFilter.filter(handTipY, nowMs)
      latestPeakVelocity = max(latestPeakVelocity * 0.6f, speed)
    }
  }

  fun setUserSoftPaused(paused: Boolean): Boolean {
    synchronized(stateLock) {
      isUserSoftPaused = paused
      if (paused) {
        pinchClosedStartMs = 0L
        pinchFired = false
        latestHoldProgress = 0f
        kinematicsFsm.clearHoldOnly()
        currentStage = PipelineStage.SLEEP_USER_PAUSED
      } else {
        currentStage = PipelineStage.ACTIVE_TRACKING
      }
    }
    onSoftPauseChanged(paused)
    return paused
  }

  fun toggleUserSoftPause(): Boolean = setUserSoftPaused(!isUserSoftPaused)

  fun enterScreenSleepIfNeeded(
    nowMs: Long,
    watchdogIntervalMs: Long,
  ): Boolean {
    val shouldUpdate: Boolean
    synchronized(stateLock) {
      val enteringSleep = currentStage != PipelineStage.SLEEP_SCREEN_OFF
      currentStage = PipelineStage.SLEEP_SCREEN_OFF
      pinchClosedStartMs = 0L
      pinchFired = false
      if (enteringSleep) {
        kinematicsFsm.reset()
        handXFilter.reset()
        handYFilter.reset()
        handMissingSinceMs = 0L
        latestHandPoints = emptyList()
        latestPrimaryHandSide = null
        latestHandConnections = emptyList()
        latestPredictedRoi = null
        latestStaticPoseLabel = null
        latestFingerCount = null
        latestHoldProgress = 0f
        latestPeakVelocity = 0f
        latestPinchRatio = 1f
        latestPinchDistanceCm = null
        pinchWasOpen = false
      }
      shouldUpdate = enteringSleep || (nowMs - lastAnalyzedAtMs >= watchdogIntervalMs)
      if (shouldUpdate) {
        lastAnalyzedAtMs = nowMs
      }
    }
    return shouldUpdate
  }

  fun resetTransientTrackingOnStop(nowMs: Long) {
    synchronized(stateLock) {
      pinchClosedStartMs = 0L
      pinchFired = false
      pinchWasOpen = false
      kinematicsFsm.reset()
      handXFilter.reset()
      handYFilter.reset()
      handMissingSinceMs = 0L
      latestHandPoints = emptyList()
      latestPrimaryHandSide = null
      latestHandConnections = emptyList()
      latestPredictedRoi = null
      latestStaticPoseLabel = null
      latestFingerCount = null
      latestHoldProgress = 0f
      latestPeakVelocity = 0f
      latestPinchRatio = 1f
      latestPinchDistanceCm = null
      if (!isUserSoftPaused) {
        currentStage = PipelineStage.ACTIVE_TRACKING
      }
      lastAnalyzedAtMs = nowMs
    }
  }

  fun resetHandTrackingOutputs(nowMs: Long) {
    synchronized(stateLock) {
      if (handMissingSinceMs == 0L) {
        handMissingSinceMs = nowMs
      }
      val missingDurationMs = (nowMs - handMissingSinceMs).coerceAtLeast(0L)
      latestPredictedRoi = null
      latestStaticPoseLabel = null
      if (missingDurationMs >= HAND_MISSING_FILTER_GRACE_MS) {
        handXFilter.reset()
        handYFilter.reset()
        latestHandPoints = emptyList()
        latestPrimaryHandSide = null
        latestHandConnections = emptyList()
        latestPinchDistanceCm = null
        latestFingerCount = null
        kinematicsFsm.reset()
        latestHoldProgress = 0f
        latestPeakVelocity = 0f
        latestPinchRatio = 1f
        pinchWasOpen = false
        pinchClosedStartMs = 0L
        pinchFired = false
        if (!isUserSoftPaused && currentStage == PipelineStage.REFRACTORY) {
          currentStage = PipelineStage.ACTIVE_TRACKING
        }
      }
    }
  }

  fun processHandFrame(
    frame: NormalizedHandFrame,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    synchronized(stateLock) {
      handMissingSinceMs = 0L
    }

    if (isUserSoftPaused) {
      synchronized(stateLock) {
        latestHoldProgress = 0f
        pinchClosedStartMs = 0L
        pinchFired = false
        kinematicsFsm.clearHoldOnly()
      }
      return
    }

    if (frame.airPushDetected) {
      val emitted =
        tryEmitGesture(
          RawGestureDetection(
            gesture = GestureType.AIR_PUSH,
            source = frame.source,
            confidence = 0.93f,
          ),
          settings,
          nowMs,
        )
      if (emitted) {
        synchronized(stateLock) {
          kinematicsFsm.reset()
          latestHoldProgress = 0f
          pinchClosedStartMs = 0L
          pinchFired = false
        }
        return
      }
    }

    val fsmOutput =
      synchronized(stateLock) {
        kinematicsFsm.update(
          x = frame.smoothX,
          y = frame.smoothY,
          shoulderY = 0.86f,
          bodyScale = 0.35f,
          sensitivity = settings.sensitivity,
          holdDurationMs = settings.holdDurationMs,
          nowMs = nowMs,
          allowSwipes = true,
          allowVerticalSwipes = false,
        )
      }

    val palmHoldAllowed =
      (!frame.enforcePalmHoldFingerGate || frame.fingerCount >= 4) && !frame.isPinched
    synchronized(stateLock) {
      if (!palmHoldAllowed) {
        kinematicsFsm.clearHoldOnly()
      }
      latestHoldProgress = if (palmHoldAllowed) fsmOutput.holdProgress else 0f
      latestPeakVelocity = fsmOutput.peakVelocity
      currentStage =
        when (fsmOutput.state) {
          GestureKinematicsFsm.State.REFRACTORY_RETURN -> PipelineStage.REFRACTORY
          else -> PipelineStage.ACTIVE_TRACKING
        }
    }

    if (fsmOutput.detectedGesture != null) {
      if (fsmOutput.detectedGesture != GestureType.PALM_HOLD || palmHoldAllowed) {
        val emitted =
          tryEmitGesture(
            RawGestureDetection(
              gesture = fsmOutput.detectedGesture,
              source = frame.source,
              confidence = fsmOutput.confidence,
            ),
            settings,
            nowMs,
          )
        if (emitted) return
      }
    }

    // Discrete Pinch Tap: open -> closed pinch -> quick open release
    if (frame.hasPinchDistance && fsmOutput.peakVelocity < 0.85f) {
      val shouldEmitPinch =
        synchronized(stateLock) {
          if (frame.isOpenPinch) {
            val releasedQuickPinch =
              pinchWasOpen &&
                pinchClosedStartMs > 0L &&
                !pinchFired &&
                (nowMs - pinchClosedStartMs) in PINCH_TAP_MIN_DWELL_MS..PINCH_TAP_MAX_DWELL_MS
            pinchWasOpen = true
            pinchClosedStartMs = 0L
            pinchFired = false
            releasedQuickPinch
          } else if (pinchWasOpen && frame.isPinched) {
            if (pinchClosedStartMs == 0L) {
              pinchClosedStartMs = nowMs
            } else if (nowMs - pinchClosedStartMs > PINCH_TAP_MAX_DWELL_MS) {
              pinchFired = true
            }
            kinematicsFsm.clearHoldOnly()
            latestHoldProgress = 0f
            false
          } else {
            false
          }
        }
      if (shouldEmitPinch) {
        val emitted =
          tryEmitGesture(
            RawGestureDetection(
              gesture = GestureType.PINCH_TAP,
              source = frame.source,
              confidence = frame.pinchConfidence,
            ),
            settings,
            nowMs,
          )
        if (emitted) {
          synchronized(stateLock) {
            kinematicsFsm.reset()
            latestHoldProgress = 0f
          }
        }
      }
    }
  }

  private fun tryEmitGesture(
    detection: RawGestureDetection,
    settings: CalibrationSettings,
    nowMs: Long,
  ): Boolean {
    val resolvedAction = actionForGestureProvider(detection.gesture)
    if (resolvedAction == DeviceAction.NONE || isUserSoftPaused) {
      return false
    }

    var shouldInvokeGesture = false
    synchronized(stateLock) {
      val cooldownFloor = settings.cooldownMs
      if (nowMs - lastTriggerAtMs < cooldownFloor) {
        return false
      }
      val lastForGesture = perGestureLastTriggerMs[detection.gesture] ?: (Long.MIN_VALUE / 4)
      if (nowMs - lastForGesture < cooldownFloor) {
        return false
      }

      lastTriggerAtMs = nowMs
      perGestureLastTriggerMs[detection.gesture] = nowMs
      lastDetectedGesture = detection.gesture
      lastDetectedTimestamp = System.currentTimeMillis()
      lastDetectedElapsedMs = nowMs
      shouldInvokeGesture = true
    }

    if (shouldInvokeGesture) {
      onGestureDetected(detection)
    }
    return shouldInvokeGesture
  }

  fun recordCommittedFrame(nowMs: Long) {
    synchronized(stateLock) {
      lastAnalyzedAtMs = nowMs
      fpsFrameCount++
      if (nowMs - fpsWindowStartMs >= 1000L) {
        currentFps = fpsFrameCount
        fpsFrameCount = 0
        fpsWindowStartMs = nowMs
      }
    }
  }

  fun buildTelemetrySnapshot(
    exposureEv: Int,
    isLowLightBoostActive: Boolean,
    thermalThrottled: Boolean,
  ): DetectorTelemetry {
    synchronized(stateLock) {
      val snapshotStage = if (isUserSoftPaused) PipelineStage.SLEEP_USER_PAUSED else currentStage
      return DetectorTelemetry(
        fps = currentFps,
        handPoints = latestHandPoints,
        handConnections = latestHandConnections,
        handPoints3dCount = if (latestIsMediaPipeActive && latestHandPoints.size == 21) 21 else 0,
        handsDetectedCount = if (latestHandPoints.isNotEmpty()) 1 else 0,
        primaryHandSide = latestPrimaryHandSide,
        isMediaPipeActive = latestIsMediaPipeActive,
        predictedRoi = latestPredictedRoi,
        activeStaticHandPose = latestStaticPoseLabel,
        fingerCount = latestFingerCount,
        wristAngleDeg = latestWristAngleDeg,
        handDepthZ = latestHandDepthZ,
        holdProgress = latestHoldProgress,
        pinchRatio = latestPinchRatio,
        pinchDistanceCm = latestPinchDistanceCm,
        peakVelocity = latestPeakVelocity,
        meanLuma = latestMeanLuma,
        exposureEv = exposureEv,
        isLowLightBoostActive = isLowLightBoostActive,
        pipelineStage = snapshotStage,
        egoMotionSuppressed = latestEgoSuppressed,
        thermalThrottled = thermalThrottled,
        isUserSoftPaused = isUserSoftPaused,
        lastDetectedGesture = lastDetectedGesture,
        lastDetectionTimestamp = lastDetectedTimestamp,
        lastDetectionElapsedMs = lastDetectedElapsedMs,
        frameWidth = latestFrameWidth,
        frameHeight = latestFrameHeight,
      )
    }
  }
}

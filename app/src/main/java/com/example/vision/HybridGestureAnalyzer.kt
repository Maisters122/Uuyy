package com.example.vision

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import androidx.annotation.OptIn
import androidx.annotation.VisibleForTesting
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.example.model.CalibrationSettings
import com.example.model.DetectionSource
import com.example.model.DetectorTelemetry
import com.example.model.DeviceAction
import com.example.model.GestureType
import com.example.model.NormalizedRect
import com.example.model.PipelineStage
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.hypot
import kotlin.math.max

data class RawGestureDetection(
  val gesture: GestureType,
  val source: DetectionSource,
  val confidence: Float,
)

/**
 * Minimalist MediaPipe-only gesture analyzer.
 * Ignores background body/face/head landmarks and focuses solely on the user's raised hand.
 */
class HybridGestureAnalyzer(
  context: Context,
  private val sensorFusion: SensorFusionMonitor,
  private val lowLightController: LowLightController,
  private val settingsProvider: () -> CalibrationSettings,
  private val actionForGestureProvider: (GestureType) -> DeviceAction = { DeviceAction.NONE },
  private val onTelemetry: (DetectorTelemetry) -> Unit,
  private val onGestureDetected: (RawGestureDetection) -> Unit,
  private val onLuminanceSampled: (Float) -> Unit,
  initialSoftPaused: Boolean = false,
  private val onSoftPauseChanged: (Boolean) -> Unit = {},
) : ImageAnalysis.Analyzer {

  companion object {
    private const val PIPELINE_STALL_TIMEOUT_MS = 1200L
    private const val HARD_PIPELINE_ABANDON_MS = 4500L
    private const val MAX_IN_FLIGHT_FRAMES = 3

    private val teardownExecutor: ScheduledExecutorService =
      Executors.newScheduledThreadPool(2) { r ->
        Thread(r, "GestoCam-Teardown").apply { isDaemon = true }
      }
  }

  private val appContext = context.applicationContext

  private val mediaPipeEngine = MediaPipeHandEngine()
  private val yuvSegmenter = YuvHandSegmenter()
  private val kalmanTracker = KalmanRoiTracker()
  private val uprightExtractor = PooledUprightExtractor()

  private val processor =
    HandInteractionProcessor(
      actionForGestureProvider = actionForGestureProvider,
      onGestureDetected = onGestureDetected,
      initialSoftPaused = initialSoftPaused,
      onSoftPauseChanged = onSoftPauseChanged,
    )

  private class ActiveFrameLease(val startedAtMs: Long, val abandonOnce: () -> Unit)

  private val lifecycleLock = Any()
  private val kalmanLock = Any()
  private val activeFrameToken = AtomicLong(0L)
  private val frameSequence = AtomicLong(0L)
  @Volatile private var activeFrameStartedAtMs = 0L
  private val inFlightFramesCount = AtomicInteger(0)
  private val activeFrameLeases = ConcurrentHashMap<Long, ActiveFrameLease>()
  @Volatile private var isClosed = false
  private val mediaPipeDisposed = AtomicBoolean(false)
  private val detectorsDisposed = AtomicBoolean(false)
  private val detectorsClosed = AtomicBoolean(false)
  @Volatile private var lastRoiMissed = false

  fun setUserSoftPaused(paused: Boolean) {
    val settings = settingsProvider()
    val nowMs = SystemClock.elapsedRealtime()
    processor.setUserSoftPaused(paused)
    if (!isClosed) {
      emitTelemetry(settings, nowMs)
    }
  }

  fun toggleUserSoftPause(): Boolean {
    val settings = settingsProvider()
    val nowMs = SystemClock.elapsedRealtime()
    val next = processor.toggleUserSoftPause()
    if (!isClosed) {
      emitTelemetry(settings, nowMs)
    }
    return next
  }

  fun isSoftPaused(): Boolean = processor.isUserSoftPaused

  fun resetTransientStateOnStop() {
    yuvSegmenter.reset()
    synchronized(kalmanLock) {
      lastRoiMissed = true
      kalmanTracker.onHandMissed()
    }
    processor.resetTransientTrackingOnStop(SystemClock.elapsedRealtime())
  }

  @OptIn(ExperimentalGetImage::class)
  override fun analyze(imageProxy: ImageProxy) {
    try {
      analyzeInternal(imageProxy)
    } finally {
      runCatching { imageProxy.close() }
    }
  }

  private fun analyzeInternal(imageProxy: ImageProxy) {
    if (isClosed) return

    val nowMs = SystemClock.elapsedRealtime()
    val settings = settingsProvider()

    if (!sensorFusion.isScreenInteractive()) {
      val shouldUpdate =
        processor.enterScreenSleepIfNeeded(
          nowMs = nowMs,
          watchdogIntervalMs = HandInteractionProcessor.WATCHDOG_INTERVAL_MS,
        )
      if (shouldUpdate) {
        emitTelemetry(settings, nowMs)
      }
      return
    }

    reclaimExpiredLeases(nowMs)

    val existingToken = activeFrameToken.get()
    if (existingToken != 0L && nowMs - activeFrameStartedAtMs > PIPELINE_STALL_TIMEOUT_MS) {
      activeFrameToken.compareAndSet(existingToken, 0L)
    }

    val thermalFloor = if (sensorFusion.isThermalThrottled) 105L else 0L
    val targetIntervalMs =
      if (processor.isUserSoftPaused) {
        max(HandInteractionProcessor.WATCHDOG_INTERVAL_MS, thermalFloor)
      } else {
        max(settings.fpsMode.intervalMs, thermalFloor)
      }

    if (nowMs - processor.lastAnalyzedTimeMs() < targetIntervalMs) {
      return
    }

    if (
      inFlightFramesCount.get() >= MAX_IN_FLIGHT_FRAMES ||
        activeFrameToken.get() != 0L
    ) {
      return
    }

    val egoSuppressed =
      settings.imuCompensationEnabled && sensorFusion.gyroAngularSpeedRadSec > 0.85f
    val rotation = imageProxy.imageInfo.rotationDegrees
    val rotW = if (rotation == 90 || rotation == 270) imageProxy.height else imageProxy.width
    val rotH = if (rotation == 90 || rotation == 270) imageProxy.width else imageProxy.height
    processor.updateFrameMetrics(rotW, rotH, egoSuppressed)

    // Luma-only sampling when adaptive low-light boost is active (never draws YUV overlays or optical waves)
    val meanLuma =
      if (settings.adaptiveLowLightEnabled) {
        yuvSegmenter.analyzeImageProxy(
          imageProxy = imageProxy,
          rotationDegrees = rotation,
          mirrorHorizontal = settings.mirrorHorizontal,
          sensitivity = settings.sensitivity,
          enableSkinMask = false,
          hardwareProximityNear = false,
          nowMs = nowMs,
        ).meanLuma
      } else {
        processor.latestMeanLuma
      }
    processor.updateMeanLuma(meanLuma)
    onLuminanceSampled(meanLuma)

    val mpLoaded =
      if (mediaPipeEngine.isReady()) {
        true
      } else {
        mediaPipeEngine.triggerAsyncPreload(appContext)
        false
      }
    processor.setMediaPipeActive(mpLoaded)

    val acquiredInFlight =
      synchronized(lifecycleLock) {
        if (isClosed) {
          false
        } else {
          inFlightFramesCount.incrementAndGet()
          true
        }
      }
    if (!acquiredInFlight) return

    val inFlightReleased = AtomicBoolean(false)
    val mainUprightRefReleased = AtomicBoolean(false)
    fun releaseInFlightFrame() {
      if (!inFlightReleased.compareAndSet(false, true)) return
      val shouldDispose =
        synchronized(lifecycleLock) {
          inFlightFramesCount.decrementAndGet() == 0 && isClosed
        }
      if (shouldDispose) {
        disposeDetectorsIfClosed()
      }
    }

    var uprightBitmap: Bitmap? = null
    val uprightRefs = AtomicInteger(1)
    var frameToken = 0L
    var asyncPipelineArmed = false

    fun releaseUprightRef() {
      if (uprightRefs.decrementAndGet() == 0) {
        uprightExtractor.releaseUprightBitmap(uprightBitmap)
      }
    }

    fun releaseMainUprightRef() {
      if (mainUprightRefReleased.compareAndSet(false, true)) {
        releaseUprightRef()
      }
    }

    try {
      frameToken = frameSequence.incrementAndGet()
      if (processor.isUserSoftPaused || !mpLoaded) {
        if (!mpLoaded) {
          processor.clearMediaPipeMissTelemetry()
          mediaPipeEngine.resetTransientStates()
        }
        processor.recordCommittedFrame(nowMs)
        if (!isClosed) {
          emitTelemetry(settings, nowMs)
        }
        return
      }

      if (isClosed || !activeFrameToken.compareAndSet(0L, frameToken)) {
        return
      }
      activeFrameStartedAtMs = nowMs
      activeFrameLeases[frameToken] =
        ActiveFrameLease(startedAtMs = nowMs) {
          releaseMainUprightRef()
          releaseInFlightFrame()
        }

      val mirrorAtExtract = settings.mirrorHorizontal
      uprightBitmap =
        uprightExtractor.acquireUprightBitmap(
          imageProxy = imageProxy,
          rotationDegrees = rotation,
          mirrorHorizontal = mirrorAtExtract,
        )
      runCatching { imageProxy.close() }

      val localUpright = uprightBitmap
      if (localUpright == null || isClosed) {
        activeFrameLeases.remove(frameToken)
        activeFrameToken.compareAndSet(frameToken, 0L)
        if (!isClosed) {
          emitTelemetry(settings, nowMs)
        }
        return
      }
      processor.recordCommittedFrame(nowMs)
      processor.updateFrameMetrics(localUpright.width, localUpright.height, egoSuppressed)

      fun finishStep() {
        try {
          activeFrameLeases.remove(frameToken)
          val isOwnerFrame = activeFrameToken.compareAndSet(frameToken, 0L)
          if (isOwnerFrame && !isClosed) {
            emitTelemetry(settingsProvider(), SystemClock.elapsedRealtime())
          }
        } finally {
          activeFrameLeases.remove(frameToken)
          activeFrameToken.compareAndSet(frameToken, 0L)
          releaseMainUprightRef()
          releaseInFlightFrame()
        }
      }

      asyncPipelineArmed = true
      uprightRefs.incrementAndGet()
      val mpImageRelease: () -> Unit = { releaseUprightRef() }

      val accepted =
        mediaPipeEngine.detectAsync(
          uprightBitmap = localUpright,
          nowMs = nowMs,
          enableBimanual = false,
          mirrorHorizontal = mirrorAtExtract,
          activeRoi = null,
          contextForReinit = appContext,
          onImageReleased = mpImageRelease,
        ) { mpOutput ->
          try {
            if (isClosed || activeFrameToken.get() != frameToken) {
              return@detectAsync
            }
            val curSettings = settingsProvider()
            val cbMs = SystemClock.elapsedRealtime()
            if (mpOutput != null) {
              synchronized(kalmanLock) {
                lastRoiMissed = false
                kalmanTracker.observeHandBounds(mpOutput.analysis.bounds, cbMs, isHighConfidence = true)
              }
              processor.updatePredictedRoi(mpOutput.analysis.bounds)
              handleMediaPipeHandOutput(mpOutput, curSettings, cbMs)
            } else {
              synchronized(kalmanLock) {
                lastRoiMissed = true
                kalmanTracker.onHandMissed()
              }
              processor.onMediaPipeTransientMiss()
              processor.resetHandTrackingOutputs(cbMs)
            }
          } finally {
            finishStep()
          }
        }
      if (!accepted) {
        mpImageRelease()
        processor.resetHandTrackingOutputs(nowMs)
        finishStep()
      }
    } finally {
      if (!asyncPipelineArmed) {
        if (frameToken != 0L) {
          activeFrameLeases.remove(frameToken)
          activeFrameToken.compareAndSet(frameToken, 0L)
        }
        if (uprightBitmap != null) {
          releaseMainUprightRef()
        }
        releaseInFlightFrame()
      }
    }
  }

  private fun reclaimExpiredLeases(nowMs: Long) {
    val leaseIter = activeFrameLeases.entries.iterator()
    while (leaseIter.hasNext()) {
      val entry = leaseIter.next()
      if (nowMs - entry.value.startedAtMs > HARD_PIPELINE_ABANDON_MS) {
        if (activeFrameLeases.remove(entry.key, entry.value)) {
          activeFrameToken.compareAndSet(entry.key, 0L)
          entry.value.abandonOnce()
        }
      }
    }
  }

  private fun forceAbandonAllLeasesOnTeardown() {
    val leaseIter = activeFrameLeases.entries.iterator()
    while (leaseIter.hasNext()) {
      val entry = leaseIter.next()
      if (activeFrameLeases.remove(entry.key, entry.value)) {
        activeFrameToken.compareAndSet(entry.key, 0L)
        entry.value.abandonOnce()
      }
    }
  }

  @VisibleForTesting
  internal fun handleMediaPipeOutputForTest(
    output: MediaPipeFrameOutput,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    processor.setMediaPipeActive(true)
    handleMediaPipeHandOutput(output, settings, nowMs)
  }

  private fun handleMediaPipeHandOutput(
    output: MediaPipeFrameOutput,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    val analysis = output.analysis
    val smoothX = analysis.primaryIndexTip.x
    val smoothY = analysis.primaryIndexTip.y
    val (vx, vy) = synchronized(kalmanLock) { kalmanTracker.currentVelocity() }
    val speed = hypot(vx, vy)
    processor.updateMediaPipeTelemetry(
      points21 = analysis.points21,
      handSide = output.primaryHandSide,
      connections = MediaPipeHandEngine.HAND_CONNECTIONS,
      staticPoseLabel = analysis.staticPoseLabel,
      fingerCount = analysis.fingerCount,
      wristAngleDeg = analysis.wristAngleDeg,
      avgZ = analysis.avgZ,
      pinchRatio = analysis.pinchRatio,
      pinchDistanceCm = analysis.pinchDistanceCm,
      handTipX = smoothX,
      handTipY = smoothY,
      speed = speed,
      nowMs = nowMs,
    )

    val normalizedFrame =
      NormalizedHandFrame(
        source = DetectionSource.MEDIAPIPE_21,
        smoothX = smoothX,
        smoothY = smoothY,
        avgZ = analysis.avgZ,
        palmSpan = analysis.palmSpan,
        wristAngleDeg = analysis.wristAngleDeg,
        wristAngleRad = analysis.wristAngleRad,
        fingerCount = analysis.fingerCount,
        pinchRatio = analysis.pinchRatio,
        isPinched = analysis.isPinched || analysis.pinchRatio < 0.34f,
        isOpenPinch = !analysis.isPinched && analysis.pinchRatio > 0.46f,
        pinchDistanceCm = analysis.pinchDistanceCm,
        hasPinchDistance = true,
        enforcePalmHoldFingerGate = true,
        staticPose = analysis.staticPose,
        stableStaticGesture = output.stableStaticGesture,
        airPushDetected = output.airPushDetected,
        pinchConfidence = if (analysis.pinchDistanceCm != null) 0.96f else 0.94f,
        speed = speed,
      )
    processor.processHandFrame(normalizedFrame, settings, nowMs)
  }

  private fun emitTelemetry(
    @Suppress("UNUSED_PARAMETER") settings: CalibrationSettings,
    @Suppress("UNUSED_PARAMETER") nowMs: Long,
  ) {
    onTelemetry(
      processor.buildTelemetrySnapshot(
        exposureEv = lowLightController.currentEvIndex,
        isLowLightBoostActive = lowLightController.isLowLightBoostActive,
        thermalThrottled = sensorFusion.isThermalThrottled,
      )
    )
  }

  private fun disposeMediaPipeIfClosed() {
    if (isClosed && mediaPipeDisposed.compareAndSet(false, true)) {
      teardownExecutor.execute { runCatching { mediaPipeEngine.close() } }
    }
  }

  private fun closeExtractorIfIdle(force: Boolean = false) {
    if (
      detectorsDisposed.get() &&
        (force || inFlightFramesCount.get() == 0) &&
        detectorsClosed.compareAndSet(false, true)
    ) {
      teardownExecutor.execute { runCatching { uprightExtractor.recycle() } }
    }
  }

  private fun disposeDetectorsIfClosed(force: Boolean = false) {
    disposeMediaPipeIfClosed()
    if (isClosed) {
      detectorsDisposed.compareAndSet(false, true)
      closeExtractorIfIdle(force = force)
    }
  }

  fun close() {
    val shouldDisposeNow =
      synchronized(lifecycleLock) {
        isClosed = true
        mediaPipeEngine.beginClose()
        inFlightFramesCount.get() == 0
      }
    disposeMediaPipeIfClosed()
    if (shouldDisposeNow || inFlightFramesCount.get() == 0) {
      disposeDetectorsIfClosed()
    } else {
      teardownExecutor.schedule(
        {
          if (isClosed && !detectorsClosed.get()) {
            reclaimExpiredLeases(SystemClock.elapsedRealtime())
            forceAbandonAllLeasesOnTeardown()
            disposeDetectorsIfClosed(force = true)
          }
        },
        HARD_PIPELINE_ABANDON_MS + 150L,
        TimeUnit.MILLISECONDS,
      )
    }
  }

  @VisibleForTesting
  internal fun injectStalledInFlightFrameForTest(startedAtMs: Long) {
    val token = frameSequence.incrementAndGet()
    inFlightFramesCount.incrementAndGet()
    val released = AtomicBoolean(false)
    activeFrameLeases[token] =
      ActiveFrameLease(startedAtMs) {
        if (released.compareAndSet(false, true)) {
          inFlightFramesCount.decrementAndGet()
        }
      }
  }

  @VisibleForTesting
  internal fun inFlightFrameCountForTest(): Int = inFlightFramesCount.get()

  @VisibleForTesting
  internal fun isDetectorsDisposedForTest(): Boolean = detectorsDisposed.get()

  @VisibleForTesting
  internal fun isDetectorsClosedForTest(): Boolean = detectorsClosed.get()

  @VisibleForTesting
  internal fun handleMediaPipeMissForTest(nowMs: Long) {
    processor.onMediaPipeTransientMiss()
    processor.resetHandTrackingOutputs(nowMs)
  }

  @VisibleForTesting
  internal fun latestPredictedRoiForTest(): NormalizedRect? = processor.latestPredictedRoi

  @VisibleForTesting
  internal fun telemetrySnapshotForTest(): DetectorTelemetry =
    processor.buildTelemetrySnapshot(
      exposureEv = lowLightController.currentEvIndex,
      isLowLightBoostActive = lowLightController.isLowLightBoostActive,
      thermalThrottled = sensorFusion.isThermalThrottled,
    )
}

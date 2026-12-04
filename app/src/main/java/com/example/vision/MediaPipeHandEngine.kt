package com.example.vision

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import androidx.annotation.VisibleForTesting
import com.example.model.GestureType
import com.example.model.NormalizedPoint
import com.example.model.NormalizedRect
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import java.util.ArrayDeque
import java.util.LinkedHashMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.sqrt

data class Landmark3D(val x: Float, val y: Float, val z: Float)

data class HandPoseAnalysis(
  val points21: List<NormalizedPoint>,
  val landmarks3d: List<Landmark3D>,
  val worldLandmarks3d: List<Landmark3D>,
  val bounds: NormalizedRect,
  val primaryIndexTip: NormalizedPoint,
  val pinchRatio: Float,
  val pinchDistanceCm: Float? = null,
  val isPinched: Boolean = false,
  val fingerCount: Int,
  val staticPose: GestureType?,
  val staticPoseLabel: String?,
  val wristAngleRad: Float,
  val wristAngleDeg: Float,
  val avgZ: Float,
  val palmSpan: Float,
  val primaryHandSide: String? = null,
)

data class MediaPipeFrameOutput(
  val analysis: HandPoseAnalysis,
  val secondaryHandPoints: List<NormalizedPoint>,
  val handsDetectedCount: Int,
  val primaryHandSide: String?,
  val stableStaticGesture: GestureType?,
  val airPushDetected: Boolean,
  val bimanualGesture: GestureType?,
)

/**
 * Per-landmark 21-point One-Euro filter bank to suppress joint jitter in HUD rendering and
 * index pointer tracking while preserving instant snap on rapid motion.
 */
class HandSkeletonSmoother(
  minCutoff: Float = 2.2f,
  beta: Float = 6.5f,
) {
  private val xFilters = Array(21) { OneEuroFilter(minCutoff = minCutoff, beta = beta) }
  private val yFilters = Array(21) { OneEuroFilter(minCutoff = minCutoff, beta = beta) }

  fun smooth(points: List<NormalizedPoint>, nowMs: Long): List<NormalizedPoint> {
    if (points.size != 21) return points
    return List(21) { i ->
      val p = points[i]
      NormalizedPoint(
        x = xFilters[i].filter(p.x, nowMs).coerceIn(0f, 1f),
        y = yFilters[i].filter(p.y, nowMs).coerceIn(0f, 1f),
      )
    }
  }

  fun reset() {
    for (i in 0 until 21) {
      xFilters[i].reset()
      yFilters[i].reset()
    }
  }
}

/**
 * MediaPipe HandLandmarker powered by async RunningMode.LIVE_STREAM + numHands = 2 + metric 3D
 * worldLandmarks + Left/Right handedness + handedness-aware 21-joint One-Euro skeleton smoothing.
 */
class MediaPipeHandEngine {
  private data class PendingAsyncRequest(
    val timestampMs: Long,
    val nowMs: Long,
    val enableBimanual: Boolean,
    val mirrorHorizontal: Boolean,
    val activeRoi: NormalizedRect?,
    val onComplete: (MediaPipeFrameOutput?) -> Unit,
    val onImageReleased: () -> Unit,
    val callbackInvoked: AtomicBoolean = AtomicBoolean(false),
    val imageReleased: AtomicBoolean = AtomicBoolean(false),
  ) {
    fun notifyCompleteOnce(output: MediaPipeFrameOutput?) {
      if (callbackInvoked.compareAndSet(false, true)) {
        onComplete(output)
      }
    }

    fun notifyImageReleasedOnce() {
      if (imageReleased.compareAndSet(false, true)) {
        onImageReleased()
      }
    }
  }

  private val detectorLock = Any()
  private val requestsLock = Any()
  @Volatile private var handLandmarker: HandLandmarker? = null
  @Volatile private var loadedGeneration = -1
  @Volatile private var missingModelGeneration = -1
  @Volatile private var failedInit = false
  @Volatile private var lastFailedInitMs = 0L
  @Volatile private var forceCpuDelegate = false
  @Volatile private var activeDelegate = Delegate.CPU
  @Volatile private var runtimeGpuFailurePending = false
  @Volatile private var closed = false
  private val closing = AtomicBoolean(false)
  private var lastVideoTimestampMs = 0L
  private var lastInputW = 0
  private var lastInputH = 0

  private val inFlightRequests = LinkedHashMap<Long, PendingAsyncRequest>()
  private var latestSubmittedTimestampMs = 0L
  private val pendingStateReset = AtomicBoolean(false)
  private val leftHandSmoother = HandSkeletonSmoother()
  private val rightHandSmoother = HandSkeletonSmoother()
  private val primaryFallbackSmoother = HandSkeletonSmoother()
  private val secondaryFallbackSmoother = HandSkeletonSmoother()
  private var secondHandMissingSinceMs = 0L

  // Dwell state for static 21-point gestures (prevents accidental triggers during transitions)
  private var candidatePose: GestureType? = null
  private var candidateSinceMs = 0L
  private var poseFired = false
  private var mpMissSinceMs = 0L

  // Sliding history for Z-axis air push detection (includes centroid bounds against sideways swipes)
  private data class DepthSample(
    val timeMs: Long,
    val palmSpan: Float,
    val avgZ: Float,
    val cx: Float,
    val cy: Float,
  )
  private val depthHistory = ArrayDeque<DepthSample>()
  private var lastAirPushMs = Long.MIN_VALUE / 4

  // Sliding history for bimanual 2-hand spread/pinch distance
  private data class BimanualSample(val timeMs: Long, val centerDist: Float)
  private val bimanualHistory = ArrayDeque<BimanualSample>()
  private var lastBimanualMs = Long.MIN_VALUE / 4

  private val preloadInFlight = AtomicBoolean(false)

  fun isReady(): Boolean =
    !closed && !closing.get() && handLandmarker != null && loadedGeneration == HandModelManager.modelGeneration

  /** Signals immediate teardown without waiting on [detectorLock] so ongoing inits abort fast. */
  fun beginClose() {
    closing.set(true)
  }

  fun triggerAsyncPreload(context: Context) {
    if (closed || closing.get() || isReady()) return
    val gen = HandModelManager.modelGeneration
    if (handLandmarker == null && missingModelGeneration == gen) return
    val nowMs = SystemClock.elapsedRealtime()
    if (failedInit && loadedGeneration == gen && nowMs - lastFailedInitMs < FAILED_INIT_RETRY_MS) {
      return
    }
    if (!preloadInFlight.compareAndSet(false, true)) return
    val appCtx = context.applicationContext
    preloadExecutor.execute {
      try {
        ensureLoaded(appCtx)
      } finally {
        preloadInFlight.set(false)
      }
    }
  }

  fun ensureLoaded(context: Context): Boolean {
    if (closed || closing.get()) return false
    val drained = mutableListOf<PendingAsyncRequest>()
    val ready =
      synchronized(detectorLock) {
        ensureLoadedLocked(context, drained)
      }
    drained.forEach { req ->
      req.notifyImageReleasedOnce()
      req.notifyCompleteOnce(null)
    }
    return ready
  }

  private fun ensureLoadedLocked(
    context: Context,
    drainedOut: MutableList<PendingAsyncRequest>,
  ): Boolean {
    if (closed || closing.get()) return false
    val gen = HandModelManager.modelGeneration
    if (handLandmarker != null && loadedGeneration == gen) return true
    if (handLandmarker == null && missingModelGeneration == gen) return false
    val nowMs = SystemClock.elapsedRealtime()
    if (failedInit && loadedGeneration == gen && nowMs - lastFailedInitMs < FAILED_INIT_RETRY_MS) {
      return false
    }

    val buffer = HandModelManager.loadModelBuffer(context)
    if (buffer == null) {
      closeDetectorOnlyLocked(drainedOut)
      loadedGeneration = gen
      missingModelGeneration = gen
      failedInit = false
      lastVideoTimestampMs = 0L
      return false
    }
    missingModelGeneration = -1
    closeDetectorOnlyLocked(drainedOut)
    if (closed || closing.get()) return false
    loadedGeneration = gen
    lastVideoTimestampMs = 0L

    val (created, chosenDelegate) =
      synchronized(gpuLifecycleLock) {
        if (closed || closing.get()) {
          null to Delegate.CPU
        } else {
          val gpuInstance =
            if (!forceCpuDelegate) {
              runCatching { buildLandmarker(context, buffer, Delegate.GPU) }.getOrNull()
            } else {
              null
            }
          val instance: HandLandmarker?
          val delegateUsed: Delegate
          if (gpuInstance != null) {
            instance = gpuInstance
            delegateUsed = Delegate.GPU
          } else {
            delegateUsed = Delegate.CPU
            instance =
              runCatching {
                  buffer.rewind()
                  buildLandmarker(context, buffer, Delegate.CPU)
                }
                .getOrNull()
          }
          if (instance != null && (closed || closing.get())) {
            runCatching { instance.close() }
            null to delegateUsed
          } else {
            instance to delegateUsed
          }
        }
      }

    return if (created != null) {
      activeDelegate = chosenDelegate
      runtimeGpuFailurePending = false
      handLandmarker = created
      failedInit = false
      true
    } else {
      if (!closed && !closing.get()) {
        failedInit = true
        lastFailedInitMs = nowMs
      }
      false
    }
  }

  private fun buildLandmarker(
    context: Context,
    modelBuffer: java.nio.ByteBuffer,
    delegate: Delegate,
  ): HandLandmarker {
    val baseOptions =
      BaseOptions.builder()
        .setModelAssetBuffer(modelBuffer)
        .setDelegate(delegate)
        .build()

    val options =
      HandLandmarker.HandLandmarkerOptions.builder()
        .setBaseOptions(baseOptions)
        .setRunningMode(RunningMode.LIVE_STREAM)
        .setNumHands(1)
        .setMinHandDetectionConfidence(0.45f)
        .setMinHandPresenceConfidence(0.45f)
        .setMinTrackingConfidence(0.40f)
        .setResultListener { result, inputImage ->
          onLiveStreamResult(result, inputImage)
        }
        .setErrorListener { error ->
          handleLiveStreamError(error)
        }
        .build()

    return HandLandmarker.createFromOptions(context, options)
  }

  private fun handleLiveStreamError(error: RuntimeException?) {
    Log.w(TAG, "MediaPipe LIVE_STREAM runtime error (delegate=$activeDelegate)", error)
    if (activeDelegate == Delegate.GPU && !closed && !closing.get()) {
      forceCpuDelegate = true
      runtimeGpuFailurePending = true
    }
    val target =
      synchronized(requestsLock) {
        // Prefer oldest live un-invoked un-released frame before falling back to any un-released frame.
        val entry =
          inFlightRequests.entries.firstOrNull {
            !it.value.imageReleased.get() && !it.value.callbackInvoked.get()
          }
            ?: inFlightRequests.entries.firstOrNull { !it.value.imageReleased.get() }
            ?: inFlightRequests.entries.firstOrNull()
        entry?.also { inFlightRequests.remove(it.key) }?.value
      }
    target?.notifyImageReleasedOnce()
    target?.notifyCompleteOnce(null)
  }

  /**
   * Submits an upright frame asynchronously to MediaPipe LIVE_STREAM.
   * Returns true if submitted (callback [onComplete] and lease release [onImageReleased] are
   * guaranteed to fire once); returns false immediately without invoking [onComplete] or
   * [onImageReleased] if the engine is not loaded or already closed.
   */
  fun detectAsync(
    uprightBitmap: Bitmap,
    nowMs: Long,
    enableBimanual: Boolean,
    mirrorHorizontal: Boolean,
    activeRoi: NormalizedRect? = null,
    contextForReinit: Context? = null,
    onImageReleased: () -> Unit = {},
    onComplete: (MediaPipeFrameOutput?) -> Unit,
  ): Boolean {
    if (closed || closing.get()) return false
    val drainedOnReinit = mutableListOf<PendingAsyncRequest>()
    val superseded = mutableListOf<PendingAsyncRequest>()
    val timedOut = mutableListOf<PendingAsyncRequest>()
    var failedReq: PendingAsyncRequest? = null
    var submitted = false

    synchronized(detectorLock) {
      if (!closed && !closing.get() && !uprightBitmap.isRecycled) {
        val hasHardNativeStall =
          synchronized(requestsLock) {
            inFlightRequests.values.any { nowMs - it.nowMs > HARD_NATIVE_STALL_MS }
          }
        if (
          contextForReinit != null &&
            handLandmarker != null &&
            (hasHardNativeStall ||
              runtimeGpuFailurePending ||
              (lastInputW != 0 &&
                (lastInputW != uprightBitmap.width || lastInputH != uprightBitmap.height)))
        ) {
          runtimeGpuFailurePending = false
          closeDetectorOnlyLocked(drainedOnReinit)
          triggerAsyncPreload(contextForReinit)
        }

        val detector = handLandmarker
        if (detector != null && !closed && !closing.get()) {
          lastInputW = uprightBitmap.width
          lastInputH = uprightBitmap.height

          val monotonicTs =
            if (nowMs <= lastVideoTimestampMs) lastVideoTimestampMs + 1L else nowMs
          lastVideoTimestampMs = monotonicTs

          val req =
            PendingAsyncRequest(
              timestampMs = monotonicTs,
              nowMs = nowMs,
              enableBimanual = enableBimanual,
              mirrorHorizontal = mirrorHorizontal,
              activeRoi = activeRoi,
              onComplete = onComplete,
              onImageReleased = onImageReleased,
            )

          synchronized(requestsLock) {
            for ((_, existing) in inFlightRequests) {
              if (!existing.callbackInvoked.get()) {
                if (nowMs - existing.nowMs > SOFT_CALLBACK_TIMEOUT_MS) {
                  timedOut.add(existing)
                } else {
                  superseded.add(existing)
                }
              }
            }
            // Keep timed-out entries in [inFlightRequests] until MediaPipe's native callback,
            // error listener, or [closeDetectorOnlyLocked] releases the underlying MPImage/Bitmap.
            // This preserves strict FIFO alignment for ErrorListener and avoids Bitmap corruption.
            latestSubmittedTimestampMs = monotonicTs
            inFlightRequests[monotonicTs] = req
          }

          var mpImage: MPImage? = null
          try {
            mpImage = BitmapImageBuilder(uprightBitmap).build()
            detector.detectAsync(mpImage, monotonicTs)
            submitted = true
          } catch (_: Throwable) {
            runCatching { mpImage?.close() }
            synchronized(requestsLock) {
              inFlightRequests.remove(monotonicTs)
            }
            failedReq = req
            submitted = true
          }
        }
      }
    }

    drainedOnReinit.forEach {
      it.notifyImageReleasedOnce()
      it.notifyCompleteOnce(null)
    }
    superseded.forEach { it.notifyCompleteOnce(null) }
    timedOut.forEach { it.notifyCompleteOnce(null) }
    failedReq?.let {
      it.notifyImageReleasedOnce()
      it.notifyCompleteOnce(null)
    }
    return submitted
  }

  private fun onLiveStreamResult(result: HandLandmarkerResult, inputImage: MPImage) {
    runCatching { inputImage.close() }
    val resultTs = result.timestampMs()
    var req: PendingAsyncRequest? = null
    var isSuperseded = false
    synchronized(requestsLock) {
      req = inFlightRequests.remove(resultTs)
      val matched = req
      isSuperseded =
        matched == null ||
          matched.timestampMs != latestSubmittedTimestampMs ||
          matched.callbackInvoked.get()
    }
    val matchedReq = req ?: return
    matchedReq.notifyImageReleasedOnce()
    if (isSuperseded) {
      matchedReq.notifyCompleteOnce(null)
      return
    }
    val output =
      runCatching {
          processLandmarkerResult(
            result = result,
            nowMs = matchedReq.nowMs,
            enableBimanual = matchedReq.enableBimanual,
            mirrorHorizontal = matchedReq.mirrorHorizontal,
            activeRoi = matchedReq.activeRoi,
          )
        }
        .getOrNull()
    matchedReq.notifyCompleteOnce(output)
  }

  private fun smootherForHandSide(side: String?, isPrimary: Boolean): HandSkeletonSmoother =
    when (side) {
      "Izq." -> leftHandSmoother
      "Der." -> rightHandSmoother
      else -> if (isPrimary) primaryFallbackSmoother else secondaryFallbackSmoother
    }

  @Synchronized
  private fun processLandmarkerResult(
    result: HandLandmarkerResult,
    nowMs: Long,
    enableBimanual: Boolean,
    mirrorHorizontal: Boolean,
    activeRoi: NormalizedRect?,
  ): MediaPipeFrameOutput? {
    if (pendingStateReset.compareAndSet(true, false)) {
      resetTransientStates()
    }
    val allHands = result.landmarks()
    val firstHand = allHands.firstOrNull()
    if (firstHand == null || firstHand.size < 21) {
      if (mpMissSinceMs == 0L) {
        mpMissSinceMs = nowMs
      }
      if (nowMs - mpMissSinceMs >= MP_MISS_GRACE_MS) {
        resetTransientStates()
      }
      return null
    }
    mpMissSinceMs = 0L

    val rawHandedness =
      result.handedness().firstOrNull()?.firstOrNull()?.categoryName()
    val resolvedHandSide = mapHandednessLabel(rawHandedness, mirrorHorizontal)

    fun mapX(x: Float): Float {
      val clamped = x.coerceIn(0f, 1f)
      return if (activeRoi != null) (activeRoi.left + clamped * activeRoi.width).coerceIn(0f, 1f)
      else clamped
    }
    fun mapY(y: Float): Float {
      val clamped = y.coerceIn(0f, 1f)
      return if (activeRoi != null) (activeRoi.top + clamped * activeRoi.height).coerceIn(0f, 1f)
      else clamped
    }

    val zScale = activeRoi?.width ?: 1f
    val mapped3d =
      firstHand.map { lm ->
        Landmark3D(
          x = mapX(lm.x()),
          y = mapY(lm.y()),
          z = lm.z() * zScale,
        )
      }

    val worldFirst =
      result.worldLandmarks().firstOrNull()?.takeIf { it.size >= 21 }?.map { lm ->
        Landmark3D(lm.x(), lm.y(), lm.z())
      }

    val rawAnalysis =
      classify21Landmarks(
        landmarks3d = mapped3d,
        worldLandmarks3d = worldFirst,
        primaryHandSide = resolvedHandSide,
      )
    val primarySmoother = smootherForHandSide(resolvedHandSide, isPrimary = true)
    val smoothedPts = primarySmoother.smooth(rawAnalysis.points21, nowMs)
    val analysis =
      rawAnalysis.copy(
        points21 = smoothedPts,
        primaryIndexTip = smoothedPts.getOrElse(8) { rawAnalysis.primaryIndexTip },
      )

    // Secondary hand (if present) for HUD & bimanual gestures with handedness-consistent smoothing
    val secondHand = allHands.getOrNull(1)?.takeIf { it.size >= 21 }
    val secondaryPoints =
      if (secondHand != null) {
        secondHandMissingSinceMs = 0L
        val rawSecondHandedness =
          result.handedness().getOrNull(1)?.firstOrNull()?.categoryName()
        val resolvedSecondSide = mapHandednessLabel(rawSecondHandedness, mirrorHorizontal)
        val rawSecondPts = secondHand.map { lm -> NormalizedPoint(mapX(lm.x()), mapY(lm.y())) }
        val secondSmoother =
          if (resolvedSecondSide != null && resolvedSecondSide != resolvedHandSide) {
            smootherForHandSide(resolvedSecondSide, isPrimary = false)
          } else {
            secondaryFallbackSmoother
          }
        secondSmoother.smooth(rawSecondPts, nowMs)
      } else {
        if (secondHandMissingSinceMs == 0L) {
          secondHandMissingSinceMs = nowMs
        }
        if (nowMs - secondHandMissingSinceMs >= MP_MISS_GRACE_MS) {
          secondaryFallbackSmoother.reset()
        }
        emptyList()
      }

    var detectedBimanual: GestureType? = null
    if (enableBimanual && secondHand != null) {
      val h0CenterX = (mapped3d[0].x + mapped3d[9].x) * 0.5f
      val h0CenterY = (mapped3d[0].y + mapped3d[9].y) * 0.5f
      val h1CenterX = (mapX(secondHand[0].x()) + mapX(secondHand[9].x())) * 0.5f
      val h1CenterY = (mapY(secondHand[0].y()) + mapY(secondHand[9].y())) * 0.5f
      val centerDist = hypot(h0CenterX - h1CenterX, h0CenterY - h1CenterY)

      bimanualHistory.addLast(BimanualSample(nowMs, centerDist))
      while (bimanualHistory.isNotEmpty() && nowMs - bimanualHistory.first().timeMs > 420L) {
        bimanualHistory.removeFirst()
      }
      if (bimanualHistory.size >= 4 && nowMs - lastBimanualMs > 1100L) {
        val oldest = bimanualHistory.first()
        val delta = centerDist - oldest.centerDist
        val ratio = centerDist / oldest.centerDist.coerceAtLeast(0.08f)
        detectedBimanual =
          when {
            delta > 0.16f && ratio > 1.40f -> GestureType.BIMANUAL_SPREAD
            delta < -0.16f && ratio < 0.65f -> GestureType.BIMANUAL_PINCH
            else -> null
          }
        if (detectedBimanual != null) {
          lastBimanualMs = nowMs
          bimanualHistory.clear()
        }
      }
    } else {
      bimanualHistory.clear()
    }

    // Dwell filter for static 21-point gestures (~320 ms hold)
    var firedStatic: GestureType? = null
    val detectedStatic = analysis.staticPose
    if (detectedStatic != null && detectedStatic != GestureType.PALM_HOLD) {
      if (detectedStatic == candidatePose) {
        if (!poseFired && nowMs - candidateSinceMs >= 320L) {
          poseFired = true
          firedStatic = detectedStatic
        }
      } else {
        candidatePose = detectedStatic
        candidateSinceMs = nowMs
        poseFired = false
      }
    } else {
      candidatePose = null
      candidateSinceMs = 0L
      poseFired = false
    }

    // Z-axis air push detection: open palm pushed straight toward camera without sideways swipe
    var airPush = false
    val palmCx = (mapped3d[0].x + mapped3d[9].x) * 0.5f
    val palmCy = (mapped3d[0].y + mapped3d[9].y) * 0.5f
    depthHistory.addLast(DepthSample(nowMs, analysis.palmSpan, analysis.avgZ, palmCx, palmCy))
    while (depthHistory.isNotEmpty() && nowMs - depthHistory.first().timeMs > 320L) {
      depthHistory.removeFirst()
    }
    if (
      depthHistory.size >= 4 &&
        analysis.fingerCount >= 4 &&
        !analysis.isPinched &&
        nowMs - lastAirPushMs > 950L
    ) {
      val oldest = depthHistory.first()
      val lateralShift = hypot(palmCx - oldest.cx, palmCy - oldest.cy)
      if (oldest.palmSpan >= 0.055f && lateralShift < 0.14f) {
        val spanGrowth = analysis.palmSpan / oldest.palmSpan.coerceAtLeast(0.03f)
        val zDelta = analysis.avgZ - oldest.avgZ
        if ((spanGrowth > 1.42f && zDelta < -0.02f) || spanGrowth > 1.56f) {
          airPush = true
          lastAirPushMs = nowMs
          depthHistory.clear()
        }
      }
    }

    return MediaPipeFrameOutput(
      analysis = analysis,
      secondaryHandPoints = secondaryPoints,
      handsDetectedCount = allHands.size,
      primaryHandSide = resolvedHandSide,
      stableStaticGesture = firedStatic,
      airPushDetected = airPush,
      bimanualGesture = detectedBimanual,
    )
  }

  @Synchronized
  fun resetTransientStates() {
    candidatePose = null
    candidateSinceMs = 0L
    poseFired = false
    mpMissSinceMs = 0L
    secondHandMissingSinceMs = 0L
    depthHistory.clear()
    bimanualHistory.clear()
    leftHandSmoother.reset()
    rightHandSmoother.reset()
    primaryFallbackSmoother.reset()
    secondaryFallbackSmoother.reset()
  }

  @VisibleForTesting
  internal fun smoothBimanualForTest(
    primaryPoints: List<NormalizedPoint>,
    primarySide: String?,
    secondaryPoints: List<NormalizedPoint>,
    secondarySide: String?,
    nowMs: Long,
  ): Pair<List<NormalizedPoint>, List<NormalizedPoint>> {
    val firstSmoothed = smootherForHandSide(primarySide, isPrimary = true).smooth(primaryPoints, nowMs)
    val secondSmoother =
      if (secondarySide != null && secondarySide != primarySide) {
        smootherForHandSide(secondarySide, isPrimary = false)
      } else {
        secondaryFallbackSmoother
      }
    val secondSmoothed = secondSmoother.smooth(secondaryPoints, nowMs)
    return firstSmoothed to secondSmoothed
  }

  @VisibleForTesting
  internal fun simulateGpuRuntimeErrorForTest() {
    activeDelegate = Delegate.GPU
    handleLiveStreamError(RuntimeException("Simulated GPU delegate failure"))
  }

  @VisibleForTesting
  internal fun isCpuDelegateForcedForTest(): Boolean = forceCpuDelegate

  @VisibleForTesting
  internal fun hasRuntimeGpuFallbackPendingForTest(): Boolean = runtimeGpuFailurePending

  private fun closeDetectorOnlyLocked(drainedOut: MutableList<PendingAsyncRequest>) {
    val toClose = handLandmarker
    handLandmarker = null
    if (toClose != null) {
      synchronized(gpuLifecycleLock) {
        runCatching { toClose.close() }
      }
    }
    pendingStateReset.set(true)
    synchronized(requestsLock) {
      drainedOut.addAll(inFlightRequests.values)
      inFlightRequests.clear()
      latestSubmittedTimestampMs = 0L
    }
  }

  fun close() {
    closing.set(true)
    val drained = mutableListOf<PendingAsyncRequest>()
    synchronized(detectorLock) {
      closed = true
      closeDetectorOnlyLocked(drained)
      lastVideoTimestampMs = 0L
      lastInputW = 0
      lastInputH = 0
    }
    drained.forEach {
      it.notifyImageReleasedOnce()
      it.notifyCompleteOnce(null)
    }
    resetTransientStates()
  }

  companion object {
    private const val TAG = "MediaPipeHandEngine"
    private val gpuLifecycleLock = Any()
    private val preloadExecutor =
      java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread(r, "GestoCam-MP-Preload").apply { isDaemon = true }
      }
    private const val FAILED_INIT_RETRY_MS = 4000L
    private const val SOFT_CALLBACK_TIMEOUT_MS = 5000L
    private const val HARD_NATIVE_STALL_MS = 12000L
    private const val MP_MISS_GRACE_MS = 160L
    const val METRIC_PINCH_THRESHOLD_CM = 3.2f

    /** Standard MediaPipe 21-point hand skeleton bone edges. */
    val HAND_CONNECTIONS: List<Pair<Int, Int>> =
      listOf(
        0 to 1, 1 to 2, 2 to 3, 3 to 4,         // Thumb
        0 to 5, 5 to 6, 6 to 7, 7 to 8,         // Index
        5 to 9, 9 to 10, 10 to 11, 11 to 12,    // Middle
        9 to 13, 13 to 14, 14 to 15, 15 to 16,  // Ring
        13 to 17, 17 to 18, 18 to 19, 19 to 20, // Pinky
        0 to 17,                                // Palm base
      )

    /**
     * MediaPipe HandLandmarker predicts handedness assuming a selfie/mirrored camera feed.
     * Invert labels only when [mirrorHorizontal] is false.
     */
    fun mapHandednessLabel(rawCategory: String?, mirrorHorizontal: Boolean): String? {
      if (rawCategory.isNullOrBlank()) return null
      val isLeftRaw = rawCategory.equals("Left", ignoreCase = true)
      val isRightRaw = rawCategory.equals("Right", ignoreCase = true)
      if (!isLeftRaw && !isRightRaw) return null
      val isLeftUser = if (mirrorHorizontal) isLeftRaw else !isLeftRaw
      return if (isLeftUser) "Izq." else "Der."
    }

    /**
     * 3D cosine alignment between bone segments (a->b) and (b->c).
     * Returns +1.0 for a straight finger, ~0.0 for 90 deg curl, < 0 for tight fist.
     */
    fun phalanxStraightnessCos3D(a: Landmark3D, b: Landmark3D, c: Landmark3D): Float {
      val v1x = b.x - a.x
      val v1y = b.y - a.y
      val v1z = b.z - a.z
      val v2x = c.x - b.x
      val v2y = c.y - b.y
      val v2z = c.z - b.z
      val m1 = sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
      val m2 = sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
      if (m1 < 1e-5f || m2 < 1e-5f) return 0f
      return ((v1x * v2x + v1y * v2y + v1z * v2z) / (m1 * m2)).coerceIn(-1f, 1f)
    }

    private fun dist3D(a: Landmark3D, b: Landmark3D): Float {
      val dx = a.x - b.x
      val dy = a.y - b.y
      val dz = a.z - b.z
      return sqrt(dx * dx + dy * dy + dz * dz)
    }

    private fun dist2D(a: Landmark3D, b: Landmark3D): Float = hypot(a.x - b.x, a.y - b.y)

    /**
     * Orientation-invariant 3D 21-point hand classifier.
     * Uses metric `worldLandmarks3d` (meters) both for phalanx joint-angle straightness and
     * distance-invariant 3D pinch detection (`pinchDistanceCm`).
     */
    fun classify21Landmarks(
      landmarks3d: List<Landmark3D>,
      worldLandmarks3d: List<Landmark3D>? = null,
      primaryHandSide: String? = null,
    ): HandPoseAnalysis {
      val pts = landmarks3d.map { NormalizedPoint(it.x, it.y) }
      val wrist = landmarks3d[0]
      val middleMcp = landmarks3d[9]
      val indexTip = landmarks3d[8]

      var minX = 1f
      var minY = 1f
      var maxX = 0f
      var maxY = 0f
      var zSum = 0f
      for (lm in landmarks3d) {
        if (lm.x < minX) minX = lm.x
        if (lm.y < minY) minY = lm.y
        if (lm.x > maxX) maxX = lm.x
        if (lm.y > maxY) maxY = lm.y
        zSum += lm.z
      }
      val avgZ = zSum / landmarks3d.size.coerceAtLeast(1)
      val palmSpan = dist2D(wrist, middleMcp).coerceAtLeast(0.03f)

      val hasWorld = worldLandmarks3d != null && worldLandmarks3d.size >= 21
      val bio = if (hasWorld) worldLandmarks3d else landmarks3d
      val bWrist = bio[0]
      val bThumbCmc = bio[1]
      val bThumbMcp = bio[2]
      val bThumbIp = bio[3]
      val bThumbTip = bio[4]
      val bIndexMcp = bio[5]
      val bIndexPip = bio[6]
      val bIndexTip = bio[8]
      val bMiddleMcp = bio[9]
      val bMiddlePip = bio[10]
      val bMiddleTip = bio[12]
      val bRingMcp = bio[13]
      val bRingPip = bio[14]
      val bRingTip = bio[16]
      val bPinkyMcp = bio[17]
      val bPinkyPip = bio[18]
      val bPinkyTip = bio[20]
      val bioPalmSpan = dist3D(bWrist, bMiddleMcp).coerceAtLeast(0.02f)

      fun isFingerExtended(mcp: Landmark3D, pip: Landmark3D, tip: Landmark3D, tipMinSpanRatio: Float): Boolean {
        val straightness = phalanxStraightnessCos3D(mcp, pip, tip)
        val radialReach = dist3D(bWrist, tip) > dist3D(bWrist, pip) * 1.10f
        val spanReach = dist3D(mcp, tip) > bioPalmSpan * tipMinSpanRatio
        return (straightness > 0.56f && radialReach) && spanReach
      }

      val indexExtended = isFingerExtended(bIndexMcp, bIndexPip, bIndexTip, 0.50f)
      val middleExtended = isFingerExtended(bMiddleMcp, bMiddlePip, bMiddleTip, 0.50f)
      val ringExtended = isFingerExtended(bRingMcp, bRingPip, bRingTip, 0.46f)
      val pinkyExtended = isFingerExtended(bPinkyMcp, bPinkyPip, bPinkyTip, 0.42f)

      val thumbStraight = phalanxStraightnessCos3D(bThumbCmc, bThumbMcp, bThumbTip) > 0.52f
      val thumbExtended =
        thumbStraight &&
          dist3D(bThumbTip, bPinkyMcp) > dist3D(bThumbIp, bPinkyMcp) * 1.06f &&
          dist3D(bThumbTip, bIndexMcp) > bioPalmSpan * 0.48f

      val fingerCount =
        (if (thumbExtended) 1 else 0) +
          (if (indexExtended) 1 else 0) +
          (if (middleExtended) 1 else 0) +
          (if (ringExtended) 1 else 0) +
          (if (pinkyExtended) 1 else 0)

      val pinchDist = dist3D(bThumbTip, bIndexTip)
      val pinchRatio = (pinchDist / bioPalmSpan).coerceIn(0f, 2.2f)
      val pinchDistanceCm = if (hasWorld) pinchDist * 100f else null
      val isMetricPinched =
        if (pinchDistanceCm != null) {
          pinchDistanceCm < METRIC_PINCH_THRESHOLD_CM && pinchRatio < 0.46f
        } else {
          pinchRatio < 0.34f
        }

      // Wrist orientation in camera plane: angle of WRIST(0) -> MIDDLE_MCP(9) around vertical (-PI/2)
      val wristAngleRad = atan2(middleMcp.x - wrist.x, -(middleMcp.y - wrist.y))
      val wristAngleDeg = Math.toDegrees(wristAngleRad.toDouble()).toFloat()

      val (staticPose, label) =
        when {
          isMetricPinched -> null to "Pellizco"
          fingerCount >= 4 -> GestureType.PALM_HOLD to "Palma abierta"
          else -> null to "Mano visible"
        }

      return HandPoseAnalysis(
        points21 = pts,
        landmarks3d = landmarks3d,
        worldLandmarks3d = bio,
        bounds =
          NormalizedRect(
            left = minX.coerceIn(0f, 1f),
            top = minY.coerceIn(0f, 1f),
            right = maxX.coerceIn(0f, 1f),
            bottom = maxY.coerceIn(0f, 1f),
          ),
        primaryIndexTip = NormalizedPoint(indexTip.x, indexTip.y),
        pinchRatio = pinchRatio,
        pinchDistanceCm = pinchDistanceCm,
        isPinched = isMetricPinched,
        fingerCount = fingerCount,
        staticPose = staticPose,
        staticPoseLabel = label,
        wristAngleRad = wristAngleRad,
        wristAngleDeg = wristAngleDeg,
        avgZ = avgZ,
        palmSpan = palmSpan,
        primaryHandSide = primaryHandSide,
      )
    }
  }
}

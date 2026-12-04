package com.example

import com.example.model.GestureType
import com.example.model.NormalizedPoint
import com.example.model.NormalizedRect
import com.example.vision.GestureKinematicsFsm
import com.example.vision.HandSkeletonSmoother
import com.example.vision.KalmanFilter2D
import com.example.vision.KalmanRoiTracker
import com.example.vision.Landmark3D
import com.example.vision.MediaPipeHandEngine
import com.example.vision.OneEuroFilter
import com.example.vision.YuvHandSegmenter
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DetectorKinematicsTest {

  @Test
  fun `one euro filter smooths stationary jitter while tracking rapid motion`() {
    val filter = OneEuroFilter()
    val noisy = listOf(0.50f, 0.53f, 0.47f, 0.52f, 0.48f, 0.51f)
    var last = 0f
    noisy.forEachIndexed { idx, v -> last = filter.filter(v, idx * 40L) }
    assertTrue("Expected smoothed steady value near 0.50, got $last", abs(last - 0.50f) < 0.025f)

    val fast1 = filter.filter(0.72f, 280L)
    val fast2 = filter.filter(0.85f, 320L)
    assertTrue("Expected fast tracking above 0.72, got $fast2", fast2 > fast1 && fast2 > 0.75f)
  }

  @Test
  fun `one euro filter stays finite and monotonic when timestamps arrive out of order`() {
    val filter = OneEuroFilter()
    val first = filter.filter(0.50f, 1000L)
    val outOfOrder = filter.filter(0.60f, 950L)
    val next = filter.filter(0.62f, 1040L)
    assertFalse(outOfOrder.isNaN())
    assertFalse(next.isNaN())
    assertTrue(outOfOrder > first && next >= outOfOrder)
  }

  @Test
  fun `kinematics fsm triggers swipe right and swipe left and blocks immediate return rebound`() {
    val fsm = GestureKinematicsFsm()
    fsm.update(0.25f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.62f, holdDurationMs = 600, nowMs = 0L, allowVerticalSwipes = false)
    fsm.update(0.40f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.62f, holdDurationMs = 600, nowMs = 80L, allowVerticalSwipes = false)
    val trigger =
      fsm.update(0.58f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.62f, holdDurationMs = 600, nowMs = 160L, allowVerticalSwipes = false)

    assertEquals(GestureType.SWIPE_RIGHT, trigger.detectedGesture)
    assertEquals(GestureKinematicsFsm.State.REFRACTORY_RETURN, trigger.state)

    fsm.update(0.55f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.62f, holdDurationMs = 600, nowMs = 240L, allowVerticalSwipes = false)
    fsm.update(0.42f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.62f, holdDurationMs = 600, nowMs = 320L, allowVerticalSwipes = false)
    val rebound =
      fsm.update(0.26f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.62f, holdDurationMs = 600, nowMs = 400L, allowVerticalSwipes = false)

    assertNull("Return stroke should be suppressed during refractory", rebound.detectedGesture)

    // After refractory completes, moving left triggers SWIPE_LEFT on frame 3
    fsm.update(0.75f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.62f, holdDurationMs = 600, nowMs = 1000L, allowVerticalSwipes = false)
    fsm.update(0.62f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.62f, holdDurationMs = 600, nowMs = 1080L, allowVerticalSwipes = false)
    val leftTrigger =
      fsm.update(0.36f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.62f, holdDurationMs = 600, nowMs = 1160L, allowVerticalSwipes = false)
    assertEquals(GestureType.SWIPE_LEFT, leftTrigger.detectedGesture)
  }

  @Test
  fun `kinematics fsm suppresses vertical swipes when allowVerticalSwipes is false while preserving horizontal swipes and palm hold`() {
    val fsm = GestureKinematicsFsm()
    // Fast upward hand lift (would be SWIPE_UP if vertical swipes were enabled)
    fsm.update(0.50f, 0.80f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.65f, holdDurationMs = 500, nowMs = 0L, allowVerticalSwipes = false)
    fsm.update(0.50f, 0.58f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.65f, holdDurationMs = 500, nowMs = 70L, allowVerticalSwipes = false)
    val verticalOut =
      fsm.update(0.50f, 0.32f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.65f, holdDurationMs = 500, nowMs = 140L, allowVerticalSwipes = false)
    assertNull("Upward hand lift must NOT trigger SWIPE_UP when allowVerticalSwipes=false", verticalOut.detectedGesture)

    // Hold steady after lift triggers PALM_HOLD cleanly
    fsm.update(0.50f, 0.32f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.65f, holdDurationMs = 500, nowMs = 450L, allowVerticalSwipes = false)
    val holdOut =
      fsm.update(0.505f, 0.322f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.65f, holdDurationMs = 500, nowMs = 700L, allowVerticalSwipes = false)
    assertEquals(GestureType.PALM_HOLD, holdOut.detectedGesture)
  }

  @Test
  fun `kinematics fsm triggers palm hold after configured hold duration and clearHoldOnly resets anchor`() {
    val fsm = GestureKinematicsFsm()
    val first =
      fsm.update(0.50f, 0.42f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 500, nowMs = 1000L, allowVerticalSwipes = false)
    assertNull(first.detectedGesture)

    val mid =
      fsm.update(0.51f, 0.42f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 500, nowMs = 1300L, allowVerticalSwipes = false)
    assertNull(mid.detectedGesture)
    assertTrue(mid.holdProgress in 0.4f..0.8f)

    // Calling clearHoldOnly() drops progress without losing tracking state
    fsm.clearHoldOnly()
    val resetCheck =
      fsm.update(0.51f, 0.42f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 500, nowMs = 1350L, allowVerticalSwipes = false)
    assertEquals(0f, resetCheck.holdProgress, 0.001f)

    val fired =
      fsm.update(0.505f, 0.425f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 500, nowMs = 1900L, allowVerticalSwipes = false)
    assertEquals(GestureType.PALM_HOLD, fired.detectedGesture)
  }

  @Test
  fun `kinematics fsm suppresses swipes when allowSwipes is false while keeping palm hold active`() {
    val fsm = GestureKinematicsFsm()
    fsm.update(0.25f, 0.50f, shoulderY = 0.70f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 500, nowMs = 0L, allowSwipes = false)
    fsm.update(0.45f, 0.50f, shoulderY = 0.70f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 500, nowMs = 70L, allowSwipes = false)
    val suppressedSwipe =
      fsm.update(0.68f, 0.50f, shoulderY = 0.70f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 500, nowMs = 140L, allowSwipes = false)
    assertNull("Swipes must be suppressed when allowSwipes is false", suppressedSwipe.detectedGesture)

    val holdStart =
      fsm.update(0.68f, 0.50f, shoulderY = 0.70f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 500, nowMs = 300L, allowSwipes = false)
    assertNull(holdStart.detectedGesture)
    val holdFire =
      fsm.update(0.682f, 0.502f, shoulderY = 0.70f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 500, nowMs = 850L, allowSwipes = false)
    assertEquals(GestureType.PALM_HOLD, holdFire.detectedGesture)
  }

  @Test
  fun `kinematics fsm supports 2-frame swipes at 10 fps eco cadence while rejecting sub-65ms bursts`() {
    val fsm = GestureKinematicsFsm()
    fsm.update(0.20f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 600, nowMs = 100L)
    val tooFastBurst =
      fsm.update(0.58f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 600, nowMs = 140L)
    assertNull("Sub-65ms 2-frame jump must not trigger swipe", tooFastBurst.detectedGesture)

    val ecoFsm = GestureKinematicsFsm()
    ecoFsm.update(0.20f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 600, nowMs = 0L)
    val ecoTrigger =
      ecoFsm.update(0.58f, 0.50f, shoulderY = 0.86f, bodyScale = 0.35f, sensitivity = 0.6f, holdDurationMs = 600, nowMs = 100L)
    assertEquals(GestureType.SWIPE_RIGHT, ecoTrigger.detectedGesture)
  }

  @Test
  fun `yuv hand segmenter isolates foreground while ignoring uniform ambient flicker`() {
    val cols = 32
    val rows = 24
    val n = cols * rows
    val seg = YuvHandSegmenter(cols, rows)

    val bgY = FloatArray(n) { i -> if ((i / cols + i % cols) % 2 == 0) 0.42f else 0.54f }
    val bgU = FloatArray(n) { 0.56f }
    val bgV = FloatArray(n) { 0.44f }
    seg.analyzeGrids(bgY, bgU, bgV, sensitivity = 0.6f, enableSkinMask = true, hardwareProximityNear = false, nowMs = 0L)

    val flickerY = FloatArray(n) { i -> (bgY[i] + 0.12f).coerceAtMost(1f) }
    val flickerRes =
      seg.analyzeGrids(flickerY, bgU, bgV, sensitivity = 0.6f, enableSkinMask = true, hardwareProximityNear = false, nowMs = 60L)
    assertNull("Ambient light flicker must not fabricate hand centroid", flickerRes.foregroundCentroid)

    val handY = bgY.copyOf()
    val handU = bgU.copyOf()
    val handV = bgV.copyOf()
    for (gy in 8..15) {
      for (gx in 18..24) {
        val idx = gy * cols + gx
        handY[idx] = 0.64f
        handU[idx] = 0.41f
        handV[idx] = 0.61f
      }
    }
    val handRes =
      seg.analyzeGrids(handY, handU, handV, sensitivity = 0.65f, enableSkinMask = true, hardwareProximityNear = false, nowMs = 120L)
    assertNotNull(handRes.foregroundCentroid)
    assertTrue((handRes.foregroundCentroid?.x ?: 0f) > 0.55f)
    assertNotNull(handRes.foregroundBounds)
  }

  @Test
  fun `yuv segmenter adapts out of dark room cover and supports concurrent calls`() {
    val cols = 32
    val rows = 24
    val n = cols * rows
    val seg = YuvHandSegmenter(cols, rows)

    val litY = FloatArray(n) { i -> if ((i / cols + i % cols) % 2 == 0) 0.50f else 0.70f }
    val neutral = FloatArray(n) { 0.50f }
    seg.analyzeGrids(litY, neutral, neutral, sensitivity = 0.6f, enableSkinMask = false, hardwareProximityNear = false, nowMs = 0L)

    val darkY = FloatArray(n) { 0.08f }
    val coveredRes =
      seg.analyzeGrids(darkY, neutral, neutral, sensitivity = 0.6f, enableSkinMask = false, hardwareProximityNear = false, nowMs = 200L)
    assertTrue(coveredRes.isCovered)

    var lastRes = coveredRes
    for (step in 1..40) {
      lastRes =
        seg.analyzeGrids(darkY, neutral, neutral, sensitivity = 0.6f, enableSkinMask = false, hardwareProximityNear = false, nowMs = 200L + step * 150L)
    }
    assertFalse(lastRes.isCovered)

    val errors = CopyOnWriteArrayList<Throwable>()
    val yGrid = FloatArray(n) { i -> 0.45f + (i % 5) * 0.03f }
    val workers =
      (0 until 4).map { tid ->
        Thread {
          try {
            for (step in 1..60) {
              when ((step + tid) % 15) {
                0 -> seg.reset()
                5, 10 -> seg.clearMotionTrail()
                else -> {
                  val res = seg.analyzeGrids(yGrid, neutral, neutral, sensitivity = 0.62f, enableSkinMask = false, hardwareProximityNear = false, nowMs = step * 33L)
                  assertFalse(res.meanLuma.isNaN())
                }
              }
            }
          } catch (t: Throwable) {
            errors.add(t)
          }
        }.apply { start() }
      }
    workers.forEach { it.join() }
    assertTrue("Expected no concurrency errors, found: $errors", errors.isEmpty())
  }

  @Test
  fun `kalman filter 2d predicts trajectory and roi tracker un-crops and clears cleanly`() {
    val kf = KalmanFilter2D()
    kf.update(0.20f, 0.50f)
    kf.predict(0.05f)
    kf.update(0.28f, 0.50f)
    kf.predict(0.05f)
    kf.update(0.36f, 0.50f)

    val predicted = kf.predict(0.05f)
    assertTrue("Predicted X should lead forward past 0.36, got ${predicted.x}", predicted.x > 0.38f)

    val tracker = KalmanRoiTracker()
    tracker.observeHandBounds(NormalizedRect(0.25f, 0.30f, 0.45f, 0.55f), nowMs = 100L, isHighConfidence = true)
    val firstPeek = tracker.predictNextRoi(nowMs = 160L)
    val secondPeek = tracker.predictNextRoi(nowMs = 160L)
    assertNotNull(firstPeek)
    assertEquals(firstPeek!!.left, secondPeek!!.left, 0.0001f)
    assertEquals(firstPeek.right, secondPeek.right, 0.0001f)

    val uncropped = tracker.mapRoiPointToFrame(0.5f, 0.5f, firstPeek)
    assertTrue(abs(uncropped.x - firstPeek.centerX) < 0.02f)
    assertTrue(abs(uncropped.y - firstPeek.centerY) < 0.02f)

    val mappedRect =
      tracker.mapRoiRectToFrame(
        NormalizedRect(0.25f, 0.50f, 0.75f, 1.0f),
        NormalizedRect(0.20f, 0.30f, 0.60f, 0.70f),
      )
    assertEquals(0.30f, mappedRect.left, 0.001f)
    assertEquals(0.50f, mappedRect.top, 0.001f)
    assertEquals(0.50f, mappedRect.right, 0.001f)
    assertEquals(0.70f, mappedRect.bottom, 0.001f)

    repeat(7) { tracker.onHandMissed() }
    assertNull("Kalman ROI must clear after exceeding MAX_MISSED_FRAMES", tracker.predictNextRoi(300L))
  }

  @Test
  fun `mediapipe 21 landmark classifier distinguishes open palm hold from pinch and folded fist`() {
    fun openPalmLandmarks(): MutableList<Landmark3D> =
      MutableList(21) { i ->
        when (i) {
          0 -> Landmark3D(0.50f, 0.80f, 0f)
          1 -> Landmark3D(0.45f, 0.74f, 0f)
          2 -> Landmark3D(0.40f, 0.68f, 0f)
          3 -> Landmark3D(0.34f, 0.62f, 0f)
          4 -> Landmark3D(0.28f, 0.56f, 0f)   // Thumb extended
          5 -> Landmark3D(0.44f, 0.60f, 0f)
          6 -> Landmark3D(0.44f, 0.50f, 0f)
          7 -> Landmark3D(0.44f, 0.42f, 0f)
          8 -> Landmark3D(0.44f, 0.34f, 0f)   // Index extended
          9 -> Landmark3D(0.50f, 0.59f, 0f)
          10 -> Landmark3D(0.50f, 0.48f, 0f)
          11 -> Landmark3D(0.50f, 0.39f, 0f)
          12 -> Landmark3D(0.50f, 0.31f, 0f)  // Middle extended
          13 -> Landmark3D(0.56f, 0.60f, 0f)
          14 -> Landmark3D(0.56f, 0.50f, 0f)
          15 -> Landmark3D(0.56f, 0.42f, 0f)
          16 -> Landmark3D(0.56f, 0.34f, 0f)  // Ring extended
          17 -> Landmark3D(0.61f, 0.62f, 0f)
          18 -> Landmark3D(0.61f, 0.53f, 0f)
          19 -> Landmark3D(0.61f, 0.46f, 0f)
          20 -> Landmark3D(0.61f, 0.39f, 0f)  // Pinky extended
          else -> Landmark3D(0.5f, 0.5f, 0f)
        }
      }

    // Open palm -> PALM_HOLD with >= 4 fingers and not pinched
    val openPalm = MediaPipeHandEngine.classify21Landmarks(openPalmLandmarks())
    assertEquals(GestureType.PALM_HOLD, openPalm.staticPose)
    assertEquals("Palma abierta", openPalm.staticPoseLabel)
    assertTrue(openPalm.fingerCount >= 4)
    assertFalse(openPalm.isPinched)

    // Pinched hand (thumb tip meets index tip, even with other fingers up) -> isPinched, not PALM_HOLD
    val pinchedPts =
      openPalmLandmarks().apply {
        this[3] = Landmark3D(0.42f, 0.62f, 0f)
        this[4] = Landmark3D(0.44f, 0.58f, 0f)
        this[7] = Landmark3D(0.44f, 0.58f, 0f)
        this[8] = Landmark3D(0.445f, 0.585f, 0f)
      }
    val pinched = MediaPipeHandEngine.classify21Landmarks(pinchedPts)
    assertTrue(pinched.isPinched)
    assertNull("Pinch pose must not classify as PALM_HOLD", pinched.staticPose)
    assertEquals("Pellizco", pinched.staticPoseLabel)

    // Folded fist -> staticPose is null ("Mano visible"), never triggers obsolete FIST_GRAB/THUMBS_UP
    val fistPts =
      MutableList(21) { i ->
        when (i) {
          0 -> Landmark3D(0.50f, 0.80f, 0f)
          1 -> Landmark3D(0.45f, 0.74f, 0f)
          2 -> Landmark3D(0.41f, 0.68f, 0f)
          3 -> Landmark3D(0.49f, 0.64f, 0f)
          4 -> Landmark3D(0.54f, 0.63f, 0f)
          5 -> Landmark3D(0.44f, 0.60f, 0f)
          6 -> Landmark3D(0.44f, 0.55f, 0f)
          8 -> Landmark3D(0.44f, 0.67f, 0f)
          9 -> Landmark3D(0.50f, 0.59f, 0f)
          10 -> Landmark3D(0.50f, 0.54f, 0f)
          12 -> Landmark3D(0.50f, 0.66f, 0f)
          13 -> Landmark3D(0.56f, 0.60f, 0f)
          14 -> Landmark3D(0.56f, 0.55f, 0f)
          16 -> Landmark3D(0.56f, 0.67f, 0f)
          17 -> Landmark3D(0.61f, 0.62f, 0f)
          18 -> Landmark3D(0.61f, 0.58f, 0f)
          20 -> Landmark3D(0.61f, 0.68f, 0f)
          else -> Landmark3D(0.5f, 0.62f, 0f)
        }
      }
    val fist = MediaPipeHandEngine.classify21Landmarks(fistPts)
    assertNull(fist.staticPose)
    assertEquals("Mano visible", fist.staticPoseLabel)
    assertEquals(0, fist.fingerCount)
  }

  @Test
  fun `metric 3d world pinch and handedness mirror mapping work accurately`() {
    val normPts = List(21) { Landmark3D(0.5f, 0.5f, 0f) }
    val worldPts =
      MutableList(21) { i ->
        when (i) {
          0 -> Landmark3D(0f, 0.08f, 0f)
          4 -> Landmark3D(0.01f, 0.0f, 0f)
          8 -> Landmark3D(0.022f, 0.008f, 0.01f)
          9 -> Landmark3D(0f, 0f, 0f)
          12 -> Landmark3D(0f, -0.06f, 0f)
          else -> Landmark3D(0f, 0.02f, 0f)
        }
      }
    val pinchedAnalysis =
      MediaPipeHandEngine.classify21Landmarks(
        landmarks3d = normPts,
        worldLandmarks3d = worldPts,
        primaryHandSide = MediaPipeHandEngine.mapHandednessLabel("Right", mirrorHorizontal = true),
      )
    assertTrue("Expected metric 3D pinch", pinchedAnalysis.isPinched)
    assertNotNull(pinchedAnalysis.pinchDistanceCm)
    assertTrue((pinchedAnalysis.pinchDistanceCm ?: 99f) < 3.2f)
    assertEquals("Der.", pinchedAnalysis.primaryHandSide)
    assertEquals("Izq.", MediaPipeHandEngine.mapHandednessLabel("Right", mirrorHorizontal = false))

    val cosStraight =
      MediaPipeHandEngine.phalanxStraightnessCos3D(
        Landmark3D(0f, 0f, 0f),
        Landmark3D(0f, -0.04f, -0.02f),
        Landmark3D(0f, -0.08f, -0.04f),
      )
    assertTrue("Straight 3D phalanx cos must be near +1.0, got $cosStraight", cosStraight > 0.99f)
  }

  @Test
  fun `21-joint skeleton smoother dampens stationary tremor across all joints`() {
    val smoother = HandSkeletonSmoother()
    val base = List(21) { i -> NormalizedPoint(0.3f + i * 0.02f, 0.5f) }
    smoother.smooth(base, nowMs = 0L)
    val jittery = List(21) { i -> NormalizedPoint(0.3f + i * 0.02f + 0.04f, 0.54f) }
    val out = smoother.smooth(jittery, nowMs = 33L)
    assertEquals(21, out.size)
    assertTrue("Expected smoothed X < raw spike ${jittery[8].x}, got ${out[8].x}", out[8].x < jittery[8].x - 0.01f)
  }
}

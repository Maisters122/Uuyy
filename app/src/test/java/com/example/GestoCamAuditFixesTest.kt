package com.example

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.example.data.GesturePreferencesRepository
import com.example.model.CalibrationSettings
import com.example.model.DeviceAction
import com.example.model.GestureType
import com.example.model.NormalizedPoint
import com.example.model.NormalizedRect
import com.example.service.DetectorCoordinator
import com.example.vision.HandPoseAnalysis
import com.example.vision.HybridGestureAnalyzer
import com.example.vision.Landmark3D
import com.example.vision.LowLightController
import com.example.vision.MediaPipeFrameOutput
import com.example.vision.RawGestureDetection
import com.example.vision.SensorFusionMonitor
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class GestoCamAuditFixesTest {

  private fun mpFrame(
    tip: NormalizedPoint,
    pinchRatio: Float = 0.85f,
    isPinched: Boolean = pinchRatio < 0.34f,
    fingerCount: Int = 5,
    staticPose: GestureType? = GestureType.PALM_HOLD,
    staticPoseLabel: String? = "Palma abierta",
    airPushDetected: Boolean = false,
  ): MediaPipeFrameOutput =
    MediaPipeFrameOutput(
      analysis =
        HandPoseAnalysis(
          points21 = List(21) { tip },
          landmarks3d = List(21) { Landmark3D(tip.x, tip.y, 0f) },
          worldLandmarks3d = List(21) { Landmark3D(tip.x, tip.y, 0f) },
          bounds = NormalizedRect(0.25f, 0.25f, 0.75f, 0.75f),
          primaryIndexTip = tip,
          pinchRatio = pinchRatio,
          isPinched = isPinched,
          fingerCount = fingerCount,
          staticPose = staticPose,
          staticPoseLabel = staticPoseLabel,
          wristAngleRad = 0f,
          wristAngleDeg = 0f,
          avgZ = 0f,
          palmSpan = 0.2f,
        ),
      secondaryHandPoints = emptyList(),
      handsDetectedCount = 1,
      primaryHandSide = "Der.",
      stableStaticGesture = null,
      airPushDetected = airPushDetected,
      bimanualGesture = null,
    )

  private fun createAnalyzer(
    context: Context,
    settingsProvider: () -> CalibrationSettings = { CalibrationSettings.minimalistDefaults() },
    actionForGestureProvider: (GestureType) -> DeviceAction = {
      GesturePreferencesRepository.defaultActionFor(it)
    },
    onGestureDetected: (RawGestureDetection) -> Unit = {},
  ): HybridGestureAnalyzer =
    HybridGestureAnalyzer(
      context = context,
      sensorFusion = SensorFusionMonitor(context),
      lowLightController = LowLightController(),
      settingsProvider = settingsProvider,
      actionForGestureProvider = actionForGestureProvider,
      onTelemetry = {},
      onGestureDetected = onGestureDetected,
      onLuminanceSampled = {},
    )

  @Test
  fun `detector coordinator shutdown preserves auto start flag while explicit user stop persists`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    try {
      DetectorCoordinator.setUserStoppedDetector(false)
      DetectorCoordinator.shutdown(context)
      assertFalse(
        "Closing MainActivity without explicit user stop must NOT disable auto-start on reopen",
        DetectorCoordinator.userStoppedDetector.value,
      )

      DetectorCoordinator.setUserStoppedDetector(true)
      assertTrue(DetectorCoordinator.userStoppedDetector.value)
    } finally {
      DetectorCoordinator.setSuppressForegroundRebind(false)
      DetectorCoordinator.setUserStoppedDetector(true)
      DetectorCoordinator.shutdown(context)
    }
  }

  @Test
  fun `transient miss under 160ms preserves 21-point skeleton and hold progress while prolonged miss clears`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val settings = CalibrationSettings.minimalistDefaults().copy(holdDurationMs = 500)
    val analyzer = createAnalyzer(context = context, settingsProvider = { settings })

    try {
      analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(0.50f, 0.45f)), settings, nowMs = 1000L)
      analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(0.502f, 0.451f)), settings, nowMs = 1280L)
      val beforeMiss = analyzer.telemetrySnapshotForTest()
      assertEquals(21, beforeMiss.handPoints.size)
      assertTrue("Hold progress should build above 0.4 before miss", beforeMiss.holdProgress > 0.4f)

      // Brief 50ms miss (< 160ms grace window) preserves skeleton & hold progress
      analyzer.handleMediaPipeMissForTest(nowMs = 1330L)
      val duringBriefMiss = analyzer.telemetrySnapshotForTest()
      assertEquals(21, duringBriefMiss.handPoints.size)
      assertEquals(beforeMiss.holdProgress, duringBriefMiss.holdProgress, 0.001f)
      assertNull(duringBriefMiss.activeStaticHandPose)

      // Prolonged 220ms miss (>= 160ms grace window) clears skeleton and hold progress
      analyzer.handleMediaPipeMissForTest(nowMs = 1550L)
      val afterProlongedMiss = analyzer.telemetrySnapshotForTest()
      assertTrue("Prolonged miss >= 160ms must clear handPoints", afterProlongedMiss.handPoints.isEmpty())
      assertEquals(0f, afterProlongedMiss.holdProgress, 0.001f)
      assertNull(afterProlongedMiss.fingerCount)
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `pinch tap fires on quick release and rejects long holds or unmapped noise`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val detected = mutableListOf<GestureType>()
    val settings = CalibrationSettings.minimalistDefaults().copy(cooldownMs = 150)
    val analyzer =
      createAnalyzer(
        context = context,
        settingsProvider = { settings },
        onGestureDetected = { detected.add(it.gesture) },
      )

    try {
      // Arm open pinch (index+thumb pose without 4-finger open palm hold)
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), pinchRatio = 0.85f, isPinched = false, fingerCount = 2, staticPose = null),
        settings,
        nowMs = 1000L,
      )
      // Close pinch -> must wait for release
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), pinchRatio = 0.20f, isPinched = true, fingerCount = 2, staticPose = null),
        settings,
        nowMs = 1060L,
      )
      assertTrue(detected.isEmpty())

      // Quick open release (120ms dwell in 45..600ms) -> fires PINCH_TAP
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), pinchRatio = 0.85f, isPinched = false, fingerCount = 2, staticPose = null),
        settings,
        nowMs = 1180L,
      )
      assertEquals(listOf(GestureType.PINCH_TAP), detected)

      // Sub-45ms flicker must be rejected
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), pinchRatio = 0.85f, isPinched = false, fingerCount = 2, staticPose = null),
        settings,
        nowMs = 2000L,
      )
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), pinchRatio = 0.20f, isPinched = true, fingerCount = 2, staticPose = null),
        settings,
        nowMs = 2020L,
      )
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), pinchRatio = 0.85f, isPinched = false, fingerCount = 2, staticPose = null),
        settings,
        nowMs = 2045L,
      )
      assertEquals(1, detected.size)

      // Long pinch > 600ms must be disqualified even when later opened
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), pinchRatio = 0.85f, isPinched = false, fingerCount = 2, staticPose = null),
        settings,
        nowMs = 3000L,
      )
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), pinchRatio = 0.20f, isPinched = true, fingerCount = 2, staticPose = null),
        settings,
        nowMs = 3050L,
      )
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), pinchRatio = 0.20f, isPinched = true, fingerCount = 2, staticPose = null),
        settings,
        nowMs = 3700L,
      )
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), pinchRatio = 0.85f, isPinched = false, fingerCount = 2, staticPose = null),
        settings,
        nowMs = 3750L,
      )
      assertEquals(1, detected.size)
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `minimalist analyzer ignores vertical hand lifts and fires all 5 exact gestures cleanly`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val detected = mutableListOf<GestureType>()
    val settings = CalibrationSettings.minimalistDefaults().copy(cooldownMs = 200, holdDurationMs = 450)
    val analyzer =
      createAnalyzer(
        context = context,
        settingsProvider = { settings },
        onGestureDetected = { detected.add(it.gesture) },
      )

    try {
      // 1. Raising hand vertically from lap/chest toward face -> zero phantom vertical swipes
      analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(0.50f, 0.82f)), settings, nowMs = 1000L)
      analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(0.50f, 0.58f)), settings, nowMs = 1070L)
      analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(0.50f, 0.30f)), settings, nowMs = 1140L)
      assertTrue("Vertical hand lift must not trigger SWIPE_UP/DOWN, got=$detected", detected.isEmpty())

      // 2. Move right -> SWIPE_RIGHT
      analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(0.25f, 0.45f)), settings, nowMs = 2000L)
      analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(0.45f, 0.45f)), settings, nowMs = 2080L)
      analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(0.66f, 0.45f)), settings, nowMs = 2160L)
      assertEquals(listOf(GestureType.SWIPE_RIGHT), detected)

      // 3. Move left after refractory -> SWIPE_LEFT
      analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(0.75f, 0.45f)), settings, nowMs = 3000L)
      analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(0.54f, 0.45f)), settings, nowMs = 3080L)
      analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(0.32f, 0.45f)), settings, nowMs = 3160L)
      assertEquals(listOf(GestureType.SWIPE_RIGHT, GestureType.SWIPE_LEFT), detected)

      // 4. Air push -> AIR_PUSH
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), airPushDetected = true),
        settings,
        nowMs = 4000L,
      )
      assertEquals(
        listOf(GestureType.SWIPE_RIGHT, GestureType.SWIPE_LEFT, GestureType.AIR_PUSH),
        detected,
      )

      // 5. Open palm hold (4+ fingers, unpinched) -> PALM_HOLD; pinched/closed hand blocked from PALM_HOLD
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), fingerCount = 2, staticPose = null),
        settings,
        nowMs = 4500L,
      )
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), fingerCount = 2, staticPose = null),
        settings,
        nowMs = 5100L,
      )
      assertEquals(3, detected.size)

      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.50f, 0.45f), fingerCount = 5, staticPose = GestureType.PALM_HOLD),
        settings,
        nowMs = 5500L,
      )
      analyzer.handleMediaPipeOutputForTest(
        mpFrame(NormalizedPoint(0.502f, 0.451f), fingerCount = 5, staticPose = GestureType.PALM_HOLD),
        settings,
        nowMs = 6050L,
      )
      assertEquals(
        listOf(
          GestureType.SWIPE_RIGHT,
          GestureType.SWIPE_LEFT,
          GestureType.AIR_PUSH,
          GestureType.PALM_HOLD,
        ),
        detected,
      )
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `preferences repository locks mappings to the 5 minimalist gestures and mediapipe defaults`() =
    runBlocking {
      val context = ApplicationProvider.getApplicationContext<Context>()
      val repo = GesturePreferencesRepository(context)
      repo.resetDefaults()

      val cal = repo.calibrationFlow.first()
      assertTrue(cal.enableMediaPipeEngine)
      assertFalse(cal.enablePoseEngine)
      assertFalse(cal.enableFaceEngine)
      assertFalse(cal.enableOpticalEngine)
      assertFalse(cal.enableYuvSegmentation)
      assertFalse(cal.enableTemporalClassifier)
      assertFalse(cal.enableBimanualGestures)

      val mappings = repo.mappingsFlow.first()
      assertEquals(5, mappings.size)
      val byGesture = mappings.associateBy { it.gesture }
      assertEquals(DeviceAction.TOUCH_SWIPE_LEFT, byGesture[GestureType.SWIPE_RIGHT]?.action)
      assertEquals(DeviceAction.GLOBAL_BACK, byGesture[GestureType.SWIPE_LEFT]?.action)
      assertEquals(DeviceAction.GLOBAL_HOME, byGesture[GestureType.PINCH_TAP]?.action)
      assertEquals(DeviceAction.GLOBAL_RECENTS, byGesture[GestureType.AIR_PUSH]?.action)
      assertEquals(DeviceAction.MEDIA_PLAY_PAUSE, byGesture[GestureType.PALM_HOLD]?.action)
    }
}

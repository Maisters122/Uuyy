package com.example.service

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.res.Configuration
import android.graphics.Path
import android.graphics.Rect
import android.hardware.display.DisplayManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.text.TextUtils
import android.util.DisplayMetrics
import android.view.Display
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import androidx.annotation.VisibleForTesting
import com.example.model.DeviceAction
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

class GestureControlAccessibilityService : AccessibilityService() {

  companion object {
    private val _isConnected = MutableStateFlow(false)
    val isConnected: StateFlow<Boolean> = _isConnected.asStateFlow()

    @Volatile
    var instance: GestureControlAccessibilityService? = null
      private set

    fun isServiceEnabledInSettings(context: Context): Boolean {
      val expectedComponent =
        ComponentName(context, GestureControlAccessibilityService::class.java).flattenToString()
      val enabledServices =
        Settings.Secure.getString(
          context.contentResolver,
          Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES,
        ) ?: return false
      val splitter = TextUtils.SimpleStringSplitter(':')
      splitter.setString(enabledServices)
      while (splitter.hasNext()) {
        val service = splitter.next()
        if (service.equals(expectedComponent, ignoreCase = true)) {
          return true
        }
      }
      return false
    }
  }

  private val mainHandler = Handler(Looper.getMainLooper())
  @Volatile private var windowManager: WindowManager? = null
  @Volatile private var displayManager: DisplayManager? = null
  @Volatile private var cachedScreenBoundsPx: Rect? = null

  private val displayListener =
    object : DisplayManager.DisplayListener {
      override fun onDisplayAdded(displayId: Int) = Unit

      override fun onDisplayRemoved(displayId: Int) = Unit

      override fun onDisplayChanged(displayId: Int) {
        if (displayId == Display.DEFAULT_DISPLAY) {
          cachedScreenBoundsPx = null
        }
      }
    }
  private var isDisplayListenerRegistered = false

  override fun onServiceConnected() {
    super.onServiceConnected()
    windowManager = getSystemService(WindowManager::class.java)
    displayManager = getSystemService(DisplayManager::class.java)
    if (!isDisplayListenerRegistered) {
      displayManager?.registerDisplayListener(displayListener, mainHandler)
      isDisplayListenerRegistered = true
    }
    cachedScreenBoundsPx = getScreenBoundsPx()
    instance = this
    _isConnected.value = true
  }

  override fun onConfigurationChanged(newConfig: Configuration) {
    super.onConfigurationChanged(newConfig)
    cachedScreenBoundsPx = null
    cachedScreenBoundsPx = getScreenBoundsPx()
  }

  override fun onAccessibilityEvent(event: AccessibilityEvent?) = Unit

  override fun onInterrupt() = Unit

  override fun onUnbind(intent: Intent?): Boolean {
    cleanupOnTeardown()
    return super.onUnbind(intent)
  }

  override fun onDestroy() {
    cleanupOnTeardown()
    super.onDestroy()
  }

  private fun cleanupOnTeardown() {
    instance = null
    _isConnected.value = false
    if (isDisplayListenerRegistered) {
      runCatching { displayManager?.unregisterDisplayListener(displayListener) }
      isDisplayListenerRegistered = false
    }
    cachedScreenBoundsPx = null
    mainHandler.removeCallbacksAndMessages(null)
  }

  fun executeAction(action: DeviceAction): Boolean {
    return when (action) {
      DeviceAction.GLOBAL_BACK -> performGlobalAction(GLOBAL_ACTION_BACK)
      DeviceAction.GLOBAL_HOME -> performGlobalAction(GLOBAL_ACTION_HOME)
      DeviceAction.GLOBAL_RECENTS -> performGlobalAction(GLOBAL_ACTION_RECENTS)
      DeviceAction.GLOBAL_NOTIFICATIONS -> performGlobalAction(GLOBAL_ACTION_NOTIFICATIONS)
      DeviceAction.GLOBAL_QUICK_SETTINGS -> performGlobalAction(GLOBAL_ACTION_QUICK_SETTINGS)
      DeviceAction.TOUCH_SWIPE_LEFT -> dispatchSwipe(SwipeDirection.RIGHT_TO_LEFT)
      DeviceAction.TOUCH_SWIPE_RIGHT -> dispatchSwipe(SwipeDirection.LEFT_TO_RIGHT)
      DeviceAction.TOUCH_SCROLL_DOWN -> dispatchSwipe(SwipeDirection.UP_TO_SCROLL_DOWN)
      DeviceAction.TOUCH_SCROLL_UP -> dispatchSwipe(SwipeDirection.DOWN_TO_SCROLL_UP)
      else -> false
    }
  }

  @VisibleForTesting
  internal fun onServiceConnectedForTest() = onServiceConnected()

  private fun getScreenBoundsPx(): Rect {
    cachedScreenBoundsPx?.let { return it }
    val wm = windowManager ?: (getSystemService(WindowManager::class.java).also { windowManager = it })
    if (wm != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
      return wm.maximumWindowMetrics.bounds.also { cachedScreenBoundsPx = it }
    }
    val dmService = getSystemService(DisplayManager::class.java)
    val defaultDisplay = dmService?.getDisplay(Display.DEFAULT_DISPLAY)
    if (defaultDisplay != null) {
      val dm = DisplayMetrics()
      @Suppress("DEPRECATION")
      defaultDisplay.getRealMetrics(dm)
      if (dm.widthPixels > 0 && dm.heightPixels > 0) {
        return Rect(0, 0, dm.widthPixels, dm.heightPixels).also { cachedScreenBoundsPx = it }
      }
    }
    val resDm = resources.displayMetrics
    if (resDm.widthPixels > 0 && resDm.heightPixels > 0) {
      return Rect(0, 0, resDm.widthPixels, resDm.heightPixels)
    }
    val sysDm = android.content.res.Resources.getSystem().displayMetrics
    return Rect(0, 0, sysDm.widthPixels.coerceAtLeast(1080), sysDm.heightPixels.coerceAtLeast(1920))
  }

  private enum class SwipeDirection {
    UP_TO_SCROLL_DOWN,
    DOWN_TO_SCROLL_UP,
    RIGHT_TO_LEFT,
    LEFT_TO_RIGHT,
  }

  private fun dispatchSwipe(direction: SwipeDirection): Boolean {
    val bounds = getScreenBoundsPx()
    val width = bounds.width().toFloat().coerceAtLeast(320f)
    val height = bounds.height().toFloat().coerceAtLeast(480f)
    val cx = width * 0.5f
    val cy = height * 0.5f

    val path = Path()
    when (direction) {
      SwipeDirection.UP_TO_SCROLL_DOWN -> {
        path.moveTo(cx, height * 0.72f)
        path.lineTo(cx, height * 0.28f)
      }
      SwipeDirection.DOWN_TO_SCROLL_UP -> {
        path.moveTo(cx, height * 0.30f)
        path.lineTo(cx, height * 0.74f)
      }
      SwipeDirection.RIGHT_TO_LEFT -> {
        path.moveTo(width * 0.82f, cy)
        path.lineTo(width * 0.18f, cy)
      }
      SwipeDirection.LEFT_TO_RIGHT -> {
        path.moveTo(width * 0.18f, cy)
        path.lineTo(width * 0.82f, cy)
      }
    }

    val stroke = GestureDescription.StrokeDescription(path, 0L, 260L)
    val gesture = GestureDescription.Builder().addStroke(stroke).build()
    return dispatchGesture(gesture, null, mainHandler)
  }
}

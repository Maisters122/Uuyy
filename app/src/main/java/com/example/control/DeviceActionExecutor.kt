package com.example.control

import android.content.Context
import android.media.AudioManager
import android.os.Build
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.KeyEvent
import androidx.annotation.VisibleForTesting
import com.example.model.AppProfile
import com.example.model.DetectionSource
import com.example.model.DeviceAction
import com.example.model.GestureEvent
import com.example.model.GestureType
import com.example.service.GestureControlAccessibilityService
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.asSharedFlow

object DeviceActionExecutor {
  private val eventIdCounter = AtomicLong(1L)
  private const val MAX_HEADLESS_EVENT_BUFFER = 16
  private val bufferedEventsLock = Any()
  private val bufferedHeadlessEvents = ArrayDeque<GestureEvent>(MAX_HEADLESS_EVENT_BUFFER)

  private val _events = MutableSharedFlow<GestureEvent>(extraBufferCapacity = 32)
  val events: SharedFlow<GestureEvent> = _events.asSharedFlow()

  private fun emitEvent(event: GestureEvent) {
    if (_events.subscriptionCount.value == 0) {
      synchronized(bufferedEventsLock) {
        while (bufferedHeadlessEvents.size >= MAX_HEADLESS_EVENT_BUFFER) {
          bufferedHeadlessEvents.removeFirst()
        }
        bufferedHeadlessEvents.addLast(event)
      }
    }
    _events.tryEmit(event)
  }

  fun drainBufferedEvents(): List<GestureEvent> =
    synchronized(bufferedEventsLock) {
      if (bufferedHeadlessEvents.isEmpty()) {
        emptyList()
      } else {
        bufferedHeadlessEvents.toList().also { bufferedHeadlessEvents.clear() }
      }
    }

  @VisibleForTesting
  internal fun clearBufferedEventsForTest() {
    synchronized(bufferedEventsLock) {
      bufferedHeadlessEvents.clear()
    }
  }

  fun execute(
    context: Context,
    gesture: GestureType?,
    gestureLabel: String = gesture?.displayName ?: "Gesto",
    action: DeviceAction,
    source: DetectionSource,
    confidence: Float,
    hapticEnabled: Boolean,
  ): GestureEvent {
    if (hapticEnabled) {
      triggerHaptic(context)
    }

    val (executedGlobally, statusMsg) =
      when (action) {
        DeviceAction.NONE -> false to "Sin acción asignada"
        DeviceAction.MEDIA_PLAY_PAUSE -> {
          val ok = dispatchMediaKey(context, KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE)
          ok to if (ok) "Vídeo pausado o reanudado" else "No se pudo enviar evento multimedia"
        }
        DeviceAction.MEDIA_NEXT -> {
          val ok = dispatchMediaKey(context, KeyEvent.KEYCODE_MEDIA_NEXT)
          ok to if (ok) "Multimedia: Siguiente" else "No se pudo enviar evento multimedia"
        }
        DeviceAction.MEDIA_PREVIOUS -> {
          val ok = dispatchMediaKey(context, KeyEvent.KEYCODE_MEDIA_PREVIOUS)
          ok to if (ok) "Multimedia: Anterior" else "No se pudo enviar evento multimedia"
        }
        DeviceAction.VOLUME_UP -> {
          val ok = adjustVolume(context, AudioManager.ADJUST_RAISE)
          ok to if (ok) "Volumen +1" else "No se pudo ajustar el volumen"
        }
        DeviceAction.VOLUME_DOWN -> {
          val ok = adjustVolume(context, AudioManager.ADJUST_LOWER)
          ok to if (ok) "Volumen -1" else "No se pudo ajustar el volumen"
        }
        DeviceAction.VOLUME_MUTE -> {
          val ok = adjustVolume(context, AudioManager.ADJUST_TOGGLE_MUTE)
          ok to if (ok) "Audio silenciado / restaurado" else "No se pudo silenciar el volumen"
        }
        DeviceAction.TOGGLE_DETECTOR_PAUSE -> true to "Estado de pausa alternado"
        else -> {
          val service = GestureControlAccessibilityService.instance
          if (service != null) {
            val ok = service.executeAction(action)
            if (ok) {
              true to action.displayName
            } else {
              false to "Acción rechazada por el sistema"
            }
          } else {
            false to "Activa el permiso para controlar otras apps"
          }
        }
      }

    val event =
      GestureEvent(
        id = eventIdCounter.getAndIncrement(),
        gestureLabel = gestureLabel,
        gestureType = gesture,
        action = action,
        source = source,
        confidence = confidence,
        timestampMs = System.currentTimeMillis(),
        executedGlobally = executedGlobally,
        statusMessage = statusMsg,
        activeProfile = AppProfile.GENERAL,
      )
    emitEvent(event)
    return event
  }

  private fun dispatchMediaKey(context: Context, keyCode: Int): Boolean {
    val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return false
    val downTime = SystemClock.uptimeMillis()
    val downEvent = KeyEvent(downTime, downTime, KeyEvent.ACTION_DOWN, keyCode, 0)
    val upTime = SystemClock.uptimeMillis().coerceAtLeast(downTime)
    val upEvent = KeyEvent(downTime, upTime, KeyEvent.ACTION_UP, keyCode, 0)
    return runCatching {
        audioManager.dispatchMediaKeyEvent(downEvent)
        audioManager.dispatchMediaKeyEvent(upEvent)
        true
      }
      .getOrDefault(false)
  }

  private fun adjustVolume(context: Context, direction: Int): Boolean {
    val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return false
    return runCatching {
        audioManager.adjustStreamVolume(
          AudioManager.STREAM_MUSIC,
          direction,
          AudioManager.FLAG_SHOW_UI,
        )
        true
      }
      .getOrDefault(false)
  }

  private fun triggerHaptic(context: Context) {
    val vibrator: Vibrator? =
      if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        val manager = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
        manager?.defaultVibrator
      } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
      }
    if (vibrator?.hasVibrator() == true) {
      runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
          vibrator.vibrate(VibrationEffect.createOneShot(45L, VibrationEffect.DEFAULT_AMPLITUDE))
        } else {
          @Suppress("DEPRECATION")
          vibrator.vibrate(45L)
        }
      }
    }
  }
}

package com.example.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.example.model.AnalogControlMode
import com.example.model.AnalysisFpsMode
import com.example.model.AppProfile
import com.example.model.CalibrationSettings
import com.example.model.CustomGestureTemplate
import com.example.model.DeviceAction
import com.example.model.GestureMappingConfig
import com.example.model.GestureType
import com.example.model.PointerMode
import java.io.IOException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map
import kotlinx.serialization.json.Json

private val Context.gestureDataStore: DataStore<Preferences> by preferencesDataStore(
  name = "gestocam_preferences"
)

class GesturePreferencesRepository(private val context: Context) {

  private val json = Json { ignoreUnknownKeys = true }

  private object Keys {
    val SENSITIVITY = floatPreferencesKey("sensitivity")
    val COOLDOWN_MS = intPreferencesKey("cooldown_ms")
    val HOLD_DURATION_MS = intPreferencesKey("hold_duration_ms")
    val MIRROR_HORIZONTAL = booleanPreferencesKey("mirror_horizontal")
    val HAPTIC_FEEDBACK = booleanPreferencesKey("haptic_feedback")
    val FPS_MODE = stringPreferencesKey("fps_mode")
    val ENABLE_MEDIAPIPE = booleanPreferencesKey("enable_mediapipe")
    val ENABLE_POSE = booleanPreferencesKey("enable_pose")
    val ENABLE_FACE = booleanPreferencesKey("enable_face")
    val ENABLE_OPTICAL = booleanPreferencesKey("enable_optical")
    val ENABLE_YUV_SEG = booleanPreferencesKey("enable_yuv_seg")
    val ENABLE_KALMAN_ROI = booleanPreferencesKey("enable_kalman_roi")
    val ADAPTIVE_WATCHDOG = booleanPreferencesKey("adaptive_watchdog")
    val IMU_COMPENSATION = booleanPreferencesKey("imu_compensation")
    val WAKE_GESTURE_GUARD = booleanPreferencesKey("wake_gesture_guard")
    val AUTO_SWITCH_PROFILES = booleanPreferencesKey("auto_switch_profiles")
    val MANUAL_PROFILE_OVERRIDE = stringPreferencesKey("manual_profile_override")
    val ANALOG_CONTROL_MODE = stringPreferencesKey("analog_control_mode")
    val ANALOG_MIN_Y = floatPreferencesKey("analog_min_y")
    val ANALOG_MAX_Y = floatPreferencesKey("analog_max_y")
    val POINTER_MODE = stringPreferencesKey("pointer_mode")
    val ADAPTIVE_LOW_LIGHT = booleanPreferencesKey("adaptive_low_light")
    val DTW_SENSITIVITY = floatPreferencesKey("dtw_sensitivity")
    val ENABLE_TEMPORAL_CLASSIFIER = booleanPreferencesKey("enable_temporal_classifier")
    val ENABLE_BIMANUAL_GESTURES = booleanPreferencesKey("enable_bimanual_gestures")
    val CUSTOM_TEMPLATES_JSON = stringPreferencesKey("custom_templates_json")

    fun actionKey(gesture: GestureType) = stringPreferencesKey("action_${gesture.name}")
    fun enabledKey(gesture: GestureType) = booleanPreferencesKey("enabled_${gesture.name}")
    fun profileEnabledKey(profile: AppProfile, gesture: GestureType) =
      booleanPreferencesKey("enabled_${profile.name}_${gesture.name}")
  }

  companion object {
    const val MAX_CUSTOM_TEMPLATES = 24
    const val MAX_TEMPLATE_NAME_LENGTH = 36
    const val MAX_DRAWN_POINTS = 120

    fun defaultActionFor(gesture: GestureType): DeviceAction =
      when (gesture) {
        GestureType.SWIPE_RIGHT -> DeviceAction.TOUCH_SWIPE_LEFT
        GestureType.SWIPE_LEFT -> DeviceAction.GLOBAL_BACK
        GestureType.PINCH_TAP -> DeviceAction.GLOBAL_HOME
        GestureType.AIR_PUSH -> DeviceAction.GLOBAL_RECENTS
        GestureType.PALM_HOLD -> DeviceAction.MEDIA_PLAY_PAUSE
        else -> DeviceAction.NONE
      }

    fun defaultEnabledFor(gesture: GestureType): Boolean =
      gesture in GestureType.MINIMALIST_ACTIVE

    fun minimalistMappings(): List<GestureMappingConfig> =
      GestureType.MINIMALIST_ACTIVE.map { gesture ->
        GestureMappingConfig(
          gesture = gesture,
          action = defaultActionFor(gesture),
          enabled = true,
        )
      }
  }

  val calibrationFlow: Flow<CalibrationSettings> =
    context.gestureDataStore.data
      .catch { e ->
        if (e is IOException) emit(emptyPreferences()) else throw e
      }
      .map { CalibrationSettings.minimalistDefaults() }

  val mappingsFlow: Flow<List<GestureMappingConfig>> =
    context.gestureDataStore.data
      .catch { e ->
        if (e is IOException) emit(emptyPreferences()) else throw e
      }
      .map { minimalistMappings() }

  val customTemplatesFlow: Flow<List<CustomGestureTemplate>> =
    context.gestureDataStore.data
      .catch { e ->
        if (e is IOException) emit(emptyPreferences()) else throw e
      }
      .map { prefs ->
        val raw = prefs[Keys.CUSTOM_TEMPLATES_JSON]
        if (raw.isNullOrBlank()) {
          emptyList()
        } else {
          runCatching { json.decodeFromString<List<CustomGestureTemplate>>(raw) }
            .getOrDefault(emptyList())
        }
      }

  suspend fun saveCustomTemplate(template: CustomGestureTemplate): Boolean {
    val sanitized =
      template.copy(
        name = template.name.trim().take(MAX_TEMPLATE_NAME_LENGTH).ifEmpty { "Gesto aéreo" },
        points = template.points.take(MAX_DRAWN_POINTS),
        spatioTemporalSamples = template.spatioTemporalSamples.take(MAX_DRAWN_POINTS),
      )
    var saved = false
    context.gestureDataStore.edit { prefs ->
      val current =
        prefs[Keys.CUSTOM_TEMPLATES_JSON]?.let {
          runCatching { json.decodeFromString<List<CustomGestureTemplate>>(it) }.getOrNull()
        } ?: emptyList()
      val isExisting = current.any { it.id == sanitized.id }
      if (!isExisting && current.size >= MAX_CUSTOM_TEMPLATES) {
        saved = false
        return@edit
      }
      val updated = current.filterNot { it.id == sanitized.id } + sanitized
      prefs[Keys.CUSTOM_TEMPLATES_JSON] = json.encodeToString(updated)
      saved = true
    }
    return saved
  }

  suspend fun toggleCustomTemplate(id: String, enabled: Boolean) {
    context.gestureDataStore.edit { prefs ->
      val current =
        prefs[Keys.CUSTOM_TEMPLATES_JSON]?.let {
          runCatching { json.decodeFromString<List<CustomGestureTemplate>>(it) }.getOrNull()
        } ?: emptyList()
      val updated = current.map { if (it.id == id) it.copy(enabled = enabled) else it }
      prefs[Keys.CUSTOM_TEMPLATES_JSON] = json.encodeToString(updated)
    }
  }

  suspend fun toggleCustomTemplateForProfile(
    id: String,
    profile: AppProfile,
    enabledForProfile: Boolean,
  ) {
    if (profile == AppProfile.GENERAL) {
      toggleCustomTemplate(id, enabledForProfile)
      return
    }
    context.gestureDataStore.edit { prefs ->
      val current =
        prefs[Keys.CUSTOM_TEMPLATES_JSON]?.let {
          runCatching { json.decodeFromString<List<CustomGestureTemplate>>(it) }.getOrNull()
        } ?: emptyList()
      val updated =
        current.map { tpl ->
          if (tpl.id == id) {
            if (enabledForProfile) {
              tpl.copy(enabled = true, disabledProfiles = tpl.disabledProfiles - profile)
            } else {
              tpl.copy(disabledProfiles = tpl.disabledProfiles + profile)
            }
          } else {
            tpl
          }
        }
      prefs[Keys.CUSTOM_TEMPLATES_JSON] = json.encodeToString(updated)
    }
  }

  suspend fun deleteCustomTemplate(id: String) {
    context.gestureDataStore.edit { prefs ->
      val current =
        prefs[Keys.CUSTOM_TEMPLATES_JSON]?.let {
          runCatching { json.decodeFromString<List<CustomGestureTemplate>>(it) }.getOrNull()
        } ?: emptyList()
      val updated = current.filterNot { it.id == id }
      prefs[Keys.CUSTOM_TEMPLATES_JSON] = json.encodeToString(updated)
    }
  }

  suspend fun updateMapping(gesture: GestureType, action: DeviceAction) {
    context.gestureDataStore.edit { prefs ->
      prefs[Keys.actionKey(gesture)] = action.name
      if (action == DeviceAction.NONE) {
        prefs[Keys.enabledKey(gesture)] = false
        AppProfile.entries
          .filter { it != AppProfile.GENERAL }
          .forEach { prof -> prefs.remove(Keys.profileEnabledKey(prof, gesture)) }
      } else {
        prefs[Keys.enabledKey(gesture)] = true
      }
    }
  }

  suspend fun setGestureEnabled(
    gesture: GestureType,
    enabled: Boolean,
    profile: AppProfile = AppProfile.GENERAL,
  ) {
    context.gestureDataStore.edit { prefs ->
      if (profile == AppProfile.GENERAL) {
        prefs[Keys.enabledKey(gesture)] = enabled
      } else {
        prefs[Keys.profileEnabledKey(profile, gesture)] = enabled
      }
    }
  }

  suspend fun updateCalibration(transform: (CalibrationSettings) -> CalibrationSettings) {
    context.gestureDataStore.edit { prefs ->
      val current = readCalibration(prefs)
      val next = transform(current)
      prefs[Keys.SENSITIVITY] = next.sensitivity.coerceIn(0.15f, 1.0f)
      prefs[Keys.COOLDOWN_MS] = next.cooldownMs.coerceIn(350, 2000)
      prefs[Keys.HOLD_DURATION_MS] = next.holdDurationMs.coerceIn(300, 1500)
      prefs[Keys.MIRROR_HORIZONTAL] = next.mirrorHorizontal
      prefs[Keys.HAPTIC_FEEDBACK] = next.hapticFeedback
      prefs[Keys.FPS_MODE] = next.fpsMode.name
      prefs[Keys.ENABLE_MEDIAPIPE] = next.enableMediaPipeEngine
      prefs[Keys.ENABLE_POSE] = next.enablePoseEngine
      prefs[Keys.ENABLE_FACE] = next.enableFaceEngine
      prefs[Keys.ENABLE_OPTICAL] = next.enableOpticalEngine
      prefs[Keys.ENABLE_YUV_SEG] = next.enableYuvSegmentation
      prefs[Keys.ENABLE_KALMAN_ROI] = next.enableKalmanRoi
      prefs[Keys.ADAPTIVE_WATCHDOG] = next.adaptivePowerWatchdog
      prefs[Keys.IMU_COMPENSATION] = next.imuCompensationEnabled
      prefs[Keys.WAKE_GESTURE_GUARD] = next.wakeGestureGuardEnabled
      prefs[Keys.AUTO_SWITCH_PROFILES] = next.autoSwitchAppProfiles
      prefs[Keys.MANUAL_PROFILE_OVERRIDE] = next.manualProfileOverride.name
      val minY = next.analogMinY.coerceIn(0.05f, 0.55f)
      val maxY = next.analogMaxY.coerceIn(minY + 0.18f, 0.95f)
      prefs[Keys.ANALOG_CONTROL_MODE] = next.analogControlMode.name
      prefs[Keys.ANALOG_MIN_Y] = minY
      prefs[Keys.ANALOG_MAX_Y] = maxY
      prefs[Keys.POINTER_MODE] = next.pointerMode.name
      prefs[Keys.ADAPTIVE_LOW_LIGHT] = next.adaptiveLowLightEnabled
      prefs[Keys.DTW_SENSITIVITY] = next.dtwSensitivity.coerceIn(0.2f, 1.0f)
      prefs[Keys.ENABLE_TEMPORAL_CLASSIFIER] = next.enableTemporalClassifier
      prefs[Keys.ENABLE_BIMANUAL_GESTURES] = next.enableBimanualGestures
    }
  }

  suspend fun resetDefaults() {
    context.gestureDataStore.edit { prefs -> prefs.clear() }
  }

  private fun readCalibration(prefs: Preferences): CalibrationSettings {
    val minY = (prefs[Keys.ANALOG_MIN_Y] ?: 0.16f).coerceIn(0.05f, 0.55f)
    val maxY = (prefs[Keys.ANALOG_MAX_Y] ?: 0.74f).coerceIn(minY + 0.18f, 0.95f)
    return CalibrationSettings(
      sensitivity = prefs[Keys.SENSITIVITY] ?: 0.6f,
      cooldownMs = prefs[Keys.COOLDOWN_MS] ?: 850,
      holdDurationMs = prefs[Keys.HOLD_DURATION_MS] ?: 650,
      mirrorHorizontal = prefs[Keys.MIRROR_HORIZONTAL] ?: true,
      hapticFeedback = prefs[Keys.HAPTIC_FEEDBACK] ?: true,
      fpsMode =
        prefs[Keys.FPS_MODE]?.let { runCatching { AnalysisFpsMode.valueOf(it) }.getOrNull() }
          ?: AnalysisFpsMode.BALANCED,
      enableMediaPipeEngine = prefs[Keys.ENABLE_MEDIAPIPE] ?: true,
      enablePoseEngine = prefs[Keys.ENABLE_POSE] ?: true,
      enableFaceEngine = prefs[Keys.ENABLE_FACE] ?: true,
      enableOpticalEngine = prefs[Keys.ENABLE_OPTICAL] ?: true,
      enableYuvSegmentation = prefs[Keys.ENABLE_YUV_SEG] ?: true,
      enableKalmanRoi = prefs[Keys.ENABLE_KALMAN_ROI] ?: true,
      adaptivePowerWatchdog = prefs[Keys.ADAPTIVE_WATCHDOG] ?: true,
      imuCompensationEnabled = prefs[Keys.IMU_COMPENSATION] ?: true,
      wakeGestureGuardEnabled = prefs[Keys.WAKE_GESTURE_GUARD] ?: false,
      autoSwitchAppProfiles = prefs[Keys.AUTO_SWITCH_PROFILES] ?: true,
      manualProfileOverride =
        prefs[Keys.MANUAL_PROFILE_OVERRIDE]?.let {
          runCatching { AppProfile.valueOf(it) }.getOrNull()
        } ?: AppProfile.GENERAL,
      analogControlMode =
        prefs[Keys.ANALOG_CONTROL_MODE]?.let {
          runCatching { AnalogControlMode.valueOf(it) }.getOrNull()
        } ?: AnalogControlMode.OFF,
      analogMinY = minY,
      analogMaxY = maxY,
      pointerMode =
        prefs[Keys.POINTER_MODE]?.let { runCatching { PointerMode.valueOf(it) }.getOrNull() }
          ?: PointerMode.OFF,
      adaptiveLowLightEnabled = prefs[Keys.ADAPTIVE_LOW_LIGHT] ?: true,
      dtwSensitivity = prefs[Keys.DTW_SENSITIVITY] ?: 0.65f,
      enableTemporalClassifier = prefs[Keys.ENABLE_TEMPORAL_CLASSIFIER] ?: true,
      enableBimanualGestures = prefs[Keys.ENABLE_BIMANUAL_GESTURES] ?: true,
    )
  }
}

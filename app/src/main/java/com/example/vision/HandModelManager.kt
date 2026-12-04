package com.example.vision

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import android.os.SystemClock
import android.util.Base64
import android.util.Log
import androidx.annotation.VisibleForTesting
import com.example.R
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.ZipFile
import java.util.zip.ZipInputStream
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineExceptionHandler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

sealed interface HandModelState {
  data object NotInstalled : HandModelState
  data object WaitingWifi : HandModelState
  data class Downloading(val progress: Float) : HandModelState
  data class Ready(
    val sourceLabel: String,
    val sizeBytes: Long,
    val isBundled: Boolean = false,
  ) : HandModelState
  data class Error(val message: String) : HandModelState
}

/**
 * Manages the MediaPipe `hand_landmarker.task` neural bundle:
 * automatically downloads from official Google Storage on unmetered Wi-Fi into app-private storage,
 * supports pre-bundled APK assets, and preserves Storage Access Framework (.task) import.
 */
object HandModelManager {
  private const val TAG = "HandModelManager"
  private const val ASSET_NAME = "hand_landmarker.task"
  const val MAX_MODEL_BYTES = 64L * 1024L * 1024L
  private val OFFICIAL_MODEL_URLS =
    listOf(
      "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
      "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    )

  @VisibleForTesting internal var modelUrlsOverride: List<String>? = null

  private val _state = MutableStateFlow<HandModelState>(HandModelState.NotInstalled)
  val state: StateFlow<HandModelState> = _state.asStateFlow()

  private val managerExceptionHandler = CoroutineExceptionHandler { _, throwable ->
    Log.e(TAG, "Uncaught exception in HandModelManager background job", throwable)
    autoCheckQueued.set(false)
    autoDownloadTriggered.set(false)
    if (_state.value !is HandModelState.Ready) {
      _state.value =
        HandModelState.Error(
          "No se pudo completar la descarga: ${throwable.localizedMessage ?: "error de red"}"
        )
    }
  }

  private val managerScope =
    CoroutineScope(SupervisorJob() + Dispatchers.IO + managerExceptionHandler)
  private val autoCheckQueued = AtomicBoolean(false)
  private val autoDownloadTriggered = AtomicBoolean(false)
  private val transferMutex = Mutex()
  private val operationEpoch = AtomicInteger(0)
  private val activeTransferEpoch = AtomicInteger(-1)
  private val _modelGeneration = AtomicInteger(0)
  private val fileLock = Any()
  private val validationLock = Any()
  @Volatile private var activeConnection: HttpURLConnection? = null
  @Volatile private var lastAutoDownloadFailureMs = 0L
  @Volatile private var cachedValidationKey: String? = null
  @Volatile private var cachedValidationOk = false
  @Volatile private var cachedCompressedAssetSize: Long? = null

  val modelGeneration: Int
    get() = _modelGeneration.get()

  private fun localModelFile(context: Context): File {
    val dir = File(context.filesDir, "models")
    if (!dir.exists()) dir.mkdirs()
    return File(dir, ASSET_NAME)
  }

  private data class FileMetaSnapshot(
    val exists: Boolean,
    val length: Long,
    val key: String?,
    val cachedOk: Boolean?,
  )

  private fun readFileMetaAndCache(file: File): FileMetaSnapshot =
    synchronized(fileLock) {
      if (!file.exists()) {
        return@synchronized FileMetaSnapshot(false, 0L, null, false)
      }
      val length = file.length()
      if (length <= 100_000L || length > Int.MAX_VALUE.toLong()) {
        file.delete()
        cachedValidationKey = null
        cachedValidationOk = false
        return@synchronized FileMetaSnapshot(false, 0L, null, false)
      }
      val key = "${file.absolutePath}:$length:${file.lastModified()}"
      val cached = if (key == cachedValidationKey) cachedValidationOk else null
      FileMetaSnapshot(true, length, key, cached)
    }

  private fun validateLocalModelWithoutHoldingFileLock(file: File): Long? {
    val meta = readFileMetaAndCache(file)
    if (!meta.exists || meta.key == null) return null
    meta.cachedOk?.let { ok -> return if (ok) meta.length else null }

    return synchronized(validationLock) {
      val recheck = readFileMetaAndCache(file)
      if (!recheck.exists || recheck.key == null) return@synchronized null
      recheck.cachedOk?.let { ok -> return@synchronized if (ok) recheck.length else null }

      val epochBefore = operationEpoch.get()
      val validation = validateMediaPipeTaskFile(file)
      val valid = validation.valid

      synchronized(fileLock) {
        if (!file.exists()) return@synchronized null
        val afterKey = "${file.absolutePath}:${file.length()}:${file.lastModified()}"
        if (afterKey != recheck.key || operationEpoch.get() != epochBefore) {
          return@synchronized null
        }
        cachedValidationKey = afterKey
        cachedValidationOk = valid
        if (valid) {
          file.length()
        } else {
          Log.w(TAG, "Deleting invalid local model: ${validation.errorReason}")
          file.delete()
          cachedValidationKey = null
          cachedValidationOk = false
          null
        }
      }
    }
  }

  private fun measureCompressedAssetSize(context: Context): Long? {
    cachedCompressedAssetSize?.let { return if (it > 100_000L) it else null }
    val measured =
      runCatching {
          context.assets.open(ASSET_NAME).use { stream ->
            val buf = ByteArray(16_384)
            var total = 0L
            while (true) {
              val read = stream.read(buf)
              if (read == -1) break
              total += read
            }
            total
          }
        }
        .getOrDefault(-1L)
    if (measured > 100_000L) {
      cachedCompressedAssetSize = measured
      return measured
    }
    return null
  }

  fun refreshState(context: Context): HandModelState {
    val currentEpoch = operationEpoch.get()
    if (activeTransferEpoch.get() == currentEpoch && _state.value is HandModelState.Downloading) {
      return _state.value
    }

    val assetSize =
      runCatching { context.assets.openFd(ASSET_NAME).use { it.length } }.getOrDefault(-1L)
    if (assetSize > 100_000L) {
      val ready = HandModelState.Ready("Incluido en APK", assetSize, isBundled = true)
      _state.value = ready
      return ready
    }
    val compressedAssetSize = measureCompressedAssetSize(context)
    if (compressedAssetSize != null) {
      val ready = HandModelState.Ready("Incluido en APK", compressedAssetSize, isBundled = true)
      _state.value = ready
      return ready
    }

    if (activeTransferEpoch.get() == -1 && !transferMutex.isLocked) {
      val modelDir = localModelFile(context).parentFile
      synchronized(fileLock) {
        if (activeTransferEpoch.get() == -1 && !transferMutex.isLocked) {
          modelDir
            ?.listFiles()
            ?.filter { it.name.startsWith(ASSET_NAME) && it.name.endsWith(".tmp") }
            ?.forEach { it.delete() }
        }
      }
    }

    val validatedLength = validateLocalModelWithoutHoldingFileLock(localModelFile(context))
    if (activeTransferEpoch.get() == operationEpoch.get() && _state.value is HandModelState.Downloading) {
      return _state.value
    }
    if (validatedLength != null) {
      val ready = HandModelState.Ready("Instalado en el dispositivo", validatedLength)
      _state.value = ready
      return ready
    }

    val current = _state.value
    if (
      current !is HandModelState.Downloading &&
        current !is HandModelState.Error &&
        current !is HandModelState.WaitingWifi
    ) {
      _state.value = HandModelState.NotInstalled
    }
    return _state.value
  }

  fun isUnmeteredNetwork(context: Context): Boolean =
    runCatching {
        val cm = context.getSystemService(ConnectivityManager::class.java) ?: return false
        val network = cm.activeNetwork ?: return false
        val caps = cm.getNetworkCapabilities(network) ?: return false
        caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
          caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)
      }
      .onFailure { Log.w(TAG, "Failed to query unmetered network state", it) }
      .getOrDefault(false)

  fun hasActiveInternetConnection(context: Context): Boolean =
    runCatching {
        val cm = context.getSystemService(ConnectivityManager::class.java) ?: return false
        val network = cm.activeNetwork ?: return false
        val caps = cm.getNetworkCapabilities(network) ?: return false
        caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
      }
      .onFailure { Log.w(TAG, "Failed to query active internet state", it) }
      .getOrDefault(true)

  /**
   * Automatically triggers background download on startup if no local model exists
   * and any active internet connection (Wi-Fi or mobile data) is available.
   */
  fun ensureAutoDownloadStarted(
    context: Context,
    retryCooldownMs: Long = 10_000L,
  ) {
    if (!autoCheckQueued.compareAndSet(false, true)) return
    val appCtx = context.applicationContext
    managerScope.launch {
      try {
        val current = refreshState(appCtx)
        if (current is HandModelState.Ready || current is HandModelState.Downloading) return@launch
        if (modelUrlsOverride == null && !hasActiveInternetConnection(appCtx)) {
          _state.value =
            HandModelState.Error(
              "Sin conexión a Internet. Conéctate a Wi-Fi o datos móviles para descargar el detector de mano."
            )
          return@launch
        }
        val now = SystemClock.elapsedRealtime()
        if (
          current is HandModelState.Error &&
            lastAutoDownloadFailureMs > 0L &&
            now - lastAutoDownloadFailureMs < retryCooldownMs
        ) {
          return@launch
        }
        if (autoDownloadTriggered.compareAndSet(false, true)) {
          downloadOfficialModel(appCtx)
        }
      } finally {
        autoCheckQueued.set(false)
      }
    }
  }

  fun loadModelBuffer(context: Context): ByteBuffer? {
    runCatching {
      context.assets.openFd(ASSET_NAME).use { afd ->
        val rawLength = afd.length
        if (rawLength in 100_001L..Int.MAX_VALUE.toLong()) {
          val size = rawLength.toInt()
          FileInputStream(afd.fileDescriptor).channel.use { channel ->
            val buf = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder())
            channel.position(afd.startOffset)
            while (buf.hasRemaining()) {
              if (channel.read(buf) <= 0) break
            }
            if (!buf.hasRemaining()) {
              buf.rewind()
              return buf
            }
          }
        }
      }
    }

    runCatching {
      context.assets.open(ASSET_NAME).use { input ->
        val bytes = input.readBytes()
        if (bytes.size > 100_000) {
          return ByteBuffer.allocateDirect(bytes.size).apply {
            order(ByteOrder.nativeOrder())
            put(bytes)
            rewind()
          }
        }
      }
    }

    val file = localModelFile(context)
    validateLocalModelWithoutHoldingFileLock(file) ?: return null
    synchronized(fileLock) {
      if (!file.exists()) return null
      val length = file.length()
      if (length <= 100_000L || length > Int.MAX_VALUE.toLong()) return null
      val key = "${file.absolutePath}:$length:${file.lastModified()}"
      if (key == cachedValidationKey && cachedValidationOk) {
        return runCatching {
            FileInputStream(file).channel.use { channel ->
              val size = length.toInt()
              val buf = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder())
              while (buf.hasRemaining()) {
                if (channel.read(buf) <= 0) break
              }
              buf.flip()
              if (buf.remaining() > 100_000) buf else null
            }
          }
          .getOrNull()
      }
    }
    return null
  }

  suspend fun downloadOfficialModel(context: Context, forceRestart: Boolean = false) {
    if (forceRestart && modelUrlsOverride == null && !hasActiveInternetConnection(context)) {
      _state.value =
        HandModelState.Error(
          "Sin conexión a Internet. Activa el Wi-Fi o datos móviles e inténtalo de nuevo."
        )
      return
    }
    val requestEpoch =
      if (forceRestart) {
        val next = operationEpoch.incrementAndGet()
        runCatching { activeConnection?.disconnect() }
        autoDownloadTriggered.set(false)
        _state.value = HandModelState.Downloading(0.01f)
        next
      } else {
        operationEpoch.get()
      }
    transferMutex.withLock {
      if (operationEpoch.get() != requestEpoch) {
        autoDownloadTriggered.set(false)
        return
      }
      val epoch = operationEpoch.get()
      val alreadyValid =
        withContext(Dispatchers.IO) {
          val ok = validateLocalModelWithoutHoldingFileLock(localModelFile(context)) != null
          if (ok) refreshState(context)
          ok
        }
      if (alreadyValid) return
      activeTransferEpoch.set(epoch)
      _state.value = HandModelState.Downloading(0.02f)

      try {
        val result =
          withContext(Dispatchers.IO) {
            val targetFile = localModelFile(context)
            var lastError: HandModelState.Error? = null
            val urls = modelUrlsOverride ?: OFFICIAL_MODEL_URLS

            for (urlString in urls) {
              if (operationEpoch.get() != epoch) {
                return@withContext null
              }
              val tempFile = File(targetFile.parentFile, "$ASSET_NAME.$epoch.dl.tmp")
              var connection: HttpURLConnection? = null
              try {
                when (val openRes = openConnectionFollowingRedirects(urlString, expectedEpoch = epoch)) {
                  RedirectConnectionResult.Cancelled -> return@withContext null
                  is RedirectConnectionResult.Failed -> {
                    Log.w(TAG, "Model download redirect failure from $urlString: ${openRes.message}")
                    lastError = HandModelState.Error(openRes.message)
                    continue
                  }
                  is RedirectConnectionResult.Connected -> {
                    connection = openRes.connection
                  }
                }
                val activeConn = connection
                val code = activeConn.responseCode
                if (operationEpoch.get() != epoch) {
                  return@withContext null
                }
                if (code !in 200..299) {
                  Log.w(TAG, "Model download HTTP $code from $urlString")
                  lastError = HandModelState.Error("Error del servidor (HTTP $code) al descargar")
                  continue
                }
                val contentType = connection.contentType?.lowercase(Locale.ROOT).orEmpty()
                if (
                  contentType.contains("text/html") ||
                    contentType.contains("application/json") ||
                    contentType.contains("text/plain")
                ) {
                  Log.w(TAG, "Unexpected content-type '$contentType' from $urlString")
                  lastError =
                    HandModelState.Error(
                      "Tu conexión o Wi-Fi devolvió una página web en vez del archivo del modelo"
                    )
                  continue
                }
                val declaredContentLength = connection.contentLengthLong
                if (declaredContentLength > MAX_MODEL_BYTES) {
                  lastError = HandModelState.Error(context.getString(R.string.error_model_too_large))
                  continue
                }
                val expectedMd5Base64 = extractExpectedMd5Header(connection)
                val md5Digest = MessageDigest.getInstance("MD5")
                val totalBytes = declaredContentLength.coerceAtLeast(7_500_000L)
                var downloaded = 0L
                var exceededCap = false
                connection.inputStream.use { input ->
                  FileOutputStream(tempFile).use { output ->
                    val buffer = ByteArray(16_384)
                    var read = input.read(buffer)
                    while (read != -1) {
                      coroutineContext.ensureActive()
                      if (operationEpoch.get() != epoch) {
                        tempFile.delete()
                        return@withContext null
                      }
                      if (downloaded + read > MAX_MODEL_BYTES) {
                        exceededCap = true
                        break
                      }
                      output.write(buffer, 0, read)
                      md5Digest.update(buffer, 0, read)
                      downloaded += read
                      if (operationEpoch.get() == epoch) {
                        _state.value =
                          HandModelState.Downloading(
                            (downloaded.toFloat() / totalBytes).coerceIn(0.02f, 0.99f)
                          )
                      }
                      read = input.read(buffer)
                    }
                  }
                }
                if (operationEpoch.get() != epoch) {
                  tempFile.delete()
                  return@withContext null
                }
                if (exceededCap) {
                  tempFile.delete()
                  lastError = HandModelState.Error(context.getString(R.string.error_model_too_large))
                  continue
                }
                if (declaredContentLength > 0L && tempFile.length() != declaredContentLength) {
                  tempFile.delete()
                  lastError = HandModelState.Error(context.getString(R.string.error_model_incomplete))
                  continue
                }
                if (expectedMd5Base64 != null) {
                  val actualMd5 = Base64.encodeToString(md5Digest.digest(), Base64.NO_WRAP)
                  if (!actualMd5.equals(expectedMd5Base64, ignoreCase = false)) {
                    tempFile.delete()
                    lastError = HandModelState.Error(context.getString(R.string.error_model_checksum_mismatch))
                    continue
                  }
                }
                val validation =
                  if (tempFile.length() < 100_000L) {
                    TaskValidationResult(false, "Descarga incompleta (${tempFile.length()} bytes)")
                  } else {
                    validateMediaPipeTaskFile(tempFile)
                  }
                if (!validation.valid) {
                  Log.w(TAG, "Downloaded model validation failed: ${validation.errorReason}")
                  tempFile.delete()
                  lastError =
                    HandModelState.Error(
                      validation.errorReason ?: "Archivo de modelo inválido o incompleto"
                    )
                  continue
                }
                if (!commitTempFile(tempFile, targetFile, expectedEpoch = epoch)) {
                  tempFile.delete()
                  if (operationEpoch.get() != epoch) {
                    return@withContext null
                  }
                  lastError = HandModelState.Error("No se pudo guardar el modelo en el dispositivo")
                  continue
                }
                return@withContext HandModelState.Ready(
                  "Descargado (${(targetFile.length() / 1_048_576f).let { String.format(Locale.US, "%.1f", it) }} MB)",
                  targetFile.length(),
                )
              } catch (ce: CancellationException) {
                tempFile.delete()
                throw ce
              } catch (t: Throwable) {
                tempFile.delete()
                if (operationEpoch.get() != epoch) {
                  return@withContext null
                }
                Log.w(TAG, "Model download error from $urlString", t)
                lastError =
                  HandModelState.Error(
                    "Sin conexión o error de red: ${t.localizedMessage ?: "revisa tu Internet"}"
                  )
              } finally {
                if (activeConnection === connection) {
                  activeConnection = null
                }
                runCatching { connection?.disconnect() }
              }
            }
            lastError ?: HandModelState.Error("No se pudo descargar el modo de máxima precisión")
          }
        activeTransferEpoch.compareAndSet(epoch, -1)
        if (result != null && operationEpoch.get() == epoch) {
          _state.value = result
          if (result is HandModelState.Error) {
            lastAutoDownloadFailureMs = SystemClock.elapsedRealtime()
            autoDownloadTriggered.set(false)
          } else if (result is HandModelState.Ready) {
            lastAutoDownloadFailureMs = 0L
          }
        } else if (operationEpoch.get() != epoch) {
          autoDownloadTriggered.set(false)
        }
      } catch (ce: CancellationException) {
        activeTransferEpoch.compareAndSet(epoch, -1)
        autoDownloadTriggered.set(false)
        if (operationEpoch.get() == epoch) {
          refreshState(context)
        }
        throw ce
      } finally {
        activeTransferEpoch.compareAndSet(epoch, -1)
      }
    }
  }

  private sealed interface RedirectConnectionResult {
    data object Cancelled : RedirectConnectionResult

    data class Connected(val connection: HttpURLConnection) : RedirectConnectionResult

    data class Failed(val message: String) : RedirectConnectionResult
  }

  private fun openConnectionFollowingRedirects(
    initialUrl: String,
    expectedEpoch: Int,
  ): RedirectConnectionResult {
    var currentUrl = initialUrl
    repeat(5) {
      if (operationEpoch.get() != expectedEpoch) return RedirectConnectionResult.Cancelled
      val conn =
        (URL(currentUrl).openConnection() as HttpURLConnection).apply {
          connectTimeout = 10_000
          readTimeout = 15_000
          useCaches = false
          instanceFollowRedirects = false
          setRequestProperty("User-Agent", "GestoCam-Android/1.0")
          setRequestProperty("Accept", "application/octet-stream, */*")
        }
      activeConnection = conn
      val code =
        try {
          conn.responseCode
        } catch (t: Throwable) {
          if (activeConnection === conn) activeConnection = null
          runCatching { conn.disconnect() }
          throw t
        }
      if (code in listOf(301, 302, 303, 307, 308)) {
        val location = conn.getHeaderField("Location")
        if (activeConnection === conn) activeConnection = null
        runCatching { conn.disconnect() }
        if (location.isNullOrBlank()) {
          return RedirectConnectionResult.Failed("Error del servidor (HTTP $code)")
        }
        currentUrl = URL(URL(currentUrl), location).toString()
      } else {
        return RedirectConnectionResult.Connected(conn)
      }
    }
    return RedirectConnectionResult.Failed("Demasiadas redirecciones al descargar el modelo")
  }

  suspend fun importFromUri(context: Context, uri: Uri) {
    val epoch = operationEpoch.incrementAndGet()
    runCatching { activeConnection?.disconnect() }
    transferMutex.withLock {
      if (operationEpoch.get() != epoch) return
      activeTransferEpoch.set(epoch)
      _state.value = HandModelState.Downloading(0.3f)
      try {
        val result =
          withContext(Dispatchers.IO) {
            val targetFile = localModelFile(context)
            val tempFile = File(targetFile.parentFile, "$ASSET_NAME.$epoch.import.tmp")
            try {
              var totalCopied = 0L
              var exceededCap = false
              context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(tempFile).use { output ->
                  val buffer = ByteArray(16_384)
                  var read = input.read(buffer)
                  while (read != -1) {
                    coroutineContext.ensureActive()
                    if (totalCopied + read > MAX_MODEL_BYTES) {
                      exceededCap = true
                      break
                    }
                    output.write(buffer, 0, read)
                    totalCopied += read
                    read = input.read(buffer)
                  }
                }
              } ?: return@withContext HandModelState.Error("No se pudo abrir el archivo seleccionado")

              if (operationEpoch.get() != epoch) {
                tempFile.delete()
                return@withContext null
              }
              if (exceededCap) {
                tempFile.delete()
                return@withContext HandModelState.Error(context.getString(R.string.error_model_too_large))
              }
              val validation =
                if (tempFile.length() < 100_000L) {
                  TaskValidationResult(false, "El archivo no es un hand_landmarker.task válido")
                } else {
                  validateMediaPipeTaskFile(tempFile)
                }
              if (!validation.valid) {
                tempFile.delete()
                return@withContext HandModelState.Error(
                  validation.errorReason ?: "El archivo no es un hand_landmarker.task válido"
                )
              }
              if (!commitTempFile(tempFile, targetFile, expectedEpoch = epoch)) {
                tempFile.delete()
                if (operationEpoch.get() != epoch) {
                  return@withContext null
                }
                return@withContext HandModelState.Error("No se pudo guardar el archivo seleccionado")
              }
              HandModelState.Ready("Importado desde archivo", targetFile.length())
            } catch (ce: CancellationException) {
              tempFile.delete()
              throw ce
            } catch (t: Throwable) {
              tempFile.delete()
              HandModelState.Error("Error importando: ${t.localizedMessage ?: "archivo inválido"}")
            }
          }
        activeTransferEpoch.compareAndSet(epoch, -1)
        if (result != null && operationEpoch.get() == epoch) {
          _state.value = result
        }
      } catch (ce: CancellationException) {
        activeTransferEpoch.compareAndSet(epoch, -1)
        if (operationEpoch.get() == epoch) {
          refreshState(context)
        }
        throw ce
      } finally {
        activeTransferEpoch.compareAndSet(epoch, -1)
      }
    }
  }

  internal fun extractExpectedMd5Header(connection: HttpURLConnection): String? {
    val values =
      connection.headerFields
        ?.entries
        ?.firstOrNull { it.key.equals("x-goog-hash", ignoreCase = true) }
        ?.value
        .orEmpty()
    val md5Regex = Regex("""md5=([A-Za-z0-9+/=]+)""")
    for (headerVal in values) {
      val match = md5Regex.find(headerVal)
      if (match != null) return match.groupValues[1]
    }
    return connection.getHeaderField("x-goog-hash")?.let { single ->
      md5Regex.find(single)?.groupValues?.getOrNull(1)
    }
  }

  @VisibleForTesting
  internal fun setStateForTest(state: HandModelState) {
    _state.value = state
  }

  internal data class TaskValidationResult(val valid: Boolean, val errorReason: String? = null)

  @VisibleForTesting
  internal fun validateMediaPipeTaskFile(file: File): TaskValidationResult {
    if (!file.exists() || file.length() < 50_000L) {
      return TaskValidationResult(false, "Archivo de modelo inválido o incompleto")
    }
    val head = ByteArray(64)
    val headLen =
      runCatching {
          FileInputStream(file).use { fis -> fis.read(head) }
        }
        .getOrDefault(0)
    if (headLen > 0) {
      val prefix =
        String(head, 0, headLen, Charsets.UTF_8).trimStart().lowercase(Locale.ROOT)
      if (
        prefix.startsWith("<html") ||
          prefix.startsWith("<!doc") ||
          prefix.startsWith("<head") ||
          prefix.startsWith("<?xml") ||
          prefix.startsWith("{")
      ) {
        return TaskValidationResult(
          false,
          "Tu conexión bloqueó la descarga (página web o portal Wi-Fi)",
        )
      }
    }

    if (headLen < 4) {
      return TaskValidationResult(false, "Archivo comprimido dañado o incompleto")
    }
    val pkOffset = findLocalZipHeaderOffset(head, headLen)
    if (pkOffset < 0) {
      return TaskValidationResult(false, "Archivo comprimido dañado o incompleto")
    }
    val eocdOk = runCatching { hasValidZipEocd(file, pkOffset) }.getOrDefault(false)
    if (!eocdOk) {
      return TaskValidationResult(false, "Archivo comprimido dañado o incompleto")
    }

    // MediaPipe .task bundles (e.g., hand_landmarker.task) prepend 2 NUL alignment bytes before PK\x03\x04
    // so embedded FlatBuffers sit on a 4-byte boundary. Android's ZipFile rejects leading bytes before PK,
    // so validate via ZipInputStream from pkOffset whenever alignment padding is present (or as fallback).
    if (pkOffset == 0) {
      val zipFileAttempt = runCatching { validateTaskWithZipFile(file) }.getOrNull()
      if (zipFileAttempt != null) return zipFileAttempt
    }
    return validateTaskWithZipInputStream(file, pkOffset)
  }

  private fun findLocalZipHeaderOffset(head: ByteArray, headLen: Int): Int {
    for (i in 0..(headLen - 4)) {
      if (
        head[i] == 0x50.toByte() &&
          head[i + 1] == 0x4B.toByte() &&
          head[i + 2] == 0x03.toByte() &&
          head[i + 3] == 0x04.toByte()
      ) {
        return i
      }
      if (head[i] != 0.toByte()) return -1
    }
    return -1
  }

  private fun hasValidZipEocd(file: File, minCdOffset: Int): Boolean {
    val fileLen = file.length()
    if (fileLen < 22L) return false
    val tailSize = minOf(fileLen, 65_557L).toInt()
    val tail = ByteArray(tailSize)
    RandomAccessFile(file, "r").use { raf ->
      raf.seek(fileLen - tailSize)
      raf.readFully(tail)
    }
    for (pos in (tailSize - 22) downTo 0) {
      if (
        tail[pos] == 0x50.toByte() &&
          tail[pos + 1] == 0x4B.toByte() &&
          tail[pos + 2] == 0x05.toByte() &&
          tail[pos + 3] == 0x06.toByte()
      ) {
        val commentLen =
          (tail[pos + 20].toInt() and 0xFF) or ((tail[pos + 21].toInt() and 0xFF) shl 8)
        if (commentLen != tailSize - (pos + 22)) continue
        val cdSize =
          (tail[pos + 12].toLong() and 0xFFL) or
            ((tail[pos + 13].toLong() and 0xFFL) shl 8) or
            ((tail[pos + 14].toLong() and 0xFFL) shl 16) or
            ((tail[pos + 15].toLong() and 0xFFL) shl 24)
        val cdOffset =
          (tail[pos + 16].toLong() and 0xFFL) or
            ((tail[pos + 17].toLong() and 0xFFL) shl 8) or
            ((tail[pos + 18].toLong() and 0xFFL) shl 16) or
            ((tail[pos + 19].toLong() and 0xFFL) shl 24)
        val eocdAbsOffset = (fileLen - tailSize) + pos
        val isZip64 = cdOffset == 0xFFFF_FFFFL || cdSize == 0xFFFF_FFFFL
        if (isZip64 || (cdOffset >= minCdOffset && cdOffset + cdSize <= eocdAbsOffset)) {
          return true
        }
      }
    }
    return false
  }

  private fun validateTaskWithZipFile(file: File): TaskValidationResult {
    var zipFile: ZipFile? = null
    return try {
      zipFile = ZipFile(file)
      var hasValidTflite = false
      val chunk = ByteArray(16_384)
      val header = ByteArray(8)
      val entries = zipFile.entries()
      while (entries.hasMoreElements()) {
        val entry = entries.nextElement()
        if (entry.name.contains("..") || entry.name.startsWith("/")) {
          return TaskValidationResult(false, "Archivo comprimido no seguro")
        }
        if (!entry.isDirectory && entry.name.endsWith(".tflite", ignoreCase = true)) {
          var headerLen = 0
          var entryBytes = 0L
          zipFile.getInputStream(entry).use { zis ->
            while (true) {
              val read = zis.read(chunk)
              if (read == -1) break
              val copyLen = minOf(read, header.size - headerLen)
              if (copyLen > 0) {
                System.arraycopy(chunk, 0, header, headerLen, copyLen)
                headerLen += copyLen
              }
              entryBytes += read
            }
          }
          val hasTfl3Magic =
            headerLen >= 8 &&
              header[4] == 'T'.code.toByte() &&
              header[5] == 'F'.code.toByte() &&
              header[6] == 'L'.code.toByte() &&
              header[7] == '3'.code.toByte()
          if (entryBytes >= 50_000L && hasTfl3Magic) {
            hasValidTflite = true
          }
        }
      }
      if (hasValidTflite) {
        TaskValidationResult(true)
      } else {
        TaskValidationResult(false, "El archivo descargado no contiene un modelo válido (.tflite)")
      }
    } finally {
      runCatching { zipFile?.close() }
    }
  }

  private fun validateTaskWithZipInputStream(file: File, pkOffset: Int): TaskValidationResult {
    return try {
      var entryCount = 0
      var hasValidTflite = false
      val chunk = ByteArray(16_384)
      val header = ByteArray(8)
      FileInputStream(file).use { rawFis ->
        var remainingSkip = pkOffset.toLong()
        while (remainingSkip > 0L) {
          val skipped = rawFis.skip(remainingSkip)
          if (skipped > 0L) {
            remainingSkip -= skipped
          } else {
            if (rawFis.read() == -1) {
              return TaskValidationResult(false, "Archivo comprimido dañado o incompleto")
            }
            remainingSkip--
          }
        }
        ZipInputStream(BufferedInputStream(rawFis, 32_768)).use { zis ->
          var entry = zis.nextEntry
          while (entry != null) {
            entryCount++
            val name = entry.name
            if (name.contains("..") || name.startsWith("/")) {
              return TaskValidationResult(false, "Archivo comprimido no seguro")
            }
            if (!entry.isDirectory && name.endsWith(".tflite", ignoreCase = true)) {
              var headerLen = 0
              var entryBytes = 0L
              while (true) {
                val read = zis.read(chunk)
                if (read == -1) break
                val copyLen = minOf(read, header.size - headerLen)
                if (copyLen > 0) {
                  System.arraycopy(chunk, 0, header, headerLen, copyLen)
                  headerLen += copyLen
                }
                entryBytes += read
              }
              val hasTfl3Magic =
                headerLen >= 8 &&
                  header[4] == 'T'.code.toByte() &&
                  header[5] == 'F'.code.toByte() &&
                  header[6] == 'L'.code.toByte() &&
                  header[7] == '3'.code.toByte()
              if (entryBytes >= 50_000L && hasTfl3Magic) {
                hasValidTflite = true
              }
            }
            zis.closeEntry()
            entry = zis.nextEntry
          }
        }
      }
      when {
        entryCount == 0 -> TaskValidationResult(false, "Archivo comprimido dañado o incompleto")
        hasValidTflite -> TaskValidationResult(true)
        else -> TaskValidationResult(false, "El archivo descargado no contiene un modelo válido (.tflite)")
      }
    } catch (t: Throwable) {
      Log.w(TAG, "Zip validation error for ${file.name}", t)
      TaskValidationResult(false, "Archivo comprimido dañado o incompleto")
    }
  }

  private fun isValidMediaPipeTask(file: File): Boolean = validateMediaPipeTaskFile(file).valid

  private fun commitTempFile(
    tempFile: File,
    targetFile: File,
    expectedEpoch: Int,
  ): Boolean {
    synchronized(fileLock) {
      if (operationEpoch.get() != expectedEpoch) return false
      cachedValidationKey = null
      cachedValidationOk = false
      if (targetFile.exists() && !targetFile.delete()) {
        val copied =
          runCatching {
              tempFile.copyTo(targetFile, overwrite = true)
              tempFile.delete()
              true
            }
            .getOrDefault(false)
        if (copied) _modelGeneration.incrementAndGet()
        return copied
      }
      if (tempFile.renameTo(targetFile)) {
        _modelGeneration.incrementAndGet()
        return true
      }
      val copied =
        runCatching {
            tempFile.copyTo(targetFile, overwrite = true)
            tempFile.delete()
            true
          }
          .getOrDefault(false)
      if (copied) _modelGeneration.incrementAndGet()
      return copied
    }
  }

  fun cancelDownload(context: Context) {
    operationEpoch.incrementAndGet()
    activeTransferEpoch.set(-1)
    runCatching { activeConnection?.disconnect() }
    activeConnection = null
    autoDownloadTriggered.set(false)
    val modelFile = localModelFile(context)
    synchronized(fileLock) {
      modelFile.parentFile
        ?.listFiles()
        ?.filter { it.name.startsWith(ASSET_NAME) && it.name.endsWith(".tmp") }
        ?.forEach { it.delete() }
    }
    _state.value = HandModelState.NotInstalled
    refreshState(context)
  }

  fun deleteLocalModel(context: Context) {
    synchronized(fileLock) {
      operationEpoch.incrementAndGet()
      runCatching { activeConnection?.disconnect() }
      activeConnection = null
      autoDownloadTriggered.set(false)
      lastAutoDownloadFailureMs = 0L
      cachedValidationKey = null
      cachedValidationOk = false
      val modelFile = localModelFile(context)
      modelFile.delete()
      modelFile.parentFile
        ?.listFiles()
        ?.filter { it.name.startsWith(ASSET_NAME) && it.name.endsWith(".tmp") }
        ?.forEach { it.delete() }
      _modelGeneration.incrementAndGet()
    }
    _state.value = HandModelState.NotInstalled
    refreshState(context)
  }
}

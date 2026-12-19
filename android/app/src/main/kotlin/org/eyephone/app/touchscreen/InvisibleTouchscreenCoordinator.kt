package org.eyephone.app.touchscreen

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.eyephone.core.audio.HapticAlertEngine
import org.eyephone.core.audio.VoiceCueEngine
import org.eyephone.core.tracker.CloseRangeFingertipDetector
import org.eyephone.core.tracker.HazardSeverity
import org.eyephone.core.tracker.NormalizedBox
import org.eyephone.core.tracker.OcrObservation
import org.eyephone.core.tracker.PanelControl
import org.eyephone.core.tracker.PanelPerspectiveSolver
import org.eyephone.core.tracker.PerspectiveTransform
import org.eyephone.core.tracker.Point2D
import org.eyephone.core.tracker.RegisteredPanel
import org.eyephone.core.tracker.TouchscreenGuidance
import org.eyephone.core.tracker.TouchscreenGuidanceEngine

enum class TouchscreenMode {
    GUIDE,
    REGISTER,
}

data class TouchscreenUiState(
    val isActive: Boolean = false,
    val mode: TouchscreenMode = TouchscreenMode.GUIDE,
    val handTrackerReady: Boolean = false,
    val handTrackerStatus: String = "Initializing MediaPipe Hands…",
    val registeredPanels: List<RegisteredPanel> = emptyList(),
    val selectedPanelId: String? = null,
    val targetControlId: String? = null,
    val speechEnabled: Boolean = true,
    val liveOcr: List<OcrObservation> = emptyList(),
    val guidance: TouchscreenGuidance? = null,
    val frameAspectRatio: Float = 3f / 4f,
    val lastError: String? = null,
) {
    val selectedPanel: RegisteredPanel?
        get() = registeredPanels.firstOrNull { it.id == selectedPanelId } ?: registeredPanels.firstOrNull()
}

/**
 * Coordinates the Invisible Touchscreen feature:
 * CameraX (zero-alloc reusable bitmap) -> MediaPipe Hands VIDEO mode (index fingertip #8)
 * + ROI-cropped ML Kit On-Device OCR -> Pure-Kotlin Planar Homography -> Voice & Haptic cues.
 */
class InvisibleTouchscreenCoordinator(context: Context) {
    private val appContext = context.applicationContext
    private val store = PanelStore(appContext)
    private val guidanceEngine = TouchscreenGuidanceEngine()
    private val voiceEngine = VoiceCueEngine(appContext, guidanceSpeechRate = 0.85f, guidanceMinIntervalMs = 1500L)
    private val hapticEngine = HapticAlertEngine(appContext)
    private val textRecognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    private val analysisExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "eyePhone-Touchscreen").apply { priority = Thread.NORM_PRIORITY + 1 }
    }
    private val ocrBusy = AtomicBoolean(false)
    private var cameraProvider: ProcessCameraProvider? = null
    private var handLandmarker: HandLandmarker? = null
    private var handInitAttempted = false

    // Reused across frames on analysisExecutor to eliminate GC stalls.
    private var reusableFrameBitmap: Bitmap? = null
    private var lastVideoTimestampMs: Long = 0L
    private val closeRangeDetector = CloseRangeFingertipDetector()
    private val closeRangeBitmap = Bitmap.createBitmap(
        CloseRangeFingertipDetector.GRID_SIZE,
        CloseRangeFingertipDetector.GRID_SIZE,
        Bitmap.Config.ARGB_8888,
    )
    private val closeRangeCanvas = android.graphics.Canvas(closeRangeBitmap)
    private val closeRangeDstRect = android.graphics.Rect(
        0,
        0,
        CloseRangeFingertipDetector.GRID_SIZE,
        CloseRangeFingertipDetector.GRID_SIZE,
    )
    private val closeRangePixels = IntArray(CloseRangeFingertipDetector.GRID_COUNT)
    private var closeRangeActive = false

    @Volatile private var lastOcrMs: Long = 0L
    @Volatile private var lastOcrObservations: List<OcrObservation> = emptyList()
    @Volatile private var lastTransform: PerspectiveTransform = PerspectiveTransform.identity()

    // Dedicated high-frequency flow for smooth 30fps fingertip dot rendering without recomposing the screen.
    private val _liveFingertip = MutableStateFlow<Point2D?>(null)
    val liveFingertip: StateFlow<Point2D?> = _liveFingertip.asStateFlow()

    private val _state = MutableStateFlow(
        run {
            val saved = store.loadPanels()
            TouchscreenUiState(
                registeredPanels = saved,
                selectedPanelId = saved.firstOrNull()?.id,
            )
        },
    )
    val state: StateFlow<TouchscreenUiState> = _state.asStateFlow()

    fun setMode(mode: TouchscreenMode) {
        guidanceEngine.reset()
        _state.value = _state.value.copy(mode = mode, lastError = null)
    }

    fun selectPanel(panelId: String) {
        guidanceEngine.reset()
        lastTransform = PerspectiveTransform.identity()
        _state.value = _state.value.copy(
            selectedPanelId = panelId,
            targetControlId = null,
            guidance = null,
        )
    }

    fun selectTargetControl(controlId: String?) {
        guidanceEngine.reset()
        _state.value = _state.value.copy(targetControlId = controlId)
    }

    fun toggleSpeech() {
        _state.value = _state.value.copy(speechEnabled = !_state.value.speechEnabled)
    }

    fun addSampleMicrowavePanel() {
        val sample = PanelStore.sampleMicrowavePanel()
        val updated = store.savePanel(sample)
        guidanceEngine.reset()
        _state.value = _state.value.copy(
            registeredPanels = updated,
            selectedPanelId = sample.id,
            targetControlId = "start",
            mode = TouchscreenMode.GUIDE,
            lastError = null,
        )
    }

    fun registerFromLiveOcr(panelName: String): Boolean {
        val obs = lastOcrObservations
        if (obs.isEmpty()) {
            _state.value = _state.value.copy(lastError = "No button labels inside the box yet. Center the appliance panel in the frame.")
            return false
        }
        val cleanName = panelName.trim().ifEmpty { "Appliance Panel ${_state.value.registeredPanels.size + 1}" }
        val controls = obs
            .distinctBy { PanelPerspectiveSolver.normalizeLabel(it.label) }
            .filter { it.label.isNotBlank() }
            .take(20)
            .mapIndexed { idx, o ->
                PanelControl(
                    id = "ctrl-$idx-${PanelPerspectiveSolver.normalizeLabel(o.label)}",
                    label = o.label.trim(),
                    box = o.box,
                )
            }
        if (controls.isEmpty()) {
            _state.value = _state.value.copy(lastError = "Could not extract clean text labels from panel.")
            return false
        }
        val panel = RegisteredPanel(
            id = UUID.randomUUID().toString(),
            name = cleanName,
            controls = controls,
        )
        val updated = store.savePanel(panel)
        guidanceEngine.reset()
        lastTransform = PerspectiveTransform.identity()
        _state.value = _state.value.copy(
            registeredPanels = updated,
            selectedPanelId = panel.id,
            targetControlId = controls.firstOrNull()?.id,
            mode = TouchscreenMode.GUIDE,
            lastError = null,
        )
        if (_state.value.speechEnabled) {
            voiceEngine.speakGuidance("Registered $cleanName with ${controls.size} controls.")
        }
        return true
    }

    fun deletePanel(panelId: String) {
        val updated = store.deletePanel(panelId)
        _state.value = _state.value.copy(
            registeredPanels = updated,
            selectedPanelId = updated.firstOrNull()?.id,
            targetControlId = null,
            guidance = null,
        )
    }

    /** Allows touch-exploring a panel preview directly when camera is stopped. */
    fun simulateFingertipAt(canonicalPoint: Point2D) {
        val panel = _state.value.selectedPanel ?: return
        val now = SystemClock.elapsedRealtime()
        val guidance = guidanceEngine.evaluate(
            nowMs = now,
            panel = panel,
            transform = PerspectiveTransform.identity(),
            rawFingertip = canonicalPoint,
            targetControlId = _state.value.targetControlId,
        )
        emitFeedback(guidance)
        _liveFingertip.value = canonicalPoint
        _state.value = _state.value.copy(guidance = guidance)
    }

    fun start(lifecycleOwner: LifecycleOwner, surfaceProvider: Preview.SurfaceProvider?) {
        if (_state.value.isActive) return
        guidanceEngine.reset()
        ensureHandLandmarker()
        _state.value = _state.value.copy(isActive = true, lastError = null)

        val providerFuture = ProcessCameraProvider.getInstance(appContext)
        providerFuture.addListener(
            {
                try {
                    val provider = providerFuture.get()
                    cameraProvider = provider
                    bindCamera(provider, lifecycleOwner, surfaceProvider)
                } catch (t: Throwable) {
                    _state.value = _state.value.copy(isActive = false, lastError = t.message ?: "Camera start error")
                }
            },
            ContextCompat.getMainExecutor(appContext),
        )
    }

    fun stop() {
        cameraProvider?.unbindAll()
        guidanceEngine.reset()
        _liveFingertip.value = null
        _state.value = _state.value.copy(isActive = false)
    }

    fun release() {
        stop()
        analysisExecutor.shutdownNow()
        try {
            handLandmarker?.close()
        } catch (_: Throwable) {
        }
        try {
            textRecognizer.close()
        } catch (_: Throwable) {
        }
        reusableFrameBitmap?.recycle()
        reusableFrameBitmap = null
        closeRangeBitmap.recycle()
        voiceEngine.release()
    }

    private fun ensureHandLandmarker() {
        if (handInitAttempted) return
        handInitAttempted = true
        analysisExecutor.execute {
            try {
                val baseOptions = BaseOptions.builder()
                    .setModelAssetPath(HAND_MODEL_ASSET)
                    .build()
                // VIDEO mode uses fast inter-frame landmark tracking instead of re-running palm detection every frame.
                val options = HandLandmarker.HandLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setRunningMode(RunningMode.VIDEO)
                    .setNumHands(1)
                    .setMinHandDetectionConfidence(0.25f)
                    .setMinHandPresenceConfidence(0.25f)
                    .setMinTrackingConfidence(0.25f)
                    .build()
                handLandmarker = HandLandmarker.createFromOptions(appContext, options)
                _state.value = _state.value.copy(
                    handTrackerReady = true,
                    handTrackerStatus = "MediaPipe Hands (Video Tracking)",
                )
            } catch (t: Throwable) {
                Log.w(TAG, "MediaPipe HandLandmarker unavailable", t)
                _state.value = _state.value.copy(
                    handTrackerReady = false,
                    handTrackerStatus = "Hand tracker unavailable · touch-map fallback",
                )
            }
        }
    }

    private fun bindCamera(
        provider: ProcessCameraProvider,
        lifecycleOwner: LifecycleOwner,
        surfaceProvider: Preview.SurfaceProvider?,
    ) {
        provider.unbindAll()
        val selector = CameraSelector.DEFAULT_BACK_CAMERA
        val resolutionSelector = ResolutionSelector.Builder()
            .setResolutionStrategy(
                ResolutionStrategy(
                    Size(480, 640),
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                ),
            )
            .build()

        val analysis = ImageAnalysis.Builder()
            .setResolutionSelector(resolutionSelector)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .setOutputImageRotationEnabled(true)
            .build()

        analysis.setAnalyzer(analysisExecutor) { image ->
            try {
                processFrame(image)
            } catch (t: Throwable) {
                Log.w(TAG, "Frame error", t)
            } finally {
                image.close()
            }
        }

        if (surfaceProvider != null) {
            val preview = Preview.Builder()
                .setResolutionSelector(resolutionSelector)
                .build()
                .also { it.surfaceProvider = surfaceProvider }
            provider.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
        } else {
            provider.bindToLifecycle(lifecycleOwner, selector, analysis)
        }
    }

    private fun copyImageToReusableBitmap(image: ImageProxy): Bitmap {
        val w = image.width
        val h = image.height
        val existing = reusableFrameBitmap
        val bitmap = if (existing != null && existing.width == w && existing.height == h && !existing.isRecycled) {
            existing
        } else {
            existing?.recycle()
            Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).also { reusableFrameBitmap = it }
        }
        val plane = image.planes[0]
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val buf = plane.buffer
        buf.rewind()
        if (rowStride == w * pixelStride) {
            bitmap.copyPixelsFromBuffer(buf)
        } else {
            // Fallback for padded row strides
            val tmp = image.toBitmap()
            val canvas = android.graphics.Canvas(bitmap)
            canvas.drawBitmap(tmp, 0f, 0f, null)
            tmp.recycle()
        }
        return bitmap
    }

    private fun processFrame(image: ImageProxy) {
        val now = SystemClock.elapsedRealtime()
        val bitmap = copyImageToReusableBitmap(image)
        val w = bitmap.width
        val h = bitmap.height
        val aspect = w.toFloat() / h.toFloat().coerceAtLeast(1f)
        if (kotlin.math.abs(_state.value.frameAspectRatio - aspect) > 0.02f) {
            _state.value = _state.value.copy(frameAspectRatio = aspect)
        }

        // 1. Track index fingertip: Tier 1 MediaPipe Hands (VIDEO mode) -> Tier 2 Close-Range (3-6 cm)
        var fingertip: Point2D? = null
        var usedCloseRange = false
        val landmarker = handLandmarker
        if (landmarker != null) {
            try {
                val ts = if (now <= lastVideoTimestampMs) lastVideoTimestampMs + 1L else now
                lastVideoTimestampMs = ts
                val mpImage = BitmapImageBuilder(bitmap).build()
                val result = landmarker.detectForVideo(mpImage, ts)
                val landmarks = result.landmarks().firstOrNull()
                if (landmarks != null && landmarks.size > INDEX_FINGERTIP_INDEX) {
                    val tip = landmarks[INDEX_FINGERTIP_INDEX]
                    fingertip = Point2D(tip.x().coerceIn(0f, 1f), tip.y().coerceIn(0f, 1f))
                }
            } catch (_: Throwable) {
            }
        }
        if (fingertip == null) {
            closeRangeCanvas.drawBitmap(bitmap, null, closeRangeDstRect, null)
            closeRangeBitmap.getPixels(
                closeRangePixels,
                0,
                CloseRangeFingertipDetector.GRID_SIZE,
                0,
                0,
                CloseRangeFingertipDetector.GRID_SIZE,
                CloseRangeFingertipDetector.GRID_SIZE,
            )
            fingertip = closeRangeDetector.detect(closeRangePixels)
            usedCloseRange = fingertip != null
        }
        if (usedCloseRange != closeRangeActive) {
            closeRangeActive = usedCloseRange
            val status = if (usedCloseRange) {
                "Close-Range Finger Tracking (3–6 cm)"
            } else if (_state.value.handTrackerReady) {
                "MediaPipe Hands (Video Tracking)"
            } else {
                "Close-Range Finger Fallback"
            }
            _state.value = _state.value.copy(handTrackerStatus = status)
        }
        // Publish fingertip on dedicated high-frequency flow (does NOT recompose the whole screen).
        _liveFingertip.value = fingertip

        // 2. Run on-device ML Kit OCR strictly cropped inside the ROI viewfinder box
        val ocrInterval = if (_state.value.mode == TouchscreenMode.REGISTER) OCR_REGISTER_INTERVAL_MS else OCR_GUIDE_INTERVAL_MS
        if (now - lastOcrMs >= ocrInterval && ocrBusy.compareAndSet(false, true)) {
            lastOcrMs = now
            val roiLeftPx = (ROI_BOX.left * w).toInt().coerceIn(0, w - 1)
            val roiTopPx = (ROI_BOX.top * h).toInt().coerceIn(0, h - 1)
            val roiWidthPx = ((ROI_BOX.width * w).toInt()).coerceIn(1, w - roiLeftPx)
            val roiHeightPx = ((ROI_BOX.height * h).toInt()).coerceIn(1, h - roiTopPx)

            val croppedForOcr = Bitmap.createBitmap(bitmap, roiLeftPx, roiTopPx, roiWidthPx, roiHeightPx)
            val fullW = w.toFloat().coerceAtLeast(1f)
            val fullH = h.toFloat().coerceAtLeast(1f)
            val inputImage = InputImage.fromBitmap(croppedForOcr, 0)

            textRecognizer.process(inputImage)
                .addOnSuccessListener { visionText ->
                    val list = ArrayList<OcrObservation>()
                    for (block in visionText.textBlocks) {
                        for (line in block.lines) {
                            val rect = line.boundingBox ?: continue
                            val text = line.text.trim()
                            if (text.isEmpty() || text.length > 24) continue
                            // Map cropped ROI pixels back into full-frame normalized [0..1] coordinates.
                            val left = ((roiLeftPx + rect.left) / fullW).coerceIn(ROI_BOX.left, ROI_BOX.right)
                            val top = ((roiTopPx + rect.top) / fullH).coerceIn(ROI_BOX.top, ROI_BOX.bottom)
                            val right = ((roiLeftPx + rect.right) / fullW).coerceIn(ROI_BOX.left, ROI_BOX.right)
                            val bottom = ((roiTopPx + rect.bottom) / fullH).coerceIn(ROI_BOX.top, ROI_BOX.bottom)
                            if (right <= left || bottom <= top) continue
                            list.add(OcrObservation(label = text, box = NormalizedBox(left, top, right, bottom)))
                        }
                    }
                    lastOcrObservations = list
                    updateAlignmentFromOcr(list)
                    _state.value = _state.value.copy(liveOcr = list)
                }
                .addOnCompleteListener {
                    croppedForOcr.recycle()
                    ocrBusy.set(false)
                }
        }

        // 3. Evaluate guidance in Guide Mode (only update main state when guidance actually changes)
        val snapshot = _state.value
        if (snapshot.mode == TouchscreenMode.GUIDE) {
            val panel = snapshot.selectedPanel
            if (panel != null) {
                val guidance = guidanceEngine.evaluate(
                    nowMs = now,
                    panel = panel,
                    transform = lastTransform,
                    rawFingertip = fingertip,
                    targetControlId = snapshot.targetControlId,
                )
                emitFeedback(guidance)
                val prev = snapshot.guidance
                if (prev == null ||
                    prev.message != guidance.message ||
                    prev.hoveredControl?.id != guidance.hoveredControl?.id ||
                    prev.alignmentMode != guidance.alignmentMode ||
                    prev.isOnTarget != guidance.isOnTarget
                ) {
                    _state.value = snapshot.copy(guidance = guidance)
                }
            }
        }
    }

    private fun updateAlignmentFromOcr(liveOcr: List<OcrObservation>) {
        val current = _state.value
        val selected = current.selectedPanel
        if (selected != null) {
            PanelPerspectiveSolver.alignPanel(selected, liveOcr)?.let { aligned ->
                lastTransform = aligned
                return
            }
        }
        if (current.registeredPanels.size > 1) {
            PanelPerspectiveSolver.recognizeBestPanel(current.registeredPanels, liveOcr)?.let { (panel, transform) ->
                if (transform.matchedAnchors >= 2) {
                    lastTransform = transform
                    _state.value = _state.value.copy(selectedPanelId = panel.id)
                }
            }
        }
    }

    private fun emitFeedback(guidance: TouchscreenGuidance) {
        if (guidance.shouldPulseHaptic) {
            hapticEngine.pulse(if (guidance.isOnTarget) HazardSeverity.CRITICAL else HazardSeverity.CAUTION)
        }
        if (guidance.shouldSpeak && _state.value.speechEnabled) {
            voiceEngine.speakGuidance(
                guidance.message,
                force = guidance.isOnTarget && _state.value.guidance?.isOnTarget != true
            )
        }
    }

    companion object {
        private const val TAG = "InvisibleTouchscreen"
        private const val HAND_MODEL_ASSET = "models/hand_landmarker.task"
        private const val INDEX_FINGERTIP_INDEX = 8
        private const val OCR_REGISTER_INTERVAL_MS = 550L
        private const val OCR_GUIDE_INTERVAL_MS = 750L

        /** Strict Region-of-Interest (ROI) box inside the camera preview for OCR text detection. */
        val ROI_BOX = NormalizedBox(left = 0.08f, top = 0.14f, right = 0.92f, bottom = 0.86f)
    }
}

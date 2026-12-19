package org.eyephone.core.perception

import android.content.Context
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min
import org.eyephone.core.telemetry.AcceleratorTier
import org.eyephone.core.tracker.NormalizedBox
import org.eyephone.core.tracker.RawDetection
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate

sealed interface DetectorStatus {
    data class Ready(val tier: AcceleratorTier, val inputSizePx: Int, val detail: String) : DetectorStatus
    data class ModelMissing(val expectedAssetPath: String) : DetectorStatus
    data class Error(val message: String) : DetectorStatus
}

/**
 * On-device YOLO11n LiteRT detector supporting CPU XNNPACK baseline and progressive GPU
 * acceleration. Handles both quantized (`UINT8`/`INT8`) and `FLOAT32` tensors, as well as
 * built-in NMS (`[1, N, 6]`) and standard YOLO11 transposed (`[1, 4+C, N]`) outputs.
 *
 * If the `.tflite` asset is not bundled yet, reports [DetectorStatus.ModelMissing] cleanly
 * instead of crashing.
 */
class Yolo11LiteRtDetector(
    context: Context,
    private val modelAssetPath: String = DEFAULT_MODEL_ASSET,
    private val labelsAssetPath: String = DEFAULT_LABELS_ASSET,
    private val scoreThreshold: Float = 0.35f,
    private val nmsIouThreshold: Float = 0.45f,
    private val maxDetections: Int = 20,
) {
    private val labels: List<String> = loadLabels(context, labelsAssetPath)
    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null

    var status: DetectorStatus = DetectorStatus.ModelMissing(modelAssetPath)
        private set

    var modelInputSizePx: Int = 320
        private set

    private var inputDataType: DataType = DataType.FLOAT32
    private var inputScale = 1f / 255f
    private var inputZeroPoint = 0
    private var floatInputBuffer: ByteBuffer? = null
    private var quantInputBuffer: ByteBuffer? = null

    private var outputShape: IntArray = IntArray(0)
    private var outputDataType: DataType = DataType.FLOAT32
    private var outputScale = 1f
    private var outputZeroPoint = 0
    private var outputByteBuffer: ByteBuffer? = null
    private var outputFloatFlat = FloatArray(0)

    private val candidates = ArrayList<RawDetection>(64)
    private val selected = ArrayList<RawDetection>(maxDetections)

    init {
        initialize(context)
    }

    private fun initialize(context: Context) {
        val modelBuffer = loadMappedModelOrNull(context, modelAssetPath)
        if (modelBuffer == null) {
            status = DetectorStatus.ModelMissing(modelAssetPath)
            return
        }

        val probe = AcceleratorProbe.createInterpreterOptions(preferGpu = true)
        try {
            val interp = createInterpreterWithFallback(modelBuffer, probe)
            interpreter = interp

            val inTensor = interp.getInputTensor(0)
            val inShape = inTensor.shape() // [1, H, W, 3]
            modelInputSizePx = if (inShape.size >= 3) inShape[1] else 320
            inputDataType = inTensor.dataType()
            val inQuant = inTensor.quantizationParams()
            if (inQuant.scale > 0f) {
                inputScale = inQuant.scale
                inputZeroPoint = inQuant.zeroPoint
            }

            if (inputDataType == DataType.FLOAT32) {
                floatInputBuffer = ByteBuffer.allocateDirect(modelInputSizePx * modelInputSizePx * 3 * 4)
                    .order(ByteOrder.nativeOrder())
            } else {
                quantInputBuffer = ByteBuffer.allocateDirect(modelInputSizePx * modelInputSizePx * 3)
                    .order(ByteOrder.nativeOrder())
            }

            val outTensor = interp.getOutputTensor(0)
            outputShape = outTensor.shape()
            outputDataType = outTensor.dataType()
            val outQuant = outTensor.quantizationParams()
            if (outQuant.scale > 0f) {
                outputScale = outQuant.scale
                outputZeroPoint = outQuant.zeroPoint
            }
            val totalOutElements = outputShape.fold(1) { acc, dim -> acc * dim }
            val elemBytes = if (outputDataType == DataType.FLOAT32) 4 else 1
            outputByteBuffer = ByteBuffer.allocateDirect(totalOutElements * elemBytes)
                .order(ByteOrder.nativeOrder())
            outputFloatFlat = FloatArray(totalOutElements)

            val activeTier = if (gpuDelegate != null) AcceleratorTier.GPU else AcceleratorTier.CPU_XNNPACK
            status = DetectorStatus.Ready(
                tier = activeTier,
                inputSizePx = modelInputSizePx,
                detail = probe.description,
            )
        } catch (t: Throwable) {
            gpuDelegate?.close()
            gpuDelegate = null
            status = DetectorStatus.Error(t.message ?: "Failed to initialize LiteRT interpreter")
        }
    }

    private fun createInterpreterWithFallback(
        modelBuffer: MappedByteBuffer,
        probe: AcceleratorProbe.ProbeResult,
    ): Interpreter {
        if (probe.gpuDelegate != null) {
            try {
                gpuDelegate = probe.gpuDelegate
                return Interpreter(modelBuffer, probe.options)
            } catch (_: Throwable) {
                // GPU delegate failed on this specific model/driver -> fall back cleanly to CPU XNNPACK.
                probe.gpuDelegate.close()
                gpuDelegate = null
            }
        }
        val cpuProbe = AcceleratorProbe.createInterpreterOptions(preferGpu = false)
        return Interpreter(modelBuffer, cpuProbe.options)
    }

    /**
     * Runs detection on a packed RGB [ByteBuffer] of size `modelInputSizePx x modelInputSizePx x 3`.
     */
    fun detect(rgbBuffer: ByteBuffer): List<RawDetection> {
        val interp = interpreter ?: return emptyList()
        val outBuf = outputByteBuffer ?: return emptyList()

        val inputBuf = prepareInputBuffer(rgbBuffer)
        outBuf.clear()
        // Run offline YOLO inference using the prepared camera frame.
        // Quantized outputs are decoded before confidence filtering.
        interp.run(inputBuf, outBuf)
        dequantizeOutput(outBuf)

        candidates.clear()
        selected.clear()

        if (outputShape.size == 3 && outputShape[2] == 6) {
            parseBuiltInNmsOutput(outputShape[1])
            return selected
        }
        if (outputShape.size == 3 && outputShape[1] >= 5) {
            parseTransposedYoloOutput(channels = outputShape[1], anchors = outputShape[2])
            applyNms()
            return selected
        }
        return emptyList()
    }

    fun release() {
        interpreter?.close()
        interpreter = null
        gpuDelegate?.close()
        gpuDelegate = null
    }

    private fun prepareInputBuffer(rgbBuffer: ByteBuffer): ByteBuffer {
        rgbBuffer.rewind()
        return when (inputDataType) {
            DataType.UINT8 -> {
                if (absDiff(inputScale, 1f / 255f) < 1e-4f && inputZeroPoint == 0) {
                    rgbBuffer
                } else {
                    val dst = quantInputBuffer!!
                    dst.clear()
                    while (rgbBuffer.hasRemaining()) {
                        val norm = (rgbBuffer.get().toInt() and 0xFF) / 255f
                        val q = ((norm / inputScale) + inputZeroPoint).toInt().coerceIn(0, 255)
                        dst.put(q.toByte())
                    }
                    dst.rewind()
                    dst
                }
            }
            DataType.INT8 -> {
                val dst = quantInputBuffer!!
                dst.clear()
                while (rgbBuffer.hasRemaining()) {
                    val norm = (rgbBuffer.get().toInt() and 0xFF) / 255f
                    val q = ((norm / inputScale) + inputZeroPoint).toInt().coerceIn(-128, 127)
                    dst.put(q.toByte())
                }
                dst.rewind()
                dst
            }
            else -> {
                val dst = floatInputBuffer!!
                dst.clear()
                while (rgbBuffer.hasRemaining()) {
                    dst.putFloat((rgbBuffer.get().toInt() and 0xFF) / 255f)
                }
                dst.rewind()
                dst
            }
        }
    }

    private fun dequantizeOutput(outBuf: ByteBuffer) {
        outBuf.rewind()
        when (outputDataType) {
            DataType.FLOAT32 -> {
                val fb = outBuf.asFloatBuffer()
                fb.get(outputFloatFlat, 0, outputFloatFlat.size)
            }
            DataType.UINT8 -> {
                for (i in outputFloatFlat.indices) {
                    val u = outBuf.get().toInt() and 0xFF
                    outputFloatFlat[i] = (u - outputZeroPoint) * outputScale
                }
            }
            DataType.INT8 -> {
                for (i in outputFloatFlat.indices) {
                    val s = outBuf.get().toInt()
                    outputFloatFlat[i] = (s - outputZeroPoint) * outputScale
                }
            }
            else -> Unit
        }
    }

    private fun parseBuiltInNmsOutput(rows: Int) {
        val invSize = if (outputFloatFlat.any { it > 2f }) 1f / modelInputSizePx else 1f
        for (i in 0 until rows) {
            val base = i * 6
            val conf = outputFloatFlat[base + 4]
            if (conf < scoreThreshold) continue
            val classId = outputFloatFlat[base + 5].toInt()
            val label = labels.getOrElse(classId) { "obstacle" }
            val box = NormalizedBox(
                left = (outputFloatFlat[base] * invSize).coerceIn(0f, 1f),
                top = (outputFloatFlat[base + 1] * invSize).coerceIn(0f, 1f),
                right = (outputFloatFlat[base + 2] * invSize).coerceIn(0f, 1f),
                bottom = (outputFloatFlat[base + 3] * invSize).coerceIn(0f, 1f),
            )
            if (box.width > 0.01f && box.height > 0.01f) {
                selected.add(RawDetection(label = label, confidence = conf, box = box))
            }
            if (selected.size >= maxDetections) break
        }
    }

    private fun parseTransposedYoloOutput(channels: Int, anchors: Int) {
        val numClasses = channels - 4
        // Determine whether box coordinates are normalized [0,1] or pixels [0,modelInputSizePx].
        var maxCoord = 0f
        for (a in 0 until min(anchors, 32)) {
            maxCoord = max(maxCoord, outputFloatFlat[2 * anchors + a])
        }
        val invSize = if (maxCoord > 2f) 1f / modelInputSizePx else 1f

        for (a in 0 until anchors) {
            var bestClass = -1
            var bestScore = scoreThreshold
            for (c in 0 until numClasses) {
                val score = outputFloatFlat[(4 + c) * anchors + a]
                if (score > bestScore) {
                    bestScore = score
                    bestClass = c
                }
            }
            if (bestClass < 0) continue

            val cx = outputFloatFlat[a] * invSize
            val cy = outputFloatFlat[anchors + a] * invSize
            val w = outputFloatFlat[2 * anchors + a] * invSize
            val h = outputFloatFlat[3 * anchors + a] * invSize
            val box = NormalizedBox(
                left = (cx - w * 0.5f).coerceIn(0f, 1f),
                top = (cy - h * 0.5f).coerceIn(0f, 1f),
                right = (cx + w * 0.5f).coerceIn(0f, 1f),
                bottom = (cy + h * 0.5f).coerceIn(0f, 1f),
            )
            if (box.width > 0.01f && box.height > 0.01f) {
                candidates.add(
                    RawDetection(
                        label = labels.getOrElse(bestClass) { "obstacle" },
                        confidence = bestScore,
                        box = box,
                    ),
                )
            }
        }
    }

    private fun applyNms() {
        candidates.sortByDescending { it.confidence }
        for (i in candidates.indices) {
            val cand = candidates[i]
            var suppressed = false
            for (j in selected.indices) {
                val kept = selected[j]
                if (kept.label == cand.label && kept.box.iou(cand.box) > nmsIouThreshold) {
                    suppressed = true
                    break
                }
            }
            if (!suppressed) {
                selected.add(cand)
                if (selected.size >= maxDetections) break
            }
        }
    }

    private fun loadMappedModelOrNull(context: Context, assetPath: String): MappedByteBuffer? {
        return try {
            context.assets.openFd(assetPath).use { fd ->
                FileInputStream(fd.fileDescriptor).use { input ->
                    input.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                }
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun loadLabels(context: Context, assetPath: String): List<String> {
        return try {
            context.assets.open(assetPath).bufferedReader().useLines { lines ->
                lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
            }
        } catch (_: Throwable) {
            emptyList()
        }
    }

    private fun absDiff(a: Float, b: Float): Float = if (a > b) a - b else b - a

    companion object {
        const val DEFAULT_MODEL_ASSET = "models/yolo11n_int8.tflite"
        const val DEFAULT_LABELS_ASSET = "models/labels_coco80.txt"
    }
}

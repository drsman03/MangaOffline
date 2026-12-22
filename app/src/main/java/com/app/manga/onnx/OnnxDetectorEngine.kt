package com.app.manga.onnx

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import com.app.manga.image.ImagePreprocessor
import com.app.manga.image.LetterboxFrame
import com.app.manga.model.BoxRect
import com.app.manga.model.DetectedBox
import com.app.manga.model.ReadingDirection
import com.app.manga.model.SafetyLimits
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.max

/**
 * Mesin deteksi area teks/balon berbasis ONNX Runtime Android (CPU arm64-v8a).
 * Mendukung model gaya YOLOv8n INT8 maupun comic-text-detector (keluaran [1,C,N], [1,N,C], atau [N,6]).
 * WAJIB ditutup (close) sebelum OnnxOcrEngine atau LocalLlmEngine dimuat.
 */
class OnnxDetectorEngine(
    modelFile: File,
    threadCount: Int = SafetyLimits.LLM_THREADS
) : Closeable {

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessionOptions: OrtSession.SessionOptions
    private var session: OrtSession?
    private val primaryInputName: String
    private val origTargetSizesInputName: String?
    private val inputHeight: Int
    private val inputWidth: Int
    init {
        if (!modelFile.exists() || modelFile.length() == 0L) {
            throw IOException("File model detektor .onnx tidak ditemukan atau kosong.")
        }

        val safeThreads = threadCount.coerceIn(1, SafetyLimits.LLM_THREADS)
        sessionOptions = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(safeThreads)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
            // Matikan arena allocator & memory pattern agar RAM native segera dikembalikan saat close()
            setCPUArenaAllocator(false)
            setMemoryPatternOptimization(false)
        }

        val createdSession = try {
            ortEnv.createSession(modelFile.absolutePath, sessionOptions)
        } catch (err: Throwable) {
            sessionOptions.close()
            throw err
        }

        session = createdSession
        val inputNames = createdSession.inputNames.toList()
        primaryInputName = inputNames.firstOrNull { !it.contains("size", ignoreCase = true) }
            ?: inputNames.firstOrNull()
            ?: run {
                close()
                throw IOException("Model detektor ONNX tidak memiliki node input.")
            }
        origTargetSizesInputName = inputNames.firstOrNull {
            it.equals("orig_target_sizes", ignoreCase = true) || it.contains("size", ignoreCase = true)
        }

        val inputInfo = createdSession.inputInfo[primaryInputName]?.info as? TensorInfo
        val shape = inputInfo?.shape
        if (shape != null && shape.size == 4) {
            val h = shape[2]
            val w = shape[3]
            inputHeight = if (h in 128L..1280L) h.toInt() else SafetyLimits.DETECTOR_INPUT_SIZE
            inputWidth = if (w in 128L..1280L) w.toInt() else SafetyLimits.DETECTOR_INPUT_SIZE
        } else {
            inputHeight = SafetyLimits.DETECTOR_INPUT_SIZE
            inputWidth = SafetyLimits.DETECTOR_INPUT_SIZE
        }
    }

    fun detectTextBoxes(
        pageBitmap: Bitmap,
        readingDirection: ReadingDirection,
        confidenceThreshold: Float = SafetyLimits.DETECTOR_CONF_THRESHOLD,
        iouThreshold: Float = SafetyLimits.DETECTOR_IOU_THRESHOLD
    ): List<DetectedBox> {
        val activeSession = session ?: throw IllegalStateException("OnnxDetectorEngine sudah ditutup.")
        val letterbox = ImagePreprocessor.buildLetterboxInput(pageBitmap, inputWidth, inputHeight)
        val tensorBuffer = try {
            bitmapToChwFloatBuffer(letterbox.bitmap)
        } finally {
            ImagePreprocessor.releaseBitmap(letterbox.bitmap)
        }

        val rawCandidates = OnnxTensor.createTensor(
            ortEnv,
            tensorBuffer,
            longArrayOf(1L, 3L, inputHeight.toLong(), inputWidth.toLong())
        ).use { inputTensor ->
            val inputs = mutableMapOf<String, OnnxTensor>(primaryInputName to inputTensor)
            var sizeTensor: OnnxTensor? = null
            try {
                if (origTargetSizesInputName != null) {
                    // detector-v4-s_int8.onnx (RT-DETR-v2) mengharapkan orig_target_sizes = [width, height]
                    val sizeBuffer = java.nio.LongBuffer.wrap(
                        longArrayOf(inputWidth.toLong(), inputHeight.toLong())
                    )
                    sizeTensor = OnnxTensor.createTensor(ortEnv, sizeBuffer, longArrayOf(1L, 2L))
                    inputs[origTargetSizesInputName] = sizeTensor
                }
                activeSession.run(inputs).use { outputs ->
                    if (origTargetSizesInputName != null && outputs.size() >= 3) {
                        parseRtDetrOutputs(outputs, letterbox, confidenceThreshold)
                    } else {
                        val chosenTensor = selectDetectionTensor(outputs)
                            ?: throw IOException("Model detektor tidak menghasilkan tensor kotak teks yang dikenali.")
                        parseDetectionTensor(chosenTensor, letterbox, confidenceThreshold)
                    }
                }
            } finally {
                sizeTensor?.close()
            }
        }

        val suppressed = applyClassAgnosticNms(
            candidates = rawCandidates,
            iouLimit = iouThreshold.coerceIn(0.15f, 0.30f),
            maxKeep = SafetyLimits.MAX_DETECTED_BOXES
        )

        return sortReadingOrder(suppressed, readingDirection)
    }

    override fun close() {
        val currentSession = session
        session = null
        try {
            currentSession?.close()
        } catch (_: Exception) {
        }
        try {
            sessionOptions.close()
        } catch (_: Exception) {
        }
        // Catatan: OrtEnvironment adalah singleton per proses dan dipakai ulang oleh OnnxOcrEngine.
    }

    private fun bitmapToChwFloatBuffer(bitmap: Bitmap): FloatBuffer {
        val width = bitmap.width
        val height = bitmap.height
        val pixelCount = width * height
        val argbPixels = IntArray(pixelCount)
        bitmap.getPixels(argbPixels, 0, width, 0, 0, width, height)

        val buffer = FloatBuffer.allocate(3 * pixelCount)
        val inv255 = 1.0f / 255.0f

        for (i in 0 until pixelCount) {
            val r = (argbPixels[i] shr 16) and 0xFF
            buffer.put(i, r * inv255)
        }
        val gOffset = pixelCount
        for (i in 0 until pixelCount) {
            val g = (argbPixels[i] shr 8) and 0xFF
            buffer.put(gOffset + i, g * inv255)
        }
        val bOffset = pixelCount * 2
        for (i in 0 until pixelCount) {
            val b = argbPixels[i] and 0xFF
            buffer.put(bOffset + i, b * inv255)
        }

        buffer.rewind()
        return buffer
    }

    private fun selectDetectionTensor(results: OrtSession.Result): OnnxTensor? {
        var bestFallback: OnnxTensor? = null
        for (entry in results) {
            val tensor = entry.value as? OnnxTensor ?: continue
            val shape = tensor.info.shape
            val isRank3Candidate = shape.size == 3 && shape[0] == 1L && (shape[1] >= 5L || shape[2] >= 5L)
            val isRank2Candidate = shape.size == 2 && shape[1] == 6L
            if (isRank3Candidate || isRank2Candidate) {
                return tensor
            }
            if (bestFallback == null && (shape.size == 2 || shape.size == 3)) {
                bestFallback = tensor
            }
        }
        return bestFallback
    }

    private fun parseDetectionTensor(
        tensor: OnnxTensor,
        letterbox: LetterboxFrame,
        confThreshold: Float
    ): List<RawCandidate> {
        val shape = tensor.info.shape
        val flatData = extractFloatData(tensor)
        if (flatData.isEmpty()) return emptyList()

        return when {
            shape.size == 2 && shape[1] == 6L -> {
                parseNmsEmbedded(flatData, shape[0].toInt(), letterbox, confThreshold)
            }
            shape.size == 3 && shape[0] == 1L -> {
                val dim1 = shape[1].toInt()
                val dim2 = shape[2].toInt()
                if (dim1 < dim2 && dim1 in 5..128) {
                    parseChannelFirstYoloV8(flatData, dim1, dim2, letterbox, confThreshold)
                } else if (dim2 in 5..128) {
                    parseRowFirstYolo(flatData, dim1, dim2, letterbox, confThreshold)
                } else {
                    emptyList()
                }
            }
            else -> emptyList()
        }
    }

    private fun extractFloatData(tensor: OnnxTensor): FloatArray {
        val fb = tensor.floatBuffer ?: return FloatArray(0)
        val remaining = fb.remaining()
        val array = FloatArray(remaining)
        fb.get(array)
        return array
    }

    private fun parseNmsEmbedded(
        data: FloatArray,
        numRows: Int,
        letterbox: LetterboxFrame,
        confThreshold: Float
    ): List<RawCandidate> {
        val results = ArrayList<RawCandidate>()
        for (row in 0 until numRows) {
            val base = row * 6
            if (base + 5 >= data.size) break
            val score = data[base + 4]
            if (score < confThreshold) continue

            val rawRect = letterbox.mapBoxToOriginal(
                left = data[base],
                top = data[base + 1],
                right = data[base + 2],
                bottom = data[base + 3]
            )
            if (isValidBox(rawRect)) {
                results.add(RawCandidate(rawRect, score, data[base + 5].toInt()))
            }
        }
        return results
    }

    private fun parseChannelFirstYoloV8(
        data: FloatArray,
        channels: Int,
        numAnchors: Int,
        letterbox: LetterboxFrame,
        confThreshold: Float
    ): List<RawCandidate> {
        val results = ArrayList<RawCandidate>()
        val numClasses = channels - 4
        val coordScale = detectNormalizedCoords(data, channels, numAnchors, channelFirst = true)

        for (anchor in 0 until numAnchors) {
            var bestScore = -1f
            var bestClass = 0
            for (c in 0 until numClasses) {
                val score = data[(4 + c) * numAnchors + anchor]
                if (score > bestScore) {
                    bestScore = score
                    bestClass = c
                }
            }
            if (bestScore < confThreshold) continue

            val cx = data[anchor] * (if (coordScale) inputWidth else 1)
            val cy = data[numAnchors + anchor] * (if (coordScale) inputHeight else 1)
            val w = data[2 * numAnchors + anchor] * (if (coordScale) inputWidth else 1)
            val h = data[3 * numAnchors + anchor] * (if (coordScale) inputHeight else 1)
            if (w <= 1f || h <= 1f) continue

            val rect = letterbox.mapBoxToOriginal(
                left = cx - w * 0.5f,
                top = cy - h * 0.5f,
                right = cx + w * 0.5f,
                bottom = cy + h * 0.5f
            )
            if (isValidBox(rect)) {
                results.add(RawCandidate(rect, bestScore, bestClass))
            }
        }
        return results
    }

    private fun parseRowFirstYolo(
        data: FloatArray,
        numRows: Int,
        cols: Int,
        letterbox: LetterboxFrame,
        confThreshold: Float
    ): List<RawCandidate> {
        val results = ArrayList<RawCandidate>()
        val hasObjectness = cols >= 6
        val coordScale = detectNormalizedCoords(data, cols, numRows, channelFirst = false)

        for (row in 0 until numRows) {
            val base = row * cols
            if (base + cols > data.size) break

            val score: Float
            val classId: Int
            if (hasObjectness) {
                val objConf = data[base + 4]
                if (objConf < confThreshold) continue
                var bestClsScore = 0f
                var bestCls = 0
                for (c in 5 until cols) {
                    val clsVal = data[base + c]
                    if (clsVal > bestClsScore) {
                        bestClsScore = clsVal
                        bestCls = c - 5
                    }
                }
                score = if (cols == 6) objConf * max(bestClsScore, 0.0f) else objConf * bestClsScore
                classId = bestCls
            } else {
                score = data[base + 4]
                classId = 0
            }

            if (score < confThreshold) continue

            val cx = data[base] * (if (coordScale) inputWidth else 1)
            val cy = data[base + 1] * (if (coordScale) inputHeight else 1)
            val w = data[base + 2] * (if (coordScale) inputWidth else 1)
            val h = data[base + 3] * (if (coordScale) inputHeight else 1)
            if (w <= 1f || h <= 1f) continue

            val rect = letterbox.mapBoxToOriginal(
                left = cx - w * 0.5f,
                top = cy - h * 0.5f,
                right = cx + w * 0.5f,
                bottom = cy + h * 0.5f
            )
            if (isValidBox(rect)) {
                results.add(RawCandidate(rect, score, classId))
            }
        }
        return results
    }

    private fun detectNormalizedCoords(
        data: FloatArray,
        channelsOrCols: Int,
        count: Int,
        channelFirst: Boolean
    ): Boolean {
        val sampleLimit = minOf(count, 64)
        var peakCoord = 0f
        for (i in 0 until sampleLimit) {
            val v0 = if (channelFirst) data[i] else data[i * channelsOrCols]
            val v1 = if (channelFirst) data[count + i] else data[i * channelsOrCols + 1]
            val v2 = if (channelFirst) data[2 * count + i] else data[i * channelsOrCols + 2]
            val v3 = if (channelFirst) data[3 * count + i] else data[i * channelsOrCols + 3]
            peakCoord = max(peakCoord, max(max(v0, v1), max(v2, v3)))
        }
        return peakCoord in 0.001f..1.5f
    }

    private fun isValidBox(rect: BoxRect): Boolean {
        return rect.width >= SafetyLimits.MIN_BOX_SIDE_PX &&
            rect.height >= SafetyLimits.MIN_BOX_SIDE_PX
    }

    private fun applyClassAgnosticNms(
        candidates: List<RawCandidate>,
        iouLimit: Float,
        maxKeep: Int
    ): List<RawCandidate> {
        if (candidates.isEmpty()) return emptyList()
        val ordered = candidates.sortedByDescending { it.confidence }
        val kept = ArrayList<RawCandidate>(minOf(ordered.size, maxKeep))

        for (item in ordered) {
            var overlaps = false
            for (chosen in kept) {
                if (item.rect.iou(chosen.rect) > iouLimit) {
                    overlaps = true
                    break
                }
            }
            if (!overlaps) {
                kept.add(item)
                if (kept.size >= maxKeep) break
            }
        }
        return kept
    }

    private fun sortReadingOrder(
        boxes: List<RawCandidate>,
        direction: ReadingDirection
    ): List<DetectedBox> {
        if (boxes.isEmpty()) return emptyList()
        val avgHeight = boxes.map { it.rect.height }.average().toFloat().coerceAtLeast(24f)
        val bandTolerance = avgHeight * 0.65f

        val topSorted = boxes.sortedWith(
            compareBy<RawCandidate> { it.rect.centerY }.thenBy { it.rect.top }
        )
        val rows = ArrayList<MutableList<RawCandidate>>()

        for (box in topSorted) {
            var bestRow: MutableList<RawCandidate>? = null
            var bestDist = Float.MAX_VALUE
            for (row in rows) {
                val rowCenterY = row.map { it.rect.centerY }.average().toFloat()
                val dist = abs(rowCenterY - box.rect.centerY)
                val minBoxH = row.minOf { it.rect.height }.coerceAtMost(box.rect.height).coerceAtLeast(1)
                val rowTop = row.minOf { it.rect.top }
                val rowBottom = row.maxOf { it.rect.bottom }
                val overlapY = (minOf(rowBottom, box.rect.bottom) - maxOf(rowTop, box.rect.top)).coerceAtLeast(0)
                val samePanelRow = dist <= bandTolerance || overlapY >= minBoxH * 0.45f
                if (samePanelRow && dist < bestDist) {
                    bestDist = dist
                    bestRow = row
                }
            }
            if (bestRow != null) {
                bestRow.add(box)
            } else {
                rows.add(mutableListOf(box))
            }
        }

        // Pastikan baris diurutkan dari atas ke bawah berdasarkan rata-rata centerY baris
        val orderedRows = rows.sortedWith(
            compareBy<MutableList<RawCandidate>> { row -> row.map { it.rect.centerY }.average() }
                .thenBy { row -> row.minOf { it.rect.top } }
        )

        val ordered = ArrayList<DetectedBox>(boxes.size)
        var nextId = 1
        for (row in orderedRows) {
            val sortedRow = when (direction) {
                ReadingDirection.RTL_MANGA -> row.sortedWith(
                    compareByDescending<RawCandidate> { it.rect.centerX }.thenBy { it.rect.top }
                )
                ReadingDirection.LTR_COMIC -> row.sortedWith(
                    compareBy<RawCandidate> { it.rect.centerX }.thenBy { it.rect.top }
                )
            }
            for (item in sortedRow) {
                ordered.add(
                    DetectedBox(
                        id = nextId++,
                        rect = item.rect,
                        confidence = item.confidence,
                        classId = item.classId
                    )
                )
            }
        }
        return ordered
    }

    private fun parseRtDetrOutputs(
        results: OrtSession.Result,
        letterbox: LetterboxFrame,
        confThreshold: Float
    ): List<RawCandidate> {
        var labelsTensor: OnnxTensor? = null
        var boxesTensor: OnnxTensor? = null
        var scoresTensor: OnnxTensor? = null

        for (entry in results) {
            val tensor = entry.value as? OnnxTensor ?: continue
            val name = entry.key.lowercase()
            when {
                name.contains("label") -> labelsTensor = tensor
                name.contains("box") -> boxesTensor = tensor
                name.contains("score") -> scoresTensor = tensor
            }
        }

        if (labelsTensor == null) labelsTensor = results.get(0) as? OnnxTensor
        if (boxesTensor == null) boxesTensor = results.get(1) as? OnnxTensor
        if (scoresTensor == null) scoresTensor = results.get(2) as? OnnxTensor
        if (labelsTensor == null || boxesTensor == null || scoresTensor == null) return emptyList()

        val labelsLongBuffer = labelsTensor.longBuffer
        val labelsIntBuffer = if (labelsLongBuffer == null) labelsTensor.intBuffer else null
        val scoresData = extractFloatData(scoresTensor)
        val boxesData = extractFloatData(boxesTensor)

        val count = minOf(scoresData.size, boxesData.size / 4)
        var peakCoord = 0f
        for (i in 0 until minOf(count * 4, boxesData.size)) {
            peakCoord = max(peakCoord, boxesData[i])
        }
        val normalizedCoords = peakCoord in 0.001f..1.5f

        val out = ArrayList<RawCandidate>()
        val minScore = max(confThreshold, 0.45f)
        for (i in 0 until count) {
            val score = scoresData[i]
            if (score < minScore) continue
            val classId = when {
                labelsLongBuffer != null && i < labelsLongBuffer.remaining() ->
                    labelsLongBuffer.get(labelsLongBuffer.position() + i).toInt()
                labelsIntBuffer != null && i < labelsIntBuffer.remaining() ->
                    labelsIntBuffer.get(labelsIntBuffer.position() + i)
                else -> -1
            }
            // Pada detector-v4-s_int8.onnx: 0 = bubble (outline balon kosong), 1 = text_bubble, 2 = text_free
            if (classId == 0) continue

            val base = i * 4
            val x1 = boxesData[base] * (if (normalizedCoords) inputWidth else 1)
            val y1 = boxesData[base + 1] * (if (normalizedCoords) inputHeight else 1)
            val x2 = boxesData[base + 2] * (if (normalizedCoords) inputWidth else 1)
            val y2 = boxesData[base + 3] * (if (normalizedCoords) inputHeight else 1)

            val rect = letterbox.mapBoxToOriginal(
                left = x1,
                top = y1,
                right = x2,
                bottom = y2
            )
            if (isValidBox(rect)) {
                out.add(RawCandidate(rect, score, if (classId >= 0) classId else 1))
            }
        }
        return out
    }
    private data class RawCandidate(
        val rect: BoxRect,
        val confidence: Float,
        val classId: Int
    )
}

package com.app.manga.onnx

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import com.app.manga.image.ImagePreprocessor
import com.app.manga.model.DetectedBox
import com.app.manga.model.OcrSegment
import com.app.manga.model.SafetyLimits
import org.json.JSONArray
import org.json.JSONObject
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Mesin OCR 1 bahasa berbasis ONNX Runtime Android dengan file vocab/tokenizer eksternal.
 * Hanya satu bahasa yang dimuat sesuai pilihan user.
 * WAJIB ditutup (close) sebelum LocalLlmEngine (.gguf) dimuat ke RAM.
 */
class OnnxOcrEngine(
    modelFile: File,
    vocabFile: File,
    threadCount: Int = SafetyLimits.LLM_THREADS
) : Closeable {

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessionOptions: OrtSession.SessionOptions
    private var session: OrtSession?
    private val inputNodeName: String
    private val expectedChannels: Int
    private val targetHeight: Int
    private val maxTargetWidth: Int
    private val hasDynamicWidth: Boolean
    private val vocabulary: List<String>

    init {
        if (!modelFile.exists() || modelFile.length() == 0L) {
            throw IOException("File model OCR .onnx tidak ditemukan atau kosong.")
        }
        if (!vocabFile.exists() || vocabFile.length() == 0L) {
            throw IOException("File vocab/tokenizer OCR tidak ditemukan atau kosong.")
        }

        vocabulary = parseVocabularyFile(vocabFile)
        if (vocabulary.isEmpty()) {
            throw IOException("Isi file vocab/tokenizer OCR kosong atau formatnya tidak dikenali.")
        }

        val safeThreads = threadCount.coerceIn(1, SafetyLimits.LLM_THREADS)
        sessionOptions = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(safeThreads)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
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
        inputNodeName = createdSession.inputNames.firstOrNull()
            ?: run {
                close()
                throw IOException("Model OCR ONNX tidak memiliki node input.")
            }

        val tensorInfo = createdSession.inputInfo[inputNodeName]?.info as? TensorInfo
        val shape = tensorInfo?.shape
        expectedChannels = if (shape != null && shape.size == 4 && shape[1] == 1L) 1 else 3
        targetHeight = if (shape != null && shape.size == 4 && shape[2] in 16L..128L) {
            shape[2].toInt()
        } else {
            SafetyLimits.OCR_TARGET_HEIGHT_PX
        }
        val staticWidth = if (shape != null && shape.size == 4 && shape[3] in 64L..1280L) {
            shape[3].toInt()
        } else {
            null
        }
        hasDynamicWidth = staticWidth == null
        maxTargetWidth = staticWidth ?: SafetyLimits.OCR_MAX_WIDTH_PX
    }

    fun readAllRegions(
        pageBitmap: Bitmap,
        boxes: List<DetectedBox>,
        onBoxProcessed: (done: Int, total: Int) -> Unit = { _, _ -> }
    ): List<OcrSegment> {
        val activeSession = session ?: throw IllegalStateException("OnnxOcrEngine sudah ditutup.")
        val segments = ArrayList<OcrSegment>(boxes.size)

        boxes.forEachIndexed { index, box ->
            val crop = ImagePreprocessor.sliceTextRegion(
                page = pageBitmap,
                box = box.rect,
                padPx = SafetyLimits.CROP_PADDING_PX
            )
            val result = try {
                if (crop.height > crop.width * 1.5f) {
                    val rotated = rotate90CounterClockwise(crop)
                    try {
                        recognizeSingleCrop(activeSession, rotated)
                    } finally {
                        if (rotated !== crop) {
                            ImagePreprocessor.releaseBitmap(rotated)
                        }
                    }
                } else {
                    val lineBitmaps = splitIntoHorizontalLines(crop)
                    if (lineBitmaps.size <= 1) {
                        recognizeSingleCrop(activeSession, crop)
                    } else {
                        val rawLineTexts = ArrayList<String>(lineBitmaps.size)
                        val lineTexts = ArrayList<String>(lineBitmaps.size)
                        var confSum = 0f
                        var validCount = 0
                        for (lineBmp in lineBitmaps) {
                            try {
                                val lineRes = recognizeSingleCrop(activeSession, lineBmp)
                                if (lineRes.text.isNotEmpty()) {
                                    rawLineTexts.add(lineRes.text)
                                }
                                val t = normalizeOcrText(lineRes.text)
                                if (t.isNotEmpty()) {
                                    lineTexts.add(t)
                                    confSum += lineRes.confidence
                                    validCount++
                                }
                            } finally {
                                if (lineBmp !== crop) {
                                    ImagePreprocessor.releaseBitmap(lineBmp)
                                }
                            }
                        }
                        val avgConf = if (validCount > 0) confSum / validCount else 0f
                        DecodedLine(
                            text = lineTexts.joinToString(" "),
                            confidence = avgConf,
                            rawText = rawLineTexts.joinToString("\n")
                        )
                    }
                }
            } finally {
                ImagePreprocessor.releaseBitmap(crop)
            }

            val cleanedText = normalizeOcrText(result.text)
            if (cleanedText.isNotEmpty()) {
                segments.add(
                    OcrSegment(
                        id = box.id,
                        rect = box.rect,
                        confidence = result.confidence,
                        sourceText = cleanedText,
                        rawText = result.rawText
                    )
                )
            }
            onBoxProcessed(index + 1, boxes.size)
        }

        return segments
    }

    private fun rotate90CounterClockwise(source: Bitmap): Bitmap {
        // Sama seperti np.rot90() pada PaddleOCR: teks vertikal atas-ke-bawah menjadi kiri-ke-kanan
        val matrix = Matrix().apply { postRotate(-90f) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }
   private fun splitIntoHorizontalLines(crop: Bitmap): List<Bitmap> {
        val w = crop.width
        val h = crop.height
        // Kalau gambar sudah pendek (1 baris), langsung kembalikan utuh
        if (h < 48 || w < 24) return listOf(crop)

        val pixels = IntArray(w * h)
        crop.getPixels(pixels, 0, w, 0, 0, w, h)

        // Hitung berapa banyak piksel gelap (tinta huruf) di setiap baris horizontal
        val darkCounts = IntArray(h)
        var maxDark = 0
        for (y in 0 until h) {
            var count = 0
            val rowOffset = y * w
            for (x in 0 until w) {
                val p = pixels[rowOffset + x]
                val lum = (0.299f * ((p shr 16) and 0xFF) +
                    0.587f * ((p shr 8) and 0xFF) +
                    0.114f * (p and 0xFF))
                if (lum < 150f) count++
            }
            darkCounts[y] = count
            if (count > maxDark) maxDark = count
        }

        if (maxDark < 3) return listOf(crop)

        val threshold = max(2, (maxDark * 0.08f).roundToInt())
        val bands = ArrayList<IntRange>()
        var inBand = false
        var startY = 0
        for (y in 0 until h) {
            val isTextRow = darkCounts[y] >= threshold
            if (isTextRow && !inBand) {
                inBand = true
                startY = y
            } else if (!isTextRow && inBand) {
                inBand = false
                if (y - startY >= 8) {
                    bands.add(startY until y)
                }
            }
        }
        if (inBand && h - startY >= 8) {
            bands.add(startY until h)
        }

        if (bands.size <= 1) return listOf(crop)

        val padY = 4
        return bands.map { range ->
            val top = (range.first - padY).coerceAtLeast(0)
            val bottom = (range.last + 1 + padY).coerceAtMost(h)
            Bitmap.createBitmap(crop, 0, top, w, (bottom - top).coerceAtLeast(1))
        }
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
    }

    private fun recognizeSingleCrop(
        activeSession: OrtSession,
        cropBitmap: Bitmap
    ): DecodedLine {
        val prepared = resizeForRecognizer(cropBitmap)
        val buffer = try {
            encodeCropToTensorBuffer(
                bitmap = prepared.bitmap,
                validWidth = prepared.validWidth
            )
        } finally {
            if (prepared.bitmap !== cropBitmap) {
                ImagePreprocessor.releaseBitmap(prepared.bitmap)
            }
        }

        val inputShape = longArrayOf(
            1L,
            expectedChannels.toLong(),
            targetHeight.toLong(),
            prepared.tensorWidth.toLong()
        )

        return OnnxTensor.createTensor(ortEnv, buffer, inputShape).use { tensor ->
            activeSession.run(mapOf(inputNodeName to tensor)).use { outputs ->
                val outTensor = outputs.firstOrNull()?.value as? OnnxTensor
                    ?: throw IOException("Model OCR tidak mengembalikan tensor keluaran.")
                decodeCtcOutput(outTensor)
            }
        }
    }

    private fun resizeForRecognizer(crop: Bitmap): PreparedCrop {
        val aspect = crop.width.toFloat() / max(1, crop.height).toFloat()
        val desiredW = (targetHeight * aspect).roundToInt().coerceIn(1, maxTargetWidth)
        val tensorW = if (hasDynamicWidth) desiredW.coerceAtLeast(8) else maxTargetWidth

        val canvasBitmap = Bitmap.createBitmap(tensorW, targetHeight, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBitmap)
        canvas.drawColor(Color.WHITE)

        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        val srcRect = Rect(0, 0, crop.width, crop.height)
        val dstRect = Rect(0, 0, desiredW, targetHeight)
        canvas.drawBitmap(crop, srcRect, dstRect, paint)
        return PreparedCrop(
            bitmap = canvasBitmap,
            validWidth = desiredW,
            tensorWidth = tensorW
        )
    }

    private fun encodeCropToTensorBuffer(
        bitmap: Bitmap,
        validWidth: Int
    ): FloatBuffer {
        val width = bitmap.width
        val height = bitmap.height
        val count = width * height
        val pixels = IntArray(count)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)

        // FloatBuffer.allocate diinisialisasi 0.0f sehingga area padding kanan otomatis 0.0f (standar PP-OCRv5)
        val buffer = FloatBuffer.allocate(expectedChannels * count)
        val copyW = validWidth.coerceIn(0, width)
        if (expectedChannels == 1) {
            for (y in 0 until height) {
                val rowOffset = y * width
                for (x in 0 until copyW) {
                    val i = rowOffset + x
                    val p = pixels[i]
                    val r = (p shr 16) and 0xFF
                    val g = (p shr 8) and 0xFF
                    val b = p and 0xFF
                    val gray = (0.299f * r + 0.587f * g + 0.114f * b) / 255.0f
                    buffer.put(i, (gray - 0.5f) / 0.5f)
                }
            }
        } else {
            val gOffset = count
            val rOffset = count * 2
            // Kanal BGR dinormalisasi ke [-1, 1] dengan rumus (pixel / 255f - 0.5f) / 0.5f
            for (y in 0 until height) {
                val rowOffset = y * width
                for (x in 0 until copyW) {
                    val i = rowOffset + x
                    val p = pixels[i]
                    val r = ((p shr 16) and 0xFF) / 255.0f
                    val g = ((p shr 8) and 0xFF) / 255.0f
                    val b = (p and 0xFF) / 255.0f
                    buffer.put(i, (b - 0.5f) / 0.5f)
                    buffer.put(gOffset + i, (g - 0.5f) / 0.5f)
                    buffer.put(rOffset + i, (r - 0.5f) / 0.5f)
                }
            }
        }

        buffer.rewind()
        return buffer
    }

    private fun decodeCtcOutput(tensor: OnnxTensor): DecodedLine {
        val shape = tensor.info.shape
        val fb = tensor.floatBuffer ?: return DecodedLine("", 0f)
        val data = FloatArray(fb.remaining())
        fb.get(data)
        if (data.isEmpty() || shape.size != 3) return DecodedLine("", 0f)

        val d0 = shape[0].toInt()
        val d1 = shape[1].toInt()
        val d2 = shape[2].toInt()

        // Mendukung layout [1, T, V] maupun [T, 1, V]
        val timeSteps: Int
        val vocabSize: Int
        if (d0 == 1) {
            timeSteps = d1
            vocabSize = d2
        } else if (d1 == 1) {
            timeSteps = d0
            vocabSize = d2
        } else {
            return DecodedLine("", 0f)
        }

        // Pada CTC PP-OCRv5: indeks 0 adalah blank token, karakter kamus dimulai dari indeks 1
        val blankShift = 1
        val extraSpaceIndex = if (vocabSize == vocabulary.size + 2) vocabSize - 1 else -1

        // 1. Gabungkan token berulang berurutan terlebih dahulu sebelum membuang blank
        val collapsedIndices = ArrayList<Int>(timeSteps)
        val collapsedProbs = ArrayList<Float>(timeSteps)
        var prevIndex = -1

        for (t in 0 until timeSteps) {
            val rowStart = t * vocabSize
            if (rowStart + vocabSize > data.size) break

            var maxIdx = 0
            var maxVal = data[rowStart]
            var minVal = maxVal
            for (v in 1 until vocabSize) {
                val cur = data[rowStart + v]
                if (cur > maxVal) {
                    maxVal = cur
                    maxIdx = v
                }
                if (cur < minVal) {
                    minVal = cur
                }
            }

            if (maxIdx != prevIndex) {
                val prob = if (minVal >= 0f && maxVal <= 1.001f) {
                    maxVal.coerceIn(0f, 1f)
                } else {
                    computeTopSoftmaxProbability(data, rowStart, vocabSize, maxVal)
                }
                collapsedIndices.add(maxIdx)
                collapsedProbs.add(prob)
                prevIndex = maxIdx
            }
        }

        // 2. Buang blank token (indeks 0) lalu petakan indeks >= 1 ke kamus (indeks - 1)
        val builder = StringBuilder()
        var confSum = 0f
        var keptTokens = 0

        for (i in collapsedIndices.indices) {
            val tokenIdx = collapsedIndices[i]
            if (tokenIdx == 0) continue

            val tokenText = when {
                tokenIdx == extraSpaceIndex -> " "
                tokenIdx - blankShift in vocabulary.indices -> vocabulary[tokenIdx - blankShift]
                else -> ""
            }
            if (tokenText.isNotEmpty()) {
                builder.append(tokenText)
                confSum += collapsedProbs[i]
                keptTokens++
            }
        }

        val rawText = builder.toString()
        val avgConf = if (keptTokens > 0) confSum / keptTokens else 0f
        return DecodedLine(text = rawText, confidence = avgConf, rawText = rawText)
    }

    private fun computeTopSoftmaxProbability(
        row: FloatArray,
        offset: Int,
        length: Int,
        maxVal: Float
    ): Float {
        var denom = 0.0
        for (i in 0 until length) {
            denom += exp((row[offset + i] - maxVal).toDouble())
        }
        return if (denom <= 0.0) 0f else (1.0 / denom).toFloat().coerceIn(0f, 1f)
    }

    private fun normalizeOcrText(raw: String): String {
        return raw
            .replace("\r", " ")
            .replace("\n", " ")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    private fun parseVocabularyFile(file: File): List<String> {
        val ext = file.extension.lowercase()
        val content = file.readText(Charsets.UTF_8).removePrefix("\uFEFF")
        if (content.isBlank()) return emptyList()

        if (ext == "json") {
            val trimmed = content.trim()
            if (trimmed.startsWith("[")) {
                val arr = JSONArray(trimmed)
                val out = ArrayList<String>(arr.length())
                for (i in 0 until arr.length()) {
                    out.add(arr.optString(i, ""))
                }
                return out
            }
            if (trimmed.startsWith("{")) {
                val obj = JSONObject(trimmed)
                // Dukungan format HuggingFace tokenizer.json (model.vocab)
                val modelObj = obj.optJSONObject("model")
                val vocabObj = modelObj?.optJSONObject("vocab") ?: obj
                val pairs = ArrayList<Pair<Int, String>>(vocabObj.length())
                val keys = vocabObj.keys()
                while (keys.hasNext()) {
                    val token = keys.next()
                    val idx = vocabObj.optInt(token, -1)
                    if (idx >= 0) {
                        pairs.add(idx to token)
                    }
                }
                if (pairs.isNotEmpty()) {
                    val maxId = pairs.maxOf { it.first }
                    val table = MutableList(min(maxId + 1, 200_000)) { "" }
                    for ((idx, tok) in pairs) {
                        if (idx in table.indices) {
                            table[idx] = tok
                        }
                    }
                    return table
                }
            }
        }

        return content.lineSequence()
            .map { it.replace("\r", "") }
            .toList()
            .dropLastWhile { it.isEmpty() }
    }

    private data class PreparedCrop(
        val bitmap: Bitmap,
        val validWidth: Int,
        val tensorWidth: Int
    )

    private data class DecodedLine(
        val text: String,
        val confidence: Float,
        val rawText: String = text
    )
}

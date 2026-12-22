package com.app.manga.model

import kotlin.math.max
import kotlin.math.min

/**
 * Konstanta batas aman memori dan inferensi untuk perangkat RAM 4 GB (arm64-v8a).
 * Nilai-nilai ini dikunci agar ONNX Runtime dan llama.cpp tidak menyebabkan OOM.
 */
object SafetyLimits {
    const val MAX_IMAGE_SIDE_PX: Int = 1280
    const val LLM_CONTEXT_SIZE: Int = 1024
    const val LLM_THREADS: Int = 4
    const val LLM_TEMPERATURE: Float = 0.15f
    const val LLM_MAX_TEMPERATURE: Float = 0.2f
    const val LLM_REPEAT_PENALTY: Float = 1.1f
    const val LLM_MAX_NEW_TOKENS: Int = 512

    const val DETECTOR_INPUT_SIZE: Int = 640
    const val DETECTOR_CONF_THRESHOLD: Float = 0.15f
    const val DETECTOR_IOU_THRESHOLD: Float = 0.45f
    const val MAX_DETECTED_BOXES: Int = 40

    const val OCR_TARGET_HEIGHT_PX: Int = 48
    const val OCR_MAX_WIDTH_PX: Int = 960
    const val MIN_BOX_SIDE_PX: Int = 8
    const val CROP_PADDING_PX: Int = 8

    const val CLEAN_MASK_DILATION_PX: Int = 3
    const val CLEAN_BORDER_SAMPLE_PX: Int = 6

    const val STORAGE_SAFETY_MARGIN_BYTES: Long = 64L * 1024L * 1024L
}

enum class ReadingDirection(val label: String) {
    RTL_MANGA("Kanan ke Kiri (Manga)"),
    LTR_COMIC("Kiri ke Kanan (Komik/Manhwa)")
}

enum class OcrLanguage(val code: String, val displayName: String) {
    JAPANESE("ja", "Jepang"),
    ENGLISH("en", "Inggris"),
    KOREAN("ko", "Korea"),
    CHINESE_SIMPLIFIED("zh-Hans", "Mandarin (Sederhana)"),
    CHINESE_TRADITIONAL("zh-Hant", "Mandarin (Tradisional)")
}

enum class TargetLanguage(val code: String, val displayName: String, val promptName: String) {
    INDONESIAN("id", "Bahasa Indonesia", "Indonesian"),
    ENGLISH("en", "English", "English")
}

enum class ImportedModelKind(
    val subDir: String,
    val canonicalFileName: String,
    val allowedExtensions: Set<String>,
    val isRequired: Boolean,
    val displayName: String,
    val helperHint: String
) {
    DETECTOR_ONNX(
        subDir = "detector",
        canonicalFileName = "detector.onnx",
        allowedExtensions = setOf("onnx"),
        isRequired = true,
        displayName = "Model Deteksi Teks (.onnx)",
        helperHint = "comic-text-detector / YOLOv8n INT8"
    ),
    OCR_ONNX(
        subDir = "ocr",
        canonicalFileName = "ocr.onnx",
        allowedExtensions = setOf("onnx"),
        isRequired = true,
        displayName = "Model OCR 1 Bahasa (.onnx)",
        helperHint = "Model OCR sesuai bahasa sumber pilihan"
    ),
    OCR_VOCAB(
        subDir = "ocr",
        canonicalFileName = "vocab.txt",
        allowedExtensions = setOf("txt", "json"),
        isRequired = true,
        displayName = "File Vocab / Tokenizer OCR",
        helperHint = "keys.txt / dict.txt / vocab.json eksternal"
    ),
    LLM_GGUF(
        subDir = "llm",
        canonicalFileName = "translator.gguf",
        allowedExtensions = setOf("gguf"),
        isRequired = true,
        displayName = "Model LLM Lokal (.gguf)",
        helperHint = "Q4_K_M / Q3_K_M (misal Qwen2.5-1.5B)"
    ),
    COMIC_FONT(
        subDir = "font",
        canonicalFileName = "comic_font.ttf",
        allowedExtensions = setOf("ttf", "otf"),
        isRequired = false,
        displayName = "Font Komik Opsional (.ttf/.otf)",
        helperHint = "Opsional untuk render dialog lebih natural"
    )
}

data class ModelFileInfo(
    val kind: ImportedModelKind,
    val originalFileName: String,
    val absolutePath: String,
    val sizeBytes: Long,
    val lastModifiedMs: Long
) {
    val extension: String
        get() = originalFileName.substringAfterLast('.', "").lowercase()
}

data class ModelRegistryState(
    val installedModels: Map<ImportedModelKind, ModelFileInfo> = emptyMap()
) {
    val missingRequired: List<ImportedModelKind>
        get() = ImportedModelKind.entries.filter { it.isRequired && !installedModels.containsKey(it) }

    val isReadyForPipeline: Boolean
        get() = missingRequired.isEmpty()

    val totalSizeBytes: Long
        get() = installedModels.values.sumOf { it.sizeBytes }
}

data class BoxRect(
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int
) {
    val width: Int
        get() = max(0, right - left)

    val height: Int
        get() = max(0, bottom - top)

    val area: Int
        get() = width * height

    val centerX: Float
        get() = (left + right) * 0.5f

    val centerY: Float
        get() = (top + bottom) * 0.5f

    fun clamp(maxWidth: Int, maxHeight: Int): BoxRect {
        val safeLeft = left.coerceIn(0, max(0, maxWidth - 1))
        val safeTop = top.coerceIn(0, max(0, maxHeight - 1))
        val safeRight = right.coerceIn(safeLeft, max(0, maxWidth))
        val safeBottom = bottom.coerceIn(safeTop, max(0, maxHeight))
        return BoxRect(safeLeft, safeTop, safeRight, safeBottom)
    }

    fun expand(paddingPx: Int, maxWidth: Int, maxHeight: Int): BoxRect {
        return BoxRect(
            left = left - paddingPx,
            top = top - paddingPx,
            right = right + paddingPx,
            bottom = bottom + paddingPx
        ).clamp(maxWidth, maxHeight)
    }

    fun iou(other: BoxRect): Float {
        val interLeft = max(left, other.left)
        val interTop = max(top, other.top)
        val interRight = min(right, other.right)
        val interBottom = min(bottom, other.bottom)
        val interW = max(0, interRight - interLeft)
        val interH = max(0, interBottom - interTop)
        val interArea = interW.toFloat() * interH.toFloat()
        if (interArea <= 0f) return 0f
        val unionArea = area.toFloat() + other.area.toFloat() - interArea
        return if (unionArea <= 0f) 0f else interArea / unionArea
    }
}

data class DetectedBox(
    val id: Int,
    val rect: BoxRect,
    val confidence: Float,
    val classId: Int
)

data class OcrSegment(
    val id: Int,
    val rect: BoxRect,
    val confidence: Float,
    val sourceText: String,
    val rawText: String = sourceText
)

data class TranslatedSegment(
    val id: Int,
    val rect: BoxRect,
    val sourceText: String,
    val translatedText: String,
    val rawOcrText: String = sourceText,
    val rawLlmOutput: String = translatedText
)

data class PipelineConfig(
    val ocrLanguage: OcrLanguage = OcrLanguage.JAPANESE,
    val targetLanguage: TargetLanguage = TargetLanguage.INDONESIAN,
    val readingDirection: ReadingDirection = ReadingDirection.RTL_MANGA,
    val maxImageSidePx: Int = SafetyLimits.MAX_IMAGE_SIDE_PX,
    val llmContextSize: Int = SafetyLimits.LLM_CONTEXT_SIZE,
    val llmThreads: Int = SafetyLimits.LLM_THREADS,
    val llmTemperature: Float = SafetyLimits.LLM_TEMPERATURE,
    val llmRepeatPenalty: Float = SafetyLimits.LLM_REPEAT_PENALTY,
    val llmMaxNewTokens: Int = SafetyLimits.LLM_MAX_NEW_TOKENS,
    val detectorConfThreshold: Float = SafetyLimits.DETECTOR_CONF_THRESHOLD,
    val detectorIouThreshold: Float = SafetyLimits.DETECTOR_IOU_THRESHOLD,
    val maskDilationPx: Int = SafetyLimits.CLEAN_MASK_DILATION_PX,
    val borderSamplePx: Int = SafetyLimits.CLEAN_BORDER_SAMPLE_PX
) {
    init {
        require(maxImageSidePx in 320..SafetyLimits.MAX_IMAGE_SIDE_PX) {
            "maxImageSidePx harus di antara 320 dan ${SafetyLimits.MAX_IMAGE_SIDE_PX}"
        }
        require(llmContextSize in 256..SafetyLimits.LLM_CONTEXT_SIZE) {
            "llmContextSize tidak boleh melebihi ${SafetyLimits.LLM_CONTEXT_SIZE}"
        }
        require(llmThreads in 1..SafetyLimits.LLM_THREADS) {
            "llmThreads harus di antara 1 dan ${SafetyLimits.LLM_THREADS}"
        }
        require(llmTemperature in 0.0f..SafetyLimits.LLM_MAX_TEMPERATURE) {
            "llmTemperature dikunci maksimal ${SafetyLimits.LLM_MAX_TEMPERATURE}"
        }
        require(llmRepeatPenalty in 1.0f..1.5f) {
            "llmRepeatPenalty harus di antara 1.0 dan 1.5"
        }
        require(maskDilationPx in 0..10) {
            "maskDilationPx harus di antara 0 dan 10"
        }
        require(borderSamplePx in 2..16) {
            "borderSamplePx harus di antara 2 dan 16"
        }
    }
}

enum class PipelineStage(val stepIndex: Int, val label: String) {
    IDLE(0, "Siap"),
    LOADING_IMAGE(1, "Memuat & memperkecil gambar"),
    DETECTING(2, "Mendeteksi balon teks (ONNX)"),
    OCR_READING(3, "Membaca teks asli (OCR ONNX)"),
    TRANSLATING(4, "Menerjemahkan dialog (LLM lokal)"),
    CLEANING_AND_RENDERING(5, "Menghapus teks & merender ulang"),
    COMPLETED(6, "Selesai"),
    ERROR(0, "Gagal")
}

data class PipelineProgress(
    val stage: PipelineStage,
    val message: String,
    val detail: String = "",
    val fraction: Float = 0f
) {
    companion object {
        const val TOTAL_ACTIVE_STEPS: Int = 5
    }
}

data class PipelineOutput(
    val previewFilePath: String,
    val imageWidth: Int,
    val imageHeight: Int,
    val segments: List<TranslatedSegment>,
    val elapsedMs: Long,
    val usedCustomFont: Boolean,
    val diagnosticLog: String = ""
)

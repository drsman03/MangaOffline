package com.app.manga.llm

import com.app.manga.model.OcrLanguage
import com.app.manga.model.OcrSegment
import com.app.manga.model.SafetyLimits
import com.app.manga.model.TargetLanguage
import com.app.manga.model.TranslatedSegment
import java.io.Closeable
import java.io.File
import java.io.IOException
import kotlin.math.ceil

/**
 * Pembungkus Kotlin untuk penerjemahan batch menggunakan llama.cpp via JNI.
 * Semua batas keamanan dikunci: n_ctx <= 1024, n_threads <= 4, temperature <= 0.2.
 * WAJIB dibuat SETELAH semua sesi ONNX Runtime ditutup, dan WAJIB di-close()
 * sebelum tahap Clean & Render dimulai.
 */
class LocalLlmEngine(
    ggufModelFile: File,
    contextSize: Int = SafetyLimits.LLM_CONTEXT_SIZE,
    threadCount: Int = SafetyLimits.LLM_THREADS,
    private val temperature: Float = SafetyLimits.LLM_TEMPERATURE,
    private val repeatPenalty: Float = SafetyLimits.LLM_REPEAT_PENALTY,
    private val maxNewTokens: Int = SafetyLimits.LLM_MAX_NEW_TOKENS
) : Closeable {

    private val lock = Any()
    private val lockedCtx: Int = contextSize.coerceIn(256, SafetyLimits.LLM_CONTEXT_SIZE)
    private val lockedThreads: Int = threadCount.coerceIn(1, SafetyLimits.LLM_THREADS)
    private val lockedTemp: Float = temperature.coerceIn(0.0f, SafetyLimits.LLM_MAX_TEMPERATURE)
    private val lockedRepeatPenalty: Float = repeatPenalty.coerceIn(1.0f, 1.5f)
    private val lockedMaxTokens: Int = maxNewTokens.coerceIn(64, SafetyLimits.LLM_MAX_NEW_TOKENS)

    @Volatile
    private var nativeHandle: Long = 0L

    init {
        if (!ggufModelFile.exists() || ggufModelFile.length() == 0L) {
            throw IOException("File model LLM .gguf tidak ditemukan atau kosong.")
        }
        val handle = LlamaNativeBridge.nativeLoadModel(
            modelPath = ggufModelFile.absolutePath,
            nCtx = lockedCtx,
            nThreads = lockedThreads
        )
        if (handle == 0L) {
            throw IOException(
                "Gagal memuat model GGUF di llama.cpp. Pastikan file valid (Q4_K_M/Q3_K_M) dan RAM cukup."
            )
        }
        nativeHandle = handle
    }

    fun translateAllBatched(
        segments: List<OcrSegment>,
        sourceLanguage: OcrLanguage,
        targetLanguage: TargetLanguage,
        onBatchDone: (doneSegments: Int, totalSegments: Int) -> Unit = { _, _ -> }
    ): List<TranslatedSegment> {
        if (segments.isEmpty()) return emptyList()

        val output = ArrayList<TranslatedSegment>(segments.size)
        var completed = 0

        // Terjemahkan per balon dengan prompt ChatML Qwen2.5 agar tidak tertukar/halusinasi [ID]
        for (seg in segments) {
            val rawResponse = translateSingleSegment(
                ocrText = seg.sourceText,
                sourceLanguage = sourceLanguage,
                targetLanguage = targetLanguage
            )
            val cleaned = cleanTranslationOutput(rawResponse)
            val finalTranslated = cleaned.ifEmpty { seg.sourceText }

            output.add(
                TranslatedSegment(
                    id = seg.id,
                    rect = seg.rect,
                    sourceText = seg.sourceText,
                    translatedText = finalTranslated,
                    rawOcrText = seg.rawText,
                    rawLlmOutput = rawResponse
                )
            )

            completed++
            onBatchDone(completed, segments.size)
        }

        return output
    }

    override fun close() {
        synchronized(lock) {
            val current = nativeHandle
            if (current != 0L) {
                nativeHandle = 0L
                LlamaNativeBridge.nativeUnloadModel(current)
            }
        }
    }

    private fun translateSingleSegment(
        ocrText: String,
        sourceLanguage: OcrLanguage,
        targetLanguage: TargetLanguage
    ): String {
        val handle = synchronized(lock) {
            if (nativeHandle == 0L) {
                throw IllegalStateException("LocalLlmEngine sudah di-unload dari memori.")
            }
            nativeHandle
        }

        val prompt = buildChatMlPrompt(ocrText, sourceLanguage, targetLanguage)
        val estimatedInputTokens = estimateTokenCount(prompt)
        val budgetForOutput = (lockedCtx - estimatedInputTokens - 24).coerceIn(32, lockedMaxTokens)

        return synchronized(lock) {
            if (nativeHandle == 0L) {
                throw IllegalStateException("LocalLlmEngine sudah di-unload dari memori.")
            }
            LlamaNativeBridge.nativeGenerate(
                sessionHandle = handle,
                prompt = prompt,
                maxNewTokens = budgetForOutput,
                temperature = lockedTemp,
                repeatPenalty = lockedRepeatPenalty
            )
        }
    }

    private fun buildChatMlPrompt(
        ocrText: String,
        sourceLanguage: OcrLanguage,
        targetLanguage: TargetLanguage
    ): String {
        val systemInstruction = if (targetLanguage == TargetLanguage.INDONESIAN) {
            "Terjemahkan dialog manga berikut ke bahasa Indonesia yang natural dan singkat. Keluarkan hanya hasil terjemahan."
        } else {
            "Translate the following ${sourceLanguage.displayName} manga dialogue into natural, concise ${targetLanguage.promptName}. Output only the translation."
        }
        val cleanInput = ocrText.replace('\r', ' ').replace('\n', ' ').trim()
        return buildString(256) {
            append("<|im_start|>system\n")
            append(systemInstruction)
            append("<|im_end|>\n")
            append("<|im_start|>user\n")
            append(cleanInput)
            append("<|im_end|>\n")
            append("<|im_start|>assistant\n")
        }
    }

    private fun cleanTranslationOutput(rawOutput: String): String {
        val stopMarkers = listOf("<|im_end|>", "<|endoftext|>", "<|im_start|>")
        var cut = rawOutput
        for (marker in stopMarkers) {
            val idx = cut.indexOf(marker)
            if (idx >= 0) {
                cut = cut.substring(0, idx)
            }
        }
        return cut
            .replace("\r", " ")
            .replace(Regex("[ \\t]+"), " ")
            .trim()
            .trim('"', '“', '”')
            .trim()
    }

    private fun estimateTokenCount(text: String): Int {
        var estimate = 0.0
        for (ch in text) {
            estimate += when {
                ch.code >= 0x3000 -> 1.45 // CJK / Kana / Hangul cenderung > 1 token
                ch.isWhitespace() -> 0.25
                else -> 0.35
            }
        }
        return ceil(estimate).toInt() + 12
    }
}

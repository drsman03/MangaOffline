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
    private val maxNewTokens: Int = SafetyLimits.LLM_MAX_NEW_TOKENS
) : Closeable {

    private val lock = Any()
    private val lockedCtx: Int = contextSize.coerceIn(256, SafetyLimits.LLM_CONTEXT_SIZE)
    private val lockedThreads: Int = threadCount.coerceIn(1, SafetyLimits.LLM_THREADS)
    private val lockedTemp: Float = temperature.coerceIn(0.0f, SafetyLimits.LLM_TEMPERATURE)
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

        val batches = partitionIntoSafeBatches(segments)
        val output = ArrayList<TranslatedSegment>(segments.size)
        var completed = 0

        for (batch in batches) {
            val translatedMap = translateSingleBatch(
                batch = batch,
                sourceLanguage = sourceLanguage,
                targetLanguage = targetLanguage
            )

            for (seg in batch) {
                val translated = translatedMap[seg.id]
                    ?.trim()
                    ?.takeIf { it.isNotEmpty() }
                    ?: seg.sourceText
                output.add(
                    TranslatedSegment(
                        id = seg.id,
                        rect = seg.rect,
                        sourceText = seg.sourceText,
                        translatedText = translated
                    )
                )
            }

            completed += batch.size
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

    private fun translateSingleBatch(
        batch: List<OcrSegment>,
        sourceLanguage: OcrLanguage,
        targetLanguage: TargetLanguage
    ): Map<Int, String> {
        val handle = synchronized(lock) {
            if (nativeHandle == 0L) {
                throw IllegalStateException("LocalLlmEngine sudah di-unload dari memori.")
            }
            nativeHandle
        }

        val prompt = buildBatchPrompt(batch, sourceLanguage, targetLanguage)
        val estimatedInputTokens = estimateTokenCount(prompt)
        val budgetForOutput = (lockedCtx - estimatedInputTokens - 24).coerceIn(64, lockedMaxTokens)

        val rawResponse = synchronized(lock) {
            if (nativeHandle == 0L) {
                throw IllegalStateException("LocalLlmEngine sudah di-unload dari memori.")
            }
            LlamaNativeBridge.nativeGenerate(
                sessionHandle = handle,
                prompt = prompt,
                maxNewTokens = budgetForOutput,
                temperature = lockedTemp
            )
        }

        return parseNumberedTranslations(rawResponse, batch)
    }

    private fun partitionIntoSafeBatches(segments: List<OcrSegment>): List<List<OcrSegment>> {
        // Sisakan ruang nyaman untuk system prompt + instruksi + keluaran terjemahan di dalam n_ctx = 1024
        val maxInputTokensPerBatch = (lockedCtx / 3).coerceIn(120, 320)
        val maxItemsPerBatch = 6

        val batches = ArrayList<List<OcrSegment>>()
        var current = ArrayList<OcrSegment>()
        var currentEstimate = 0

        for (seg in segments) {
            val segCost = estimateTokenCount("[${seg.id}] ${seg.sourceText}\n") + 6
            val wouldOverflow = current.isNotEmpty() &&
                (currentEstimate + segCost > maxInputTokensPerBatch || current.size >= maxItemsPerBatch)
            if (wouldOverflow) {
                batches.add(current)
                current = ArrayList()
                currentEstimate = 0
            }
            current.add(seg)
            currentEstimate += segCost
        }

        if (current.isNotEmpty()) {
            batches.add(current)
        }
        return batches
    }

    private fun buildBatchPrompt(
        batch: List<OcrSegment>,
        sourceLanguage: OcrLanguage,
        targetLanguage: TargetLanguage
    ): String {
        val sb = StringBuilder(512)
        sb.append("<|im_start|>system\n")
        sb.append("You are a concise comic translator. ")
        sb.append("Translate each numbered line from ${sourceLanguage.displayName} into natural ${targetLanguage.promptName}. ")
        sb.append("Keep the exact [ID] prefix on every line. Output only the translated lines with no notes.<|im_end|>\n")
        sb.append("<|im_start|>user\n")
        for (seg in batch) {
            val sanitized = seg.sourceText.replace('\n', ' ').trim()
            sb.append("[${seg.id}] ").append(sanitized).append('\n')
        }
        sb.append("<|im_end|>\n")
        sb.append("<|im_start|>assistant\n")
        return sb.toString()
    }

    private fun parseNumberedTranslations(
        rawOutput: String,
        expectedBatch: List<OcrSegment>
    ): Map<Int, String> {
        val cleaned = rawOutput
            .replace("<|im_end|>", "")
            .replace("<|endoftext|>", "")
            .trim()
        if (cleaned.isEmpty()) return emptyMap()

        val validIds = expectedBatch.map { it.id }.toSet()
        val parsed = LinkedHashMap<Int, String>(expectedBatch.size)
        val linePattern = Regex("^\\s*(?:\\[(\\d+)]|(\\d+)[.):])\\s*(.+?)\\s*$")

        val nonEmptyLines = cleaned.lineSequence()
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .toList()

        for (line in nonEmptyLines) {
            val match = linePattern.matchEntire(line) ?: continue
            val idStr = match.groupValues[1].ifEmpty { match.groupValues[2] }
            val id = idStr.toIntOrNull() ?: continue
            if (id in validIds) {
                val text = match.groupValues[3].trim()
                if (text.isNotEmpty()) {
                    parsed[id] = text
                }
            }
        }

        // Fallback jika model kecil mengembalikan baris polos berurutan tanpa prefix [ID]
        if (parsed.isEmpty() && nonEmptyLines.size == expectedBatch.size) {
            expectedBatch.forEachIndexed { index, seg ->
                parsed[seg.id] = nonEmptyLines[index]
            }
        } else if (parsed.isEmpty() && expectedBatch.size == 1) {
            parsed[expectedBatch.first().id] = nonEmptyLines.joinToString(" ").trim()
        }

        return parsed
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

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

class LocalLlmEngine(
    ggufModelFile: File,
    contextSize: Int = 512,
    threadCount: Int = SafetyLimits.LLM_THREADS,
    private val temperature: Float = 0.35f,
    private val repeatPenalty: Float = 1.12f,
    private val maxNewTokens: Int = SafetyLimits.LLM_MAX_NEW_TOKENS
) : Closeable {
    private val lock = Any()
    private val lockedCtx: Int = contextSize.coerceIn(256, 512)
    private val lockedThreads: Int = threadCount.coerceIn(1, SafetyLimits.LLM_THREADS)
    private val lockedTemp: Float = temperature.coerceIn(0.0f, 0.6f)
    private val lockedRepeatPenalty: Float = repeatPenalty.coerceIn(1.0f, 1.5f)
    private val lockedMaxTokens: Int = maxNewTokens.coerceIn(64, SafetyLimits.LLM_MAX_NEW_TOKENS)

    @Volatile
    private var nativeHandle: Long = 0L

    init {
        if (!ggufModelFile.exists() || ggufModelFile.length() == 0L) {
            throw IOException("File model LLM .gguf tidak ditemukan atau kosong.")
        }
        val handle = LlamaNativeBridge.nativeLoadModel(ggufModelFile.absolutePath, lockedCtx, lockedThreads)
        if (handle == 0L) throw IOException("Gagal memuat model GGUF di llama.cpp.")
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
        val chunks = buildTokenSafeChunks(segments, 4, 140)
        var completed = 0
        for (chunk in chunks) {
            val translatedItems = if (chunk.size == 1) {
                val seg = chunk.first()
                val raw = translateSingleSegment(seg.sourceText, sourceLanguage, targetLanguage)
                listOf(cleanTranslationOutput(raw).ifEmpty { seg.sourceText } to raw)
            } else {
                val rawBatch = translateChunk(chunk, sourceLanguage, targetLanguage)
                val parsed = parseNumberedBatch(rawBatch, chunk.size)
                if (parsed != null) {
                    chunk.mapIndexed { idx, seg ->
                        cleanTranslationOutput(parsed.elementAt(idx)).ifEmpty { seg.sourceText } to rawBatch
                    }
                } else {
                    chunk.map { seg ->
                        val raw = translateSingleSegment(seg.sourceText, sourceLanguage, targetLanguage)
                        cleanTranslationOutput(raw).ifEmpty { seg.sourceText } to raw
                    }
                }
            }
            chunk.forEachIndexed { idx, seg ->
                val pair = translatedItems.elementAt(idx)
                output.add(TranslatedSegment(seg.id, seg.rect, seg.sourceText, pair.first, seg.rawText, pair.second))
                completed++
                onBatchDone(completed, segments.size)
            }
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

    private fun buildTokenSafeChunks(segments: List<OcrSegment>, maxItems: Int, maxTokens: Int): List<List<OcrSegment>> {
        val result = ArrayList<List<OcrSegment>>()
        var current = ArrayList<OcrSegment>()
        var tokenSum = 0
        for (seg in segments) {
            val est = estimateTokenCount(seg.sourceText)
            if (current.isNotEmpty() && (current.size >= maxItems || tokenSum + est > maxTokens)) {
                result.add(current)
                current = ArrayList()
                tokenSum = 0
            }
            current.add(seg)
            tokenSum += est
        }
        if (current.isNotEmpty()) result.add(current)
        return result
    }

    private fun translateChunk(chunk: List<OcrSegment>, src: OcrLanguage, dst: TargetLanguage): String {
        val lines = chunk.mapIndexed { i, s -> "${i + 1}. ${s.sourceText.replace('\r', ' ').replace('\n', ' ').trim()}" }.joinToString("\n")
        val prompt = buildChatMlPrompt(lines, src, dst, true)
        val desired = (chunk.sumOf { estimateTokenCount(it.sourceText) } * 2 + chunk.size * 6).coerceIn(36, lockedMaxTokens)
        val avail = (lockedCtx - estimateTokenCount(prompt) - 16).coerceAtLeast(32)
        return runNativeGenerate(prompt, minOf(desired, avail))
    }

    private fun translateSingleSegment(ocrText: String, src: OcrLanguage, dst: TargetLanguage): String {
        val clean = ocrText.replace('\r', ' ').replace('\n', ' ').trim()
        val prompt = buildChatMlPrompt(clean, src, dst, false)
        val desired = (estimateTokenCount(clean) * 2 + 8).coerceIn(18, lockedMaxTokens)
        val avail = (lockedCtx - estimateTokenCount(prompt) - 16).coerceAtLeast(18)
        return runNativeGenerate(prompt, minOf(desired, avail))
    }

    private fun runNativeGenerate(prompt: String, maxTokens: Int): String = synchronized(lock) {
        val handle = nativeHandle
        if (handle == 0L) throw IllegalStateException("LocalLlmEngine sudah di-unload dari memori.")
        LlamaNativeBridge.nativeGenerate(handle, prompt, maxTokens, lockedTemp, lockedRepeatPenalty)
    }

    private fun buildChatMlPrompt(payload: String, src: OcrLanguage, dst: TargetLanguage, isBatch: Boolean): String {
        val sys = if (dst == TargetLanguage.INDONESIAN) {
            val fmt = if (isBatch) "Balas bernomor persis (1. ..., 2. ...) tanpa teks lain." else "Balas hanya hasil terjemahan tanpa tanda kutip."
            "Penerjemah manga ke Indonesia lisan santai & pendek. Pakai aku/kamu atau kau/aku; dilarang Anda/Saya/maka/namun/apakah/tidak dapat. Pisahkan kata Inggris OCR yang menempel (WILLDIE=WILL DIE). $fmt"
        } else {
            val fmt = if (isBatch) "Keep the exact numbered lines (1. ..., 2. ...) with no extra text." else "Output only the translation."
            "Translate ${src.displayName} manga dialogue into natural, concise ${dst.promptName}. $fmt"
        }
        return "<|im_start|>system\n$sys<|im_end|>\n<|im_start|>user\n$payload<|im_end|>\n<|im_start|>assistant\n"
    }

    private fun parseNumberedBatch(raw: String, expected: Int): List<String>? {
        val regex = Regex("^\\s*(\\d+)[.)]\\s*(.+)$")
        val map = LinkedHashMap<Int, String>()
        for (line in cutAtStopMarkers(raw).lineSequence()) {
            val m = regex.matchEntire(line) ?: continue
            val n = m.groupValues.elementAt(1).toIntOrNull() ?: continue
            val t = m.groupValues.elementAt(2).trim()
            if (n in 1..expected && t.isNotEmpty() && !map.containsKey(n)) map.put(n, t)
        }
        return if (map.size == expected) (1..expected).map { map.getValue(it) } else null
    }

    private fun cutAtStopMarkers(raw: String): String {
        var cut = raw
        for (m in listOf("<|im_end|>", "<|endoftext|>", "<|im_start|>")) {
            val i = cut.indexOf(m)
            if (i >= 0) cut = cut.substring(0, i)
        }
        return cut.trim()
    }

    private fun cleanTranslationOutput(raw: String): String =
        cutAtStopMarkers(raw).replace("\r", " ").replace(Regex("[ \\t]+"), " ").trim().trim('"', '“', '”').trim()

    private fun estimateTokenCount(text: String): Int {
        var est = 0.0
        for (ch in text) est += if (ch.code >= 0x3000) 1.45 else if (ch.isWhitespace()) 0.25 else 0.35
        return ceil(est).toInt() + 4
    }
}

package com.app.manga.pipeline

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import com.app.manga.image.ImagePreprocessor
import com.app.manga.llm.LocalLlmEngine
import com.app.manga.model.DetectedBox
import com.app.manga.model.ImportedModelKind
import com.app.manga.model.OcrSegment
import com.app.manga.model.PipelineConfig
import com.app.manga.model.PipelineOutput
import com.app.manga.model.PipelineProgress
import com.app.manga.model.PipelineStage
import com.app.manga.model.TranslatedSegment
import com.app.manga.onnx.OnnxDetectorEngine
import com.app.manga.onnx.OnnxOcrEngine
import com.app.manga.render.TextCleanerAndRenderer
import com.app.manga.storage.ModelStorageManager
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException

/**
 * Orkestrator pipeline terjemahan 100% offline dengan manajemen memori SEKUENSIAL ketat:
 * 1. Baca & resize file lokal active_page.img (maks 1280 px)
 * 2. Load Detector ONNX -> Deteksi -> close() -> hint GC
 * 3. Load OCR ONNX -> Baca teks -> close() -> hint GC
 * 4. Load LLM GGUF (llama.cpp) -> Batch Translate -> unload() -> hint GC
 * 5. Clean (mask dilation + median tepi luar) & Render (Canvas + StaticLayout) -> simpan PNG -> recycle bitmap
 *
 * Model ONNX dan GGUF tidak pernah dimuat bersamaan di RAM.
 */
class MangaTranslationPipeline(
    private val context: Context,
    private val storageManager: ModelStorageManager
) {

    suspend fun run(
        imageFile: File,
        config: PipelineConfig,
        onProgress: (PipelineProgress) -> Unit
    ): Result<PipelineOutput> = withContext(Dispatchers.Default) {
        try {
            val startedAt = SystemClock.elapsedRealtime()

            if (!imageFile.exists() || !imageFile.isFile || imageFile.length() <= 0L) {
                throw IOException("File halaman aktif (active_page.img) belum tersedia atau kosong.")
            }

            val detectorFile = storageManager.getModelFile(ImportedModelKind.DETECTOR_ONNX)
                ?: throw IOException("Model deteksi teks (.onnx) belum diimpor.")
            val ocrFile = storageManager.getModelFile(ImportedModelKind.OCR_ONNX)
                ?: throw IOException("Model OCR 1 bahasa (.onnx) belum diimpor.")
            val vocabFile = storageManager.getModelFile(ImportedModelKind.OCR_VOCAB)
                ?: throw IOException("File vocab/tokenizer OCR belum diimpor.")
            val llmFile = storageManager.getModelFile(ImportedModelKind.LLM_GGUF)
                ?: throw IOException("Model LLM lokal (.gguf) belum diimpor.")
            val optionalFontFile = storageManager.getModelFile(ImportedModelKind.COMIC_FONT)

            var workingBitmap: Bitmap? = null
            var renderedBitmap: Bitmap? = null

            try {
                // TAHAP 1: Muat dan batasi resolusi gambar dari file lokal (maks 1280 px)
                currentCoroutineContext().ensureActive()
                onProgress(
                    PipelineProgress(
                        stage = PipelineStage.LOADING_IMAGE,
                        message = "Membaca file lokal & memperkecil halaman (maks ${config.maxImageSidePx} px)...",
                        fraction = 0.08f
                    )
                )
                val decodedPage = ImagePreprocessor.decodeAndConstrainFile(
                    imageFile = imageFile,
                    maxEdgePx = config.maxImageSidePx
                )
                workingBitmap = decodedPage
                val pageWidth = decodedPage.width
                val pageHeight = decodedPage.height

                // TAHAP 2: Load Detector -> Deteksi -> close()
                currentCoroutineContext().ensureActive()
                onProgress(
                    PipelineProgress(
                        stage = PipelineStage.DETECTING,
                        message = "Memuat model detektor teks...",
                        detail = "${pageWidth}x${pageHeight} px",
                        fraction = 0.18f
                    )
                )

                val detectedBoxes: List<DetectedBox> = OnnxDetectorEngine(
                    modelFile = detectorFile,
                    threadCount = config.llmThreads
                ).use { detector ->
                    currentCoroutineContext().ensureActive()
                    onProgress(
                        PipelineProgress(
                            stage = PipelineStage.DETECTING,
                            message = "Mencari kotak & balon teks...",
                            fraction = 0.28f
                        )
                    )
                    detector.detectTextBoxes(
                        pageBitmap = decodedPage,
                        readingDirection = config.readingDirection,
                        confidenceThreshold = config.detectorConfThreshold,
                        iouThreshold = config.detectorIouThreshold
                    )
                }
                hintReleaseMemory()

                if (detectedBoxes.isEmpty()) {
                    val file = ImagePreprocessor.writePreviewPng(
                        context = context,
                        bitmap = decodedPage,
                        outputFileName = "translated_latest.png"
                    )
                    val elapsed = SystemClock.elapsedRealtime() - startedAt
                    onProgress(
                        PipelineProgress(
                            stage = PipelineStage.COMPLETED,
                            message = "Tidak ada balon teks terdeteksi.",
                            fraction = 1.0f
                        )
                    )
                    return@withContext Result.success(
                        PipelineOutput(
                            previewFilePath = file.absolutePath,
                            imageWidth = pageWidth,
                            imageHeight = pageHeight,
                            segments = emptyList(),
                            elapsedMs = elapsed,
                            usedCustomFont = false
                        )
                    )
                }

                // TAHAP 3: Load OCR -> Baca teks -> close()
                currentCoroutineContext().ensureActive()
                onProgress(
                    PipelineProgress(
                        stage = PipelineStage.OCR_READING,
                        message = "Memuat OCR (${config.ocrLanguage.displayName})...",
                        detail = "${detectedBoxes.size} area terdeteksi",
                        fraction = 0.38f
                    )
                )

                val ocrSegments: List<OcrSegment> = OnnxOcrEngine(
                    modelFile = ocrFile,
                    vocabFile = vocabFile,
                    threadCount = config.llmThreads
                ).use { ocrEngine ->
                    ocrEngine.readAllRegions(
                        pageBitmap = decodedPage,
                        boxes = detectedBoxes,
                        onBoxProcessed = { done, total ->
                            val ratio = if (total > 0) done.toFloat() / total.toFloat() else 1f
                            onProgress(
                                PipelineProgress(
                                    stage = PipelineStage.OCR_READING,
                                    message = "Membaca teks asli ($done/$total)...",
                                    fraction = 0.40f + (0.20f * ratio)
                                )
                            )
                        }
                    )
                }
                hintReleaseMemory()

                if (ocrSegments.isEmpty()) {
                    val file = ImagePreprocessor.writePreviewPng(
                        context = context,
                        bitmap = decodedPage,
                        outputFileName = "translated_latest.png"
                    )
                    val elapsed = SystemClock.elapsedRealtime() - startedAt
                    onProgress(
                        PipelineProgress(
                            stage = PipelineStage.COMPLETED,
                            message = "Teks tidak terbaca oleh model OCR yang dipilih.",
                            fraction = 1.0f
                        )
                    )
                    return@withContext Result.success(
                        PipelineOutput(
                            previewFilePath = file.absolutePath,
                            imageWidth = pageWidth,
                            imageHeight = pageHeight,
                            segments = emptyList(),
                            elapsedMs = elapsed,
                            usedCustomFont = false
                        )
                    )
                }

                // TAHAP 4: Load LLM (.gguf) -> Batch Translate -> unload()
                currentCoroutineContext().ensureActive()
                onProgress(
                    PipelineProgress(
                        stage = PipelineStage.TRANSLATING,
                        message = "Memuat LLM lokal (.gguf)...",
                        detail = "n_ctx=${config.llmContextSize}, threads=${config.llmThreads}, temp=${config.llmTemperature}",
                        fraction = 0.64f
                    )
                )

                val translatedSegments: List<TranslatedSegment> = LocalLlmEngine(
                    ggufModelFile = llmFile,
                    contextSize = config.llmContextSize,
                    threadCount = config.llmThreads,
                    temperature = config.llmTemperature,
                    maxNewTokens = config.llmMaxNewTokens
                ).use { llmEngine ->
                    llmEngine.translateAllBatched(
                        segments = ocrSegments,
                        sourceLanguage = config.ocrLanguage,
                        targetLanguage = config.targetLanguage,
                        onBatchDone = { done, total ->
                            val ratio = if (total > 0) done.toFloat() / total.toFloat() else 1f
                            onProgress(
                                PipelineProgress(
                                    stage = PipelineStage.TRANSLATING,
                                    message = "Menerjemahkan dialog ($done/$total)...",
                                    fraction = 0.66f + (0.20f * ratio)
                                )
                            )
                        }
                    )
                }
                hintReleaseMemory()

                // TAHAP 5: Clean (tanpa AI inpainting) & Render (Canvas + StaticLayout)
                currentCoroutineContext().ensureActive()
                onProgress(
                    PipelineProgress(
                        stage = PipelineStage.CLEANING_AND_RENDERING,
                        message = "Membersihkan teks asli & merender terjemahan...",
                        fraction = 0.90f
                    )
                )

                val renderOutcome = TextCleanerAndRenderer.cleanAndRenderPage(
                    sourceBitmap = decodedPage,
                    segments = translatedSegments,
                    customFontFile = optionalFontFile,
                    maskDilationPx = config.maskDilationPx,
                    borderSamplePx = config.borderSamplePx
                )
                renderedBitmap = renderOutcome.renderedBitmap

                ImagePreprocessor.releaseBitmap(workingBitmap)
                workingBitmap = null

                val savedPreview = ImagePreprocessor.writePreviewPng(
                    context = context,
                    bitmap = renderOutcome.renderedBitmap,
                    outputFileName = "translated_latest.png"
                )

                val elapsedMs = SystemClock.elapsedRealtime() - startedAt
                onProgress(
                    PipelineProgress(
                        stage = PipelineStage.COMPLETED,
                        message = "Selesai menerjemahkan ${translatedSegments.size} balon teks.",
                        detail = "${elapsedMs / 1000.0} detik",
                        fraction = 1.0f
                    )
                )

                Result.success(
                    PipelineOutput(
                        previewFilePath = savedPreview.absolutePath,
                        imageWidth = pageWidth,
                        imageHeight = pageHeight,
                        segments = translatedSegments,
                        elapsedMs = elapsedMs,
                        usedCustomFont = renderOutcome.usedCustomFont
                    )
                )
            } finally {
                ImagePreprocessor.releaseBitmap(renderedBitmap)
                ImagePreprocessor.releaseBitmap(workingBitmap)
                hintReleaseMemory()
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    private fun hintReleaseMemory() {
        System.gc()
    }
}    val ratio = if (total > 0) done.toFloat() / total.toFloat() else 1f
                            onProgress(
                                PipelineProgress(
                                    stage = PipelineStage.TRANSLATING,
                                    message = "Menerjemahkan dialog ($done/$total)...",
                                    fraction = 0.66f + (0.20f * ratio)
                                )
                            )
                        }
                    )
                }
                // LLM sudah di-unload dari native RAM sebelum pembersihan & render bitmap baru
                hintReleaseMemory()

                // TAHAP 5: Clean (tanpa AI inpainting) & Render (Canvas + StaticLayout)
                currentCoroutineContext().ensureActive()
                onProgress(
                    PipelineProgress(
                        stage = PipelineStage.CLEANING_AND_RENDERING,
                        message = "Membersihkan teks asli & merender terjemahan...",
                        fraction = 0.90f
                    )
                )

                val renderOutcome = TextCleanerAndRenderer.cleanAndRenderPage(
                    sourceBitmap = decodedPage,
                    segments = translatedSegments,
                    customFontFile = optionalFontFile,
                    maskDilationPx = config.maskDilationPx,
                    borderSamplePx = config.borderSamplePx
                )
                renderedBitmap = renderOutcome.renderedBitmap

                // Lepas bitmap sumber segera setelah salinan hasil render selesai
                ImagePreprocessor.releaseBitmap(workingBitmap)
                workingBitmap = null

                val savedPreview = ImagePreprocessor.writePreviewPng(
                    context = context,
                    bitmap = renderOutcome.renderedBitmap,
                    outputFileName = "translated_latest.png"
                )

                val elapsedMs = SystemClock.elapsedRealtime() - startedAt
                onProgress(
                    PipelineProgress(
                        stage = PipelineStage.COMPLETED,
                        message = "Selesai menerjemahkan ${translatedSegments.size} balon teks.",
                        detail = "${elapsedMs / 1000.0} detik",
                        fraction = 1.0f
                    )
                )

                PipelineOutput(
                    previewFilePath = savedPreview.absolutePath,
                    imageWidth = pageWidth,
                    imageHeight = pageHeight,
                    segments = translatedSegments,
                    elapsedMs = elapsedMs,
                    usedCustomFont = renderOutcome.usedCustomFont
                )
            } finally {
                ImagePreprocessor.releaseBitmap(renderedBitmap)
                ImagePreprocessor.releaseBitmap(workingBitmap)
                hintReleaseMemory()
            }
        }
    }

    private fun hintReleaseMemory() {
        System.gc()
    }
}

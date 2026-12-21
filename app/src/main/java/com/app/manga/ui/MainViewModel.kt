package com.app.manga.ui

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.app.manga.image.ImagePreprocessor
import com.app.manga.model.ImportedModelKind
import com.app.manga.model.ModelRegistryState
import com.app.manga.model.OcrLanguage
import com.app.manga.model.PipelineConfig
import com.app.manga.model.PipelineOutput
import com.app.manga.model.PipelineProgress
import com.app.manga.model.PipelineStage
import com.app.manga.model.ReadingDirection
import com.app.manga.model.SafetyLimits
import com.app.manga.model.TargetLanguage
import com.app.manga.pipeline.MangaTranslationPipeline
import com.app.manga.storage.ModelStorageManager
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class MainUiState(
    val registry: ModelRegistryState = ModelRegistryState(),
    val importingKind: ImportedModelKind? = null,
    val importProgressFraction: Float = 0f,
    val selectedImageUri: Uri? = null,
    val activePagePath: String? = null,
    val activePageBytes: Long = 0L,
    val isActivePageValid: Boolean = false,
    val isLoadingPreview: Boolean = false,
    val previewBitmap: Bitmap? = null,
    val previewError: String? = null,
    val ocrLanguage: OcrLanguage = OcrLanguage.JAPANESE,
    val targetLanguage: TargetLanguage = TargetLanguage.INDONESIAN,
    val readingDirection: ReadingDirection = ReadingDirection.RTL_MANGA,
    val isTranslating: Boolean = false,
    val progress: PipelineProgress = PipelineProgress(
        stage = PipelineStage.IDLE,
        message = "Impor model lokal lalu pilih halaman manga."
    ),
    val output: PipelineOutput? = null,
    val showOriginalPreview: Boolean = false,
    val statusNotice: String? = null,
    val errorBanner: String? = null
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val appContext = application.applicationContext
    private val storageManager = ModelStorageManager(appContext)
    private val pipeline = MangaTranslationPipeline(appContext, storageManager)

    private val _uiState = MutableStateFlow(MainUiState())
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    private var activeJob: Job? = null
    private var previewJob: Job? = null

    init {
        refreshModels()
    }

    fun refreshModels() {
        viewModelScope.launch {
            val state = storageManager.loadRegistryState()
            _uiState.update { it.copy(registry = state) }
        }
    }

    fun importModelFile(kind: ImportedModelKind, uri: Uri) {
        if (_uiState.value.isTranslating || _uiState.value.importingKind != null) return

        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    importingKind = kind,
                    importProgressFraction = 0f,
                    errorBanner = null,
                    statusNotice = "Menyalin ${kind.displayName} ke penyimpanan internal..."
                )
            }

            val result = storageManager.importModel(kind, uri) { copied, total ->
                val frac = if (total > 0L) (copied.toFloat() / total.toFloat()).coerceIn(0f, 1f) else 0f
                _uiState.update { it.copy(importProgressFraction = frac) }
            }

            result.onSuccess { info ->
                val updated = storageManager.loadRegistryState()
                _uiState.update {
                    it.copy(
                        registry = updated,
                        importingKind = null,
                        importProgressFraction = 0f,
                        statusNotice = "${kind.displayName} berhasil diimpor (${info.originalFileName})."
                    )
                }
            }.onFailure { err ->
                _uiState.update {
                    it.copy(
                        importingKind = null,
                        importProgressFraction = 0f,
                        errorBanner = "${err.javaClass.simpleName}: ${err.message}"
                    )
                }
            }
        }
    }

    fun deleteModel(kind: ImportedModelKind) {
        if (_uiState.value.isTranslating || _uiState.value.importingKind != null) return

        viewModelScope.launch {
            storageManager.deleteModel(kind)
            val updated = storageManager.loadRegistryState()
            _uiState.update {
                it.copy(
                    registry = updated,
                    statusNotice = "${kind.displayName} dihapus dari penyimpanan aplikasi."
                )
            }
        }
    }

    /**
     * Begitu Uri diterima dari picker, langsung salin ke cacheDir/active_page.img di Dispatchers.IO,
     * lalu decode pratinjau langsung dari file lokal tersebut.
     * Bitmap pratinjau yang masih dipakai Compose tidak pernah di-recycle secara manual.
     */
    fun onImageSelected(uri: Uri) {
        previewJob?.cancel()
        activeJob?.cancel()

        val targetFile = ImagePreprocessor.getActivePageFile(appContext)
        val tempFile = ImagePreprocessor.getActivePageTempFile(appContext)

        _uiState.update {
            it.copy(
                selectedImageUri = uri,
                activePagePath = null,
                activePageBytes = 0L,
                isActivePageValid = false,
                isLoadingPreview = true,
                previewBitmap = null,
                previewError = null,
                output = null,
                showOriginalPreview = true,
                errorBanner = null,
                statusNotice = null,
                progress = PipelineProgress(
                    stage = PipelineStage.IDLE,
                    message = "Menyalin gambar ke penyimpanan lokal..."
                )
            )
        }

        previewJob = viewModelScope.launch {
            try {
                val stagedFile = ImagePreprocessor.stageUriToActivePageFile(appContext, uri)
                val decodedPreview = ImagePreprocessor.decodeAndConstrainFile(
                    imageFile = stagedFile,
                    maxEdgePx = SafetyLimits.MAX_IMAGE_SIDE_PX
                )

                _uiState.update {
                    it.copy(
                        activePagePath = stagedFile.absolutePath,
                        activePageBytes = stagedFile.length(),
                        isActivePageValid = true,
                        isLoadingPreview = false,
                        previewBitmap = decodedPreview,
                        previewError = null,
                        showOriginalPreview = true,
                        errorBanner = null,
                        progress = PipelineProgress(
                            stage = PipelineStage.IDLE,
                            message = "Halaman siap diterjemahkan (${decodedPreview.width}x${decodedPreview.height} px)."
                        )
                    )
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                val inspectedFile = if (targetFile.exists()) targetFile else tempFile
                val diag = ImagePreprocessor.formatDiagnosticError(t, uri, inspectedFile)
                _uiState.update {
                    it.copy(
                        activePagePath = null,
                        activePageBytes = if (inspectedFile.exists()) inspectedFile.length() else 0L,
                        isActivePageValid = false,
                        isLoadingPreview = false,
                        previewBitmap = null,
                        previewError = diag,
                        errorBanner = diag,
                        progress = PipelineProgress(
                            stage = PipelineStage.ERROR,
                            message = "Gagal memuat gambar dari picker."
                        )
                    )
                }
            }
        }
    }

    fun setOcrLanguage(language: OcrLanguage) {
        _uiState.update { it.copy(ocrLanguage = language) }
    }

    fun setTargetLanguage(language: TargetLanguage) {
        _uiState.update { it.copy(targetLanguage = language) }
    }

    fun setReadingDirection(direction: ReadingDirection) {
        _uiState.update { it.copy(readingDirection = direction) }
    }

    fun togglePreviewMode(showOriginal: Boolean) {
        val snapshot = _uiState.value
        val activeFile = snapshot.activePagePath?.let { File(it) }
        val translatedFile = snapshot.output?.previewFilePath?.let { File(it) }
        val targetFile = if (showOriginal) activeFile else translatedFile

        if (targetFile == null) {
            _uiState.update {
                it.copy(
                    showOriginalPreview = showOriginal,
                    previewBitmap = null,
                    isLoadingPreview = false,
                    previewError = "File pratinjau belum tersedia."
                )
            }
            return
        }

        previewJob?.cancel()
        _uiState.update {
            it.copy(
                showOriginalPreview = showOriginal,
                isLoadingPreview = true,
                previewError = null
            )
        }

        previewJob = viewModelScope.launch {
            try {
                val bmp = ImagePreprocessor.decodeAndConstrainFile(
                    imageFile = targetFile,
                    maxEdgePx = SafetyLimits.MAX_IMAGE_SIDE_PX
                )
                _uiState.update {
                    it.copy(
                        isLoadingPreview = false,
                        previewBitmap = bmp,
                        previewError = null
                    )
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                val diag = ImagePreprocessor.formatDiagnosticError(t, snapshot.selectedImageUri, targetFile)
                _uiState.update {
                    it.copy(
                        isLoadingPreview = false,
                        previewBitmap = null,
                        previewError = diag,
                        errorBanner = diag
                    )
                }
            }
        }
    }

    fun clearNotices() {
        _uiState.update { it.copy(statusNotice = null, errorBanner = null) }
    }

    fun startTranslation() {
        val snapshot = _uiState.value
        if (snapshot.isTranslating || snapshot.importingKind != null) return

        val activeFile = snapshot.activePagePath?.let { File(it) }
            ?: ImagePreprocessor.getActivePageFile(appContext)

        if (!snapshot.isActivePageValid || !activeFile.exists() || activeFile.length() <= 0L) {
            val diag = "File gambar aktif (active_page.img) belum valid. Pilih ulang gambar terlebih dahulu."
            _uiState.update {
                it.copy(
                    errorBanner = diag,
                    previewError = it.previewError ?: diag,
                    progress = PipelineProgress(
                        stage = PipelineStage.ERROR,
                        message = "Gambar belum siap diterjemahkan."
                    )
                )
            }
            return
        }

        if (!snapshot.registry.isReadyForPipeline) {
            val missingNames = snapshot.registry.missingRequired.joinToString(", ") { it.displayName }
            _uiState.update { it.copy(errorBanner = "Model wajib belum lengkap: $missingNames") }
            return
        }

        val config = PipelineConfig(
            ocrLanguage = snapshot.ocrLanguage,
            targetLanguage = snapshot.targetLanguage,
            readingDirection = snapshot.readingDirection
        )

        activeJob = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isTranslating = true,
                    output = null,
                    showOriginalPreview = false,
                    errorBanner = null,
                    statusNotice = null,
                    progress = PipelineProgress(
                        stage = PipelineStage.LOADING_IMAGE,
                        message = "Menyiapkan pipeline offline...",
                        fraction = 0.02f
                    )
                )
            }

            try {
                val result = pipeline.run(
                    imageFile = activeFile,
                    config = config,
                    onProgress = { progress ->
                        _uiState.update { it.copy(progress = progress) }
                    }
                )

                result.onSuccess { output ->
                    val outputFile = File(output.previewFilePath)
                    val renderedPreview = try {
                        ImagePreprocessor.decodeAndConstrainFile(
                            imageFile = outputFile,
                            maxEdgePx = SafetyLimits.MAX_IMAGE_SIDE_PX
                        )
                    } catch (ce: CancellationException) {
                        throw ce
                    } catch (_: Throwable) {
                        null
                    }

                    _uiState.update {
                        it.copy(
                            isTranslating = false,
                            output = output,
                            showOriginalPreview = false,
                            isLoadingPreview = false,
                            previewBitmap = renderedPreview ?: it.previewBitmap,
                            previewError = if (renderedPreview == null) {
                                "Hasil selesai, tetapi gagal memuat pratinjau PNG: ${outputFile.absolutePath} | bytes=${outputFile.length()}"
                            } else {
                                null
                            },
                            statusNotice = "Selesai dalam ${output.elapsedMs / 1000.0} dtk (${output.segments.size} teks)."
                        )
                    }
                }.onFailure { t ->
                    val diag = ImagePreprocessor.formatDiagnosticError(t, snapshot.selectedImageUri, activeFile)
                    _uiState.update {
                        it.copy(
                            isTranslating = false,
                            progress = PipelineProgress(
                                stage = PipelineStage.ERROR,
                                message = "Terjemahan gagal dijalankan."
                            ),
                            errorBanner = diag
                        )
                    }
                }
            } catch (_: CancellationException) {
                _uiState.update {
                    it.copy(
                        isTranslating = false,
                        progress = PipelineProgress(
                            stage = PipelineStage.IDLE,
                            message = "Proses dibatalkan."
                        ),
                        statusNotice = "Terjemahan dibatalkan oleh pengguna."
                    )
                }
            } catch (t: Throwable) {
                val diag = ImagePreprocessor.formatDiagnosticError(t, snapshot.selectedImageUri, activeFile)
                _uiState.update {
                    it.copy(
                        isTranslating = false,
                        progress = PipelineProgress(
                            stage = PipelineStage.ERROR,
                            message = "Terjemahan gagal dijalankan."
                        ),
                        errorBanner = diag
                    )
                }
            } finally {
                activeJob = null
            }
        }
    }

    fun cancelTranslation() {
        activeJob?.cancel()
    }

    fun saveResultToGallery() {
        val previewPath = _uiState.value.output?.previewFilePath ?: return
        val sourceFile = File(previewPath)
        viewModelScope.launch {
            try {
                val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                val fileName = "manga_offline_$timestamp.png"
                ImagePreprocessor.exportPngToGallery(
                    context = appContext,
                    pngFile = sourceFile,
                    fileName = fileName
                )
                _uiState.update {
                    it.copy(statusNotice = "Gambar disimpan ke Galeri (Pictures/MangaOffline).")
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                val diag = ImagePreprocessor.formatDiagnosticError(t, null, sourceFile)
                _uiState.update {
                    it.copy(errorBanner = diag)
                }
            }
        }
    }

    override fun onCleared() {
        previewJob?.cancel()
        activeJob?.cancel()
        super.onCleared()
    }
}

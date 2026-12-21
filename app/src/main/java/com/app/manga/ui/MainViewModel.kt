package com.app.manga.ui

import android.app.Application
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
                        errorBanner = err.message ?: "Gagal mengimpor file model."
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

    fun onImageSelected(uri: Uri) {
        _uiState.update {
            it.copy(
                selectedImageUri = uri,
                output = null,
                showOriginalPreview = false,
                errorBanner = null,
                progress = PipelineProgress(
                    stage = PipelineStage.IDLE,
                    message = "Halaman siap diterjemahkan."
                )
            )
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
        _uiState.update { it.copy(showOriginalPreview = showOriginal) }
    }

    fun clearNotices() {
        _uiState.update { it.copy(statusNotice = null, errorBanner = null) }
    }

    fun startTranslation() {
        val snapshot = _uiState.value
        if (snapshot.isTranslating || snapshot.importingKind != null) return

        val imageUri = snapshot.selectedImageUri
        if (imageUri == null) {
            _uiState.update { it.copy(errorBanner = "Pilih gambar halaman manga terlebih dahulu.") }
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
                    imageUri = imageUri,
                    config = config,
                    onProgress = { progress ->
                        _uiState.update { it.copy(progress = progress) }
                    }
                )

                result.onSuccess { output ->
                    _uiState.update {
                        it.copy(
                            isTranslating = false,
                            output = output,
                            showOriginalPreview = false,
                            statusNotice = "Selesai dalam ${output.elapsedMs / 1000.0} dtk (${output.segments.size} teks)."
                        )
                    }
                }.onFailure { err ->
                    _uiState.update {
                        it.copy(
                            isTranslating = false,
                            progress = PipelineProgress(
                                stage = PipelineStage.ERROR,
                                message = "Terjemahan gagal dijalankan."
                            ),
                            errorBanner = err.message ?: "Terjadi kesalahan pada pipeline offline."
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
        viewModelScope.launch {
            runCatching {
                val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                val fileName = "manga_offline_$timestamp.png"
                ImagePreprocessor.exportPngToGallery(
                    context = appContext,
                    pngFile = File(previewPath),
                    fileName = fileName
                )
            }.onSuccess {
                _uiState.update {
                    it.copy(statusNotice = "Gambar disimpan ke Galeri (Pictures/MangaOffline).")
                }
            }.onFailure { err ->
                _uiState.update {
                    it.copy(errorBanner = err.message ?: "Gagal menyimpan gambar ke Galeri.")
                }
            }
        }
    }

    override fun onCleared() {
        activeJob?.cancel()
        super.onCleared()
    }
}

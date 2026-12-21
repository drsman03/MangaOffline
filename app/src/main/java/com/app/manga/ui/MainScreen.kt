package com.app.manga.ui

import android.graphics.Bitmap
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.app.manga.model.ImportedModelKind
import com.app.manga.model.ModelFileInfo
import com.app.manga.model.OcrLanguage
import com.app.manga.model.PipelineStage
import com.app.manga.model.ReadingDirection
import com.app.manga.model.SafetyLimits
import com.app.manga.model.TargetLanguage
import com.app.manga.model.TranslatedSegment
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MainScreen(viewModel: MainViewModel) {
    val state by viewModel.uiState.collectAsState()
    var activeTab by remember { mutableIntStateOf(0) }
    var pendingImportKind by remember { mutableStateOf<ImportedModelKind?>(null) }

    val imagePickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            viewModel.onImageSelected(uri)
        }
    }

    val modelFileLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        val targetKind = pendingImportKind
        pendingImportKind = null
        if (uri != null && targetKind != null) {
            viewModel.importModelFile(targetKind, uri)
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text(
                            text = "MangaOffline",
                            style = MaterialTheme.typography.titleLarge,
                            fontWeight = FontWeight.Bold
                        )
                        Text(
                            text = "100% Offline • arm64-v8a • RAM 4 GB Safe",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.surface
                )
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            TabRow(selectedTabIndex = activeTab) {
                Tab(
                    selected = activeTab == 0,
                    onClick = { activeTab = 0 },
                    text = { Text("Terjemah") }
                )
                Tab(
                    selected = activeTab == 1,
                    onClick = { activeTab = 1 },
                    text = {
                        val readyCount = ImportedModelKind.entries.count {
                            it.isRequired && state.registry.installedModels.containsKey(it)
                        }
                        val reqCount = ImportedModelKind.entries.count { it.isRequired }
                        Text("Model Lokal ($readyCount/$reqCount)")
                    }
                )
            }

            if (state.errorBanner != null) {
                NoticeBanner(
                    text = state.errorBanner.orEmpty(),
                    isError = true,
                    onDismiss = { viewModel.clearNotices() }
                )
            } else if (state.statusNotice != null) {
                NoticeBanner(
                    text = state.statusNotice.orEmpty(),
                    isError = false,
                    onDismiss = { viewModel.clearNotices() }
                )
            }

            when (activeTab) {
                0 -> TranslateTabContent(
                    state = state,
                    onPickImage = { imagePickerLauncher.launch(arrayOf("image/*")) },
                    onSelectOcrLanguage = viewModel::setOcrLanguage,
                    onSelectTargetLanguage = viewModel::setTargetLanguage,
                    onSelectDirection = viewModel::setReadingDirection,
                    onStartTranslation = viewModel::startTranslation,
                    onCancelTranslation = viewModel::cancelTranslation,
                    onTogglePreview = viewModel::togglePreviewMode,
                    onSaveToGallery = viewModel::saveResultToGallery,
                    onOpenModelTab = { activeTab = 1 }
                )

                1 -> ModelManagerTabContent(
                    state = state,
                    onPickModel = { kind ->
                        pendingImportKind = kind
                        modelFileLauncher.launch(arrayOf("*/*"))
                    },
                    onDeleteModel = viewModel::deleteModel
                )
            }
        }
    }
}

@Composable
private fun NoticeBanner(
    text: String,
    isError: Boolean,
    onDismiss: () -> Unit
) {
    val bgColor = if (isError) {
        MaterialTheme.colorScheme.errorContainer
    } else {
        MaterialTheme.colorScheme.secondaryContainer
    }
    val fgColor = if (isError) {
        MaterialTheme.colorScheme.onErrorContainer
    } else {
        MaterialTheme.colorScheme.onSecondaryContainer
    }

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(bgColor)
            .padding(horizontal = 16.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.bodySmall,
            color = fgColor,
            modifier = Modifier.weight(1f)
        )
        TextButton(onClick = onDismiss) {
            Text("Tutup", color = fgColor)
        }
    }
}

@Composable
private fun TranslateTabContent(
    state: MainUiState,
    onPickImage: () -> Unit,
    onSelectOcrLanguage: (OcrLanguage) -> Unit,
    onSelectTargetLanguage: (TargetLanguage) -> Unit,
    onSelectDirection: (ReadingDirection) -> Unit,
    onStartTranslation: () -> Unit,
    onCancelTranslation: () -> Unit,
    onTogglePreview: (Boolean) -> Unit,
    onSaveToGallery: () -> Unit,
    onOpenModelTab: () -> Unit
) {
    val scrollState = rememberScrollState()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(scrollState)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        if (!state.registry.isReadyForPipeline) {
            Card(
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.tertiaryContainer
                )
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = "Model AI lokal belum lengkap",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.onTertiaryContainer
                    )
                    Text(
                        text = "Impor file .onnx detektor, .onnx OCR, file vocab, dan .gguf dari penyimpanan HP.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onTertiaryContainer
                    )
                    TextButton(onClick = onOpenModelTab) {
                        Text("Buka Tab Model Lokal")
                    }
                }
            }
        }

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text(
                    text = "Pengaturan Halaman",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold
                )

                LanguageDropdownRow(
                    label = "Bahasa Sumber OCR",
                    selectedLabel = state.ocrLanguage.displayName,
                    options = OcrLanguage.entries,
                    optionLabel = { it.displayName },
                    enabled = !state.isTranslating,
                    onSelect = onSelectOcrLanguage
                )

                LanguageDropdownRow(
                    label = "Bahasa Terjemahan",
                    selectedLabel = state.targetLanguage.displayName,
                    options = TargetLanguage.entries,
                    optionLabel = { it.displayName },
                    enabled = !state.isTranslating,
                    onSelect = onSelectTargetLanguage
                )

                Text(
                    text = "Urutan Baca Balon",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    ReadingDirection.entries.forEach { dir ->
                        FilterChip(
                            selected = state.readingDirection == dir,
                            onClick = { if (!state.isTranslating) onSelectDirection(dir) },
                            enabled = !state.isTranslating,
                            modifier = Modifier.weight(1f),
                            label = {
                                Text(
                                    text = readingDirectionShortLabel(dir),
                                    fontSize = 11.5.sp,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    textAlign = TextAlign.Center,
                                    modifier = Modifier.fillMaxWidth()
                                )
                            }
                        )
                    }
                }

                Text(
                    text = "Batas Aman Terkunci: Maks ${SafetyLimits.MAX_IMAGE_SIDE_PX}px • n_ctx=${SafetyLimits.LLM_CONTEXT_SIZE} • threads=${SafetyLimits.LLM_THREADS} • temp=${SafetyLimits.LLM_TEMPERATURE}",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            OutlinedButton(
                onClick = onPickImage,
                enabled = !state.isTranslating,
                modifier = Modifier.weight(1f)
            ) {
                Text(if (state.selectedImageUri == null) "Pilih Gambar" else "Ganti Gambar")
            }

            if (state.isTranslating) {
                Button(
                    onClick = onCancelTranslation,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MaterialTheme.colorScheme.error
                    ),
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Batalkan")
                }
            } else {
                Button(
                    onClick = onStartTranslation,
                    enabled = state.isActivePageValid && !state.isLoadingPreview && state.registry.isReadyForPipeline,
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Terjemahkan")
                }
            }
        }

        if (state.isTranslating || state.progress.stage != PipelineStage.IDLE) {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = state.progress.stage.label,
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.SemiBold
                    )
                    Text(
                        text = state.progress.message,
                        style = MaterialTheme.typography.bodySmall
                    )
                    if (state.progress.detail.isNotBlank()) {
                        Text(
                            text = state.progress.detail,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    if (state.isTranslating) {
                        LinearProgressIndicator(
                            progress = { state.progress.fraction.coerceIn(0f, 1f) },
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                }
            }
        }

        if (state.selectedImageUri != null || state.previewBitmap != null || state.previewError != null || state.isLoadingPreview || state.output != null) {
            PreviewCard(
                isLoading = state.isLoadingPreview,
                bitmap = state.previewBitmap,
                previewError = state.previewError,
                showOriginal = state.showOriginalPreview || state.output == null,
                canToggle = state.output != null && state.isActivePageValid,
                onToggle = onTogglePreview,
                onSaveToGallery = onSaveToGallery
            )
        }

        val segments = state.output?.segments.orEmpty()
        if (segments.isNotEmpty()) {
            TranslatedSegmentListCard(
                segments = segments,
                usedCustomFont = state.output?.usedCustomFont == true
            )
        }
    }
}

private fun readingDirectionShortLabel(direction: ReadingDirection): String {
    return when (direction) {
        ReadingDirection.RTL_MANGA -> "Kanan ke Kiri (Manga)"
        ReadingDirection.LTR_COMIC -> "Kiri ke Kanan (Komik)"
    }
}

@Composable
private fun <T> LanguageDropdownRow(
    label: String,
    selectedLabel: String,
    options: List<T>,
    optionLabel: (T) -> String,
    enabled: Boolean,
    onSelect: (T) -> Unit
) {
    var expanded by remember { mutableStateOf(false) }

    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodyMedium,
            modifier = Modifier.weight(1f)
        )
        Box {
            OutlinedButton(
                onClick = { expanded = true },
                enabled = enabled
            ) {
                Text(selectedLabel, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            DropdownMenu(
                expanded = expanded,
                onDismissRequest = { expanded = false }
            ) {
                options.forEach { option ->
                    DropdownMenuItem(
                        text = { Text(optionLabel(option)) },
                        onClick = {
                            expanded = false
                            onSelect(option)
                        }
                    )
                }
            }
        }
    }
}

@Composable
private fun PreviewCard(
    isLoading: Boolean,
    bitmap: Bitmap?,
    previewError: String?,
    showOriginal: Boolean,
    canToggle: Boolean,
    onToggle: (Boolean) -> Unit,
    onSaveToGallery: () -> Unit
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            if (canToggle) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    FilterChip(
                        selected = !showOriginal,
                        onClick = { onToggle(false) },
                        label = { Text("Hasil") }
                    )
                    FilterChip(
                        selected = showOriginal,
                        onClick = { onToggle(true) },
                        label = { Text("Asli") }
                    )
                    Spacer(modifier = Modifier.weight(1f))
                    TextButton(onClick = onSaveToGallery) {
                        Text("Simpan PNG")
                    }
                }
            }

            when {
                isLoading -> {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(180.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(MaterialTheme.colorScheme.surfaceVariant),
                        contentAlignment = Alignment.Center
                    ) {
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            CircularProgressIndicator()
                            Text(
                                text = "Memuat pratinjau...",
                                style = MaterialTheme.typography.bodySmall
                            )
                        }
                    }
                }

                previewError != null -> {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(8.dp))
                            .border(1.dp, MaterialTheme.colorScheme.error, RoundedCornerShape(8.dp))
                            .background(MaterialTheme.colorScheme.errorContainer)
                            .padding(14.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Text(
                                text = "Gagal memuat pratinjau",
                                style = MaterialTheme.typography.labelLarge,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.onErrorContainer
                            )
                            Text(
                                text = previewError,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onErrorContainer,
                                textAlign = TextAlign.Center
                            )
                        }
                    }
                }

                bitmap != null && !bitmap.isRecycled -> {
                    val imageBitmap = remember(bitmap) { bitmap.asImageBitmap() }
                    val aspect = (bitmap.width.toFloat() / bitmap.height.toFloat()).coerceIn(0.45f, 2.2f)
                    Image(
                        bitmap = imageBitmap,
                        contentDescription = if (showOriginal) "Halaman manga asli" else "Hasil terjemahan",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .fillMaxWidth()
                            .aspectRatio(aspect)
                            .clip(RoundedCornerShape(8.dp))
                            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(8.dp))
                            .background(Color.Black)
                    )
                }

                else -> {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(160.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(MaterialTheme.colorScheme.surfaceVariant),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = "Belum ada gambar pratinjau.",
                            style = MaterialTheme.typography.bodySmall
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun TranslatedSegmentListCard(
    segments: List<TranslatedSegment>,
    usedCustomFont: Boolean
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                text = "Hasil Dialog (${segments.size}) • Font: ${if (usedCustomFont) "Komik Kustom" else "Sistem"}",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold
            )
            HorizontalDivider()
            segments.forEach { seg ->
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = "[${seg.id}] ${seg.sourceText}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Text(
                        text = seg.translatedText,
                        style = MaterialTheme.typography.bodyMedium
                    )
                }
                HorizontalDivider()
            }
        }
    }
}

@Composable
private fun ModelManagerTabContent(
    state: MainUiState,
    onPickModel: (ImportedModelKind) -> Unit,
    onDeleteModel: (ImportedModelKind) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text(
            text = "Semua file model disimpan di penyimpanan internal aplikasi (filesDir) dan tidak dibundel di dalam APK. Total terpakai: ${formatBytes(state.registry.totalSizeBytes)}.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )

        ImportedModelKind.entries.forEach { kind ->
            val info: ModelFileInfo? = state.registry.installedModels[kind]
            val isCopying = state.importingKind == kind

            ModelSlotCard(
                kind = kind,
                fileInfo = info,
                isBusyAny = state.isTranslating || state.importingKind != null,
                isCopyingThis = isCopying,
                copyFraction = if (isCopying) state.importProgressFraction else 0f,
                onImportClick = { onPickModel(kind) },
                onDeleteClick = { onDeleteModel(kind) }
            )
        }
    }
}

@Composable
private fun ModelSlotCard(
    kind: ImportedModelKind,
    fileInfo: ModelFileInfo?,
    isBusyAny: Boolean,
    isCopyingThis: Boolean,
    copyFraction: Float,
    onImportClick: () -> Unit,
    onDeleteClick: () -> Unit
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = kind.displayName,
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.weight(1f)
                )
                Text(
                    text = if (kind.isRequired) "Wajib" else "Opsional",
                    style = MaterialTheme.typography.labelSmall,
                    color = if (kind.isRequired) {
                        MaterialTheme.colorScheme.primary
                    } else {
                        MaterialTheme.colorScheme.onSurfaceVariant
                    }
                )
            }

            Text(
                text = kind.helperHint,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            if (fileInfo != null) {
                Text(
                    text = "Terpasang: ${fileInfo.originalFileName} (${formatBytes(fileInfo.sizeBytes)})",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.secondary,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            } else {
                Text(
                    text = "Belum diimpor",
                    style = MaterialTheme.typography.labelMedium,
                    color = if (kind.isRequired) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            if (isCopyingThis) {
                if (copyFraction > 0f) {
                    LinearProgressIndicator(
                        progress = { copyFraction },
                        modifier = Modifier.fillMaxWidth()
                    )
                } else {
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                }
            }

            Spacer(modifier = Modifier.height(2.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(
                    onClick = onImportClick,
                    enabled = !isBusyAny
                ) {
                    Text(if (fileInfo == null) "Impor File" else "Ganti File")
                }
                if (fileInfo != null) {
                    Spacer(modifier = Modifier.width(4.dp))
                    OutlinedButton(
                        onClick = onDeleteClick,
                        enabled = !isBusyAny
                    ) {
                        Text("Hapus")
                    }
                }
            }
        }
    }
}

private fun formatBytes(bytes: Long): String {
    if (bytes <= 0L) return "0 B"
    val kb = bytes / 1024.0
    val mb = kb / 1024.0
    val gb = mb / 1024.0
    return when {
        gb >= 1.0 -> String.format(Locale.US, "%.2f GB", gb)
        mb >= 1.0 -> String.format(Locale.US, "%.1f MB", mb)
        kb >= 1.0 -> String.format(Locale.US, "%.0f KB", kb)
        else -> "$bytes B"
    }
}Weight.SemiBold,
                        color = MaterialTheme.colorScheme.onTertiaryContainer
                    )
                    Text(
                        text = "Impor file .onnx detektor, .onnx OCR, file vocab, dan .gguf dari penyimpanan HP.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onTertiaryContainer
                    )
                    TextButton(onClick = onOpenModelTab) {
                        Text("Buka Tab Model Lokal")
                    }
                }
            }
        }

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text(
                    text = "Pengaturan Halaman",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold
                )

                LanguageDropdownRow(
                    label = "Bahasa Sumber OCR",
                    selectedLabel = state.ocrLanguage.displayName,
                    options = OcrLanguage.entries,
                    optionLabel = { it.displayName },
                    enabled = !state.isTranslating,
                    onSelect = onSelectOcrLanguage
                )

                LanguageDropdownRow(
                    label = "Bahasa Terjemahan",
                    selectedLabel = state.targetLanguage.displayName,
                    options = TargetLanguage.entries,
                    optionLabel = { it.displayName },
                    enabled = !state.isTranslating,
                    onSelect = onSelectTargetLanguage
                )

                Text(
                    text = "Urutan Baca Balon",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    ReadingDirection.entries.forEach { dir ->
                        FilterChip(
                            selected = state.readingDirection == dir,
                            onClick = { if (!state.isTranslating) onSelectDirection(dir) },
                            enabled = !state.isTranslating,
                            label = { Text(dir.label) }
                        )
                    }
                }

                Text(
                    text = "Batas Aman Terkunci: Maks ${SafetyLimits.MAX_IMAGE_SIDE_PX}px • n_ctx=${SafetyLimits.LLM_CONTEXT_SIZE} • threads=${SafetyLimits.LLM_THREADS} • temp=${SafetyLimits.LLM_TEMPERATURE}",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            OutlinedButton(
                onClick = onPickImage,
                enabled = !state.isTranslating,
                modifier = Modifier.weight(1f)
            ) {
                Text(if (state.selectedImageUri == null) "Pilih Gambar" else "Ganti Gambar")
            }

            if (state.isTranslating) {
                Button(
                    onClick = onCancelTranslation,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MaterialTheme.colorScheme.error
                    ),
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Batalkan")
                }
            } else {
                Button(
                    onClick = onStartTranslation,
                    enabled = state.selectedImageUri != null && state.registry.isReadyForPipeline,
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Terjemahkan")
                }
            }
        }

        if (state.isTranslating || state.progress.stage != PipelineStage.IDLE) {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = state.progress.stage.label,
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.SemiBold
                    )
                    Text(
                        text = state.progress.message,
                        style = MaterialTheme.typography.bodySmall
                    )
                    if (state.progress.detail.isNotBlank()) {
                        Text(
                            text = state.progress.detail,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    if (state.isTranslating) {
                        LinearProgressIndicator(
                            progress = { state.progress.fraction.coerceIn(0f, 1f) },
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                }
            }
        }

        if (state.selectedImageUri != null || state.output != null) {
            PreviewCard(
                originalUri = state.selectedImageUri,
                translatedPath = state.output?.previewFilePath,
                showOriginal = state.showOriginalPreview || state.output == null,
                canToggle = state.output != null && state.selectedImageUri != null,
                onToggle = onTogglePreview,
                onSaveToGallery = onSaveToGallery
            )
        }

        val segments = state.output?.segments.orEmpty()
        if (segments.isNotEmpty()) {
            TranslatedSegmentListCard(
                segments = segments,
                usedCustomFont = state.output?.usedCustomFont == true
            )
        }
    }
}

@Composable
private fun <T> LanguageDropdownRow(
    label: String,
    selectedLabel: String,
    options: List<T>,
    optionLabel: (T) -> String,
    enabled: Boolean,
    onSelect: (T) -> Unit
) {
    var expanded by remember { mutableStateOf(false) }

    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodyMedium,
            modifier = Modifier.weight(1f)
        )
        Box {
            OutlinedButton(
                onClick = { expanded = true },
                enabled = enabled
            ) {
                Text(selectedLabel, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            DropdownMenu(
                expanded = expanded,
                onDismissRequest = { expanded = false }
            ) {
                options.forEach { option ->
                    DropdownMenuItem(
                        text = { Text(optionLabel(option)) },
                        onClick = {
                            expanded = false
                            onSelect(option)
                        }
                    )
                }
            }
        }
    }
}

@Composable
private fun PreviewCard(
    originalUri: Uri?,
    translatedPath: String?,
    showOriginal: Boolean,
    canToggle: Boolean,
    onToggle: (Boolean) -> Unit,
    onSaveToGallery: () -> Unit
) {
    val context = LocalContext.current
    var previewBitmap by remember { mutableStateOf<Bitmap?>(null) }

    LaunchedEffect(originalUri, translatedPath, showOriginal) {
        val loaded = withContext(Dispatchers.IO) {
            try {
                if (!showOriginal && translatedPath != null) {
                    decodePreviewFile(File(translatedPath), maxSide = 960)
                } else if (originalUri != null) {
                    ImagePreprocessor.decodeAndConstrainPage(context, originalUri, maxEdgePx = 960)
                } else {
                    null
                }
            } catch (_: Exception) {
                null
            }
        }
        val previous = previewBitmap
        previewBitmap = loaded
        if (previous != null && previous !== loaded) {
            ImagePreprocessor.releaseBitmap(previous)
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            ImagePreprocessor.releaseBitmap(previewBitmap)
            previewBitmap = null
        }
    }

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            if (canToggle) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    FilterChip(
                        selected = !showOriginal,
                        onClick = { onToggle(false) },
                        label = { Text("Hasil") }
                    )
                    FilterChip(
                        selected = showOriginal,
                        onClick = { onToggle(true) },
                        label = { Text("Asli") }
                    )
                    Spacer(modifier = Modifier.weight(1f))
                    TextButton(onClick = onSaveToGallery) {
                        Text("Simpan PNG")
                    }
                }
            }

            val bmp = previewBitmap
            if (bmp != null && !bmp.isRecycled) {
                val aspect = (bmp.width.toFloat() / bmp.height.toFloat()).coerceIn(0.45f, 2.2f)
                Image(
                    bitmap = bmp.asImageBitmap(),
                    contentDescription = if (showOriginal) "Halaman manga asli" else "Hasil terjemahan",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier
                        .fillMaxWidth()
                        .aspectRatio(aspect)
                        .clip(RoundedCornerShape(8.dp))
                        .border(1.dp, MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(8.dp))
                        .background(Color.Black)
                )
            } else {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(160.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(MaterialTheme.colorScheme.surfaceVariant),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = "Memuat pratinjau...",
                        style = MaterialTheme.typography.bodySmall
                    )
                }
            }
        }
    }
}

@Composable
private fun TranslatedSegmentListCard(
    segments: List<TranslatedSegment>,
    usedCustomFont: Boolean
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                text = "Hasil Dialog (${segments.size}) • Font: ${if (usedCustomFont) "Komik Kustom" else "Sistem"}",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold
            )
            HorizontalDivider()
            segments.forEach { seg ->
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = "[${seg.id}] ${seg.sourceText}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Text(
                        text = seg.translatedText,
                        style = MaterialTheme.typography.bodyMedium
                    )
                }
                HorizontalDivider()
            }
        }
    }
}

@Composable
private fun ModelManagerTabContent(
    state: MainUiState,
    onPickModel: (ImportedModelKind) -> Unit,
    onDeleteModel: (ImportedModelKind) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text(
            text = "Semua file model disimpan di penyimpanan internal aplikasi (filesDir) dan tidak dibundel di dalam APK. Total terpakai: ${formatBytes(state.registry.totalSizeBytes)}.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )

        ImportedModelKind.entries.forEach { kind ->
            val info: ModelFileInfo? = state.registry.installedModels[kind]
            val isCopying = state.importingKind == kind

            ModelSlotCard(
                kind = kind,
                fileInfo = info,
                isBusyAny = state.isTranslating || state.importingKind != null,
                isCopyingThis = isCopying,
                copyFraction = if (isCopying) state.importProgressFraction else 0f,
                onImportClick = { onPickModel(kind) },
                onDeleteClick = { onDeleteModel(kind) }
            )
        }
    }
}

@Composable
private fun ModelSlotCard(
    kind: ImportedModelKind,
    fileInfo: ModelFileInfo?,
    isBusyAny: Boolean,
    isCopyingThis: Boolean,
    copyFraction: Float,
    onImportClick: () -> Unit,
    onDeleteClick: () -> Unit
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = kind.displayName,
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.weight(1f)
                )
                Text(
                    text = if (kind.isRequired) "Wajib" else "Opsional",
                    style = MaterialTheme.typography.labelSmall,
                    color = if (kind.isRequired) {
                        MaterialTheme.colorScheme.primary
                    } else {
                        MaterialTheme.colorScheme.onSurfaceVariant
                    }
                )
            }

            Text(
                text = kind.helperHint,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            if (fileInfo != null) {
                Text(
                    text = "Terpasang: ${fileInfo.originalFileName} (${formatBytes(fileInfo.sizeBytes)})",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.secondary,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            } else {
                Text(
                    text = "Belum diimpor",
                    style = MaterialTheme.typography.labelMedium,
                    color = if (kind.isRequired) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            if (isCopyingThis) {
                if (copyFraction > 0f) {
                    LinearProgressIndicator(
                        progress = { copyFraction },
                        modifier = Modifier.fillMaxWidth()
                    )
                } else {
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                }
            }

            Spacer(modifier = Modifier.height(2.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(
                    onClick = onImportClick,
                    enabled = !isBusyAny
                ) {
                    Text(if (fileInfo == null) "Impor File" else "Ganti File")
                }
                if (fileInfo != null) {
                    Spacer(modifier = Modifier.width(4.dp))
                    OutlinedButton(
                        onClick = onDeleteClick,
                        enabled = !isBusyAny
                    ) {
                        Text("Hapus")
                    }
                }
            }
        }
    }
}

private fun decodePreviewFile(file: File, maxSide: Int): Bitmap? {
    if (!file.exists() || file.length() == 0L) return null
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(file.absolutePath, bounds)
    if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

    var sample = 1
    val longest = maxOf(bounds.outWidth, bounds.outHeight)
    while ((longest / sample) > maxSide * 2) {
        sample *= 2
    }

    val opts = BitmapFactory.Options().apply {
        inSampleSize = sample
        inPreferredConfig = Bitmap.Config.ARGB_8888
    }
    return BitmapFactory.decodeFile(file.absolutePath, opts)
}

private fun formatBytes(bytes: Long): String {
    if (bytes <= 0L) return "0 B"
    val kb = bytes / 1024.0
    val mb = kb / 1024.0
    val gb = mb / 1024.0
    return when {
        gb >= 1.0 -> String.format(Locale.US, "%.2f GB", gb)
        mb >= 1.0 -> String.format(Locale.US, "%.1f MB", mb)
        kb >= 1.0 -> String.format(Locale.US, "%.0f KB", kb)
        else -> "$bytes B"
    }
}

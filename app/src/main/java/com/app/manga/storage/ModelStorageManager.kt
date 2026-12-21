package com.app.manga.storage

import android.content.Context
import android.net.Uri
import android.os.StatFs
import android.provider.OpenableColumns
import com.app.manga.model.ImportedModelKind
import com.app.manga.model.ModelFileInfo
import com.app.manga.model.ModelRegistryState
import com.app.manga.model.SafetyLimits
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException

/**
 * Mengelola impor file model AI (.onnx, vocab, .gguf, .ttf/.otf) dari penyimpanan HP
 * ke internal app storage (context.filesDir). Tidak ada file model yang disimpan di assets APK.
 */
class ModelStorageManager(private val context: Context) {

    private val modelsRootDir: File
        get() = File(context.filesDir, MODELS_ROOT_FOLDER)

    suspend fun loadRegistryState(): ModelRegistryState = withContext(Dispatchers.IO) {
        val result = LinkedHashMap<ImportedModelKind, ModelFileInfo>()
        for (kind in ImportedModelKind.entries) {
            val info = readModelInfo(kind)
            if (info != null) {
                result[kind] = info
            }
        }
        ModelRegistryState(installedModels = result)
    }

    suspend fun getModelFile(kind: ImportedModelKind): File? = withContext(Dispatchers.IO) {
        val info = readModelInfo(kind) ?: return@withContext null
        val file = File(info.absolutePath)
        if (file.exists() && file.isFile && file.length() > 0L) file else null
    }

    suspend fun importModel(
        kind: ImportedModelKind,
        sourceUri: Uri,
        onProgress: (bytesCopied: Long, totalBytes: Long) -> Unit = { _, _ -> }
    ): Result<ModelFileInfo> = withContext(Dispatchers.IO) {
        runCatching {
            val meta = resolveUriMetadata(sourceUri)
            val displayName = sanitizeFileName(meta.displayName)
            val ext = displayName.substringAfterLast('.', "").lowercase()

            if (ext !in kind.allowedExtensions) {
                val expected = kind.allowedExtensions.joinToString(", ") { ".$it" }
                throw IOException(
                    "Format file '$displayName' tidak didukung untuk ${kind.displayName}. Gunakan: $expected"
                )
            }

            ensureDirectory(modelsRootDir)
            val targetDir = File(modelsRootDir, kind.subDir)
            ensureDirectory(targetDir)

            if (meta.sizeBytes > 0L) {
                verifyFreeSpace(targetDir, meta.sizeBytes)
            }

            val finalFileName = "${kind.canonicalFileName.substringBeforeLast('.')}.$ext"
            val finalFile = File(targetDir, finalFileName)
            val tempFile = File(targetDir, "$finalFileName.tmp")

            if (tempFile.exists()) {
                tempFile.delete()
            }

            var bytesCopied = 0L
            try {
                val inputStream = context.contentResolver.openInputStream(sourceUri)
                    ?: throw IOException("Tidak dapat membuka file sumber yang dipilih.")

                inputStream.use { input ->
                    FileOutputStream(tempFile).use { output ->
                        val buffer = ByteArray(COPY_BUFFER_BYTES)
                        var lastReportTime = 0L
                        while (true) {
                            val read = input.read(buffer)
                            if (read <= 0) break
                            output.write(buffer, 0, read)
                            bytesCopied += read
                            val now = System.currentTimeMillis()
                            if (now - lastReportTime >= PROGRESS_THROTTLE_MS) {
                                lastReportTime = now
                                onProgress(bytesCopied, meta.sizeBytes)
                            }
                        }
                        output.flush()
                        output.fd.sync()
                    }
                }

                if (bytesCopied <= 0L) {
                    throw IOException("File sumber kosong (0 byte).")
                }

                onProgress(bytesCopied, if (meta.sizeBytes > 0L) meta.sizeBytes else bytesCopied)

                // Hapus file lama dengan ekstensi alternatif untuk slot yang sama
                removeExistingSlotFiles(kind, targetDir, keepTempFile = tempFile)

                if (finalFile.exists() && !finalFile.delete()) {
                    throw IOException("Gagal mengganti file lama: ${finalFile.name}")
                }
                if (!tempFile.renameTo(finalFile)) {
                    throw IOException("Gagal memindahkan file impor ke lokasi tujuan.")
                }

                val metaFile = metaFileFor(kind, targetDir)
                metaFile.writeText("$finalFileName\n$displayName", Charsets.UTF_8)

                ModelFileInfo(
                    kind = kind,
                    originalFileName = displayName,
                    absolutePath = finalFile.absolutePath,
                    sizeBytes = finalFile.length(),
                    lastModifiedMs = finalFile.lastModified()
                )
            } catch (error: Throwable) {
                if (tempFile.exists()) {
                    tempFile.delete()
                }
                throw error
            }
        }
    }

    suspend fun deleteModel(kind: ImportedModelKind): Boolean = withContext(Dispatchers.IO) {
        val targetDir = File(modelsRootDir, kind.subDir)
        if (!targetDir.exists()) return@withContext false
        var deletedAny = removeExistingSlotFiles(kind, targetDir, keepTempFile = null)
        val metaFile = metaFileFor(kind, targetDir)
        if (metaFile.exists()) {
            deletedAny = metaFile.delete() || deletedAny
        }
        deletedAny
    }

    suspend fun clearAllModels() = withContext(Dispatchers.IO) {
        if (modelsRootDir.exists()) {
            modelsRootDir.deleteRecursively()
        }
    }

    private fun readModelInfo(kind: ImportedModelKind): ModelFileInfo? {
        val targetDir = File(modelsRootDir, kind.subDir)
        if (!targetDir.exists() || !targetDir.isDirectory) return null

        val metaFile = metaFileFor(kind, targetDir)
        if (metaFile.exists()) {
            val lines = runCatching { metaFile.readLines(Charsets.UTF_8) }.getOrNull().orEmpty()
            val storedName = lines.getOrNull(0)?.trim().orEmpty()
            val originalName = lines.getOrNull(1)?.trim().orEmpty().ifEmpty { storedName }
            if (storedName.isNotEmpty()) {
                val candidate = File(targetDir, storedName)
                if (candidate.exists() && candidate.isFile && candidate.length() > 0L) {
                    return ModelFileInfo(
                        kind = kind,
                        originalFileName = originalName,
                        absolutePath = candidate.absolutePath,
                        sizeBytes = candidate.length(),
                        lastModifiedMs = candidate.lastModified()
                    )
                }
            }
        }

        val baseName = kind.canonicalFileName.substringBeforeLast('.')
        for (ext in kind.allowedExtensions) {
            val candidate = File(targetDir, "$baseName.$ext")
            if (candidate.exists() && candidate.isFile && candidate.length() > 0L) {
                return ModelFileInfo(
                    kind = kind,
                    originalFileName = candidate.name,
                    absolutePath = candidate.absolutePath,
                    sizeBytes = candidate.length(),
                    lastModifiedMs = candidate.lastModified()
                )
            }
        }
        return null
    }

    private fun removeExistingSlotFiles(
        kind: ImportedModelKind,
        targetDir: File,
        keepTempFile: File?
    ): Boolean {
        val baseName = kind.canonicalFileName.substringBeforeLast('.')
        var removed = false
        for (ext in kind.allowedExtensions) {
            val existing = File(targetDir, "$baseName.$ext")
            if (existing.exists() && existing.absolutePath != keepTempFile?.absolutePath) {
                removed = existing.delete() || removed
            }
        }
        return removed
    }

    private fun metaFileFor(kind: ImportedModelKind, targetDir: File): File {
        val baseName = kind.canonicalFileName.substringBeforeLast('.')
        return File(targetDir, "$baseName.meta")
    }

    private fun resolveUriMetadata(uri: Uri): UriMetadata {
        var displayName: String? = null
        var sizeBytes = -1L

        context.contentResolver.query(
            uri,
            arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE),
            null,
            null,
            null
        )?.use { cursor ->
            if (cursor.moveToFirst()) {
                val nameIndex = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (nameIndex >= 0 && !cursor.isNull(nameIndex)) {
                    displayName = cursor.getString(nameIndex)
                }
                val sizeIndex = cursor.getColumnIndex(OpenableColumns.SIZE)
                if (sizeIndex >= 0 && !cursor.isNull(sizeIndex)) {
                    sizeBytes = cursor.getLong(sizeIndex)
                }
            }
        }

        val fallbackName = uri.lastPathSegment?.substringAfterLast('/') ?: "model_file"
        return UriMetadata(
            displayName = displayName?.takeIf { it.isNotBlank() } ?: fallbackName,
            sizeBytes = sizeBytes
        )
    }

    private fun verifyFreeSpace(targetDir: File, requiredBytes: Long) {
        val statFs = StatFs(targetDir.absolutePath)
        val availableBytes = statFs.availableBytes
        val neededWithMargin = requiredBytes + SafetyLimits.STORAGE_SAFETY_MARGIN_BYTES
        if (availableBytes < neededWithMargin) {
            val needMb = neededWithMargin / (1024L * 1024L)
            val availMb = availableBytes / (1024L * 1024L)
            throw IOException(
                "Ruang penyimpanan internal tidak cukup. Dibutuhkan sekitar $needMb MB, tersedia $availMb MB."
            )
        }
    }

    private fun ensureDirectory(dir: File) {
        if (!dir.exists() && !dir.mkdirs()) {
            throw IOException("Gagal membuat direktori penyimpanan: ${dir.name}")
        }
    }

    private fun sanitizeFileName(raw: String): String {
        return raw.replace('\\', '/')
            .substringAfterLast('/')
            .trim()
            .ifEmpty { "model_file" }
    }

    private data class UriMetadata(
        val displayName: String,
        val sizeBytes: Long
    )

    companion object {
        private const val MODELS_ROOT_FOLDER = "models"
        private const val COPY_BUFFER_BYTES = 64 * 1024
        private const val PROGRESS_THROTTLE_MS = 120L
    }
}

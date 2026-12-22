package com.app.manga.image

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.media.ExifInterface
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import com.app.manga.model.BoxRect
import com.app.manga.model.SafetyLimits
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Penanganan file gambar lokal dan bitmap hemat memori khusus HP RAM 4 GB.
 * Semua Uri dari picker langsung disalin satu kali ke cacheDir/active_page.img,
 * sehingga pembacaan resolusi, pratinjau, dan pipeline tidak pernah membuka ulang Uri galeri.
 */
object ImagePreprocessor {

    const val ACTIVE_PAGE_TEMP_NAME: String = "active_page.tmp"
    const val ACTIVE_PAGE_FILE_NAME: String = "active_page.img"
    private const val COPY_BUFFER_BYTES: Int = 32 * 1024

    fun getActivePageTempFile(context: Context): File {
        return File(context.cacheDir, ACTIVE_PAGE_TEMP_NAME)
    }

    fun getActivePageFile(context: Context): File {
        return File(context.cacheDir, ACTIVE_PAGE_FILE_NAME)
    }

    fun formatDiagnosticError(
        throwable: Throwable,
        uri: Uri?,
        file: File?
    ): String {
        val bytes = try {
            if (file != null && file.exists()) file.length() else 0L
        } catch (_: Throwable) {
            0L
        }
        return "${throwable.javaClass.simpleName}: ${throwable.message} | scheme=${uri?.scheme} | bytes=$bytes"
    }

    /**
     * Menyalin isi Uri dari picker ke cacheDir/active_page.tmp, memverifikasi ukuran > 0 byte,
     * lalu memindahkannya/menimpanya secara atomik ke cacheDir/active_page.img.
     */
    suspend fun stageUriToActivePageFile(
        context: Context,
        sourceUri: Uri
    ): File = withContext(Dispatchers.IO) {
        try {
            context.contentResolver.takePersistableUriPermission(
                sourceUri,
                Intent.FLAG_GRANT_READ_URI_PERMISSION
            )
        } catch (_: Throwable) {
            // Abaikan: Photo Picker / beberapa DocumentsProvider menolak izin persisten.
        }

        val cacheDir = context.cacheDir
        if (!cacheDir.exists() && !cacheDir.mkdirs()) {
            throw IOException("Direktori cache aplikasi tidak dapat dibuat.")
        }

        val tempFile = getActivePageTempFile(context)
        val targetFile = getActivePageFile(context)

        if (tempFile.exists()) {
            tempFile.delete()
        }

        var copiedBytes = 0L
        var streamError: Throwable? = null

        // Percobaan utama: openInputStream(uri)
        try {
            val inputStream: InputStream? = context.contentResolver.openInputStream(sourceUri)
            if (inputStream != null) {
                inputStream.use { input ->
                    copiedBytes = copyToFileWithFlush(input, tempFile)
                }
            } else {
                streamError = IOException("openInputStream mengembalikan null.")
            }
        } catch (t: Throwable) {
            streamError = t
            copiedBytes = 0L
            if (tempFile.exists()) {
                tempFile.delete()
            }
        }

        // Fallback: openFileDescriptor(uri, "r") jika openInputStream null atau gagal
        if (copiedBytes <= 0L) {
            var pfdError: Throwable? = null
            try {
                val pfd = context.contentResolver.openFileDescriptor(sourceUri, "r")
                if (pfd != null) {
                    pfd.use { descriptor ->
                        FileInputStream(descriptor.fileDescriptor).use { input ->
                            copiedBytes = copyToFileWithFlush(input, tempFile)
                        }
                    }
                } else {
                    pfdError = IOException("openFileDescriptor mengembalikan null.")
                }
            } catch (t: Throwable) {
                pfdError = t
                copiedBytes = 0L
                if (tempFile.exists()) {
                    tempFile.delete()
                }
            }

            if (copiedBytes <= 0L) {
                val detailParts = buildList {
                    streamError?.let { add("stream=${it.javaClass.simpleName}:${it.message}") }
                    pfdError?.let { add("pfd=${it.javaClass.simpleName}:${it.message}") }
                    if (isEmpty()) add("hasil salin 0 byte")
                }.joinToString("; ")
                throw IOException("Gagal menyalin gambar dari picker ($detailParts).", pfdError ?: streamError)
            }
        }

        if (!tempFile.exists() || tempFile.length() <= 0L) {
            throw IOException("File gambar sementara kosong (0 byte).")
        }

        // Pindahkan/timpa ke active_page.img
        if (targetFile.exists()) {
            targetFile.delete()
        }
        if (!tempFile.renameTo(targetFile)) {
            FileInputStream(tempFile).use { input ->
                copyToFileWithFlush(input, targetFile)
            }
            tempFile.delete()
        }

        if (!targetFile.exists() || targetFile.length() <= 0L) {
            throw IOException("File lokal active_page.img gagal dibuat atau berukuran 0 byte.")
        }

        // Validasi header gambar langsung dari file lokal
        val bounds = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }
        BitmapFactory.decodeFile(targetFile.absolutePath, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            throw IOException(
                "Format gambar tidak dikenali atau file rusak (outWidth=${bounds.outWidth}, outHeight=${bounds.outHeight})."
            )
        }

        targetFile
    }

    /**
     * Membaca dan memperkecil gambar dari file lokal (misal active_page.img).
     * API 28+ mencoba ImageDecoder terlebih dahulu (allocator SOFTWARE, immutable),
     * dengan fallback penuh ke BitmapFactory jika ImageDecoder gagal.
     */
    suspend fun decodeAndConstrainFile(
        imageFile: File,
        maxEdgePx: Int = SafetyLimits.MAX_IMAGE_SIDE_PX
    ): Bitmap = withContext(Dispatchers.IO) {
        if (!imageFile.exists() || !imageFile.isFile || imageFile.length() <= 0L) {
            throw IOException("File gambar lokal tidak tersedia atau kosong (${imageFile.name}).")
        }

        val cappedEdge = maxEdgePx.coerceIn(320, SafetyLimits.MAX_IMAGE_SIDE_PX)

        val dimProbe = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }
        BitmapFactory.decodeFile(imageFile.absolutePath, dimProbe)
        if (dimProbe.outWidth <= 0 || dimProbe.outHeight <= 0) {
            throw IOException(
                "Dimensi gambar tidak valid (outWidth=${dimProbe.outWidth}, outHeight=${dimProbe.outHeight}, bytes=${imageFile.length()})."
            )
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val decodedWithImageDecoder = try {
                decodeFileWithImageDecoder(imageFile, cappedEdge)
            } catch (_: Throwable) {
                null
            }
            if (decodedWithImageDecoder != null) {
                return@withContext decodedWithImageDecoder
            }
        }

        decodeFileWithBitmapFactory(
            imageFile = imageFile,
            rawWidth = dimProbe.outWidth,
            rawHeight = dimProbe.outHeight,
            cappedEdge = cappedEdge
        )
    }

    private fun copyToFileWithFlush(input: InputStream, destFile: File): Long {
        var total = 0L
        FileOutputStream(destFile).use { output ->
            val buffer = ByteArray(COPY_BUFFER_BYTES)
            while (true) {
                val read = input.read(buffer)
                if (read <= 0) break
                output.write(buffer, 0, read)
                total += read
            }
            output.flush()
            output.fd.sync()
        }
        return total
    }

    private fun decodeFileWithImageDecoder(
        imageFile: File,
        cappedEdge: Int
    ): Bitmap? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) return null
        val source = ImageDecoder.createSource(imageFile)
        val bitmap = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.isMutableRequired = false

            val srcW = info.size.width
            val srcH = info.size.height
            val longest = max(srcW, srcH)
            if (longest > cappedEdge) {
                val scale = cappedEdge.toFloat() / longest.toFloat()
                val targetW = max(1, (srcW * scale).roundToInt())
                val targetH = max(1, (srcH * scale).roundToInt())
                decoder.setTargetSize(targetW, targetH)
            }
        }
        val argbBitmap = if (bitmap.config != Bitmap.Config.ARGB_8888) {
            val converted = bitmap.copy(Bitmap.Config.ARGB_8888, false)
            releaseBitmap(bitmap)
            converted ?: throw IOException("Konversi bitmap ke ARGB_8888 gagal.")
        } else {
            bitmap
        }
        val fitted = fitLongestEdge(argbBitmap, cappedEdge)
        if (fitted !== argbBitmap) {
            releaseBitmap(argbBitmap)
        }
        return fitted
    }

    private fun decodeFileWithBitmapFactory(
        imageFile: File,
        rawWidth: Int,
        rawHeight: Int,
        cappedEdge: Int
    ): Bitmap {
        val exifFlag = fetchOrientationFlagFromFile(imageFile)
        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = computeSubsamplingFactor(rawWidth, rawHeight, cappedEdge)
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inMutable = false
        }

        val rawBitmap = BitmapFactory.decodeFile(imageFile.absolutePath, decodeOpts)
            ?: throw IOException("BitmapFactory gagal mendecode ${imageFile.name}.")

        val argbBitmap = if (rawBitmap.config != Bitmap.Config.ARGB_8888) {
            val converted = rawBitmap.copy(Bitmap.Config.ARGB_8888, false)
            releaseBitmap(rawBitmap)
            converted ?: throw IOException("Konversi bitmap ke ARGB_8888 gagal.")
        } else {
            rawBitmap
        }

        val rotatedBitmap = try {
            fixRotation(argbBitmap, exifFlag)
        } catch (err: Throwable) {
            releaseBitmap(argbBitmap)
            throw err
        }
        if (rotatedBitmap !== argbBitmap) {
            releaseBitmap(argbBitmap)
        }

        val finalBitmap = try {
            fitLongestEdge(rotatedBitmap, cappedEdge)
        } catch (err: Throwable) {
            releaseBitmap(rotatedBitmap)
            throw err
        }
        if (finalBitmap !== rotatedBitmap) {
            releaseBitmap(rotatedBitmap)
        }

        return finalBitmap
    }

    fun sliceTextRegion(
        page: Bitmap,
        box: BoxRect,
        padPx: Int = SafetyLimits.CROP_PADDING_PX
    ): Bitmap {
        val safeRect = box.expand(padPx, page.width, page.height)
        val cropW = max(1, safeRect.width)
        val cropH = max(1, safeRect.height)
        return Bitmap.createBitmap(page, safeRect.left, safeRect.top, cropW, cropH)
    }

    fun buildLetterboxInput(
        page: Bitmap,
        targetW: Int,
        targetH: Int,
        fillArgb: Int = Color.rgb(114, 114, 114)
    ): LetterboxFrame {
        val ratio = min(
            targetW.toFloat() / page.width.toFloat(),
            targetH.toFloat() / page.height.toFloat()
        )
        val drawnW = max(1, (page.width * ratio).roundToInt())
        val drawnH = max(1, (page.height * ratio).roundToInt())
        val scaleX = drawnW.toFloat() / page.width.toFloat()
        val scaleY = drawnH.toFloat() / page.height.toFloat()
        val offsetX = (targetW - drawnW) / 2
        val offsetY = (targetH - drawnH) / 2

        val canvasBitmap = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBitmap)
        canvas.drawColor(fillArgb)

        val blitPaint = Paint(Paint.FILTER_BITMAP_FLAG)
        val srcBounds = Rect(0, 0, page.width, page.height)
        val dstBounds = Rect(offsetX, offsetY, offsetX + drawnW, offsetY + drawnH)
        canvas.drawBitmap(page, srcBounds, dstBounds, blitPaint)

        return LetterboxFrame(
            bitmap = canvasBitmap,
            scaleFactor = ratio,
            scaleX = scaleX,
            scaleY = scaleY,
            padLeftPx = offsetX.toFloat(),
            padTopPx = offsetY.toFloat(),
            sourceWidth = page.width,
            sourceHeight = page.height
        )
    }

    fun writePreviewPng(
        context: Context,
        bitmap: Bitmap,
        outputFileName: String
    ): File {
        val cacheFolder = File(context.cacheDir, "manga_previews")
        if (!cacheFolder.exists() && !cacheFolder.mkdirs()) {
            throw IOException("Direktori cache preview tidak dapat dibuat.")
        }
        val destFile = File(cacheFolder, outputFileName)
        FileOutputStream(destFile).use { out ->
            val ok = bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            if (!ok) {
                throw IOException("Gagal mengompresi hasil terjemahan menjadi PNG.")
            }
            out.flush()
        }
        return destFile
    }

    suspend fun exportPngToGallery(
        context: Context,
        pngFile: File,
        fileName: String
    ): Uri = withContext(Dispatchers.IO) {
        if (!pngFile.exists() || pngFile.length() == 0L) {
            throw IOException("Berkas preview belum tersedia untuk disimpan.")
        }

        val resolver = context.contentResolver
        val metadata = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/MangaOffline")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
        }

        val baseCollection = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        } else {
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        }

        val galleryUri = resolver.insert(baseCollection, metadata)
            ?: throw IOException("MediaStore menolak pembuatan entri gambar baru.")

        try {
            val stream = resolver.openOutputStream(galleryUri)
                ?: throw IOException("Stream tujuan galeri tidak dapat dibuka.")
            stream.use { out ->
                pngFile.inputStream().use { input ->
                    input.copyTo(out, bufferSize = COPY_BUFFER_BYTES)
                }
                out.flush()
            }

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val ready = ContentValues().apply {
                    put(MediaStore.Images.Media.IS_PENDING, 0)
                }
                resolver.update(galleryUri, ready, null, null)
            }
            galleryUri
        } catch (err: Throwable) {
            resolver.delete(galleryUri, null, null)
            throw err
        }
    }

    fun releaseBitmap(target: Bitmap?) {
        if (target != null && !target.isRecycled) {
            target.recycle()
        }
    }

    private fun fetchOrientationFlagFromFile(file: File): Int {
        return try {
            ExifInterface(file.absolutePath).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } catch (_: Throwable) {
            ExifInterface.ORIENTATION_NORMAL
        }
    }

    private fun computeSubsamplingFactor(width: Int, height: Int, maxEdgePx: Int): Int {
        var factor = 1
        val peakEdge = max(width, height)
        while ((peakEdge / factor) > maxEdgePx * 2) {
            factor *= 2
        }
        return factor
    }

    private fun fixRotation(source: Bitmap, exifTag: Int): Bitmap {
        val transform = Matrix()
        val hasChange = when (exifTag) {
            ExifInterface.ORIENTATION_ROTATE_90 -> {
                transform.postRotate(90f)
                true
            }
            ExifInterface.ORIENTATION_ROTATE_180 -> {
                transform.postRotate(180f)
                true
            }
            ExifInterface.ORIENTATION_ROTATE_270 -> {
                transform.postRotate(270f)
                true
            }
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> {
                transform.postScale(-1f, 1f)
                true
            }
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> {
                transform.postScale(1f, -1f)
                true
            }
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                transform.postRotate(90f)
                transform.postScale(-1f, 1f)
                true
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                transform.postRotate(270f)
                transform.postScale(-1f, 1f)
                true
            }
            else -> false
        }

        if (!hasChange) return source
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, transform, true)
    }

    private fun fitLongestEdge(source: Bitmap, maxEdgePx: Int): Bitmap {
        val peakEdge = max(source.width, source.height)
        if (peakEdge <= maxEdgePx) return source
        val scale = maxEdgePx.toFloat() / peakEdge.toFloat()
        val newW = max(1, (source.width * scale).roundToInt())
        val newH = max(1, (source.height * scale).roundToInt())
        return Bitmap.createScaledBitmap(source, newW, newH, true)
    }
}

data class LetterboxFrame(
    val bitmap: Bitmap,
    val scaleFactor: Float,
    val padLeftPx: Float,
    val padTopPx: Float,
    val sourceWidth: Int,
    val sourceHeight: Int,
    val scaleX: Float = scaleFactor,
    val scaleY: Float = scaleFactor
) {
    fun mapBoxToOriginal(left: Float, top: Float, right: Float, bottom: Float): BoxRect {
        val safeScaleX = if (scaleX > 0f) scaleX else 1f
        val safeScaleY = if (scaleY > 0f) scaleY else 1f
        val x1 = min(left, right)
        val x2 = max(left, right)
        val y1 = min(top, bottom)
        val y2 = max(top, bottom)
        val origL = ((x1 - padLeftPx) / safeScaleX).roundToInt()
        val origT = ((y1 - padTopPx) / safeScaleY).roundToInt()
        val origR = ((x2 - padLeftPx) / safeScaleX).roundToInt()
        val origB = ((y2 - padTopPx) / safeScaleY).roundToInt()
        return BoxRect(origL, origT, origR, origB).clamp(sourceWidth, sourceHeight)
    }
}

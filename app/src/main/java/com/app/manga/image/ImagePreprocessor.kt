package com.app.manga.image

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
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
import java.io.FileOutputStream
import java.io.IOException
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Penanganan bitmap hemat memori khusus HP RAM 4 GB.
 * Setiap halaman diperkecil sehingga sisi terpanjangnya maksimal 1280 px,
 * lalu bitmap perantara langsung di-recycle segera setelah dipakai.
 */
object ImagePreprocessor {

    suspend fun decodeAndConstrainPage(
        context: Context,
        sourceUri: Uri,
        maxEdgePx: Int = SafetyLimits.MAX_IMAGE_SIDE_PX
    ): Bitmap = withContext(Dispatchers.IO) {
        val cappedEdge = maxEdgePx.coerceIn(320, SafetyLimits.MAX_IMAGE_SIDE_PX)
        val exifFlag = fetchOrientationFlag(context, sourceUri)

        val dimProbe = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }
        context.contentResolver.openInputStream(sourceUri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, dimProbe)
        } ?: throw IOException("Tidak dapat membuka gambar untuk membaca resolusi.")

        if (dimProbe.outWidth <= 0 || dimProbe.outHeight <= 0) {
            throw IOException("Gambar tidak dapat dibaca atau formatnya rusak.")
        }

        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = computeSubsamplingFactor(dimProbe.outWidth, dimProbe.outHeight, cappedEdge)
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inMutable = false
        }

        val rawBitmap = context.contentResolver.openInputStream(sourceUri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, decodeOpts)
        } ?: throw IOException("Proses decode bitmap gagal.")

        val rotatedBitmap = try {
            fixRotation(rawBitmap, exifFlag)
        } catch (err: Throwable) {
            releaseBitmap(rawBitmap)
            throw err
        }
        if (rotatedBitmap !== rawBitmap) {
            releaseBitmap(rawBitmap)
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

        finalBitmap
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
                    input.copyTo(out, bufferSize = 32 * 1024)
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

    private fun fetchOrientationFlag(context: Context, uri: Uri): Int {
        return try {
            context.contentResolver.openInputStream(uri)?.use { stream ->
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            } ?: ExifInterface.ORIENTATION_NORMAL
        } catch (_: Exception) {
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
    val sourceHeight: Int
) {
    fun mapBoxToOriginal(left: Float, top: Float, right: Float, bottom: Float): BoxRect {
        val origL = ((left - padLeftPx) / scaleFactor).roundToInt()
        val origT = ((top - padTopPx) / scaleFactor).roundToInt()
        val origR = ((right - padLeftPx) / scaleFactor).roundToInt()
        val origB = ((bottom - padTopPx) / scaleFactor).roundToInt()
        return BoxRect(origL, origT, origR, origB).clamp(sourceWidth, sourceHeight)
    }
}

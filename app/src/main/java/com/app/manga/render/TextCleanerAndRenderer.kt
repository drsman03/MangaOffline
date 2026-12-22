package com.app.manga.render

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import com.app.manga.model.BoxRect
import com.app.manga.model.SafetyLimits
import com.app.manga.model.TranslatedSegment
import java.io.File
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Pembersih teks asli TANPA AI inpainting dan perender teks terjemahan berbasis Android Canvas.
 * Strategi pembersihan:
 * 1. Ambil sampel tepi luar kotak -> hitung warna median per kanal (R, G, B) dengan histogram O(N).
 * 2. Deteksi piksel teks kontras di dalam kotak.
 * 3. Lakukan mask dilation (dilasi biner) agar pinggiran huruf anti-aliased ikut bersih.
 * 4. Timpa area mask dengan warna median tepi luar kotak.
 * 5. Render terjemahan memakai StaticLayout auto-fit + font komik (.ttf/.otf) opsional.
 */
object TextCleanerAndRenderer {

    fun cleanAndRenderPage(
        sourceBitmap: Bitmap,
        segments: List<TranslatedSegment>,
        customFontFile: File?,
        maskDilationPx: Int = SafetyLimits.CLEAN_MASK_DILATION_PX,
        borderSamplePx: Int = SafetyLimits.CLEAN_BORDER_SAMPLE_PX
    ): RenderOutcome {
        val workingBitmap = sourceBitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(workingBitmap)

        val (typeface, usedCustomFont) = resolveTypeface(customFontFile)
        val fillColorsById = HashMap<Int, Int>(segments.size)

        val safeDilation = maskDilationPx.coerceIn(0, 10)
        val safeBorder = borderSamplePx.coerceIn(2, 16)

        for (segment in segments) {
            if (segment.translatedText.isBlank()) continue
            val medianBg = cleanRegionByBorderMedian(
                bitmap = workingBitmap,
                box = segment.rect,
                dilationIterations = safeDilation,
                borderThicknessPx = safeBorder
            )
            fillColorsById[segment.id] = medianBg
        }

        for (segment in segments) {
            val text = segment.translatedText.trim()
            if (text.isEmpty()) continue
            val bgArgb = fillColorsById[segment.id] ?: Color.WHITE
            drawAutoFitText(
                canvas = canvas,
                box = segment.rect,
                text = text,
                backgroundArgb = bgArgb,
                typeface = typeface
            )
        }

        return RenderOutcome(
            renderedBitmap = workingBitmap,
            usedCustomFont = usedCustomFont
        )
    }

    private fun resolveTypeface(fontFile: File?): Pair<Typeface, Boolean> {
        if (fontFile != null && fontFile.exists() && fontFile.length() > 0L) {
            val loaded = runCatching { Typeface.createFromFile(fontFile) }.getOrNull()
            if (loaded != null) {
                return loaded to true
            }
        }
        return Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD) to false
    }

    private fun cleanRegionByBorderMedian(
        bitmap: Bitmap,
        box: BoxRect,
        dilationIterations: Int,
        borderThicknessPx: Int
    ): Int {
        val imgW = bitmap.width
        val imgH = bitmap.height
        val safeBox = box.clamp(imgW, imgH)
        if (safeBox.width < 4 || safeBox.height < 4) return Color.WHITE

        val outerLeft = max(0, safeBox.left - borderThicknessPx)
        val outerTop = max(0, safeBox.top - borderThicknessPx)
        val outerRight = min(imgW, safeBox.right + borderThicknessPx)
        val outerBottom = min(imgH, safeBox.bottom + borderThicknessPx)

        val patchW = outerRight - outerLeft
        val patchH = outerBottom - outerTop
        if (patchW <= 0 || patchH <= 0) return Color.WHITE

        val patchPixels = IntArray(patchW * patchH)
        bitmap.getPixels(patchPixels, 0, patchW, outerLeft, outerTop, patchW, patchH)

        val innerL = safeBox.left - outerLeft
        val innerT = safeBox.top - outerTop
        val innerR = safeBox.right - outerLeft
        val innerB = safeBox.bottom - outerTop

        val medianBg = computeOuterBorderMedianColor(
            patch = patchPixels,
            patchW = patchW,
            patchH = patchH,
            innerL = innerL,
            innerT = innerT,
            innerR = innerR,
            innerB = innerB
        )

        val bgR = (medianBg shr 16) and 0xFF
        val bgG = (medianBg shr 8) and 0xFF
        val bgB = medianBg and 0xFF
        val bgLuma = (0.299f * bgR + 0.587f * bgG + 0.114f * bgB)

        val innerW = innerR - innerL
        val innerH = innerB - innerT
        val innerCount = innerW * innerH
        val mask = ByteArray(innerCount)

        // Deteksi piksel teks berdasarkan selisih warna/luminansi terhadap warna median tepi luar
        var maxDist = 0
        for (y in 0 until innerH) {
            val rowOffset = (innerT + y) * patchW + innerL
            for (x in 0 until innerW) {
                val pixel = patchPixels[rowOffset + x]
                val d = colorDistanceL1(pixel, bgR, bgG, bgB)
                if (d > maxDist) maxDist = d
            }
        }

        val threshold = when {
            maxDist < 36 -> 18
            bgLuma > 180f -> 48
            bgLuma < 75f -> 48
            else -> 42
        }

        for (y in 0 until innerH) {
            val rowOffset = (innerT + y) * patchW + innerL
            val maskRow = y * innerW
            for (x in 0 until innerW) {
                val pixel = patchPixels[rowOffset + x]
                if (colorDistanceL1(pixel, bgR, bgG, bgB) >= threshold) {
                    mask[maskRow + x] = 1
                }
            }
        }

        val dilatedMask = dilateBinaryMask(mask, innerW, innerH, dilationIterations)

        // Timpa area mask yang telah didilasi dengan warna median tepi luar
        for (y in 0 until innerH) {
            val rowOffset = (innerT + y) * patchW + innerL
            val maskRow = y * innerW
            for (x in 0 until innerW) {
                if (dilatedMask[maskRow + x].toInt() != 0) {
                    patchPixels[rowOffset + x] = medianBg
                }
            }
        }

        bitmap.setPixels(patchPixels, 0, patchW, outerLeft, outerTop, patchW, patchH)
        return medianBg
    }

    private fun computeOuterBorderMedianColor(
        patch: IntArray,
        patchW: Int,
        patchH: Int,
        innerL: Int,
        innerT: Int,
        innerR: Int,
        innerB: Int
    ): Int {
        val histR = IntArray(256)
        val histG = IntArray(256)
        val histB = IntArray(256)
        var sampleCount = 0

        for (y in 0 until patchH) {
            val rowOffset = y * patchW
            val insideY = y in innerT until innerB
            for (x in 0 until patchW) {
                if (insideY && x in innerL until innerR) continue
                val p = patch[rowOffset + x]
                histR[(p shr 16) and 0xFF]++
                histG[(p shr 8) and 0xFF]++
                histB[p and 0xFF]++
                sampleCount++
            }
        }

        if (sampleCount == 0) return Color.WHITE
        val medR = findHistogramMedian(histR, sampleCount)
        val medG = findHistogramMedian(histG, sampleCount)
        val medB = findHistogramMedian(histB, sampleCount)
        return Color.rgb(medR, medG, medB)
    }

    private fun findHistogramMedian(histogram: IntArray, totalSamples: Int): Int {
        val target = totalSamples / 2
        var cumulative = 0
        for (value in 0..255) {
            cumulative += histogram[value]
            if (cumulative > target) {
                return value
            }
        }
        return 255
    }

    private fun colorDistanceL1(pixel: Int, refR: Int, refG: Int, refB: Int): Int {
        val r = (pixel shr 16) and 0xFF
        val g = (pixel shr 8) and 0xFF
        val b = pixel and 0xFF
        return abs(r - refR) + abs(g - refG) + abs(b - refB)
    }

    private fun dilateBinaryMask(
        initial: ByteArray,
        width: Int,
        height: Int,
        iterations: Int
    ): ByteArray {
        if (iterations <= 0) return initial
        var current = initial
        var next = ByteArray(initial.size)

        for (step in 0 until iterations) {
            System.arraycopy(current, 0, next, 0, current.size)
            for (y in 0 until height) {
                val yMin = max(0, y - 1)
                val yMax = min(height - 1, y + 1)
                val rowIdx = y * width
                for (x in 0 until width) {
                    if (current[rowIdx + x].toInt() != 0) continue
                    val xMin = max(0, x - 1)
                    val xMax = min(width - 1, x + 1)
                    var hit = false
                    outer@ for (ny in yMin..yMax) {
                        val nRow = ny * width
                        for (nx in xMin..xMax) {
                            if (current[nRow + nx].toInt() != 0) {
                                hit = true
                                break@outer
                            }
                        }
                    }
                    if (hit) {
                        next[rowIdx + x] = 1
                    }
                }
            }
            val swap = current
            current = next
            next = swap
        }

        return current
    }

    private fun drawAutoFitText(
        canvas: Canvas,
        box: BoxRect,
        text: String,
        backgroundArgb: Int,
        typeface: Typeface
    ) {
        val padX = max(3, (box.width * 0.08f).toInt())
        val padY = max(3, (box.height * 0.08f).toInt())
        val availableW = max(8, box.width - padX * 2)
        val availableH = max(8, box.height - padY * 2)

        val bgLuma = 0.299f * Color.red(backgroundArgb) +
            0.587f * Color.green(backgroundArgb) +
            0.114f * Color.blue(backgroundArgb)

        val textColor = if (bgLuma >= 135f) Color.rgb(18, 18, 18) else Color.rgb(250, 250, 250)
        val strokeColor = if (bgLuma >= 135f) Color.argb(200, 255, 255, 255) else Color.argb(220, 0, 0, 0)

        val textPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
            this.typeface = typeface
            color = textColor
            textSize = 12f
        }

        // Beri ruang sedikit agar outline/stroke tidak terpotong tepi kotak balon
        val minSizePx = min(8f, max(5f, availableH * 0.40f))
        val maxSizePx = min(40f, max(minSizePx, availableH * 0.55f))
        val innerFitW = max(6, availableW - 2)
        val innerFitH = max(6, availableH - 2)

        val fittedLayout = findBestStaticLayout(
            text = text,
            paint = textPaint,
            maxWidth = innerFitW,
            maxHeight = innerFitH,
            minSizePx = minSizePx,
            maxSizePx = maxSizePx
        )

        val drawX = box.left + padX + max(0f, (availableW - fittedLayout.width) * 0.5f)
        val drawY = box.top + padY + max(0f, (availableH - fittedLayout.height) * 0.5f)

        canvas.save()
        canvas.clipRect(box.left, box.top, box.right, box.bottom)
        canvas.translate(drawX, drawY)

        // Gambar outline tipis terlebih dahulu agar tetap terbaca pada latar tidak rata
        val strokePaint = TextPaint(textPaint).apply {
            style = Paint.Style.STROKE
            strokeJoin = Paint.Join.ROUND
            strokeWidth = max(1.5f, textPaint.textSize * 0.14f)
            color = strokeColor
        }
        val strokeLayout = buildStaticLayout(text, strokePaint, innerFitW)
        strokeLayout.draw(canvas)

        fittedLayout.draw(canvas)
        canvas.restore()
    }

    private fun findBestStaticLayout(
        text: String,
        paint: TextPaint,
        maxWidth: Int,
        maxHeight: Int,
        minSizePx: Float,
        maxSizePx: Float
    ): StaticLayout {
        var low = minSizePx
        var high = maxSizePx
        var bestSize = minSizePx

        // Binary search 10 iterasi untuk ukuran font optimal yang muat secara lebar & tinggi
        repeat(10) {
            val mid = (low + high) * 0.5f
            paint.textSize = mid
            val probe = buildStaticLayout(text, paint, maxWidth)
            if (probe.height <= maxHeight && !hasOverwideLine(probe, maxWidth.toFloat())) {
                bestSize = mid
                low = mid
            } else {
                high = mid
            }
        }

        paint.textSize = bestSize
        var layout = buildStaticLayout(text, paint, maxWidth)

        // Jika teks panjang masih melebihi batas pada minSizePx, kecilkan bertahap sampai muat
        while (bestSize > 4f && (layout.height > maxHeight || hasOverwideLine(layout, maxWidth.toFloat()))) {
            bestSize = max(4f, bestSize - 0.5f)
            paint.textSize = bestSize
            layout = buildStaticLayout(text, paint, maxWidth)
        }

        return layout
    }

    private fun hasOverwideLine(layout: StaticLayout, maxWidth: Float): Boolean {
        for (line in 0 until layout.lineCount) {
            if (layout.getLineWidth(line) > maxWidth + 0.5f) {
                return true
            }
        }
        return false
    }

    private fun buildStaticLayout(
        text: String,
        paint: TextPaint,
        widthPx: Int
    ): StaticLayout {
        val safeWidth = max(1, widthPx)
        return StaticLayout.Builder
            .obtain(text, 0, text.length, paint, safeWidth)
            .setAlignment(Layout.Alignment.ALIGN_CENTER)
            .setBreakStrategy(Layout.BREAK_STRATEGY_BALANCED)
            .setHyphenationFrequency(Layout.HYPHENATION_FREQUENCY_NONE)
            .setLineSpacing(0f, 1.06f)
            .setIncludePad(false)
            .build()
    }
}

data class RenderOutcome(
    val renderedBitmap: Bitmap,
    val usedCustomFont: Boolean
)

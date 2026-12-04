package com.openscan.docscan.core

/**
 * 拍摄实时引导：只检测**管线事后修不回来**的拍摄问题。
 *
 * 判据来自 21 张真机原图的离线试算（tools/benchmark/real_pairs/capture_guide_eval.py）：
 *
 * | 判据 | 命中 | 不命中 |
 * |---|---|---|
 * | 过曝 mean>210 | p06（纸面糊成一片 218） | 其余 ≤189 |
 * | 高光块 >0.15% | p14(1.05%) / p15(0.91%) 真·高光压字 | 零星亮点 p04~p21 最大 0.06% |
 * | 过暗 mean<95 | 无（p14 106 是最暗） | — |
 * | 纸太小 page<0.35 | 无（最小 0.48） | — |
 *
 * 关键：高光用**最大连通块占比**而不是总占比。总占比无法区分「成片高光压字」
 * 与「纸面零星的高光噪点」（p19/p20/p21 总占比 0.7~0.9% 却都是散点），
 * 连通块一把就分开了（1.05% vs 0.06%，17 倍差距）。
 *
 * 不做的事（都有实测依据）：
 * - **不做倾斜提示**：几何管线已有 quad 拉正 + 去斜，3° 内可修；掩膜 PCA 在真实照片上
 *   把 p10 原图估成 23°，纯误报。
 * - **不做模糊提示**：Laplacian 方差在 320px 上不具区分度（自然图 665~15117，
 *   人为高斯 k=3→9 仅从 1573 掉到 1196）。
 * - 宁可漏报不可误报：引导错一次，用户就不再信。
 *
 * 单帧开销约 1~2ms（~200px 长边降采样 + 两次连通域），可跑在分析线程。
 */
object CaptureAdvisor {

    enum class Hint {
        /** 成片镜面高光压在文字上，OCR 会掉字 */
        GLARE,

        /** 整体过暗，噪点大、对比不足 */
        TOO_DARK,

        /** 整体过曝，纸面糊成一片 */
        OVEREXPOSED,

        /** 纸张在画面里太小，分辨率不够 */
        TOO_FAR
    }

    data class Snapshot(
        val hint: Hint?,
        val mean: Int,
        /** 最大高光连通块占全画面比例 */
        val glareBlob: Float,
        /** 最大纸面连通域占全画面比例 */
        val pageFrac: Float
    )

    /** 镜面高光阈值：正常曝光的纸面到不了，只有直射反光会顶到 */
    private const val SPEC_HI = 250

    /** 高光连通块占比告警线。p14=0.0105 / p15=0.0091 命中，最大误报 0.0006 */
    private const val GLARE_BLOB_MIN = 0.0015f

    /** 纸面中位亮度超过此值，饱和区属于整体过曝而非局部高光 */
    private const val HOT_MEAN = 220

    private const val DARK_MEAN = 95
    private const val BRIGHT_MEAN = 210
    private const val PAGE_FRAC_MIN = 0.35f

    /** 降采样目标长边 */
    private const val TARGET_LONG = 200

    /**
     * 分析一帧 Y 平面（亮度）。
     *
     * @param luma Y 平面字节，长度至少 rowStride * height
     * @param rowStride 每行字节跨度（YUV_420_888 的 Y 平面常带 padding）
     */
    fun analyze(luma: ByteArray, width: Int, height: Int, rowStride: Int): Snapshot {
        if (width <= 0 || height <= 0 || rowStride < width) {
            return Snapshot(null, 0, 0f, 0f)
        }
        val step = maxOf(1, (maxOf(width, height) + TARGET_LONG - 1) / TARGET_LONG)
        val sw = width / step
        val sh = height / step
        if (sw < 8 || sh < 8) return Snapshot(null, 0, 0f, 0f)

        // 单趟采样：直方图 + 均值 + 饱和掩膜
        val n = sw * sh
        val grid = IntArray(n)
        val hist = IntArray(256)
        val satMask = BooleanArray(n)
        var sum = 0L
        var i = 0
        for (y in 0 until sh) {
            val rowBase = y * step * rowStride
            for (x in 0 until sw) {
                val idx = rowBase + x * step
                val v = if (idx < luma.size) luma[idx].toInt() and 0xFF else 0
                grid[i] = v
                hist[v]++
                sum += v
                if (v > SPEC_HI) satMask[i] = true
                i++
            }
        }
        val mean = (sum / n).toInt()
        val median = medianOf(hist, n)
        val glareBlob = largestComponentFrac(satMask, sw, sh)

        // 纸面区域：Otsu 分出亮区，取最大连通域
        val thr = otsuOf(hist, n)
        val pageMask = BooleanArray(n)
        for (k in 0 until n) pageMask[k] = grid[k] > thr
        val pageFrac = largestComponentFrac(pageMask, sw, sh)

        val hint = when {
            mean > BRIGHT_MEAN -> Hint.OVEREXPOSED
            glareBlob > GLARE_BLOB_MIN && median < HOT_MEAN -> Hint.GLARE
            mean < DARK_MEAN -> Hint.TOO_DARK
            pageFrac < PAGE_FRAC_MIN -> Hint.TOO_FAR
            else -> null
        }
        return Snapshot(hint, mean, glareBlob, pageFrac)
    }

    private fun medianOf(hist: IntArray, total: Int): Int {
        val half = total / 2
        var acc = 0
        for (v in 0 until 256) {
            acc += hist[v]
            if (acc >= half) return v
        }
        return 255
    }

    /** 大津法阈值 */
    private fun otsuOf(hist: IntArray, total: Int): Int {
        var sumAll = 0.0
        for (v in 0 until 256) sumAll += v.toDouble() * hist[v]
        var sumB = 0.0
        var wB = 0
        var best = -1.0
        var thr = 128
        for (v in 0 until 256) {
            wB += hist[v]
            if (wB == 0) continue
            val wF = total - wB
            if (wF == 0) break
            sumB += v.toDouble() * hist[v]
            val mB = sumB / wB
            val mF = (sumAll - sumB) / wF
            val between = wB.toDouble() * wF * (mB - mF) * (mB - mF)
            if (between > best) {
                best = between
                thr = v
            }
        }
        return thr
    }

    /** 4 连通最大连通域占采样点比例 */
    private fun largestComponentFrac(mask: BooleanArray, sw: Int, sh: Int): Float {
        val total = sw * sh
        var fg = 0
        for (m in mask) if (m) fg++
        if (fg == 0) return 0f

        val visited = BooleanArray(total)
        val stack = IntArray(fg)
        var best = 0
        for (start in 0 until total) {
            if (!mask[start] || visited[start]) continue
            var top = 0
            stack[top++] = start
            visited[start] = true
            var area = 0
            while (top > 0) {
                val cur = stack[--top]
                area++
                val cx = cur % sw
                if (cx > 0) top = push(mask, visited, stack, top, cur - 1)
                if (cx < sw - 1) top = push(mask, visited, stack, top, cur + 1)
                if (cur >= sw) top = push(mask, visited, stack, top, cur - sw)
                if (cur + sw < total) top = push(mask, visited, stack, top, cur + sw)
            }
            if (area > best) best = area
        }
        return best.toFloat() / total
    }

    private fun push(
        mask: BooleanArray,
        visited: BooleanArray,
        stack: IntArray,
        top: Int,
        i: Int
    ): Int {
        if (mask[i] && !visited[i]) {
            visited[i] = true
            stack[top] = i
            return top + 1
        }
        return top
    }
}

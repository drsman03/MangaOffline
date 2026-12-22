package com.app.manga.llm

/**
 * Jembatan JNI tipis menuju llama.cpp (native library: libmanga_llama_jni.so).
 * Handle bertipe Long merepresentasikan pointer struct sesi di sisi C++.
 * Nilai 0L berarti tidak ada model GGUF yang sedang berada di RAM.
 */
object LlamaNativeBridge {

    init {
        System.loadLibrary("manga_llama_jni")
    }

    external fun nativeLoadModel(
        modelPath: String,
        nCtx: Int,
        nThreads: Int
    ): Long

    external fun nativeGenerate(
        sessionHandle: Long,
        prompt: String,
        maxNewTokens: Int,
        temperature: Float,
        repeatPenalty: Float
    ): String

    external fun nativeUnloadModel(sessionHandle: Long)

    external fun nativeGetSystemInfo(): String
}

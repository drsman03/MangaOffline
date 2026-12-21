# Pertahankan jembatan JNI llama.cpp agar nama metode native tidak di-obfuscate
-keep class com.app.manga.llm.LlamaNativeBridge {
    native <methods>;
}

-keepclasseswithmembernames class * {
    native <methods>;
}

# Pertahankan class runtime ONNX Runtime Android
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# Pertahankan enum & model kontrak yang dipakai di UI/pipeline
-keep class com.app.manga.model.** { *; }

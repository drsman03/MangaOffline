cmake_minimum_required(VERSION 3.22.1)
project(manga_llama_jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Pastikan hanya ABI arm64-v8a yang dikompilasi untuk perangkat target
if(NOT ANDROID_ABI STREQUAL "arm64-v8a")
    message(WARNING "Proyek ini dioptimalkan khusus untuk arm64-v8a. ABI saat ini: ${ANDROID_ABI}")
endif()

# Lokasi sumber llama.cpp (di-clone otomatis oleh GitHub Actions ke app/src/main/cpp/third_party/llama.cpp)
set(LLAMA_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp")
if(NOT EXISTS "${LLAMA_SRC_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "Sumber llama.cpp tidak ditemukan di ${LLAMA_SRC_DIR}. "
        "Clone versi v1.0.0 ke direktori tersebut sebelum build."
    )
endif()

# Konfigurasi build super ringan & statis untuk Android CPU-only (RAM 4 GB)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_SRC_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama_build" EXCLUDE_FROM_ALL)

find_library(LOG_LIB log REQUIRED)
find_library(ANDROID_LIB android REQUIRED)

add_library(manga_llama_jni SHARED
    llama_jni.cpp
)

target_include_directories(manga_llama_jni PRIVATE
    "${LLAMA_SRC_DIR}/include"
    "${LLAMA_SRC_DIR}/ggml/include"
)

target_compile_options(manga_llama_jni PRIVATE
    -O3
    -Wall
    -Wextra
    -fvisibility=hidden
)

target_link_options(manga_llama_jni PRIVATE
    "-Wl,-z,max-page-size=16384"
)

target_link_libraries(manga_llama_jni PRIVATE
    llama
    ${ANDROID_LIB}
    ${LOG_LIB}
)

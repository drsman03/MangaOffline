#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "llama.h"

#define LOG_TAG "MangaLlamaJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

constexpr int32_t kMinCtx = 256;
constexpr int32_t kMaxCtx = 1024;
constexpr int32_t kMinThreads = 1;
constexpr int32_t kMaxThreads = 4;
constexpr int32_t kMaxBatchSize = 256;
constexpr float kMaxTemperature = 0.2f;
constexpr float kMinRepeatPenalty = 1.0f;
constexpr float kMaxRepeatPenalty = 1.5f;
constexpr int32_t kPenaltyLastN = 64;
constexpr int32_t kMaxOutputTokensLimit = 512;

std::mutex g_backend_mutex;
int32_t g_active_sessions = 0;

struct LlamaSession {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    std::vector<llama_token> stop_tokens;
    int32_t n_ctx = kMaxCtx;
    int32_t n_threads = kMaxThreads;
    int32_t n_batch = kMaxBatchSize;
};

void retain_backend() {
    std::lock_guard<std::mutex> lock(g_backend_mutex);
    if (g_active_sessions == 0) {
        llama_backend_init();
    }
    ++g_active_sessions;
}

void release_backend() {
    std::lock_guard<std::mutex> lock(g_backend_mutex);
    if (g_active_sessions > 0) {
        --g_active_sessions;
        if (g_active_sessions == 0) {
            llama_backend_free();
        }
    }
}

std::string jstring_to_utf8(JNIEnv * env, jstring input) {
    if (input == nullptr) {
        return {};
    }
    const char * raw = env->GetStringUTFChars(input, nullptr);
    if (raw == nullptr) {
        return {};
    }
    std::string copy(raw);
    env->ReleaseStringUTFChars(input, raw);
    return copy;
}

// Membersihkan byte UTF-8 tidak lengkap agar ART CheckJNI tidak abort saat NewStringUTF.
std::string sanitize_utf8(const std::string & raw) {
    std::string out;
    out.reserve(raw.size());

    size_t i = 0;
    const size_t n = raw.size();
    while (i < n) {
        const auto c = static_cast<unsigned char>(raw[i]);
        if (c < 0x80) {
            out.push_back(raw[i]);
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            const auto c1 = static_cast<unsigned char>(raw[i + 1]);
            if ((c1 & 0xC0) == 0x80 && c >= 0xC2) {
                out.append(raw, i, 2);
                i += 2;
            } else {
                i += 1;
            }
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            const auto c1 = static_cast<unsigned char>(raw[i + 1]);
            const auto c2 = static_cast<unsigned char>(raw[i + 2]);
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
                out.append(raw, i, 3);
                i += 3;
            } else {
                i += 1;
            }
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            const auto c1 = static_cast<unsigned char>(raw[i + 1]);
            const auto c2 = static_cast<unsigned char>(raw[i + 2]);
            const auto c3 = static_cast<unsigned char>(raw[i + 3]);
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
                out.append(raw, i, 4);
                i += 4;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }

    return out;
}

std::vector<llama_token> tokenize_prompt(const llama_vocab * vocab, const std::string & text) {
    if (text.empty()) {
        return {};
    }
    const int32_t estimated = static_cast<int32_t>(text.size()) + 16;
    std::vector<llama_token> tokens(static_cast<size_t>(estimated));

    int32_t count = llama_tokenize(
        vocab,
        text.c_str(),
        static_cast<int32_t>(text.size()),
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        /* add_special = */ false,
        /* parse_special = */ true
    );

    if (count < 0) {
        tokens.resize(static_cast<size_t>(-count) + 4);
        count = llama_tokenize(
            vocab,
            text.c_str(),
            static_cast<int32_t>(text.size()),
            tokens.data(),
            static_cast<int32_t>(tokens.size()),
            /* add_special = */ false,
            /* parse_special = */ true
        );
    }

    if (count <= 0) {
        return {};
    }
    tokens.resize(static_cast<size_t>(count));
    return tokens;
}

void collect_stop_token(
    const llama_vocab * vocab,
    const char * token_text,
    std::vector<llama_token> & out
) {
    if (vocab == nullptr || token_text == nullptr) {
        return;
    }
    llama_token tmp[8];
    const int32_t count = llama_tokenize(
        vocab,
        token_text,
        static_cast<int32_t>(std::strlen(token_text)),
        tmp,
        static_cast<int32_t>(sizeof(tmp) / sizeof(tmp[0])),
        /* add_special = */ false,
        /* parse_special = */ true
    );
    if (count == 1) {
        if (std::find(out.begin(), out.end(), tmp[0]) == out.end()) {
            out.push_back(tmp[0]);
        }
    }
}

bool is_stop_token(const LlamaSession * session, llama_token tok) {
    return std::find(session->stop_tokens.begin(), session->stop_tokens.end(), tok) != session->stop_tokens.end();
}

void destroy_session(LlamaSession * session) {
    if (session == nullptr) {
        return;
    }
    if (session->ctx != nullptr) {
        llama_free(session->ctx);
        session->ctx = nullptr;
    }
    if (session->model != nullptr) {
        llama_model_free(session->model);
        session->model = nullptr;
    }
    session->vocab = nullptr;
    session->stop_tokens.clear();
    delete session;
    release_backend();
}

bool contains_stop_marker(const std::string & text, size_t & cut_pos) {
    static const char * kMarkers[] = {
        "<|im_end|>",
        "<|endoftext|>",
        "<|im_start|>"
    };
    for (const char * marker : kMarkers) {
        const size_t pos = text.find(marker);
        if (pos != std::string::npos) {
            cut_pos = pos;
            return true;
        }
    }
    return false;
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_app_manga_llm_LlamaNativeBridge_nativeLoadModel(
    JNIEnv * env,
    jobject /* thiz */,
    jstring model_path_j,
    jint n_ctx_j,
    jint n_threads_j
) {
    const std::string model_path = jstring_to_utf8(env, model_path_j);
    if (model_path.empty()) {
        LOGE("Path model GGUF kosong.");
        return 0L;
    }

    const int32_t clamped_ctx = std::clamp(static_cast<int32_t>(n_ctx_j), kMinCtx, kMaxCtx);
    const int32_t clamped_threads = std::clamp(static_cast<int32_t>(n_threads_j), kMinThreads, kMaxThreads);
    const int32_t clamped_batch = std::min(clamped_ctx, kMaxBatchSize);

    retain_backend();

    auto * session = new LlamaSession();
    session->n_ctx = clamped_ctx;
    session->n_threads = clamped_threads;
    session->n_batch = clamped_batch;

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    // mmap aktif + mlock mati agar kernel Linux bisa melepas halaman model di HP RAM 4 GB
    // model_params.use_mmap = true;
    // model_params.use_mlock = false;


    session->model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (session->model == nullptr) {
        LOGE("llama_model_load_from_file gagal untuk: %s", model_path.c_str());
        destroy_session(session);
        return 0L;
    }

    session->vocab = llama_model_get_vocab(session->model);
    if (session->vocab == nullptr) {
        LOGE("llama_model_get_vocab mengembalikan null.");
        destroy_session(session);
        return 0L;
    }

    collect_stop_token(session->vocab, "<|im_end|>", session->stop_tokens);
    collect_stop_token(session->vocab, "<|endoftext|>", session->stop_tokens);
    collect_stop_token(session->vocab, "<|im_start|>", session->stop_tokens);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(clamped_ctx);
    ctx_params.n_batch = static_cast<uint32_t>(clamped_batch);
    ctx_params.n_ubatch = static_cast<uint32_t>(clamped_batch);
    ctx_params.n_threads = clamped_threads;
    ctx_params.n_threads_batch = clamped_threads;
    ctx_params.no_perf = true;

    session->ctx = llama_init_from_model(session->model, ctx_params);
    if (session->ctx == nullptr) {
        LOGE("llama_init_from_model gagal.");
        destroy_session(session);
        return 0L;
    }

    LOGI(
        "Model GGUF dimuat: n_ctx=%d n_threads=%d n_batch=%d stop_tokens=%zu",
        clamped_ctx,
        clamped_threads,
        clamped_batch,
        session->stop_tokens.size()
    );
    return reinterpret_cast<jlong>(session);
}

JNIEXPORT jstring JNICALL
Java_com_app_manga_llm_LlamaNativeBridge_nativeGenerate(
    JNIEnv * env,
    jobject /* thiz */,
    jlong handle,
    jstring prompt_j,
    jint max_new_tokens_j,
    jfloat temperature_j,
    jfloat repeat_penalty_j
) {
    if (handle == 0L) {
        return env->NewStringUTF("");
    }

    auto * session = reinterpret_cast<LlamaSession *>(handle);
    if (session->ctx == nullptr || session->vocab == nullptr) {
        return env->NewStringUTF("");
    }

    const std::string prompt = jstring_to_utf8(env, prompt_j);
    if (prompt.empty()) {
        return env->NewStringUTF("");
    }

    // Bersihkan memori KV dari balon sebelumnya agar tidak melebihi batas n_ctx = 1024
    llama_memory_clear(llama_get_memory(session->ctx), true);

    std::vector<llama_token> prompt_tokens = tokenize_prompt(session->vocab, prompt);
    if (prompt_tokens.empty()) {
        LOGE("Tokenisasi prompt menghasilkan 0 token.");
        return env->NewStringUTF("");
    }

    const int32_t max_prompt_tokens = session->n_ctx - 64;
    if (static_cast<int32_t>(prompt_tokens.size()) > max_prompt_tokens) {
        prompt_tokens.resize(static_cast<size_t>(max_prompt_tokens));
    }

    const int32_t n_prompt = static_cast<int32_t>(prompt_tokens.size());
    int32_t remaining_ctx = session->n_ctx - n_prompt - 4;
    if (remaining_ctx <= 0) {
        return env->NewStringUTF("");
    }

    const int32_t target_new_tokens = std::clamp(
        static_cast<int32_t>(max_new_tokens_j),
        1,
        std::min(remaining_ctx, kMaxOutputTokensLimit)
    );

    // Prefill prompt bertahap sesuai ukuran n_batch agar aman dari batas buffer
    for (int32_t offset = 0; offset < n_prompt; offset += session->n_batch) {
        const int32_t chunk_len = std::min(session->n_batch, n_prompt - offset);
        llama_batch chunk = llama_batch_get_one(prompt_tokens.data() + offset, chunk_len);
        const int32_t rc = llama_decode(session->ctx, chunk);
        if (rc != 0) {
            LOGE("llama_decode prefill gagal dengan kode %d", rc);
            return env->NewStringUTF("");
        }
    }

    const float clamped_temp = std::clamp(static_cast<float>(temperature_j), 0.0f, kMaxTemperature);
    const float clamped_repeat_penalty = std::clamp(
        static_cast<float>(repeat_penalty_j),
        kMinRepeatPenalty,
        kMaxRepeatPenalty
    );
    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * sampler = llama_sampler_chain_init(sparams);

    // Terapkan top_k sebelum penalties agar lebih cepat di CPU Android (vocab Qwen2.5 > 150k)
    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(20));
    if (clamped_repeat_penalty > 1.0f) {
        const int32_t n_vocab = llama_vocab_n_tokens(session->vocab);
        llama_sampler_chain_add(
            sampler,
            llama_sampler_init_penalties(n_vocab, kPenaltyLastN, clamped_repeat_penalty, 0.0f, 0.0f)
        );
    }

    if (clamped_temp <= 0.01f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(clamped_temp));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(42u));
    }

    std::string generated;
    generated.reserve(1024);
    char piece_buffer[256];

    for (int32_t step = 0; step < target_new_tokens; ++step) {
        // llama_sampler_sample otomatis memanggil llama_sampler_accept untuk riwayat penalty
        const llama_token next_tok = llama_sampler_sample(sampler, session->ctx, -1);
        if (llama_vocab_is_eog(session->vocab, next_tok) || is_stop_token(session, next_tok)) {
            break;
        }

        const int32_t piece_len = llama_token_to_piece(
            session->vocab,
            next_tok,
            piece_buffer,
            static_cast<int32_t>(sizeof(piece_buffer)),
            0,
            false
        );
        if (piece_len > 0) {
            generated.append(piece_buffer, static_cast<size_t>(piece_len));
            size_t stop_pos = 0;
            if (contains_stop_marker(generated, stop_pos)) {
                generated.resize(stop_pos);
                break;
            }
        }

        llama_token single = next_tok;
        llama_batch next_batch = llama_batch_get_one(&single, 1);
        const int32_t rc = llama_decode(session->ctx, next_batch);
        if (rc != 0) {
            LOGE("llama_decode generasi berhenti pada step %d (rc=%d)", step, rc);
            break;
        }
    }

    llama_sampler_free(sampler);

    const std::string safe_utf8 = sanitize_utf8(generated);
    return env->NewStringUTF(safe_utf8.c_str());
}

JNIEXPORT void JNICALL
Java_com_app_manga_llm_LlamaNativeBridge_nativeUnloadModel(
    JNIEnv * /* env */,
    jobject /* thiz */,
    jlong handle
) {
    if (handle == 0L) {
        return;
    }
    auto * session = reinterpret_cast<LlamaSession *>(handle);
    destroy_session(session);
    LOGI("Model GGUF di-unload dan memori native dibebaskan.");
}

JNIEXPORT jstring JNICALL
Java_com_app_manga_llm_LlamaNativeBridge_nativeGetSystemInfo(
    JNIEnv * env,
    jobject /* thiz */
) {
    const char * info = llama_print_system_info();
    return env->NewStringUTF(info != nullptr ? info : "llama.cpp");
}

} // extern "C"

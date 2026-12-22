#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <chrono>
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
    if (g_active_sessions == 0) llama_backend_init();
    ++g_active_sessions;
}

void release_backend() {
    std::lock_guard<std::mutex> lock(g_backend_mutex);
    if (g_active_sessions > 0 && --g_active_sessions == 0) llama_backend_free();
}

std::string jstring_to_utf8(JNIEnv * env, jstring input) {
    if (input == nullptr) return {};
    const char * raw = env->GetStringUTFChars(input, nullptr);
    if (raw == nullptr) return {};
    std::string copy(raw);
    env->ReleaseStringUTFChars(input, raw);
    return copy;
}

std::string sanitize_utf8(const std::string & raw) {
    std::string out;
    out.reserve(raw.size());
    size_t i = 0;
    const size_t n = raw.size();
    while (i < n) {
        const auto c = static_cast<unsigned char>(raw[i]);
        if (c < 0x80) {
            out.push_back(raw[i++]);
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n && c >= 0xC2 &&
                   (static_cast<unsigned char>(raw[i + 1]) & 0xC0) == 0x80) {
            out.append(raw, i, 2);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n &&
                   (static_cast<unsigned char>(raw[i + 1]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(raw[i + 2]) & 0xC0) == 0x80) {
            out.append(raw, i, 3);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n &&
                   (static_cast<unsigned char>(raw[i + 1]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(raw[i + 2]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(raw[i + 3]) & 0xC0) == 0x80) {
            out.append(raw, i, 4);
            i += 4;
        } else {
            ++i;
        }
    }
    return out;
}

std::vector<llama_token> tokenize_prompt(const llama_vocab * vocab, const std::string & text) {
    if (text.empty()) return {};
    std::vector<llama_token> tokens(text.size() + 16);
    int32_t count = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                   tokens.data(), static_cast<int32_t>(tokens.size()), false, true);
    if (count < 0) {
        tokens.resize(static_cast<size_t>(-count) + 4);
        count = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), false, true);
    }
    if (count <= 0) return {};
    tokens.resize(static_cast<size_t>(count));
    return tokens;
}

void collect_stop_token(const llama_vocab * vocab, const char * text, std::vector<llama_token> & out) {
    if (vocab == nullptr || text == nullptr) return;
    llama_token tmp[4];
    const int32_t count = llama_tokenize(vocab, text, static_cast<int32_t>(std::strlen(text)), tmp, 4, false, true);
    if (count == 1 && std::find(out.begin(), out.end(), tmp[0]) == out.end()) {
        out.push_back(tmp[0]);
    }
}

bool is_stop_token(const LlamaSession * s, llama_token tok) {
    return std::find(s->stop_tokens.begin(), s->stop_tokens.end(), tok) != s->stop_tokens.end();
}

void destroy_session(LlamaSession * s) {
    if (s == nullptr) return;
    if (s->ctx != nullptr) llama_free(s->ctx);
    if (s->model != nullptr) llama_model_free(s->model);
    delete s;
    release_backend();
}

bool contains_stop_marker(const std::string & text, size_t & cut_pos) {
    static const char * kMarkers[3] = {"<|im_end|>", "<|endoftext|>", "<|im_start|>"};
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
    JNIEnv * env, jobject, jstring model_path_j, jint n_ctx_j, jint n_threads_j
) {
    const std::string model_path = jstring_to_utf8(env, model_path_j);
    if (model_path.empty()) return 0L;

    const int32_t clamped_ctx = std::clamp(static_cast<int32_t>(n_ctx_j), kMinCtx, kMaxCtx);
    const int32_t clamped_threads = std::clamp(static_cast<int32_t>(n_threads_j), kMinThreads, kMaxThreads);
    const int32_t clamped_batch = std::min(clamped_ctx, kMaxBatchSize);

    retain_backend();
    auto * session = new LlamaSession();
    session->n_ctx = clamped_ctx;
    session->n_threads = clamped_threads;
    session->n_batch = clamped_batch;

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    session->model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (session->model == nullptr) {
        LOGE("llama_model_load_from_file gagal: %s", model_path.c_str());
        destroy_session(session);
        return 0L;
    }

    session->vocab = llama_model_get_vocab(session->model);
    if (session->vocab == nullptr) {
        destroy_session(session);
        return 0L;
    }

    collect_stop_token(session->vocab, "<|im_end|>", session->stop_tokens);
    collect_stop_token(session->vocab, "<|endoftext|>", session->stop_tokens);
    collect_stop_token(session->vocab, "<|im_start|>", session->stop_tokens);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(clamped_ctx);
    cparams.n_batch = static_cast<uint32_t>(clamped_batch);
    cparams.n_ubatch = static_cast<uint32_t>(clamped_batch);
    cparams.n_threads = clamped_threads;
    cparams.n_threads_batch = clamped_threads;
    cparams.no_perf = true;

    session->ctx = llama_init_from_model(session->model, cparams);
    if (session->ctx == nullptr) {
        LOGE("llama_init_from_model gagal.");
        destroy_session(session);
        return 0L;
    }
    LOGI("Model GGUF dimuat: n_ctx=%d n_threads=%d n_batch=%d", clamped_ctx, clamped_threads, clamped_batch);
    return reinterpret_cast<jlong>(session);
}

JNIEXPORT jstring JNICALL
Java_com_app_manga_llm_LlamaNativeBridge_nativeGenerate(
    JNIEnv * env, jobject, jlong handle, jstring prompt_j,
    jint max_new_tokens_j, jfloat temperature_j, jfloat repeat_penalty_j
) {
    if (handle == 0L) return env->NewStringUTF("");
    auto * session = reinterpret_cast<LlamaSession *>(handle);
    if (session->ctx == nullptr || session->vocab == nullptr) return env->NewStringUTF("");

    const std::string prompt = jstring_to_utf8(env, prompt_j);
    if (prompt.empty()) return env->NewStringUTF("");

    llama_memory_clear(llama_get_memory(session->ctx), false);
    std::vector<llama_token> prompt_tokens = tokenize_prompt(session->vocab, prompt);
    if (prompt_tokens.empty()) return env->NewStringUTF("");

    const int32_t max_prompt = session->n_ctx - 64;
    if (static_cast<int32_t>(prompt_tokens.size()) > max_prompt) {
        prompt_tokens.resize(static_cast<size_t>(max_prompt));
    }

    const int32_t n_prompt = static_cast<int32_t>(prompt_tokens.size());
    const int32_t remaining = session->n_ctx - n_prompt - 4;
    if (remaining <= 0) return env->NewStringUTF("");

    const int32_t target_new = std::clamp(
        static_cast<int32_t>(max_new_tokens_j), 1, std::min(remaining, kMaxOutputTokensLimit)
    );

    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t off = 0; off < n_prompt; off += session->n_batch) {
        const int32_t len = std::min(session->n_batch, n_prompt - off);
        llama_batch chunk = llama_batch_get_one(prompt_tokens.data() + off, len);
        if (llama_decode(session->ctx, chunk) != 0) return env->NewStringUTF("");
    }
    const auto t1 = std::chrono::steady_clock::now();

    const float temp = std::clamp(static_cast<float>(temperature_j), 0.0f, kMaxTemperature);
    const float rpen = std::clamp(static_cast<float>(repeat_penalty_j), kMinRepeatPenalty, kMaxRepeatPenalty);
    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * sampler = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(20));
    if (rpen > 1.0f) {
        llama_sampler_chain_add(
            sampler,
            llama_sampler_init_penalties(llama_vocab_n_tokens(session->vocab), kPenaltyLastN, rpen, 0.0f, 0.0f)
        );
    }
    if (temp <= 0.01f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(42u));
    }

    std::string generated;
    generated.reserve(512);
    char piece_buf[256];
    int32_t steps = 0;

    for (int32_t step = 0; step < target_new; ++step) {
        const llama_token tok = llama_sampler_sample(sampler, session->ctx, -1);
        if (llama_vocab_is_eog(session->vocab, tok) || is_stop_token(session, tok)) break;

        const int32_t plen = llama_token_to_piece(session->vocab, tok, piece_buf, 256, 0, false);
        if (plen > 0) {
            generated.append(piece_buf, static_cast<size_t>(plen));
            if (piece_buf[0] == '<' || generated.find("<|") != std::string::npos) {
                size_t stop_pos = 0;
                if (contains_stop_marker(generated, stop_pos)) {
                    generated.resize(stop_pos);
                    break;
                }
            }
        }
        ++steps;
        if (step + 1 >= target_new) break;

        llama_token single = tok;
        if (llama_decode(session->ctx, llama_batch_get_one(&single, 1)) != 0) break;
    }

    const auto t2 = std::chrono::steady_clock::now();
    const auto prefill_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    const auto decode_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
    LOGI("Prefill %d tok: %lld ms | Decode %d tok: %lld ms",
         n_prompt, static_cast<long long>(prefill_ms), steps, static_cast<long long>(decode_ms));

    llama_sampler_free(sampler);
    return env->NewStringUTF(sanitize_utf8(generated).c_str());
}

JNIEXPORT void JNICALL
Java_com_app_manga_llm_LlamaNativeBridge_nativeUnloadModel(JNIEnv *, jobject, jlong handle) {
    if (handle != 0L) destroy_session(reinterpret_cast<LlamaSession *>(handle));
}

JNIEXPORT jstring JNICALL
Java_com_app_manga_llm_LlamaNativeBridge_nativeGetSystemInfo(JNIEnv * env, jobject) {
    const char * info = llama_print_system_info();
    return env->NewStringUTF(info != nullptr ? info : "llama.cpp");
}

} // extern "C"

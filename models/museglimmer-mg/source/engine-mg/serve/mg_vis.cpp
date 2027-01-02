// mg_vis.cpp (22 Dec 2026): Muse Glimmer 1.5's picture encoder (llama.cpp's mtmd with the model's mmproj, on the CPU by
// default; --gpu puts the projector on the visible CUDA device, e.g. CUDA_VISIBLE_DEVICES=2) as a
// process that stays up, for mg_server.py. A picture becomes the encoder's rows (the ViT's grid after the 2x pixel-shuffle
// downsample, projected to the language model's width) plus the text tokens mtmd puts around it (< |image_start|> before,
// < |image_end|> after). Unlike m5n_vis (Pixtral: nothing before, [IMG_END] after), text chunks before the picture are kept.
// Protocol: a line "OUT<TAB>PICTURE" (paths). The rows go to OUT as one record the engine's GENI reads ('SVE1', n, nx = n, ny = 1,
// width, then n x width floats); the answer is one line "ok N MS NPRE PRE... POST..." (N rows, MS the encode time in ms, NPRE the
// number of PRE token ids that go before the picture, POST the token ids that follow it) or "err MESSAGE".
// Start it with CUDA_VISIBLE_DEVICES= (no CUDA context beside the engine).
//   mg_vis --model GLIMMER.gguf --mmproj MMPROJ.gguf [--threads N] [--max-tokens N]
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "gguf.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#ifdef MG_FAST_VIS
static bool vis_marker_tokens(const char * model, int & pre, int & post) {
    gguf_init_params gp{true, nullptr};
    gguf_context * g = gguf_init_from_file(model, gp);
    if (!g) return false;
    bool ok = false;
    const int64_t k = gguf_find_key(g, "tokenizer.ggml.tokens");
    if (k >= 0) {
        const size_t n = gguf_get_arr_n(g, k);
        int ip = -1, iq = -1;
        for (size_t i = 0; i < n; ++i) {
            const char * t = gguf_get_arr_str(g, k, i);
            if (!std::strcmp(t, "<|image_start|>")) ip = (int) i;
            else if (!std::strcmp(t, "<|image_end|>")) iq = (int) i;
        }
        if (ip >= 0 && iq >= 0) pre = ip, post = iq, ok = true;
    }
    gguf_free(g);
    return ok;
}
#endif

int main(int argc, char ** argv) {
    std::string model, mmproj;
    int threads = 16, max_tokens = 0;
    int arg_pre = -1, arg_post = -1;
    bool use_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!std::strcmp(argv[i], "--mmproj") && i + 1 < argc) mmproj = argv[++i];
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--pre-token") && i + 1 < argc) arg_pre = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--post-token") && i + 1 < argc) arg_post = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--gpu")) use_gpu = true;
    }
    if (model.empty() || mmproj.empty()) {
        std::fprintf(stderr, "usage: mg_vis --model GLIMMER.gguf --mmproj MMPROJ.gguf [--threads N] [--max-tokens N] [--gpu]\n");
        return 2;
    }
    const auto t_start = std::chrono::steady_clock::now();
    auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };
    llama_backend_init();
    const double t_backend = since();
    bool fast = false;
    int fast_pre = arg_pre, fast_post = arg_post;
#ifdef MG_FAST_VIS
    if (fast_pre >= 0 && fast_post >= 0) fast = true;
    else fast = vis_marker_tokens(model.c_str(), fast_pre, fast_post);
#endif
    llama_model* lm = nullptr;
    double t_vocab = 0;
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = use_gpu;   // --gpu: the projector on the visible CUDA device (CUDA_VISIBLE_DEVICES picks it); default CPU
    // Pascal (sm_60) has no fast fp16 path for quantized matmuls: ggml's cuBLAS
    // dequantizes q8_0 to f16, whose 65504 ceiling overflows this projector's
    // FFN down-projection (values to ~1.8e5) -> Inf, then NaN rows after the
    // final norm. F32 compute fixes it (190 ms vs 179 ms on a 64x64, 3.7 s vs
    // 2.8 s on the 1008-row photo). Only set when unset, so the caller wins.
    // Requires the llama-cuda60 build with GGML_CUDA_FORCE_CUBLAS=ON.
    if (use_gpu) setenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "f32", 0);
    cp.n_threads = threads;
    cp.print_timings = false;
    cp.warmup = false;
    if (max_tokens > 0) cp.image_max_tokens = max_tokens;
    mtmd_context* ctx = nullptr;
    if (fast) {
        t_vocab = since();
        ctx = mtmd_init_from_file(mmproj.c_str(), nullptr, cp);
        if (ctx && !mtmd_support_vision(ctx)) {
            mtmd_free(ctx);
            ctx = nullptr;
        }
        if (!ctx) fast = false;
    }
    if (!fast) {
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;   // the vocabulary and the width only: mtmd tokenizes the text around the picture and checks the width
        mp.n_gpu_layers = 0;
        lm = llama_model_load_from_file(model.c_str(), mp);
        if (!lm) {
            std::fprintf(stderr, "mg_vis: cannot load %s\n", model.c_str());
            return 1;
        }
        t_vocab = since();
        ctx = mtmd_init_from_file(mmproj.c_str(), lm, cp);
    }
    if (!ctx || !mtmd_support_vision(ctx)) {
        std::fprintf(stderr, "mg_vis: %s is not a vision projector for this model\n", mmproj.c_str());
        return 1;
    }
    int width = fast ? mtmd_get_output_dim(ctx) : llama_model_n_embd(lm);
    if (!fast && width <= 0) {
        gguf_init_params gp{true, nullptr};
        gguf_context* g = gguf_init_from_file(model.c_str(), gp);
        if (g) {
            const int64_t ka = gguf_find_key(g, "general.architecture");
            if (ka >= 0) {
                const int64_t ke = gguf_find_key(g, (std::string(gguf_get_val_str(g, ka)) + ".embedding_length").c_str());
                if (ke >= 0) width = (int) gguf_get_val_u32(g, ke);
            }
            gguf_free(g);
        }
    }
    if (width <= 0) {
        std::fprintf(stderr, "mg_vis: the model's width is unknown\n");
        return 1;
    }
    const char* marker = mtmd_default_marker();
    std::fprintf(stderr, "mg_vis: ready (width %d, %d threads, gpu %d) in %.2f s: backend %.2f, vocabulary %.2f, projector %.2f\n", width, threads,
                 (int) use_gpu, since(), t_backend, t_vocab - t_backend, since() - t_vocab);
    std::cout << "ready" << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) {
            std::cout << "err expected OUT<TAB>PICTURE" << std::endl;
            continue;
        }
        const std::string out = line.substr(0, tab), pic = line.substr(tab + 1);
        const auto t0 = std::chrono::steady_clock::now();
        mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, pic.c_str(), false, mtmd_helper_init_opt_default());
        if (!bw.bitmap) {
            std::cout << "err cannot read the picture " << pic << std::endl;
            continue;
        }
        std::string err;
        std::vector<int> pre, post;   // Glimmer: < |image_start|> before, < |image_end|> after
        size_t n = 0;
        mtmd_input_chunks* chunks = nullptr;
        mtmd_input_chunk* fast_chunk = nullptr;
        if (fast) {
            pre.assign(1, fast_pre);
            post.assign(1, fast_post);
            fast_chunk = mtmd_input_chunk_from_bitmap(ctx, bw.bitmap);
            if (!fast_chunk) err = "no picture chunk";
            else {
                n = mtmd_input_chunk_get_n_tokens(fast_chunk);
                if (mtmd_encode_chunk(ctx, fast_chunk) != 0) err = "mtmd_encode_chunk failed";
            }
        } else {
            const mtmd_bitmap* bms[1] = {bw.bitmap};
            mtmd_input_text txt{marker, std::strlen(marker), false, true};
            chunks = mtmd_input_chunks_init();
            const mtmd_input_chunk* img = nullptr;
            if (mtmd_tokenize(ctx, chunks, &txt, bms, 1) != 0) err = "mtmd_tokenize failed";
            for (size_t i = 0; err.empty() && i < mtmd_input_chunks_size(chunks); ++i) {
                const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
                const auto ty = mtmd_input_chunk_get_type(c);
                if (ty == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    if (img) err = "more than one picture chunk";
                    img = c;
                } else if (ty == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                    size_t k = 0;
                    const llama_token* t = mtmd_input_chunk_get_tokens_text(c, &k);
                    for (size_t j = 0; j < k; ++j) (img ? post : pre).push_back(t[j]);
                } else
                    err = "not a picture";
            }
            if (err.empty() && !img) err = "no picture chunk";
            if (err.empty()) {
                n = mtmd_input_chunk_get_n_tokens(img);
                if (mtmd_encode_chunk(ctx, img) != 0) err = "mtmd_encode_chunk failed";
            }
        }
        if (err.empty()) {
            const float* e = mtmd_get_output_embd(ctx);
            std::FILE* f = std::fopen(out.c_str(), "wb");
            const int32_t h[5] = {0x31455653, (int32_t) n, (int32_t) n, 1, width};
            if (!f || std::fwrite(h, 4, 5, f) != 5 || std::fwrite(e, 4, n * (size_t) width, f) != n * (size_t) width) err = "cannot write " + out;
            if (f) std::fclose(f);
        }
        if (chunks) mtmd_input_chunks_free(chunks);
        if (fast_chunk) mtmd_input_chunk_free(fast_chunk);
        mtmd_bitmap_free(bw.bitmap);
        if (!err.empty()) {
            std::cout << "err " << err << std::endl;
            continue;
        }
        const long ms = (long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "ok " << n << " " << ms << " " << pre.size();
        for (int t : pre) std::cout << " " << t;
        for (int t : post) std::cout << " " << t;
        std::cout << std::endl;
    }
    mtmd_free(ctx);
    if (lm) llama_model_free(lm);
    return 0;
}

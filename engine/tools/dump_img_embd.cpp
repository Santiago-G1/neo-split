// Oracle: dump the mmproj (qwen3vl_merger) output embeddings for a fixed image.
// Links against the production libmtmd/libllama in /opt/llama.cpp/build/bin (read-only use).
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static bool s_dump_all = false;
static std::string s_dump_dir;
static std::vector<std::string> s_dump_names;
static int s_dump_count = 0;

static void write_bin(const std::string & path, const void * data, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); return; }
    fwrite(data, 1, n, f);
    fclose(f);
}

static void dump_tensor(const ggml_tensor * t) {
    std::string nm = t->name;
    if (s_dump_dir.empty() || s_dump_names.empty()) return;
    bool want = false;
    for (const auto & n : s_dump_names) if (n == nm) { want = true; break; }
    if (!want) return;
    if (t->data == nullptr) return;
    s_dump_count++;
    fprintf(stderr, "[tap] %s type=%s ne=[%ld,%ld,%ld,%ld] bytes=%zu\n", nm.c_str(), ggml_type_name(t->type),
            (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3], ggml_nbytes(t));
    char buf[512];
    snprintf(buf, sizeof(buf), "%s/%s.bin", s_dump_dir.c_str(), nm.c_str());
    write_bin(buf, t->data, ggml_nbytes(t));
    snprintf(buf, sizeof(buf), "%s/%s.shape", s_dump_dir.c_str(), nm.c_str());
    FILE * f = fopen(buf, "w");
    if (f) { fprintf(f, "%ld %ld %ld %ld %s\n", (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3], ggml_type_name(t->type)); fclose(f); }
}

static bool cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    (void) user_data;
    if (ask) return true;
    dump_tensor(t);
    return true;
}

int main(int argc, char ** argv) {
    std::string llm_path, mmproj_path, img_path, out_path, raw_out;
    int n_threads = 4;
    bool use_gpu = false;
    int n_embd_opt = 2048;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2);} return argv[++i]; };
        if      (a == "--llm")         llm_path = next();
        else if (a == "--mmproj")      mmproj_path = next();
        else if (a == "--image")       img_path = next();
        else if (a == "--out")         out_path = next();
        else if (a == "--raw-out")     raw_out = next();
        else if (a == "--dump-dir")    s_dump_dir = next();
        else if (a == "--dump-names")  { std::string v = next(); size_t p = 0; while (p <= v.size()) { size_t q = v.find(',', p); if (q == std::string::npos) q = v.size(); if (q > p) s_dump_names.push_back(v.substr(p, q - p)); p = q + 1; } }
        else if (a == "--n-embd")      n_embd_opt = atoi(next().c_str());
        else if (a == "--threads")     n_threads = atoi(next().c_str());
        else if (a == "--gpu")         use_gpu = true;
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (llm_path.empty() || mmproj_path.empty() || img_path.empty() || out_path.empty()) {
        fprintf(stderr, "usage: %s --llm LLM.gguf --mmproj MMPROJ.gguf --image IMG --out EMB.BIN [--raw-out RGB.RAW] [--dump-dir DIR] [--dump-names a,b,c] [--n-embd N] [--gpu]\n", argv[0]);
        return 2;
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;   // the ViT path only needs n_embd_inp + the tokenizer
    mp.load_mode  = LLAMA_LOAD_MODE_MMAP;
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(llm_path.c_str(), mp);
    if (!model) { fprintf(stderr, "failed to load text model\n"); return 1; }

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu      = use_gpu;
    cp.n_threads    = n_threads;
    cp.print_timings = true;
    cp.cb_eval      = cb_eval;
    cp.cb_eval_user_data = nullptr;

    mtmd_context * ctx = mtmd_init_from_file(mmproj_path.c_str(), model, cp);
    if (!ctx) { fprintf(stderr, "failed to load mmproj\n"); return 1; }

    fprintf(stderr, "mmproj loaded: vision=%d audio=%d\n", (int) mtmd_support_vision(ctx), (int) mtmd_support_audio(ctx));

    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    mtmd_helper_bitmap_wrapper wr = mtmd_helper_bitmap_init_from_file(ctx, img_path.c_str(), false, opt);
    if (!wr.bitmap) { fprintf(stderr, "failed to load image %s\n", img_path.c_str()); return 1; }
    const uint32_t nx = mtmd_bitmap_get_nx(wr.bitmap);
    const uint32_t ny = mtmd_bitmap_get_ny(wr.bitmap);
    const unsigned char * data = mtmd_bitmap_get_data(wr.bitmap);
    fprintf(stderr, "image %s: %u x %u\n", img_path.c_str(), nx, ny);
    if (!raw_out.empty()) write_bin(raw_out, data, (size_t) nx * ny * 3);

    const char * marker = mtmd_get_marker(ctx);
    fprintf(stderr, "marker: %s\n", marker);

    mtmd_input_text text;
    text.text = marker;
    text.text_len = strlen(marker);
    text.add_special = false;
    text.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bitmaps[1] = { wr.bitmap };
    int32_t rc = mtmd_tokenize(ctx, chunks, &text, bitmaps, 1);
    if (rc != 0) { fprintf(stderr, "tokenize failed rc=%d\n", rc); return 1; }

    size_t n_chunks = mtmd_input_chunks_size(chunks);
    fprintf(stderr, "chunks: %zu\n", n_chunks);
    const mtmd_input_chunk * img_chunk = nullptr;
    for (size_t i = 0; i < n_chunks; i++) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) img_chunk = c;
        fprintf(stderr, "  chunk %zu type=%d tokens=%zu n_pos=%d\n", i, (int) mtmd_input_chunk_get_type(c),
                mtmd_input_chunk_get_n_tokens(c), (int) mtmd_input_chunk_get_n_pos(c));
    }
    if (!img_chunk) { fprintf(stderr, "no image chunk\n"); return 1; }

    int64_t t0 = ggml_time_us();
    rc = mtmd_encode_chunk(ctx, img_chunk);
    int64_t t1 = ggml_time_us();
    if (rc != 0) { fprintf(stderr, "encode failed rc=%d\n", rc); return 1; }
    fprintf(stderr, "encode: %.1f ms (gpu=%d threads=%d)\n", (t1 - t0) / 1000.0, (int) use_gpu, n_threads);

    const size_t n_tok = mtmd_input_chunk_get_n_tokens(img_chunk);
    int n_embd = llama_model_n_embd_inp(model);
    if (n_embd <= 0) n_embd = n_embd_opt;
    float * emb = mtmd_get_output_embd(ctx);
    if (!emb) { fprintf(stderr, "no output embd\n"); return 1; }

    write_bin(out_path, emb, sizeof(float) * n_tok * n_embd);
    fprintf(stderr, "wrote %s: %zu x %d\n", out_path.c_str(), n_tok, n_embd);

    // sanity: finite?
    size_t nf = 0, nn = 0;
    double mn = 1e30, mx = -1e30;
    for (size_t i = 0; i < n_tok * n_embd; i++) {
        float v = emb[i];
        if (!(v == v)) nn++;
        else { nf++; if (v < mn) mn = v; if (v > mx) mx = v; }
    }
    fprintf(stderr, "values: finite=%zu nan=%zu min=%.6f max=%.6f\n", nf, nn, mn, mx);

    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(wr.bitmap);
    mtmd_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

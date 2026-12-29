// Test-only reference: compute logits with the llama.cpp fork for given token ids.
// Optional REF_DUMP_DIR captures selected graph nodes for numerical comparison.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

struct DumpState {
    std::string dir;
    std::FILE * manifest = nullptr;
    std::map<std::string, int> counts;
};

bool wanted(const char * name) {
    if (!std::strcmp(name, "embd_norm") || !std::strcmp(name, "result_norm") ||
        !std::strcmp(name, "result_output")) {
        return true;
    }
    if (std::strncmp(name, "l_out-", 6) == 0) return true;
    static const char * l0[] = {
        "attn_norm-0", "Qcur-0", "Kcur-0", "Vcur-0", "attn_gate_proj-0",
        "Qcur_normed-0", "Kcur_normed-0", "Qcur_rope-0", "Kcur_rope-0",
        "attn_out-0", "attn_gate_sig-0", "attn_gated-0", "attn_o_proj-0",
        "attn_post_norm-0", "ffn_inp-0", "ffn_norm-0", "ffn_up-0", "ffn_gate-0",
        "ffn_swiglu-0", "ffn_out-0", "ffn_post_norm-0"
    };
    for (const char * n : l0) if (!std::strcmp(name, n)) return true;
    return false;
}

bool dump_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (DumpState *) user_data;
    if (ask) return wanted(t->name);
    if (!st) return true;
    std::string base(t->name);
    for (char & c : base) if (!std::isalnum((unsigned char) c)) c = '_';
    const int cnt = st->counts[base]++;
    std::string fn = base + (cnt ? ("_" + std::to_string(cnt)) : std::string()) + ".bin";
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> buf(nbytes);
    ggml_backend_tensor_get(t, buf.data(), 0, nbytes);
    const std::string path = st->dir + "/" + fn;
    std::FILE * f = std::fopen(path.c_str(), "wb");
    if (f) {
        std::fwrite(buf.data(), 1, nbytes, f);
        std::fclose(f);
    }
    if (st->manifest) {
        std::fprintf(st->manifest, "%s %s 4", fn.c_str(), ggml_type_name(t->type));
        for (int i = 0; i < 4; ++i) std::fprintf(st->manifest, " %lld", (long long) t->ne[i]);
        std::fprintf(st->manifest, " %zu\n", nbytes);
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s model.gguf out.bin tok...\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    const auto t0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "model load failed\n"); return 1; }
    const auto t1 = std::chrono::steady_clock::now();

    DumpState dump;
    const char * dump_dir = std::getenv("REF_DUMP_DIR");
    const bool do_dump = dump_dir && *dump_dir;
    if (do_dump) {
        dump.dir = dump_dir;
        std::filesystem::create_directories(dump.dir);
        dump.manifest = std::fopen((dump.dir + "/manifest.txt").c_str(), "w");
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 2048;
    cp.n_ubatch = 1024;
    cp.n_seq_max = 1;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.type_k = GGML_TYPE_Q8_0;
    cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (do_dump) {
        cp.cb_eval = dump_cb;
        cp.cb_eval_user_data = &dump;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "context init failed\n"); return 1; }

    std::vector<llama_token> tokens;
    if (argc == 5 && std::string(argv[3]) == "--ids-file") {
        std::ifstream f(argv[4], std::ios::binary | std::ios::ate);
        if (!f) { std::fprintf(stderr, "cannot open ids file\n"); return 1; }
        const std::streamsize bytes = f.tellg();
        f.seekg(0);
        tokens.resize((size_t) bytes / sizeof(llama_token));
        f.read((char *) tokens.data(), bytes);
    } else {
        for (int i = 3; i < argc; ++i) tokens.push_back((llama_token) std::atoi(argv[i]));
    }
    if (tokens.empty()) { std::fprintf(stderr, "no tokens\n"); return 1; }
    const bool all_logits = std::getenv("REF_ALL_LOGITS") != nullptr;
    if (all_logits && tokens.size() > 2048) { std::fprintf(stderr, "all_logits supports <=2048 tokens\n"); return 1; }
    const int batch_max = 2048;
    llama_batch batch = llama_batch_init(batch_max, 0, 1);
    for (size_t off = 0; off < tokens.size(); off += batch_max) {
        const size_t bn = std::min<size_t>(batch_max, tokens.size() - off);
        batch.n_tokens = 0;
        for (size_t i = 0; i < bn; ++i) {
            const int j = batch.n_tokens++;
            batch.token[j] = tokens[off + i];
            batch.pos[j] = (llama_pos) (off + i);
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = (all_logits || (off + i + 1 == tokens.size())) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }
    }
    llama_batch_free(batch);
    const auto t2 = std::chrono::steady_clock::now();
    if (dump.manifest) std::fclose(dump.manifest);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) { std::fprintf(stderr, "no logits\n"); return 1; }
    std::ofstream f(argv[2], std::ios::binary);
    if (all_logits) {
        for (size_t i = 0; i < tokens.size(); ++i) {
            const float * row = llama_get_logits_ith(ctx, (int32_t) i);
            if (!row) { std::fprintf(stderr, "missing all-logits row %zu\n", i); return 1; }
            f.write((const char *) row, (std::streamsize) n_vocab * sizeof(float));
        }
    } else {
        f.write((const char *) logits, (std::streamsize) n_vocab * sizeof(float));
    }
    f.close();
    int best = 0;
    for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[best]) best = i;
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double run_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("ref loaded n_vocab=%d load_ms=%.1f decode_ms=%.2f argmax=%d logit=%.6f\n",
                n_vocab, load_ms, run_ms, best, logits[best]);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

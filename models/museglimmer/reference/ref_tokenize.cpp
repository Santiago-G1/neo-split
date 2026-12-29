// Test-only: tokenize a text file with the llama.cpp fork vocabulary.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s model.gguf input.txt out_ids.bin\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::ifstream in(argv[2], std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot open input\n"); return 1; }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0, true, false);
    if (n == INT32_MIN) { std::fprintf(stderr, "tokenize overflow\n"); return 1; }
    if (n < 0) n = -n;
    std::vector<llama_token> tokens(n);
    const int32_t got = llama_tokenize(vocab, text.data(), (int32_t) text.size(), tokens.data(), n, true, false);
    if (got < 0) { std::fprintf(stderr, "tokenize failed\n"); return 1; }
    tokens.resize(got);
    std::ofstream out(argv[3], std::ios::binary);
    out.write((const char *) tokens.data(), (std::streamsize) tokens.size() * sizeof(llama_token));
    out.close();
    std::printf("tokens=%zu n_ctx=4096 chunks=%zu bos=%d\n", tokens.size(), tokens.size() / 4096,
                (int) llama_vocab_bos(vocab));
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

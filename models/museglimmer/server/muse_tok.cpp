// Tokenizer helper for the Project-Muse OpenAI server. Uses the llama.cpp
// vocabulary implementation (read-only) to match the Muse/Inkling tokenizer.
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

static llama_model * g_model = nullptr;
static const llama_vocab * g_vocab = nullptr;

static void die(const std::string & msg) {
    std::fprintf(stderr, "muse_tok: %s\n", msg.c_str());
    std::exit(1);
}

static std::vector<llama_token> tokenize(const std::string & text, bool add_special, bool parse_special) {
    int32_t n = llama_tokenize(g_vocab, text.data(), (int32_t) text.size(), nullptr, 0, add_special, parse_special);
    if (n == INT32_MIN) die("tokenize overflow");
    if (n < 0) n = -n;
    std::vector<llama_token> ids((size_t) n);
    int32_t got = llama_tokenize(g_vocab, text.data(), (int32_t) text.size(), ids.data(), n, add_special,
                                 parse_special);
    if (got < 0) die("tokenize failed");
    ids.resize((size_t) got);
    return ids;
}

static std::string token_piece(llama_token id, bool special) {
    char buf[1024];
    int32_t n = llama_token_to_piece(g_vocab, id, buf, (int32_t) sizeof(buf), 0, special);
    if (n < 0) die("token_to_piece failed");
    return std::string(buf, (size_t) n);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> <info|template|tokenize|detokenize|vocab|piece> ...\n",
                     argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string cmd = argv[2];

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    g_model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!g_model) die("model load failed");
    g_vocab = llama_model_get_vocab(g_model);

    if (cmd == "info") {
        const llama_token bos = llama_vocab_bos(g_vocab);
        const llama_token eos = llama_vocab_eos(g_vocab);
        auto one = [&](const char * text) -> long long {
            auto ids = tokenize(text, false, true);
            return ids.size() == 1 ? (long long) ids[0] : -1;
        };
        std::cout << "bos=" << bos << " eos=" << eos
                  << " eot=" << one("<|eot|>")
                  << " eom=" << one("<|eom|>")
                  << " start=" << one("<|start|>")
                  << " message=" << one("<|message|>")
                  << " n_vocab=" << llama_vocab_n_tokens(g_vocab) << "\n";
        std::cout << "bos_piece=" << token_piece(bos, true) << "\n";
        std::cout.flush();
    } else if (cmd == "template") {
        std::vector<char> buf(1 << 20);
        int32_t n = llama_model_meta_val_str(g_model, "tokenizer.chat_template", buf.data(), buf.size());
        if (n < 0) die("no tokenizer.chat_template");
        std::fwrite(buf.data(), 1, (size_t) n, stdout);
    } else if (cmd == "tokenize") {
        bool add_special = false, parse_special = true;
        if (argc > 3) add_special = std::atoi(argv[3]) != 0;
        if (argc > 4) parse_special = std::atoi(argv[4]) != 0;
        std::string text((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
        auto ids = tokenize(text, add_special, parse_special);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) std::cout << ' ';
            std::cout << ids[i];
        }
        std::cout << '\n';
    } else if (cmd == "detokenize") {
        bool special = true;
        if (argc > 3) special = std::atoi(argv[3]) != 0;
        llama_token id;
        while (std::cin >> id) {
            std::string p = token_piece(id, special);
            std::fwrite(p.data(), 1, p.size(), stdout);
        }
    } else if (cmd == "piece") {
        if (argc < 4) die("piece needs token id");
        std::string p = token_piece(std::atoi(argv[3]), true);
        std::fwrite(p.data(), 1, p.size(), stdout);
    } else if (cmd == "vocab") {
        const int n = llama_vocab_n_tokens(g_vocab);
        for (int i = 0; i < n; ++i) {
            std::string p = token_piece(i, true);
            uint32_t len = (uint32_t) p.size();
            std::fwrite(&len, sizeof(len), 1, stdout);
            if (len) std::fwrite(p.data(), 1, len, stdout);
        }
    } else {
        die("unknown command " + cmd);
    }

    llama_model_free(g_model);
    llama_backend_free();
    return 0;
}

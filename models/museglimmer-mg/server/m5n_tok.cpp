// m5n_tok.cpp (19 Dec 2026, from engine-inkling2/src/ink2_tok.cpp): Mistral 5 Nano's tokenizer (tekken, a llama.cpp that knows it) as a process that stays up, for m5n_server.py. llama-tokenize, which
// the server ran once a request, takes 0.9 s to start and read the GGUF's vocabulary even for 28 tokens (measured 22. 11.; 1.5 s
// for 122k tokens). The same llama.cpp code and flags as llama-tokenize --ids --no-escape: the vocabulary only, special tokens
// parsed, BOS as the vocabulary says, and the text AS WRITTEN (llama-tokenize by itself turns a written \n, \t or \\ into the
// character, which broke string literals in source code a prompt carried; the server's calls before p21 did that).
// Protocol: a line with the text's length in bytes (and optionally a space and 0 / 1: BOS or not, default the vocabulary's), then the bytes; the answer is one line
// "ok ID ID ..." or "err MESSAGE". Start it with CUDA_VISIBLE_DEVICES= (no CUDA context beside the engine).
// 27 Dec: " t" after the 0 / 1 asks for the ids as the engine's GEN line takes them: "okt COUNT BYTES", then a line of BYTES characters "ID,ID,...".
//   m5n_tok --model NANO.gguf
//
// 27 Dec 2026: only the new part of a prompt is tokenized. An agent sends its whole conversation with every request (13-30k tokens, 60-170 ms of
// tokenizing), nearly all of it text of the request before. llama.cpp splits a text at the special tokens first and tokenizes what lies between
// them piece by piece, and tekken's own splitter never reaches over a line break that a printable ASCII character other than '/' follows. So the
// text is cut at both, and each piece's ids are kept (M5N_TOK_CACHE_MIB, default 64; 0: off). The same ids as the whole text at once: what this
// relies on is checked against the vocabulary at the start (no special token can overlap another, none strips spaces; a sample text both ways),
// and if anything is different the text is tokenized whole as before. M5N_TOK_CHECK=1: every request both ways (a test)
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

using Ids = std::vector<llama_token>;

static bool tokenize(const llama_vocab * vocab, std::string_view text, bool special, bool parse, Ids & ids) {
    ids.resize(text.size() + 16);
    int got = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), special, parse);
    if (got < 0) {   // the buffer was too small: -got tokens are needed
        ids.resize((size_t) -got);
        got = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), special, parse);
    }
    if (got < 0) return false;
    ids.resize((size_t) got);
    return true;
}

static void put(std::string & s, int v) {   // "V,"
    char b[16];
    int n = 0;
    unsigned u = (unsigned) v;
    do b[n++] = (char) ('0' + u % 10), u /= 10; while (u);
    while (n) s += b[--n];
    s += ',';
}

struct Pieces {
    const llama_vocab * vocab;
    size_t limit;
    std::vector<std::pair<std::string, llama_token>> spec;   // the special tokens, sorted by their text
    bool first[256] = {};                                    // the bytes they start with
    size_t longest = 0;
    bool ok = false;

    struct Entry {
        std::string text, ids;   // ids: "ID,ID,"
        int n = 0;
        long used = 0;
        size_t bytes() const { return text.size() + ids.size() + 160; }
    };
    std::unordered_multimap<uint64_t, std::unique_ptr<Entry>> all;
    size_t held = 0;
    long tick = 0;

    Pieces(const llama_vocab * v, size_t lim) : vocab(v), limit(lim) {
        if (!limit) return;
        const char * why = setup();
        ok = !why;
        if (why) std::fprintf(stderr, "m5n_tok: every text is tokenized whole (%s)\n", why);
        else std::fprintf(stderr, "m5n_tok: a text's pieces are kept (%zu special tokens, %zu MiB)\n", spec.size(), limit >> 20);
    }
    const char * setup() {
        if (llama_vocab_type(vocab) != LLAMA_VOCAB_TYPE_BPE) return "not a BPE vocabulary";
        if (llama_vocab_get_add_eos(vocab)) return "the vocabulary adds an EOS";
        const int nv = llama_vocab_n_tokens(vocab);
        for (llama_token t = 0; t < nv; ++t) {
            const int a = (int) llama_vocab_get_attr(vocab, t);
            if (!(a & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN))) continue;
            if (a & (LLAMA_TOKEN_ATTR_LSTRIP | LLAMA_TOKEN_ATTR_RSTRIP)) return "a special token strips spaces";
            const char * s = llama_vocab_get_text(vocab, t);
            if (!s || !*s) return "a special token without a text";
            spec.push_back({s, t});
        }
        std::sort(spec.begin(), spec.end());
        for (size_t i = 0; i < spec.size(); ++i) {
            const std::string & s = spec[i].first;
            if (i && spec[i - 1].first == s) return "two special tokens with one text";
            first[(unsigned char) s[0]] = true;
            longest = std::max(longest, s.size());
        }
        for (const auto & a : spec)   // no special token starts inside another or is the start of one: whatever the order, the same ones are found
            for (size_t k = 0; k < a.first.size(); ++k) {
                if (!first[(unsigned char) a.first[k]]) continue;
                for (const auto & b : spec)
                    if ((k || a.second != b.second) && std::memcmp(a.first.data() + k, b.first.data(), std::min(a.first.size() - k, b.first.size())) == 0)
                        return "special tokens that can overlap";
            }
        std::string s = "A first sentence, 3 lines:\n\n  - one\n  - two\r\n\nif (x[1] < 2) {\n\treturn \"a/b\";  // c\n}\n/etc/passwd\n#4 \xc3\xbc\xc3\xb1\xc3\xa9\n"
                        "\xc3\x89t\xc3\xa9 \xe4\xb8\xad\xe6\x96\x87\n{\"a\": [1, 22, 333]}\n   \nthe last line";
        s += s, s += s, s += s;
        for (size_t i = 0; i < spec.size(); i += std::max<size_t>(1, spec.size() / 8)) s += "\nabc " + spec[i].first + "def\n\nghi \n" + spec[i].first;
        Ids a, b;
        std::string t;
        int n = 0;
        if (!tokenize(vocab, s, true, true, a) || !run(s, true, t, n)) return "the sample text failed";
        for (const char * p = t.c_str(); *p;) {
            char * e;
            b.push_back((llama_token) std::strtol(p, &e, 10));
            p = *e == ',' ? e + 1 : e;
        }
        if (a != b || n != (int) a.size()) return "the sample text's ids differ";
        return nullptr;
    }
    static uint64_t hash(std::string_view s) {
        uint64_t h = 0x9e3779b97f4a7c15ull ^ s.size();
        const char * p = s.data();
        size_t n = s.size();
        for (; n >= 8; p += 8, n -= 8) {
            uint64_t v;
            std::memcpy(&v, p, 8);
            h = (h ^ v) * 0xff51afd7ed558ccdull;
            h ^= h >> 32;
        }
        uint64_t v = 0;
        std::memcpy(&v, p, n);
        h = (h ^ v) * 0xc4ceb9fe1a85ec53ull;
        return h ^ h >> 29;
    }
    // the special token at p (nullptr: none): none is the start of another, so it is the greatest of the sorted texts that is not above what stands there
    const std::pair<std::string, llama_token> * at(const char * p, size_t left) const {
        const std::string_view v(p, std::min(left, longest));
        auto it = std::upper_bound(spec.begin(), spec.end(), v, [](std::string_view a, const std::pair<std::string, llama_token> & b) { return a < std::string_view(b.first); });
        if (it == spec.begin()) return nullptr;
        --it;
        return v.substr(0, it->first.size()) == it->first ? &*it : nullptr;
    }
    struct Part {
        std::string_view s;   // a piece's text, or
        llama_token t = -1;   // a special token
        Entry * e = nullptr;
    };
    // a cut inside ordinary text before d[i], behind a line break: a printable ASCII character but '/'. Pieces of 256 bytes or more, cut where the
    // text itself says (one such line in four), so that an edited line moves no other cut; from 4 KB on at the next one
    static bool cut(const char * d, size_t a, size_t i, size_t end) {
        const unsigned char c = (unsigned char) d[i];
        if (c <= ' ' || c >= 0x7f || c == '/' || i - a < 256) return false;
        if (i - a >= 4096) return true;
        uint32_t v = 0;
        std::memcpy(&v, d + i, std::min<size_t>(4, end - i));
        return (v * 2654435761u) >> 30 == 0;
    }
    void split(std::string_view x, std::vector<Part> & out) const {
        const char * const d = x.data();
        size_t a = 0;
        const auto text = [&](size_t end) {   // ordinary text a .. end
            for (size_t i = a; i < end;) {
                const char * nl = (const char *) std::memchr(d + i, '\n', end - i);
                if (!nl) break;
                i = (size_t) (nl - d) + 1;
                if (i < end && cut(d, a, i, end)) out.push_back({x.substr(a, i - a)}), a = i;
            }
            if (end > a) out.push_back({x.substr(a, end - a)});
        };
        for (size_t i = 0; i < x.size();) {
            const std::pair<std::string, llama_token> * s = first[(unsigned char) d[i]] ? at(d + i, x.size() - i) : nullptr;
            if (!s) { ++i; continue; }
            text(i);
            out.push_back({{}, s->second});
            a = i += s->first.size();
        }
        text(x.size());
    }
    // the ids of x as "ID,ID,.." and their number
    bool run(std::string_view x, bool bos, std::string & out, int & n) {
        std::vector<Part> parts;
        split(x, parts);
        ++tick;
        std::vector<Entry *> fresh;
        size_t todo = 0;
        for (Part & p : parts) {
            if (p.t >= 0) continue;
            const uint64_t h = hash(p.s);
            const auto r = all.equal_range(h);
            for (auto it = r.first; it != r.second && !p.e; ++it)
                if (it->second->text == p.s) p.e = it->second.get();
            if (!p.e) {
                auto e = std::make_unique<Entry>();
                e->text = p.s, p.e = e.get(), fresh.push_back(p.e), todo += p.s.size();
                all.emplace(h, std::move(e));
            }
            p.e->used = tick;
        }
        // the new pieces, on a few threads when there is much of them (the vocabulary is only read)
        const size_t nt = std::min<size_t>({8, fresh.size(), 1 + todo / 8192});
        std::vector<char> bad(8, 0);
        const auto work = [&](size_t k) {
            Ids v;
            for (size_t i = k; i < fresh.size(); i += nt) {
                Entry & e = *fresh[i];
                if (!tokenize(vocab, e.text, false, false, v)) { bad[k] = 1; return; }
                e.n = (int) v.size();
                for (const llama_token t : v) put(e.ids, t);
            }
        };
        std::vector<std::thread> th;
        for (size_t k = 1; k < nt; ++k) th.emplace_back(work, k);
        if (nt) work(0);
        for (auto & t : th) t.join();
        for (const Entry * e : fresh) held += e->bytes();
        const bool fine = std::find(bad.begin(), bad.end(), 1) == bad.end();
        out.clear(), n = 0;
        if (bos && llama_vocab_get_add_bos(vocab)) put(out, llama_vocab_bos(vocab)), ++n;
        for (const Part & p : parts)
            if (p.t >= 0) put(out, p.t), ++n;
            else out += p.e->ids, n += p.e->n;
        if (!out.empty()) out.pop_back();
        if (!fine) all.clear(), held = 0;
        else if (held > limit) trim();
        return fine;
    }
    void trim() {   // the pieces not used for the longest time go, down to three quarters of the limit
        std::vector<std::pair<long, const Entry *>> v;
        for (const auto & [h, e] : all) v.push_back({e->used, e.get()});
        std::sort(v.begin(), v.end());
        for (const auto & [u, e] : v) {
            if (held <= limit / 4 * 3 || u == tick) break;
            const auto r = all.equal_range(hash(e->text));
            for (auto it = r.first; it != r.second; ++it)
                if (it->second.get() == e) {
                    held -= e->bytes();
                    all.erase(it);
                    break;
                }
        }
    }
};

int main(int argc, char ** argv) {
    std::string model;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
    if (model.empty()) {
        std::fprintf(stderr, "usage: m5n_tok --model NANO.gguf\n");
        return 2;
    }
    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model * lm = llama_model_load_from_file(model.c_str(), mp);
    if (!lm) {
        std::printf("err cannot load %s\n", model.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(lm);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    const char * mib = std::getenv("M5N_TOK_CACHE_MIB"), * chk = std::getenv("M5N_TOK_CHECK");
    const bool check = chk && std::atoi(chk) > 0;
    long bad = 0;
    {
        Pieces pieces(vocab, (size_t) std::max(0, mib ? std::atoi(mib) : 64) << 20);
        std::printf("ready %d\n", llama_vocab_n_tokens(vocab));
        std::fflush(stdout);
        std::string line, text, csv, out;
        Ids ids;
        while (std::getline(std::cin, line)) {
            size_t n = 0;
            bool bos = add_bos, compact = false;
            try {
                size_t used = 0;
                n = std::stoull(line, &used);
                if (used < line.size()) {
                    const std::string rest = line.substr(used);
                    size_t u2 = 0;
                    bos = std::stoi(rest, &u2) != 0;
                    compact = rest.find('t', u2) != std::string::npos;
                }
            } catch (...) {
                std::printf("err bad length\n");
                std::fflush(stdout);
                continue;
            }
            text.resize(n);
            if (n && !std::cin.read(&text[0], (std::streamsize) n)) break;
            int got = 0;
            const bool have = pieces.ok && pieces.run(text, bos, csv, got);
            if (!have || check) {
                if (!tokenize(vocab, text, bos, true, ids)) {
                    std::printf("err tokenize\n");
                    std::fflush(stdout);
                    continue;
                }
                std::string whole;
                for (const llama_token t : ids) put(whole, t);
                if (!whole.empty()) whole.pop_back();
                if (have && (whole != csv || got != (int) ids.size()))
                    std::fprintf(stderr, "m5n_tok: CHECK: the pieces' ids differ (%d and %zu ids; %ld texts so far)\n", got, ids.size(), ++bad);
                got = (int) ids.size();
                csv = std::move(whole);
            }
            if (compact) out = "okt " + std::to_string(got) + " " + std::to_string(csv.size()) + "\n" + csv + "\n";
            else {
                out = csv.empty() ? "ok" : "ok " + csv;
                std::replace(out.begin(), out.end(), ',', ' ');
                out += '\n';
            }
            std::fwrite(out.data(), 1, out.size(), stdout);
            std::fflush(stdout);
        }
    }
    llama_model_free(lm);
    llama_backend_free();
    return 0;
}

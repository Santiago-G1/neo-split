// q4e's serving side (q4e_serve.hpp): Strata's engine line protocol over ServeEngine. Plain C++17, no GPU
#include "q4e_serve.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace q4e {

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int TOPK_N = 64;      // a sampled token's candidates, as Strata's sampled path keeps them
constexpr int PEN_CAP = 4096;   // penalty_last_n at most
constexpr int LOOKUP_SCAN = 1 << 16;   // prompt lookup looks this far back (a scan of 768k tokens a window costs ~10 ms)
constexpr double PP_EVERY_MS = 200;    // PP lines at most this often (the last chunk's always)

bool whole(const std::string& v, long long& out) {
    if (v.empty()) return false;
    char* end = nullptr;
    errno = 0;
    out = std::strtoll(v.c_str(), &end, 10);
    return errno == 0 && end && *end == 0;
}

int field_int(const std::string& key, const std::string& v) {
    long long x = 0;
    if (!whole(v, x) || x < INT32_MIN || x > INT32_MAX) throw std::runtime_error("GEN: " + key + "=" + v + " is not a whole number");
    return (int) x;
}

float field_float(const std::string& key, const std::string& v) {
    char* end = nullptr;
    const double x = v.empty() ? NAN : std::strtod(v.c_str(), &end);
    if (v.empty() || !end || *end || !std::isfinite((float) x)) throw std::runtime_error("GEN: " + key + "=" + v + " is not a number");
    return (float) x;
}

uint64_t mix64(uint64_t x) {   // splitmix64's finalizer
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
uint64_t fnv1a(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
uint64_t field_hex64(const std::string& key, const std::string& v) {
    if (v.empty() || v.size() > 16 || v.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos)
        throw std::runtime_error("GEN: " + key + " entry '" + v.substr(0, 40) + "' is not a 64-bit hex key");
    return std::stoull(v, nullptr, 16);
}

// a GENI prompt's pictures, as Strata's sfnx attach_images: the file's records (int32 'SVE1', n, nx, ny, width, then n x width
// floats) in prompt order, each on its run of n image-pad tokens. A picture's cells get ids IMAGE_TOK | mix64(key + j), the key
// from its grid and the server's hash of it (img_keys), else its rows: the same ids as Strata's, so a prefix matches by picture
void attach_images(GenRequest& r, const std::string& path, const std::vector<uint64_t>& keys, int pad, int width) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("GENI: cannot open " + path);
    for (;;) {
        int32_t h[5];
        const size_t got = std::fread(h, 4, 5, f);
        if (got == 0) break;
        if (got != 5 || h[0] != 0x31455653 || h[1] < 1 || h[2] < 1 || h[3] < 1 || (int64_t) h[2] * h[3] != h[1] || h[4] != width) {
            std::fclose(f);
            throw std::runtime_error("GENI: bad embeddings file (expected strata-vision records of width " + std::to_string(width) + ")");
        }
        const size_t off = r.img_rows.size(), cnt = (size_t) h[1] * width;
        r.img_rows.resize(off + cnt);
        if (std::fread(r.img_rows.data() + off, 4, cnt, f) != cnt) {
            std::fclose(f);
            throw std::runtime_error("GENI: short embeddings file");
        }
        Image im;
        im.n = h[1], im.nx = h[2], im.ny = h[3];
        r.images.push_back(im);
    }
    std::fclose(f);
    if (!keys.empty() && keys.size() != r.images.size()) throw std::runtime_error("GENI: img_keys and the file's images differ in number");
    size_t k = 0, off = 0;
    for (size_t i = 0; i < r.ids.size();) {
        if (r.ids[i] != pad) {
            ++i;
            continue;
        }
        if (k >= r.images.size()) throw std::runtime_error("GENI: the prompt has more images than the embeddings file");
        Image& im = r.images[k];
        const int64_t grid[3] = {im.n, im.nx, im.ny};
        uint64_t key = fnv1a(grid, sizeof grid);
        key = keys.empty() ? fnv1a(r.img_rows.data() + off, (size_t) im.n * width * 4, key) : fnv1a(&keys[k], 8, key);
        for (int j = 0; j < im.n; ++j) {
            if (i + j >= r.ids.size() || r.ids[i + j] != pad)
                throw std::runtime_error("GENI: image " + std::to_string(k + 1) + " has " + std::to_string(im.n) + " rows but fewer image-pad tokens");
            r.ids[i + j] = IMAGE_TOK | (int) (mix64(key + (uint64_t) j) & (uint64_t) (IMAGE_TOK - 1));
        }
        im.cell = (int) i;
        i += im.n;
        off += (size_t) im.n * width;
        ++k;
    }
    if (k != r.images.size()) throw std::runtime_error("GENI: the embeddings file has more images than the prompt");
    if (r.ids.back() >= IMAGE_TOK) throw std::runtime_error("GENI: the prompt cannot end in an image");
}

std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> out(1);
    for (char ch : s) {
        if (ch == ',') out.emplace_back();
        else out.back() += ch;
    }
    return out;
}

// logit_bias=<id>:<bias>,... (Strata's serve/logit_bias.py; Klepet sends one of 65,929 tokens with every message): the same
// text as the request before is parsed once
std::vector<std::pair<int, float>> parse_bias(const std::string& v, int vocab) {
    static std::mutex mu;
    static std::string last_text;
    static std::vector<std::pair<int, float>> last;
    std::lock_guard<std::mutex> lk(mu);
    if (!last_text.empty() && v == last_text) return last;
    std::vector<std::pair<int, float>> out;
    for (const std::string& e : split_commas(v)) {
        const size_t c = e.find(':');
        long long id = -1;
        if (c == std::string::npos || !whole(e.substr(0, c), id) || id < 0 || id >= vocab)
            throw std::runtime_error("GEN: logit_bias entry '" + e.substr(0, 40) + "' is not <token id>:<bias> within the vocabulary");
        const float b = field_float("logit_bias", e.substr(c + 1));
        if (b < -100.f || b > 100.f) throw std::runtime_error("GEN: logit_bias " + e.substr(0, 40) + ": a bias is from -100 to 100");
        out.emplace_back((int) id, b);
    }
    std::sort(out.begin(), out.end());
    for (size_t i = 1; i < out.size(); ++i)
        if (out[i].first == out[i - 1].first) throw std::runtime_error("GEN: logit_bias names token " + std::to_string(out[i].first) + " twice");
    last_text = v;
    last = out;
    return out;
}

void check_sampling(const Sampling& s) {
    auto bad = [](const std::string& what) { throw std::runtime_error("GEN: sampling: " + what); };
    if (!std::isfinite(s.temperature) || s.temperature < 0.f) bad("temperature must be a finite number >= 0");
    if (s.temperature == 0.f) return;   // greedy: the rest is not used
    if (!(s.top_p > 0.f && s.top_p <= 1.f)) bad("top_p must be in (0, 1]");
    if (!(s.min_p >= 0.f && s.min_p <= 1.f)) bad("min_p must be in [0, 1]");
    if (s.top_k < 0) bad("top_k must be >= 0");
    if (!(std::isfinite(s.pen_repeat) && s.pen_repeat > 0.f)) bad("penalty_repeat must be a finite number > 0");
    if (s.pen_last_n < 0 || s.pen_last_n > PEN_CAP) bad("penalty_last_n must be 0.." + std::to_string(PEN_CAP));
}

// a token from a row of logits as the request asks: logit_bias always; with a temperature its penalties over the recent
// tokens, then Strata's sampler over the TOPK_N best (top_k, top_p, min_p, temperature). Greedy without a bias takes the
// engine's own argmax and never comes here
class Picker {
public:
    Picker(const Sampling& s, int vocab) : s_(s), vocab_(vocab) {
        rng_.seed(s.seed ? *s.seed : std::random_device{}());
    }
    int pick(const float* logits, const std::vector<int>& recent) {
        row_.assign(logits, logits + vocab_);
        for (const auto& [id, b] : s_.bias) row_[(size_t) id] += b;
        if (s_.temperature <= 0.f) return (int) (std::max_element(row_.begin(), row_.end()) - row_.begin());
        if (s_.penalizes()) penalize(recent);
        top();
        return draw();
    }
    // 21 Dec 2026 (engine-m5n): the same pick from the engine's row r without the whole row on the host. The ids the request moves
    // (A: logit_bias's, and with a temperature the penalized recent tokens) and the engine's top need + |A| raw logits (G, value
    // descending, lower id first: Picker's order) hold the pick's candidates: every id outside G and A is unmoved and below each of
    // the >= need unmoved ids of G, so the top TOPK_N (need) of the moved row come from G and A. A's raw values outside G come from
    // the engine; then bias, penalties, top and draw as pick() (the candidates in id order through the same heap): the same token.
    // Engines without top_logits, and requests moving more than TOPK_FAST - need ids, read the whole row
    int pick(ServeEngine& e, int r, const std::vector<int>& recent) {
        static constexpr int TOPK_FAST = 1024;
        static const bool fast = [] { const char* v = std::getenv("Q4E_PICK_TOP"); return !(v && std::string(v) == "0"); }();
        if (fast) {
            const bool sampled = s_.temperature > 0.f, pen = sampled && s_.penalizes();
            adj_.clear();
            for (const auto& [id, b] : s_.bias) adj_.push_back(id);
            if (pen) {
                count(recent);
                for (const auto& [id, c] : cnt_)
                    if (id >= 0 && id < vocab_) adj_.push_back(id);
            }
            std::sort(adj_.begin(), adj_.end());
            adj_.erase(std::unique(adj_.begin(), adj_.end()), adj_.end());
            const int need = sampled ? TOPK_N : 1, k = need + (int) adj_.size();
            if (k <= TOPK_FAST) {
                tv_.resize((size_t) k), ti_.resize((size_t) k);
                const int got = e.top_logits(r, k, tv_.data(), ti_.data());
                if (got >= std::min(k, vocab_)) {
                    cand_.clear();
                    for (int i = 0; i < got; ++i) cand_.emplace_back(tv_[(size_t) i], ti_[(size_t) i]);
                    // A's ids not in G: their raw values
                    std::vector<int> ids;
                    for (int id : adj_)
                        if (std::find(ti_.begin(), ti_.begin() + got, id) == ti_.begin() + got) ids.push_back(id);
                    std::vector<float> v(ids.size());
                    if (ids.empty() || e.logits_at(r, ids.data(), (int) ids.size(), v.data())) {
                        for (size_t i = 0; i < ids.size(); ++i) cand_.emplace_back(v[i], ids[i]);
                        std::sort(cand_.begin(), cand_.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.second < b.second; });
                        for (const auto& [id, b] : s_.bias) at(id) += b;
                        if (!sampled) {   // max_element's: the highest, the lowest id of equals
                            size_t m = 0;
                            for (size_t i = 1; i < cand_.size(); ++i)
                                if (cand_[i].first > cand_[m].first) m = i;
                            return cand_[m].second;
                        }
                        if (pen)
                            for (const auto& [id, c] : cnt_) {
                                if (id < 0 || id >= vocab_) continue;
                                float& l = at(id);
                                l = l > 0.f ? l / s_.pen_repeat : l * s_.pen_repeat;
                                l -= (float) c * s_.pen_freq + s_.pen_present;
                            }
                        pool_.swap(cand_);
                        top(pool_.size(), [&](size_t i) { return pool_[i]; });
                        return draw();
                    }
                }
            }
        }
        return pick(e.logits(r), recent);
    }

private:
    // a candidate's value by id (cand_ sorted by id)
    float& at(int id) {
        auto it = std::lower_bound(cand_.begin(), cand_.end(), id, [](const std::pair<float, int>& a, int b) { return a.second < b; });
        return it->first;
    }
    void count(const std::vector<int>& recent) {
        cnt_.clear();
        const size_t n = std::min(recent.size(), (size_t) s_.pen_last_n);
        for (size_t i = recent.size() - n; i < recent.size(); ++i) {
            auto it = std::find_if(cnt_.begin(), cnt_.end(), [&](const std::pair<int, int>& c) { return c.first == recent[i]; });
            if (it == cnt_.end()) cnt_.emplace_back(recent[i], 1);
            else ++it->second;
        }
    }
    void penalize(const std::vector<int>& recent) {
        cnt_.clear();
        const size_t n = std::min(recent.size(), (size_t) s_.pen_last_n);
        for (size_t i = recent.size() - n; i < recent.size(); ++i) {
            auto it = std::find_if(cnt_.begin(), cnt_.end(), [&](const std::pair<int, int>& c) { return c.first == recent[i]; });
            if (it == cnt_.end()) cnt_.emplace_back(recent[i], 1);
            else ++it->second;
        }
        for (const auto& [id, c] : cnt_) {
            if (id < 0 || id >= vocab_) continue;
            float& l = row_[(size_t) id];
            l = l > 0.f ? l / s_.pen_repeat : l * s_.pen_repeat;
            l -= (float) c * s_.pen_freq + s_.pen_present;
        }
    }
    // the TOPK_N highest logits, descending, the lower id first on ties
    void top() {
        top((size_t) vocab_, [&](size_t i) { return std::pair<float, int>(row_[i], (int) i); });
    }
    // the same over n (value, id) pairs in ascending id order (the whole row, or pick(e, ..)'s candidates)
    template <class F>
    void top(size_t n, F get) {
        auto worse = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        cand_.clear();
        for (size_t j = 0; j < n; ++j) {
            const std::pair<float, int> c = get(j);
            const float v = c.first;
            const int i = c.second;
            if ((int) cand_.size() < TOPK_N) {
                cand_.emplace_back(v, i);
                std::push_heap(cand_.begin(), cand_.end(), worse);
            } else if (v > cand_.front().first) {
                std::pop_heap(cand_.begin(), cand_.end(), worse);
                cand_.back() = {v, i};
                std::push_heap(cand_.begin(), cand_.end(), worse);
            }
        }
        std::sort(cand_.begin(), cand_.end(), worse);
    }
    int draw() {
        const int k = s_.top_k <= 0 || s_.top_k > (int) cand_.size() ? (int) cand_.size() : s_.top_k;
        int keep = k;
        const double mx = cand_[0].first;
        if (s_.top_p < 1.f) {
            double sum = 0.0, cum = 0.0;
            for (int i = 0; i < k; ++i) sum += std::exp((double) cand_[(size_t) i].first - mx);
            for (int i = 0; i < k; ++i) {
                cum += std::exp((double) cand_[(size_t) i].first - mx) / sum;
                if (cum >= (double) s_.top_p) {
                    keep = i + 1;
                    break;
                }
            }
        }
        if (s_.min_p > 0.f) {
            const float thresh = cand_[0].first + std::log(s_.min_p);
            for (int i = 1; i < keep; ++i)
                if (cand_[(size_t) i].first < thresh) {
                    keep = i;
                    break;
                }
        }
        const double inv_t = 1.0 / s_.temperature, smx = cand_[0].first * inv_t;
        p_.assign((size_t) keep, 0.0);
        double sum = 0.0;
        for (int i = 0; i < keep; ++i) sum += p_[(size_t) i] = std::exp(cand_[(size_t) i].first * inv_t - smx);
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng_) * sum;
        double cum = 0.0;
        for (int i = 0; i < keep; ++i)
            if (u < (cum += p_[(size_t) i])) return cand_[(size_t) i].second;
        return cand_[(size_t) keep - 1].second;
    }

    // its own copy: a batch slot's request ends with the line that admitted it, and a reference left the slot reading
    // freed memory (Klepet's 100k-token logit_bias is unmapped when freed: SIGSEGV with two Klepet chats at once, 8 Dec 2026)
    const Sampling s_;
    const int vocab_;
    std::mt19937_64 rng_;
    std::vector<float> row_;
    std::vector<std::pair<int, int>> cnt_;
    std::vector<std::pair<float, int>> cand_;
    std::vector<double> p_;
    std::vector<int> adj_, ti_;   // pick(e, ..): the moved ids, the engine's top ids
    std::vector<float> tv_;
    std::vector<std::pair<float, int>> pool_;   // pick(e, ..)'s candidates in id order
};

// stdin: STOP acts the moment it arrives, every other line is queued. STOP is for the latest request line in (the server
// sends a request's line and its STOP under one lock) and never for one that comes after it, however long it waits. The
// lines queued before stdin ends are still answered
// stdin, after sFNX's reader (engine/tools/sfnx_input.hpp): STOP, BSTOP <slot> and BYIELD <slot> act the moment they arrive;
// every other line is queued with its number (request lines counted in arrival order). A flag holds the number of the latest
// request it is for: STOP the latest request line in, BSTOP / BYIELD that slot's latest BGEN (BYIELD also the latest GEN)
constexpr int MAX_SLOTS = 16;
struct Input {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::pair<std::string, long>> lines;
    bool eof = false;
    long seq = 0, running = 0;
    long solo_seq = 0, slot_seq[MAX_SLOTS] = {};
    std::atomic<long> stop_upto{0}, solo_yield_upto{0}, bstop_upto[MAX_SLOTS], yield_upto[MAX_SLOTS];
    std::atomic<int> solo_yield_slot{-1};
    std::atomic<bool> stop_now{false};   // a STOP for the running request
    Input() {
        for (int i = 0; i < MAX_SLOTS; ++i) bstop_upto[i] = 0, yield_upto[i] = 0;
    }
    void run(std::istream& is) {
        std::string line;
        while (std::getline(is, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "STOP") {
                std::lock_guard<std::mutex> lk(mu);
                stop_upto = seq;
                if (running > 0 && running == seq) stop_now = true;
                continue;
            }
            int slot = -1;
            if (std::sscanf(line.c_str(), "BSTOP %d", &slot) == 1) {
                if (slot >= 0 && slot < MAX_SLOTS) bstop_upto[slot] = slot_seq[slot];
                continue;
            }
            if (std::sscanf(line.c_str(), "BYIELD %d", &slot) == 1) {
                if (slot >= 0 && slot < MAX_SLOTS) {
                    yield_upto[slot] = slot_seq[slot];
                    solo_yield_slot = slot;
                    solo_yield_upto = solo_seq;
                }
                continue;
            }
            const std::string cmd = line.substr(0, line.find(' '));
            const bool request = cmd == "GEN" || cmd == "GENI" || cmd == "BGEN" || cmd == "BGENI";
            std::lock_guard<std::mutex> lk(mu);
            long n = 0;
            if (request) {
                n = ++seq;
                if (cmd == "GEN" || cmd == "GENI") solo_seq = n;
                else if (std::sscanf(line.c_str() + cmd.size(), " %d", &slot) == 1 && slot >= 0 && slot < MAX_SLOTS)
                    slot_seq[slot] = n;
            }
            lines.emplace_back(line, n);
            cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_one();
    }
    // the next line and its request number (0: not a request): waiting for one when wait (at most wait_ms when that is >= 0), else
    // only if one is there
    bool next(std::string& line, long& n, bool wait = true, int wait_ms = -1) {
        std::unique_lock<std::mutex> lk(mu);
        if (wait && wait_ms >= 0) cv.wait_for(lk, std::chrono::milliseconds(wait_ms), [&] { return !lines.empty() || eof; });
        else if (wait) cv.wait(lk, [&] { return !lines.empty() || eof; });
        if (lines.empty()) return false;
        line = std::move(lines.front().first);
        n = lines.front().second;
        lines.pop_front();
        return true;
    }
    bool closed() {
        std::lock_guard<std::mutex> lk(mu);
        return eof && lines.empty();
    }
    void begin(long n) {
        std::lock_guard<std::mutex> lk(mu);
        running = n;
        stop_now = stop_upto == n;
    }
    void end() {
        std::lock_guard<std::mutex> lk(mu);
        running = 0;
        stop_now = false;
    }
    bool bstopped(int slot, long n) const { return bstop_upto[slot] >= n; }
    bool yielded(int slot, long n) const { return yield_upto[slot] >= n; }
};

struct Output {
    std::FILE* f;
    std::mutex mu;
    void say(const std::string& line) {
        std::lock_guard<std::mutex> lk(mu);
        std::fwrite(line.data(), 1, line.size(), f);
        std::fputc('\n', f);
        std::fflush(f);
    }
};

void say_once(const std::string& key, const std::string& what) {
    static std::mutex mu;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> lk(mu);
    if (said.insert(key).second) std::fprintf(stderr, "q4e serve: %s\n", what.c_str());
}

}  // namespace

bool wants_serve(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--serve") == 0) return true;
    return false;
}

ServeArgs parse_serve_args(int argc, char** argv) {
    ServeArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
            return argv[++i];
        };
        auto num = [&](const std::string& v) {
            long long x = 0;
            if (!whole(v, x) || x < 0 || x > INT32_MAX) throw std::runtime_error(k + " " + v + ": not a whole number >= 0");
            return (int) x;
        };
        if (k == "--serve") continue;
        else if (k == "--native" || k == "--model") a.model = val();
        else if (k == "--max-context") a.max_ctx = num(val());
        else if (k == "--spec") a.spec = num(val());
        else if (k == "--lookup") a.lookup = num(val());
        else if (k == "--mtp") a.mtp = val();
        else if (k == "--draft-vocab") a.draft_vocab = val();
        else if (k == "--conversation-cache-mib") a.cache_mib = num(val());
        else if (k == "--batch") a.batch = num(val());
        else if (k == "--vision") a.vision = true;
        else if (k == "--layer-split") val();   // Strata's layer split: q4e splits every layer across the cards
        else throw std::runtime_error("unknown argument " + k);
    }
    if (a.model.empty()) throw std::runtime_error("--native MODEL.gguf is required");
    if (a.batch < 1 || a.batch > MAX_SLOTS) throw std::runtime_error("--batch " + std::to_string(a.batch) + ": 1 .. " + std::to_string(MAX_SLOTS));
    if (a.max_ctx < 16) throw std::runtime_error("--max-context must be 16 or more");
    return a;
}

GenRequest parse_gen(const std::string& line, int vocab, int img_pad, int width) {
    std::istringstream is(line);
    std::string cmd, word, ids, emb;
    std::vector<uint64_t> img_keys;
    GenRequest r;
    is >> cmd;
    const bool images = cmd == "GENI" || cmd == "BGENI";
    if (images && (img_pad < 0 || width <= 0)) throw std::runtime_error(cmd + ": this engine was started without --vision");
    if (cmd == "BGEN" || cmd == "BGENI") {
        if (!(is >> word)) throw std::runtime_error("BGEN: no slot");
        r.slot = field_int("slot", word);
        if (r.slot < 0 || r.slot >= MAX_SLOTS) throw std::runtime_error("BGEN: slot " + word + " outside 0.." + std::to_string(MAX_SLOTS - 1));
    } else if (cmd != "GEN" && cmd != "GENI") {
        throw std::runtime_error(cmd + ": not supported by q4e");
    }
    if (!(is >> word)) throw std::runtime_error("GEN: no max_new");
    r.max_new = field_int("max_new", word);
    if (r.max_new < 1) throw std::runtime_error("GEN: max_new must be a number >= 1");
    while (is >> word) {
        const size_t eq = word.find('=');
        if (eq == std::string::npos) {
            if (images && !(is >> ids)) throw std::runtime_error(cmd + ": no token ids after the embeddings file");
            (images ? emb : ids) = word;
            break;
        }
        const std::string k = word.substr(0, eq), v = word.substr(eq + 1);
        if (k == "img_keys") {
            for (const std::string& h : split_commas(v)) img_keys.push_back(field_hex64(k, h));
        }
        else if (k == "temperature") r.s.temperature = field_float(k, v);
        else if (k == "top_p") r.s.top_p = field_float(k, v);
        else if (k == "top_k") r.s.top_k = field_int(k, v);
        else if (k == "min_p") r.s.min_p = field_float(k, v);
        else if (k == "penalty_repeat") r.s.pen_repeat = field_float(k, v);
        else if (k == "penalty_freq") r.s.pen_freq = field_float(k, v);
        else if (k == "penalty_present") r.s.pen_present = field_float(k, v);
        else if (k == "penalty_last_n") r.s.pen_last_n = field_int(k, v);
        else if (k == "seed") {
            if (v.empty() || v.size() > 20 || v.find_first_not_of("0123456789") != std::string::npos ||
                (v.size() == 20 && v > "18446744073709551615"))
                throw std::runtime_error("GEN: seed=" + v + " is not a whole number from 0 to 2^64-1");
            r.s.seed = std::stoull(v);
        }
        else if (k == "logit_bias") r.s.bias = parse_bias(v, vocab);
        else if (k == "prefill") throw std::runtime_error("GEN: prefill= (split serving) is not supported by q4e");
        // the conversation cache's hints (keep, ckpt, pin), Strata's per-request tuning, logprobs: nothing in q4e to set yet;
        // the request goes on without them (an unknown key too: said once on stderr)
        else say_once(k, k + "= is not used by q4e: such requests go on without it");
    }
    if (is >> word) throw std::runtime_error("GEN: text after the token ids");
    if (ids.empty()) throw std::runtime_error("GEN: no token ids");
    check_sampling(r.s);
    for (const std::string& t : split_commas(ids)) {
        long long v = 0;
        if (!whole(t, v)) throw std::runtime_error("GEN: token id '" + t.substr(0, 40) + "' is not a whole number");
        if (v < 0 || v >= vocab) throw std::runtime_error("GEN: token id " + t + " outside the vocabulary");
        r.ids.push_back((int) v);
    }
    if (images) attach_images(r, emb, img_keys, img_pad, width);
    else if (!img_keys.empty()) throw std::runtime_error("GEN: img_keys without images");
    return r;
}

std::vector<int> lookup_drafts(const std::vector<int>& ctx, int k, int nmin, int nmax, int* matched) {
    // one pass from the newest place back: each earlier place of the last token, its match length backwards (at most nmax); the
    // longest wins, the newest of equals
    const int L = (int) ctx.size();
    if (matched) *matched = 0;
    if (L < 2 || k <= 0) return {};
    const int lo = std::max(0, L - LOOKUP_SCAN);
    const int last = ctx[(size_t) (L - 1)];
    int best = 0, at = -1;
    for (int e = L - 2; e >= lo; --e) {
        if (ctx[(size_t) e] != last) continue;
        int m = 1;
        while (m < nmax && e - m >= 0 && ctx[(size_t) (e - m)] == ctx[(size_t) (L - 1 - m)]) ++m;
        if (m > best) {
            best = m, at = e;
            if (m == nmax) break;
        }
    }
    if (best < nmin || at < 0) return {};
    std::vector<int> d;
    for (int j = at + 1; j < L && (int) d.size() < k && ctx[(size_t) j] < IMAGE_TOK; ++j) d.push_back(ctx[(size_t) j]);   // (no image cells)
    if (matched && !d.empty()) *matched = best;
    return d;
}

DraftHook default_drafts(ServeEngine& e, const ServeArgs& a) {
    const int K = a.lookup, KM = a.spec;
    if ((K <= 0 && KM <= 0) || e.max_window() < 2) return nullptr;
    const char* mv = std::getenv("Q4E_LOOKUP_MIN");
    const int nmin_mtp = mv ? std::atoi(mv) : 6;
    // Q4E_SPEC_LONG / Q4E_SPEC_AT: use fewer drafts once the conversation reaches a depth.
    const char* lv = std::getenv("Q4E_SPEC_LONG");
    const int KL = lv ? std::max(0, std::atoi(lv)) : KM;
    const char* av = std::getenv("Q4E_SPEC_AT");
    const int at = av ? std::max(1, std::atoi(av)) : 16384;
    return [&e, K, KM, KL, at, nmin_mtp](const std::vector<int>& ctx, int room) {
        const int lim = (int) ctx.size() >= at ? KL : KM;
        int m = 0;
        std::vector<int> d = K > 0 ? lookup_drafts(ctx, std::min(K, room), 3, 16, &m) : std::vector<int>{};
        if (lim > 0 && (d.empty() || m < nmin_mtp)) {
            std::vector<int> md((size_t) std::min(lim, room));
            const int n = e.draft(ctx.back(), (int) md.size(), md.data());
            if (n > 0) d.assign(md.begin(), md.begin() + std::min(n, (int) md.size()));
        }
        return d;
    };
}

const char* finish_name(Finish f) {
    switch (f) {
        case Finish::stop: return "stop";
        case Finish::length: return "length";
        case Finish::cancel: return "cancel";
    }
    return "?";
}

Finish generate(ServeEngine& e, int first, const GenRequest& r, const DraftHook& drafts, const std::function<bool(int)>& emit,
                const std::function<bool()>& stopped, GenStats& st) {
    const auto t0 = Clock::now();
    struct Timer {
        GenStats& st;
        Clock::time_point t0;
        ~Timer() { st.decode_ms = ms_since(t0); }
    } timer{st, t0};
    if (stopped()) return Finish::cancel;
    const bool full = r.s.needs_logits();
    std::unique_ptr<Picker> pk(full ? new Picker(r.s, e.vocab()) : nullptr);
    std::vector<int> recent;   // the penalties' window: the prompt's tail, then the reply
    if (full && r.s.penalizes()) {
        const size_t n = std::min(r.ids.size(), (size_t) std::max(1, r.s.pen_last_n));
        recent.assign(r.ids.end() - (long) n, r.ids.end());
    }
    // a token for the client: false when the reply ends with it (EOS, max_new, the client gone)
    Finish why = Finish::length;
    auto put = [&](int t) {
        ++st.generated;
        if (!emit(t)) {
            why = Finish::cancel;
            return false;
        }
        if (full && r.s.penalizes()) recent.push_back(t);
        if (e.is_eos(t)) {
            why = Finish::stop;
            return false;
        }
        if (st.generated >= r.max_new) {
            why = Finish::length;
            return false;
        }
        return true;
    };
    int cur = full ? pk->pick(e, 0, recent) : first;
    if (!put(cur)) return why;
    std::vector<int> ctx;   // the conversation for prompt lookup: what the engine holds and the token it reads next
    if (drafts) {
        ctx = e.tokens();
        ctx.push_back(cur);
    }
    const int W = std::max(1, e.max_window());
    std::vector<int> win((size_t) W), next((size_t) W), seen;
    // Q4E_SERVE_PROF=1: where a round's time goes, from this loop's side (ms, printed when the reply ends)
    static const bool lp = [] { const char* v = std::getenv("Q4E_SERVE_PROF"); return v && std::string(v) == "1"; }();
    struct LoopProf {
        bool on;
        double dr = 0, ver = 0, acc = 0, com = 0, put = 0;
        int n = 0;
        Clock::time_point t = Clock::now();
        double lap() {
            const auto now = Clock::now();
            const double d = std::chrono::duration<double, std::milli>(now - t).count();
            t = now;
            return d;
        }
        ~LoopProf() {
            if (on && n)
                std::fprintf(stderr, "q4e serve loop: %d rounds: drafts %.2f, verify %.2f, accept %.2f, commit %.2f, tokens out %.2f ms a round\n", n, dr / n,
                             ver / n, acc / n, com / n, put / n);
        }
    } L{lp};
    // the drafts a window takes: Q4E_SERVE_DRAFTS0 (default 4) at first, twice as many after a window that took all it was offered
    // (up to the window: prompt lookup's long runs in edits), half as many after one that turned some down (fresh text)
    static const int dr0 = [] { const char* v = std::getenv("Q4E_SERVE_DRAFTS0"); return v ? std::max(1, std::atoi(v)) : 4; }();
    const bool plans = e.plans_drafts();
    int dcap = plans ? W - 1 : std::min(W - 1, dr0);
    for (;;) {
        if (stopped()) return Finish::cancel;
        L.lap();
        // drafts within the window, the reply's budget (a window gives its accepted drafts and one more) and the context
        const int room = std::min({W - 1, dcap, r.max_new - st.generated - 1, e.max_context() - (int) e.tokens().size() - 2});
        std::vector<int> d = drafts && room > 0 ? drafts(ctx, room) : std::vector<int>{};
        if ((int) d.size() > std::max(room, 0)) d.resize((size_t) std::max(room, 0));
        if ((int) e.tokens().size() + 1 + (int) d.size() > e.max_context()) return Finish::length;
        const int n = 1 + (int) d.size();
        win[0] = cur;
        std::copy(d.begin(), d.end(), win.begin() + 1);
        L.dr += L.lap();
        e.verify(win.data(), n, next.data());
        L.ver += L.lap();
        // a: the drafts accepted (each where the request's own pick equals it), nxt: the token after them
        int a = 0, nxt = -1;
        if (!full) {
            while (a < (int) d.size() && next[(size_t) a] == d[(size_t) a]) ++a;
            nxt = next[(size_t) a];
        } else {
            seen = recent;
            for (;; ++a) {
                const int t = pk->pick(e, a, seen);
                if (a < (int) d.size() && t == d[(size_t) a]) {
                    if (r.s.penalizes()) seen.push_back(t);
                    continue;
                }
                nxt = t;
                break;
            }
        }
        // an accepted draft that ends the reply: the engine keeps it and nothing after it
        int ends = -1;
        for (int j = 0; j < a && ends < 0; ++j)
            if (e.is_eos(d[(size_t) j])) ends = j;
        if (ends >= 0) a = ends + 1;
        L.acc += L.lap();
        e.commit(a);
        L.com += L.lap();
        ++L.n;
        ++st.rounds;
        st.drafts_offered += (long) d.size();
        st.drafts_accepted += a;
        if (!d.empty()) {
            if (a == (int) d.size() && (int) d.size() >= dcap) dcap = std::min(W - 1, 2 * dcap);
            else if (!plans && a < (int) d.size()) dcap = std::max(std::min(W - 1, dr0), dcap / 2);
        }
        for (int j = 0; j < a; ++j) {
            if (!put(d[(size_t) j])) return why;
            if (drafts) ctx.push_back(d[(size_t) j]);
        }
        cur = nxt;
        if (!put(cur)) return why;
        if (drafts) ctx.push_back(cur);
        L.put += L.lap();
    }
}

int serve(ServeEngine& e, const ServeArgs& a, std::istream& in, std::FILE* out) {
    Output o{out, {}};
    auto inp = std::make_shared<Input>();   // the reader may outlive serve() (it waits on stdin)
    std::thread([inp, &in] { inp->run(in); }).detach();
    const DraftHook drafts = default_drafts(e, a);
    const int nbatch = e.batch_slots();
    // drafts in the batch slots' windows (Q4E_BATCH_DRAFTS=0: one token a slot, as before 6 Dec)
    const bool bdrafts = nbatch > 1 && e.batch_drafts() && (a.spec > 0 || a.lookup > 0) &&
                         [] { const char* v = std::getenv("Q4E_BATCH_DRAFTS"); return !(v && std::string(v) == "0"); }();
    o.say("INFO engine=q4e version=0.1 spec=" + std::to_string(a.spec) + " lookup=" + std::to_string(a.lookup) +
          " conversation_cache_mib=" + std::to_string(e.conversation_cache_mib()) + " logit_bias=1" + (nbatch > 1 ? " batch_slots=" + std::to_string(nbatch) : "") +
          (e.info().empty() ? "" : " " + e.info()));
    // ---- batch slots: BGEN reads a prompt into a slot, answers its first token (T, DONE, BADM <slot> 1 when it goes on); the
    // decoding slots then share windows, a token each (BT <slot> <id>), until BDONE <slot> <produced> <finish> <ms> 0 0 <rounds>
    struct BSlot {
        bool decoding = false;
        long seq = 0;
        GenRequest r;
        int produced = 0, cur = -1, rounds = 0;
        std::unique_ptr<Picker> pk;
        std::vector<int> recent;
        Clock::time_point t0;
        std::vector<int> ctx;   // with drafts: the conversation (prompt lookup's), cur last
        long offered = 0, accepted = 0;
        double tried[2][16] = {}, stood[2][16] = {};   // per draft position, decayed: [0] the draft layer's, [1] lookups'
        bool full = false;      // its engine slot is full and no larger one is free yet: held (no windows) until one is
        Clock::time_point full_t0;
    };
    std::vector<BSlot> bs((size_t) std::max(nbatch, 0));
    auto slot_stopped = [&](int i) { return inp->bstopped(i, bs[(size_t) i].seq) || inp->stop_upto.load() == bs[(size_t) i].seq; };
    // a held slot (full) that has room again (e.batch_grow: moved to a larger engine slot) goes on
    auto resume_full = [&] {
        for (int i = 0; i < nbatch; ++i) {
            BSlot& x = bs[(size_t) i];
            if (!x.decoding || !x.full || slot_stopped(i)) continue;
            if (e.batch_grow(i) == 1) {
                x.full = false;
                std::fprintf(stderr, "q4e serve: slot %d goes on after %.0f ms held (its slot was full)\n", i, ms_since(x.full_t0));
            }
        }
    };
    // a slot that steps in the next window (held ones wait; a stopped one is ended there)
    auto any_decoding = [&] {
        resume_full();
        for (int i = 0; i < nbatch; ++i) {
            const BSlot& x = bs[(size_t) i];
            if (x.decoding && (!x.full || slot_stopped(i))) return true;
        }
        return false;
    };
    auto finish_slot = [&](int i, Finish f) {
        BSlot& x = bs[(size_t) i];
        char buf[160];
        std::snprintf(buf, sizeof buf, "BDONE %d %d %s %.1f %ld %ld %d", i, x.produced, finish_name(f), ms_since(x.t0), x.accepted, x.offered,
                      x.rounds);
        o.say(buf);
        x.decoding = false, x.full = false;
        x.pk.reset();
        e.batch_end(i);
        std::fprintf(stderr, "q4e serve: slot %d done: %d tokens in %.0f ms (%s), %d windows, drafts %ld of %ld%s\n", i, x.produced, ms_since(x.t0),
                     finish_name(f), x.rounds, x.accepted, x.offered, x.pk ? ", from the logits" : "");
    };
    // a full engine slot (10 Dec): the engine moves the conversation to a larger one (e.batch_grow), else it is held until one is
    // free (Q4E_SLOT_FULL=end: its reply ends there, "length", as before)
    static const bool hold_full = [] { const char* v = std::getenv("Q4E_SLOT_FULL"); return !(v && std::string(v) == "end"); }();
    // a token of slot i's: false when its reply ends with it
    auto slot_put = [&](int i, int t) {
        BSlot& x = bs[(size_t) i];
        o.say("BT " + std::to_string(i) + " " + std::to_string(t));
        ++x.produced;
        if (x.r.s.penalizes()) x.recent.push_back(t);
        if (e.is_eos(t)) return finish_slot(i, Finish::stop), false;
        if (x.produced >= x.r.max_new) return finish_slot(i, Finish::length), false;
        if (!x.full && e.batch_room(i) < 2) {
            const int g = e.batch_grow(i);
            if (g < 0 || (g == 0 && !hold_full)) return finish_slot(i, Finish::length), false;
            if (g == 0) {
                x.full = true, x.full_t0 = Clock::now();
                std::fprintf(stderr, "q4e serve: slot %d held: its engine slot is full (%d tokens written); it goes on when a larger one "
                                     "is free\n", i, x.produced);
            }
        }
        x.cur = t;
        if (bdrafts) x.ctx.push_back(t);
        return true;
    };
    // ---- drafts in the batch slots' windows (e.batch_drafts()): each greedy slot's drafts from prompt lookup (when it matched
    // Q4E_LOOKUP_MIN tokens) or the draft layer, as many as the plan expects to pay: each further draft's chance to stand (the
    // slot's record a position, decayed; priors 0.75 / 0.8) against what one row more costs the window (e.batch_ms) and, for the
    // draft layer's second draft on, a chain step (Q4E_BATCH_CHAIN_MS, 1.5, once for all slots). A sampled slot drafts too (10 Dec;
    // before, it had none: Hermes' agents wrote ~90 tok/s alone in a slot against ~115 in the one-conversation path) when the
    // engine keeps every row's logits (batch_drafts_sampled; Q4E_BATCH_DRAFTS_SAMPLED=0: none, as before): its own pick a row,
    // as generate() does
    static const double chain_ms = [] { const char* v = std::getenv("Q4E_BATCH_CHAIN_MS"); return v ? std::atof(v) : 1.5; }();
    static const bool sampled_drafts = [] { const char* v = std::getenv("Q4E_BATCH_DRAFTS_SAMPLED"); return !(v && std::string(v) == "0"); }() &&
                                       e.batch_drafts_sampled();
    static const int lk_min = [] { const char* v = std::getenv("Q4E_LOOKUP_MIN"); return v ? std::atoi(v) : 6; }();
    static const bool bprof = [] { const char* v = std::getenv("Q4E_BATCH_PROF"); return v && std::string(v) == "1"; }();
    long bwin = 0;   // the batched windows (each 16th explores: a draft past the plan, the draft layer)
    auto chance = [](const BSlot& x, int s, int j) {   // the chance that draft j of source s stands, given drafts 0 .. j - 1 did
        const double prior = s == 0 ? (j == 0 ? 0.75 : 0.65) : 0.8, w = 2.0;
        return (x.stood[s][j] + prior * w) / (x.tried[s][j] + w);
    };
    auto decode_drafts = [&](const std::vector<int>& lanes) {
        const int n = (int) lanes.size(), W = std::min(e.max_window(), 16);
        std::vector<std::vector<int>> lk((size_t) n), md;
        std::vector<int> src((size_t) n, -1), avail((size_t) n, 0), cur((size_t) n);
        for (int i = 0; i < n; ++i) {
            BSlot& x = bs[(size_t) lanes[(size_t) i]];
            cur[(size_t) i] = x.cur;
            const int room = std::min({W - 1, x.r.max_new - x.produced - 1, e.batch_room(lanes[(size_t) i]) - 2});
            if ((x.pk && !sampled_drafts) || room <= 0) continue;
            int m = 0;
            if (a.lookup > 0) lk[(size_t) i] = lookup_drafts(x.ctx, std::min(room, a.lookup), 3, 16, &m);
            if (!lk[(size_t) i].empty() && (m >= lk_min || a.spec <= 0)) src[(size_t) i] = 1, avail[(size_t) i] = (int) lk[(size_t) i].size();
            else if (a.spec > 0) src[(size_t) i] = 0, avail[(size_t) i] = std::min(room, a.spec);
        }
        // the plan: from no drafts, the next draft with the best chance while the expected tokens a ms rise. Twice: with the draft
        // layer (its drafts, and the layer after the window, so the next window has its first ones) and without it (prompt lookup's
        // drafts only, a window without the layer); the one with more tokens a ms
        auto reach = [&](int i, int j) {   // the chance that slot i's drafts 0 .. j all stand
            double r = 1.0;
            for (int q = 0; q <= j; ++q) r *= chance(bs[(size_t) lanes[(size_t) i]], src[(size_t) i], q);
            return r;
        };
        struct Plan {
            std::vector<int> d;
            int T = 0, steps = 0;   // rows, the chain steps the draft layer needs
            double tok = 0, ms = 0;
        };
        const bool may_mtp = a.spec > 0;
        // drafts in order of their chance up to the full window, the plan the prefix with the most tokens a ms (a window's ms is not
        // convex in its rows: 6 cost more than 5 a row, and long runs of prompt lookup pay best in the largest windows)
        auto make = [&](bool m, bool explore) {
            Plan p, best;
            p.d.assign((size_t) n, 0), p.T = n, p.tok = n;
            for (;;) {
                p.ms = e.batch_ms(p.T, n, m) + chain_ms * p.steps;
                if (best.d.empty() || p.tok / p.ms > best.tok / best.ms) best = p;
                if (p.T >= W) break;
                int bi = -1;
                double bg = 0.0;
                for (int i = 0; i < n; ++i)
                    if (src[(size_t) i] >= 0 && (m || src[(size_t) i] == 1) && p.d[(size_t) i] < avail[(size_t) i]) {
                        const double g = reach(i, p.d[(size_t) i]);
                        if (g > bg) bg = g, bi = i;
                    }
                if (bi < 0 || bg < 0.05) break;
                const int j = p.d[(size_t) bi];
                p.steps = src[(size_t) bi] == 0 ? std::max(p.steps, j) : p.steps;   // draft j > 0 of the layer: chain step j
                p.d[(size_t) bi] += 1, p.T += 1, p.tok += bg;
            }
            if (explore && best.T < p.T) {   // one draft past the plan, so the windows of a row more stay measured
                Plan q = best;
                int bi = -1;
                double bg = 0.0;
                for (int i = 0; i < n; ++i)
                    if (src[(size_t) i] >= 0 && (m || src[(size_t) i] == 1) && q.d[(size_t) i] < avail[(size_t) i]) {
                        const double g = reach(i, q.d[(size_t) i]);
                        if (g > bg) bg = g, bi = i;
                    }
                if (bi >= 0) {
                    q.steps = src[(size_t) bi] == 0 ? std::max(q.steps, q.d[(size_t) bi]) : q.steps;
                    q.d[(size_t) bi] += 1, q.T += 1, q.tok += bg;
                    q.ms = e.batch_ms(q.T, n, m) + chain_ms * q.steps;
                    best = q;
                }
            }
            return best;
        };
        // every 16th window explores: a draft past the plan, and the plan with the draft layer however they compare
        const bool explore = ++bwin % 16 == 0;
        Plan pm = may_mtp ? make(true, explore) : Plan{}, pl = make(false, explore && !may_mtp);
        const bool fold = may_mtp && (explore || pm.tok / pm.ms >= pl.tok / pl.ms);
        const Plan& pc = fold ? pm : pl;
        std::vector<int> plan = pc.d;
        const int T = pc.T, steps = pc.steps;
        std::vector<int> want((size_t) n, 0);
        for (int i = 0; i < n; ++i) want[(size_t) i] = src[(size_t) i] == 0 ? plan[(size_t) i] : 0;
        e.batch_mtp(lanes.data(), cur.data(), want.data(), n, md);
        std::vector<std::vector<int>> d((size_t) n);
        std::vector<int> rows((size_t) n), toks;
        for (int i = 0; i < n; ++i) {
            if (src[(size_t) i] == 1) d[(size_t) i].assign(lk[(size_t) i].begin(), lk[(size_t) i].begin() + plan[(size_t) i]);
            else if (src[(size_t) i] == 0) d[(size_t) i] = md[(size_t) i];
            rows[(size_t) i] = 1 + (int) d[(size_t) i].size();
            toks.push_back(cur[(size_t) i]);
            toks.insert(toks.end(), d[(size_t) i].begin(), d[(size_t) i].end());
        }
        std::vector<int> next(toks.size()), keep((size_t) n, 0);
        const auto tv = Clock::now();
        e.batch_verify(lanes.data(), rows.data(), n, toks.data(), next.data(), fold);
        const double vms = ms_since(tv);
        std::vector<int> nxt((size_t) n);
        std::vector<char> off_greedy((size_t) n, 0);   // a sampled slot goes on with another token than its row's greedy one
        for (int i = 0, o = 0; i < n; ++i) {
            BSlot& x = bs[(size_t) lanes[(size_t) i]];
            const std::vector<int>& di = d[(size_t) i];
            int acc = 0;
            if (x.pk) {
                // the request's own pick a row, each draft standing while the pick is that draft: the same picks in the same order
                // as one token a window, so a seeded reply is the same with drafts or without (as generate())
                const bool pen = x.r.s.penalizes() && !di.empty();
                std::vector<int> seen;
                if (pen) seen = x.recent;
                for (;; ++acc) {
                    const float* lg = acc == 0 ? e.batch_logits(lanes[(size_t) i]) : e.batch_logits_row(lanes[(size_t) i], acc);
                    if (!lg) throw std::runtime_error("q4e serve: no logits for a sampled slot's draft row");
                    const int t = x.pk->pick(lg, pen ? seen : x.recent);
                    if (acc < (int) di.size() && t == di[(size_t) acc]) {
                        if (pen) seen.push_back(t);
                        continue;
                    }
                    nxt[(size_t) i] = t;
                    break;
                }
                for (int j = 0; j < acc; ++j)   // an accepted draft that ends the reply: nothing after it
                    if (e.is_eos(di[(size_t) j])) {
                        acc = j + 1;
                        break;
                    }
                off_greedy[(size_t) i] = nxt[(size_t) i] != next[(size_t) (o + acc)];
            } else {
                while (acc < (int) di.size() && next[(size_t) (o + acc)] == di[(size_t) acc]) ++acc;
                for (int j = 0; j < acc; ++j)   // an accepted draft that ends the reply: nothing after it
                    if (e.is_eos(di[(size_t) j])) {
                        acc = j + 1;
                        break;
                    }
                nxt[(size_t) i] = next[(size_t) (o + acc)];
            }
            keep[(size_t) i] = acc;
            if (src[(size_t) i] >= 0)
                for (int j = 0; j < (int) di.size() && j < 16; ++j) {   // the record: drafts that got there and stood
                    if (j > acc) break;
                    x.tried[src[(size_t) i]][j] = 0.95 * x.tried[src[(size_t) i]][j] + 1.0;
                    x.stood[src[(size_t) i]][j] = 0.95 * x.stood[src[(size_t) i]][j] + (j < acc ? 1.0 : 0.0);
                }
            x.offered += (long) di.size(), x.accepted += acc;
            o += rows[(size_t) i];
        }
        e.batch_commit(lanes.data(), n, keep.data());
        for (int i = 0; i < n; ++i)
            if (off_greedy[(size_t) i]) e.batch_drop_draft(lanes[(size_t) i]);
        if (bprof) {
            std::string per;
            for (int i = 0; i < n; ++i)
                per += " " + std::to_string(src[(size_t) i]) + ":" + std::to_string(avail[(size_t) i]) + "/" + std::to_string(plan[(size_t) i]) + "/" +
                       std::to_string(d[(size_t) i].size()) + "/" + std::to_string(keep[(size_t) i]);
            std::fprintf(stderr, "q4e batch: %d slots, %d rows (plan %d), window %.2f ms (planned at %.2f), chain steps %d%s; src:avail/plan/drafts/kept%s\n",
                         n, (int) toks.size(), T, vms, e.batch_ms((int) toks.size(), n, fold), steps, fold ? ", the draft layer after" : "", per.c_str());
        }
        for (int i = 0; i < n; ++i) {
            BSlot& x = bs[(size_t) lanes[(size_t) i]];
            ++x.rounds;
            bool go = true;
            for (int j = 0; j < keep[(size_t) i] && go; ++j) go = slot_put(lanes[(size_t) i], d[(size_t) i][(size_t) j]);
            if (go) slot_put(lanes[(size_t) i], nxt[(size_t) i]);
        }
    };
    // live: between a prompt read's chunks (the slots whose conversation sits in an extra engine slot, batch_live)
    auto decode_step = [&](bool live = false) {
        std::vector<int> rows, toks;
        for (int i = 0; i < nbatch; ++i) {
            if (!bs[(size_t) i].decoding) continue;
            if (live && !e.batch_live(i)) continue;
            if (slot_stopped(i)) {
                finish_slot(i, Finish::cancel);
                continue;
            }
            if (bs[(size_t) i].full) continue;   // held: its slot is full (resume_full)
            rows.push_back(i), toks.push_back(bs[(size_t) i].cur);
        }
        if (rows.empty()) return;
        if (bdrafts) return decode_drafts(rows);
        std::vector<int> next(rows.size());
        e.batch_step(rows.data(), toks.data(), (int) rows.size(), next.data());
        for (size_t j = 0; j < rows.size(); ++j) {
            BSlot& x = bs[(size_t) rows[j]];
            ++x.rounds;
            const int t = x.pk ? x.pk->pick(e.batch_logits(rows[j]), x.recent) : next[j];
            slot_put(rows[j], t);
        }
    };
    auto admit = [&](GenRequest& r, long seq) {
        const int i = r.slot;
        if (i >= nbatch || bs[(size_t) i].decoding) {
            o.say("ERR BGEN: no such free slot " + std::to_string(i) + " (--batch " + std::to_string(nbatch) + ")");
            return;
        }
        BSlot& x = bs[(size_t) i];
        x.seq = seq;
        inp->begin(seq);
        struct End {
            Input& in;
            ~End() { in.end(); }
        } end{*inp};
        const auto t0 = Clock::now();
        char buf[256];
        if (inp->bstopped(i, seq) || inp->yielded(i, seq) || inp->stop_now) {
            if (inp->yielded(i, seq)) o.say("YIELDED " + std::to_string(i) + " 0");
            o.say("DONE 0 0 0.0 0.0 cancel 0 0 0");
            o.say("BADM " + std::to_string(i) + " 0");
            return;
        }
        const int total = (int) r.ids.size();
        int kept = 0, read = 0;
        auto last_pp = Clock::now() - std::chrono::hours(1);
        int first = -1;
        // the other slots write between the read's chunks (12 Dec 2026, after LianHe-BI/dual-mi50-strata-x99): after every
        // Q4E_READ_SLICE_MS of reading (1500) their windows for up to Q4E_READ_TURN_MS (500; 0: none, the read alone as before)
        static const double slice_ms = [] { const char* v = std::getenv("Q4E_READ_SLICE_MS"); return v ? std::atof(v) : 1500.0; }();
        static const double turn_ms = [] { const char* v = std::getenv("Q4E_READ_TURN_MS"); return v ? std::atof(v) : 500.0; }();
        auto slice_t0 = Clock::now();
        double paused_ms = 0;
        int turns = 0, turn_windows = 0;
        try {
            e.set_images(r.with_rows(e.image_width()));   // the prompt's pictures for the slot the read takes
            first = e.batch_read(i, r.ids.data(), total, kept, [&](int done) {
                if (turn_ms > 0 && e.batch_interleave_ok() && ms_since(slice_t0) >= slice_ms) {
                    bool any = false;
                    for (int j = 0; j < nbatch; ++j) any = any || (j != i && bs[(size_t) j].decoding && !bs[(size_t) j].full && e.batch_live(j));
                    if (any) {
                        e.batch_sync();   // the read's chunk in flight ends first (its time is the read's)
                        const auto u0 = Clock::now();
                        for (;;) {
                            bool live = false;
                            for (int j = 0; j < nbatch; ++j) live = live || (j != i && bs[(size_t) j].decoding && !bs[(size_t) j].full && e.batch_live(j));
                            if (!live || ms_since(u0) >= turn_ms) break;
                            decode_step(true);
                            ++turn_windows;
                        }
                        paused_ms += ms_since(u0);
                        ++turns;
                    }
                    slice_t0 = Clock::now();
                }
                read = done;
                if (done >= total - kept || ms_since(last_pp) >= PP_EVERY_MS) {
                    last_pp = Clock::now();
                    const double ms = ms_since(t0);
                    std::snprintf(buf, sizeof buf, "PP %d %d %.1f %.1f", kept + done, total, ms, done * 1000.0 / std::max(ms, 1e-3));
                    o.say(buf);
                }
                return !(inp->bstopped(i, seq) || inp->yielded(i, seq) || inp->stop_now);
            });
        } catch (const std::runtime_error& ex) {   // the slot cannot take it (room): refused, the engine state as it was
            const std::string w = ex.what();
            if (w.rfind("refused: ", 0) != 0) throw;
            o.say("ERR BGEN: " + w.substr(9));
            return;
        }
        const double prompt_ms = ms_since(t0);
        if (turns)
            std::fprintf(stderr, "q4e serve: slot %d's read let the other slots write %d times (%d windows, %.0f of its %.0f ms)\n", i, turns,
                         turn_windows, paused_ms, prompt_ms);
        if (first < 0) {
            if (inp->yielded(i, seq)) o.say("YIELDED " + std::to_string(i) + " " + std::to_string(kept + read));
            std::snprintf(buf, sizeof buf, "DONE 0 %d %.1f 0.0 cancel 0 0 %d", kept + read, prompt_ms, kept);
            o.say(buf);
            o.say("BADM " + std::to_string(i) + " 0");
            e.batch_end(i);
            return;
        }
        x.r = r;
        x.pk.reset(r.s.needs_logits() ? new Picker(r.s, e.vocab()) : nullptr);
        x.recent.clear();
        if (r.s.penalizes()) {
            const size_t m = std::min(r.ids.size(), (size_t) std::max(1, r.s.pen_last_n));
            x.recent.assign(r.ids.end() - (long) m, r.ids.end());
        }
        const auto t1 = Clock::now();
        const int tok = x.pk ? x.pk->pick(e.batch_logits(i), x.recent) : first;
        o.say("T " + std::to_string(tok));
        if (r.s.penalizes()) x.recent.push_back(tok);
        const bool eos = e.is_eos(tok), more = !eos && r.max_new > 1 && e.batch_room(i) >= 2;
        std::snprintf(buf, sizeof buf, "DONE 1 %d %.1f %.1f %s 0 0 %d", total, prompt_ms, ms_since(t1), eos ? "stop" : "length", kept);
        o.say(buf);
        o.say("BADM " + std::to_string(i) + (more ? " 1" : " 0"));
        if (!more) {
            e.batch_end(i);
            return;
        }
        x.decoding = true, x.full = false, x.produced = 1, x.cur = tok, x.rounds = 0, x.t0 = t1;
        x.offered = x.accepted = 0;
        for (int s = 0; s < 2; ++s)
            for (int j = 0; j < 16; ++j) x.tried[s][j] = x.stood[s][j] = 0.0;
        if (bdrafts) {
            x.ctx = r.ids;
            x.ctx.push_back(tok);
        }
        int busy = 0;
        for (const BSlot& y : bs) busy += y.decoding;
        std::fprintf(stderr, "q4e serve: slot %d admitted: prompt %d = %d reused + %d read in %.0f ms; %d slots decoding\n", i, total, kept,
                     total - kept, prompt_ms, busy);
    };
    o.say("READY " + std::to_string(std::min(a.max_ctx, e.max_context())) + " stop");
    const int max_ctx = std::min(a.max_ctx, e.max_context());
    std::string line;
    long seq = 0;
    for (;;) {
        // requests first; the decoding slots' window when none is waiting (held slots only: a look every 50 ms, a BSTOP wakes no one)
        const bool busy = any_decoding();
        bool held = false;
        for (const BSlot& x : bs) held = held || (x.decoding && x.full);
        if (!inp->next(line, seq, !busy, held ? 50 : -1)) {
            if (inp->closed()) return 0;
            try {
                decode_step();
            } catch (const std::exception& ex) {
                o.say(std::string("ERR ") + ex.what());
                std::fprintf(stderr, "q4e serve: failed: %s\n", ex.what());
                return 1;
            }
            continue;
        }
        if (line.empty()) continue;
        const std::string cmd = line.substr(0, line.find(' '));
        if (cmd == "QUIT") return 0;
        if (cmd == "VRAM") {
            long mib = 0;
            int gpu = 0;
            bool bad = false;
            std::istringstream is(line.substr(4));
            for (std::string t; is >> t;) {
                if (t.rfind("gpu=", 0) == 0) bad = bad || !(std::istringstream(t.substr(4)) >> gpu);
                else bad = bad || !(std::istringstream(t) >> mib);
            }
            if (bad) {
                o.say("ERR VRAM: VRAM <mib> [gpu=N]");
                continue;
            }
            try {
                o.say(e.vram(mib, gpu));
            } catch (const std::exception& ex) {
                o.say(std::string("ERR ") + ex.what());
            }
            continue;
        }
        if (e.vram_lent()) {   // a request while VRAM is lent (the server sends VRAM 0 first): it all comes back before anything runs
            try {
                std::fprintf(stderr, "q4e serve: a request while VRAM is lent; taking it back: %s\n", e.vram(0, 0).c_str());
            } catch (const std::exception& ex) {
                o.say(std::string("ERR ") + ex.what());
                std::fprintf(stderr, "q4e serve: taking VRAM back failed: %s\n", ex.what());
                return 1;
            }
        }
        if (cmd != "GEN" && cmd != "BGEN" && cmd != "GENI" && cmd != "BGENI") {
            o.say("ERR " + cmd + ": not supported by q4e");
            continue;
        }
        if ((cmd == "BGEN" || cmd == "BGENI") && nbatch < 2) {
            o.say("ERR BGEN: q4e runs without --batch");
            continue;
        }
        GenRequest r;
        try {
            r = parse_gen(line, e.vocab(), a.vision ? e.image_pad() : -1, a.vision ? e.image_width() : 0);
            if ((long) r.ids.size() + r.max_new + 8 > max_ctx) throw std::runtime_error(cmd + ": prompt + max_new exceed the context");
        } catch (const std::exception& ex) {
            o.say(std::string("ERR ") + ex.what());
            continue;
        }
        if (cmd == "BGEN" || cmd == "BGENI") {
            try {
                admit(r, seq);
            } catch (const std::exception& ex) {
                o.say(std::string("ERR ") + ex.what());
                std::fprintf(stderr, "q4e serve: failed: %s\n", ex.what());
                return 1;
            }
            continue;
        }
        inp->begin(seq);
        try {
            try {
                e.batch_hold();   // the decoding slots (if any) wait while this one runs alone
            } catch (const std::runtime_error& ex) {   // slot 0's decoding conversation has nowhere to go: refused, the engine as it was
                const std::string w = ex.what();
                if (w.rfind("refused: ", 0) != 0) throw;
                o.say("ERR GEN: " + w.substr(9));
                inp->end();
                continue;
            }
            e.set_images(r.with_rows(e.image_width()));   // the request's pictures (none: text positions), before anything is read
            e.batch_adopt(r.ids.data(), (int) r.ids.size());
            const auto t0 = Clock::now();
            const std::vector<int>& h = e.tokens();
            size_t same = 0;
            while (same < h.size() && same < r.ids.size() && h[same] == r.ids[same]) ++same;
            same = std::min(same, r.ids.size() - 1);   // the prompt's last token is read again for its row
            const int kept = e.rewind((int) same);
            if (kept < 0 || kept > (int) same || (int) e.tokens().size() != kept)
                throw std::runtime_error("the engine's rewind(" + std::to_string(same) + ") answered " + std::to_string(kept) + " and holds " +
                                         std::to_string(e.tokens().size()) + " tokens");
            o.say("RESUME " + std::to_string(kept));
            const int total = (int) r.ids.size();
            int read = 0;
            auto last_pp = Clock::now() - std::chrono::hours(1);
            const int first = e.prefill(r.ids.data() + kept, total - kept, [&](int done) {
                read = done;
                if (done >= total - kept || ms_since(last_pp) >= PP_EVERY_MS) {
                    last_pp = Clock::now();
                    const double ms = ms_since(t0);
                    char buf[128];
                    std::snprintf(buf, sizeof buf, "PP %d %d %.1f %.1f", kept + done, total, ms, done * 1000.0 / std::max(ms, 1e-3));
                    o.say(buf);
                }
                return !inp->stop_now;
            });
            const double prompt_ms = ms_since(t0);
            char buf[256];
            if (first < 0) {
                std::snprintf(buf, sizeof buf, "DONE 0 %d %.1f 0.0 cancel 0 0 %d", kept + read, prompt_ms, kept);
                o.say(buf);
                std::fprintf(stderr, "q4e serve: prompt read stopped after %d of %d tokens (%d reused)\n", kept + read, total, kept);
                inp->end();
                continue;
            }
            GenStats st;
            const Finish f = generate(e, first, r, drafts, [&](int t) {
                o.say("T " + std::to_string(t));
                return true;
            }, [&] { return inp->stop_now.load(); }, st);
            std::snprintf(buf, sizeof buf, "DONE %d %d %.1f %.1f %s %ld %ld %d", st.generated, total, prompt_ms, st.decode_ms, finish_name(f),
                          st.drafts_accepted, st.drafts_offered, kept);
            o.say(buf);
            std::fprintf(stderr, "q4e serve: prompt %d = %d reused + %d read in %.0f ms (%.1f tok/s), %d generated in %.0f ms (%.1f tok/s), "
                                 "%d windows, drafts %ld of %ld, %s\n",
                         total, kept, total - kept, prompt_ms, (total - kept) * 1000.0 / std::max(prompt_ms, 1e-3), st.generated, st.decode_ms,
                         st.generated * 1000.0 / std::max(st.decode_ms, 1e-3), st.rounds, st.drafts_accepted, st.drafts_offered, finish_name(f));
        } catch (const std::exception& ex) {   // the engine's state after a failure part way is unknown: the server starts it again
            o.say(std::string("ERR ") + ex.what());
            std::fprintf(stderr, "q4e serve: failed: %s\n", ex.what());
            return 1;
        }
        inp->end();
    }
    return 0;
}

}  // namespace q4e

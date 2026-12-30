// q4e's serving side: Strata's engine line protocol on stdin/stdout (SERVE.md), so Strata's own server (the OpenAI API,
// Qwen4's chat template, reasoning effort, tool calls, streaming, /health, /v1/models, /slots) runs q4e as its engine.
// Token ids only: the server tokenizes, renders the template, matches stop strings and parses tool calls.
//
//   ENGINE --serve --native MODEL.gguf [--max-context N] [--spec K] [--lookup K] [--mtp nextn] [--draft-vocab PATH]
//          [--conversation-cache-mib M] [--batch 1]
//
// In: GEN <max_new> [key=value ...] <ids csv>; STOP (the latest request ends at its next chunk or window); QUIT.
// Out: INFO ..., READY <max_ctx> stop at start; for a request RESUME <reused>, PP <read> <total> <ms> <tok/s> while the
// prompt is read, T <id> per token, then DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish>
// <drafts_accepted> <drafts_offered> <reused>, or ERR <why> (a request the engine refused; after a failure inside the
// engine ERR and the process ends, the server starts it again).
//
// The engine implements ServeEngine below; the decode loop, the drafts' policy, sampling and the protocol are here, plain
// C++17 (q4e_mock.cpp runs them without a GPU).
#pragma once

#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace q4e {

// images (7 Dec, as Strata's GENI): token ids at or above IMAGE_TOK are image cells, IMAGE_TOK | a hash of the picture and the
// cell, so a conversation's prefix matches a picture by what it is (q4e_win.cuh has the same constant for the kernels)
#ifndef Q4E_IMAGE_TOK
#define Q4E_IMAGE_TOK
constexpr int IMAGE_TOK = 1 << 30;
#endif
// a picture in a prompt: its first cell, its n = nx * ny cells (a row of the grid after another), the encoder's n rows of the
// model's width (while a read needs them; null after it)
struct Image {
    int cell = 0, n = 0, nx = 0, ny = 0;
    const float* rows = nullptr;
};

// one conversation as the serving loop sees it: its tokens, a prompt read, windows that check drafts
class ServeEngine {
public:
    virtual ~ServeEngine() = default;

    virtual int vocab() const = 0;
    virtual int max_context() const = 0;
    virtual bool is_eos(int tok) const = 0;
    // the most tokens verify() takes (1: no drafts are checked)
    virtual int max_window() const = 0;

    // the tokens the engine holds: positions 0 .. size() - 1 are read (their K/V rows and recurrent states)
    virtual const std::vector<int>& tokens() const = 0;
    // keep at most the first p positions. The recurrent states (GDN, conv, PLE's history) go back only to a copy the engine
    // kept, or to 0: the answer is where the conversation is now, 0 <= kept <= p, and tokens() has that many
    virtual int rewind(int p) = 0;
    // read ids[0 .. n) at positions tokens().size() .. in chunks of the engine's choice; after each chunk
    // chunk_done(read so far, of n) and false stops the read there (the part read stays). Returns the greedy next token
    // after the last id (logits(0) its row), -1 when stopped
    virtual int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) = 0;
    // a window at the end of the conversation: win[0] (the token last produced, not read yet) and n - 1 drafts after it;
    // next[i] = the greedy token after win[0 .. i]. Nothing is kept until commit()
    virtual void verify(const int* win, int n, int* next) = 0;
    // keep win[0 .. a] of the last verify (its first a drafts accepted): tokens() grows by a + 1, the recurrent states as
    // after win[a], the K/V rows past it dropped
    virtual void commit(int a) = 0;
    // row r of the last verify, or after prefill() the prompt's last position (r = 0): vocab() logits on the host. Only
    // a request that samples, has a logit_bias or penalties asks for them; a greedy one takes next[] / prefill()'s token
    virtual const float* logits(int r) = 0;
    // ---- a sampled pick without the whole row on the host (optional; 21 Dec 2026, engine-m5n): row r's k highest logits (the
    // values logits(r) would give) in the order value descending, the lower index first on equal values, into vals / ids;
    // returns how many (min(k, vocab)), or -1: not supported (the picker reads logits(r) then)
    virtual int top_logits(int r, int k, float* vals, int* ids) {
        (void) r, (void) k, (void) vals, (void) ids;
        return -1;
    }
    // row r's logits at ids[0 .. n) (the values logits(r) would give); false: not supported
    virtual bool logits_at(int r, const int* ids, int n, float* out) {
        (void) r, (void) ids, (void) n, (void) out;
        return false;
    }
    // the draft layer (MTP), optional: up to k tokens after `last` (the token the next verify starts with); 0: none
    virtual int draft(int last, int k, int* out) {
        (void) last, (void) k, (void) out;
        return 0;
    }
    // draft() itself decides how many drafts pay (engine-mg, 21 Dec): the loop then offers it the whole window every time
    virtual bool plans_drafts() const { return false; }
    // a line for the server's monitor (INFO key=value ...), optional
    virtual std::string info() const { return ""; }
    // VRAM mib [gpu=N] (engine-mg with MG_VRAM_ELASTIC): lend VRAM to another program on card N between requests; mib <= 0 takes it back
    virtual std::string vram(long, int) { throw std::runtime_error("VRAM: q4e has no elastic expert cache"); }
    virtual bool vram_lent() const { return false; }
    // the conversation cache's budget in MiB as it is (q4e: the park pool's, after --conversation-cache-mib and Q4E_PARK_MIB
    // have had their say; 0: none). The INFO line prints it, so what the banner says is what the engine holds
    virtual long conversation_cache_mib() const { return 0; }

    // ---- images (GENI, --vision): the image-pad token a prompt's picture runs are made of (-1: no images), and the
    // pictures of the conversation the next read goes on with (all of them, in cell order; none: text only). Their rows
    // are read until the request ends; then the same pictures again without rows
    virtual int image_pad() const { return -1; }
    virtual int image_width() const { return 0; }   // an embedding row's floats (the model's width)
    virtual void set_images(const std::vector<Image>& images) {
        if (!images.empty()) throw std::runtime_error("images are not supported by this engine");
    }

    // ---- batch slots (--batch N, BGEN): conversations that decode together, one token each a window. 0: none
    virtual int batch_slots() const { return 0; }
    // the engine's own conversation (tokens(), the one GEN reads and decodes) free of the slots' (a decoding slot's moves out)
    virtual void batch_hold() {}
    // before a GEN reads ids: a free slot that holds the start of them may become the engine's own conversation (only the rest is read)
    virtual void batch_adopt(const int* ids, int n) { (void) ids, (void) n; }
    // a request's whole prompt into slot s (a free slot): what it reuses of the engine's own conversation goes in kept; then
    // as prefill(): the greedy next token, -1 when chunk_done stopped the read
    virtual int batch_read(int s, const int* ids, int n, int& kept, const std::function<bool(int)>& chunk_done) {
        (void) s, (void) ids, (void) n, (void) kept, (void) chunk_done;
        return -1;
    }
    // a token of each of slots[0 .. n) (toks[i] at slot i's next position): next[i] the greedy token after it
    virtual void batch_step(const int* slots, const int* toks, int n, int* next) { (void) slots, (void) toks, (void) n, (void) next; }
    // slot s's row of the last batch_step (or after batch_read, its prompt's last position): vocab() logits on the host
    virtual const float* batch_logits(int s) {
        (void) s;
        return nullptr;
    }
    // positions slot s can still take
    virtual int batch_room(int s) const {
        (void) s;
        return 0;
    }
    // slot s's conversation filled the room it has: 1 it has room again (moved to a larger place), 0 not yet (the serving loop
    // holds it and asks again when another reply ends), -1 never (its reply ends: length)
    virtual int batch_grow(int s) {
        (void) s;
        return -1;
    }
    // slot s's request ended
    virtual void batch_end(int s) { (void) s; }
    // ---- other slots' windows between the chunks of a prompt read (12 Dec 2026, after LianHe-BI/dual-mi50-strata-x99's 8K pieces):
    // batch_interleave_ok() true inside batch_read's chunked read, where batch_sync() lets the read's chunk in flight end and the
    // decoding slots that batch_live() (their conversation in an extra slot, not parked for the read) may take windows; the read's
    // own state stays as it was, each slot's tokens are the ones it gets without the read
    virtual bool batch_interleave_ok() const { return false; }
    virtual bool batch_live(int s) const {
        (void) s;
        return true;
    }
    virtual void batch_sync() {}
    // ---- drafts in the batch slots' windows (optional; false: batch_step's one token a slot). batch_mtp: each of slots[0 .. n)
    // (cur[i] its next token, not read yet) up to want[i] drafts from the draft layer, cut at the first under the engine's gate
    // (its first from the slot's last window, the next ones one draft-layer window of the slots a step). batch_verify: slot
    // slots[i]'s rows[i] tokens (its next token, then its drafts; toks slot after slot), next: each row's greedy token, nothing
    // kept until batch_commit: slot slots[i] keeps its first keep[i] + 1 rows (the token and its accepted drafts). mtp: the draft
    // layer runs after the window too, so the next window has its first drafts (false: none from it next time)
    virtual bool batch_drafts() const { return false; }
    virtual void batch_mtp(const int* slots, const int* cur, const int* want, int n, std::vector<std::vector<int>>& out) {
        (void) slots, (void) cur, (void) want;
        out.assign((size_t) n, {});
    }
    virtual void batch_verify(const int* slots, const int* rows, int n, const int* toks, int* next, bool mtp = true) {
        (void) slots, (void) rows, (void) n, (void) toks, (void) next, (void) mtp;
    }
    virtual void batch_commit(const int* slots, int n, const int* keep) { (void) slots, (void) n, (void) keep; }
    // after batch_verify, before batch_commit: slot s's row r (r = 0: batch_logits), so a sampled conversation picks a row at a
    // time over its drafts; nullptr: rows past the first are not kept (no drafts for a sampled conversation)
    virtual const float* batch_logits_row(int s, int r) { return r == 0 ? batch_logits(s) : nullptr; }
    virtual bool batch_drafts_sampled() const { return false; }   // batch_logits_row has every row: sampled slots draft too
    // after batch_commit: slot s goes on with another token than the greedy one of its last kept row (a sampled pick), so the
    // draft the draft layer made from that row's pair is not for it
    virtual void batch_drop_draft(int s) { (void) s; }
    // a batched window's ms for T rows over n slots, with or without the draft layer after it (the serving loop's plan: drafts where
    // they are expected to pay); 0: unknown
    virtual double batch_ms(int T, int n, bool mtp) const {
        (void) T, (void) n, (void) mtp;
        return 0.0;
    }
};

// Strata's engine arguments (the config's "args", after --serve)
struct ServeArgs {
    std::string model, mtp, draft_vocab;
    int max_ctx = 262144;
    int spec = 0;      // --spec: MTP drafts a window (0: none)
    int lookup = 0;    // --lookup: prompt-lookup drafts a window (0: none)
    int batch = 1;
    long cache_mib = -1;   // --conversation-cache-mib (-1 or 0: not given — the q4e templates pass 0, and a 0 there must not
                           // turn parking off). A value above 0 sets the park pool's budget unless Q4E_PARK_MIB is set too
                           // (then the environment wins, said once)
    bool vision = false;   // --vision: GENI requests (pictures as strata-vision's embeddings)
};
ServeArgs parse_serve_args(int argc, char** argv);
bool wants_serve(int argc, char** argv);   // --serve among the arguments

// a request's sampling as Strata's server sends it (GEN keys); temperature 0: greedy
struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f;
    int top_k = 0;
    float pen_repeat = 1.f, pen_freq = 0.f, pen_present = 0.f;
    int pen_last_n = 64;
    std::optional<uint64_t> seed;
    std::vector<std::pair<int, float>> bias;   // logit_bias, sorted by token
    bool penalizes() const { return pen_repeat != 1.f || pen_freq != 0.f || pen_present != 0.f; }
    // the logits on the host: a request that samples or has a logit_bias. A greedy one with penalties takes the cards' argmax (the
    // picker applies penalties only when it samples, as sFNX; 4 Dec: Strata's server adds the card's presence_penalty 1.5 to every
    // greedy request, and reading a row a draft for nothing cost 4.9 ms a round of 5)
    bool needs_logits() const { return temperature > 0.f || !bias.empty(); }
};

struct GenRequest {
    int slot = -1;   // BGEN's slot (GEN: -1)
    int max_new = 0;
    Sampling s;
    std::vector<int> ids;
    // GENI: the pictures (rows null) and their rows, image after image; with_rows() points them in
    std::vector<Image> images;
    std::vector<float> img_rows;
    std::vector<Image> with_rows(int width) const {
        std::vector<Image> v = images;
        size_t o = 0;
        for (Image& im : v) im.rows = img_rows.data() + o, o += (size_t) im.n * width;
        return v;
    }
};
// GEN <max_new> [key=value ...] <ids csv>, or BGEN <slot> <max_new> ...; GENI <max_new> [key=value ...] <embeddings file> <ids
// csv> with pictures (img_pad: the image-pad token, width: the rows' width; -1 / 0: the engine takes none). Throws
// std::runtime_error with the reason
GenRequest parse_gen(const std::string& line, int vocab, int img_pad = -1, int width = 0);

// prompt lookup: the longest n-gram (nmax .. nmin tokens) that ends ctx and occurs earlier in it, at its latest place; up to
// k of the tokens that followed it there; matched: the n-gram's length (0: none)
std::vector<int> lookup_drafts(const std::vector<int>& ctx, int k, int nmin = 2, int nmax = 4, int* matched = nullptr);

// the drafts for the window after ctx (its last token is the window's first): ctx, the most drafts the window takes -> drafts
using DraftHook = std::function<std::vector<int>(const std::vector<int>& ctx, int room)>;
// q4e's policy: prompt lookup (--lookup, n-grams of 3..16), taken when it matched Q4E_LOOKUP_MIN (6) tokens or more, or when
// there is no draft layer; else the draft layer (--spec), and the lookup's drafts when the layer offers none
DraftHook default_drafts(ServeEngine& e, const ServeArgs& a);

enum class Finish { stop, length, cancel };
const char* finish_name(Finish f);

struct GenStats {
    int generated = 0, rounds = 0;
    long drafts_offered = 0, drafts_accepted = 0;
    double decode_ms = 0;
};
// the decode loop after a prompt read: `first` (the prompt read's next token) and on, every token to emit (false: stop
// now). Drafts from `drafts` (null: none) are checked a window at a time; a request that samples accepts a draft where its
// draw equals it, so the reply has the request's distribution with or without drafts
Finish generate(ServeEngine& e, int first, const GenRequest& r, const DraftHook& drafts, const std::function<bool(int)>& emit,
                const std::function<bool()>& stopped, GenStats& st);

// the line protocol on in / out until QUIT or the end of in: INFO and READY first. Returns the process's exit code
int serve(ServeEngine& e, const ServeArgs& a, std::istream& in = std::cin, std::FILE* out = stdout);

}  // namespace q4e

#include "serve.h"

#include "draft.h"
#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
int argmax_row(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (v[i] > v[best]) best = i;
    return best;
}
}

int serve_loop(const std::string & model, const std::string & draft_path,
               int max_ctx, int max_chunk, int n_draft) {
    if (max_ctx <= 0 || max_chunk < 8 || n_draft <= 0) {
        std::cerr << "serve: bad args\n";
        return 2;
    }
    MuseEngineOptions opt;
    opt.max_ctx = max_ctx;
    opt.max_chunk = max_chunk;
    opt.decode_mode = true;
    opt.need_all_logits = true;
    opt.preload_emb_ram = true;
    opt.capture_layers = {2, 14, 26, 38, 50};
    MuseEngine eng(model, opt);
    DFlashDraft draft(draft_path, eng, max_ctx, max_chunk);
    eng.preload_head_split();
    const int vocab = eng.n_vocab();
    std::vector<float> logits((size_t) vocab);
    std::cout << "READY vocab=" << vocab << " layers=" << eng.n_layers()
              << " max_ctx=" << max_ctx << " max_chunk=" << max_chunk
              << " n_draft=" << n_draft << "\n" << std::flush;

    std::string cmd;
    while (std::cin >> cmd) {
        if (cmd == "PING") {
            std::cout << "PONG\n" << std::flush;
            continue;
        }
        if (cmd == "QUIT") break;
        if (cmd != "GEN") {
            std::cout << "ERROR unknown command\n" << std::flush;
            break;
        }
        int n_prompt = 0, max_new = 0, n_stops = 0;
        if (!(std::cin >> n_prompt >> max_new >> n_stops)) {
            std::cout << "ERROR bad request header\n" << std::flush;
            break;
        }
        if (n_prompt <= 0 || max_new <= 0 || n_stops < 0) {
            std::cout << "ERROR bad request args\n" << std::flush;
            break;
        }
        std::vector<int> stops((size_t) n_stops);
        for (int i = 0; i < n_stops; ++i) std::cin >> stops[i];
        std::vector<int> ids((size_t) n_prompt);
        for (int i = 0; i < n_prompt; ++i) std::cin >> ids[i];
        const auto t0 = std::chrono::steady_clock::now();
        try {
            if (!std::cin) throw std::runtime_error("short request");
            if (n_prompt >= max_ctx) throw std::runtime_error("context overflow");
            std::cout << "BEGIN " << n_prompt << " " << max_new << "\n";

            // The drafter has a 2048-token SWA window on every layer, so only the
            // last window+block prompt features are useful to its KV cache.
            const int suffix = std::min(n_prompt, 2048 + 16);
            const int prefix = n_prompt - suffix;
            if (prefix > 0) {
                eng.set_capture_enabled(false);
                eng.prefill(ids.data(), prefix, 0, false, nullptr);
                eng.set_capture_enabled(true);
                eng.prefill(ids.data() + prefix, suffix, prefix, true, logits.data());
                draft.inject(eng.captured_features(), eng.captured_tokens(), prefix);
            } else {
                eng.set_capture_enabled(true);
                eng.prefill(ids.data(), n_prompt, 0, true, logits.data());
                draft.inject(eng.captured_features(), eng.captured_tokens(), 0);
            }

            int generated = 0;
            const char * reason = "max_new";
            int rounds = 0, drafted_total = 0, accepted_total = 0;
            auto is_stop = [&](int t) {
                for (int s : stops) if (t == s) return true;
                return false;
            };
            auto emit = [&](int t) -> bool {
                std::cout << "TOK " << t << "\n";
                ++generated;
                if (is_stop(t)) { reason = "stop"; return true; }
                if (generated >= max_new) { reason = "max_new"; return true; }
                return false;
            };

            int tok = argmax_row(logits.data(), vocab);
            bool done = emit(tok);
            int pos0 = n_prompt;
            while (!done) {
                if (pos0 + 1 >= max_ctx) { reason = "ctx"; break; }
                const int dmax = std::min(n_draft, max_ctx - pos0 - 1);
                std::vector<int> drafts;
                draft.draft_greedy(tok, pos0, dmax, drafts);
                if (drafts.empty()) { reason = "ctx"; break; }
                const int n_verify = 1 + (int) drafts.size();
                if (pos0 + n_verify > max_ctx) { reason = "ctx"; break; }
                std::vector<int> batch((size_t) n_verify);
                batch[0] = tok;
                for (int i = 0; i < (int) drafts.size(); ++i) batch[1 + i] = drafts[i];

                eng.prefill(batch.data(), n_verify, pos0, false, nullptr);
                std::vector<int> pred_ids((size_t) n_verify);
                std::exception_ptr inject_ep, verify_ep;
                const float * verify_feats = eng.captured_features();
                std::thread inject_thread([&]() {
                    try {
                        draft.inject(verify_feats, n_verify, pos0);
                    } catch (...) {
                        inject_ep = std::current_exception();
                    }
                });
                try {
                    eng.verify_argmax_last_chunk(n_verify, pred_ids.data());
                } catch (...) {
                    verify_ep = std::current_exception();
                }
                inject_thread.join();
                if (inject_ep) std::rethrow_exception(inject_ep);
                if (verify_ep) std::rethrow_exception(verify_ep);

                int accepted = 0;
                bool mismatch = false;
                int correction = -1;
                for (int i = 0; i < (int) drafts.size(); ++i) {
                    if (pred_ids[i] == drafts[i]) {
                        ++accepted;
                    } else {
                        correction = pred_ids[i];
                        mismatch = true;
                        break;
                    }
                }
                if (!mismatch) correction = pred_ids[drafts.size()];
                for (int i = 0; i < accepted && !done; ++i) done = emit(drafts[i]);
                if (!done) done = emit(correction);
                ++rounds;
                drafted_total += (int) drafts.size();
                accepted_total += accepted;
                pos0 += accepted + 1;
                tok = correction;
                std::cout << std::flush;
                if (done) break;
            }
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            std::cout << "END " << reason << " " << generated << " " << ms << " "
                      << rounds << " " << drafted_total << " " << accepted_total << "\n"
                      << std::flush;
        } catch (const std::exception & e) {
            std::cout << "ERROR " << e.what() << "\n" << std::flush;
            std::cerr << "serve: " << e.what() << "\n";
            return 1;
        }
    }
    return 0;
}

// mg_power.hpp (20 Dec 2026): engine-m5n's m5n_power.hpp (q4e's Q4E_READ_POWER, 16 Dec) for engine-mg, unchanged but for
// the names: MG_READ_POWER=W[:MIN] raises the cards' power limit to W watts while a prompt read of MIN or more tokens runs
// (default 8192), MG_READ_POWER_BASE, MG_READ_POWER_CMD (default "sudo -n nvidia-smi -pl"). Measured 19 Dec on a 4,198-token
// read in chunks of 2048: 530 tok/s at 125 W, 582 at 185 W.
#pragma once
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

namespace mg {
// ---------------------------------------------------------------- MG_READ_POWER (16 Dec 2026)
// MG_READ_POWER=W[:MIN]: while a prompt read of MIN or more tokens (default 8192) runs, the cards' power limit is W watts. At 125 W
// a P100 reading runs at ~1,122 MHz (power-bound) against 1,328 at 185 W: the 36k read took 1,724 -> 2,000 tok/s (7 Dec), the same
// bits. Writing is bound by memory and gains little, so the limit goes back 2 s after the last long read ends (several reads in a
// row keep it up). The limit before is read with nvidia-smi when a raised stretch begins (MG_READ_POWER_BASE, default 125, if it
// gives nothing); a limit already at W or above is left alone. The command is
// MG_READ_POWER_CMD W (default "sudo -n nvidia-smi -pl": password-less sudo, every NVIDIA card of the machine), run on a worker
// thread, so a read never waits for it. Off without MG_READ_POWER.
struct ReadPower {
    int w = 0, min_tok = 8192, base_def = 125;
    std::string cmd = "sudo -n nvidia-smi -pl";
    std::mutex mu;
    std::condition_variable cv;
    int active = 0, applied = 0, base = 0;
    std::chrono::steady_clock::time_point last_end{};
    bool stop = false;
    std::thread th;
    static ReadPower& get() {
        static ReadPower p;
        return p;
    }
    ReadPower() {
        const char* e = std::getenv("MG_READ_POWER");
        if (!e || !*e) return;
        w = std::atoi(e);
        if (const char* c = std::strchr(e, ':')) min_tok = std::max(1, std::atoi(c + 1));
        if (const char* b = std::getenv("MG_READ_POWER_BASE")) base_def = std::atoi(b);
        if (const char* c = std::getenv("MG_READ_POWER_CMD")) cmd = c;
        if (w <= 0) return;
        std::fprintf(stderr, "mg: MG_READ_POWER: %d W while reading %d+ tokens (%s)\n", w, min_tok, cmd.c_str());
        th = std::thread([this] { loop(); });
    }
    ~ReadPower() {
        if (!th.joinable()) return;
        {
            std::lock_guard<std::mutex> g(mu);
            stop = true, active = 0;
        }
        cv.notify_all();
        th.join();
    }
    // the limit before a raised stretch is kept in a file while the stretch lasts: an engine killed mid-read leaves it for the next
    // start, which sets that limit again. One name for all our engines: the next one started may be another (26 Dec)
    static std::string mark_path() { return "/dev/shm/p100-read-power-" + std::to_string(getuid()); }
    void at_start() {
        if (w <= 0) return;
        FILE* f = std::fopen(mark_path().c_str(), "r");
        if (!f) return;
        int b = 0;
        if (std::fscanf(f, "%d", &b) != 1) b = 0;
        std::fclose(f);
        std::remove(mark_path().c_str());
        if (b > 0) {
            std::fprintf(stderr, "mg: MG_READ_POWER: an engine stopped while reading left the limit raised; ");
            apply(b);
        }
    }
    static int limit_now() {
        FILE* f = popen("nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits 2>/dev/null", "r");
        if (!f) return 0;
        char buf[64] = {};
        const bool ok = std::fgets(buf, sizeof buf, f) != nullptr;
        pclose(f);
        return ok ? (int) std::lround(std::atof(buf)) : 0;
    }
    // keep > 0: raising, the limit to go back to written to the mark file first; 0: going back, the mark removed after
    void apply(int watts, int keep = 0) {
        if (keep > 0)
            if (FILE* f = std::fopen(mark_path().c_str(), "w")) std::fprintf(f, "%d\n", keep), std::fclose(f);
        const std::string c = cmd + " " + std::to_string(watts) + " > /dev/null 2>&1";
        const int rc = std::system(c.c_str());
        if (keep <= 0) std::remove(mark_path().c_str());
        std::fprintf(stderr, "mg: power limit %d W%s\n", watts, rc == 0 ? "" : " (the command failed)");
    }
    void loop() {
        std::unique_lock<std::mutex> g(mu);
        while (true) {
            const bool want = active > 0 || std::chrono::steady_clock::now() - last_end < std::chrono::seconds(2);
            if (stop && applied == 1 && base) {   // the engine ends: back to the limit before
                const int b = base;
                applied = 0;
                g.unlock();
                apply(b);
                g.lock();
            }
            if (stop) return;
            if (want && !applied) {
                g.unlock();
                int now = limit_now();
                g.lock();
                if (now <= 0) now = base_def;   // nvidia-smi gave nothing: the default limit to go back to
                base = now;
                applied = now < w ? 1 : -1;   // -1: the limit is at W or higher already, left alone
                if (applied == 1) {
                    const int b = base;
                    g.unlock();
                    apply(w, b);
                    g.lock();
                }
            } else if (!want && applied) {
                const int b = applied == 1 ? base : 0;
                applied = 0;
                if (b) {
                    g.unlock();
                    apply(b);
                    g.lock();
                }
            }
            if (active > 0 || !applied) cv.wait(g);
            else cv.wait_for(g, std::chrono::milliseconds(500));
        }
    }
    struct Hold {   // a read's stretch: raised while any hold of a long read is alive
        bool on = false;
        explicit Hold(int n) {
            ReadPower& p = get();
            if (p.w <= 0 || n < p.min_tok) return;
            on = true;
            {
                std::lock_guard<std::mutex> g(p.mu);
                ++p.active;
            }
            p.cv.notify_all();
        }
        ~Hold() {
            if (!on) return;
            ReadPower& p = get();
            {
                std::lock_guard<std::mutex> g(p.mu);
                --p.active;
                p.last_end = std::chrono::steady_clock::now();
            }
            p.cv.notify_all();
        }
    };
};


}  // namespace mg

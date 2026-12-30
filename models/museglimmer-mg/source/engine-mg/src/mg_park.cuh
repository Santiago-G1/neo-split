// mg_park.cuh (22 Dec 2026): what saves reading a conversation again, included by mg.cu inside namespace mg before MgServe.
//  - Snap: the window layers' rings (and the drafter's) as they were after a prompt's last token, in page-locked RAM. A chat's next prompt
//    leaves the last reply's reasoning out, so it goes on from there; when the reply wrote more than the rings keep beside the window
//    (1,024 tokens) the engine had to read everything from 0. Now it goes back to the snapshot (~10 ms).
//  - Conv: a whole conversation (its tokens, snapshots, the global layers' K and V) in RAM while another one uses the cards: 13 KB a token,
//    ~10 GB/s each way. MG_PARK_MIB (default 8192, at most a quarter of the free RAM; 0: off), the longest unused goes first.
// Every byte comes back as it was: the replies do not change.
//  - The disk tier (28 Dec 2026, MG_PARK_DIR=DIR): a conversation that RAM cannot hold (more than MG_PARK_MIB, or RAM's longest unused
//    when RAM fills) goes to a file in DIR instead of being dropped, and comes back from it when a prompt shares more with it than with
//    anything else: a SATA SSD reads ~0.5 GB/s, against 200-430 tok/s of reading the text again (1M tokens: ~26 s against ~1.8 h). The
//    files outlive the engine: a restarted engine finds the ones of its model, drafter and layout (a fingerprint in each file).
//    MG_PARK_DISK_GIB (64): the most the files take, the longest unused go first. MG_PARK_DISK_MIN (8192): shorter conversations are not
//    written. A file holds what RAM would (the tokens, each card's global K/V rows [0, n), the snapshots' rings) with a check of every
//    byte; one that does not check out is deleted and the conversation read again. Writes go to DIR's page cache (no fsync on the
//    request's path: the check covers a file the disk did not finish), under a .tmp name that becomes the file when it is complete.
#pragma once

struct Sum {   // a 64-bit check of a byte stream, the same however the stream is cut into pieces
    uint64_t h[4] = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};
    uint64_t n = 0;
    unsigned char carry[32];
    int nc = 0;
    static uint64_t mix(uint64_t h, uint64_t w) {
        h ^= w * 0x9E3779B97F4A7C15ull;
        h = (h << 31) | (h >> 33);
        return h * 0xBF58476D1CE4E5B9ull;
    }
    void block(const unsigned char* p) {
        uint64_t w[4];
        std::memcpy(w, p, 32);
        h[0] = mix(h[0], w[0]), h[1] = mix(h[1], w[1]), h[2] = mix(h[2], w[2]), h[3] = mix(h[3], w[3]);
    }
    void add(const void* d, size_t len) {
        const unsigned char* p = (const unsigned char*) d;
        n += len;
        if (nc) {
            const size_t t = std::min(len, (size_t) (32 - nc));
            std::memcpy(carry + nc, p, t);
            nc += (int) t, p += t, len -= t;
            if (nc < 32) return;
            block(carry), nc = 0;
        }
        for (; len >= 32; p += 32, len -= 32) block(p);
        if (len) std::memcpy(carry, p, len), nc = (int) len;
    }
    uint64_t done() {
        if (nc) std::memset(carry + nc, 0, (size_t) (32 - nc)), block(carry), nc = 0;
        uint64_t r = mix(0, n);
        for (const uint64_t x : h) r = mix(r, x);
        return r;
    }
};
struct DiskFile {   // a park file's bytes in order, the checked ones through the Sum
    int fd = -1;
    Sum sum;
    ~DiskFile() {
        if (fd >= 0) ::close(fd);
    }
    bool put(const void* p, size_t n, bool check = true) {
        if (check) sum.add(p, n);
        const char* c = (const char*) p;
        while (n) {
            const ssize_t w = ::write(fd, c, std::min(n, (size_t) 1 << 30));
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) return false;
            c += w, n -= (size_t) w;
        }
        return true;
    }
    bool get(void* p, size_t n, bool check = true) {
        char* c = (char*) p;
        const size_t all = n;
        while (n) {
            const ssize_t r = ::read(fd, c, std::min(n, (size_t) 1 << 30));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            c += r, n -= (size_t) r;
        }
        if (check) sum.add(p, all);
        return true;
    }
};
// a file: DiskHead, nsnap DiskSnapRec, the tokens (int32), card 0's global K/V then card 1's (each layer's K rows then V rows, as
// Parker::global_kv copies them), each snapshot's rings for card 0 then card 1 (as Parker::rings copies them), DiskTail
struct DiskHead {
    char magic[8];       // "MGPARK01"
    uint64_t fp;         // the model, the drafter and the layout (Parker::disk_init)
    int32_t nprompt, nsnap;
    int64_t kv_bytes;    // a card's global K/V
};
struct DiskSnapRec {
    int32_t pos, hi, d_lo, d_hi, d_top, pad;
    int64_t bytes;       // a card's rings
};
struct DiskTail {
    uint64_t sum;        // Sum of the tokens and every K/V byte after them
    char magic[8];       // "MGPKEND"
};
struct DiskConv {
    std::string path;
    std::vector<int> toks;
    size_t bytes = 0;
    double used = 0;     // seconds since 1970: the file's time, renewed when it is used
};

struct HostPool {   // page-locked blocks, kept for the next use
    static constexpr size_t BLK = (size_t) 32 << 20;
    std::vector<char*> free_;
    size_t total = 0;
    char* get() {
        if (free_.empty()) {
            char* p;
            CK(cudaHostAlloc((void**) &p, BLK, cudaHostAllocPortable));
            total += BLK;
            return p;
        }
        char* p = free_.back();
        free_.pop_back();
        return p;
    }
    void put(std::vector<char*>& v) {
        free_.insert(free_.end(), v.begin(), v.end());
        v.clear();
    }
};
struct Snap {
    int pos = 0, hi = 0, d_lo = 0, d_hi = 0, d_top = 0;   // hi: MgServe's (what the rings hold: [hi - cap, hi))
    std::vector<char*> h[NC];
};
struct Conv {
    std::vector<int> toks;
    int nprompt = 0;
    std::vector<Snap> snaps;
    std::vector<char*> kv[NC];
    long used = 0;
    size_t blocks() const {
        size_t n = kv[0].size() + kv[1].size();
        for (auto& s : snaps) n += s.h[0].size() + s.h[1].size();
        return n;
    }
};
struct Parker {
    static int avail_mib() {   // (page-locked memory cannot be swapped: at most a quarter of what is free at the start)
        if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[128];
            long kb = -1;
            while (kb < 0 && std::fgets(line, sizeof line, f)) std::sscanf(line, "MemAvailable: %ld", &kb);
            std::fclose(f);
            if (kb >= 0) return (int) (kb >> 10);
        }
        return 32768;
    }
    Model& M;
    Drafter* dr;
    HostPool pool;
    std::vector<Conv> parked;
    long clock_ = 0;
    size_t budget = (size_t) (env("MG_PARK_MIB") ? std::max(0, std::atoi(env("MG_PARK_MIB"))) : std::min(8192, avail_mib() / 4)) << 20;
    int keep = env("MG_SNAPS") ? std::max(0, std::atoi(env("MG_SNAPS"))) : 3;   // snapshots of the conversation on the cards
    Parker(Model& m, Drafter* d) : M(m), dr(d) {}
    // a card's memory pieces to / from blocks, one after another
    struct Copier {
        HostPool& pool;
        std::vector<char*>& v;
        bool save;
        cudaStream_t st;
        size_t at = 0;
        void operator()(void* dev, size_t n) {
            char* d = (char*) dev;
            while (n) {
                const size_t b = at / HostPool::BLK, o = at % HostPool::BLK, m = std::min(n, HostPool::BLK - o);
                if (save && b >= v.size()) v.push_back(pool.get());
                if (save) CK(cudaMemcpyAsync(v[b] + o, d, m, cudaMemcpyDeviceToHost, st));
                else CK(cudaMemcpyAsync(d, v[b] + o, m, cudaMemcpyHostToDevice, st));
                d += m, at += m, n -= m;
            }
        }
    };
    void rings(Snap& s, bool save) {   // the window layers' rows (all, or the first pos), the drafter's
        g_pool.both([&](int c) {
            CK(cudaSetDevice(c));
            Card& K = M.cards[c];
            std::vector<char*>& v = s.h[c];
            Copier cp{pool, v, save, K.st};
            for (auto& L : K.L)
                if (L.swa) {
                    const size_t n = (size_t) std::min(L.cap, s.pos) * HD * 2;
                    cp(L.K, n), cp(L.V, n);
                }
            if (dr)
                for (auto& L : dr->D[c].L) {
                    const size_t n = (size_t) std::min(D2RING, s.pos + WMAX) * D2KV * HD * 2;
                    cp(L.K, n), cp(L.V, n);
                }
            CK(cudaStreamSynchronize(K.st));
        });
    }
    void reserve(Snap& s) {   // (the pool is not for two threads: blocks first)
        size_t n = 0;
        for (auto& L : M.cards[0].L)
            if (L.swa) n += (size_t) std::min(L.cap, s.pos) * HD * 4;
        if (dr) n += (size_t) D2L * std::min(D2RING, s.pos + WMAX) * D2KV * HD * 4;
        for (int c = 0; c < NC; ++c)
            while (s.h[c].size() * HostPool::BLK < n) s.h[c].push_back(pool.get());
    }
    void drop(Snap& s) {
        for (int c = 0; c < NC; ++c) pool.put(s.h[c]);
    }
    void take(std::vector<Snap>& snaps, int pos, int hi) {
        if (keep <= 0 || pos < 32) return;
        if (dr) dr->flush();
        for (size_t i = 0; i < snaps.size();)
            if (snaps[i].pos >= pos) drop(snaps[i]), snaps.erase(snaps.begin() + (long) i);
            else ++i;
        while ((int) snaps.size() >= keep) drop(snaps[0]), snaps.erase(snaps.begin());
        Snap s;
        s.pos = pos, s.hi = hi;
        if (dr) s.d_lo = dr->inj_lo, s.d_hi = dr->inj_hi, s.d_top = dr->top;
        reserve(s);
        rings(s, true);
        snaps.push_back(std::move(s));
    }
    void restore(Snap& s) {
        if (dr) dr->flush();
        rings(s, false);
        if (dr) dr->inj_lo = s.d_lo, dr->inj_hi = s.d_hi, dr->top = s.d_top, dr->pend = 0;
    }
    // the global layers' rows [0, n) of a conversation
    void global_kv(Conv& v, int n, bool save) {
        size_t bytes = 0;
        for (auto& L : M.cards[0].L)
            if (!L.swa) bytes += (size_t) n * 2 * KVQ_ROW;
        if (save)
            for (int c = 0; c < NC; ++c)
                while (v.kv[c].size() * HostPool::BLK < bytes) v.kv[c].push_back(pool.get());
        g_pool.both([&](int c) {
            CK(cudaSetDevice(c));
            Card& K = M.cards[c];
            Copier cp{pool, v.kv[c], save, K.st};
            for (auto& L : K.L)
                if (!L.swa) cp(L.K, (size_t) n * KVQ_ROW), cp(L.V, (size_t) n * KVQ_ROW);
            CK(cudaStreamSynchronize(K.st));
        });
    }
    void release(Conv& v) {
        for (int c = 0; c < NC; ++c) pool.put(v.kv[c]);
        for (auto& s : v.snaps) drop(s);
        v.snaps.clear();
    }
    size_t held() const {
        size_t n = 0;
        for (auto& p : parked) n += p.blocks();
        return n * HostPool::BLK;
    }
    // ---- the disk tier (MG_PARK_DIR, see the top)
    std::string dir = env("MG_PARK_DIR") ? env("MG_PARK_DIR") : "";
    size_t disk_cap = (size_t) ((env("MG_PARK_DISK_GIB") ? std::max(0.0, std::atof(env("MG_PARK_DISK_GIB"))) : 64.0) * 1073741824.0);
    int disk_min = env("MG_PARK_DISK_MIN") ? std::max(1, std::atoi(env("MG_PARK_DISK_MIN"))) : 8192;
    uint64_t fp = 0;
    std::string prefix;   // the fingerprint in hex: this engine's file names start with it
    std::vector<DiskConv> disk;
    static double wall() { return (double) std::time(nullptr); }
    size_t disk_held() const {
        size_t n = 0;
        for (auto& d : disk) n += d.bytes;
        return n;
    }
    size_t kv_bytes(int n) const {   // a card's global K/V rows [0, n)
        size_t b = 0;
        for (auto& L : M.cards[0].L)
            if (!L.swa) b += (size_t) n * 2 * KVQ_ROW;
        return b;
    }
    size_t snap_bytes(int pos) const {   // a card's rings in a snapshot (what reserve() takes)
        size_t n = 0;
        for (auto& L : M.cards[0].L)
            if (L.swa) n += (size_t) std::min(L.cap, pos) * HD * 4;
        if (dr) n += (size_t) D2L * std::min(D2RING, pos + WMAX) * D2KV * HD * 4;
        return n;
    }
    using Regs = std::vector<std::pair<char*, size_t>>;
    Regs kv_regs(int c, int n) {
        Regs r;
        for (auto& L : M.cards[c].L)
            if (!L.swa) r.push_back({(char*) L.K, (size_t) n * KVQ_ROW}), r.push_back({(char*) L.V, (size_t) n * KVQ_ROW});
        return r;
    }
    static Regs pieces(const Regs& r) {
        Regs p;
        for (auto& x : r)
            for (size_t o = 0; o < x.second; o += HostPool::BLK) p.push_back({x.first + o, std::min(HostPool::BLK, x.second - o)});
        return p;
    }
    // a card's regions to / from the file through two page-locked blocks: the next copy runs while this block goes to / comes from the file
    bool dev_to_file(DiskFile& f, int c, const Regs& r, char* const* buf) {
        const Regs P = pieces(r);
        if (P.empty()) return true;
        CK(cudaSetDevice(c));
        cudaStream_t st = M.cards[c].st;
        CK(cudaMemcpyAsync(buf[0], P[0].first, P[0].second, cudaMemcpyDeviceToHost, st));
        for (size_t i = 0; i < P.size(); ++i) {
            CK(cudaStreamSynchronize(st));
            if (i + 1 < P.size()) CK(cudaMemcpyAsync(buf[(i + 1) & 1], P[i + 1].first, P[i + 1].second, cudaMemcpyDeviceToHost, st));
            if (!f.put(buf[i & 1], P[i].second)) {
                CK(cudaStreamSynchronize(st));
                return false;
            }
        }
        return true;
    }
    bool file_to_dev(DiskFile& f, int c, const Regs& r, char* const* buf) {
        const Regs P = pieces(r);
        if (P.empty()) return true;
        CK(cudaSetDevice(c));
        cudaStream_t st = M.cards[c].st;
        if (!f.get(buf[0], P[0].second)) return false;
        for (size_t i = 0; i < P.size(); ++i) {
            CK(cudaMemcpyAsync(P[i].first, buf[i & 1], P[i].second, cudaMemcpyHostToDevice, st));
            const bool ok = i + 1 >= P.size() || f.get(buf[(i + 1) & 1], P[i + 1].second);
            CK(cudaStreamSynchronize(st));
            if (!ok) return false;
        }
        return true;
    }
    bool blocks_to_file(DiskFile& f, const std::vector<char*>& v, size_t bytes) {
        for (size_t b = 0; bytes; ++b) {
            const size_t m = std::min(bytes, HostPool::BLK);
            if (b >= v.size() || !f.put(v[b], m)) return false;
            bytes -= m;
        }
        return true;
    }
    bool file_to_blocks(DiskFile& f, std::vector<char*>& v, size_t bytes) {
        for (size_t b = 0; bytes; ++b) {
            const size_t m = std::min(bytes, HostPool::BLK);
            if (b >= v.size()) v.push_back(pool.get());
            if (!f.get(v[b], m)) return false;
            bytes -= m;
        }
        return true;
    }
    static std::string file_id(const std::string& p) {   // a file's name, size and time: a changed model or drafter file does not match
        if (p.empty()) return "none";
        struct stat st {};
        if (::stat(p.c_str(), &st) != 0) return "missing " + p;
        return p.substr(p.find_last_of('/') + 1) + ":" + std::to_string((long long) st.st_size) + ":" + std::to_string((long long) st.st_mtime);
    }
    void disk_drop(size_t i) {
        ::unlink(disk[i].path.c_str());
        disk.erase(disk.begin() + (long) i);
    }
    // the engine's start: the fingerprint, and the files in DIR that have it (a write that did not finish is deleted)
    void disk_init(const std::string& model, const std::string& drafter) {
        if (dir.empty()) return;
        int nglob = 0, cap = 0;
        for (auto& L : M.cards[0].L) {
            if (L.swa) cap = L.cap;
            else ++nglob;
        }
        std::string lay = "mg-park 1|" + file_id(model) + "|" + (dr ? file_id(drafter) : std::string("no drafter")) + "|NC " + std::to_string(NC) +
                          " NL " + std::to_string(NL) + " HD " + std::to_string(HD) + " global " + std::to_string(nglob) + " cap " + std::to_string(cap) +
                          " window " + std::to_string(M.swa_window) + " tmax " + std::to_string(M.tmax);
        if (dr) lay += " D2 " + std::to_string(D2L) + " " + std::to_string(D2RING) + " " + std::to_string(D2KV) + " " + std::to_string(WMAX);
        uint64_t h = 1469598103934665603ull;
        for (const unsigned char ch : lay) h = (h ^ ch) * 1099511628211ull;
        fp = h;
        char hex[17];
        std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) fp);
        prefix = hex;
        ::mkdir(dir.c_str(), 0700);
        DIR* dp = ::opendir(dir.c_str());
        if (!dp) {
            std::fprintf(stderr, "mg serve: MG_PARK_DIR %s cannot be opened (%s): no disk tier\n", dir.c_str(), std::strerror(errno));
            dir.clear();
            return;
        }
        int other = 0;
        auto ends = [](const std::string& s, const char* t) {
            const size_t n = std::strlen(t);
            return s.size() >= n && s.compare(s.size() - n, n, t) == 0;
        };
        while (const dirent* e = ::readdir(dp)) {
            const std::string nm = e->d_name, path = dir + "/" + nm;
            if (ends(nm, ".mgpk.tmp") && nm.rfind(prefix, 0) == 0) {
                ::unlink(path.c_str());
                continue;
            }
            if (!ends(nm, ".mgpk")) continue;
            DiskFile f;
            f.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            DiskHead hd{};
            struct stat st {};
            if (f.fd < 0 || !f.get(&hd, sizeof hd, false) || std::memcmp(hd.magic, "MGPARK01", 8) || hd.fp != fp || hd.nprompt <= 0 || hd.nsnap < 1 ||
                hd.nsnap > 64 || ::fstat(f.fd, &st) || ::lseek(f.fd, (off_t) (sizeof hd + (size_t) hd.nsnap * sizeof(DiskSnapRec)), SEEK_SET) < 0) {
                ++other;
                continue;
            }
            DiskConv d;
            d.path = path, d.bytes = (size_t) st.st_size, d.used = (double) st.st_mtime;
            d.toks.resize((size_t) hd.nprompt);
            if (f.get(d.toks.data(), d.toks.size() * 4, false)) disk.push_back(std::move(d));
        }
        ::closedir(dp);
        std::fprintf(stderr, "mg serve: MG_PARK_DIR %s: %zu conversations of this engine (%.1f GiB), %d other files; at most %.0f GiB, from %d tokens\n",
                     dir.c_str(), disk.size(), disk_held() / 1073741824.0, other, disk_cap / 1073741824.0, disk_min);
    }
    // a conversation to a file: its first n tokens, the global K/V from RAM (ram: a parked Conv's blocks) or from the cards (ram null);
    // its snapshots are in RAM either way
    bool to_disk(const std::vector<int>& toks, int n, std::vector<Snap>& snaps, Conv* ram) {
        if (dir.empty() || n < disk_min || snaps.empty() || n > (int) toks.size()) return false;
        for (auto& d : disk)   // the same conversation is on disk already (it came from there and has not grown)
            if (d.toks.size() == (size_t) n && std::equal(d.toks.begin(), d.toks.end(), toks.begin())) {
                d.used = wall();
                ::utime(d.path.c_str(), nullptr);
                std::fprintf(stderr, "mg serve: a conversation of %d tokens is on disk already\n", n);
                return true;
            }
        size_t bytes = sizeof(DiskHead) + snaps.size() * sizeof(DiskSnapRec) + (size_t) n * 4 + NC * kv_bytes(n) + sizeof(DiskTail);
        for (auto& s : snaps) bytes += NC * snap_bytes(s.pos);
        if (bytes > disk_cap) {
            std::fprintf(stderr, "mg serve: a conversation of %d tokens (%.1f GiB) is more than MG_PARK_DISK_GIB: not parked\n", n, bytes / 1073741824.0);
            return false;
        }
        const double t0 = now_s();
        for (size_t i = 0; i < disk.size();)   // files this conversation goes on from: no longer needed
            if (disk[i].toks.size() < (size_t) n && std::equal(disk[i].toks.begin(), disk[i].toks.end(), toks.begin())) disk_drop(i);
            else ++i;
        while (!disk.empty() && disk_held() + bytes > disk_cap) {
            size_t o = 0;
            for (size_t i = 1; i < disk.size(); ++i)
                if (disk[i].used < disk[o].used) o = i;
            disk_drop(o);
        }
        char name[64];
        std::snprintf(name, sizeof name, "%s-%lld.mgpk", prefix.c_str(),
                      (long long) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
        const std::string path = dir + "/" + name, tmp = path + ".tmp";
        DiskFile f;
        f.fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        bool ok = f.fd >= 0;
        DiskHead h{};
        std::memcpy(h.magic, "MGPARK01", 8);
        h.fp = fp, h.nprompt = n, h.nsnap = (int32_t) snaps.size(), h.kv_bytes = (int64_t) kv_bytes(n);
        ok = ok && f.put(&h, sizeof h, false);
        for (auto& s : snaps) {
            const DiskSnapRec r{s.pos, s.hi, s.d_lo, s.d_hi, s.d_top, 0, (int64_t) snap_bytes(s.pos)};
            ok = ok && f.put(&r, sizeof r, false);
        }
        ok = ok && f.put(toks.data(), (size_t) n * 4);
        if (ram)
            for (int c = 0; c < NC; ++c) ok = ok && blocks_to_file(f, ram->kv[c], kv_bytes(n));
        else if (ok) {
            std::vector<char*> buf{pool.get(), pool.get()};
            for (int c = 0; c < NC; ++c) ok = ok && dev_to_file(f, c, kv_regs(c, n), buf.data());
            pool.put(buf);
        }
        for (auto& s : snaps)
            for (int c = 0; c < NC; ++c) ok = ok && blocks_to_file(f, s.h[c], snap_bytes(s.pos));
        DiskTail t{f.sum.done(), {}};
        std::memcpy(t.magic, "MGPKEND", 8);
        ok = ok && f.put(&t, sizeof t, false);
        const int err = errno;
        if (f.fd >= 0) ok = ::close(f.fd) == 0 && ok, f.fd = -1;
        if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
            ::unlink(tmp.c_str());
            std::fprintf(stderr, "mg serve: parking a conversation of %d tokens on disk failed (%s)\n", n, std::strerror(err ? err : errno));
            return false;
        }
        disk.push_back({path, std::vector<int>(toks.begin(), toks.begin() + n), bytes, wall()});
        std::fprintf(stderr, "mg serve: a conversation of %d tokens parked on disk in %.1f s (%.2f GiB; %zu on disk, %.1f GiB)\n", n, now_s() - t0,
                     bytes / 1073741824.0, disk.size(), disk_held() / 1073741824.0);
        return true;
    }
    // file i's conversation onto the cards: toks, snaps and hi become its. false: the file did not check out and is gone; what the
    // cards hold is then undefined (the caller starts from an empty conversation)
    bool from_disk(size_t i, std::vector<int>& toks, std::vector<Snap>& snaps, int& hi) {
        DiskConv& d = disk[i];
        DiskFile f;
        f.fd = ::open(d.path.c_str(), O_RDONLY | O_CLOEXEC);
        DiskHead h{};
        bool ok = f.fd >= 0 && f.get(&h, sizeof h, false) && !std::memcmp(h.magic, "MGPARK01", 8) && h.fp == fp && h.nprompt == (int) d.toks.size() &&
                  h.nprompt < M.ctx && h.nsnap >= 1 && h.nsnap <= 64 && h.kv_bytes == (int64_t) kv_bytes(h.nprompt);
        std::vector<DiskSnapRec> rec(ok ? (size_t) h.nsnap : 0);
        for (auto& r : rec) ok = ok && f.get(&r, sizeof r, false) && r.pos >= 1 && r.pos <= h.nprompt && r.bytes == (int64_t) snap_bytes(r.pos);
        std::vector<int> t(ok ? (size_t) h.nprompt : 0);
        ok = ok && f.get(t.data(), t.size() * 4) && t == d.toks;
        std::vector<Snap> got;
        if (ok) {
            std::vector<char*> buf{pool.get(), pool.get()};
            for (int c = 0; c < NC && ok; ++c) ok = file_to_dev(f, c, kv_regs(c, h.nprompt), buf.data());
            pool.put(buf);
            for (auto& r : rec) {
                if (!ok) break;
                Snap s;
                s.pos = r.pos, s.hi = r.hi, s.d_lo = r.d_lo, s.d_hi = r.d_hi, s.d_top = r.d_top;
                reserve(s);
                for (int c = 0; c < NC && ok; ++c) ok = file_to_blocks(f, s.h[c], (size_t) r.bytes);
                got.push_back(std::move(s));
            }
            DiskTail tl{};
            ok = ok && f.get(&tl, sizeof tl, false) && !std::memcmp(tl.magic, "MGPKEND", 8) && tl.sum == f.sum.done();
        }
        if (!ok) {
            for (auto& s : got) drop(s);
            std::fprintf(stderr, "mg serve: %s does not check out: deleted, the conversation is read again\n", d.path.c_str());
            disk_drop(i);
            return false;
        }
        toks = std::move(t), snaps = std::move(got);
        restore(snaps.back()), hi = snaps.back().hi;
        d.used = wall();
        ::utime(d.path.c_str(), nullptr);
        return true;
    }
    // the conversation on the cards into RAM (its first nprompt tokens: what a later prompt can share), its snapshots with it; one that
    // RAM cannot hold goes to disk (MG_PARK_DIR), and so do the ones RAM lets go of to make room
    bool park(const std::vector<int>& toks, int nprompt, std::vector<Snap>& snaps) {
        size_t need = (size_t) nprompt * 13 * 2 * KVQ_ROW * NC;
        for (auto& s : snaps) need += (s.h[0].size() + s.h[1].size()) * HostPool::BLK;
        if (snaps.empty()) return false;
        if (budget == 0 || need > budget) return to_disk(toks, nprompt, snaps, nullptr);
        Conv v;
        v.toks.assign(toks.begin(), toks.begin() + nprompt);
        v.nprompt = nprompt, v.used = ++clock_;
        const double t0 = now_s();
        while (!parked.empty() && held() + need > budget) {
            size_t o = 0;
            for (size_t i = 1; i < parked.size(); ++i)
                if (parked[i].used < parked[o].used) o = i;
            to_disk(parked[o].toks, parked[o].nprompt, parked[o].snaps, &parked[o]);
            release(parked[o]);
            parked.erase(parked.begin() + (long) o);
        }
        global_kv(v, nprompt, true);
        v.snaps = std::move(snaps);
        snaps.clear();
        parked.push_back(std::move(v));
        std::fprintf(stderr, "mg serve: a conversation of %d tokens parked in RAM in %.0f ms (%zu parked, %.1f GiB)\n", nprompt, (now_s() - t0) * 1e3, parked.size(),
                     held() / 1073741824.0);
        return true;
    }
};

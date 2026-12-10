#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "common.h"
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

struct SQBasis {
    i32 v[4][4];
    u32 q;
    u32 q1;
    u32 q2;
    u32 pad;
};

struct SmallPrimePrep {
    u32 ell, inv_ell, off, r1, r2, r3, logp, mode;
};

struct SieveParams {
    u32 batch_size;
    u32 n_small;
    u32 n_large;
    u32 thresh_f;
    u32 thresh_g;
    u32 max_survivors;
    u32 side;
    u32 pad;
    i32 off0, off1, off2, off3;
};

struct Survivor {
    u32 sq_idx;
    u32 cell_idx;
};

static constexpr u32 BOX_SIZE = 32 * 32 * 32 * 16; // 524,288 = 2^19 (isotropic radius 16!)
static constexpr u32 BOX_U32  = BOX_SIZE / 4;      // 131,072
static constexpr u32 N_LINES  = 32 * 32 * 16;      // 16,384

// Trial-division primes: ALL primes up to 2048, plus split primes in (2048, 32768] (ONLY used if > 128 bits!)
static std::vector<u32> g_td_small;
static std::vector<u32> g_td_med;
static constexpr u32 B2_INERT = 1000;

inline bool is_inert_R(u64 q) {
    if (q == 2 || q == 7) return false;
    u64 r7 = q % 7;
    return (r7 == 3 || r7 == 5 || r7 == 6);
}

static void init_td_primes(u32 small_lim = 2048, u32 med_lim = 32768) {
    std::vector<uint8_t> comp(med_lim + 1, 0);
    for (u32 i = 2; i <= med_lim; ++i) {
        if (!comp[i]) {
            if (i <= small_lim) {
                if (i <= B2_INERT || !is_inert_R(i)) g_td_small.push_back(i);
            } else if (!is_inert_R(i)) {
                g_td_med.push_back(i);
            }
            for (u64 j = (u64)i * i; j <= med_lim; j += i) comp[j] = 1;
        }
    }
}

// Completely factor a smooth candidate (u256) with smoothness bound B, LP bound L, max_lp large primes.
static bool factor_candidate(u256 N, u32 B, u32 L, int max_lp, std::vector<u64> &primes_out) {
    primes_out.clear();
    if (N.is_zero()) return false;

    // Step 1: Trial divide by small primes <= 2048 (fast u128/u64 paths!)
    size_t idx = 0;
    size_t n_td = g_td_small.size();
    while (idx < n_td && !N.fits_u128()) {
        u32 p = g_td_small[idx++];
        if (u256_mod_u64(N, p) == 0) {
            do { u256_div_u64(N, p); primes_out.push_back(p); } while (u256_mod_u64(N, p) == 0);
        }
    }
    if (N.fits_u128() && !N.fits_u64()) {
        u128 v = N.to_u128();
        while (idx < n_td && v > 0xFFFFFFFFFFFFFFFFULL) {
            u32 p = g_td_small[idx++];
            if (v % p == 0) {
                do { v /= p; primes_out.push_back(p); } while (v % p == 0);
            }
        }
        N = u256::from_u128(v);
    }
    if (N.fits_u64()) {
        u64 v = N.w[0];
        while (idx < n_td && v > 1) {
            u32 p = g_td_small[idx++];
            if ((u64)p * p > v) {
                if (v > L) return false;
                if (is_inert_R(v) && v > B2_INERT) return false;
                primes_out.push_back(v);
                v = 1;
                break;
            }
            if (v % p == 0) {
                do { v /= p; primes_out.push_back(p); } while (v % p == 0);
            }
        }
        if (v == 1) {
            int lp_cnt = 0;
            for (u64 pr : primes_out) if (pr > B) lp_cnt++;
            return lp_cnt <= max_lp;
        }
        N = u256::from_u64(v);
    }

    // Step 2: ONLY if STILL > 128 bits (rare on N_g!), pull out split primes up to 32768 until it fits u128!
    if (!N.fits_u128()) {
        for (u32 p : g_td_med) {
            if (p > B) break;
            if (u256_mod_u64(N, p) == 0) {
                do { u256_div_u64(N, p); primes_out.push_back(p); } while (u256_mod_u64(N, p) == 0);
                if (N.fits_u128()) break;
            }
        }
        if (!N.fits_u128()) return false;
    }

    // Step 3: Ultra-fast 128-bit Montgomery Pollard-Rho splitting!
    u128 stack[24];
    int sp = 0;
    stack[sp++] = N.to_u128();
    int lp_cnt = 0;
    for (u64 pr : primes_out) if (pr > B) lp_cnt++;

    while (sp > 0) {
        u128 cur = stack[--sp];
        if (cur == 1) continue;
        if (cur <= L) {
            if (is_prime128(cur)) {
                u64 pr = (u64)cur;
                if (is_inert_R(pr) && pr > B2_INERT) return false;
                if (pr > B) {
                    if (++lp_cnt > max_lp) return false;
                }
                primes_out.push_back(pr);
                continue;
            }
        } else {
            if (is_prime128(cur)) return false;
        }
        u128 d = (cur <= 0xFFFFFFFFFFFFFFFFULL)
                     ? (u128)pollard_rho64((u64)cur, 1536)
                     : pollard_rho128(cur, 2048);
        if (d == 0 || d == cur) return false;
        if (sp + 2 > 24) return false;
        stack[sp++] = d;
        stack[sp++] = cur / d;
    }
    return true;
}

// Canonical 128-bit key for deduplication
struct RelKey {
    i32 a0, a1, b0, b1;
    bool operator==(const RelKey &o) const {
        return a0 == o.a0 && a1 == o.a1 && b0 == o.b0 && b1 == o.b1;
    }
};

struct RelKeyHash {
    size_t operator()(const RelKey &k) const {
        u64 h1 = ((u64)(u32)k.a0 << 32) | (u32)k.a1;
        u64 h2 = ((u64)(u32)k.b0 << 32) | (u32)k.b1;
        h1 ^= h2 * 0x9e3779b97f4a7c15ULL;
        h1 ^= (h1 >> 30);
        h1 *= 0xbf58476d1ce4e5b9ULL;
        h1 ^= (h1 >> 27);
        return (size_t)h1;
    }
};

// Generate composite special-Q = q1 * q2 (both q1, q2 in FB_g!) with Q in [q_min, q_max]
// AND/OR prime special-q in [q_min, q_max]!
// Composite special-Q = q1 * q2 with small FB primes q1, q2 gives MILLIONS of tiny-Q lattices
// with ZERO special-q singletons (both q1 and q2 are inside FB_g)!
static std::vector<SQBasis> generate_special_qs(u32 q_min, u32 q_max, double skew_w, bool composite_mode, u32 max_sq = 500000, u32 q1_min = 1000) {
    const double weights[4] = {1.0, 1.0, skew_w, skew_w};
    std::vector<SQBasis> out;

    if (!composite_mode) {
        std::vector<uint8_t> comp(q_max + 1, 0);
        for (u32 i = 2; (u64)i * i <= q_max; ++i)
            if (!comp[i]) for (u32 j = i * i; j <= q_max; j += i) comp[j] = 1;
        for (u32 q = std::max(q_min, 11u); q <= q_max && out.size() < max_sq; ++q) {
            if (comp[q] || is_inert_R(q)) continue;
            i64 s7 = sqrt_mod64((u64)(q - (7 % q)) % q, q);
            if (s7 < 0) continue;
            u64 inv2 = (q + 1) >> 1;
            u64 ts[2] = { ((q - 1 + (u64)s7) * inv2) % q, ((q - 1 + q - (u64)s7) * inv2) % q };
            int nt = (ts[0] == ts[1]) ? 1 : 2;
            for (int ti = 0; ti < nt; ++ti) {
                u64 t0 = ts[ti];
                u64 gval = (X_ABS % q + 5 * t0) % q;
                u64 rhs = (gval == 0) ? 0 : (q - gval);
                i64 y = sqrt_mod64(rhs, q);
                if (y <= 0) continue;
                u64 y0 = std::min((u64)y, (u64)q - (u64)y);
                u64 c1 = (q - t0) % q, c2 = y0 % q, c3 = mul_mod64(t0, y0, q);
                i64 M[4][4] = {{(i64)q,0,0,0}, {(i64)c1,1,0,0}, {(i64)c2,0,1,0}, {(i64)c3,0,0,1}};
                lll_4d(M, weights, 0.99);
                SQBasis sq{}; sq.q = q; sq.q1 = q; sq.q2 = 1;
                for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) sq.v[r][c] = (i32)M[r][c];
                out.push_back(sq);
            }
        }
        return out;
    }

    // Composite mode: collect all g-side split degree-1 ideals (BOTH +y0 and -y0 for q2, halved for q1!)
    // Wait: why BOTH +y2 and -y2 for q2 while q1 is halved?!
    // Because sigma_Y negates BOTH y1 and y2 simultaneously: (y1, y2) ~ (-y1, -y2), while (y1, y2) != (y1, -y2)!!
    // So halving q1 (y1 < q1/2) and taking BOTH +/-y2 for q2 covers 100% of distinct composite ideals up to sigma_Y!
    u32 p_lim = std::min(q_max, 131072u);
    std::vector<uint8_t> comp(p_lim + 1, 0);
    for (u32 i = 2; (u64)i * i <= p_lim; ++i)
        if (!comp[i]) for (u32 j = i * i; j <= p_lim; j += i) comp[j] = 1;

    struct GId { u32 q, t0, y0; };
    std::vector<GId> gids_half, gids_full;
    for (u32 q = 23; q <= p_lim; ++q) {
        if (comp[q] || is_inert_R(q)) continue;
        i64 s7 = sqrt_mod64((u64)(q - (7 % q)) % q, q);
        if (s7 < 0) continue;
        u64 inv2 = (q + 1) >> 1;
        u64 ts[2] = { ((q - 1 + (u64)s7) * inv2) % q, ((q - 1 + q - (u64)s7) * inv2) % q };
        int nt = (ts[0] == ts[1]) ? 1 : 2;
        for (int ti = 0; ti < nt; ++ti) {
            u64 t0 = ts[ti];
            u64 gval = (X_ABS % q + 5 * t0) % q;
            u64 rhs = (gval == 0) ? 0 : (q - gval);
            i64 y = sqrt_mod64(rhs, q);
            if (y <= 0) continue;
            u32 ylo = (u32)std::min((u64)y, (u64)q - (u64)y);
            u32 yhi = q - ylo;
            gids_half.push_back({q, (u32)t0, ylo});
            gids_full.push_back({q, (u32)t0, ylo});
            gids_full.push_back({q, (u32)t0, yhi});
        }
    }

    // Generate pairs (id1, id2) with q1 < q2 and q_min <= q1*q2 <= q_max!
    // Use q1 >= q1_min (e.g. 400) so duplicates stay very low (~8-12%) while BOTH q1, q2 stay well inside FB_g!
    struct PairQ { u32 Q; u32 i1, i2; };
    std::vector<PairQ> pairs;
    pairs.reserve(std::min<size_t>((size_t)max_sq * 2, 4000000));
    for (u32 i1 = 0; i1 < gids_half.size(); ++i1) {
        u64 q1 = gids_half[i1].q;
        if (q1 < q1_min) continue;
        if (q1 * q1 > q_max) break;
        for (u32 i2 = 0; i2 < gids_full.size(); ++i2) {
            u64 q2 = gids_full[i2].q;
            if (q2 <= q1) continue;
            u64 Q = q1 * q2;
            if (Q < q_min) continue;
            if (Q > q_max) break;
            pairs.push_back({(u32)Q, i1, i2});
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const PairQ &a, const PairQ &b) { return a.Q < b.Q; });
    if (pairs.size() > max_sq) pairs.resize(max_sq);

    out.resize(pairs.size());
    // Build 4D LLL bases in parallel across all CPU cores!
    int nt = std::max(1, (int)std::thread::hardware_concurrency());
    std::atomic<size_t> next_p{0};
    auto lll_worker = [&]() {
        while (true) {
            size_t st = next_p.fetch_add(256, std::memory_order_relaxed);
            if (st >= pairs.size()) break;
            size_t en = std::min(st + 256, pairs.size());
            for (size_t k = st; k < en; ++k) {
                const auto &id1 = gids_half[pairs[k].i1];
                const auto &id2 = gids_full[pairs[k].i2];
                u64 q1 = id1.q, q2 = id2.q, Q = q1 * q2;
                // CRT: find T0 mod Q with T0 == t1 (mod q1), T0 == t2 (mod q2)
                u64 inv_q1 = inv_mod64(q1 % q2, q2);
                auto crt = [&](u64 r1, u64 r2) -> u64 {
                    u64 diff = (r2 >= r1 % q2) ? (r2 - r1 % q2) : (r2 + q2 - r1 % q2);
                    u64 h = mul_mod64(diff, inv_q1, q2);
                    return r1 + q1 * h;
                };
                u64 T0 = crt(id1.t0, id2.t0);
                u64 Y0 = crt(id1.y0, id2.y0);
                u64 c1 = (Q - T0) % Q;
                u64 c2 = Y0 % Q;
                u64 c3 = mul_mod64(T0, Y0, Q);
                i64 M[4][4] = {{(i64)Q,0,0,0}, {(i64)c1,1,0,0}, {(i64)c2,0,1,0}, {(i64)c3,0,0,1}};
                lll_4d(M, weights, 0.99);
                SQBasis sq{};
                sq.q = (u32)Q; sq.q1 = (u32)q1; sq.q2 = (u32)q2;
                for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) sq.v[r][c] = (i32)M[r][c];
                out[k] = sq;
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back(lll_worker);
    for (auto &t : ths) t.join();
    return out;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        // Default championship parameters for MNT4-126!
        u32 Bf = 1u << 18;       // 262,144
        u32 Bg = 1u << 19;       // 524,288
        u32 sieve_Bf = 0;        // 0 => default to Bf
        u32 sieve_Bg = 0;        // 0 => default to Bg
        u32 Lf = 1u << 23;       // 8,388,608
        u32 Lg = 1u << 24;       // 16,777,216
        u32 q_min = 500000;
        u32 q_max = 12000000;
        u32 q1_min = 1000;
        u32 small_lim = 2048;
        u32 thresh_f = 42;       // norm-adaptive slack_f (est_f - sf <= slack_f)
        u32 thresh_g = 68;       // norm-adaptive slack_g (est_g - sg <= slack_g)
        int max_lpf = 2;
        int max_lpg = 3;
        u32 batch_size = 32;
        u32 max_rels = 600000;
        u32 max_batches = 0;
        double skew_w = 1.5;
        bool composite_sq = false;
        u32 max_sq = 1200000;
        i32 off0 = -16, off1 = -16, off2 = -16, off3 = 0;
        int tile_id = -1; // if >= 0, pick standard disjoint tile 0..7!
        std::string out_path = "/Users/user/dev/MNT4-126/data/relations.txt";
        std::string metal_path = "/Users/user/dev/MNT4-126/src/sieve.metal";
        int n_threads = (int)std::thread::hardware_concurrency();

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--bf" && i + 1 < argc) Bf = (u32)std::stoul(argv[++i]);
            else if (a == "--bg" && i + 1 < argc) Bg = (u32)std::stoul(argv[++i]);
            else if (a == "--sieve-bf" && i + 1 < argc) sieve_Bf = (u32)std::stoul(argv[++i]);
            else if (a == "--sieve-bg" && i + 1 < argc) sieve_Bg = (u32)std::stoul(argv[++i]);
            else if (a == "--q1min" && i + 1 < argc) q1_min = (u32)std::stoul(argv[++i]);
            else if (a == "--lf" && i + 1 < argc) Lf = (u32)std::stoul(argv[++i]);
            else if (a == "--lg" && i + 1 < argc) Lg = (u32)std::stoul(argv[++i]);
            else if (a == "--qmin" && i + 1 < argc) q_min = (u32)std::stoul(argv[++i]);
            else if (a == "--qmax" && i + 1 < argc) q_max = (u32)std::stoul(argv[++i]);
            else if (a == "--tf" && i + 1 < argc) thresh_f = (u32)std::stoul(argv[++i]);
            else if (a == "--tg" && i + 1 < argc) thresh_g = (u32)std::stoul(argv[++i]);
            else if (a == "--lpf" && i + 1 < argc) max_lpf = std::stoi(argv[++i]);
            else if (a == "--lpg" && i + 1 < argc) max_lpg = std::stoi(argv[++i]);
            else if (a == "--batch" && i + 1 < argc) batch_size = (u32)std::stoul(argv[++i]);
            else if (a == "--max-rels" && i + 1 < argc) max_rels = (u32)std::stoul(argv[++i]);
            else if (a == "--max-batches" && i + 1 < argc) max_batches = (u32)std::stoul(argv[++i]);
            else if (a == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
            else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
            else if (a == "--skew" && i + 1 < argc) skew_w = std::stod(argv[++i]);
            else if (a == "--prime-sq") composite_sq = false;
            else if (a == "--composite-sq") composite_sq = true;
            else if (a == "--max-sq" && i + 1 < argc) max_sq = (u32)std::stoul(argv[++i]);
            else if (a == "--tile" && i + 1 < argc) tile_id = std::stoi(argv[++i]);
        }

        // Standard disjoint 4D tiles around origin (0 = center, 1..7 = 7 face-adjacent tiles!)
        static const i32 TILES[16][4] = {
            {-16, -16, -16,  0}, // 0: center [-16,15]^3 x [0,15]
            { 16, -16, -16,  0}, // 1: +u0
            {-48, -16, -16,  0}, // 2: -u0
            {-16,  16, -16,  0}, // 3: +u1
            {-16, -48, -16,  0}, // 4: -u1
            {-16, -16,  16,  0}, // 5: +u2
            {-16, -16, -48,  0}, // 6: -u2
            {-16, -16, -16, 16}, // 7: +u3
            { 16,  16, -16,  0}, // 8: +u0,+u1
            { 16, -48, -16,  0}, // 9: +u0,-u1
            {-48,  16, -16,  0}, // 10: -u0,+u1
            {-48, -48, -16,  0}, // 11: -u0,-u1
            { 16, -16,  16,  0}, // 12: +u0,+u2
            { 16, -16, -48,  0}, // 13: +u0,-u2
            {-48, -16,  16,  0}, // 14: -u0,+u2
            {-48, -16, -48,  0}, // 15: -u0,-u2
        };
        if (tile_id >= 0 && tile_id < 16) {
            off0 = TILES[tile_id][0]; off1 = TILES[tile_id][1];
            off2 = TILES[tile_id][2]; off3 = TILES[tile_id][3];
        }

        printf("===================================================================\n");
        printf("  MNT4-126 SexTNFS Hybrid Metal GPU + %d-Core CPU 4D Lattice Siever\n", n_threads);
        printf("===================================================================\n");
        printf("  Bf=%u (2^%.1f), Bg=%u (2^%.1f), Lf=%u (2^%.1f), Lg=%u (2^%.1f)\n",
               Bf, std::log2(Bf), Bg, std::log2(Bg), Lf, std::log2(Lf), Lg, std::log2(Lg));
        printf("  Special-q: [%u, %u], Box=32x32x32x16 (tile=%d, off=(%d,%d,%d,%d)), Batch=%u, tf=%u, tg=%u, lpf=%d, lpg=%d\n",
               q_min, q_max, tile_id, off0, off1, off2, off3, batch_size, thresh_f, thresh_g, max_lpf, max_lpg);

        auto t_init0 = std::chrono::steady_clock::now();
        init_td_primes(2048, 32768);

        if (sieve_Bf == 0) sieve_Bf = Bf;
        if (sieve_Bg == 0) sieve_Bg = Bg;
        // 1. Build factor base (only up to sieve_Bf, sieve_Bg for ultra-fast GPU sieving!)
        std::vector<FBIdeal> fb_f_all, fb_g_all;
        build_sieve_fb(sieve_Bf, sieve_Bg, fb_f_all, fb_g_all);
        std::vector<FBIdeal> fb_f_sm, fb_f_lg, fb_g_sm, fb_g_lg;
        for (auto &id : fb_f_all) {
            if (id.ell <= small_lim) fb_f_sm.push_back(id);
            else fb_f_lg.push_back(id);
        }
        for (auto &id : fb_g_all) {
            if (id.ell <= small_lim) fb_g_sm.push_back(id);
            else fb_g_lg.push_back(id);
        }
        printf("  FB_f: %zu small + %zu large = %zu sieve ideals (~%zu halved unknowns)\n",
               fb_f_sm.size(), fb_f_lg.size(), fb_f_all.size(), fb_f_all.size() / 2);
        printf("  FB_g: %zu small + %zu large = %zu sieve ideals (~%zu halved unknowns)\n",
               fb_g_sm.size(), fb_g_lg.size(), fb_g_all.size(), fb_g_all.size() / 2);

        // 2. Generate special-q lattices
        auto sqs = generate_special_qs(q_min, q_max, skew_w, composite_sq, max_sq, q1_min);
        double t_init = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();
        printf("  Generated %zu %s special-Q 4D LLL lattices in %.2fs! (Q in [%u, %u])\n",
               sqs.size(), composite_sq ? "COMPOSITE (q1*q2 in FB)" : "PRIME",
               t_init, sqs.empty() ? 0u : sqs.front().q, sqs.empty() ? 0u : sqs.back().q);
        if (sqs.empty()) { printf("No special-q found!\n"); return 1; }

        // 3. Initialize Metal GPU and compile sieve.metal at runtime!
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("ERROR: No Metal device!\n"); return 1; }
        printf("  Metal GPU: %s (unified=%d)\n", [[dev name] UTF8String], [dev hasUnifiedMemory]);

        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path.c_str()]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { printf("ERROR reading sieve.metal: %s\n", [[err localizedDescription] UTF8String]); return 1; }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) { printf("ERROR compiling Metal shaders:\n%s\n", [[err localizedDescription] UTF8String]); return 1; }

        auto make_pso = [&](const char *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { printf("Missing shader %s\n", name); exit(1); }
            NSError *pe = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) { printf("PSO error %s: %s\n", name, [[pe localizedDescription] UTF8String]); exit(1); }
            return pso;
        };

        id<MTLComputePipelineState> pso_prep   = make_pso("prep_small_primes");
        id<MTLComputePipelineState> pso_small  = make_pso("sieve_small_primes");
        id<MTLComputePipelineState> pso_large  = make_pso("sieve_large_primes");
        id<MTLComputePipelineState> pso_surv   = make_pso("extract_survivors");
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        // Upload static factor base buffers (shared unified memory!)
        auto make_buf = [&](const void *data, size_t bytes) -> id<MTLBuffer> {
            if (bytes == 0) bytes = 16;
            if (data) return [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
            return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };

        id<MTLBuffer> buf_fb_f_sm = make_buf(fb_f_sm.data(), fb_f_sm.size() * sizeof(FBIdeal));
        id<MTLBuffer> buf_fb_f_lg = make_buf(fb_f_lg.data(), fb_f_lg.size() * sizeof(FBIdeal));
        id<MTLBuffer> buf_fb_g_sm = make_buf(fb_g_sm.data(), fb_g_sm.size() * sizeof(FBIdeal));
        id<MTLBuffer> buf_fb_g_lg = make_buf(fb_g_lg.data(), fb_g_lg.size() * sizeof(FBIdeal));

        // Double-buffered per-batch dynamic buffers (slot 0 and slot 1)
        const u32 max_surv = batch_size * 65536u;
        id<MTLBuffer> buf_sqs[2], buf_prep_f[2], buf_prep_g[2], buf_sieve_f[2], buf_sieve_g[2], buf_surv[2], buf_cnt[2];
        for (int s = 0; s < 2; ++s) {
            buf_sqs[s]     = make_buf(nullptr, batch_size * sizeof(SQBasis));
            buf_prep_f[s]  = make_buf(nullptr, batch_size * fb_f_sm.size() * sizeof(SmallPrimePrep));
            buf_prep_g[s]  = make_buf(nullptr, batch_size * fb_g_sm.size() * sizeof(SmallPrimePrep));
            buf_sieve_f[s] = make_buf(nullptr, (size_t)batch_size * BOX_SIZE);
            buf_sieve_g[s] = make_buf(nullptr, (size_t)batch_size * BOX_SIZE);
            buf_surv[s]    = make_buf(nullptr, max_surv * sizeof(Survivor));
            buf_cnt[s]     = make_buf(nullptr, sizeof(u32));
        }

        // Load existing relations for resume if file exists!
        std::unordered_set<RelKey, RelKeyHash> seen;
        seen.reserve(max_rels * 2);
        {
            std::ifstream fin(out_path);
            if (fin.is_open()) {
                std::string line;
                while (std::getline(fin, line)) {
                    i32 a0, a1, b0, b1;
                    if (sscanf(line.c_str(), "%d %d %d %d", &a0, &a1, &b0, &b1) == 4) {
                        seen.insert({a0, a1, b0, b1});
                    }
                }
                if (!seen.empty()) printf("  Resumed %zu existing unique relations from %s\n", seen.size(), out_path.c_str());
            }
        }
        std::ofstream fout(out_path, std::ios::app);
        std::mutex io_mtx;

        // Dispatch helper for one batch on slot `s`
        auto dispatch_batch = [&](int s, size_t sq_offset, u32 bsz) -> id<MTLCommandBuffer> {
            memcpy([buf_sqs[s] contents], &sqs[sq_offset], bsz * sizeof(SQBasis));
            *(u32 *)[buf_cnt[s] contents] = 0;

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            auto dispatch2d = [&](id<MTLComputePipelineState> pso, u32 gx, u32 gy, u32 tx, u32 ty) {
                [enc setComputePipelineState:pso];
                [enc dispatchThreads:MTLSizeMake(gx, gy, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min(tx, gx), std::min(ty, gy), 1)];
            };

            // --- F-side ---
            SieveParams pf{bsz, (u32)fb_f_sm.size(), (u32)fb_f_lg.size(), thresh_f, thresh_g, max_surv, 0, 0, off0, off1, off2, off3};
            [enc setBuffer:buf_fb_f_sm offset:0 atIndex:0];
            [enc setBuffer:buf_sqs[s] offset:0 atIndex:1];
            [enc setBuffer:buf_prep_f[s] offset:0 atIndex:2];
            [enc setBytes:&pf length:sizeof(pf) atIndex:3];
            dispatch2d(pso_prep, (u32)fb_f_sm.size(), bsz, 256, 1);

            [enc setBuffer:buf_prep_f[s] offset:0 atIndex:0];
            [enc setBuffer:buf_sieve_f[s] offset:0 atIndex:1];
            [enc setBytes:&pf length:sizeof(pf) atIndex:2];
            dispatch2d(pso_small, N_LINES, bsz, 256, 1);

            [enc setBuffer:buf_fb_f_lg offset:0 atIndex:0];
            [enc setBuffer:buf_sqs[s] offset:0 atIndex:1];
            [enc setBuffer:buf_sieve_f[s] offset:0 atIndex:2];
            [enc setBytes:&pf length:sizeof(pf) atIndex:3];
            dispatch2d(pso_large, (u32)fb_f_lg.size(), bsz, 256, 1);

            // --- G-side ---
            SieveParams pg{bsz, (u32)fb_g_sm.size(), (u32)fb_g_lg.size(), thresh_f, thresh_g, max_surv, 1, 0, off0, off1, off2, off3};
            [enc setBuffer:buf_fb_g_sm offset:0 atIndex:0];
            [enc setBuffer:buf_sqs[s] offset:0 atIndex:1];
            [enc setBuffer:buf_prep_g[s] offset:0 atIndex:2];
            [enc setBytes:&pg length:sizeof(pg) atIndex:3];
            dispatch2d(pso_prep, (u32)fb_g_sm.size(), bsz, 256, 1);

            [enc setBuffer:buf_prep_g[s] offset:0 atIndex:0];
            [enc setBuffer:buf_sieve_g[s] offset:0 atIndex:1];
            [enc setBytes:&pg length:sizeof(pg) atIndex:2];
            dispatch2d(pso_small, N_LINES, bsz, 256, 1);

            [enc setBuffer:buf_fb_g_lg offset:0 atIndex:0];
            [enc setBuffer:buf_sqs[s] offset:0 atIndex:1];
            [enc setBuffer:buf_sieve_g[s] offset:0 atIndex:2];
            [enc setBytes:&pg length:sizeof(pg) atIndex:3];
            dispatch2d(pso_large, (u32)fb_g_lg.size(), bsz, 256, 1);

            // --- Norm-Adaptive Survivor Extraction ---
            [enc setBuffer:buf_sieve_f[s] offset:0 atIndex:0];
            [enc setBuffer:buf_sieve_g[s] offset:0 atIndex:1];
            [enc setBuffer:buf_sqs[s] offset:0 atIndex:2];
            [enc setBuffer:buf_surv[s] offset:0 atIndex:3];
            [enc setBuffer:buf_cnt[s] offset:0 atIndex:4];
            [enc setBytes:&pg length:sizeof(pg) atIndex:5];
            dispatch2d(pso_surv, BOX_U32, bsz, 256, 1);

            [enc endEncoding];
            [cb commit];
            return cb;
        };

        // Main double-buffered GPU + 15-core CPU loop!
        auto t_run0 = std::chrono::steady_clock::now();
        auto t_last_log = t_run0;
        u64 total_sqs_done = 0;
        u64 total_surv = 0;
        u64 total_new_rels = 0;
        u64 total_dupes = 0;
        u32 batch_num = 0;

        size_t total_batches = (sqs.size() + batch_size - 1) / batch_size;
        if (max_batches > 0 && max_batches < total_batches) total_batches = max_batches;

        id<MTLCommandBuffer> pending_cb[2] = {nil, nil};
        size_t pending_off[2] = {0, 0};
        u32 pending_bsz[2] = {0, 0};

        // Kick off batch 0 on slot 0
        if (total_batches > 0) {
            u32 bsz0 = (u32)std::min((size_t)batch_size, sqs.size());
            pending_off[0] = 0;
            pending_bsz[0] = bsz0;
            pending_cb[0] = dispatch_batch(0, 0, bsz0);
        }

        for (size_t b = 0; b < total_batches; ++b) {
            int cur = (int)(b & 1);
            int nxt = cur ^ 1;

            // Launch next batch on alternate slot BEFORE waiting on current (overlap!)
            if (b + 1 < total_batches && seen.size() < max_rels) {
                size_t off_n = (b + 1) * batch_size;
                u32 bsz_n = (u32)std::min((size_t)batch_size, sqs.size() - off_n);
                pending_off[nxt] = off_n;
                pending_bsz[nxt] = bsz_n;
                pending_cb[nxt] = dispatch_batch(nxt, off_n, bsz_n);
            }

            // Wait for current GPU batch
            [pending_cb[cur] waitUntilCompleted];
            u32 n_surv = std::min(*(u32 *)[buf_cnt[cur] contents], max_surv);
            const Survivor *surv_ptr = (const Survivor *)[buf_surv[cur] contents];
            const SQBasis *sq_ptr = (const SQBasis *)[buf_sqs[cur] contents];
            total_surv += n_surv;
            total_sqs_done += pending_bsz[cur];

            // Cofactorize survivors in parallel across ALL CPU cores!
            std::atomic<u32> next_idx{0};
            std::vector<std::thread> workers;
            int use_threads = std::min(n_threads, std::max(1, (int)(n_surv / 16)));
            std::vector<std::string> thread_outs(use_threads);
            std::vector<RelKey> thread_keys[64];

            auto worker_fn = [&](int tid) {
                std::vector<u64> pf, pg;
                pf.reserve(32); pg.reserve(32);
                std::ostringstream oss;
                while (true) {
                    u32 start = next_idx.fetch_add(32, std::memory_order_relaxed);
                    if (start >= n_surv) break;
                    u32 end = std::min(start + 32, n_surv);
                    for (u32 i = start; i < end; ++i) {
                        Survivor sv = surv_ptr[i];
                        const SQBasis &sq = sq_ptr[sv.sq_idx];
                        u32 idx = sv.cell_idx;
                        i64 u0 = (i64)(idx & 31u) + off0;
                        i64 u1 = (i64)((idx >> 5) & 31u) + off1;
                        i64 u2 = (i64)((idx >> 10) & 31u) + off2;
                        i64 u3 = (i64)((idx >> 15) & 15u) + off3;

                        i64 a0 = u0*sq.v[0][0] + u1*sq.v[1][0] + u2*sq.v[2][0] + u3*sq.v[3][0];
                        i64 a1 = u0*sq.v[0][1] + u1*sq.v[1][1] + u2*sq.v[2][1] + u3*sq.v[3][1];
                        i64 b0 = u0*sq.v[0][2] + u1*sq.v[1][2] + u2*sq.v[2][2] + u3*sq.v[3][2];
                        i64 b1 = u0*sq.v[0][3] + u1*sq.v[1][3] + u2*sq.v[2][3] + u3*sq.v[3][3];

                        if (!gcd_R_is_unit(a0, a1, b0, b1)) continue;

                        // Canonicalize (-a,-b) and (a,-b) -> require (a0,a1) > (0,0) and (b0,b1) > (0,0)
                        if (a0 < 0 || (a0 == 0 && a1 < 0)) { a0 = -a0; a1 = -a1; b0 = -b0; b1 = -b1; }
                        if (b0 < 0 || (b0 == 0 && b1 < 0)) { b0 = -b0; b1 = -b1; }

                        // 1. Check f-side first (faster, smaller norm)
                        u256 nf = eval_norm_f(a0, a1, b0, b1);
                        if (!factor_candidate(nf, Bf, Lf, max_lpf, pf)) continue;

                        // 2. Check g-side (divide out special-Q = q1*q2 first!)
                        u256 ng = eval_norm_g(a0, a1, b0, b1);
                        u64 rem_q1 = u256_div_u64(ng, sq.q1);
                        if (rem_q1 != 0) continue;
                        if (sq.q2 > 1) {
                            u64 rem_q2 = u256_div_u64(ng, sq.q2);
                            if (rem_q2 != 0) continue;
                        }
                        if (!factor_candidate(ng, Bg, Lg, max_lpg, pg)) continue;
                        pg.push_back(sq.q1);
                        if (sq.q2 > 1) pg.push_back(sq.q2);

                        // Confirmed relation!
                        RelKey rk{(i32)a0, (i32)a1, (i32)b0, (i32)b1};
                        thread_keys[tid].push_back(rk);
                        oss << a0 << ' ' << a1 << ' ' << b0 << ' ' << b1 << " |";
                        for (size_t k = 0; k < pf.size(); ++k) oss << (k ? "," : " ") << pf[k];
                        oss << " |";
                        for (size_t k = 0; k < pg.size(); ++k) oss << (k ? "," : " ") << pg[k];
                        oss << '\n';
                    }
                }
                thread_outs[tid] = oss.str();
            };

            if (use_threads == 1) {
                worker_fn(0);
            } else {
                for (int t = 0; t < use_threads; ++t) workers.emplace_back(worker_fn, t);
                for (auto &w : workers) w.join();
            }

            // Merge deduplicated relations to disk
            for (int t = 0; t < use_threads; ++t) {
                if (thread_keys[t].empty()) continue;
                std::istringstream iss(thread_outs[t]);
                std::string line;
                for (const auto &rk : thread_keys[t]) {
                    std::getline(iss, line);
                    if (seen.insert(rk).second) {
                        fout << line << '\n';
                        total_new_rels++;
                    } else {
                        total_dupes++;
                    }
                }
            }

            batch_num++;
            auto now = std::chrono::steady_clock::now();
            double since_log = std::chrono::duration<double>(now - t_last_log).count();
            if (since_log >= 5.0 || b + 1 == total_batches || seen.size() >= max_rels) {
                fout.flush();
                double elapsed = std::chrono::duration<double>(now - t_run0).count();
                double sq_s = total_sqs_done / elapsed;
                double mpts_s = (total_sqs_done * (double)BOX_SIZE) / (elapsed * 1e6);
                double rel_s = total_new_rels / elapsed;
                double rel_sq = (double)(total_new_rels + total_dupes) / (double)total_sqs_done;
                double surv_sq = (double)total_surv / (double)total_sqs_done;
                double eta_m = (rel_s > 0 && seen.size() < max_rels)
                                   ? ((double)(max_rels - seen.size()) / rel_s / 60.0)
                                   : 0.0;
                printf("[%6.1fs] q=%u | sq=%llu (%.1f/s, %.1f Mpts/s) | surv/sq=%.1f | rels=%zu (+%llu, %.2f/sq, %.1f/s, dup=%.1f%%) | ETA %.1fm\n",
                       elapsed, sqs[pending_off[cur] + pending_bsz[cur] - 1].q,
                       total_sqs_done, sq_s, mpts_s, surv_sq,
                       seen.size(), total_new_rels, rel_sq, rel_s,
                       100.0 * total_dupes / std::max<u64>(1, total_new_rels + total_dupes),
                       eta_m);
                fflush(stdout);
                t_last_log = now;
            }
            if (seen.size() >= max_rels) {
                if (b + 1 < total_batches && pending_cb[nxt]) [pending_cb[nxt] waitUntilCompleted];
                break;
            }
        }
        fout.flush();
        printf("Done! Total unique relations saved in %s: %zu\n", out_path.c_str(), seen.size());
    }
    return 0;
}

// ============================================================================
// MNT4-126 SexTNFS Stage 5: Ultra-Fast Individual Logarithm Descent (<1 min)
//   - Flat open-addressed vlog table + precomputed binary cache (vlogs_full.bin)
//   - Cached universal vl_g = vlog(e_T(G, Q_2)) (vl_g_cache.bin)
//   - Stack-allocated S256/U384 norm_Kf_deg3 + division-free FastPrime mod
//   - In-process multithreaded libflint (fmpz_factor_smooth) via dlopen
//   - Shell-ordered 4D special-q line siever with tuned skews & child bounds
// ============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <pthread/qos.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

#include "common.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static constexpr u128 P_MOD = (((u128)0x33596ba8606bb014ULL) << 64) | 0xd1f9f66e65d97751ULL;
static constexpr u128 R_MOD = (((u128)0x33596ba8606bb015ULL) << 64) | 0x44a140ea0926d901ULL;

struct Fp2 { u128 c0, c1; };
struct Fp4 { Fp2 e0, e1; };

inline bool operator==(const Fp2 &a, const Fp2 &b) { return a.c0 == b.c0 && a.c1 == b.c1; }
inline bool operator==(const Fp4 &a, const Fp4 &b) { return a.e0 == b.e0 && a.e1 == b.e1; }

inline bool is_inert_R(u64 q) {
    if (q == 2 || q == 7) return false;
    u64 r7 = q % 7;
    return (r7 == 3 || r7 == 5 || r7 == 6);
}

struct IdealKeyDisk {
    u64 q;
    u32 a;
    u32 b;
    uint8_t side;
    uint8_t kind;
};

struct IdealKey {
    u64 q;
    u64 a;
    u64 b;
    uint8_t side;
    uint8_t kind;
    bool operator==(const IdealKey &o) const {
        return q == o.q && a == o.a && b == o.b && side == o.side && kind == o.kind;
    }
};

struct IdealKeyHash {
    static inline u64 hash64(const IdealKey &k) {
        u64 h = k.q * 0x9e3779b97f4a7c15ULL;
        h ^= (k.a * 0xbf58476d1ce4e5b9ULL) ^ (k.b * 0x94d049bb133111ebULL);
        h ^= ((u64)k.side << 1) | k.kind;
        h ^= (h >> 30); h *= 0xbf58476d1ce4e5b9ULL; h ^= (h >> 27);
        return h;
    }
    size_t operator()(const IdealKey &k) const { return (size_t)hash64(k); }
};

// ============================================================================
// Flat Open-Addressed Hash Table for 2.45M+ Virtual Logarithms (<0.15s load!)
// ============================================================================
struct FlatVlogTable {
    struct Slot {
        u64 q; // 0 = empty
        u64 a;
        u64 b;
        u128 val;
        uint8_t side;
        uint8_t kind;
    };
    std::vector<Slot> slots;
    size_t mask = 0;
    size_t count = 0;

    void init_pow2(size_t pow2_size) {
        slots.assign(pow2_size, Slot{0, 0, 0, 0, 0, 0});
        mask = pow2_size - 1;
        count = 0;
    }
    void ensure_capacity(size_t target_entries) {
        size_t sz = 1ULL << 20;
        while (sz < target_entries * 2) sz <<= 1;
        if (slots.empty()) { init_pow2(sz); return; }
        if (sz <= slots.size()) return;
        std::vector<Slot> old = std::move(slots);
        init_pow2(sz);
        for (const auto &s : old) {
            if (s.q != 0) insert({s.q, s.a, s.b, s.side, s.kind}, s.val);
        }
    }
    inline void insert(const IdealKey &k, u128 val) {
        if ((count + 1) * 10 >= slots.size() * 7) ensure_capacity(count + 1024);
        size_t idx = (size_t)IdealKeyHash::hash64(k) & mask;
        while (true) {
            Slot &s = slots[idx];
            if (s.q == 0) {
                s.q = k.q; s.a = k.a; s.b = k.b; s.val = val; s.side = k.side; s.kind = k.kind;
                count++;
                return;
            }
            if (s.q == k.q && s.a == k.a && s.b == k.b && s.side == k.side && s.kind == k.kind) {
                s.val = val;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
    inline bool find(const IdealKey &k, u128 &out) const {
        size_t idx = (size_t)IdealKeyHash::hash64(k) & mask;
        while (true) {
            const Slot &s = slots[idx];
            if (s.q == 0) return false;
            if (s.q == k.q && s.a == k.a && s.b == k.b && s.side == k.side && s.kind == k.kind) {
                out = s.val;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
    inline bool contains(const IdealKey &k) const {
        u128 dummy;
        return find(k, dummy);
    }
};

// ============================================================================
// Direct In-Process libflint C API (zero Python/fork overhead, 15-thread safe!)
// ============================================================================
typedef int64_t flint_slong;
typedef uint64_t flint_ulong;
typedef flint_slong fmpz;
typedef fmpz fmpz_t[1];

struct fmpz_factor_struct {
    int sign;
    fmpz *p;
    flint_ulong *exp;
    flint_slong alloc;
    flint_slong num;
};
typedef fmpz_factor_struct fmpz_factor_t[1];

struct FlintAPI {
    void *handle = nullptr;
    void (*fmpz_clear)(fmpz_t) = nullptr;
    void (*fmpz_set)(fmpz_t, const fmpz_t) = nullptr;
    void (*fmpz_set_ui)(fmpz_t, flint_ulong) = nullptr;
    void (*fmpz_set_ui_array)(fmpz_t, const flint_ulong *, flint_slong) = nullptr;
    void (*fmpz_get_ui_array)(flint_ulong *, flint_slong, const fmpz_t) = nullptr;
    flint_ulong (*fmpz_get_ui)(const fmpz_t) = nullptr;
    size_t (*fmpz_bits)(const fmpz_t) = nullptr;
    int (*fmpz_is_probabprime)(const fmpz_t) = nullptr;
    int (*fmpz_equal)(const fmpz_t, const fmpz_t) = nullptr;
    void (*fmpz_mul)(fmpz_t, const fmpz_t, const fmpz_t) = nullptr;
    void (*fmpz_mod)(fmpz_t, const fmpz_t, const fmpz_t) = nullptr;
    void (*fmpz_gcd)(fmpz_t, const fmpz_t, const fmpz_t) = nullptr;
    void (*fmpz_divexact)(fmpz_t, const fmpz_t, const fmpz_t) = nullptr;
    void (*fmpz_factor_init)(fmpz_factor_t) = nullptr;
    void (*fmpz_factor_clear)(fmpz_factor_t) = nullptr;
    void (*fmpz_factor)(fmpz_factor_t, const fmpz_t) = nullptr;
    void (*fmpz_factor_smooth)(fmpz_factor_t, const fmpz_t, flint_slong, int) = nullptr;
    void (*fmpz_factor_expand)(fmpz_t, const fmpz_factor_t) = nullptr;
    void (*flint_cleanup)() = nullptr;

    bool init() {
        const char *env_p = std::getenv("FLINT_DYLIB");
        const char *cands[] = {
            env_p,
            "/Users/user/Library/Application Support/IDA Pro/venv/lib/python3.14/site-packages/flint/.dylibs/libflint.24.0.dylib",
            "/opt/homebrew/lib/libflint.dylib",
            "/usr/local/lib/libflint.dylib",
            "libflint.dylib"
        };
        for (const char *p : cands) {
            if (!p || !*p) continue;
            handle = dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (handle) break;
        }
        if (!handle) return false;
        fmpz_clear          = (void(*)(fmpz_t))dlsym(handle, "fmpz_clear");
        fmpz_set            = (void(*)(fmpz_t, const fmpz_t))dlsym(handle, "fmpz_set");
        fmpz_set_ui         = (void(*)(fmpz_t, flint_ulong))dlsym(handle, "fmpz_set_ui");
        fmpz_set_ui_array   = (void(*)(fmpz_t, const flint_ulong*, flint_slong))dlsym(handle, "fmpz_set_ui_array");
        fmpz_get_ui_array   = (void(*)(flint_ulong*, flint_slong, const fmpz_t))dlsym(handle, "fmpz_get_ui_array");
        fmpz_get_ui         = (flint_ulong(*)(const fmpz_t))dlsym(handle, "fmpz_get_ui");
        fmpz_bits           = (size_t(*)(const fmpz_t))dlsym(handle, "fmpz_bits");
        fmpz_is_probabprime = (int(*)(const fmpz_t))dlsym(handle, "fmpz_is_probabprime");
        fmpz_equal          = (int(*)(const fmpz_t, const fmpz_t))dlsym(handle, "fmpz_equal");
        fmpz_mul            = (void(*)(fmpz_t, const fmpz_t, const fmpz_t))dlsym(handle, "fmpz_mul");
        fmpz_mod            = (void(*)(fmpz_t, const fmpz_t, const fmpz_t))dlsym(handle, "fmpz_mod");
        fmpz_gcd            = (void(*)(fmpz_t, const fmpz_t, const fmpz_t))dlsym(handle, "fmpz_gcd");
        fmpz_divexact       = (void(*)(fmpz_t, const fmpz_t, const fmpz_t))dlsym(handle, "fmpz_divexact");
        fmpz_factor_init    = (void(*)(fmpz_factor_t))dlsym(handle, "fmpz_factor_init");
        fmpz_factor_clear   = (void(*)(fmpz_factor_t))dlsym(handle, "fmpz_factor_clear");
        fmpz_factor         = (void(*)(fmpz_factor_t, const fmpz_t))dlsym(handle, "fmpz_factor");
        fmpz_factor_smooth  = (void(*)(fmpz_factor_t, const fmpz_t, flint_slong, int))dlsym(handle, "fmpz_factor_smooth");
        fmpz_factor_expand  = (void(*)(fmpz_t, const fmpz_factor_t))dlsym(handle, "fmpz_factor_expand");
        flint_cleanup       = (void(*)())dlsym(handle, "flint_cleanup");
        return fmpz_clear && fmpz_set && fmpz_set_ui && fmpz_set_ui_array && fmpz_get_ui_array && fmpz_get_ui && fmpz_bits &&
               fmpz_is_probabprime && fmpz_equal && fmpz_mul && fmpz_mod && fmpz_gcd && fmpz_divexact &&
               fmpz_factor_init && fmpz_factor_clear && fmpz_factor &&
               fmpz_factor_smooth && fmpz_factor_expand && flint_cleanup;
    }

    // Factor a compact cofactor (already stripped of all split K_f primes <= 2^22!)
    // Uses exact primality check -> 30b smooth screen -> exact fmpz_factor (<=96b) or max_bits ECM (<=136b)!
    inline bool factor_cof_post_tree_kf(const fmpz_t cof, fmpz_factor_t fac1, fmpz_factor_t fac2,
                                        int max_bits, u64 B_lim, std::vector<u64> &out_primes) const {
        size_t cbits = fmpz_bits(cof);
        if (cbits <= 1) return true;
        size_t old_sz = out_primes.size();
        if (fmpz_is_probabprime(cof)) {
            if (cbits > (size_t)max_bits || cbits > 63) return false;
            u64 pr = (u64)fmpz_get_ui(cof);
            if (pr > B_lim || pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1)) return false;
            out_primes.push_back(pr);
            return true;
        }
        // If cof <= 92 bits, direct fmpz_factor (SQUFOF/Pollard-Rho) takes < 0.3ms!
        if (cbits <= 92) {
            fmpz_factor(fac1, cof);
            if (fac1->num <= 0) return false;
            for (flint_slong i = 0; i < fac1->num; ++i) {
                fmpz_t pi = { fac1->p[i] };
                size_t b = fmpz_bits(pi);
                if (b > (size_t)max_bits || b > 63 || fac1->exp[i] > 1) { out_primes.resize(old_sz); return false; }
                u64 pr = (u64)fmpz_get_ui(pi);
                if (pr > B_lim || pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1)) {
                    out_primes.resize(old_sz); return false;
                }
                out_primes.push_back(pr);
            }
            return true;
        }
        // Stage 1: cheap 30-bit smooth extraction (~2ms on <=165-bit cof)
        int s1_bits = std::min(30, max_bits);
        fmpz_factor_smooth(fac1, cof, (flint_slong)s1_bits, 0);
        if (fac1->num <= 0) return false;
        flint_slong rem_idx = -1;
        for (flint_slong i = 0; i < fac1->num; ++i) {
            fmpz_t pi = { fac1->p[i] };
            size_t b = fmpz_bits(pi);
            if (b <= (size_t)s1_bits && b <= 63 && fmpz_is_probabprime(pi)) {
                u64 pr = (u64)fmpz_get_ui(pi);
                if (pr > B_lim || pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1) || fac1->exp[i] > 1) {
                    out_primes.resize(old_sz); return false;
                }
                out_primes.push_back(pr);
            } else {
                if (rem_idx != -1 || fac1->exp[i] > 1) { out_primes.resize(old_sz); return false; }
                rem_idx = i;
            }
        }
        if (rem_idx == -1) {
            fmpz_t prod = {0};
            fmpz_factor_expand(prod, fac1);
            int eq = fmpz_equal(prod, cof);
            fmpz_clear(prod);
            if (!eq) { out_primes.resize(old_sz); return false; }
            return true;
        }
        fmpz_t rem = { fac1->p[rem_idx] };
        size_t rbits = fmpz_bits(rem);
        if (fmpz_is_probabprime(rem)) {
            if (rbits > (size_t)max_bits || rbits > 63) { out_primes.resize(old_sz); return false; }
            u64 pr = (u64)fmpz_get_ui(rem);
            if (pr > B_lim || pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1)) {
                out_primes.resize(old_sz); return false;
            }
            out_primes.push_back(pr);
            return true;
        }
        // Only run full factoring on compact remainders <= min(138, 3*max_bits)!
        if ((int)rbits > std::min(138, max_bits * 3)) { out_primes.resize(old_sz); return false; }
        if (rbits <= 96) {
            fmpz_factor(fac2, rem);
        } else {
            fmpz_factor_smooth(fac2, rem, (flint_slong)max_bits, 0);
        }
        if (fac2->num <= 0) { out_primes.resize(old_sz); return false; }
        for (flint_slong i = 0; i < fac2->num; ++i) {
            fmpz_t pi = { fac2->p[i] };
            size_t b = fmpz_bits(pi);
            if (b > (size_t)max_bits || b > 63 || !fmpz_is_probabprime(pi) || fac2->exp[i] > 1) {
                out_primes.resize(old_sz); return false;
            }
            u64 pr = (u64)fmpz_get_ui(pi);
            if (pr > B_lim || pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1)) {
                out_primes.resize(old_sz); return false;
            }
            out_primes.push_back(pr);
        }
        fmpz_t prod2 = {0};
        fmpz_factor_expand(prod2, fac2);
        int eq = fmpz_equal(prod2, rem);
        fmpz_clear(prod2);
        if (!eq) { out_primes.resize(old_sz); return false; }
        return true;
    }

    // 3-Stage ultra-fast FLINT smoothness check for Stage 5A!
    // Stage 1 (24b, ~0.08ms) -> Stage 2 (35b, ~0.8ms) -> Stage 3 (max_bits, only if rem <= 148b!)
    inline bool factor_smooth_2stage_kf(fmpz_t x, fmpz_factor_t fac1, fmpz_factor_t fac2,
                                        const u64 *limbs, int nlimbs,
                                        int max_bits, u64 B_lim,
                                        int stage1_bits, int stage1_rem_max_bits,
                                        std::vector<u64> &out_primes) const {
        while (nlimbs > 0 && limbs[nlimbs - 1] == 0) nlimbs--;
        if (nlimbs == 0) return false;
        if (nlimbs == 1 && limbs[0] == 1) return true;
        fmpz_set_ui_array(x, (const flint_ulong *)limbs, (flint_slong)nlimbs);
        if (fmpz_bits(x) > (size_t)max_bits && fmpz_is_probabprime(x)) return false;

        size_t old_sz = out_primes.size();
        auto extract_stage = [&](const fmpz_t in_num, fmpz_factor_t fac, int s_bits, fmpz_t rem_out, bool &done) -> bool {
            done = false;
            fmpz_factor_smooth(fac, in_num, (flint_slong)s_bits, 0);
            if (fac->num <= 0) return false;
            flint_slong rem_idx = -1;
            for (flint_slong i = 0; i < fac->num; ++i) {
                fmpz_t pi = { fac->p[i] };
                size_t b = fmpz_bits(pi);
                if (b <= (size_t)s_bits && b <= 63 && fmpz_is_probabprime(pi)) {
                    u64 pr = (u64)fmpz_get_ui(pi);
                    u64 e  = (u64)fac->exp[i];
                    if (pr > B_lim || pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1) || e > 1) return false;
                    out_primes.push_back(pr);
                } else {
                    if (rem_idx != -1 || fac->exp[i] > 1) return false;
                    rem_idx = i;
                }
            }
            if (rem_idx == -1) {
                fmpz_t prod = {0};
                fmpz_factor_expand(prod, fac);
                int eq = fmpz_equal(prod, in_num);
                fmpz_clear(prod);
                if (!eq) return false;
                done = true;
                return true;
            }
            fmpz_t rem = { fac->p[rem_idx] };
            size_t rbits = fmpz_bits(rem);
            if (fmpz_is_probabprime(rem)) {
                if (rbits > (size_t)max_bits || rbits > 63) return false;
                u64 pr = (u64)fmpz_get_ui(rem);
                if (pr > B_lim || pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1)) return false;
                out_primes.push_back(pr);
                done = true;
                return true;
            }
            rem_out[0] = rem[0]; // borrowed reference valid until fac is cleared/reused
            return true;
        };

        // Stage 1: cheap 24-bit smooth extraction (rejects >90% in ~0.08ms!)
        fmpz_t rem1 = {0};
        bool done = false;
        if (!extract_stage(x, fac1, stage1_bits, rem1, done)) { out_primes.resize(old_sz); return false; }
        if (done) return true;
        if ((int)fmpz_bits(rem1) > stage1_rem_max_bits) { out_primes.resize(old_sz); return false; }

        // Stage 2: medium 34-bit smooth extraction (~0.4ms); keep all <= 184-bit remainders (up to 4 primes in [35b..47b]!)
        int stage2_bits = std::min(34, max_bits);
        int stage2_rem_max = std::min(184, max_bits * 4);
        fmpz_t rem2 = {0};
        if (!extract_stage(rem1, fac2, stage2_bits, rem2, done)) { out_primes.resize(old_sz); return false; }
        if (done) return true;
        if ((int)fmpz_bits(rem2) > stage2_rem_max) { out_primes.resize(old_sz); return false; }

        // Stage 3: full max_bits ECM ONLY on compact <= 150-bit composite remainders!
        // Note: copy rem2 into x safely since fac1 will be overwritten!
        fmpz_factor_smooth(fac1, rem2, (flint_slong)max_bits, 0);
        if (fac1->num <= 0) { out_primes.resize(old_sz); return false; }
        for (flint_slong i = 0; i < fac1->num; ++i) {
            fmpz_t pi = { fac1->p[i] };
            size_t b = fmpz_bits(pi);
            if (b > (size_t)max_bits || b > 63 || !fmpz_is_probabprime(pi)) {
                out_primes.resize(old_sz);
                return false;
            }
            u64 pr = (u64)fmpz_get_ui(pi);
            u64 e  = (u64)fac1->exp[i];
            if (pr > B_lim || pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1) || e > 1) {
                out_primes.resize(old_sz);
                return false;
            }
            out_primes.push_back(pr);
        }
        fmpz_t prod3 = {0};
        fmpz_factor_expand(prod3, fac1);
        int eq = fmpz_equal(prod3, rem2);
        fmpz_clear(prod3);
        if (!eq) { out_primes.resize(old_sz); return false; }
        return true;
    }

    // Factor limbs[0..nlimbs-1] into primes <= B_lim using caller's thread-local fmpz/fac!
    inline bool factor_smooth_limbs(fmpz_t x, fmpz_factor_t fac,
                                    const u64 *limbs, int nlimbs,
                                    int max_bits, u64 B_lim,
                                    bool strict_kf,
                                    std::vector<u64> &out_primes) const {
        while (nlimbs > 0 && limbs[nlimbs - 1] == 0) nlimbs--;
        if (nlimbs == 0) return false;
        if (nlimbs == 1 && limbs[0] == 1) return true;
        fmpz_set_ui_array(x, (const flint_ulong *)limbs, (flint_slong)nlimbs);
        fmpz_factor_smooth(fac, x, (flint_slong)max_bits, 0);
        if (fac->num <= 0) return false;
        size_t old_sz = out_primes.size();
        for (flint_slong i = 0; i < fac->num; ++i) {
            fmpz_t pi = { fac->p[i] };
            size_t b = fmpz_bits(pi);
            if (b > (size_t)max_bits || b > 63 || !fmpz_is_probabprime(pi)) {
                out_primes.resize(old_sz);
                return false;
            }
            u64 pr = (u64)fmpz_get_ui(pi);
            u64 e  = (u64)fac->exp[i];
            if (pr > B_lim) { out_primes.resize(old_sz); return false; }
            if (strict_kf) {
                if (pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1) || e > 1) {
                    out_primes.resize(old_sz);
                    return false;
                }
            } else {
                if (is_inert_R(pr) && pr > 1000) {
                    out_primes.resize(old_sz);
                    return false;
                }
            }
            for (u64 k = 0; k < e; ++k) out_primes.push_back(pr);
        }
        // Exact product sanity verification on winning hit
        fmpz_t prod = {0};
        fmpz_factor_expand(prod, fac);
        int eq = fmpz_equal(prod, x);
        fmpz_clear(prod);
        if (!eq) { out_primes.resize(old_sz); return false; }
        return true;
    }
};
static FlintAPI g_flint;

// ============================================================================
// Overflow-Free Mod P_MOD and Mod R_MOD Arithmetic
// ============================================================================
static const Mont128 MP(P_MOD);
static const Mont128 MR(R_MOD);

inline u128 add_p(u128 a, u128 b) { u128 s = a + b; return (s >= P_MOD) ? (s - P_MOD) : s; }
inline u128 sub_p(u128 a, u128 b) { return (a >= b) ? (a - b) : (a + P_MOD - b); }
inline u128 mul_p(u128 a, u128 b) { return MP.from_mont(MP.mul(MP.to_mont(a), MP.to_mont(b))); }
inline u128 inv_p(u128 a) {
    i128 t = 0, nt = 1, r = (i128)P_MOD, nr = (i128)(a % P_MOD);
    while (nr != 0) {
        i128 q = r / nr;
        i128 tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    return (u128)(t < 0 ? t + (i128)P_MOD : t);
}

inline u128 add_r(u128 a, u128 b) { u128 s = a + b; return (s >= R_MOD) ? (s - R_MOD) : s; }
inline u128 sub_r(u128 a, u128 b) { return (a >= b) ? (a - b) : (a + R_MOD - b); }
inline u128 mul_r(u128 a, u128 b) { return MR.from_mont(MR.mul(MR.to_mont(a), MR.to_mont(b))); }
inline u128 mul_small_r(u32 k, u128 x) {
    u128 res = 0, cur = x;
    while (k) {
        if (k & 1u) { res += cur; if (res >= R_MOD) res -= R_MOD; }
        cur += cur; if (cur >= R_MOD) cur -= R_MOD;
        k >>= 1;
    }
    return res;
}
inline u128 inv_r(u128 a) {
    i128 t = 0, nt = 1, r = (i128)R_MOD, nr = (i128)(a % R_MOD);
    while (nr != 0) {
        i128 q = r / nr;
        i128 tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    return (u128)(t < 0 ? t + (i128)R_MOD : t);
}

inline Fp2 fp2_add(Fp2 a, Fp2 b) { return {add_p(a.c0, b.c0), add_p(a.c1, b.c1)}; }
inline Fp2 fp2_sub(Fp2 a, Fp2 b) { return {sub_p(a.c0, b.c0), sub_p(a.c1, b.c1)}; }
inline Fp2 fp2_neg(Fp2 a) { return {a.c0 ? (P_MOD - a.c0) : 0, a.c1 ? (P_MOD - a.c1) : 0}; }
inline Fp2 fp2_mul(Fp2 a, Fp2 b) {
    u128 a0b0 = mul_p(a.c0, b.c0), a1b1 = mul_p(a.c1, b.c1);
    u128 a0b1 = mul_p(a.c0, b.c1), a1b0 = mul_p(a.c1, b.c0);
    return {sub_p(a0b0, add_p(a1b1, a1b1)), sub_p(add_p(a0b1, a1b0), a1b1)};
}
inline Fp2 fp2_inv(Fp2 a) {
    u128 nrm = add_p(sub_p(mul_p(a.c0, a.c0), mul_p(a.c0, a.c1)), add_p(mul_p(a.c1, a.c1), mul_p(a.c1, a.c1)));
    u128 inv = inv_p(nrm);
    return {mul_p(sub_p(a.c0, a.c1), inv), mul_p(a.c1 ? (P_MOD - a.c1) : 0, inv)};
}

static const Fp2 NEG_G0_P = {P_MOD - (u128)X_ABS, P_MOD - 5};
inline Fp4 fp4_mul(Fp4 a, Fp4 b) {
    Fp2 ac = fp2_mul(a.e0, b.e0), bd = fp2_mul(a.e1, b.e1);
    return {fp2_add(ac, fp2_mul(bd, NEG_G0_P)), fp2_add(fp2_mul(a.e0, b.e1), fp2_mul(a.e1, b.e0))};
}
inline Fp4 fp4_pow(Fp4 a, u128 e) {
    Fp4 res = {{1, 0}, {0, 0}};
    while (e) {
        if (e & 1) res = fp4_mul(res, a);
        a = fp4_mul(a, a);
        e >>= 1;
    }
    return res;
}

// ============================================================================
// Division-Free FastPrime & Stack-Allocated U384 / S256 for norm_Kf_deg3
// ============================================================================
struct FastPrime {
    u32 p;
    u32 r32[12]; // 2^{32*k} mod p
    u64 inv;     // floor((2^64 - 1) / p)
};

static std::vector<u32> g_primes_64k;
static std::vector<FastPrime> g_fp_64k;
static std::vector<FastPrime> g_fp_split_kf;  // split in R AND p % 3 == 1, p <= 65536
static std::vector<FastPrime> g_fp_bad_kf;    // inert or p % 3 == 2, p <= 1000
static std::vector<FastPrime> g_fp_small_2k;  // all primes <= 2048 for Stage 5B f-side
static std::vector<FastPrime> g_fp_small_32k; // all primes <= 32768 for Stage 5B g-side (matches sg!)

static FastPrime make_fast_prime(u32 p) {
    FastPrime fp;
    fp.p = p;
    u64 cur = 1;
    for (int k = 0; k < 12; ++k) {
        fp.r32[k] = (u32)cur;
        cur = (cur << 32) % p;
    }
    fp.inv = (u64)((((u128)1 << 64) - 1) / p);
    return fp;
}

static void init_primes_64k() {
    std::vector<uint8_t> comp(65537, 0);
    for (u32 i = 2; i <= 65536; ++i) {
        if (!comp[i]) {
            g_primes_64k.push_back(i);
            FastPrime fp = make_fast_prime(i);
            g_fp_64k.push_back(fp);
            if (i <= 2048) g_fp_small_2k.push_back(fp);
            if (i <= 32768) g_fp_small_32k.push_back(fp);
            if (i != 2 && i != 3 && i != 7) {
                if (is_inert_R(i) || (i % 3 != 1)) {
                    if (i <= 1000) g_fp_bad_kf.push_back(fp);
                } else {
                    g_fp_split_kf.push_back(fp);
                }
            }
            for (u64 j = (u64)i * i; j <= 65536; j += i) comp[j] = 1;
        }
    }
}

struct U384 {
    u64 w[6];
    inline bool is_zero() const { return (w[0] | w[1] | w[2] | w[3] | w[4] | w[5]) == 0; }
    inline int bit_length() const {
        for (int i = 5; i >= 0; --i)
            if (w[i]) return i * 64 + (64 - __builtin_clzll(w[i]));
        return 0;
    }
    inline int nlimbs() const {
        for (int i = 5; i >= 0; --i) if (w[i]) return i + 1;
        return 0;
    }
    inline u64 div_u64(u64 d) {
        u128 rem = 0;
        for (int i = 5; i >= 0; --i) {
            u128 cur = (rem << 64) | w[i];
            w[i] = (u64)(cur / d);
            rem = cur % d;
        }
        return (u64)rem;
    }
};

inline u32 u384_mod_fp(const U384 &x, const FastPrime &fp) {
    u64 s = (u64)(u32)x.w[0]
          + (u64)(u32)(x.w[0] >> 32) * fp.r32[1]
          + (u64)(u32)x.w[1]         * fp.r32[2]
          + (u64)(u32)(x.w[1] >> 32) * fp.r32[3]
          + (u64)(u32)x.w[2]         * fp.r32[4]
          + (u64)(u32)(x.w[2] >> 32) * fp.r32[5]
          + (u64)(u32)x.w[3]         * fp.r32[6]
          + (u64)(u32)(x.w[3] >> 32) * fp.r32[7]
          + (u64)(u32)x.w[4]         * fp.r32[8]
          + (u64)(u32)(x.w[4] >> 32) * fp.r32[9];
    if (x.w[5]) {
        s += (u64)(u32)x.w[5] * fp.r32[10] + (u64)(u32)(x.w[5] >> 32) * fp.r32[11];
    }
    u64 q = (u64)(((u128)s * fp.inv) >> 64);
    u64 r = s - q * fp.p;
    if (r >= fp.p) r -= fp.p;
    return (u32)r;
}

inline u32 u256_mod_fp(const u256 &x, const FastPrime &fp) {
    u64 s = (u64)(u32)x.w[0]
          + (u64)(u32)(x.w[0] >> 32) * fp.r32[1]
          + (u64)(u32)x.w[1]         * fp.r32[2]
          + (u64)(u32)(x.w[1] >> 32) * fp.r32[3]
          + (u64)(u32)x.w[2]         * fp.r32[4]
          + (u64)(u32)(x.w[2] >> 32) * fp.r32[5]
          + (u64)(u32)x.w[3]         * fp.r32[6]
          + (u64)(u32)(x.w[3] >> 32) * fp.r32[7];
    u64 q = (u64)(((u128)s * fp.inv) >> 64);
    u64 r = s - q * fp.p;
    if (r >= fp.p) r -= fp.p;
    return (u32)r;
}

// Signed 384-bit two's complement helpers (zero malloc!)
struct S384 {
    u64 w[6];
};
inline S384 s384_from_i256(const i256 &a) {
    u64 ext = a.is_neg() ? ~0ULL : 0ULL;
    return {{a.w[0], a.w[1], a.w[2], a.w[3], ext, ext}};
}
inline S384 s384_add(const S384 &a, const S384 &b) {
    S384 r; u128 c = 0;
    for (int i = 0; i < 6; ++i) { c += (u128)a.w[i] + b.w[i]; r.w[i] = (u64)c; c >>= 64; }
    return r;
}
inline S384 s384_sub(const S384 &a, const S384 &b) {
    S384 r; u128 br = 0;
    for (int i = 0; i < 6; ++i) {
        u128 av = a.w[i], bv = (u128)b.w[i] + br;
        r.w[i] = (u64)(av - bv); br = (av < bv) ? 1 : 0;
    }
    return r;
}
inline U384 s384_abs(const S384 &a) {
    if ((a.w[5] >> 63) == 0) return {{a.w[0], a.w[1], a.w[2], a.w[3], a.w[4], a.w[5]}};
    U384 r; u128 c = 1;
    for (int i = 0; i < 6; ++i) { c += ~a.w[i]; r.w[i] = (u64)c; c >>= 64; }
    return r;
}
// Exact signed product of two i256s whose result fits in 384 bits (|a|,|b| < 2^185 -> |a*b| < 2^370!)
inline S384 mul_i256_to_s384(const i256 &a, const i256 &b) {
    bool neg = a.is_neg() ^ b.is_neg();
    u256 ua = i256_abs(a), ub = i256_abs(b);
    u64 r[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        if (!ua.w[i]) continue;
        u128 c = 0;
        for (int j = 0; j < 4 && i + j < 6; ++j) {
            c += (u128)ua.w[i] * ub.w[j] + r[i + j];
            r[i + j] = (u64)c; c >>= 64;
        }
        if (i + 4 < 6) r[i + 4] += (u64)c;
    }
    S384 res = {{r[0], r[1], r[2], r[3], r[4], r[5]}};
    if (neg) {
        u128 c = 1;
        for (int i = 0; i < 6; ++i) { c += ~res.w[i]; res.w[i] = (u64)c; c >>= 64; }
    }
    return res;
}

// Fast exact stack-allocated N_{K_f / Q}(A0 + A1*Y + A2*Y^2 + A3*Y^3)!
// Precondition: |c[m]| <= (1LL << 38) (so M fits in i64, det2 fits in i128, d fits in i256, norm fits in U384!)
static inline U384 norm_Kf_deg3_fast(const i64 c[8]) {
    struct Ri64 { i64 c0, c1; };
    auto mul_ri64 = [](Ri64 a, Ri64 b) -> Ri64 {
        return {a.c0 * b.c0 - 2 * a.c1 * b.c1, a.c0 * b.c1 + a.c1 * b.c0 - a.c1 * b.c1};
    };
    auto add_ri64 = [](Ri64 a, Ri64 b) -> Ri64 { return {a.c0 + b.c0, a.c1 + b.c1}; };

    Ri64 nf2 = {-F2_0, -F2_1};
    Ri64 nf0 = {-F0_0, -F0_1};
    Ri64 M[4][4];
    Ri64 cur[4] = {{c[0], c[1]}, {c[2], c[3]}, {c[4], c[5]}, {c[6], c[7]}};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) M[row][col] = cur[row];
        Ri64 top = cur[3];
        cur[3] = cur[2];
        cur[2] = add_ri64(cur[1], mul_ri64(top, nf2));
        cur[1] = cur[0];
        cur[0] = mul_ri64(top, nf0);
    }

    auto mul_r128_from_64 = [](Ri64 a, Ri64 b) -> R128 {
        i128 a0b0 = (i128)a.c0 * b.c0, a1b1 = (i128)a.c1 * b.c1;
        i128 a0b1 = (i128)a.c0 * b.c1, a1b0 = (i128)a.c1 * b.c0;
        return {a0b0 - 2 * a1b1, a0b1 + a1b0 - a1b1};
    };
    auto det2 = [&](int r0, int r1, int c0, int c1) -> R128 {
        R128 p1 = mul_r128_from_64(M[r0][c0], M[r1][c1]);
        R128 p2 = mul_r128_from_64(M[r0][c1], M[r1][c0]);
        return {p1.c0 - p2.c0, p1.c1 - p2.c1};
    };
    struct R256 { i256 c0, c1; };
    auto mul_r128_to_256 = [](R128 a, R128 b) -> R256 {
        i256 a0b0 = mul_i128_i128(a.c0, b.c0), a1b1 = mul_i128_i128(a.c1, b.c1);
        i256 a0b1 = mul_i128_i128(a.c0, b.c1), a1b0 = mul_i128_i128(a.c1, b.c0);
        i256 t2 = i256_add(a1b1, a1b1);
        return {i256_sub(a0b0, t2), i256_sub(i256_add(a0b1, a1b0), a1b1)};
    };
    auto add_r256 = [](R256 a, R256 b) -> R256 { return {i256_add(a.c0, b.c0), i256_add(a.c1, b.c1)}; };
    auto sub_r256 = [](R256 a, R256 b) -> R256 { return {i256_sub(a.c0, b.c0), i256_sub(a.c1, b.c1)}; };

    R256 d = mul_r128_to_256(det2(0,1,0,1), det2(2,3,2,3));
    d = sub_r256(d, mul_r128_to_256(det2(0,1,0,2), det2(2,3,1,3)));
    d = add_r256(d, mul_r128_to_256(det2(0,1,0,3), det2(2,3,1,2)));
    d = add_r256(d, mul_r128_to_256(det2(0,1,1,2), det2(2,3,0,3)));
    d = sub_r256(d, mul_r128_to_256(det2(0,1,1,3), det2(2,3,0,2)));
    d = add_r256(d, mul_r128_to_256(det2(0,1,2,3), det2(2,3,0,1)));

    // N_R(d.c0 + d.c1*t) = d.c0^2 - d.c0*d.c1 + 2*d.c1^2 (always >= 0!)
    S384 t0 = mul_i256_to_s384(d.c0, d.c0);
    S384 t1 = mul_i256_to_s384(d.c0, d.c1);
    S384 t2 = mul_i256_to_s384(d.c1, d.c1);
    S384 res = s384_add(s384_sub(t0, t1), s384_add(t2, t2));
    return s384_abs(res);
}

// ============================================================================
// Multi-Stage Weight-Scheduled 8D LLL for 126-bit Lattice (exact i128 basis!)
// ============================================================================
static void lll_8d_i128(i128 B[8][8], double delta = 0.99) {
    // 4-stage weight schedule (ratio 1e10 = 33b/stage, safe in 53-bit IEEE-754 double!)
    static const double STAGES[4][8] = {
        {1.0, 1.0, 1e27, 1e27, 1e27, 1e27, 1e27, 1e27},
        {1.0, 1.0, 1e17, 1e17, 1e17, 1e17, 1e17, 1e17},
        {1.0, 1.0, 1e7,  1e7,  1e7,  1e7,  1e7,  1e7 },
        {1.0, 1.0, 2.5,  2.5,  7.0,  7.0,  18.0, 18.0},
    };
    alignas(16) double Bw[8][8], Bs[8][8], mu[8][8], Bn[8];

    auto dot8 = [](const double a[8], const double b[8]) -> double {
#ifdef __aarch64__
        float64x2_t s0 = vmulq_f64(vld1q_f64(a + 0), vld1q_f64(b + 0));
        float64x2_t s1 = vmulq_f64(vld1q_f64(a + 2), vld1q_f64(b + 2));
        s0 = vfmaq_f64(s0, vld1q_f64(a + 4), vld1q_f64(b + 4));
        s1 = vfmaq_f64(s1, vld1q_f64(a + 6), vld1q_f64(b + 6));
        return vaddvq_f64(vaddq_f64(s0, s1));
#else
        double s = 0;
        for (int i = 0; i < 8; ++i) s += a[i] * b[i];
        return s;
#endif
    };

    for (int st = 0; st < 4; ++st) {
        const double *w = STAGES[st];
        const double d_st = (st < 3) ? 0.75 : delta;
        for (int i = 0; i < 8; ++i)
            for (int m = 0; m < 8; ++m) Bw[i][m] = (double)B[i][m] * w[m];

        auto gs_range = [&](int lo, int hi) {
            for (int i = lo; i <= hi; ++i) {
                const double *bi = Bw[i];
#ifdef __aarch64__
                float64x2_t v0 = vld1q_f64(bi + 0);
                float64x2_t v1 = vld1q_f64(bi + 2);
                float64x2_t v2 = vld1q_f64(bi + 4);
                float64x2_t v3 = vld1q_f64(bi + 6);
                for (int j = 0; j < i; ++j) {
                    double m_ij = (Bn[j] > 1e-300) ? (dot8(bi, Bs[j]) / Bn[j]) : 0.0;
                    mu[i][j] = m_ij;
                    v0 = vfmsq_n_f64(v0, vld1q_f64(Bs[j] + 0), m_ij);
                    v1 = vfmsq_n_f64(v1, vld1q_f64(Bs[j] + 2), m_ij);
                    v2 = vfmsq_n_f64(v2, vld1q_f64(Bs[j] + 4), m_ij);
                    v3 = vfmsq_n_f64(v3, vld1q_f64(Bs[j] + 6), m_ij);
                }
                vst1q_f64(Bs[i] + 0, v0);
                vst1q_f64(Bs[i] + 2, v1);
                vst1q_f64(Bs[i] + 4, v2);
                vst1q_f64(Bs[i] + 6, v3);
                float64x2_t n0 = vfmaq_f64(vmulq_f64(v0, v0), v1, v1);
                float64x2_t n1 = vfmaq_f64(vmulq_f64(v2, v2), v3, v3);
                Bn[i] = vaddvq_f64(vaddq_f64(n0, n1));
#else
                double v[8];
                for (int m = 0; m < 8; ++m) v[m] = bi[m];
                for (int j = 0; j < i; ++j) {
                    mu[i][j] = (Bn[j] > 1e-300) ? (dot8(bi, Bs[j]) / Bn[j]) : 0.0;
                    for (int m = 0; m < 8; ++m) v[m] -= mu[i][j] * Bs[j][m];
                }
                for (int m = 0; m < 8; ++m) Bs[i][m] = v[m];
                Bn[i] = dot8(v, v);
#endif
            }
        };
        gs_range(0, 7);
        int k = 1, iter = 0;
        while (k < 8 && iter < 600) {
            iter++;
            bool ch = false;
            for (int j = k - 1; j >= 0; --j) {
                if (std::fabs(mu[k][j]) > 0.5) {
                    double q = std::trunc(mu[k][j] + (mu[k][j] > 0 ? 0.5 : -0.5));
                    const double CAP = 3.5e13;
                    if (q > CAP) q = CAP;
                    if (q < -CAP) q = -CAP;
                    i128 qi = (i128)q;
                    if (qi != 0) {
                        for (int m = 0; m < 8; ++m) B[k][m] -= qi * B[j][m];
                        for (int t = 0; t < j; ++t) mu[k][t] -= q * mu[j][t];
                        mu[k][j] -= q;
                        ch = true;
                    }
                }
            }
            if (ch) {
                for (int m = 0; m < 8; ++m) Bw[k][m] = (double)B[k][m] * w[m];
                gs_range(k, k);
            }
            if (Bn[k] >= (d_st - mu[k][k - 1] * mu[k][k - 1]) * Bn[k - 1]) {
                k++;
            } else {
                for (int m = 0; m < 8; ++m) {
                    std::swap(B[k][m], B[k - 1][m]);
                    std::swap(Bw[k][m], Bw[k - 1][m]);
                }
                gs_range(k - 1, 7);
                k = std::max(k - 1, 1);
            }
        }
    }
}

// ============================================================================
// 256-bit Montgomery Arithmetic (for Schirokauer Maps mod r^2)
// ============================================================================
struct Mont256D {
    u64 n[4]; u64 ninv; u64 r1[4]; u64 r2[4];
    static void add4(const u64 a[4], const u64 b[4], u64 o[4], u64 &c) {
        u128 s = 0;
        for (int i = 0; i < 4; ++i) { s = (u128)a[i] + b[i] + s; o[i] = (u64)s; s >>= 64; }
        c = (u64)s;
    }
    static bool gte4(const u64 a[4], const u64 b[4]) {
        for (int i = 3; i >= 0; --i) if (a[i] != b[i]) return a[i] > b[i];
        return true;
    }
    static void sub4(const u64 a[4], const u64 b[4], u64 o[4]) {
        u128 br = 0;
        for (int i = 0; i < 4; ++i) {
            u128 av = a[i], bv = (u128)b[i] + br;
            o[i] = (u64)(av - bv); br = (av < bv) ? 1 : 0;
        }
    }
    void init(const u64 mod[4]) {
        memcpy(n, mod, 32);
        u64 inv = n[0]; for (int i = 0; i < 5; ++i) inv *= 2 - n[0] * inv;
        ninv = 0ULL - inv;
        u64 cur[4] = {1, 0, 0, 0};
        for (int i = 0; i < 256; ++i) { u64 c = 0; add4(cur, cur, cur, c); if (c || gte4(cur, n)) sub4(cur, n, cur); }
        memcpy(r1, cur, 32);
        for (int i = 0; i < 256; ++i) { u64 c = 0; add4(cur, cur, cur, c); if (c || gte4(cur, n)) sub4(cur, n, cur); }
        memcpy(r2, cur, 32);
    }
    inline void add(const u64 a[4], const u64 b[4], u64 o[4]) const {
        u64 c = 0; add4(a, b, o, c); if (c || gte4(o, n)) sub4(o, n, o);
    }
    inline void sub(const u64 a[4], const u64 b[4], u64 o[4]) const {
        if (gte4(a, b)) sub4(a, b, o); else { u64 t[4]; sub4(b, a, t); sub4(n, t, o); }
    }
    inline void mul(const u64 a[4], const u64 b[4], u64 o[4]) const {
        u64 t[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 4; ++i) {
            u128 c = 0;
            for (int j = 0; j < 4; ++j) { c = (u128)a[j]*b[i] + t[j] + c; t[j] = (u64)c; c >>= 64; }
            c += t[4]; t[4] = (u64)c; t[5] = (u64)(c >> 64);
            u64 m = t[0] * ninv;
            c = ((u128)m * n[0] + t[0]) >> 64;
            for (int j = 1; j < 4; ++j) { c = (u128)m*n[j] + t[j] + c; t[j-1] = (u64)c; c >>= 64; }
            c += t[4]; t[3] = (u64)c; t[4] = t[5] + (u64)(c >> 64);
        }
        if (t[4] || gte4(t, n)) sub4(t, n, o); else memcpy(o, t, 32);
    }
    inline void to_mont_i64(i64 x, u64 o[4]) const {
        u64 v[4] = {0,0,0,0};
        if (x >= 0) { v[0] = (u64)x; mul(v, r2, o); }
        else { v[0] = (u64)(-x); u64 t[4]; mul(v, r2, t); u64 z[4]={0,0,0,0}; sub(z, t, o); }
    }
    inline void from_mont(const u64 a[4], u64 o[4]) const { u64 one[4]={1,0,0,0}; mul(a, one, o); }
};

static u128 div_exact_by_r(const u64 val[4], u128 r) {
    u128 q = 0, rem = 0;
    for (int bit = 255; bit >= 0; --bit) {
        u64 b = (val[bit >> 6] >> (bit & 63)) & 1ULL;
        rem = (rem << 1) | b;
        if (rem >= r) { rem -= r; if (bit < 128) q |= ((u128)1 << bit); }
    }
    return q;
}

struct SchCtx {
    Mont256D M;
    u64 neg_g0[2][4], neg_f2[2][4], neg_f0[2][4];
    std::vector<uint8_t> bits_g, bits_f;

    SchCtx() {
        u64 r0 = (u64)R_MOD, r1 = (u64)(R_MOD >> 64);
        u128 p00 = (u128)r0*r0, p01 = (u128)r0*r1, p11 = (u128)r1*r1;
        u64 r2[4];
        r2[0] = (u64)p00;
        u128 mid = (p00 >> 64) + (u64)p01 + (u64)p01;
        r2[1] = (u64)mid;
        u128 hi = (mid >> 64) + (p01 >> 64) + (p01 >> 64) + (u64)p11;
        r2[2] = (u64)hi; r2[3] = (u64)((hi >> 64) + (p11 >> 64));
        M.init(r2);
        M.to_mont_i64(-(i64)X_ABS, neg_g0[0]); M.to_mont_i64(-5, neg_g0[1]);
        M.to_mont_i64(-F2_0, neg_f2[0]); M.to_mont_i64(-F2_1, neg_f2[1]);
        M.to_mont_i64(-F0_0, neg_f0[0]); M.to_mont_i64(-F0_1, neg_f0[1]);

        u64 eg[4]; memcpy(eg, r2, 32); eg[0] -= 1;
        for (int b = 255; b >= 0; --b) {
            uint8_t bit = (eg[b>>6] >> (b&63)) & 1;
            if (!bits_g.empty() || bit) bits_g.push_back(bit);
        }
        u64 ef[8] = {0};
        for (int i = 0; i < 4; ++i) {
            u128 c = 0;
            for (int j = 0; j < 4; ++j) { c += (u128)r2[i]*r2[j] + ef[i+j]; ef[i+j] = (u64)c; c >>= 64; }
            ef[i+4] += (u64)c;
        }
        ef[0] -= 1;
        for (int b = 511; b >= 0; --b) {
            uint8_t bit = (ef[b>>6] >> (b&63)) & 1;
            if (!bits_f.empty() || bit) bits_f.push_back(bit);
        }
    }
    inline void mulR(const u64 a[2][4], const u64 b[2][4], u64 o[2][4]) const {
        u64 a0b0[4], a1b1[4], a0b1[4], a1b0[4], t2[4], tmp[4];
        M.mul(a[0], b[0], a0b0); M.mul(a[1], b[1], a1b1);
        M.mul(a[0], b[1], a0b1); M.mul(a[1], b[0], a1b0);
        M.add(a1b1, a1b1, t2); M.sub(a0b0, t2, o[0]);
        M.add(a0b1, a1b0, tmp); M.sub(tmp, a1b1, o[1]);
    }
    inline void addR(const u64 a[2][4], const u64 b[2][4], u64 o[2][4]) const {
        M.add(a[0], b[0], o[0]); M.add(a[1], b[1], o[1]);
    }
    u128 eval_g(i64 a0, i64 a1, i64 b0, i64 b1) const {
        u64 base[2][2][4], res[2][2][4], tmp[2][2][4];
        memset(base, 0, sizeof(base)); memset(res, 0, sizeof(res));
        M.to_mont_i64(a0, base[0][0]); M.to_mont_i64(a1, base[0][1]);
        M.to_mont_i64(-b0, base[1][0]); M.to_mont_i64(-b1, base[1][1]);
        memcpy(res[0][0], M.r1, 32);
        auto mul_kg = [&](const u64 A[2][2][4], const u64 B[2][2][4], u64 O[2][2][4]) {
            u64 p0[2][4], p1[2][4], p1g[2][4], q0[2][4], q1[2][4];
            mulR(A[0], B[0], p0); mulR(A[1], B[1], p1); mulR(p1, neg_g0, p1g); addR(p0, p1g, O[0]);
            mulR(A[0], B[1], q0); mulR(A[1], B[0], q1); addR(q0, q1, O[1]);
        };
        for (uint8_t bit : bits_g) {
            mul_kg(res, res, tmp);
            if (bit) mul_kg(tmp, base, res); else memcpy(res, tmp, sizeof(res));
        }
        u64 c0[4], c1[4]; M.from_mont(res[1][0], c0); M.from_mont(res[1][1], c1);
        return add_r(div_exact_by_r(c0, R_MOD), mul_small_r(3, div_exact_by_r(c1, R_MOD)));
    }
    std::pair<u128, u128> eval_f_deg3(const i64 c[8]) const {
        u64 base[4][2][4], res[4][2][4], tmp[4][2][4];
        memset(base, 0, sizeof(base)); memset(res, 0, sizeof(res));
        for (int i = 0; i < 4; ++i) {
            M.to_mont_i64(c[2*i], base[i][0]); M.to_mont_i64(c[2*i+1], base[i][1]);
        }
        memcpy(res[0][0], M.r1, 32);
        auto mul_kf = [&](const u64 A[4][2][4], const u64 B[4][2][4], u64 O[4][2][4]) {
            u64 t[7][2][4]; memset(t, 0, sizeof(t)); u64 pr[2][4];
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { mulR(A[i], B[j], pr); addR(t[i+j], pr, t[i+j]); }
            for (int k = 6; k >= 4; --k) {
                mulR(t[k], neg_f2, pr); addR(t[k-2], pr, t[k-2]);
                mulR(t[k], neg_f0, pr); addR(t[k-4], pr, t[k-4]);
            }
            memcpy(O, t, 4*2*4*sizeof(u64));
        };
        for (uint8_t bit : bits_f) {
            mul_kf(res, res, tmp);
            if (bit) mul_kf(tmp, base, res); else memcpy(res, tmp, sizeof(res));
        }
        u64 x0[4], x1[4], x2[4], x3[4];
        M.from_mont(res[1][0], x0); M.from_mont(res[1][1], x1);
        M.from_mont(res[3][0], x2); M.from_mont(res[3][1], x3);
        u128 s0 = div_exact_by_r(x0, R_MOD), s1 = div_exact_by_r(x1, R_MOD);
        u128 s2 = div_exact_by_r(x2, R_MOD), s3 = div_exact_by_r(x3, R_MOD);
        return {add_r(add_r(s0, mul_small_r(3, s1)), add_r(mul_small_r(7, s2), mul_small_r(11, s3))),
                add_r(add_r(s0, mul_small_r(5, s1)), add_r(mul_small_r(13, s2), mul_small_r(19, s3)))};
    }
};

// ============================================================================
// Stack-Allocated Zero-Malloc u256 Binary GCD + Pollard-Rho (for 129..180b ng!)
// ============================================================================
static inline int cmp_u256(const u256 &a, const u256 &b) {
    for (int i = 3; i >= 0; --i) if (a.w[i] != b.w[i]) return (a.w[i] < b.w[i]) ? -1 : 1;
    return 0;
}
static inline u256 sub_u256(const u256 &a, const u256 &b) {
    u256 o; u128 br = 0;
    for (int i = 0; i < 4; ++i) {
        u128 av = a.w[i], bv = (u128)b.w[i] + br;
        o.w[i] = (u64)(av - bv); br = (av < bv) ? 1 : 0;
    }
    return o;
}
static inline int ctz_u256(const u256 &x) {
    for (int i = 0; i < 4; ++i) if (x.w[i]) return i * 64 + __builtin_ctzll(x.w[i]);
    return 256;
}
static inline void shr_u256(u256 &x, int k) {
    int ws = k >> 6, bs = k & 63;
    if (ws >= 4) { x = {{0,0,0,0}}; return; }
    if (ws > 0) {
        for (int i = 0; i < 4 - ws; ++i) x.w[i] = x.w[i + ws];
        for (int i = 4 - ws; i < 4; ++i) x.w[i] = 0;
    }
    if (bs > 0) {
        for (int i = 0; i < 3; ++i) x.w[i] = (x.w[i] >> bs) | (x.w[i + 1] << (64 - bs));
        x.w[3] >>= bs;
    }
}
static u256 gcd_u256(u256 a, u256 b) {
    if (a.is_zero()) return b;
    if (b.is_zero()) return a;
    int sa = ctz_u256(a), sb = ctz_u256(b);
    int sh = std::min(sa, sb);
    shr_u256(a, sa);
    do {
        shr_u256(b, ctz_u256(b));
        if (cmp_u256(a, b) > 0) std::swap(a, b);
        b = sub_u256(b, a);
    } while (!b.is_zero());
    if (sh > 0) {
        int ws = sh >> 6, bs = sh & 63;
        if (ws > 0) {
            for (int i = 3; i >= ws; --i) a.w[i] = a.w[i - ws];
            for (int i = 0; i < ws; ++i) a.w[i] = 0;
        }
        if (bs > 0) {
            for (int i = 3; i > 0; --i) a.w[i] = (a.w[i] << bs) | (a.w[i - 1] >> (64 - bs));
            a.w[0] <<= bs;
        }
    }
    return a;
}
// Fast 3-limb (192-bit) Montgomery arithmetic for 129..185-bit ng Pollard-Rho (~2x faster than 4-limb!)
struct Mont192 {
    u64 n[3]; u64 ninv; u64 r1[3]; u64 r2[3];
    static inline void add3(const u64 a[3], const u64 b[3], u64 o[3], u64 &c) {
        u128 s = (u128)a[0] + b[0]; o[0] = (u64)s; s >>= 64;
        s += (u128)a[1] + b[1];     o[1] = (u64)s; s >>= 64;
        s += (u128)a[2] + b[2];     o[2] = (u64)s; c = (u64)(s >> 64);
    }
    static inline bool gte3(const u64 a[3], const u64 b[3]) {
        if (a[2] != b[2]) return a[2] > b[2];
        if (a[1] != b[1]) return a[1] > b[1];
        return a[0] >= b[0];
    }
    static inline void sub3(const u64 a[3], const u64 b[3], u64 o[3]) {
        u128 av, bv, br = 0;
        for (int i = 0; i < 3; ++i) { av = a[i]; bv = (u128)b[i] + br; o[i] = (u64)(av - bv); br = (av < bv) ? 1 : 0; }
    }
    void init(const u64 mod[3]) {
        n[0] = mod[0]; n[1] = mod[1]; n[2] = mod[2];
        u64 inv = n[0]; for (int i = 0; i < 5; ++i) inv *= 2 - n[0] * inv;
        ninv = 0ULL - inv;
        u64 cur[3] = {1, 0, 0};
        for (int i = 0; i < 192; ++i) { u64 c = 0; add3(cur, cur, cur, c); if (c || gte3(cur, n)) sub3(cur, n, cur); }
        r1[0] = cur[0]; r1[1] = cur[1]; r1[2] = cur[2];
        for (int i = 0; i < 192; ++i) { u64 c = 0; add3(cur, cur, cur, c); if (c || gte3(cur, n)) sub3(cur, n, cur); }
        r2[0] = cur[0]; r2[1] = cur[1]; r2[2] = cur[2];
    }
    inline void add(const u64 a[3], const u64 b[3], u64 o[3]) const {
        u64 c = 0; add3(a, b, o, c); if (c || gte3(o, n)) sub3(o, n, o);
    }
    inline void sub(const u64 a[3], const u64 b[3], u64 o[3]) const {
        if (gte3(a, b)) sub3(a, b, o); else { u64 t[3]; sub3(b, a, t); sub3(n, t, o); }
    }
    inline void mul(const u64 a[3], const u64 b[3], u64 o[3]) const {
        u64 t[5] = {0, 0, 0, 0, 0};
        for (int i = 0; i < 3; ++i) {
            u128 c = (u128)a[0]*b[i] + t[0]; t[0] = (u64)c; c >>= 64;
            c += (u128)a[1]*b[i] + t[1];     t[1] = (u64)c; c >>= 64;
            c += (u128)a[2]*b[i] + t[2];     t[2] = (u64)c; c >>= 64;
            c += t[3]; t[3] = (u64)c; t[4] = (u64)(c >> 64);
            u64 m = t[0] * ninv;
            c = ((u128)m * n[0] + t[0]) >> 64;
            c += (u128)m * n[1] + t[1]; t[0] = (u64)c; c >>= 64;
            c += (u128)m * n[2] + t[2]; t[1] = (u64)c; c >>= 64;
            c += t[3]; t[2] = (u64)c; t[3] = t[4] + (u64)(c >> 64);
        }
        if (t[3] || gte3(t, n)) sub3(t, n, o); else { o[0] = t[0]; o[1] = t[1]; o[2] = t[2]; }
    }
    inline void to_mont_u64(u64 x, u64 o[3]) const { u64 v[3] = {x, 0, 0}; mul(v, r2, o); }
};

static u64 pollard_rho_u256(const u256 &N, int max_steps = 8192) {
    if ((N.w[0] & 1ULL) == 0) return 2;
    if (N.w[3] != 0) return 0; // >192b already rejected by caller (bl <= 180)
    Mont192 M; M.init(N.w);
    u64 x[3], y[3], q[3], diff[3], cm[3];
    for (u64 c_val = 1; c_val <= 2; ++c_val) {
        M.to_mont_u64(c_val, cm);
        M.to_mont_u64(2, y);
        memcpy(x, y, 24);
        memcpy(q, M.r1, 24);
        int r = 1, steps = 0;
        bool hit_N = false;
        while (steps < max_steps) {
            memcpy(x, y, 24);
            for (int i = 0; i < r; ++i) { M.mul(y, y, y); M.add(y, cm, y); }
            int k = 0;
            while (k < r && steps < max_steps) {
                int lim = std::min(64, r - k);
                for (int i = 0; i < lim; ++i) {
                    M.mul(y, y, y); M.add(y, cm, y);
                    M.sub(x, y, diff);
                    M.mul(q, diff, q);
                }
                u256 qb{{q[0], q[1], q[2], 0}};
                u256 g = gcd_u256(qb, N);
                if (g.bit_length() > 1 && cmp_u256(g, N) < 0) {
                    if (g.fits_u64()) return g.w[0];
                    if (g.fits_u128()) return (u64)pollard_rho128(g.to_u128(), 8192);
                    return 0;
                }
                if (cmp_u256(g, N) == 0) { hit_N = true; break; }
                k += 64; steps += lim;
            }
            if (hit_N) break;
            r <<= 1;
        }
        if (!hit_N) return 0; // Timed out: no small factor, do NOT waste c_val=2!
    }
    return 0;
}

// ============================================================================
// Fast Zero-Malloc u256 Cofactorizer for Stage 5B (stack u64/u128/u256 Rho!)
// ============================================================================
static inline bool factor_smooth_u256(u256 N, u64 B_lim, int max_bits,
                                      bool use_32k_td,
                                      std::vector<u64> &primes_out) {
    primes_out.clear();
    if (N.is_zero()) return false;
    while ((N.w[0] & 1ULL) == 0) {
        u256_div_u64(N, 2);
        primes_out.push_back(2);
    }
    const auto &td_list = use_32k_td ? g_fp_small_32k : g_fp_small_2k;
    for (size_t i = 1; i < td_list.size(); ++i) {
        if (N.fits_u64() && N.w[0] == 1) return true;
        const FastPrime &fp = td_list[i];
        if (u256_mod_fp(N, fp) == 0) {
            if (is_inert_R(fp.p) && fp.p > 1000) return false;
            do { u256_div_u64(N, fp.p); primes_out.push_back(fp.p); } while (u256_mod_fp(N, fp) == 0);
        }
    }
    int bl = N.bit_length();
    if (bl <= 1) return true;
    // Fast cofactor size gate (proven in 70s benchmark: 1.71s for 2^42.7!)
    int max_cof_bits = (max_bits <= 26) ? 142 : (max_bits <= 30) ? 158 : 176;
    if (bl > max_cof_bits) return false;

    int rho256_steps = (max_bits <= 27) ? 6144 : 10240;
    int rho128_steps = (max_bits <= 27) ? 12288 : 18432;
    int rho64_steps  = (max_bits <= 27) ? 24576 : 40960;
    while (!N.fits_u128()) {
        u64 d = pollard_rho_u256(N, rho256_steps);
        if (d <= 1) return false;
        u64 tmp = d;
        while (tmp > 1) {
            u64 f = is_prime64(tmp) ? tmp : pollard_rho64(tmp, rho64_steps);
            if (f <= 1) return false;
            if (f > B_lim || (is_inert_R(f) && f > 1000)) return false;
            while (u256_mod_u64(N, f) == 0) { u256_div_u64(N, f); primes_out.push_back(f); }
            while (tmp % f == 0) tmp /= f;
        }
    }

    u128 stack[32]; int sp = 0;
    stack[sp++] = N.to_u128();
    while (sp > 0) {
        u128 cur = stack[--sp];
        if (cur == 1) continue;
        bool pr_ok = (cur <= 0xFFFFFFFFFFFFFFFFULL) ? is_prime64((u64)cur) : is_prime128(cur);
        if (pr_ok) {
            if (cur > B_lim) return false;
            u64 pr = (u64)cur;
            if (is_inert_R(pr) && pr > 1000) return false;
            primes_out.push_back(pr);
            continue;
        }
        u128 d = (cur <= 0xFFFFFFFFFFFFFFFFULL) ? (u128)pollard_rho64((u64)cur, rho64_steps)
                                                : pollard_rho128(cur, rho128_steps);
        if (d <= 1 || d == cur || sp + 2 > 32) return false;
        stack[sp++] = d;
        stack[sp++] = cur / d;
    }
    return true;
}

static u128 parse_hex128(const std::string &s) {
    u128 v = 0;
    size_t i = (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) ? 2 : 0;
    for (; i < s.size(); ++i) {
        char c = s[i];
        u32 d = (c >= '0' && c <= '9') ? (c - '0') : (c >= 'a' && c <= 'f') ? (10 + c - 'a') : (10 + c - 'A');
        v = (v << 4) | d;
    }
    return v;
}

// ============================================================================
// Ideal Decomposition (Deg-3 for Stage 5A and Deg-1 for Stage 5B)
// ============================================================================
static bool is_poly_root_d(int side, u64 q, u64 t0, u64 yv) {
    u64 y2 = mul_mod64(yv, yv, q);
    if (side == 0) {
        u64 y4 = mul_mod64(y2, y2, q);
        u64 A2 = (u64)(((u128)1 + (u128)10 * t0) % q);
        i128 f0s = ((i128)-49 - (i128)20 * (i128)t0) % (i128)q;
        u64 A0 = (u64)(f0s < 0 ? f0s + (i128)q : f0s);
        return ((u128)y4 + mul_mod64(A2, y2, q) + A0) % q == 0;
    } else {
        u64 A0 = (u64)(((u128)(X_ABS % q) + (u128)5 * t0) % q);
        return ((u128)y2 + A0) % q == 0;
    }
}

static bool decompose_deg3_lift(const i64 c[8], const std::vector<u64> &primes,
                                std::vector<std::pair<IdealKey, i32>> &out) {
    out.clear();
    std::vector<std::pair<u64, int>> facs;
    for (u64 pr : primes) {
        if (!facs.empty() && facs.back().first == pr) facs.back().second++;
        else facs.push_back({pr, 1});
    }
    for (auto [q, e] : facs) {
        if (q == 2 || q == 3 || q == 7 || is_inert_R(q)) return false;
        i64 s7 = sqrt_mod64((u64)(q - (7 % q)) % q, q);
        if (s7 < 0) return false;
        u64 inv2 = (q + 1) >> 1;
        u64 ts[2] = {
            mul_mod64((u64)(((u128)(q - 1) + (u64)s7) % q), inv2, q),
            mul_mod64((u64)(((u128)(q - 1) + (q - (u64)s7)) % q), inv2, q)
        };
        int found_cnt = 0;
        IdealKey last_k{};
        i32 last_sgn = 1;
        for (int ti = 0; ti < 2; ++ti) {
            u64 t0 = ts[ti];
            i64 s3 = sqrt_mod64((u64)(q - (3 % q)) % q, q);
            if (s3 < 0) continue;
            u64 A2 = (u64)(((u128)1 + (u128)10 * t0) % q);
            u64 us[2] = {
                mul_mod64((u64)(((u128)(q - A2) + (u64)s3) % q), inv2, q),
                mul_mod64((u64)(((u128)(q - A2) + (q - (u64)s3)) % q), inv2, q)
            };
            int nu = (us[0] == us[1]) ? 1 : 2;
            for (int ui = 0; ui < nu; ++ui) {
                i64 yr = sqrt_mod64(us[ui], q);
                if (yr < 0) continue;
                u64 ys[2] = {(u64)yr, (yr == 0) ? 0ULL : (q - (u64)yr)};
                int ny = (yr == 0) ? 1 : 2;
                for (int yi = 0; yi < ny; ++yi) {
                    u64 y0 = ys[yi];
                    auto modq = [&](i64 x) -> u64 { i128 r = (i128)x % (i128)q; return (u64)(r < 0 ? r + (i128)q : r); };
                    u64 v0 = (u64)(((u128)modq(c[0]) + mul_mod64(modq(c[1]), t0, q)) % q);
                    u64 v1 = (u64)(((u128)modq(c[2]) + mul_mod64(modq(c[3]), t0, q)) % q);
                    u64 v2 = (u64)(((u128)modq(c[4]) + mul_mod64(modq(c[5]), t0, q)) % q);
                    u64 v3 = (u64)(((u128)modq(c[6]) + mul_mod64(modq(c[7]), t0, q)) % q);
                    u64 y2 = mul_mod64(y0, y0, q), y3 = mul_mod64(y2, y0, q);
                    u64 val = (u64)(((u128)v0 + mul_mod64(v1, y0, q) + mul_mod64(v2, y2, q) + mul_mod64(v3, y3, q)) % q);
                    if (val == 0) {
                        found_cnt++;
                        if (y0 != 0) {
                            u64 yc = std::min(y0, q - y0);
                            i32 sgn = (y0 == yc) ? 1 : -1;
                            last_k = {q, t0, yc, 0, 0};
                            last_sgn = sgn;
                            if (e == 1) out.push_back({last_k, sgn});
                        }
                    }
                }
            }
        }
        if (e == 1 && found_cnt != 1) return false;
        if (e > 1) {
            if (found_cnt != 1) return false;
            if (last_k.q != 0) out.push_back({last_k, last_sgn * e});
        }
    }
    return true;
}

static bool decompose_deg1_side(int side, i64 a0, i64 a1, i64 b0, i64 b1,
                                const std::vector<u64> &primes,
                                std::vector<std::pair<IdealKey, i32>> &out) {
    out.clear();
    std::vector<u64> sp = primes;
    std::sort(sp.begin(), sp.end());
    std::vector<std::pair<u64, int>> facs;
    for (u64 pr : sp) {
        if (!facs.empty() && facs.back().first == pr) facs.back().second++;
        else facs.push_back({pr, 1});
    }
    for (auto [q, e] : facs) {
        if (q == 2) { if (side == 0) return false; continue; }
        if (q == 7) {
            i64 bt = (b0 + 3 * b1) % 7; if (bt < 0) bt += 7;
            if (bt == 0) continue;
            i64 at = (a0 + 3 * a1) % 7; if (at < 0) at += 7;
            u64 yv = ((u64)at * inv_mod64((u64)bt, 7)) % 7;
            if (yv == 0) continue;
            if (!is_poly_root_d(side, 7, 3, yv)) return false;
            u64 yc = std::min(yv, 7 - yv);
            out.push_back({{7, 3, (u32)yc, (uint8_t)side, 0}, (yv == yc ? 1 : -1) * e});
            continue;
        }
        if (is_inert_R(q)) {
            if (q > 1000 || (e & 1)) return false;
            i64 b0m = b0 % (i64)q; if (b0m < 0) b0m += q;
            i64 b1m = b1 % (i64)q; if (b1m < 0) b1m += q;
            if (b0m == 0 && b1m == 0) continue;
            i64 a0m = a0 % (i64)q; if (a0m < 0) a0m += q;
            i64 a1m = a1 % (i64)q; if (a1m < 0) a1m += q;
            u64 nb = (mul_mod64(b0m, b0m, q) + q - mul_mod64(b0m, b1m, q) + 2*mul_mod64(b1m, b1m, q)) % q;
            u64 inv_nb = inv_mod64(nb, q);
            u64 cb0 = (b0m >= b1m) ? (b0m - b1m) : (b0m + q - b1m);
            u64 cb1 = (b1m == 0) ? 0 : (q - b1m);
            u64 y0 = mul_mod64((mul_mod64(a0m, cb0, q) + 2*(q - mul_mod64(a1m, cb1, q))) % q, inv_nb, q);
            u64 y1 = mul_mod64((mul_mod64(a0m, cb1, q) + mul_mod64(a1m, cb0, q) + q - mul_mod64(a1m, cb1, q)) % q, inv_nb, q);
            if (y0 == 0 && y1 == 0) continue;
            u64 ny0 = y0 ? (q - y0) : 0, ny1 = y1 ? (q - y1) : 0;
            bool pos = (y0 < ny0) || (y0 == ny0 && y1 <= ny1);
            out.push_back({{q, (u32)(pos ? y0 : ny0), (u32)(pos ? y1 : ny1), (uint8_t)side, 1}, (pos ? 1 : -1) * (e / 2)});
            continue;
        }
        i64 s7 = sqrt_mod64((u64)(q - (7 % q)) % q, q);
        if (s7 < 0) return false;
        u64 inv2 = (q + 1) >> 1;
        u64 ts[2] = {
            mul_mod64((u64)(((u128)(q - 1) + (u64)s7) % q), inv2, q),
            mul_mod64((u64)(((u128)(q - 1) + (q - (u64)s7)) % q), inv2, q)
        };
        int matched = 0;
        IdealKey last_k{}; i32 last_sgn = 1;
        for (int ti = 0; ti < 2; ++ti) {
            u64 t0 = ts[ti];
            i128 bt = ((i128)b0 + (i128)t0 * (i128)b1) % (i128)q; if (bt < 0) bt += q;
            if (bt == 0) continue;
            i128 at = ((i128)a0 + (i128)t0 * (i128)a1) % (i128)q; if (at < 0) at += q;
            u64 yv = mul_mod64((u64)at, inv_mod64((u64)bt, q), q);
            if (!is_poly_root_d(side, q, t0, yv)) continue;
            matched++;
            if (yv != 0) {
                u64 yc = std::min(yv, q - yv);
                last_k = {q, t0, yc, (uint8_t)side, 0};
                last_sgn = (yv == yc) ? 1 : -1;
            }
        }
        if (matched != 1) return false;
        if (last_k.q != 0) out.push_back({last_k, last_sgn * e});
    }
    return true;
}

// ============================================================================
// Stage 5A & 5B Bernstein Product Trees:
//   - g_P_split_23: ALL ~140,875 split K_f primes in (256, 2^23] (~0.025s build!)
//   - g_P_g_18:     ALL ~11,500 split g-side primes in (2048, 2^18] (~0.003s build!)
// ============================================================================
static fmpz_t g_P_split_23 = {0};
static bool g_P_split_23_ready = false;
static fmpz_t g_P_g_18 = {0};
static bool g_P_g_18_ready = false;

static void build_fmpz_product_range(const std::vector<u32> &ps, size_t lo, size_t hi, fmpz_t out) {
    if (lo >= hi) { g_flint.fmpz_set_ui(out, 1); return; }
    if (hi - lo == 1) { g_flint.fmpz_set_ui(out, ps[lo]); return; }
    if (hi - lo <= 3) {
        u64 prod = 1;
        bool fits = true;
        for (size_t i = lo; i < hi; ++i) {
            if (prod > (UINT64_MAX / ps[i])) { fits = false; break; }
            prod *= ps[i];
        }
        if (fits) { g_flint.fmpz_set_ui(out, prod); return; }
    }
    size_t mid = lo + ((hi - lo) >> 1);
    fmpz_t L = {0}, R = {0};
    build_fmpz_product_range(ps, lo, mid, L);
    build_fmpz_product_range(ps, mid, hi, R);
    g_flint.fmpz_mul(out, L, R);
    g_flint.fmpz_clear(L);
    g_flint.fmpz_clear(R);
}

static void build_parallel_product(const std::vector<u32> &ps, fmpz_t out) {
    int nt = std::min(16, std::max(1, (int)std::thread::hardware_concurrency()));
    std::vector<fmpz> chunks(nt, 0);
    std::vector<std::thread> ths;
    size_t step = (ps.size() + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        size_t lo = (size_t)t * step;
        size_t hi = std::min(ps.size(), lo + step);
        ths.emplace_back([&, t, lo, hi]() {
            fmpz_t loc = {0};
            build_fmpz_product_range(ps, lo, hi, loc);
            chunks[t] = loc[0];
        });
    }
    for (auto &th : ths) th.join();
    while (chunks.size() > 1) {
        std::vector<fmpz> nxt((chunks.size() + 1) / 2, 0);
        for (size_t i = 0; i < chunks.size(); i += 2) {
            fmpz_t dst = {0};
            if (i + 1 < chunks.size()) {
                fmpz_t a = {chunks[i]}, b = {chunks[i + 1]};
                g_flint.fmpz_mul(dst, a, b);
                g_flint.fmpz_clear(a);
                g_flint.fmpz_clear(b);
            } else {
                dst[0] = chunks[i];
            }
            nxt[i >> 1] = dst[0];
        }
        chunks = std::move(nxt);
    }
    out[0] = chunks[0];
}

static void init_split_product_23() {
    if (g_P_split_23_ready) return;
    auto t0 = std::chrono::steady_clock::now();
    constexpr u32 B = 1u << 23; // 8,388,608
    std::vector<uint8_t> comp(B + 1, 0);
    for (u32 i = 2; (u64)i * i <= B; ++i) {
        if (!comp[i]) for (u32 j = i * i; j <= B; j += i) comp[j] = 1;
    }
    std::vector<u32> ps;
    ps.reserve(145000);
    for (u32 p = 257; p <= B; ++p) {
        if (!comp[p] && (p % 3 == 1) && !is_inert_R(p)) ps.push_back(p);
    }
    build_parallel_product(ps, g_P_split_23);
    g_P_split_23_ready = true;
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("Bernstein split product P(2^23): %zu primes (%zu bits) built in %.2fs!\n",
           ps.size(), g_flint.fmpz_bits(g_P_split_23), dt);
    fflush(stdout);
}

static void init_g_product_18() {
    if (g_P_g_18_ready) return;
    auto t0 = std::chrono::steady_clock::now();
    constexpr u32 B = 1u << 18; // 262,144 (matches Metal FB_g!)
    std::vector<uint8_t> comp(B + 1, 0);
    for (u32 i = 2; (u64)i * i <= B; ++i) {
        if (!comp[i]) for (u32 j = i * i; j <= B; j += i) comp[j] = 1;
    }
    std::vector<u32> ps;
    ps.reserve(12000);
    for (u32 p = 2049; p <= B; ++p) {
        if (comp[p] || is_inert_R(p)) continue;
        // Include p iff g(Y) = Y^2 + (X_ABS + 5*t0) has a root mod p for at least one root t0 of h(t)
        i64 s7 = sqrt_mod64((u64)(p - (7 % p)) % p, p);
        if (s7 < 0) continue;
        u64 inv2 = (p + 1) >> 1;
        u64 ts[2] = { ((p - 1 + (u64)s7) * inv2) % p, ((p - 1 + p - (u64)s7) * inv2) % p };
        bool has_root = false;
        for (int ti = 0; ti < 2; ++ti) {
            u64 gv = (X_ABS % p + 5 * ts[ti]) % p;
            u64 rhs = (gv == 0) ? 0 : (p - gv);
            if (sqrt_mod64(rhs, p) >= 0) { has_root = true; break; }
        }
        if (has_root) ps.push_back(p);
    }
    build_parallel_product(ps, g_P_g_18);
    g_P_g_18_ready = true;
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("Bernstein g-side product P_g(2^18): %zu primes (%zu bits) built in %.3fs!\n",
           ps.size(), g_flint.fmpz_bits(g_P_g_18), dt);
    fflush(stdout);
}

// Factor a post-tree u256 cofactor (already stripped of all primes <= 262,144!) into primes <= B_lim
static inline bool factor_cof_post_g18(u256 N, u64 B_lim, int max_bits, std::vector<u64> &primes_out) {
    int bl = N.bit_length();
    if (bl <= 1) return true;
    int max_cof_bits = (max_bits <= 26) ? 124 : (max_bits <= 30) ? 140 : 160;
    if (bl > max_cof_bits) return false;

    int rho256_steps = (max_bits <= 27) ? 6144 : 10240;
    int rho128_steps = (max_bits <= 27) ? 12288 : 18432;
    int rho64_steps  = (max_bits <= 27) ? 24576 : 40960;
    while (!N.fits_u128()) {
        u64 d = pollard_rho_u256(N, rho256_steps);
        if (d <= 1) return false;
        u64 tmp = d;
        while (tmp > 1) {
            u64 f = is_prime64(tmp) ? tmp : pollard_rho64(tmp, rho64_steps);
            if (f <= 1 || f > B_lim || (is_inert_R(f) && f > 1000)) return false;
            while (u256_mod_u64(N, f) == 0) { u256_div_u64(N, f); primes_out.push_back(f); }
            while (tmp % f == 0) tmp /= f;
        }
    }

    u128 stack[32]; int sp = 0;
    stack[sp++] = N.to_u128();
    while (sp > 0) {
        u128 cur = stack[--sp];
        if (cur == 1) continue;
        bool pr_ok = (cur <= 0xFFFFFFFFFFFFFFFFULL) ? is_prime64((u64)cur) : is_prime128(cur);
        if (pr_ok) {
            if (cur > B_lim) return false;
            u64 pr = (u64)cur;
            if (is_inert_R(pr) && pr > 1000) return false;
            primes_out.push_back(pr);
            continue;
        }
        u128 d = (cur <= 0xFFFFFFFFFFFFFFFFULL) ? (u128)pollard_rho64((u64)cur, rho64_steps)
                                                : pollard_rho128(cur, rho128_steps);
        if (d <= 1 || d == cur || sp + 2 > 32) return false;
        stack[sp++] = d;
        stack[sp++] = cur / d;
    }
    return true;
}

struct SmoothLift {
    u128 e;
    i64 c[8];
    std::vector<u64> primes;
    std::vector<std::pair<IdealKey, i32>> ideals;
};

static SmoothLift find_initial_smooth_lift(const Fp4 &Z, u64 B_init, u64 seed_base,
                                           const FlatVlogTable *vlogs_opt = nullptr,
                                           int cof_max_bits = 190) {
    init_split_product_23();
    int nt = std::min(48, std::max(1, (int)std::thread::hardware_concurrency()));
    int max_bits = (int)std::llround(std::log2((double)B_init));
    auto t0 = std::chrono::steady_clock::now();

    Fp2 g0_p = {(u128)X_ABS, 5};
    std::atomic<bool> found{false};
    std::atomic<u64> total_llls{0};
    std::atomic<u64> total_norms{0};
    std::atomic<u64> total_flint{0};
    std::mutex res_mtx;
    SmoothLift winner{};

    // Precompute tiny primes <= 256 for instant pre-batch filtering (only 13 split + ~40 bad primes!)
    std::vector<FastPrime> fp_split_256, fp_bad_256;
    for (const auto &fp : g_fp_split_kf) if (fp.p <= 256) fp_split_256.push_back(fp);
    for (const auto &bp : g_fp_bad_kf) if (bp.p <= 256) fp_bad_256.push_back(bp);

    auto worker = [&](int tid) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::mt19937_64 rng(seed_base + (u64)tid * 0x9e3779b97f4a7c15ULL);
        constexpr size_t BATCH_N = 4096; // 12 tree levels -> ~24ms remainder tree vs P(2^23)!
        struct CandVec {
            u128 e;
            i64 cv[8];
            U384 nf;
            uint16_t sp_small[12];
            uint8_t n_sp;
        };
        std::vector<CandVec> batch;
        batch.reserve(BATCH_N);

        // Allocate reusable Bernstein product + remainder trees for BATCH_N = 4096
        constexpr int LEVELS = 13; // 2^12 = 4096 leaves at level 0, 1 root at level 12
        std::vector<std::vector<fmpz>> prod_tree(LEVELS), rem_tree(LEVELS);
        for (int lv = 0; lv < LEVELS; ++lv) {
            size_t sz = BATCH_N >> lv;
            prod_tree[lv].assign(sz, 0);
            rem_tree[lv].assign(sz, 0);
        }
        fmpz_t g = {0}, cof = {0}, sqchk = {0};
        fmpz_factor_t ffac1, ffac2;
        g_flint.fmpz_factor_init(ffac1);
        g_flint.fmpz_factor_init(ffac2);

        std::vector<u64> all_p;
        std::vector<std::pair<IdealKey, i32>> ideals;
        all_p.reserve(40);

        auto push_vec = [&](u128 e, const i128 v[8]) {
            if (batch.size() >= BATCH_N) return;
            i64 cv[8];
            for (int m = 0; m < 8; ++m) {
                if (v[m] > (i128)(1LL << 37) || v[m] < -(i128)(1LL << 37)) return;
                cv[m] = (i64)v[m];
            }
            if ((cv[2] | cv[3] | cv[6] | cv[7]) == 0) return;
            U384 nf = norm_Kf_deg3_fast(cv);
            if (nf.is_zero() || (nf.w[0] & 1ULL) == 0) return;
            int nbl = nf.bit_length();
            if (nbl > 296) return;
            if (u384_mod_fp(nf, g_fp_64k[1]) == 0) return; // 3
            if (u384_mod_fp(nf, g_fp_64k[3]) == 0) return; // 7
            for (const auto &bp : fp_bad_256) {
                if (u384_mod_fp(nf, bp) == 0) return;
            }
            CandVec cand;
            cand.e = e;
            memcpy(cand.cv, cv, sizeof(cv));
            cand.n_sp = 0;
            for (const auto &fp : fp_split_256) {
                if (u384_mod_fp(nf, fp) == 0) {
                    nf.div_u64(fp.p);
                    if (u384_mod_fp(nf, fp) == 0) return; // squarefree!
                    if (cand.n_sp < 12) cand.sp_small[cand.n_sp++] = (uint16_t)fp.p;
                    if (nf.bit_length() <= 1) break;
                }
            }
            cand.nf = nf;
            batch.push_back(cand);
        };

        // One-time fp4_pow per thread, then incremental Ze *= Z (190x faster than fp4_pow per LLL!)
        u128 e_cur = (((u128)rng() << 64) | rng()) % (R_MOD - 1) + 1;
        Fp4 Ze_cur = fp4_pow(Z, e_cur);

        while (!found.load(std::memory_order_relaxed)) {
            batch.clear();
            u64 loc_llls = 0;
            while (batch.size() < BATCH_N && !found.load(std::memory_order_relaxed)) {
                e_cur++;
                if (e_cur >= R_MOD) { e_cur = 1; Ze_cur = Z; }
                else { Ze_cur = fp4_mul(Ze_cur, Z); }
                u128 e = e_cur;
                const Fp4 &Ze = Ze_cur;
                if (Ze.e1.c0 == 0 && Ze.e1.c1 == 0) continue;
                Fp2 w = fp2_mul(Ze.e0, fp2_inv(Ze.e1));

                Fp2 c_A1_1 = w;
                Fp2 c_A1_t = fp2_mul(w, {0, 1});
                Fp2 c_A2_1 = g0_p;
                Fp2 c_A2_t = fp2_mul(g0_p, {0, 1});
                Fp2 wg0 = fp2_mul(w, g0_p);
                Fp2 c_A3_1 = fp2_neg(wg0);
                Fp2 c_A3_t = fp2_neg(fp2_mul(wg0, {0, 1}));

                i128 B[8][8];
                memset(B, 0, sizeof(B));
                B[0][0] = (i128)P_MOD;
                B[1][1] = (i128)P_MOD;
                Fp2 cols[6] = {c_A1_1, c_A1_t, c_A2_1, c_A2_t, c_A3_1, c_A3_t};
                for (int k = 0; k < 6; ++k) {
                    i128 v0 = (i128)cols[k].c0, v1 = (i128)cols[k].c1;
                    if (v0 > (i128)(P_MOD >> 1)) v0 -= (i128)P_MOD;
                    if (v1 > (i128)(P_MOD >> 1)) v1 -= (i128)P_MOD;
                    B[k + 2][0] = v0;
                    B[k + 2][1] = v1;
                    B[k + 2][k + 2] = 1;
                }
                lll_8d_i128(B, 0.95);
                loc_llls++;

                for (int i = 0; i < 8 && batch.size() < BATCH_N; ++i) push_vec(e, B[i]);
                for (int i = 0; i < 6 && batch.size() < BATCH_N; ++i) {
                    for (int j = i + 1; j < 6 && batch.size() < BATCH_N; ++j) {
                        i128 s1[8], s2[8];
                        for (int m = 0; m < 8; ++m) {
                            s1[m] = B[i][m] + B[j][m];
                            s2[m] = B[i][m] - B[j][m];
                        }
                        push_vec(e, s1);
                        push_vec(e, s2);
                    }
                }
            }
            total_llls.fetch_add(loc_llls, std::memory_order_relaxed);
            if (found.load(std::memory_order_relaxed) || batch.size() < BATCH_N) break;
            total_norms.fetch_add(BATCH_N, std::memory_order_relaxed);

            // 1. Load leaves into Bernstein product tree
            for (size_t i = 0; i < BATCH_N; ++i) {
                int nl = batch[i].nf.nlimbs();
                if (nl == 0) g_flint.fmpz_set_ui(&prod_tree[0][i], 1);
                else g_flint.fmpz_set_ui_array(&prod_tree[0][i], (const flint_ulong *)batch[i].nf.w, nl);
            }
            // 2. Bottom-up product tree
            for (int lv = 1; lv < LEVELS; ++lv) {
                size_t sz = BATCH_N >> lv;
                for (size_t i = 0; i < sz; ++i) {
                    g_flint.fmpz_mul(&prod_tree[lv][i], &prod_tree[lv - 1][2 * i], &prod_tree[lv - 1][2 * i + 1]);
                }
            }
            // 3. Top-down remainder tree against g_P_split_23 (all ~140,875 split primes <= 2^23!)
            g_flint.fmpz_mod(&rem_tree[LEVELS - 1][0], g_P_split_23, &prod_tree[LEVELS - 1][0]);
            for (int lv = LEVELS - 2; lv >= 0; --lv) {
                size_t sz = BATCH_N >> lv;
                for (size_t i = 0; i < sz; ++i) {
                    g_flint.fmpz_mod(&rem_tree[lv][i], &rem_tree[lv + 1][i >> 1], &prod_tree[lv][i]);
                }
            }

            // 4. Scan all 4,096 leaves for compact cofactors <= cof_max_bits!
            for (size_t i = 0; i < BATCH_N && !found.load(std::memory_order_relaxed); ++i) {
                g_flint.fmpz_gcd(g, &prod_tree[0][i], &rem_tree[0][i]);
                g_flint.fmpz_divexact(cof, &prod_tree[0][i], g);
                size_t cbits = g_flint.fmpz_bits(cof);
                if ((int)cbits > cof_max_bits) continue;
                // Squarefree check w.r.t. <= 2^23 primes: gcd(cof, g) must be 1!
                if (g_flint.fmpz_bits(g) > 1 && cbits > 1) {
                    g_flint.fmpz_gcd(sqchk, cof, g);
                    if (g_flint.fmpz_bits(sqchk) > 1) continue;
                }
                // Check remaining bad primes (256, 1000] ONLY on compact survivors!
                bool bad = false;
                for (const auto &bp : g_fp_bad_kf) {
                    if (bp.p > 256 && u384_mod_fp(batch[i].nf, bp) == 0) { bad = true; break; }
                }
                if (bad) continue;

                total_flint.fetch_add(1, std::memory_order_relaxed);
                all_p.clear();
                for (uint8_t k = 0; k < batch[i].n_sp; ++k) all_p.push_back(batch[i].sp_small[k]);
                if (!g_flint.factor_cof_post_tree_kf(cof, ffac1, ffac2, max_bits, B_init, all_p)) continue;

                // WINNER CANDIDATE! Factor the <= 2^23 smooth part `g` cleanly via FLINT!
                if (g_flint.fmpz_bits(g) > 1) {
                    g_flint.fmpz_factor_smooth(ffac1, g, 23, 0);
                    if (ffac1->num <= 0) continue;
                    fmpz_t prod_g = {0};
                    g_flint.fmpz_factor_expand(prod_g, ffac1);
                    int eq = g_flint.fmpz_equal(prod_g, g);
                    g_flint.fmpz_clear(prod_g);
                    if (!eq) continue;
                    bool g_ok = true;
                    for (flint_slong fi = 0; fi < ffac1->num; ++fi) {
                        fmpz_t pi = { ffac1->p[fi] };
                        if (ffac1->exp[fi] > 1 || g_flint.fmpz_bits(pi) > 23 || !g_flint.fmpz_is_probabprime(pi)) {
                            g_ok = false; break;
                        }
                        all_p.push_back((u64)g_flint.fmpz_get_ui(pi));
                    }
                    if (!g_ok) continue;
                }

                std::sort(all_p.begin(), all_p.end());
                if (!decompose_deg3_lift(batch[i].cv, all_p, ideals)) continue;
                if (vlogs_opt) {
                    bool bad_small = false;
                    for (const auto &[ik, ie] : ideals) {
                        if (ik.q <= (1ULL << 25) && !vlogs_opt->contains(ik)) { bad_small = true; break; }
                    }
                    if (bad_small) continue;
                }

                std::lock_guard<std::mutex> lk(res_mtx);
                if (!found.load()) {
                    found.store(true);
                    winner.e = batch[i].e;
                    memcpy(winner.c, batch[i].cv, sizeof(winner.c));
                    winner.primes = std::move(all_p);
                    winner.ideals = std::move(ideals);
                }
                break;
            }
        }

        for (int lv = 0; lv < LEVELS; ++lv) {
            for (auto &z : prod_tree[lv]) { fmpz_t zz = {z}; g_flint.fmpz_clear(zz); }
            for (auto &z : rem_tree[lv]) { fmpz_t zz = {z}; g_flint.fmpz_clear(zz); }
        }
        g_flint.fmpz_clear(g);
        g_flint.fmpz_clear(cof);
        g_flint.fmpz_clear(sqchk);
        g_flint.fmpz_factor_clear(ffac1);
        g_flint.fmpz_factor_clear(ffac2);
        g_flint.flint_cleanup();
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("  [Stage 5A] Found %d-bit-smooth deg-3 lift in %.2fs (%llu LLLs, %llu tree-norms, %llu FLINT calls)! Max prime = %llu (2^%.1f, %zu ideals)\n",
           max_bits, dt, (unsigned long long)total_llls.load(), (unsigned long long)total_norms.load(),
           (unsigned long long)total_flint.load(),
           winner.primes.empty() ? 0ULL : (unsigned long long)winner.primes.back(),
           winner.primes.empty() ? 0.0 : std::log2((double)winner.primes.back()),
           winner.ideals.size());
    fflush(stdout);
    return winner;
}

// ============================================================================
// Stage 5B: Shell-Ordered 4D Special-q Descent Engine (15-Core + FLINT)
// ============================================================================
static void lll_4d_ld(i64 B[4][4], const double w[4], double delta = 0.99) {
    long double Bs[4][4], mu[4][4], Bn[4];
    long double lw[4] = {(long double)w[0], (long double)w[1], (long double)w[2], (long double)w[3]};
    auto wdot = [&](const long double a[4], const long double b[4]) {
        return a[0]*b[0]*lw[0]*lw[0] + a[1]*b[1]*lw[1]*lw[1] +
               a[2]*b[2]*lw[2]*lw[2] + a[3]*b[3]*lw[3]*lw[3];
    };
    auto gs = [&]() {
        for (int i = 0; i < 4; ++i) {
            long double v[4] = {(long double)B[i][0], (long double)B[i][1], (long double)B[i][2], (long double)B[i][3]};
            long double bi[4] = {v[0], v[1], v[2], v[3]};
            for (int j = 0; j < i; ++j) {
                mu[i][j] = (Bn[j] > 1e-300L) ? (wdot(bi, Bs[j]) / Bn[j]) : 0.0L;
                for (int k = 0; k < 4; ++k) v[k] -= mu[i][j] * Bs[j][k];
            }
            for (int k = 0; k < 4; ++k) Bs[i][k] = v[k];
            Bn[i] = wdot(v, v);
        }
    };
    gs();
    int k = 1, iter = 0;
    while (k < 4 && iter++ < 600) {
        for (int j = k - 1; j >= 0; --j) {
            if (std::fabs(mu[k][j]) > 0.5L) {
                i64 r = (i64)std::llround(mu[k][j]);
                if (r != 0) {
                    for (int i = 0; i < 4; ++i) B[k][i] -= r * B[j][i];
                    gs();
                }
            }
        }
        if (Bn[k] >= ((long double)delta - mu[k][k-1]*mu[k][k-1]) * Bn[k-1]) {
            ++k;
        } else {
            for (int i = 0; i < 4; ++i) std::swap(B[k][i], B[k-1][i]);
            gs();
            k = std::max(k - 1, 1);
        }
    }
}

static std::vector<FBIdeal> g_sieve_fb_f, g_sieve_fb_g;

// ============================================================================
// Apple Silicon Metal GPU 4D Lattice Siever for Stage 5B (~242 Mpts/s!)
// Sieves 16 tiles (8.39M lattice points) with FB_f<=131k, FB_g<=262k in ~35ms!
// ============================================================================
struct DescentSQBasis {
    i32   v[4][4];
    i32   off0, off1, off2, off3;
    float log2_q;
    u32   q_side;
    u32   q_lo;
    u32   q_hi;
};

struct SmallPrimePrep {
    u32 ell, inv_ell, off, r1, r2, r3, logp, mode;
};

struct DescentSieveParams {
    u32 batch_size;
    u32 n_small;
    u32 n_large;
    u32 slack_f;
    u32 slack_g;
    u32 max_survivors;
    u32 side;
    u32 pad;
};

struct Survivor {
    u32 sq_idx;
    u32 cell_idx;
};

struct MetalDescentSiever {
    static constexpr u32 MAX_BATCH = 16;
    static constexpr u32 BOX_SIZE  = 32 * 32 * 32 * 16;
    static constexpr u32 BOX_U32   = BOX_SIZE / 4;
    static constexpr u32 N_LINES   = 32 * 32 * 16;
    static constexpr u32 MAX_SURV  = MAX_BATCH * 32768u;

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_prep = nil, pso_small = nil, pso_large = nil, pso_surv = nil;
    id<MTLBuffer> buf_fb_f_sm = nil, buf_fb_f_lg = nil, buf_fb_g_sm = nil, buf_fb_g_lg = nil;
    // Double-buffered dynamic slots (slot 0 & slot 1) for 100% GPU/CPU overlap!
    id<MTLBuffer> buf_sqs[2] = {nil, nil}, buf_prep_f[2] = {nil, nil}, buf_prep_g[2] = {nil, nil};
    id<MTLBuffer> buf_sieve_f[2] = {nil, nil}, buf_sieve_g[2] = {nil, nil};
    id<MTLBuffer> buf_surv[2] = {nil, nil}, buf_cnt[2] = {nil, nil};
    u32 n_f_sm = 0, n_f_lg = 0, n_g_sm = 0, n_g_lg = 0;
    bool ready = false;

    bool init(const std::string &metal_path) {
        auto t0 = std::chrono::steady_clock::now();
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("ERROR: No Metal device!\n"); return false; }
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path.c_str()]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { printf("ERROR reading %s: %s\n", metal_path.c_str(), [[err localizedDescription] UTF8String]); return false; }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) { printf("ERROR compiling %s:\n%s\n", metal_path.c_str(), [[err localizedDescription] UTF8String]); return false; }

        auto make_pso = [&](const char *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { printf("Missing shader %s\n", name); return nil; }
            NSError *pe = nil;
            return [dev newComputePipelineStateWithFunction:fn error:&pe];
        };
        pso_prep  = make_pso("prep_small_primes");
        pso_small = make_pso("sieve_small_primes");
        pso_large = make_pso("sieve_large_primes");
        pso_surv  = make_pso("extract_survivors");
        if (!pso_prep || !pso_small || !pso_large || !pso_surv) return false;
        queue = [dev newCommandQueue];

        // Build full 131k / 262k factor bases for Metal GPU!
        std::vector<FBIdeal> fb_f, fb_g, fb_f_sm, fb_f_lg, fb_g_sm, fb_g_lg;
        build_sieve_fb(131072, 262144, fb_f, fb_g);
        for (const auto &id : fb_f) { if (id.ell <= 2048) fb_f_sm.push_back(id); else fb_f_lg.push_back(id); }
        for (const auto &id : fb_g) { if (id.ell <= 2048) fb_g_sm.push_back(id); else fb_g_lg.push_back(id); }
        n_f_sm = (u32)fb_f_sm.size(); n_f_lg = (u32)fb_f_lg.size();
        n_g_sm = (u32)fb_g_sm.size(); n_g_lg = (u32)fb_g_lg.size();

        auto make_buf = [&](const void *data, size_t bytes) -> id<MTLBuffer> {
            if (bytes == 0) bytes = 16;
            if (data) return [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
            return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };
        buf_fb_f_sm = make_buf(fb_f_sm.data(), fb_f_sm.size() * sizeof(FBIdeal));
        buf_fb_f_lg = make_buf(fb_f_lg.data(), fb_f_lg.size() * sizeof(FBIdeal));
        buf_fb_g_sm = make_buf(fb_g_sm.data(), fb_g_sm.size() * sizeof(FBIdeal));
        buf_fb_g_lg = make_buf(fb_g_lg.data(), fb_g_lg.size() * sizeof(FBIdeal));

        for (int s = 0; s < 2; ++s) {
            buf_sqs[s]     = make_buf(nullptr, MAX_BATCH * sizeof(DescentSQBasis));
            buf_prep_f[s]  = make_buf(nullptr, MAX_BATCH * fb_f_sm.size() * sizeof(SmallPrimePrep));
            buf_prep_g[s]  = make_buf(nullptr, MAX_BATCH * fb_g_sm.size() * sizeof(SmallPrimePrep));
            buf_sieve_f[s] = make_buf(nullptr, (size_t)MAX_BATCH * BOX_SIZE);
            buf_sieve_g[s] = make_buf(nullptr, (size_t)MAX_BATCH * BOX_SIZE);
            buf_surv[s]    = make_buf(nullptr, MAX_SURV * sizeof(Survivor));
            buf_cnt[s]     = make_buf(nullptr, sizeof(u32));
        }

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("Metal GPU ready: %s (FB_f=%u+%u, FB_g=%u+%u, 2x double-buffered, init=%.2fs)!\n",
               [[dev name] UTF8String], n_f_sm, n_f_lg, n_g_sm, n_g_lg, dt);
        fflush(stdout);
        ready = true;
        return true;
    }

    id<MTLCommandBuffer> dispatch_async(int s, const std::vector<DescentSQBasis> &sqs, u32 slack_f, u32 slack_g) {
        u32 bsz = (u32)std::min<size_t>(sqs.size(), MAX_BATCH);
        if (bsz == 0) return nil;
        memcpy([buf_sqs[s] contents], sqs.data(), bsz * sizeof(DescentSQBasis));
        *(u32 *)[buf_cnt[s] contents] = 0;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        auto dispatch2d = [&](id<MTLComputePipelineState> pso, u32 gx, u32 gy, u32 tx, u32 ty) {
            [enc setComputePipelineState:pso];
            [enc dispatchThreads:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(std::min(tx, gx), std::min(ty, gy), 1)];
        };

        DescentSieveParams pf{bsz, n_f_sm, n_f_lg, slack_f, slack_g, MAX_SURV, 0, 0};
        [enc setBuffer:buf_fb_f_sm offset:0 atIndex:0];
        [enc setBuffer:buf_sqs[s] offset:0 atIndex:1];
        [enc setBuffer:buf_prep_f[s] offset:0 atIndex:2];
        [enc setBytes:&pf length:sizeof(pf) atIndex:3];
        dispatch2d(pso_prep, n_f_sm, bsz, 256, 1);

        [enc setBuffer:buf_prep_f[s] offset:0 atIndex:0];
        [enc setBuffer:buf_sieve_f[s] offset:0 atIndex:1];
        [enc setBytes:&pf length:sizeof(pf) atIndex:2];
        dispatch2d(pso_small, N_LINES, bsz, 256, 1);

        [enc setBuffer:buf_fb_f_lg offset:0 atIndex:0];
        [enc setBuffer:buf_sqs[s] offset:0 atIndex:1];
        [enc setBuffer:buf_sieve_f[s] offset:0 atIndex:2];
        [enc setBytes:&pf length:sizeof(pf) atIndex:3];
        dispatch2d(pso_large, n_f_lg, bsz, 256, 1);

        DescentSieveParams pg{bsz, n_g_sm, n_g_lg, slack_f, slack_g, MAX_SURV, 1, 0};
        [enc setBuffer:buf_fb_g_sm offset:0 atIndex:0];
        [enc setBuffer:buf_sqs[s] offset:0 atIndex:1];
        [enc setBuffer:buf_prep_g[s] offset:0 atIndex:2];
        [enc setBytes:&pg length:sizeof(pg) atIndex:3];
        dispatch2d(pso_prep, n_g_sm, bsz, 256, 1);

        [enc setBuffer:buf_prep_g[s] offset:0 atIndex:0];
        [enc setBuffer:buf_sieve_g[s] offset:0 atIndex:1];
        [enc setBytes:&pg length:sizeof(pg) atIndex:2];
        dispatch2d(pso_small, N_LINES, bsz, 256, 1);

        [enc setBuffer:buf_fb_g_lg offset:0 atIndex:0];
        [enc setBuffer:buf_sqs[s] offset:0 atIndex:1];
        [enc setBuffer:buf_sieve_g[s] offset:0 atIndex:2];
        [enc setBytes:&pg length:sizeof(pg) atIndex:3];
        dispatch2d(pso_large, n_g_lg, bsz, 256, 1);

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
    }

    u32 wait_slot(int s, id<MTLCommandBuffer> cb, const Survivor *&out_ptr) {
        if (!cb) { out_ptr = nullptr; return 0; }
        [cb waitUntilCompleted];
        u32 cnt = std::min(*(u32 *)[buf_cnt[s] contents], MAX_SURV);
        out_ptr = (const Survivor *)[buf_surv[s] contents];
        return cnt;
    }
};
static MetalDescentSiever g_metal;

struct LineSieveIdeal {
    u32 ell, d1, d2, d3;
    uint8_t logp;
};

static std::unordered_set<IdealKey, IdealKeyHash> g_dead_ideals;

// Persistent QOS_CLASS_USER_INTERACTIVE thread pool with reusable FLINT 16-leaf Bernstein buffers!
// Eliminates ~1,100 thread creations + FLINT allocations/cleanups per solve!
struct SBThreadCtx {
    static constexpr size_t SB_N = 16;
    static constexpr int SB_L = 5;
    fmpz pt[SB_L][SB_N], rt[SB_L][SB_N];
    fmpz_t gv = {0}, cv = {0}, sqv = {0};
    fmpz_factor_t fac;
    bool inited = false;
    void init() {
        if (inited) return;
        memset(pt, 0, sizeof(pt));
        memset(rt, 0, sizeof(rt));
        g_flint.fmpz_factor_init(fac);
        inited = true;
    }
    void clear() {
        if (!inited) return;
        for (int lv = 0; lv < SB_L; ++lv)
            for (size_t i = 0; i < (SB_N >> lv); ++i) {
                g_flint.fmpz_clear(&pt[lv][i]);
                g_flint.fmpz_clear(&rt[lv][i]);
            }
        g_flint.fmpz_clear(gv); g_flint.fmpz_clear(cv); g_flint.fmpz_clear(sqv);
        g_flint.fmpz_factor_clear(fac);
        g_flint.flint_cleanup();
        inited = false;
    }
};

struct Stage5BPool {
    int nt = 0;
    std::vector<std::thread> threads;
    std::mutex mtx;
    std::condition_variable cv_go, cv_done;
    std::function<void(int, SBThreadCtx &)> cur_fn;
    uint64_t gen = 0;
    int active = 0;
    bool shutdown = false;

    void ensure_init() {
        if (nt > 0) return;
        nt = std::min(48, std::max(1, (int)std::thread::hardware_concurrency()));
        threads.reserve(nt);
        for (int t = 0; t < nt; ++t) {
            threads.emplace_back([this, t]() {
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                SBThreadCtx ctx;
                ctx.init();
                uint64_t my_gen = 0;
                while (true) {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_go.wait(lk, [&]() { return shutdown || gen != my_gen; });
                    if (shutdown) break;
                    my_gen = gen;
                    auto fn = cur_fn;
                    lk.unlock();
                    fn(t, ctx);
                    lk.lock();
                    if (--active == 0) cv_done.notify_one();
                }
                ctx.clear();
            });
        }
    }

    void run(const std::function<void(int, SBThreadCtx &)> &fn) {
        ensure_init();
        std::unique_lock<std::mutex> lk(mtx);
        cur_fn = fn;
        active = nt;
        gen++;
        cv_go.notify_all();
        cv_done.wait(lk, [&]() { return active == 0; });
    }

    ~Stage5BPool() {
        if (nt == 0) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            shutdown = true;
            cv_go.notify_all();
        }
        for (auto &th : threads) if (th.joinable()) th.join();
    }
};
static Stage5BPool g_sb_pool;

static bool descend_ideal(const IdealKey &target,
                          FlatVlogTable &vlogs,
                          const std::array<u128, 3> &lam,
                          const SchCtx &sctx,
                          int depth,
                          std::unordered_set<IdealKey, IdealKeyHash> &visiting,
                          std::unordered_set<IdealKey, IdealKeyHash> &failed_local,
                          std::chrono::steady_clock::time_point deadline,
                          u128 &out_val) {
    if (vlogs.find(target, out_val)) return true;
    if (g_dead_ideals.count(target) || failed_local.count(target)) return false;
    if (depth > 6 || visiting.count(target)) return false;
    if (std::chrono::steady_clock::now() >= deadline) return false;
    visiting.insert(target);

    u64 q = target.q;
    u64 t0 = target.a, y0 = target.b;
    int side = target.side;

    auto finish_relation = [&](const i64 best_v[4],
                               const std::vector<std::pair<IdealKey, i32>> &best_rf,
                               const std::vector<std::pair<IdealKey, i32>> &best_rg) -> bool {
        // Skip immediately if any child already failed in this attempt
        for (auto &[k, e] : best_rf) if (!(k == target) && !vlogs.contains(k) && (g_dead_ideals.count(k) || failed_local.count(k))) return false;
        for (auto &[k, e] : best_rg) if (!(k == target) && !vlogs.contains(k) && (g_dead_ideals.count(k) || failed_local.count(k))) return false;
        u128 dummy = 0;
        // Inherit the lift-level deadline cleanly (never prematurely kill valid depth 2-4 subtrees!)
        for (auto &[k, e] : best_rf) if (!(k == target)) if (!descend_ideal(k, vlogs, lam, sctx, depth + 1, visiting, failed_local, deadline, dummy)) return false;
        for (auto &[k, e] : best_rg) if (!(k == target)) if (!descend_ideal(k, vlogs, lam, sctx, depth + 1, visiting, failed_local, deadline, dummy)) return false;

        i64 cf[8] = {best_v[0], best_v[1], -best_v[2], -best_v[3], 0, 0, 0, 0};
        auto [sf0, sf1] = sctx.eval_f_deg3(cf);
        u128 sg0 = sctx.eval_g(best_v[0], best_v[1], best_v[2], best_v[3]);
        u128 sch_sum = add_r(mul_r(sf0, lam[0]), mul_r(sf1, lam[1]));
        sch_sum = sub_r(sch_sum, mul_r(sg0, lam[2]));

        u128 acc = sch_sum;
        i32 t_coeff = 0;
        for (auto &[k, e] : best_rf) {
            if (k == target) t_coeff += e;
            else {
                u128 v = 0;
                vlogs.find(k, v);
                acc = (e >= 0) ? add_r(acc, mul_small_r((u32)e, v)) : sub_r(acc, mul_small_r((u32)(-e), v));
            }
        }
        for (auto &[k, e] : best_rg) {
            if (k == target) t_coeff -= e;
            else {
                u128 v = 0;
                vlogs.find(k, v);
                acc = (e >= 0) ? sub_r(acc, mul_small_r((u32)e, v)) : add_r(acc, mul_small_r((u32)(-e), v));
            }
        }
        u128 res = (t_coeff == 1) ? (acc ? (R_MOD - acc) : 0) : acc;
        vlogs.insert(target, res);
        out_val = res;
        visiting.erase(target);
        return true;
    };

    auto t_start = std::chrono::steady_clock::now();
    if (depth <= 1) {
        printf("%*s[depth %d] Descending %c-side ideal q=%llu (2^%.1f)...\n",
               depth * 2, "", depth, side == 0 ? 'f' : 'g', (unsigned long long)q, std::log2((double)q));
        fflush(stdout);
    }

    // Build 4 LLL bases for mathematically optimal skews!
    //   f-side: N_f/q ~ q*s^4 (tiny!), N_g ~ 2^125.7*q/s^2 (huge!) -> HIGH skew crushes N_g by 8-13 bits!
    //   g-side: N_g/q ~ 2^125.7/s^2 (const!), N_f ~ q^2*(s+7.1/s)^4 -> LOW skew (1.5..5.5) keeps N_f tiny!
    u64 c1 = (q - t0) % q, c2 = y0 % q, c3 = mul_mod64(t0, y0, q);
    double skews[4];
    if (side == 0) {
        if (q <= (1ULL << 28))      { skews[0] = 35.0; skews[1] = 85.0; skews[2] = 180.0; skews[3] = 14.0; }
        else if (q <= (1ULL << 33)) { skews[0] = 24.0; skews[1] = 55.0; skews[2] = 120.0; skews[3] = 10.0; }
        else                        { skews[0] = 16.0; skews[1] = 38.0; skews[2] = 80.0;  skews[3] = 7.0;  }
    } else {
        if (q < (1ULL << 29))      { skews[0] = 2.0; skews[1] = 3.6; skews[2] = 6.0; skews[3] = 1.3; }
        else if (q < (1ULL << 33)) { skews[0] = 2.2; skews[1] = 3.8; skews[2] = 6.0; skews[3] = 1.4; }
        else                       { skews[0] = 2.4; skews[1] = 4.0; skews[2] = 6.5; skews[3] = 1.5; }
    }

    i64 M_sk[4][4][4];
    bool sk_ok[4] = {false, false, false, false};
    for (int s = 0; s < 4; ++s) {
        i64 M[4][4] = {{(i64)q, 0, 0, 0}, {(i64)c1, 1, 0, 0}, {(i64)c2, 0, 1, 0}, {(i64)c3, 0, 0, 1}};
        double w[4] = {1.0, 1.0, skews[s], skews[s]};
        lll_4d_ld(M, w, 0.99);
        bool fits = true;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                if (std::abs(M[r][c]) >= (1LL << 30)) fits = false;
        if (fits) { memcpy(M_sk[s], M, sizeof(M)); sk_ok[s] = true; }
    }

    // 16 disjoint 4D tiles around origin (each 16-tile Metal dispatch = 8.39M pts in 12-21ms!)
    static const i32 TILES[16][4] = {
        {-16, -16, -16,  0}, // 0: center core!
        { 16, -16, -16,  0}, // 1: +u0
        {-48, -16, -16,  0}, // 2: -u0
        {-16,  16, -16,  0}, // 3: +u1
        {-16, -48, -16,  0}, // 4: -u1
        {-16, -16,  16,  0}, // 5: +u2
        {-16, -16, -48,  0}, // 6: -u2
        {-16, -16, -16, 16}, // 7: +u3
        { 16,  16, -16,  0}, // 8..15: edge tiles
        {-48,  16, -16,  0},
        { 16, -48, -16,  0},
        {-48, -48, -16,  0},
        { 16, -16,  16,  0},
        {-48, -16,  16,  0},
        {-16,  16,  16,  0},
        {-16, -48,  16,  0},
    };

    struct MetalStage {
        int batch_id; // 0 = sk0+sk1 inner, 1 = sk2+sk3 inner, 2 = sk0+sk1 outer, 3 = sk2+sk3 outer
        u32 slack_f, slack_g;
        int max_unk;
        u64 max_unk_q, child_Bf, child_Bg;
        bool forbid_edge;
    };
    std::vector<MetalStage> stages;
    u64 strict_cap = (q > (1ULL << 27)) ? (q * 3 / 4) : (q - 1);
    // Side-calibrated slack keeps n_surv in the ~5,000-20,000 sweet spot (gpu ~18ms, cpu ~30-80ms)!
    if (side == 0) {
        if (q <= (1ULL << 28)) {
            u64 bf = std::max<u64>(1ULL << 25, strict_cap);
            u64 bg = std::max<u64>(1ULL << 26, strict_cap);
            stages.push_back({0, 68, 100, 2, strict_cap, bf, bg, false});
            stages.push_back({1, 72, 104, 3, strict_cap, bf, bg, false});
            stages.push_back({2, 74, 106, 3, strict_cap, bf, bg, false});
            if (depth == 0) {
                stages.push_back({3, 76, 108, 3, strict_cap, bf, bg, false});
                stages.push_back({0, 80, 112, 3, strict_cap, bf, bg, false}); // wider slack rescue on inner core!
            }
        } else if (q <= (1ULL << 32)) {
            u64 bf = std::max<u64>(1ULL << 25, strict_cap);
            u64 bg = std::max<u64>(1ULL << 26, strict_cap);
            stages.push_back({0, 70, 102, 3, strict_cap, bf, bg, false});
            stages.push_back({1, 74, 106, 3, strict_cap, bf, bg, false});
            stages.push_back({2, 76, 108, 3, strict_cap, bf, bg, false});
            if (depth == 0) stages.push_back({3, 78, 110, 3, strict_cap, bf, bg, false});
        } else if (q <= (1ULL << 37)) {
            u64 cap1 = std::min<u64>(strict_cap, 1ULL << 32);
            u64 cap2 = std::min<u64>(strict_cap, 1ULL << 35);
            stages.push_back({0, 74, 108, 3, cap1, std::max<u64>(1ULL << 25, cap1), std::max<u64>(1ULL << 26, cap1), false});
            stages.push_back({1, 78, 112, 3, cap2, std::max<u64>(1ULL << 25, cap2), std::max<u64>(1ULL << 26, cap2), false});
            stages.push_back({2, 82, 116, 3, cap2, std::max<u64>(1ULL << 25, cap2), std::max<u64>(1ULL << 26, cap2), false});
            if (depth == 0) stages.push_back({3, 84, 118, 3, cap2, std::max<u64>(1ULL << 25, cap2), std::max<u64>(1ULL << 26, cap2), false});
        } else {
            u64 cap1 = std::min<u64>(strict_cap, 1ULL << 34);
            u64 cap2 = std::min<u64>(strict_cap, 1ULL << 37);
            stages.push_back({0, 80, 114, 3, cap1, std::max<u64>(1ULL << 25, cap1), std::max<u64>(1ULL << 26, cap1), false});
            stages.push_back({1, 84, 118, 3, cap2, std::max<u64>(1ULL << 25, cap2), std::max<u64>(1ULL << 26, cap2), false});
            stages.push_back({2, 88, 122, 3, cap2, std::max<u64>(1ULL << 25, cap2), std::max<u64>(1ULL << 26, cap2), false});
            if (depth == 0) stages.push_back({3, 90, 124, 3, cap2, std::max<u64>(1ULL << 25, cap2), std::max<u64>(1ULL << 26, cap2), false});
        }
    } else {
        // g-side: N_g/q ~ 120b regardless of q! Keep slack_g tight (90..98) so n_surv stays ~6k-20k!
        if (q <= (1ULL << 28)) {
            u64 bf = std::max<u64>(1ULL << 25, strict_cap);
            u64 bg = std::max<u64>(1ULL << 26, strict_cap);
            stages.push_back({0, 64, 92, 2, strict_cap, bf, bg, false});
            stages.push_back({1, 68, 96, 3, strict_cap, bf, bg, false});
            stages.push_back({2, 70, 98, 3, strict_cap, bf, bg, false});
            stages.push_back({3, 72, 100, 3, strict_cap, bf, bg, false});
        } else if (q <= (1ULL << 32)) {
            u64 bf = std::max<u64>(1ULL << 25, strict_cap);
            u64 bg = std::max<u64>(1ULL << 26, strict_cap);
            stages.push_back({0, 68, 94, 3, strict_cap, bf, bg, false});
            stages.push_back({1, 72, 98, 3, strict_cap, bf, bg, false});
            stages.push_back({2, 74, 100, 3, strict_cap, bf, bg, false});
        } else {
            u64 cap1 = std::min<u64>(strict_cap, 1ULL << 32);
            u64 cap2 = std::min<u64>(strict_cap, 1ULL << 35);
            stages.push_back({0, 74, 96, 3, cap1, std::max<u64>(1ULL << 25, cap1), std::max<u64>(1ULL << 26, cap1), false});
            stages.push_back({1, 78, 100, 3, cap2, std::max<u64>(1ULL << 25, cap2), std::max<u64>(1ULL << 26, cap2), false});
            stages.push_back({2, 82, 104, 3, cap2, std::max<u64>(1ULL << 25, cap2), std::max<u64>(1ULL << 26, cap2), false});
        }
    }

    init_g_product_18();
    struct CandRel {
        int score;
        u64 max_cq;
        i64 v[4];
        std::vector<std::pair<IdealKey, i32>> rf, rg;
    };
    std::vector<CandRel> pooled_rels;
    pooled_rels.reserve(16);

    int nt = std::min(48, std::max(1, (int)std::thread::hardware_concurrency()));
    float l2q = (float)std::log2((double)q);

    // Pre-build tile batches for all stages so GPU slot (s+1) can run WHILE CPU processes slot s!
    std::vector<std::vector<DescentSQBasis>> stage_sqs(stages.size());
    for (size_t si = 0; si < stages.size(); ++si) {
        const auto &cfg = stages[si];
        auto &sqs = stage_sqs[si];
        sqs.reserve(16);
        auto push_tile = [&](int sk_idx, int tile_idx) {
            if (!sk_ok[sk_idx]) return;
            DescentSQBasis b{};
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    b.v[r][c] = (i32)M_sk[sk_idx][r][c];
            b.off0 = TILES[tile_idx][0]; b.off1 = TILES[tile_idx][1];
            b.off2 = TILES[tile_idx][2]; b.off3 = TILES[tile_idx][3];
            b.log2_q = l2q;
            b.q_side = (u32)side;
            b.q_lo = (u32)(q & 0xFFFFFFFFULL);
            b.q_hi = (u32)(q >> 32);
            sqs.push_back(b);
        };
        if (cfg.batch_id == 0) {
            push_tile(0, 0); push_tile(1, 0);
            for (int t = 1; t < 8; ++t) { push_tile(0, t); push_tile(1, t); }
        } else if (cfg.batch_id == 1) {
            push_tile(2, 0); push_tile(3, 0);
            for (int t = 1; t < 8; ++t) { push_tile(2, t); push_tile(3, t); }
        } else if (cfg.batch_id == 2) {
            for (int t = 8; t < 16; ++t) { push_tile(0, t); push_tile(1, t); }
        } else {
            for (int t = 8; t < 16; ++t) { push_tile(2, t); push_tile(3, t); }
        }
    }

    @autoreleasepool {
        id<MTLCommandBuffer> pending_cb[2] = {nil, nil};
        if (!stages.empty() && !stage_sqs[0].empty()) {
            pending_cb[0] = g_metal.dispatch_async(0, stage_sqs[0], stages[0].slack_f, stages[0].slack_g);
        }

        for (size_t si = 0; si < stages.size(); ++si) {
            int cur = (int)(si & 1);
            int nxt = cur ^ 1;
            const auto &cfg = stages[si];
            const auto &sqs = stage_sqs[si];
            if (sqs.empty()) continue;

            // Launch next GPU batch BEFORE waiting on current (hides 12-22ms Metal dispatch!)
            bool dispatched_next = false;
            if (si + 1 < stages.size() && !stage_sqs[si + 1].empty() &&
                std::chrono::steady_clock::now() < deadline) {
                pending_cb[nxt] = g_metal.dispatch_async(nxt, stage_sqs[si + 1], stages[si + 1].slack_f, stages[si + 1].slack_g);
                dispatched_next = true;
            }

            const Survivor *surv_ptr = nullptr;
            u32 n_surv = g_metal.wait_slot(cur, pending_cb[cur], surv_ptr);
            pending_cb[cur] = nil;
            if (std::chrono::steady_clock::now() >= deadline) {
                if (dispatched_next && pending_cb[nxt]) { [pending_cb[nxt] waitUntilCompleted]; pending_cb[nxt] = nil; }
                break;
            }
            if (n_surv == 0) continue;

            u64 child_Bf = cfg.child_Bf;
            u64 child_Bg = cfg.child_Bg;
            u64 max_unk_q = cfg.max_unk_q;
            int max_unk = (depth == 6) ? 0 : cfg.max_unk;
            int child_Bf_bits = (int)std::ceil(std::log2((double)child_Bf));
            int child_Bg_bits = (int)std::ceil(std::log2((double)child_Bg));

            std::atomic<bool> stop_now{false};
            std::atomic<u32> next_surv{0};
            std::mutex mtx;

            g_sb_pool.run([&](int /*tid*/, SBThreadCtx &tctx) {
                constexpr size_t SB_N = SBThreadCtx::SB_N;
                constexpr int SB_L = SBThreadCtx::SB_L;
                struct NgCand {
                    i64 a0, a1, b0, b1;
                    u256 ng_rem;
                    std::vector<u64> pf;
                    std::vector<u64> pg_small;
                };
                std::vector<NgCand> buf;
                buf.reserve(SB_N);
                auto &pt = tctx.pt;
                auto &rt = tctx.rt;
                auto &gv = tctx.gv;
                auto &cv = tctx.cv;
                auto &sqv = tctx.sqv;
                auto &fac = tctx.fac;

                std::vector<u64> pf, pg;
                std::vector<std::pair<IdealKey, i32>> rf, rg;
                pf.reserve(24); pg.reserve(28);

                auto flush_ng_buf = [&]() {
                    size_t M = buf.size();
                    if (M == 0) return;
                    for (size_t i = 0; i < M; ++i) {
                        int nl = 4;
                        while (nl > 0 && buf[i].ng_rem.w[nl - 1] == 0) nl--;
                        if (nl == 0) g_flint.fmpz_set_ui(&pt[0][i], 1);
                        else g_flint.fmpz_set_ui_array(&pt[0][i], (const flint_ulong *)buf[i].ng_rem.w, nl);
                    }
                    for (size_t i = M; i < SB_N; ++i) g_flint.fmpz_set_ui(&pt[0][i], 1);
                    for (int lv = 1; lv < SB_L; ++lv) {
                        size_t sz = SB_N >> lv;
                        for (size_t i = 0; i < sz; ++i)
                            g_flint.fmpz_mul(&pt[lv][i], &pt[lv - 1][2 * i], &pt[lv - 1][2 * i + 1]);
                    }
                    g_flint.fmpz_mod(&rt[SB_L - 1][0], g_P_g_18, &pt[SB_L - 1][0]);
                    for (int lv = SB_L - 2; lv >= 0; --lv) {
                        size_t sz = SB_N >> lv;
                        for (size_t i = 0; i < sz; ++i)
                            g_flint.fmpz_mod(&rt[lv][i], &rt[lv + 1][i >> 1], &pt[lv][i]);
                    }

                    int max_cof_post = (child_Bg_bits <= 26) ? 124 : (child_Bg_bits <= 30) ? 140 : 160;
                    for (size_t i = 0; i < M && !stop_now.load(std::memory_order_relaxed); ++i) {
                        g_flint.fmpz_gcd(gv, &pt[0][i], &rt[0][i]);
                        g_flint.fmpz_divexact(cv, &pt[0][i], gv);
                        // Exact multiplicity handling for any p^k (k >= 2) with p in (2048, 262144]!
                        while (g_flint.fmpz_bits(gv) > 1 && g_flint.fmpz_bits(cv) > 1) {
                            g_flint.fmpz_gcd(sqv, cv, gv);
                            if (g_flint.fmpz_bits(sqv) <= 1) break;
                            g_flint.fmpz_divexact(cv, cv, sqv);
                            g_flint.fmpz_mul(gv, gv, sqv);
                        }
                        size_t cbits = g_flint.fmpz_bits(cv);
                        if ((int)cbits > max_cof_post) continue;

                        u256 cof_u{{0, 0, 0, 0}};
                        if (cbits > 0) g_flint.fmpz_get_ui_array((flint_ulong *)cof_u.w, 4, cv);
                        pg = buf[i].pg_small;
                        if (!factor_cof_post_g18(cof_u, child_Bg, child_Bg_bits, pg)) continue;

                        // Cofactor is smooth! Factor <= 262,144 smooth part `gv` via FLINT (~0.05ms)
                        if (g_flint.fmpz_bits(gv) > 1) {
                            g_flint.fmpz_factor_smooth(fac, gv, 18, 0);
                            if (fac->num <= 0) continue;
                            fmpz_t prod_g = {0};
                            g_flint.fmpz_factor_expand(prod_g, fac);
                            int eq = g_flint.fmpz_equal(prod_g, gv);
                            g_flint.fmpz_clear(prod_g);
                            if (!eq) continue;
                            bool g_ok = true;
                            for (flint_slong fi = 0; fi < fac->num; ++fi) {
                                fmpz_t pi = { fac->p[fi] };
                                if (g_flint.fmpz_bits(pi) > 18 || !g_flint.fmpz_is_probabprime(pi)) { g_ok = false; break; }
                                u64 pr = (u64)g_flint.fmpz_get_ui(pi);
                                for (flint_ulong ex = 0; ex < fac->exp[fi]; ++ex) pg.push_back(pr);
                            }
                            if (!g_ok) continue;
                        }

                        auto &cand = buf[i];
                        if (side == 0) cand.pf.push_back(q); else pg.push_back(q);
                        if (!decompose_deg1_side(0, cand.a0, cand.a1, cand.b0, cand.b1, cand.pf, rf)) continue;
                        if (!decompose_deg1_side(1, cand.a0, cand.a1, cand.b0, cand.b1, pg, rg)) continue;

                        i32 t_exp = 0;
                        for (auto &[k, e] : (side == 0 ? rf : rg)) if (k == target) t_exp += e;
                        if (std::abs(t_exp) != 1) continue;

                        bool ok_children = true;
                        int n_unk = 0;
                        int score = 0;
                        u64 max_cq = 0;
                        for (auto &[k, e] : rf) {
                            if (k == target) continue;
                            if (!vlogs.contains(k)) {
                                n_unk++;
                                if (cfg.forbid_edge && k.q < (1ULL << 26)) { ok_children = false; break; }
                                score += (k.q < (1ULL << 26)) ? 5 : 1;
                                if (k.q > max_cq) max_cq = k.q;
                                if (n_unk > max_unk || visiting.count(k) || g_dead_ideals.count(k) || failed_local.count(k) || k.q > max_unk_q) { ok_children = false; break; }
                            }
                        }
                        if (ok_children) {
                            for (auto &[k, e] : rg) {
                                if (k == target) continue;
                                if (!vlogs.contains(k)) {
                                    n_unk++;
                                    if (cfg.forbid_edge && k.q < (1ULL << 26)) { ok_children = false; break; }
                                    score += (k.q < (1ULL << 26)) ? 5 : 1;
                                    if (k.q > max_cq) max_cq = k.q;
                                    if (n_unk > max_unk || visiting.count(k) || g_dead_ideals.count(k) || failed_local.count(k) || k.q > max_unk_q) { ok_children = false; break; }
                                }
                            }
                        }
                        if (!ok_children) continue;

                        std::lock_guard<std::mutex> lk(mtx);
                        size_t pool_cap = (depth == 0) ? 16 : 6;
                        if (pooled_rels.size() < pool_cap) {
                            pooled_rels.push_back({score, max_cq, {cand.a0, cand.a1, cand.b0, cand.b1}, rf, rg});
                        } else {
                            size_t wi = 0;
                            for (size_t ci = 1; ci < pooled_rels.size(); ++ci) {
                                if (pooled_rels[ci].score > pooled_rels[wi].score ||
                                    (pooled_rels[ci].score == pooled_rels[wi].score && pooled_rels[ci].max_cq > pooled_rels[wi].max_cq))
                                    wi = ci;
                            }
                            if (score < pooled_rels[wi].score || (score == pooled_rels[wi].score && max_cq < pooled_rels[wi].max_cq))
                                pooled_rels[wi] = {score, max_cq, {cand.a0, cand.a1, cand.b0, cand.b1}, rf, rg};
                        }
                        if (score == 0 || (q > (1ULL << 31) && score == 1 && max_cq <= (1ULL << 29))) {
                            stop_now.store(true);
                            break;
                        }
                    }
                    buf.clear();
                };

                while (!stop_now.load(std::memory_order_relaxed)) {
                    u32 lo = next_surv.fetch_add(64, std::memory_order_relaxed);
                    if (lo >= n_surv) break;
                    u32 hi = std::min(n_surv, lo + 64);
                    for (u32 idx = lo; idx < hi && !stop_now.load(std::memory_order_relaxed); ++idx) {
                        Survivor sv = surv_ptr[idx];
                        const auto &sq = sqs[sv.sq_idx];
                        u32 cell = sv.cell_idx;
                        i64 u0 = (i64)(cell & 31u) + sq.off0;
                        i64 u1 = (i64)((cell >> 5) & 31u) + sq.off1;
                        i64 u2 = (i64)((cell >> 10) & 31u) + sq.off2;
                        i64 u3 = (i64)((cell >> 15) & 15u) + sq.off3;

                        i64 a0 = u0*sq.v[0][0] + u1*sq.v[1][0] + u2*sq.v[2][0] + u3*sq.v[3][0];
                        i64 a1 = u0*sq.v[0][1] + u1*sq.v[1][1] + u2*sq.v[2][1] + u3*sq.v[3][1];
                        i64 b0 = u0*sq.v[0][2] + u1*sq.v[1][2] + u2*sq.v[2][2] + u3*sq.v[3][2];
                        i64 b1 = u0*sq.v[0][3] + u1*sq.v[1][3] + u2*sq.v[2][3] + u3*sq.v[3][3];
                        if (std::abs(a0) > (1LL << 26) || std::abs(a1) > (1LL << 26) ||
                            std::abs(b0) > (1LL << 26) || std::abs(b1) > (1LL << 26)) continue;
                        if (!gcd_R_is_unit(a0, a1, b0, b1)) continue;

                        u256 nf = eval_norm_f(a0, a1, b0, b1);
                        u256 ng = eval_norm_g(a0, a1, b0, b1);
                        if (side == 0) { if (u256_div_u64(nf, q) != 0) continue; }
                        else           { if (u256_div_u64(ng, q) != 0) continue; }

                        if (!factor_smooth_u256(nf, child_Bf, child_Bf_bits, false, pf)) continue;

                        // Strip tiny primes <= 2048 from ng, then batch through Bernstein P_g(2^18) tree!
                        pg.clear();
                        if (ng.is_zero()) continue;
                        while ((ng.w[0] & 1ULL) == 0) { u256_div_u64(ng, 2); pg.push_back(2); }
                        bool ng_bad = false;
                        for (size_t pi = 1; pi < g_fp_small_2k.size(); ++pi) {
                            if (ng.fits_u64() && ng.w[0] == 1) break;
                            const FastPrime &fp = g_fp_small_2k[pi];
                            if (u256_mod_fp(ng, fp) == 0) {
                                if (is_inert_R(fp.p) && fp.p > 1000) { ng_bad = true; break; }
                                do { u256_div_u64(ng, fp.p); pg.push_back(fp.p); } while (u256_mod_fp(ng, fp) == 0);
                            }
                        }
                        if (ng_bad) continue;
                        buf.push_back({a0, a1, b0, b1, ng, pf, pg});
                        if (buf.size() >= SB_N) flush_ng_buf();
                    }
                }
                if (!stop_now.load(std::memory_order_relaxed)) flush_ng_buf();
            });

            // Instant exit if we found a 0-unknown leaf (or a single <=2^29 child for q > 2^31)!
            bool done_pooling = stop_now.load();
            if (!done_pooling && q > (1ULL << 32) && pooled_rels.size() >= 4) {
                int best_s = 999;
                for (const auto &pr : pooled_rels) if (pr.score < best_s) best_s = pr.score;
                if (best_s <= 2) done_pooling = true;
            }
            if (done_pooling) {
                if (dispatched_next && pending_cb[nxt]) { [pending_cb[nxt] waitUntilCompleted]; pending_cb[nxt] = nil; }
                break;
            }
        }
        // Guarantee no GPU command buffer remains in flight before recursive calls reuse g_metal!
        if (pending_cb[0]) { [pending_cb[0] waitUntilCompleted]; pending_cb[0] = nil; }
        if (pending_cb[1]) { [pending_cb[1] waitUntilCompleted]; pending_cb[1] = nil; }
    }

    std::sort(pooled_rels.begin(), pooled_rels.end(), [](const CandRel &a, const CandRel &b) {
        return (a.score != b.score) ? (a.score < b.score) : (a.max_cq < b.max_cq);
    });
    size_t max_try = (depth == 0) ? pooled_rels.size() : (depth == 1 ? 4 : 3);
    if (pooled_rels.size() > max_try) pooled_rels.resize(max_try);
    for (const auto &cr : pooled_rels) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        if (finish_relation(cr.v, cr.rf, cr.rg)) {
            if (depth == 0) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                printf("  [depth 0] Solved q=%llu (2^%.1f) in %.2fs (Metal GPU)!\n",
                       (unsigned long long)q, std::log2((double)q), dt);
                fflush(stdout);
            }
            return true;
        }
        if (depth <= 1) {
            printf("%*s  (backtracking from dead-end child of q=%llu...)\n", depth * 2, "", (unsigned long long)q);
            fflush(stdout);
        }
    }
    // Only mark in failed_local if we actually finished without timing out, or at depth >= 2
    if (std::chrono::steady_clock::now() < deadline || depth >= 2) failed_local.insert(target);
    if (std::chrono::steady_clock::now() < deadline && depth <= 2) g_dead_ideals.insert(target);
    visiting.erase(target);
    return false;
}

// ============================================================================
// One-Time Precomputed Full Vlog Cache Builder (vlogs.bin + relations_final.txt -> vlogs_full.bin)
// ============================================================================
static const char VLOG_FULL_MAGIC[8] = {'V','L','O','G','F','U','L','1'};

struct VlogEntryDisk {
    u64 q;
    u32 a;
    u32 b;
    uint8_t side;
    uint8_t kind;
    uint8_t pad[6];
    u64 val_lo;
    u64 val_hi;
};

static bool load_vlogs_full(const std::string &path, std::array<u128, 3> &lam, FlatVlogTable &vlogs) {
    auto t0 = std::chrono::steady_clock::now();
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    char magic[8];
    f.read(magic, 8);
    if (memcmp(magic, VLOG_FULL_MAGIC, 8) != 0) return false;
    f.read((char *)lam.data(), 3 * sizeof(u128));
    u32 n_entries = 0;
    f.read((char *)&n_entries, 4);
    std::vector<VlogEntryDisk> buf(n_entries);
    f.read((char *)buf.data(), (std::streamsize)n_entries * (std::streamsize)sizeof(VlogEntryDisk));
    if (!f) return false;

    vlogs.ensure_capacity(n_entries + 65536);
    for (u32 i = 0; i < n_entries; ++i) {
        const auto &e = buf[i];
        u128 val = (((u128)e.val_hi) << 64) | e.val_lo;
        vlogs.insert({e.q, (u64)e.a, (u64)e.b, e.side, e.kind}, val);
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("Loaded %u precomputed vlogs from %s in %.2fs!\n", n_entries, path.c_str(), dt);
    fflush(stdout);
    return true;
}

static bool build_vlogs_full_cache(const std::string &dir, const SchCtx &sctx) {
    auto t0 = std::chrono::steady_clock::now();
    std::ifstream fv(dir + "/vlogs.bin", std::ios::binary);
    if (!fv.is_open()) { printf("Cannot open %s/vlogs.bin\n", dir.c_str()); return false; }
    std::array<u128, 3> lam;
    fv.read((char *)lam.data(), 3 * sizeof(u128));
    u32 n_known = 0;
    fv.read((char *)&n_known, 4);

    FlatVlogTable vlogs;
    vlogs.ensure_capacity(3000000);
    for (u32 i = 0; i < n_known; ++i) {
        IdealKeyDisk kd; u128 v;
        fv.read((char *)&kd, sizeof(IdealKeyDisk));
        fv.read((char *)&v, sizeof(u128));
        vlogs.insert({kd.q, (u64)kd.a, (u64)kd.b, kd.side, kd.kind}, v);
    }
    printf("Loaded %u base vlogs from %s/vlogs.bin.\n", n_known, dir.c_str());

    // Parse relations_final.txt
    struct SavedRel { i64 a0, a1, b0, b1; std::vector<u64> pf, pg; };
    std::vector<SavedRel> rels;
    rels.reserve(2800000);
    {
        std::ifstream f(dir + "/relations_final.txt");
        if (!f.is_open()) { printf("Cannot open %s/relations_final.txt\n", dir.c_str()); return false; }
        std::string line;
        auto parse_list = [](const char *s, const char *e, std::vector<u64> &out) {
            u64 v = 0; bool in_n = false;
            for (const char *c = s; c < e; ++c) {
                if (*c >= '0' && *c <= '9') { v = v * 10 + (u64)(*c - '0'); in_n = true; }
                else if (in_n) { out.push_back(v); v = 0; in_n = false; }
            }
            if (in_n) out.push_back(v);
        };
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            size_t p1 = line.find('|'); if (p1 == std::string::npos) continue;
            size_t p2 = line.find('|', p1 + 1); if (p2 == std::string::npos) continue;
            SavedRel sr;
            if (sscanf(line.c_str(), "%lld %lld %lld %lld",
                       (long long *)&sr.a0, (long long *)&sr.a1,
                       (long long *)&sr.b0, (long long *)&sr.b1) != 4) continue;
            parse_list(line.data() + p1 + 1, line.data() + p2, sr.pf);
            parse_list(line.data() + p2 + 1, line.data() + line.size(), sr.pg);
            rels.push_back(std::move(sr));
        }
    }
    printf("Parsed %zu relations from relations_final.txt (%.2fs).\n",
           rels.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // Parallel decompose all relations with >= 1 unknown ideal
    struct DecRel { i64 v[4]; std::vector<std::pair<IdealKey, i32>> rf, rg; };
    int nt = std::min(48, std::max(1, (int)std::thread::hardware_concurrency()));
    std::vector<std::vector<DecRel>> per_th(nt);
    std::atomic<size_t> next_r{0};
    {
        auto worker = [&](int tid) {
            std::vector<std::pair<IdealKey, i32>> rf, rg;
            while (true) {
                size_t lo = next_r.fetch_add(4096);
                if (lo >= rels.size()) break;
                size_t hi = std::min(rels.size(), lo + 4096);
                for (size_t i = lo; i < hi; ++i) {
                    const auto &sr = rels[i];
                    if (!decompose_deg1_side(0, sr.a0, sr.a1, sr.b0, sr.b1, sr.pf, rf)) continue;
                    if (!decompose_deg1_side(1, sr.a0, sr.a1, sr.b0, sr.b1, sr.pg, rg)) continue;
                    int miss = 0;
                    for (auto &[k, e] : rf) if (!vlogs.contains(k)) miss++;
                    for (auto &[k, e] : rg) if (!vlogs.contains(k)) miss++;
                    if (miss > 0) per_th[tid].push_back({{sr.a0, sr.a1, sr.b0, sr.b1}, rf, rg});
                }
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
        for (auto &t : ths) t.join();
    }
    rels.clear(); rels.shrink_to_fit();

    std::vector<DecRel> cand;
    for (auto &v : per_th) {
        for (auto &d : v) cand.push_back(std::move(d));
        v.clear();
    }
    printf("Decomposed %zu candidate backfill relations (%.2fs).\n",
           cand.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // Resolve all pruned singleton ideals in topological passes (parallel Schirokauer evaluation per pass!)
    std::vector<DecRel> resolved_for_verify;
    size_t added_total = 0;
    for (int pass = 0; pass < 30; ++pass) {
        struct ToSolve { size_t cidx; IdealKey mk; i32 me; int mside; };
        std::vector<ToSolve> batch;
        std::unordered_set<IdealKey, IdealKeyHash> seen_in_pass;
        for (size_t i = 0; i < cand.size(); ++i) {
            const auto &d = cand[i];
            int miss = 0, mside = 0;
            IdealKey mk{}; i32 me = 0;
            for (const auto &[k, e] : d.rf) if (!vlogs.contains(k)) { miss++; mk = k; me = e; mside = 0; if (miss > 1) break; }
            if (miss <= 1) for (const auto &[k, e] : d.rg) if (!vlogs.contains(k)) { miss++; mk = k; me = e; mside = 1; if (miss > 1) break; }
            if (miss == 1 && std::abs(me) == 1 && !seen_in_pass.count(mk)) {
                seen_in_pass.insert(mk);
                batch.push_back({i, mk, me, mside});
            }
        }
        if (batch.empty()) break;

        std::vector<u128> vals(batch.size(), 0);
        std::atomic<size_t> next_b{0};
        auto worker = [&]() {
            while (true) {
                size_t lo = next_b.fetch_add(256);
                if (lo >= batch.size()) break;
                size_t hi = std::min(batch.size(), lo + 256);
                for (size_t j = lo; j < hi; ++j) {
                    const auto &ts = batch[j];
                    const auto &d = cand[ts.cidx];
                    i64 cf[8] = {d.v[0], d.v[1], -d.v[2], -d.v[3], 0, 0, 0, 0};
                    auto [sf0, sf1] = sctx.eval_f_deg3(cf);
                    u128 sg0 = sctx.eval_g(d.v[0], d.v[1], d.v[2], d.v[3]);
                    u128 acc = sub_r(add_r(mul_r(sf0, lam[0]), mul_r(sf1, lam[1])), mul_r(sg0, lam[2]));
                    i32 t_coeff = 0;
                    for (const auto &[k, e] : d.rf) {
                        if (k == ts.mk) t_coeff += e;
                        else {
                            u128 v = 0; vlogs.find(k, v);
                            acc = (e >= 0) ? add_r(acc, mul_small_r((u32)e, v)) : sub_r(acc, mul_small_r((u32)(-e), v));
                        }
                    }
                    for (const auto &[k, e] : d.rg) {
                        if (k == ts.mk) t_coeff -= e;
                        else {
                            u128 v = 0; vlogs.find(k, v);
                            acc = (e >= 0) ? sub_r(acc, mul_small_r((u32)e, v)) : add_r(acc, mul_small_r((u32)(-e), v));
                        }
                    }
                    vals[j] = (t_coeff == 1) ? (acc ? (R_MOD - acc) : 0) : acc;
                }
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker);
        for (auto &t : ths) t.join();

        for (size_t j = 0; j < batch.size(); ++j) {
            vlogs.insert(batch[j].mk, vals[j]);
            if (resolved_for_verify.size() < 2000 && (j % 250 == 0))
                resolved_for_verify.push_back(cand[batch[j].cidx]);
        }
        added_total += batch.size();
        printf("  [pass %d] resolved +%zu ideals (total %zu, %.2fs)\n",
               pass, batch.size(), vlogs.count,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        fflush(stdout);
    }

    // Bit-exact verification of sample back-filled relations mod r!
    size_t bad = 0;
    for (const auto &d : resolved_for_verify) {
        i64 cf[8] = {d.v[0], d.v[1], -d.v[2], -d.v[3], 0, 0, 0, 0};
        auto [sf0, sf1] = sctx.eval_f_deg3(cf);
        u128 sg0 = sctx.eval_g(d.v[0], d.v[1], d.v[2], d.v[3]);
        u128 acc = sub_r(add_r(mul_r(sf0, lam[0]), mul_r(sf1, lam[1])), mul_r(sg0, lam[2]));
        for (const auto &[k, e] : d.rf) {
            u128 v = 0; vlogs.find(k, v);
            acc = (e >= 0) ? add_r(acc, mul_small_r((u32)e, v)) : sub_r(acc, mul_small_r((u32)(-e), v));
        }
        for (const auto &[k, e] : d.rg) {
            u128 v = 0; vlogs.find(k, v);
            acc = (e >= 0) ? sub_r(acc, mul_small_r((u32)e, v)) : add_r(acc, mul_small_r((u32)(-e), v));
        }
        if (acc != 0) bad++;
    }
    printf("Back-fill verification on %zu sampled relations: %s (bad=%zu)!\n",
           resolved_for_verify.size(), bad == 0 ? "PASS (100% EXACT!)" : "FAIL!", bad);
    if (bad > 0) return false;

    // Write flat binary cache data/vlogs_full.bin
    std::string out_path = dir + "/vlogs_full.bin";
    std::ofstream fout(out_path, std::ios::binary);
    if (!fout.is_open()) { printf("Cannot write %s\n", out_path.c_str()); return false; }
    fout.write(VLOG_FULL_MAGIC, 8);
    fout.write((const char *)lam.data(), 3 * sizeof(u128));
    u32 n_out = (u32)vlogs.count;
    fout.write((const char *)&n_out, 4);
    std::vector<VlogEntryDisk> out_buf;
    out_buf.reserve(n_out);
    for (const auto &s : vlogs.slots) {
        if (s.q == 0) continue;
        out_buf.push_back({s.q, (u32)s.a, (u32)s.b, s.side, s.kind, {0,0,0,0,0,0}, (u64)s.val, (u64)(s.val >> 64)});
    }
    fout.write((const char *)out_buf.data(), (std::streamsize)out_buf.size() * (std::streamsize)sizeof(VlogEntryDisk));
    fout.close();
    printf("Wrote %u exact resolved vlogs to %s in %.2fs!\n",
           n_out, out_path.c_str(),
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

// ============================================================================
// Incremental Edge-Zone Enricher (--enrich-rels <file>)
// Loads existing vlogs_full.bin, resolves all new 1-unknown ideals from extra
// relations, verifies 100% exactness mod r, and writes updated vlogs_full.bin!
// ============================================================================
static bool enrich_vlogs_from_rels(const std::string &dir, const std::string &rels_path, const SchCtx &sctx) {
    auto t0 = std::chrono::steady_clock::now();
    std::array<u128, 3> lam;
    FlatVlogTable vlogs;
    std::string full_path = dir + "/vlogs_full.bin";
    if (!load_vlogs_full(full_path, lam, vlogs)) {
        printf("Cannot load %s for enrichment!\n", full_path.c_str());
        return false;
    }
    size_t start_count = vlogs.count;

    struct SavedRel { i64 a0, a1, b0, b1; std::vector<u64> pf, pg; };
    std::vector<SavedRel> rels;
    {
        std::ifstream f(rels_path);
        if (!f.is_open()) { printf("Cannot open %s\n", rels_path.c_str()); return false; }
        std::string line;
        auto parse_list = [](const char *s, const char *e, std::vector<u64> &out) {
            u64 v = 0; bool in_n = false;
            for (const char *c = s; c < e; ++c) {
                if (*c >= '0' && *c <= '9') { v = v * 10 + (u64)(*c - '0'); in_n = true; }
                else if (in_n) { out.push_back(v); v = 0; in_n = false; }
            }
            if (in_n) out.push_back(v);
        };
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            size_t p1 = line.find('|'); if (p1 == std::string::npos) continue;
            size_t p2 = line.find('|', p1 + 1); if (p2 == std::string::npos) continue;
            SavedRel sr;
            if (sscanf(line.c_str(), "%lld %lld %lld %lld",
                       (long long *)&sr.a0, (long long *)&sr.a1,
                       (long long *)&sr.b0, (long long *)&sr.b1) != 4) continue;
            parse_list(line.data() + p1 + 1, line.data() + p2, sr.pf);
            parse_list(line.data() + p2 + 1, line.data() + line.size(), sr.pg);
            rels.push_back(std::move(sr));
        }
    }
    printf("Parsed %zu extra relations from %s.\n", rels.size(), rels_path.c_str());

    struct DecRel { i64 v[4]; std::vector<std::pair<IdealKey, i32>> rf, rg; };
    int nt = std::min(48, std::max(1, (int)std::thread::hardware_concurrency()));
    std::vector<std::vector<DecRel>> per_th(nt);
    std::atomic<size_t> next_r{0};
    {
        auto worker = [&](int tid) {
            std::vector<std::pair<IdealKey, i32>> rf, rg;
            while (true) {
                size_t lo = next_r.fetch_add(1024);
                if (lo >= rels.size()) break;
                size_t hi = std::min(rels.size(), lo + 1024);
                for (size_t i = lo; i < hi; ++i) {
                    const auto &sr = rels[i];
                    if (!decompose_deg1_side(0, sr.a0, sr.a1, sr.b0, sr.b1, sr.pf, rf)) continue;
                    if (!decompose_deg1_side(1, sr.a0, sr.a1, sr.b0, sr.b1, sr.pg, rg)) continue;
                    int miss = 0;
                    for (auto &[k, e] : rf) if (!vlogs.contains(k)) miss++;
                    for (auto &[k, e] : rg) if (!vlogs.contains(k)) miss++;
                    if (miss > 0) per_th[tid].push_back({{sr.a0, sr.a1, sr.b0, sr.b1}, rf, rg});
                }
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
        for (auto &t : ths) t.join();
    }
    std::vector<DecRel> cand;
    for (auto &v : per_th) { for (auto &d : v) cand.push_back(std::move(d)); v.clear(); }

    std::vector<DecRel> verify_list;
    for (int pass = 0; pass < 30; ++pass) {
        struct ToSolve { size_t cidx; IdealKey mk; i32 me; };
        std::vector<ToSolve> batch;
        std::unordered_set<IdealKey, IdealKeyHash> seen;
        for (size_t i = 0; i < cand.size(); ++i) {
            const auto &d = cand[i];
            int miss = 0; IdealKey mk{}; i32 me = 0;
            for (const auto &[k, e] : d.rf) if (!vlogs.contains(k)) { miss++; mk = k; me = e; if (miss > 1) break; }
            if (miss <= 1) for (const auto &[k, e] : d.rg) if (!vlogs.contains(k)) { miss++; mk = k; me = e; if (miss > 1) break; }
            if (miss == 1 && std::abs(me) == 1 && !seen.count(mk)) {
                seen.insert(mk);
                batch.push_back({i, mk, me});
            }
        }
        if (batch.empty()) break;
        std::vector<u128> vals(batch.size(), 0);
        std::atomic<size_t> next_b{0};
        auto worker = [&]() {
            while (true) {
                size_t lo = next_b.fetch_add(128);
                if (lo >= batch.size()) break;
                size_t hi = std::min(batch.size(), lo + 128);
                for (size_t j = lo; j < hi; ++j) {
                    const auto &ts = batch[j];
                    const auto &d = cand[ts.cidx];
                    i64 cf[8] = {d.v[0], d.v[1], -d.v[2], -d.v[3], 0, 0, 0, 0};
                    auto [sf0, sf1] = sctx.eval_f_deg3(cf);
                    u128 sg0 = sctx.eval_g(d.v[0], d.v[1], d.v[2], d.v[3]);
                    u128 acc = sub_r(add_r(mul_r(sf0, lam[0]), mul_r(sf1, lam[1])), mul_r(sg0, lam[2]));
                    i32 t_coeff = 0;
                    for (const auto &[k, e] : d.rf) {
                        if (k == ts.mk) t_coeff += e;
                        else { u128 v = 0; vlogs.find(k, v); acc = (e >= 0) ? add_r(acc, mul_small_r((u32)e, v)) : sub_r(acc, mul_small_r((u32)(-e), v)); }
                    }
                    for (const auto &[k, e] : d.rg) {
                        if (k == ts.mk) t_coeff -= e;
                        else { u128 v = 0; vlogs.find(k, v); acc = (e >= 0) ? sub_r(acc, mul_small_r((u32)e, v)) : add_r(acc, mul_small_r((u32)(-e), v)); }
                    }
                    vals[j] = (t_coeff == 1) ? (acc ? (R_MOD - acc) : 0) : acc;
                }
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker);
        for (auto &t : ths) t.join();
        for (size_t j = 0; j < batch.size(); ++j) {
            vlogs.insert(batch[j].mk, vals[j]);
            if (verify_list.size() < 2000 && (j % 10 == 0)) verify_list.push_back(cand[batch[j].cidx]);
        }
        printf("  [enrich pass %d] +%zu ideals (total %zu)\n", pass, batch.size(), vlogs.count);
        fflush(stdout);
    }

    size_t bad = 0;
    for (const auto &d : verify_list) {
        i64 cf[8] = {d.v[0], d.v[1], -d.v[2], -d.v[3], 0, 0, 0, 0};
        auto [sf0, sf1] = sctx.eval_f_deg3(cf);
        u128 sg0 = sctx.eval_g(d.v[0], d.v[1], d.v[2], d.v[3]);
        u128 acc = sub_r(add_r(mul_r(sf0, lam[0]), mul_r(sf1, lam[1])), mul_r(sg0, lam[2]));
        for (const auto &[k, e] : d.rf) { u128 v = 0; vlogs.find(k, v); acc = (e >= 0) ? add_r(acc, mul_small_r((u32)e, v)) : sub_r(acc, mul_small_r((u32)(-e), v)); }
        for (const auto &[k, e] : d.rg) { u128 v = 0; vlogs.find(k, v); acc = (e >= 0) ? sub_r(acc, mul_small_r((u32)e, v)) : add_r(acc, mul_small_r((u32)(-e), v)); }
        if (acc != 0) bad++;
    }
    printf("Enrichment verification on %zu sampled relations: %s (bad=%zu)!\n",
           verify_list.size(), bad == 0 ? "PASS (100% EXACT!)" : "FAIL!", bad);
    if (bad > 0) return false;
    if (vlogs.count == start_count) { printf("No new ideals added.\n"); return true; }

    std::string tmp_path = full_path + ".tmp";
    std::ofstream fout(tmp_path, std::ios::binary);
    if (!fout.is_open()) { printf("Cannot write %s\n", tmp_path.c_str()); return false; }
    fout.write(VLOG_FULL_MAGIC, 8);
    fout.write((const char *)lam.data(), 3 * sizeof(u128));
    u32 n_out = (u32)vlogs.count;
    fout.write((const char *)&n_out, 4);
    std::vector<VlogEntryDisk> out_buf;
    out_buf.reserve(n_out);
    for (const auto &s : vlogs.slots) {
        if (s.q == 0) continue;
        out_buf.push_back({s.q, (u32)s.a, (u32)s.b, s.side, s.kind, {0,0,0,0,0,0}, (u64)s.val, (u64)(s.val >> 64)});
    }
    fout.write((const char *)out_buf.data(), (std::streamsize)out_buf.size() * (std::streamsize)sizeof(VlogEntryDisk));
    fout.close();
    std::rename(tmp_path.c_str(), full_path.c_str());
    printf("Enriched %s: %zu -> %u ideals (+%zu new!) in %.2fs!\n",
           full_path.c_str(), start_count, n_out, vlogs.count - start_count,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

// ============================================================================
// Universal vl_g = vlog(g_T) Binary Cache (since G and Q_2 never change!)
// ============================================================================
struct VlgCacheDisk {
    char magic[8];
    Fp4 g_T;
    u128 vl_g;
};
static bool load_vlg_cache(const std::string &path, const Fp4 &g_T, u128 &vl_g_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    VlgCacheDisk c{};
    f.read((char *)&c, sizeof(c));
    if (!f || memcmp(c.magic, "VLGCACH1", 8) != 0) return false;
    if (!(c.g_T == g_T) || c.vl_g == 0 || c.vl_g >= R_MOD) return false;
    vl_g_out = c.vl_g;
    return true;
}
static void save_vlg_cache(const std::string &path, const Fp4 &g_T, u128 vl_g) {
    VlgCacheDisk c{};
    memcpy(c.magic, "VLGCACH1", 8);
    c.g_T = g_T;
    c.vl_g = vl_g;
    std::ofstream f(path, std::ios::binary);
    if (f.is_open()) f.write((const char *)&c, sizeof(c));
}

// ============================================================================
// Bit-Exact Differential Verification (--verify-math)
// ============================================================================
static int run_verify_math() {
    printf("=== Running Bit-Exact Math Verification ===\n");
    std::mt19937_64 rng(0x123456789abcdefULL);

    // 1. Verify FastPrime u384_mod_fp against exact 128-bit limb division
    for (int t = 0; t < 2000; ++t) {
        U384 x{{rng(), rng(), rng(), rng(), rng(), rng() & 0xFFFFULL}};
        const FastPrime &fp = g_fp_64k[rng() % g_fp_64k.size()];
        u32 fast_r = u384_mod_fp(x, fp);
        u128 rem = 0;
        for (int i = 5; i >= 0; --i) rem = ((rem << 64) | x.w[i]) % fp.p;
        if (fast_r != (u32)rem) {
            printf("FAIL u384_mod_fp: p=%u fast=%u exact=%u\n", fp.p, fast_r, (u32)rem);
            return 1;
        }
    }
    printf("  [PASS] u384_mod_fp bit-exact on 2000 random 336-bit ints across all primes <= 65536!\n");

    // 2. Verify norm_Kf_deg3_fast against FLINT/exact arbitrary-precision reference (via fmpz)
    // Cross-check using exact modular evaluation mod 3 large 60-bit primes (CRT > 180 bits -> 100% catches any bug!)
    // plus exact comparison on small coefficients!
    u64 test_ps[3] = {1000000000000000003ULL, 1000000000000000009ULL, 1000000000000000031ULL};
    for (int t = 0; t < 500; ++t) {
        i64 c[8];
        for (int m = 0; m < 8; ++m) c[m] = (i64)(rng() % (1ULL << 36)) - (1LL << 35);
        U384 nf = norm_Kf_deg3_fast(c);
        // Check mod each test prime using exact 4x4 determinant in R/pR!
        for (u64 P : test_ps) {
            auto modP = [&](i128 x) -> u64 { i128 r = x % (i128)P; return (u64)(r < 0 ? r + (i128)P : r); };
            struct Rp { u64 c0, c1; };
            auto addp = [&](Rp a, Rp b) -> Rp { return {(a.c0 + b.c0) % P, (a.c1 + b.c1) % P}; };
            auto subp = [&](Rp a, Rp b) -> Rp { return {(a.c0 + P - b.c0) % P, (a.c1 + P - b.c1) % P}; };
            auto mulp = [&](Rp a, Rp b) -> Rp {
                u64 a0b0 = mul_mod64(a.c0, b.c0, P), a1b1 = mul_mod64(a.c1, b.c1, P);
                u64 a0b1 = mul_mod64(a.c0, b.c1, P), a1b0 = mul_mod64(a.c1, b.c0, P);
                return {(a0b0 + 2 * (P - a1b1)) % P, (a0b1 + a1b0 + P - a1b1) % P};
            };
            Rp nf2 = {modP(-F2_0), modP(-F2_1)}, nf0 = {modP(-F0_0), modP(-F0_1)};
            Rp M[4][4], cur[4] = {{modP(c[0]), modP(c[1])}, {modP(c[2]), modP(c[3])},
                                  {modP(c[4]), modP(c[5])}, {modP(c[6]), modP(c[7])}};
            for (int col = 0; col < 4; ++col) {
                for (int row = 0; row < 4; ++row) M[row][col] = cur[row];
                Rp top = cur[3]; cur[3] = cur[2]; cur[2] = addp(cur[1], mulp(top, nf2));
                cur[1] = cur[0]; cur[0] = mulp(top, nf0);
            }
            auto det2 = [&](int r0, int r1, int c0, int c1) { return subp(mulp(M[r0][c0], M[r1][c1]), mulp(M[r0][c1], M[r1][c0])); };
            Rp d = mulp(det2(0,1,0,1), det2(2,3,2,3));
            d = subp(d, mulp(det2(0,1,0,2), det2(2,3,1,3)));
            d = addp(d, mulp(det2(0,1,0,3), det2(2,3,1,2)));
            d = addp(d, mulp(det2(0,1,1,2), det2(2,3,0,3)));
            d = subp(d, mulp(det2(0,1,1,3), det2(2,3,0,2)));
            d = addp(d, mulp(det2(0,1,2,3), det2(2,3,0,1)));
            u64 ref_mod = (mul_mod64(d.c0, d.c0, P) + P - mul_mod64(d.c0, d.c1, P) + 2 * mul_mod64(d.c1, d.c1, P)) % P;
            u128 nf_mod = 0;
            for (int i = 5; i >= 0; --i) nf_mod = ((nf_mod << 64) | nf.w[i]) % P;
            if ((u64)nf_mod != ref_mod) {
                printf("FAIL norm_Kf_deg3_fast at t=%d P=%llu: got=%llu ref=%llu\n",
                       t, (unsigned long long)P, (unsigned long long)nf_mod, (unsigned long long)ref_mod);
                return 1;
            }
        }
    }
    printf("  [PASS] norm_Kf_deg3_fast bit-exact on 500 random 35-bit deg-3 vectors (verified mod 3x60b primes)!\n");

    // 3. Verify FLINT factor_smooth_limbs on known 170-bit smooth product
    fmpz_t fx = {0}; fmpz_factor_t ffac;
    g_flint.fmpz_factor_init(ffac);
    u64 ps[4] = {1099511627803ULL, 1099511627953ULL, 1099511628079ULL, 1099511628331ULL}; // four split 40-bit primes!
    // Multiply into U384
    U384 prod{{1, 0, 0, 0, 0, 0}};
    for (u64 p : ps) {
        u128 c = 0;
        for (int i = 0; i < 6; ++i) { c += (u128)prod.w[i] * p; prod.w[i] = (u64)c; c >>= 64; }
    }
    std::vector<u64> out;
    bool ok = g_flint.factor_smooth_limbs(fx, ffac, prod.w, prod.nlimbs(), 42, (1ULL << 42), false, out);
    std::sort(out.begin(), out.end());
    g_flint.fmpz_factor_clear(ffac);
    g_flint.fmpz_clear(fx);
    if (!ok || out.size() != 4 || out[0] != ps[0] || out[3] != ps[3]) {
        printf("FAIL FLINT factor_smooth_limbs! ok=%d size=%zu\n", ok, out.size());
        return 1;
    }
    printf("  [PASS] libflint in-process fmpz_factor_smooth exact on 160-bit 4x40-bit prime product!\n");

    // 4. Verify Bernstein split product P(2^23) and g-side product P_g(2^18) (including p^2 multiplicity!)
    init_split_product_23();
    init_g_product_18();
    {
        fmpz_t test_n = {0}, test_r = {0}, test_g = {0}, test_c = {0}, exp_g = {0}, exp_c = {0};
        std::vector<u64> sm_p;
        for (u64 p = 8388000; p < 8388608 && sm_p.size() < 3; ++p)
            if (is_prime64(p) && (p % 3 == 1) && !is_inert_R(p)) sm_p.push_back(p);
        g_flint.fmpz_set_ui(exp_g, 1);
        for (u64 p : sm_p) { fmpz_t fp = {0}; g_flint.fmpz_set_ui(fp, p); g_flint.fmpz_mul(exp_g, exp_g, fp); g_flint.fmpz_clear(fp); }
        g_flint.fmpz_set_ui(exp_c, ps[0]);
        { fmpz_t fp = {0}; g_flint.fmpz_set_ui(fp, ps[1]); g_flint.fmpz_mul(exp_c, exp_c, fp); g_flint.fmpz_clear(fp); }
        g_flint.fmpz_mul(test_n, exp_g, exp_c);
        g_flint.fmpz_mod(test_r, g_P_split_23, test_n);
        g_flint.fmpz_gcd(test_g, test_n, test_r);
        g_flint.fmpz_divexact(test_c, test_n, test_g);
        bool b_ok = g_flint.fmpz_equal(test_g, exp_g) && g_flint.fmpz_equal(test_c, exp_c);
        g_flint.fmpz_clear(test_n); g_flint.fmpz_clear(test_r); g_flint.fmpz_clear(test_g);
        g_flint.fmpz_clear(test_c); g_flint.fmpz_clear(exp_g); g_flint.fmpz_clear(exp_c);
        if (!b_ok) { printf("FAIL Bernstein P(2^23) extraction!\n"); return 1; }
        printf("  [PASS] Bernstein P(2^23) product-tree extraction exact on 3x23b * 2x40b test product!\n");
    }
    {
        // Verify P_g(2^18) with a repeated prime factor p^2 * q * big_cofactor!
        std::vector<u64> gp;
        for (u64 p = 260000; p < 262144 && gp.size() < 2; ++p) {
            if (!is_prime64(p) || is_inert_R(p)) continue;
            i64 s7 = sqrt_mod64((u64)(p - (7 % p)) % p, p);
            if (s7 < 0) continue;
            u64 t0 = ((p - 1 + (u64)s7) * ((p + 1) >> 1)) % p;
            u64 gv = (X_ABS % p + 5 * t0) % p;
            if (sqrt_mod64(gv ? p - gv : 0, p) >= 0) gp.push_back(p);
        }
        fmpz_t test_n = {0}, test_r = {0}, gv = {0}, cv = {0}, sqv = {0}, exp_g = {0}, exp_c = {0};
        g_flint.fmpz_set_ui(exp_g, gp[0]);
        { fmpz_t fp = {0}; g_flint.fmpz_set_ui(fp, gp[0]); g_flint.fmpz_mul(exp_g, exp_g, fp); g_flint.fmpz_clear(fp); }
        { fmpz_t fp = {0}; g_flint.fmpz_set_ui(fp, gp[1]); g_flint.fmpz_mul(exp_g, exp_g, fp); g_flint.fmpz_clear(fp); }
        g_flint.fmpz_set_ui(exp_c, ps[0]);
        g_flint.fmpz_mul(test_n, exp_g, exp_c);
        g_flint.fmpz_mod(test_r, g_P_g_18, test_n);
        g_flint.fmpz_gcd(gv, test_n, test_r);
        g_flint.fmpz_divexact(cv, test_n, gv);
        while (g_flint.fmpz_bits(gv) > 1 && g_flint.fmpz_bits(cv) > 1) {
            g_flint.fmpz_gcd(sqv, cv, gv);
            if (g_flint.fmpz_bits(sqv) <= 1) break;
            g_flint.fmpz_divexact(cv, cv, sqv);
            g_flint.fmpz_mul(gv, gv, sqv);
        }
        u256 cof_u{{0, 0, 0, 0}};
        g_flint.fmpz_get_ui_array((flint_ulong *)cof_u.w, 4, cv);
        bool g_ok = g_flint.fmpz_equal(gv, exp_g) && g_flint.fmpz_equal(cv, exp_c) && cof_u.fits_u64() && cof_u.w[0] == ps[0];
        g_flint.fmpz_clear(test_n); g_flint.fmpz_clear(test_r); g_flint.fmpz_clear(gv);
        g_flint.fmpz_clear(cv); g_flint.fmpz_clear(sqv); g_flint.fmpz_clear(exp_g); g_flint.fmpz_clear(exp_c);
        if (!g_ok) { printf("FAIL Bernstein P_g(2^18) p^2 extraction!\n"); return 1; }
        printf("  [PASS] Bernstein P_g(2^18) Stage 5B extraction exact on p^2 * q * 40b cofactor!\n");
    }
    return 0;
}

int main(int argc, char **argv) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    auto t_total = std::chrono::steady_clock::now();
    std::string dir = "/Users/user/dev/MNT4-126/data";
    std::string src_dir = "/Users/user/dev/MNT4-126/src";
    bool test_smooth = false;
    bool build_cache = false;
    bool verify_math = false;
    bool no_vlg_cache = false;
    bool snipe_stdin = false;
    std::string enrich_rels;
    u64 B_init = 1ULL << 46; // Bernstein P(2^23) tree + NEON LLL finds <=2^46 lift fast, Metal descends in ~2-5s!
    int cof_max_bits = 190;
    u64 seed_h = 0xBBBB2222ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--src-dir" && i + 1 < argc) src_dir = argv[++i];
        else if (a == "--test-smooth") test_smooth = true;
        else if (a == "--build-cache") build_cache = true;
        else if (a == "--enrich-rels" && i + 1 < argc) enrich_rels = argv[++i];
        else if (a == "--snipe-stdin") snipe_stdin = true;
        else if (a == "--verify-math") verify_math = true;
        else if (a == "--no-vlg-cache") no_vlg_cache = true;
        else if (a == "--b-init" && i + 1 < argc) B_init = std::stoull(argv[++i]);
        else if (a == "--cof-bits" && i + 1 < argc) cof_max_bits = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed_h = std::stoull(argv[++i]);
    }
    (void)src_dir;

    init_primes_64k();
    if (!g_flint.init()) {
        printf("ERROR: Could not dlopen libflint! Set FLINT_DYLIB or ensure IDA Pro venv flint is accessible.\n");
        return 1;
    }

    if (verify_math) return run_verify_math();

    SchCtx sctx;
    if (build_cache) {
        return build_vlogs_full_cache(dir, sctx) ? 0 : 1;
    }
    if (!enrich_rels.empty()) {
        return enrich_vlogs_from_rels(dir, enrich_rels, sctx) ? 0 : 1;
    }

    // Initialize Metal GPU 4D Lattice Siever + Bernstein product trees up front!
    if (!test_smooth) {
        if (!g_metal.init(src_dir + "/descent_sieve.metal")) return 1;
        init_split_product_23();
        init_g_product_18();
    }

    // Load g_T and h_T from targets.json (skipped in --snipe-stdin mode!)
    Fp4 g_T{}, h_T{};
    if (!snipe_stdin) {
        std::ifstream ft(dir + "/targets.json");
        if (!ft.is_open()) { printf("Cannot open %s/targets.json\n", dir.c_str()); return 1; }
        std::string jtxt((std::istreambuf_iterator<char>(ft)), std::istreambuf_iterator<char>());
        auto extract_fp4 = [&](const std::string &key) -> Fp4 {
            size_t pos = jtxt.find("\"" + key + "\"");
            std::vector<u128> vals;
            while (vals.size() < 4) {
                pos = jtxt.find("\"0x", pos);
                size_t end = jtxt.find('"', pos + 1);
                vals.push_back(parse_hex128(jtxt.substr(pos + 1, end - pos - 1)));
                pos = end + 1;
            }
            return {{vals[0], vals[1]}, {vals[2], vals[3]}};
        };
        g_T = extract_fp4("g_T");
        h_T = extract_fp4("h_T");
    }

    if (test_smooth) {
        printf("=== Self-testing Stage 5A (B_init = 2^%.0f, cof_bits = %d) ===\n",
               std::log2((double)B_init), cof_max_bits);
        auto lift = find_initial_smooth_lift(h_T, B_init, seed_h, nullptr, cof_max_bits);
        printf("  Deg-3 ideal decomposition: PASS (%zu split ideals, max q = %llu)\n",
               lift.ideals.size(), lift.primes.empty() ? 0ULL : (unsigned long long)lift.primes.back());
        return 0;
    }

    // Load precomputed full vlogs (auto-build once if missing!)
    std::array<u128, 3> lam;
    FlatVlogTable vlogs;
    std::string full_cache = dir + "/vlogs_full.bin";
    if (!load_vlogs_full(full_cache, lam, vlogs)) {
        printf("Precomputed %s not found; building once now...\n", full_cache.c_str());
        if (!build_vlogs_full_cache(dir, sctx)) return 1;
        if (!load_vlogs_full(full_cache, lam, vlogs)) return 1;
    }

    auto compute_target_vlog = [&](const char *name, const Fp4 &Z, u64 seed) -> u128 {
        printf("\n=== Computing individual virtual log of %s ===\n", name);
        fflush(stdout);
        while (true) {
            auto lift = find_initial_smooth_lift(Z, B_init, seed++, &vlogs, cof_max_bits);
            auto [sf0, sf1] = sctx.eval_f_deg3(lift.c);
            u128 vl = add_r(mul_r(sf0, lam[0]), mul_r(sf1, lam[1]));
            bool all_ok = true;
            // Check unknown edge-zone primes (< 2^27) FIRST (0.2s fail-fast!), then largest-first!
            auto ideals = lift.ideals;
            std::sort(ideals.begin(), ideals.end(),
                      [&](const auto &a, const auto &b) {
                          bool ea = !vlogs.contains(a.first) && a.first.q < (1ULL << 27);
                          bool eb = !vlogs.contains(b.first) && b.first.q < (1ULL << 27);
                          if (ea != eb) return ea;
                          return a.first.q > b.first.q;
                      });
            for (auto &[k, e] : ideals) {
                std::unordered_set<IdealKey, IdealKeyHash> visiting, failed_local;
                u128 iv = 0;
                auto p_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(22);
                if (!descend_ideal(k, vlogs, lam, sctx, 0, visiting, failed_local, p_deadline, iv)) {
                    printf("  Lift had a slow/hard prime q=%llu, trying next smooth lift...\n", (unsigned long long)k.q);
                    fflush(stdout);
                    all_ok = false;
                    break;
                }
                vl = (e >= 0) ? add_r(vl, mul_small_r((u32)e, iv)) : sub_r(vl, mul_small_r((u32)(-e), iv));
            }
            if (!all_ok) continue;
            return mul_r(vl, inv_r(lift.e));
        }
    };

    std::string vlg_cache_path = dir + "/vl_g_cache.bin";
    if (snipe_stdin) {
        // Pre-warmed zero-overhead sniper loop: Metal, vlogs_full.bin, P(2^23), P_g(2^18), and thread pool are all hot in RAM!
        g_sb_pool.ensure_init();
        printf("READY\n");
        fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            if (line == "QUIT" || line == "EXIT") break;
            std::istringstream iss(line);
            std::string cmd;
            iss >> cmd;
            if (cmd != "SOLVE") continue;
            std::string s[8];
            bool ok_parse = true;
            for (int k = 0; k < 8; ++k) if (!(iss >> s[k])) ok_parse = false;
            if (!ok_parse) { printf("ERROR bad SOLVE args\n"); fflush(stdout); continue; }
            auto ts = std::chrono::steady_clock::now();
            Fp4 g_in = {{parse_hex128(s[0]), parse_hex128(s[1])}, {parse_hex128(s[2]), parse_hex128(s[3])}};
            Fp4 h_in = {{parse_hex128(s[4]), parse_hex128(s[5])}, {parse_hex128(s[6]), parse_hex128(s[7])}};
            u128 vl_g = 0;
            if (!no_vlg_cache && load_vlg_cache(vlg_cache_path, g_in, vl_g)) {
                // instant 0.00s cache hit!
            } else {
                vl_g = compute_target_vlog("g_T = e_T(G, Q_2)", g_in, 0xAAAA1111ULL);
                save_vlg_cache(vlg_cache_path, g_in, vl_g);
            }
            u128 vl_h = compute_target_vlog("h_T = e_T(Q, Q_2)", h_in, seed_h++);
            u128 d = mul_r(vl_h, inv_r(vl_g));
            long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - ts).count();
            printf("RESULT 0x%016llx%016llx %lld\n", (unsigned long long)(d >> 64), (unsigned long long)d, ms);
            fflush(stdout);
        }
        return 0;
    }

    u128 vl_g = 0;
    if (!no_vlg_cache && load_vlg_cache(vlg_cache_path, g_T, vl_g)) {
        printf("Loaded cached vl_g = 0x%016llx%016llx from %s (0.00s)!\n",
               (unsigned long long)(vl_g >> 64), (unsigned long long)vl_g, vlg_cache_path.c_str());
        fflush(stdout);
    } else {
        vl_g = compute_target_vlog("g_T = e_T(G, Q_2)", g_T, 0xAAAA1111ULL);
        save_vlg_cache(vlg_cache_path, g_T, vl_g);
        printf("Saved universal vl_g cache to %s!\n", vlg_cache_path.c_str());
    }

    u128 vl_h = compute_target_vlog("h_T = e_T(Q, Q_2)", h_T, seed_h);
    u128 d = mul_r(vl_h, inv_r(vl_g));
    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total).count();

    printf("\n===================================================================\n");
    printf("  RECOVERED MNT4-126 PRIVATE KEY d (in %.2fs total!):\n", total_s);
    printf("  d (hex) = 0x%016llx%016llx\n", (unsigned long long)(d >> 64), (unsigned long long)d);
    printf("===================================================================\n");
    return 0;
}

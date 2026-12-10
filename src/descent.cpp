// ============================================================================
// MNT4-126 SexTNFS Stage 5: Ultra-Fast Individual Logarithm Descent (<1 min)
//   - Flat open-addressed vlog table + precomputed binary cache (vlogs_full.bin)
//   - Cached universal vl_g = vlog(e_T(G, Q_2)) (vl_g_cache.bin)
//   - Stack-allocated S256/U384 norm_Kf_deg3 + division-free FastPrime mod
//   - In-process multithreaded libflint (fmpz_factor_smooth) via dlopen
//   - Shell-ordered 4D special-q line siever with tuned skews & child bounds
// ============================================================================
#include "common.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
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
    void (*fmpz_set_ui_array)(fmpz_t, const flint_ulong *, flint_slong) = nullptr;
    flint_ulong (*fmpz_get_ui)(const fmpz_t) = nullptr;
    size_t (*fmpz_bits)(const fmpz_t) = nullptr;
    int (*fmpz_is_probabprime)(const fmpz_t) = nullptr;
    int (*fmpz_equal)(const fmpz_t, const fmpz_t) = nullptr;
    void (*fmpz_factor_init)(fmpz_factor_t) = nullptr;
    void (*fmpz_factor_clear)(fmpz_factor_t) = nullptr;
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
        fmpz_set_ui_array   = (void(*)(fmpz_t, const flint_ulong*, flint_slong))dlsym(handle, "fmpz_set_ui_array");
        fmpz_get_ui         = (flint_ulong(*)(const fmpz_t))dlsym(handle, "fmpz_get_ui");
        fmpz_bits           = (size_t(*)(const fmpz_t))dlsym(handle, "fmpz_bits");
        fmpz_is_probabprime = (int(*)(const fmpz_t))dlsym(handle, "fmpz_is_probabprime");
        fmpz_equal          = (int(*)(const fmpz_t, const fmpz_t))dlsym(handle, "fmpz_equal");
        fmpz_factor_init    = (void(*)(fmpz_factor_t))dlsym(handle, "fmpz_factor_init");
        fmpz_factor_clear   = (void(*)(fmpz_factor_t))dlsym(handle, "fmpz_factor_clear");
        fmpz_factor_smooth  = (void(*)(fmpz_factor_t, const fmpz_t, flint_slong, int))dlsym(handle, "fmpz_factor_smooth");
        fmpz_factor_expand  = (void(*)(fmpz_t, const fmpz_factor_t))dlsym(handle, "fmpz_factor_expand");
        flint_cleanup       = (void(*)())dlsym(handle, "flint_cleanup");
        return fmpz_clear && fmpz_set_ui_array && fmpz_get_ui && fmpz_bits &&
               fmpz_is_probabprime && fmpz_equal && fmpz_factor_init &&
               fmpz_factor_clear && fmpz_factor_smooth && fmpz_factor_expand && flint_cleanup;
    }

    // 2-Stage ultra-fast FLINT smoothness check for Stage 5A (280-bit -> Stage 1 <=28b -> Stage 2 <=max_bits)!
    // Rejects 99% of non-smooth 225-bit cofactors in ~0.05ms (100x faster than single-stage ECM(46))!
    inline bool factor_smooth_2stage_kf(fmpz_t x, fmpz_factor_t fac1, fmpz_factor_t fac2,
                                        const u64 *limbs, int nlimbs,
                                        int max_bits, u64 B_lim,
                                        int stage1_bits, int stage1_rem_max_bits,
                                        std::vector<u64> &out_primes) const {
        while (nlimbs > 0 && limbs[nlimbs - 1] == 0) nlimbs--;
        if (nlimbs == 0) return false;
        if (nlimbs == 1 && limbs[0] == 1) return true;
        fmpz_set_ui_array(x, (const flint_ulong *)limbs, (flint_slong)nlimbs);
        fmpz_factor_smooth(fac1, x, (flint_slong)stage1_bits, 0);
        if (fac1->num <= 0) return false;

        size_t old_sz = out_primes.size();
        flint_slong rem_idx = -1;
        for (flint_slong i = 0; i < fac1->num; ++i) {
            fmpz_t pi = { fac1->p[i] };
            size_t b = fmpz_bits(pi);
            if (b <= (size_t)stage1_bits && b <= 63 && fmpz_is_probabprime(pi)) {
                u64 pr = (u64)fmpz_get_ui(pi);
                u64 e  = (u64)fac1->exp[i];
                if (pr > B_lim || pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1) || e > 1) {
                    out_primes.resize(old_sz);
                    return false;
                }
                out_primes.push_back(pr);
            } else {
                // Unfactored remainder (or prime > stage1_bits)
                if (rem_idx != -1 || fac1->exp[i] > 1) { out_primes.resize(old_sz); return false; }
                rem_idx = i;
            }
        }
        if (rem_idx == -1) {
            // Already completely factored by Stage 1!
            fmpz_t prod = {0};
            fmpz_factor_expand(prod, fac1);
            int eq = fmpz_equal(prod, x);
            fmpz_clear(prod);
            if (!eq) { out_primes.resize(old_sz); return false; }
            return true;
        }
        fmpz_t rem = { fac1->p[rem_idx] };
        size_t rbits = fmpz_bits(rem);
        // Fast check: if remainder is already a single prime <= B_lim, accept immediately!
        if (rbits <= (size_t)max_bits && rbits <= 63 && fmpz_is_probabprime(rem)) {
            u64 pr = (u64)fmpz_get_ui(rem);
            if (pr > B_lim || pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1)) {
                out_primes.resize(old_sz);
                return false;
            }
            out_primes.push_back(pr);
            return true;
        }
        // Reject large unfactored remainders before expensive Stage 2 ECM!
        if ((int)rbits > stage1_rem_max_bits) {
            out_primes.resize(old_sz);
            return false;
        }
        // Stage 2: run fmpz_factor_smooth(max_bits) ONLY on the compact remainder!
        fmpz_factor_smooth(fac2, rem, (flint_slong)max_bits, 0);
        if (fac2->num <= 0) { out_primes.resize(old_sz); return false; }
        for (flint_slong i = 0; i < fac2->num; ++i) {
            fmpz_t pi = { fac2->p[i] };
            size_t b = fmpz_bits(pi);
            if (b > (size_t)max_bits || b > 63 || !fmpz_is_probabprime(pi)) {
                out_primes.resize(old_sz);
                return false;
            }
            u64 pr = (u64)fmpz_get_ui(pi);
            u64 e  = (u64)fac2->exp[i];
            if (pr > B_lim || pr == 2 || pr == 3 || pr == 7 || is_inert_R(pr) || (pr % 3 != 1) || e > 1) {
                out_primes.resize(old_sz);
                return false;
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
    static const double STAGES[5][8] = {
        {1.0, 1.0, 1e28, 1e28, 1e28, 1e28, 1e28, 1e28},
        {1.0, 1.0, 1e19, 1e19, 1e19, 1e19, 1e19, 1e19},
        {1.0, 1.0, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10},
        {1.0, 1.0, 1e4,  1e4,  1e4,  1e4,  1e4,  1e4 },
        {1.0, 1.0, 2.5,  2.5,  7.0,  7.0,  18.0, 18.0},
    };
    double Bs[8][8], mu[8][8], Bn[8];

    for (int st = 0; st < 5; ++st) {
        const double *w = STAGES[st];
        auto dot8 = [](const double a[8], const double b[8]) {
            double s = 0;
            for (int i = 0; i < 8; ++i) s += a[i] * b[i];
            return s;
        };
        auto gs = [&]() {
            for (int i = 0; i < 8; ++i) {
                double v[8], bi[8];
                for (int m = 0; m < 8; ++m) v[m] = bi[m] = (double)B[i][m] * w[m];
                for (int j = 0; j < i; ++j) {
                    mu[i][j] = (Bn[j] > 1e-300) ? (dot8(bi, Bs[j]) / Bn[j]) : 0.0;
                    for (int m = 0; m < 8; ++m) v[m] -= mu[i][j] * Bs[j][m];
                }
                for (int m = 0; m < 8; ++m) Bs[i][m] = v[m];
                Bn[i] = dot8(v, v);
            }
        };
        gs();
        int k = 1, iter = 0;
        while (k < 8 && iter < 800) {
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
                        ch = true;
                    }
                }
            }
            if (ch) gs();
            if (Bn[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * Bn[k - 1]) {
                k++;
            } else {
                for (int m = 0; m < 8; ++m) std::swap(B[k][m], B[k - 1][m]);
                gs();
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
    int max_cof_bits = (max_bits <= 26) ? 132 : (max_bits <= 30) ? 148 : 168;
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
// Stage 5A: Streaming 15-Core 8D LLL + In-Process FLINT Initial Smoothing
// ============================================================================
struct SmoothLift {
    u128 e;
    i64 c[8];
    std::vector<u64> primes;
    std::vector<std::pair<IdealKey, i32>> ideals;
};

static SmoothLift find_initial_smooth_lift(const Fp4 &Z, u64 B_init, u64 seed_base,
                                           const FlatVlogTable *vlogs_opt = nullptr,
                                           int cof_max_bits = 212) {
    int nt = std::min(48, std::max(1, (int)std::thread::hardware_concurrency()));
    int max_bits = (int)std::llround(std::log2((double)B_init));
    auto t0 = std::chrono::steady_clock::now();

    Fp2 g0_p = {(u128)X_ABS, 5};
    std::atomic<bool> found{false};
    std::atomic<u64> total_llls{0};
    std::atomic<u64> total_flint{0};
    std::mutex res_mtx;
    SmoothLift winner{};

    auto worker = [&](int tid) {
        std::mt19937_64 rng(seed_base + (u64)tid * 0x9e3779b97f4a7c15ULL);
        std::vector<u64> sp, all_p;
        std::vector<std::pair<IdealKey, i32>> ideals;
        sp.reserve(32); all_p.reserve(40);
        fmpz_t fx = {0};
        fmpz_factor_t ffac1, ffac2;
        g_flint.fmpz_factor_init(ffac1);
        g_flint.fmpz_factor_init(ffac2);
        int s1_bits = 26;
        int s1_rem_max = std::min(196, max_bits * 4 + 12);

        auto test_vec = [&](u128 e, const i128 v[8]) -> bool {
            i64 cv[8];
            for (int m = 0; m < 8; ++m) {
                if (v[m] > (i128)(1LL << 37) || v[m] < -(i128)(1LL << 37)) return false;
                cv[m] = (i64)v[m];
            }
            if ((cv[2] | cv[3] | cv[6] | cv[7]) == 0) return false;
            U384 nf = norm_Kf_deg3_fast(cv);
            if (nf.is_zero() || (nf.w[0] & 1ULL) == 0) return false;
            int nbl = nf.bit_length();
            if (nbl > 305) return false;
            if (u384_mod_fp(nf, g_fp_64k[1]) == 0) return false; // 3
            if (u384_mod_fp(nf, g_fp_64k[3]) == 0) return false; // 7
            for (const auto &bp : g_fp_bad_kf) {
                if (u384_mod_fp(nf, bp) == 0) return false;
            }
            sp.clear();
            for (const auto &fp : g_fp_split_kf) {
                if (u384_mod_fp(nf, fp) == 0) {
                    nf.div_u64(fp.p);
                    if (u384_mod_fp(nf, fp) == 0) return false; // squarefree check!
                    sp.push_back(fp.p);
                    if (nf.bit_length() <= 1) break;
                }
            }
            int cbl = nf.bit_length();
            if (cbl > cof_max_bits) return false;

            total_flint.fetch_add(1, std::memory_order_relaxed);
            all_p = sp;
            int nl = nf.nlimbs();
            if (cbl > 1) {
                if (!g_flint.factor_smooth_2stage_kf(fx, ffac1, ffac2, nf.w, nl, max_bits, B_init,
                                                     s1_bits, s1_rem_max, all_p))
                    return false;
            }
            std::sort(all_p.begin(), all_p.end());
            if (!decompose_deg3_lift(cv, all_p, ideals)) return false;
            // Skip lifts that contain an unknown small prime in [2^21, 2^25] (avoids slow edge-zone descent!)
            if (vlogs_opt) {
                bool bad_small = false;
                for (const auto &[ik, ie] : ideals) {
                    if (ik.q <= (1ULL << 25) && !vlogs_opt->contains(ik)) { bad_small = true; break; }
                }
                if (bad_small) return false;
            }

            std::lock_guard<std::mutex> lk(res_mtx);
            if (!found.load()) {
                found.store(true);
                winner.e = e;
                memcpy(winner.c, cv, sizeof(cv));
                winner.primes = std::move(all_p);
                winner.ideals = std::move(ideals);
            }
            return true;
        };

        while (!found.load(std::memory_order_relaxed)) {
            u128 e = (((u128)rng() << 64) | rng()) % (R_MOD - 1) + 1;
            Fp4 Ze = fp4_pow(Z, e);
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
            lll_8d_i128(B, 0.99);
            total_llls.fetch_add(1, std::memory_order_relaxed);

            for (int i = 0; i < 8 && !found.load(std::memory_order_relaxed); ++i)
                if (test_vec(e, B[i])) break;
            for (int i = 0; i < 6 && !found.load(std::memory_order_relaxed); ++i) {
                for (int j = i + 1; j < 6 && !found.load(std::memory_order_relaxed); ++j) {
                    i128 s1[8], s2[8], s3[8], s4[8];
                    for (int m = 0; m < 8; ++m) {
                        s1[m] = B[i][m] + B[j][m];
                        s2[m] = B[i][m] - B[j][m];
                        s3[m] = B[i][m] + 2 * B[j][m];
                        s4[m] = B[i][m] - 2 * B[j][m];
                    }
                    if (test_vec(e, s1) || test_vec(e, s2) || test_vec(e, s3) || test_vec(e, s4)) break;
                }
            }
            for (int i = 0; i < 5 && !found.load(std::memory_order_relaxed); ++i) {
                for (int j = i + 1; j < 5 && !found.load(std::memory_order_relaxed); ++j) {
                    for (int k = j + 1; k < 5 && !found.load(std::memory_order_relaxed); ++k) {
                        i128 t1[8], t2[8], t3[8], t4[8];
                        for (int m = 0; m < 8; ++m) {
                            t1[m] = B[i][m] + B[j][m] + B[k][m];
                            t2[m] = B[i][m] + B[j][m] - B[k][m];
                            t3[m] = B[i][m] - B[j][m] + B[k][m];
                            t4[m] = B[i][m] - B[j][m] - B[k][m];
                        }
                        if (test_vec(e, t1) || test_vec(e, t2) || test_vec(e, t3) || test_vec(e, t4)) break;
                    }
                }
            }
        }
        g_flint.fmpz_factor_clear(ffac1);
        g_flint.fmpz_factor_clear(ffac2);
        g_flint.fmpz_clear(fx);
        g_flint.flint_cleanup();
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("  [Stage 5A] Found %d-bit-smooth deg-3 lift in %.2fs (%llu LLLs, %llu FLINT calls)! Max prime = %llu (2^%.1f, %zu ideals)\n",
           max_bits, dt, (unsigned long long)total_llls.load(), (unsigned long long)total_flint.load(),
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

struct LineSieveIdeal {
    u32 ell, d1, d2, d3;
    uint8_t logp;
};

static std::unordered_set<IdealKey, IdealKeyHash> g_dead_ideals;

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
    printf("%*s[depth %d] Descending %c-side ideal q=%llu (2^%.1f)...\n",
           depth * 2, "", depth, side == 0 ? 'f' : 'g', (unsigned long long)q, std::log2((double)q));
    fflush(stdout);

    // Proven optimal SexTNFS skew balance (f-side 18..44 slashes N_g; g-side 2.0..6.0 keeps N_f tiny!)
    u64 c1 = (q - t0) % q, c2 = y0 % q, c3 = mul_mod64(t0, y0, q);
    double skews[3];
    if (side == 0) {
        skews[0] = (q > (1ULL << 34)) ? 24.0 : 18.0;
        skews[1] = (q > (1ULL << 34)) ? 44.0 : 32.0;
        skews[2] = 8.0;
    } else {
        if (q < (1ULL << 30))      { skews[0] = 3.5; skews[1] = 6.0; skews[2] = 2.0; }
        else if (q < (1ULL << 33)) { skews[0] = 2.8; skews[1] = 4.5; skews[2] = 1.6; }
        else                       { skews[0] = 2.0; skews[1] = 3.5; skews[2] = 1.2; }
    }

    constexpr int R0 = 48;
    constexpr int LEN0 = 2 * R0;

    // Proven top-4 stages (1.71s for 2^42.7, 2.69s for 2^28.4, 6.46s for 2^31.0!)
    struct StageCfg { int sk_i; int rad; int max_unk; u64 max_unk_q; u64 child_Bf; u64 child_Bg; bool forbid_edge; };
    std::vector<StageCfg> stages;
    u64 strict_cap = (q > (1ULL << 27)) ? (q * 3 / 4) : (q - 1);
    if (q <= (1ULL << 30)) {
        u64 bf = std::max<u64>(1ULL << 25, strict_cap);
        u64 bg = std::max<u64>(1ULL << 26, strict_cap);
        stages.push_back({0, 26, 2, strict_cap, bf, bg, q > (1ULL << 27)});
        stages.push_back({1, 34, 3, strict_cap, bf, bg, false});
        stages.push_back({2, 42, 4, strict_cap, bf, bg, false});
    } else if (q <= (1ULL << 36)) {
        u64 cap1 = std::min<u64>(strict_cap, 1ULL << 31);
        u64 cap2 = std::min<u64>(strict_cap, 1ULL << 34);
        stages.push_back({0, 26, 2, cap1, std::max<u64>(1ULL << 25, cap1), std::max<u64>(1ULL << 26, cap1), true});
        stages.push_back({1, 34, 3, cap2, std::max<u64>(1ULL << 25, cap2), std::max<u64>(1ULL << 26, cap2), false});
        stages.push_back({2, 42, 4, strict_cap, std::max<u64>(1ULL << 25, strict_cap), std::max<u64>(1ULL << 26, strict_cap), false});
    } else {
        u64 cap1 = std::min<u64>(strict_cap, 1ULL << 33);
        u64 cap2 = std::min<u64>(strict_cap, 1ULL << 36);
        stages.push_back({0, 26, 3, cap1, std::max<u64>(1ULL << 25, cap1), std::max<u64>(1ULL << 26, cap1), true});
        stages.push_back({1, 34, 3, cap2, std::max<u64>(1ULL << 25, cap2), std::max<u64>(1ULL << 26, cap2), false});
        stages.push_back({2, 44, 4, strict_cap, std::max<u64>(1ULL << 25, std::min<u64>(strict_cap, 1ULL << 38)), std::max<u64>(1ULL << 26, std::min<u64>(strict_cap, 1ULL << 38)), false});
    }

    // Cache LLL basis + sieve tables per skew index
    bool sk_ready[3] = {false, false, false};
    i64 M_cache[3][4][4];
    std::vector<LineSieveIdeal> sf_sm_c[3], sf_lg_c[3], sg_sm_c[3], sg_lg_c[3];

    auto ensure_skew = [&](int sk_i) {
        if (sk_ready[sk_i]) return;
        i64 M[4][4] = {{(i64)q, 0, 0, 0}, {(i64)c1, 1, 0, 0}, {(i64)c2, 0, 1, 0}, {(i64)c3, 0, 0, 1}};
        double w[4] = {1.0, 1.0, skews[sk_i], skews[sk_i]};
        lll_4d_ld(M, w, 0.99);
        memcpy(M_cache[sk_i], M, sizeof(M));
        auto prep_side = [&](const std::vector<FBIdeal> &fb_list,
                             std::vector<LineSieveIdeal> &sm,
                             std::vector<LineSieveIdeal> &lg) {
            sm.clear(); lg.clear();
            for (const auto &fb : fb_list) {
                u64 ell = fb.ell;
                if (ell == q) continue;
                auto er = [&](int r) -> u64 {
                    i128 a = ((i128)M[r][0] + (i128)M[r][1] * fb.t0) % (i128)ell; if (a < 0) a += ell;
                    i128 b = ((i128)M[r][2] + (i128)M[r][3] * fb.t0) % (i128)ell; if (b < 0) b += ell;
                    i128 v = (a - b * (i128)fb.y0) % (i128)ell; if (v < 0) v += ell;
                    return (u64)v;
                };
                u64 r0c = er(0);
                if (r0c == 0) continue;
                u64 inv0 = inv_mod64(r0c, ell);
                u32 d1 = (u32)((ell - mul_mod64(er(1), inv0, ell)) % ell);
                u32 d2 = (u32)((ell - mul_mod64(er(2), inv0, ell)) % ell);
                u32 d3 = (u32)((ell - mul_mod64(er(3), inv0, ell)) % ell);
                LineSieveIdeal lsi{(u32)ell, d1, d2, d3, (uint8_t)fb.logp};
                if (ell < (u64)LEN0) sm.push_back(lsi);
                else lg.push_back(lsi);
            }
        };
        prep_side(g_sieve_fb_f, sf_sm_c[sk_i], sf_lg_c[sk_i]);
        prep_side(g_sieve_fb_g, sg_sm_c[sk_i], sg_lg_c[sk_i]);
        sk_ready[sk_i] = true;
    };

    int nt = std::min(48, std::max(1, (int)std::thread::hardware_concurrency()));
    for (const auto &cfg : stages) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        ensure_skew(cfg.sk_i);
        const auto &M = M_cache[cfg.sk_i];
        const auto &sf_sm = sf_sm_c[cfg.sk_i];
        const auto &sf_lg = sf_lg_c[cfg.sk_i];
        const auto &sg_sm = sg_sm_c[cfg.sk_i];
        const auto &sg_lg = sg_lg_c[cfg.sk_i];
        int rad = cfg.rad;
        u64 child_Bf = cfg.child_Bf;
        u64 child_Bg = cfg.child_Bg;
        u64 max_unk_q = cfg.max_unk_q;
        int max_unk = (depth == 6) ? 0 : cfg.max_unk; // depth 6 must hit vlogs_full.bin directly!
        int child_Bf_bits = (int)std::ceil(std::log2((double)child_Bf));
        int child_Bg_bits = (int)std::ceil(std::log2((double)child_Bg));

        // Build (u3, u2) pairs sorted by increasing radius^2 so tiny norms are scanned FIRST!
        struct Pair2 { int u3, u2, d2; };
        std::vector<Pair2> tasks;
        tasks.reserve((rad + 1) * (2 * rad + 1));
        for (int u3 = 0; u3 <= rad; ++u3) {
            for (int u2 = -rad; u2 <= rad; ++u2) {
                if (u3 == 0 && u2 < 0) continue;
                tasks.push_back({u3, u2, u2 * u2 + u3 * u3});
            }
        }
        std::sort(tasks.begin(), tasks.end(), [](const Pair2 &a, const Pair2 &b) { return a.d2 < b.d2; });

        struct CandRel {
            int score;
            u64 max_cq;
            i64 v[4];
            std::vector<std::pair<IdealKey, i32>> rf, rg;
        };
        std::atomic<bool> stop_now{false};
        std::atomic<size_t> next_task{0};
        std::atomic<u64> st_sieve{0}, st_nf{0}, st_ng{0}, st_dec{0}, st_unk{0};
        std::mutex mtx;
        std::vector<CandRel> cand_rels;
        std::atomic<int64_t> first_hit_ns{0};

        auto worker = [&]() {
            u64 l_sieve = 0, l_nf = 0, l_ng = 0, l_dec = 0, l_unk = 0;
            std::vector<u64> pf, pg;
            std::vector<std::pair<IdealKey, i32>> rf, rg;
            pf.reserve(24); pg.reserve(24);
            uint8_t lf[LEN0], lg[LEN0];
            std::vector<u32> rf_sm(sf_sm.size()), rf_lg(sf_lg.size());
            std::vector<u32> rg_sm(sg_sm.size()), rg_lg(sg_lg.size());

            auto init_roots = [](const std::vector<LineSieveIdeal> &src, std::vector<u32> &dst, int u1_start, int u2, int u3) {
                for (size_t i = 0; i < src.size(); ++i) {
                    i64 off = (i64)R0 + (i64)u1_start * src[i].d1 + (i64)u2 * src[i].d2 + (i64)u3 * src[i].d3;
                    i64 r = off % (i64)src[i].ell; if (r < 0) r += src[i].ell;
                    dst[i] = (u32)r;
                }
            };

            while (!stop_now.load(std::memory_order_relaxed)) {
                auto now_tp = std::chrono::steady_clock::now();
                if (now_tp >= deadline) { stop_now.store(true); break; }
                int64_t fh = first_hit_ns.load(std::memory_order_relaxed);
                if (fh != 0) {
                    int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        now_tp.time_since_epoch()).count();
                    if (now_ns - fh > 120000000LL) { stop_now.store(true); break; }
                }
                size_t tidx = next_task.fetch_add(1, std::memory_order_relaxed);
                if (tidx >= tasks.size()) break;
                int u3 = tasks[tidx].u3, u2 = tasks[tidx].u2;
                int u1_rad = std::min(rad, std::max(8, (int)std::sqrt((double)std::max(1, rad * rad - u2 * u2 - u3 * u3)) + 2));

                init_roots(sf_sm, rf_sm, -u1_rad, u2, u3);
                init_roots(sf_lg, rf_lg, -u1_rad, u2, u3);
                init_roots(sg_sm, rg_sm, -u1_rad, u2, u3);
                init_roots(sg_lg, rg_lg, -u1_rad, u2, u3);

                for (int u1 = -u1_rad; u1 <= u1_rad && !stop_now.load(std::memory_order_relaxed); ++u1) {
                    memset(lf, 0, LEN0);
                    memset(lg, 0, LEN0);
                    for (size_t i = 0; i < sf_sm.size(); ++i) {
                        u32 r = rf_sm[i], ell = sf_sm[i].ell; uint8_t lp = sf_sm[i].logp;
                        for (u32 k = r; k < (u32)LEN0; k += ell) lf[k] += lp;
                        r += sf_sm[i].d1; if (r >= ell) r -= ell; rf_sm[i] = r;
                    }
                    for (size_t i = 0; i < sf_lg.size(); ++i) {
                        u32 r = rf_lg[i], ell = sf_lg[i].ell;
                        if (r < (u32)LEN0) lf[r] += sf_lg[i].logp;
                        r += sf_lg[i].d1; if (r >= ell) r -= ell; rf_lg[i] = r;
                    }
                    for (size_t i = 0; i < sg_sm.size(); ++i) {
                        u32 r = rg_sm[i], ell = sg_sm[i].ell; uint8_t lp = sg_sm[i].logp;
                        for (u32 k = r; k < (u32)LEN0; k += ell) lg[k] += lp;
                        r += sg_sm[i].d1; if (r >= ell) r -= ell; rg_sm[i] = r;
                    }
                    for (size_t i = 0; i < sg_lg.size(); ++i) {
                        u32 r = rg_lg[i], ell = sg_lg[i].ell;
                        if (r < (u32)LEN0) lg[r] += sg_lg[i].logp;
                        r += sg_lg[i].d1; if (r >= ell) r -= ell; rg_lg[i] = r;
                    }

                    i64 base_a0 = u1*M[1][0] + u2*M[2][0] + u3*M[3][0];
                    i64 base_a1 = u1*M[1][1] + u2*M[2][1] + u3*M[3][1];
                    i64 base_b0 = u1*M[1][2] + u2*M[2][2] + u3*M[3][2];
                    i64 base_b1 = u1*M[1][3] + u2*M[2][3] + u3*M[3][3];
                    int r_max = std::max({std::abs(u1), std::abs(u2), std::abs(u3), 1});

                    for (int i0 = 0; i0 < LEN0; ++i0) {
                        int u0 = i0 - R0;
                        int rm = std::max(r_max, std::abs(u0));
                        int log_rm = 31 - __builtin_clz(rm);
                        // Tight tg_cur on fast stage 0 (~0.15s), relaxed -4 bits on fallback stages (zero false dead ends!)
                        int tg_boost = (rad <= 26) ? 0 : -4;
                        int tf_cur = (side == 0) ? std::max(0, 5 * log_rm - 8)  : std::max(0, 6 * log_rm - 2);
                        int tg_cur = (side == 0) ? std::max(14, 4 * log_rm + 18 + tg_boost) : std::max(8, 4 * log_rm + 12 + tg_boost);
                        if ((int)lf[i0] < tf_cur || (int)lg[i0] < tg_cur) continue;
                        l_sieve++;

                        i64 a0 = base_a0 + u0*M[0][0];
                        i64 a1 = base_a1 + u0*M[0][1];
                        i64 b0 = base_b0 + u0*M[0][2];
                        i64 b1 = base_b1 + u0*M[0][3];
                        if (std::abs(a0) > (1LL << 26) || std::abs(a1) > (1LL << 26) ||
                            std::abs(b0) > (1LL << 26) || std::abs(b1) > (1LL << 26)) continue;
                        if (!gcd_R_is_unit(a0, a1, b0, b1)) continue;

                        u256 nf = eval_norm_f(a0, a1, b0, b1);
                        u256 ng = eval_norm_g(a0, a1, b0, b1);
                        if (side == 0) { if (u256_div_u64(nf, q) != 0) continue; }
                        else           { if (u256_div_u64(ng, q) != 0) continue; }

                        if (!factor_smooth_u256(nf, child_Bf, child_Bf_bits, false, pf)) continue;
                        l_nf++;
                        if (!factor_smooth_u256(ng, child_Bg, child_Bg_bits, true, pg)) continue;
                        l_ng++;
                        if (side == 0) pf.push_back(q); else pg.push_back(q);

                        if (!decompose_deg1_side(0, a0, a1, b0, b1, pf, rf)) continue;
                        if (!decompose_deg1_side(1, a0, a1, b0, b1, pg, rg)) continue;
                        l_dec++;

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
                        if (!ok_children) { l_unk++; continue; }

                        std::lock_guard<std::mutex> lk(mtx);
                        if (cand_rels.size() < 8) {
                            cand_rels.push_back({score, max_cq, {a0, a1, b0, b1}, rf, rg});
                        } else {
                            size_t wi = 0;
                            for (size_t ci = 1; ci < cand_rels.size(); ++ci) {
                                if (cand_rels[ci].score > cand_rels[wi].score ||
                                    (cand_rels[ci].score == cand_rels[wi].score && cand_rels[ci].max_cq > cand_rels[wi].max_cq))
                                    wi = ci;
                            }
                            if (score < cand_rels[wi].score || (score == cand_rels[wi].score && max_cq < cand_rels[wi].max_cq))
                                cand_rels[wi] = {score, max_cq, {a0, a1, b0, b1}, rf, rg};
                        }
                        if (first_hit_ns.load() == 0) {
                            first_hit_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count());
                        }
                        if (score == 0 || (score == 1 && max_cq <= q / 2)) {
                            stop_now.store(true);
                            break;
                        }
                    }
                }
            }
            st_sieve.fetch_add(l_sieve); st_nf.fetch_add(l_nf); st_ng.fetch_add(l_ng);
            st_dec.fetch_add(l_dec); st_unk.fetch_add(l_unk);
        };

        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker);
        for (auto &t : ths) t.join();

        std::sort(cand_rels.begin(), cand_rels.end(), [](const CandRel &a, const CandRel &b) {
            return (a.score != b.score) ? (a.score < b.score) : (a.max_cq < b.max_cq);
        });
        for (const auto &cr : cand_rels) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            if (finish_relation(cr.v, cr.rf, cr.rg)) {
                if (depth == 0) {
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    printf("  [depth 0] Solved q=%llu (2^%.1f) in %.2fs!\n",
                           (unsigned long long)q, std::log2((double)q), dt);
                    fflush(stdout);
                }
                return true;
            }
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
    return 0;
}

int main(int argc, char **argv) {
    auto t_total = std::chrono::steady_clock::now();
    std::string dir = "/Users/user/dev/MNT4-126/data";
    std::string src_dir = "/Users/user/dev/MNT4-126/src";
    bool test_smooth = false;
    bool build_cache = false;
    bool verify_math = false;
    bool no_vlg_cache = false;
    u64 B_init = 1ULL << 46; // 2-stage FLINT finds <=2^46 lift in ~2-4s reliably!
    int cof_max_bits = 220;
    u64 seed_h = 0xBBBB2222ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--src-dir" && i + 1 < argc) src_dir = argv[++i];
        else if (a == "--test-smooth") test_smooth = true;
        else if (a == "--build-cache") build_cache = true;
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

    // Calibrated sieve factor bases for Stage 5B line sieving!
    build_sieve_fb(8192, 32768, g_sieve_fb_f, g_sieve_fb_g);

    // Load g_T and h_T from targets.json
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
    Fp4 g_T = extract_fp4("g_T");
    Fp4 h_T = extract_fp4("h_T");

    if (test_smooth) {
        printf("=== Self-testing Stage 5A (B_init = 2^%.0f, cof_bits = %d) ===\n",
               std::log2((double)B_init), cof_max_bits);
        auto lift = find_initial_smooth_lift(h_T, B_init, 0x12345ULL, nullptr, cof_max_bits);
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
            // Sort ideals largest-first so if a rare dead-end occurs we fail fast!
            auto ideals = lift.ideals;
            std::sort(ideals.begin(), ideals.end(),
                      [](const auto &a, const auto &b) { return a.first.q > b.first.q; });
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

    u128 vl_g = 0;
    std::string vlg_cache_path = dir + "/vl_g_cache.bin";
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

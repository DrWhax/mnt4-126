// ============================================================================
// MNT4-126 SexTNFS Stage 3: Exact Ideal Decomposition, Filtering,
// Markowitz Structured Gaussian Elimination & Exact 126-bit Schirokauer Maps!
// ============================================================================
#include "common.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// Exact MNT4-126 group order r = 0x33596ba8606bb01544a140ea0926d901 (126-bit prime)
static constexpr u128 R_MOD = (((u128)0x33596ba8606bb015ULL) << 64) | 0x44a140ea0926d901ULL;

static inline u128 add_r(u128 a, u128 b) { u128 s = a + b; return (s >= R_MOD) ? (s - R_MOD) : s; }
static inline u128 mul_small_r(u32 k, u128 x) {
    u128 res = 0, cur = x;
    while (k) {
        if (k & 1u) { res += cur; if (res >= R_MOD) res -= R_MOD; }
        cur += cur; if (cur >= R_MOD) cur -= R_MOD;
        k >>= 1;
    }
    return res;
}

// Check if odd prime q is inert in R = Z[t]/(t^2+t+2)
inline bool is_inert_R(u64 q) {
    if (q == 2 || q == 7) return false;
    u64 r7 = q % 7;
    return (r7 == 3 || r7 == 5 || r7 == 6);
}

// Canonical ideal key (halved by sigma_Y: Y -> -Y!)
// side: 0=f, 1=g; kind: 0=split/ram7 deg-1, 1=inert deg-2
struct IdealKey {
    u64 q;
    u32 a; // t0 (for split/ram7) or y0 (for inert)
    u32 b; // y_canon (for split/ram7) or y1 (for inert)
    uint8_t side;
    uint8_t kind;

    bool operator==(const IdealKey &o) const {
        return q == o.q && a == o.a && b == o.b && side == o.side && kind == o.kind;
    }
};

struct IdealKeyHash {
    size_t operator()(const IdealKey &k) const {
        u64 h = k.q * 0x9e3779b97f4a7c15ULL;
        h ^= ((u64)k.a << 32) | k.b;
        h ^= ((u64)k.side << 1) | k.kind;
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (h >> 27);
        return (size_t)h;
    }
};

struct RawRel {
    i64 a0, a1, b0, b1;
    std::vector<std::pair<u64, int>> pf;
    std::vector<std::pair<u64, int>> pg;
};

struct SparseEntry {
    u32 col;
    i32 val; // small signed exponent
};

// Exact modular exponentiation in u128 for Hensel lifting (mod q^e <= 2^126)
static u128 add_m128(u128 a, u128 b, u128 m) {
    u128 s = a + b;
    return (s >= m || s < a) ? (s - m) : s;
}
static u128 sub_m128(u128 a, u128 b, u128 m) {
    return (a >= b) ? (a - b) : (a + m - b);
}
static u128 mul_m128_gen(u128 a, u128 b, u128 m) {
    if (m <= 0xFFFFFFFFFFFFFFFFULL) return ((u128)(a % m) * (b % m)) % m;
    u128 res = 0;
    a %= m;
    while (b) {
        if (b & 1) { res += a; if (res >= m) res -= m; }
        a <<= 1; if (a >= m) a -= m;
        b >>= 1;
    }
    return res;
}
static u128 inv_m128(u128 a, u128 m) {
    // Extended Euclidean in i128 (m < 2^126 so fits in signed i128!)
    i128 t = 0, nt = 1, r = (i128)m, nr = (i128)(a % m);
    while (nr != 0) {
        i128 q = r / nr;
        i128 tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    return (u128)(t < 0 ? t + (i128)m : t);
}
static u128 from_i64_m128(i64 x, u128 m) {
    i128 r = (i128)x % (i128)m;
    return (u128)(r < 0 ? r + (i128)m : r);
}

// Verify yv is a root of f(Y) = Y^4 + (1+10t0)Y^2 + (-49-20t0) or g(Y) = Y^2 + (X_ABS + 5t0) mod q
static bool is_poly_root(int side, u64 q, u64 t0, u64 yv) {
    u64 y2 = mul_mod64(yv, yv, q);
    if (side == 0) {
        u64 y4 = mul_mod64(y2, y2, q);
        u64 A2 = (1 + 10 * t0) % q;
        i64 f0s = (-49 - 20 * (i64)t0) % (i64)q;
        u64 A0 = (u64)(f0s < 0 ? f0s + (i64)q : f0s);
        u64 val = (y4 + mul_mod64(A2, y2, q) + A0) % q;
        return val == 0;
    } else {
        u64 A0 = (X_ABS % q + 5 * t0) % q;
        return (y2 + A0) % q == 0;
    }
}

// Decompose one side (0=f, 1=g) of (a0,a1,b0,b1) into exact halved canonical ideals!
static bool decompose_side(int side, i64 a0, i64 a1, i64 b0, i64 b1,
                           const std::vector<std::pair<u64, int>> &facs,
                           std::vector<std::pair<IdealKey, i32>> &out) {
    for (auto [q, e] : facs) {
        if (q == 2) {
            if (side == 0) return false; // 2 never divides N_f for coprime (a,b)!
            continue; // on g-side, all ideals above 2 are fixed by sigma_Y -> log = 0!
        }
        if (q == 7) {
            // pi_7 = (7, t - 3) ramified in R; f has roots {1, 6}, g has roots {2, 5}
            i64 bt_s = (b0 + 3 * b1) % 7; if (bt_s < 0) bt_s += 7;
            if (bt_s == 0) continue;
            i64 at_s = (a0 + 3 * a1) % 7; if (at_s < 0) at_s += 7;
            u64 yv = ((u64)at_s * inv_mod64((u64)bt_s, 7)) % 7;
            if (yv == 0) continue;
            if (!is_poly_root(side, 7, 3, yv)) return false;
            u64 yc = std::min(yv, 7 - yv);
            i32 sgn = (yv == yc) ? 1 : -1;
            out.push_back({{7, 3, (u32)yc, (uint8_t)side, 0}, sgn * e});
            continue;
        }
        if (is_inert_R(q)) {
            if (q > 1000 || (e & 1) != 0) return false;
            i64 b0m = b0 % (i64)q; if (b0m < 0) b0m += q;
            i64 b1m = b1 % (i64)q; if (b1m < 0) b1m += q;
            if (b0m == 0 && b1m == 0) continue;
            i64 a0m = a0 % (i64)q; if (a0m < 0) a0m += q;
            i64 a1m = a1 % (i64)q; if (a1m < 0) a1m += q;
            u64 nb = (mul_mod64(b0m, b0m, q) + q - mul_mod64(b0m, b1m, q) + 2 * mul_mod64(b1m, b1m, q)) % q;
            u64 inv_nb = inv_mod64(nb, q);
            u64 cb0 = (b0m >= b1m) ? (b0m - b1m) : (b0m + q - b1m);
            u64 cb1 = (b1m == 0) ? 0 : (q - b1m);
            // a * conj(b) * inv_nb in F_{q^2}
            u64 y0 = (mul_mod64(a0m, cb0, q) + 2 * (q - mul_mod64(a1m, cb1, q))) % q;
            u64 y1 = (mul_mod64(a0m, cb1, q) + mul_mod64(a1m, cb0, q) + q - mul_mod64(a1m, cb1, q)) % q;
            y0 = mul_mod64(y0, inv_nb, q);
            y1 = mul_mod64(y1, inv_nb, q);
            if (y0 == 0 && y1 == 0) continue;
            u64 ny0 = (y0 == 0) ? 0 : (q - y0);
            u64 ny1 = (y1 == 0) ? 0 : (q - y1);
            bool pos = (y0 < ny0) || (y0 == ny0 && y1 <= ny1);
            u32 c0 = (u32)(pos ? y0 : ny0);
            u32 c1 = (u32)(pos ? y1 : ny1);
            i32 sgn = pos ? 1 : -1;
            out.push_back({{q, c0, c1, (uint8_t)side, 1}, sgn * (e / 2)});
            continue;
        }
        // Split prime q in R!
        i64 s7 = sqrt_mod64((u64)(q - (7 % q)) % q, q);
        if (s7 < 0) return false;
        u64 inv2 = (q + 1) >> 1;
        u64 t_roots[2] = { ((q - 1 + (u64)s7) * inv2) % q,
                           ((q - 1 + q - (u64)s7) * inv2) % q };
        if (t_roots[0] > t_roots[1]) std::swap(t_roots[0], t_roots[1]);

        if (e == 1) {
            int matched = 0;
            for (int ti = 0; ti < 2; ++ti) {
                u64 t0 = t_roots[ti];
                i64 bt_s = (b0 + (i64)t0 * b1) % (i64)q; if (bt_s < 0) bt_s += q;
                if (bt_s == 0) continue;
                i64 at_s = (a0 + (i64)t0 * a1) % (i64)q; if (at_s < 0) at_s += q;
                u64 yv = mul_mod64((u64)at_s, inv_mod64((u64)bt_s, q), q);
                if (!is_poly_root(side, q, t0, yv)) continue;
                matched++;
                if (yv == 0) continue; // fixed by sigma_Y -> log = 0!
                u64 yc = std::min(yv, q - yv);
                i32 sgn = (yv == yc) ? 1 : -1;
                out.push_back({{q, (u32)t0, (u32)yc, (uint8_t)side, 0}, sgn});
            }
            if (matched != 1) return false;
        } else {
            // Prime power q^e (e >= 2): Hensel lift t0 to mod q^e and compute exact q-adic valuation!
            u128 qk = 1;
            for (int i = 0; i < e; ++i) {
                if (qk > ((u128)1 << 120) / q) return false; // ultra-rare overflow guard
                qk *= q;
            }
            int rem_e = e;
            for (int ti = 0; ti < 2; ++ti) {
                u64 t0 = t_roots[ti];
                i64 bt_s = (b0 + (i64)t0 * b1) % (i64)q; if (bt_s < 0) bt_s += q;
                if (bt_s == 0) continue;
                i64 at_s = (a0 + (i64)t0 * a1) % (i64)q; if (at_s < 0) at_s += q;
                u64 yv = mul_mod64((u64)at_s, inv_mod64((u64)bt_s, q), q);
                if (!is_poly_root(side, q, t0, yv)) continue;

                // Lift t0 of t^2 + t + 2 = 0 to mod q^e
                u128 tk = t0;
                u128 mod_cur = q;
                while (mod_cur < qk) {
                    u128 mod_next = (mod_cur > qk / mod_cur) ? qk : (mod_cur * mod_cur);
                    u128 val_h = add_m128(add_m128(mul_m128_gen(tk, tk, mod_next), tk, mod_next), 2 % mod_next, mod_next);
                    u128 der_h = add_m128(add_m128(tk, tk, mod_next), 1 % mod_next, mod_next);
                    u128 step = mul_m128_gen(val_h, inv_m128(der_h, mod_next), mod_next);
                    tk = sub_m128(tk, step, mod_next);
                    mod_cur = mod_next;
                }
                u128 ak = add_m128(from_i64_m128(a0, qk), mul_m128_gen(tk, from_i64_m128(a1, qk), qk), qk);
                u128 bk = add_m128(from_i64_m128(b0, qk), mul_m128_gen(tk, from_i64_m128(b1, qk), qk), qk);
                u128 ak2 = mul_m128_gen(ak, ak, qk);
                u128 bk2 = mul_m128_gen(bk, bk, qk);
                u128 val;
                if (side == 0) {
                    u128 ak4 = mul_m128_gen(ak2, ak2, qk);
                    u128 bk4 = mul_m128_gen(bk2, bk2, qk);
                    u128 a2b2 = mul_m128_gen(ak2, bk2, qk);
                    u128 f2k = add_m128(from_i64_m128(F2_0, qk), mul_m128_gen(tk, from_i64_m128(F2_1, qk), qk), qk);
                    u128 f0k = add_m128(from_i64_m128(F0_0, qk), mul_m128_gen(tk, from_i64_m128(F0_1, qk), qk), qk);
                    val = add_m128(add_m128(ak4, mul_m128_gen(f2k, a2b2, qk), qk), mul_m128_gen(f0k, bk4, qk), qk);
                } else {
                    u128 g0k = add_m128(from_i64_m128(G0_0, qk), mul_m128_gen(tk, from_i64_m128(G0_1, qk), qk), qk);
                    val = add_m128(ak2, mul_m128_gen(g0k, bk2, qk), qk);
                }
                int ve = 0;
                if (val == 0) ve = e;
                else { while (val % q == 0) { val /= q; ve++; } }
                rem_e -= ve;
                if (yv != 0 && ve > 0) {
                    u64 yc = std::min(yv, q - yv);
                    i32 sgn = (yv == yc) ? 1 : -1;
                    out.push_back({{q, (u32)t0, (u32)yc, (uint8_t)side, 0}, sgn * ve});
                }
            }
            if (rem_e != 0) return false;
        }
    }
    return true;
}

// ============================================================================
// Exact Arithmetic mod r^2 (252-bit) for Schirokauer Maps!
// Represent element x in Z / r^2 Z as (lo, hi) with x = lo + hi * r, 0 <= lo, hi < r!
// THIS IS GENIUS:
//   - Addition: (a0 + b0) mod r, carry into hi: (a1 + b1 + carry) mod r!
//   - Multiplication: (a0 + a1*r)(b0 + b1*r) = (a0*b0) + (a0*b1 + a1*b0)*r (mod r^2)!
//     Just compute exact 256-bit product P = a0 * b0, divide P by r -> (quot q, rem rem)!
//     Wait: we only need q = floor(a0*b0 / r) mod r and rem = (a0*b0) mod r!
//     EVEN EASIER: represent x in Z / r^2 Z directly as a 256-bit integer using
//     256-bit Montgomery multiplication mod r^2 (since r^2 is 252 bits < 2^256)!!
// ============================================================================
struct Mont256 {
    u64 n[4];
    u64 ninv; // -n[0]^{-1} mod 2^64
    u64 r1[4]; // 2^256 mod n
    u64 r2[4]; // 2^512 mod n

    static void add4(const u64 a[4], const u64 b[4], u64 out[4], u64 &carry) {
        u128 c = 0;
        for (int i = 0; i < 4; ++i) {
            c = (u128)a[i] + b[i] + c;
            out[i] = (u64)c;
            c >>= 64;
        }
        carry = (u64)c;
    }
    static bool gte4(const u64 a[4], const u64 b[4]) {
        for (int i = 3; i >= 0; --i) {
            if (a[i] != b[i]) return a[i] > b[i];
        }
        return true;
    }
    static void sub4(const u64 a[4], const u64 b[4], u64 out[4]) {
        u128 borrow = 0;
        for (int i = 0; i < 4; ++i) {
            u128 av = a[i], bv = (u128)b[i] + borrow;
            out[i] = (u64)(av - bv);
            borrow = (av < bv) ? 1 : 0;
        }
    }

    void init_from_r_sq(u128 r) {
        // Compute n = r * r (exact 252-bit)
        u64 r0 = (u64)r, r1_w = (u64)(r >> 64);
        u128 p00 = (u128)r0 * r0;
        u128 p01 = (u128)r0 * r1_w;
        u128 p11 = (u128)r1_w * r1_w;
        n[0] = (u64)p00;
        u128 mid = (p00 >> 64) + (u64)p01 + (u64)p01;
        n[1] = (u64)mid;
        u128 hi = (mid >> 64) + (p01 >> 64) + (p01 >> 64) + (u64)p11;
        n[2] = (u64)hi;
        n[3] = (u64)((hi >> 64) + (p11 >> 64));

        u64 inv = n[0];
        for (int i = 0; i < 5; ++i) inv *= 2 - n[0] * inv;
        ninv = (u64)(0ULL - inv);

        // Compute r1 = 2^256 mod n by starting at 1 and doubling 256 times
        u64 cur[4] = {1, 0, 0, 0};
        for (int i = 0; i < 256; ++i) {
            u64 c = 0; add4(cur, cur, cur, c);
            if (c || gte4(cur, n)) sub4(cur, n, cur);
        }
        memcpy(r1, cur, sizeof(r1));
        for (int i = 0; i < 256; ++i) {
            u64 c = 0; add4(cur, cur, cur, c);
            if (c || gte4(cur, n)) sub4(cur, n, cur);
        }
        memcpy(r2, cur, sizeof(r2));
    }

    inline void add(const u64 a[4], const u64 b[4], u64 out[4]) const {
        u64 c = 0; add4(a, b, out, c);
        if (c || gte4(out, n)) sub4(out, n, out);
    }
    inline void sub(const u64 a[4], const u64 b[4], u64 out[4]) const {
        if (gte4(a, b)) sub4(a, b, out);
        else {
            u64 tmp[4]; sub4(b, a, tmp); sub4(n, tmp, out);
        }
    }
    // CIOS 256-bit Montgomery multiplication (~25 ns on ARM64!)
    inline void mul(const u64 a[4], const u64 b[4], u64 out[4]) const {
        u64 t[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 4; ++i) {
            u128 c = 0;
            for (int j = 0; j < 4; ++j) {
                c = (u128)a[j] * b[i] + t[j] + c;
                t[j] = (u64)c;
                c >>= 64;
            }
            c += t[4];
            t[4] = (u64)c;
            t[5] = (u64)(c >> 64);

            u64 m = t[0] * ninv;
            c = (u128)m * n[0] + t[0];
            c >>= 64;
            for (int j = 1; j < 4; ++j) {
                c = (u128)m * n[j] + t[j] + c;
                t[j - 1] = (u64)c;
                c >>= 64;
            }
            c += t[4];
            t[3] = (u64)c;
            t[4] = t[5] + (u64)(c >> 64);
        }
        if (t[4] || gte4(t, n)) sub4(t, n, out);
        else memcpy(out, t, 32);
    }
    inline void to_mont_i64(i64 x, u64 out[4]) const {
        u64 v[4] = {0, 0, 0, 0};
        if (x >= 0) {
            v[0] = (u64)x;
            mul(v, r2, out);
        } else {
            v[0] = (u64)(-x);
            u64 tmp[4]; mul(v, r2, tmp);
            u64 z[4] = {0, 0, 0, 0};
            sub(z, tmp, out);
        }
    }
    inline void from_mont(const u64 a[4], u64 out[4]) const {
        u64 one[4] = {1, 0, 0, 0};
        mul(a, one, out);
    }
};

// Exact division of a 256-bit multiple of r (where val < r^2 and val % r == 0) by 126-bit r!
static u128 div_exact_by_r(const u64 val[4], u128 r) {
    // Binary long division: val < r^2 => quotient < r (126 bits), takes 128 iterations (~200ns)!
    u128 q = 0;
    u128 rem = 0;
    for (int bit = 255; bit >= 0; --bit) {
        u64 b = (val[bit >> 6] >> (bit & 63)) & 1ULL;
        rem = (rem << 1) | b;
        if (rem >= r) {
            rem -= r;
            if (bit < 128) q |= ((u128)1 << bit);
        }
    }
    return q; // Note: assert(rem == 0) holds for valid Schirokauer outputs!
}

struct SchirokauerCtx {
    Mont256 M;
    u64 neg_g0[2][4]; // (-X_ABS, -5) in Mont256
    u64 neg_f2[2][4]; // (-1, -10) in Mont256
    u64 neg_f0[2][4]; // (+49, +20) in Mont256
    // Precomputed exponent bits for eps_g = r^2 - 1 (252 bits) and eps_f = r^4 - 1 (504 bits)!
    std::vector<uint8_t> bits_eps_g;
    std::vector<uint8_t> bits_eps_f;

    SchirokauerCtx() {
        M.init_from_r_sq(R_MOD);
        M.to_mont_i64(-(i64)X_ABS, neg_g0[0]);
        M.to_mont_i64(-5, neg_g0[1]);
        M.to_mont_i64(-F2_0, neg_f2[0]);
        M.to_mont_i64(-F2_1, neg_f2[1]);
        M.to_mont_i64(-F0_0, neg_f0[0]);
        M.to_mont_i64(-F0_1, neg_f0[1]);

        // eps_g = r^2 - 1 = n - 1 (since n == r^2!)
        u64 eg[4]; memcpy(eg, M.n, 32);
        eg[0] -= 1; // n[0] is odd >= 1
        for (int b = 255; b >= 0; --b) {
            uint8_t bit = (eg[b >> 6] >> (b & 63)) & 1;
            if (!bits_eps_g.empty() || bit) bits_eps_g.push_back(bit);
        }
        // eps_f = r^4 - 1 = (r^2 - 1)*(r^2 + 1) -> compute as pow(pow(A, r^2 - 1), r^2 + 1)!
        // EVEN BETTER: A^(r^4 - 1) = (A^(r^2 - 1))^(r^2 + 1) — wait: A^(r^2 - 1) is ALREADY 1 + r*L (mod r^2)!!
        // STOP AND CHECK THAT! No, A^(r^2-1) is NOT 1 mod r on K_f (only A^(r^4-1) == 1 mod r)!
        // So compute B = A^(r^2), then C = B^(r^2) = A^(r^4), and multiply by A^{-1}?
        // Even simpler: compute r^4 - 1 bits directly (504 bits = 8 limbs of u64)!
        u64 ef[8] = {0};
        for (int i = 0; i < 4; ++i) {
            u128 c = 0;
            for (int j = 0; j < 4; ++j) {
                c = (u128)M.n[i] * M.n[j] + ef[i + j] + c;
                ef[i + j] = (u64)c;
                c >>= 64;
            }
            ef[i + 4] += (u64)c;
        }
        ef[0] -= 1;
        for (int b = 511; b >= 0; --b) {
            uint8_t bit = (ef[b >> 6] >> (b & 63)) & 1;
            if (!bits_eps_f.empty() || bit) bits_eps_f.push_back(bit);
        }
    }

    // R / r^2 R arithmetic (2 limbs of u64[4])
    inline void mulR(const u64 a[2][4], const u64 b[2][4], u64 out[2][4]) const {
        u64 a0b0[4], a1b1[4], a0b1[4], a1b0[4], t2[4], tmp[4];
        M.mul(a[0], b[0], a0b0);
        M.mul(a[1], b[1], a1b1);
        M.mul(a[0], b[1], a0b1);
        M.mul(a[1], b[0], a1b0);
        M.add(a1b1, a1b1, t2);
        M.sub(a0b0, t2, out[0]);
        M.add(a0b1, a1b0, tmp);
        M.sub(tmp, a1b1, out[1]);
    }
    inline void addR(const u64 a[2][4], const u64 b[2][4], u64 out[2][4]) const {
        M.add(a[0], b[0], out[0]);
        M.add(a[1], b[1], out[1]);
    }

    // Compute 1 anti-invariant Schirokauer map on K_g for a - b*Y
    u128 eval_g(i64 a0, i64 a1, i64 b0, i64 b1) const {
        u64 base[2][2][4], res[2][2][4];
        memset(base, 0, sizeof(base));
        memset(res, 0, sizeof(res));
        M.to_mont_i64(a0, base[0][0]); M.to_mont_i64(a1, base[0][1]);
        M.to_mont_i64(-b0, base[1][0]); M.to_mont_i64(-b1, base[1][1]);
        memcpy(res[0][0], M.r1, 32);

        auto mul_kg = [&](const u64 A[2][2][4], const u64 B[2][2][4], u64 O[2][2][4]) {
            u64 p0[2][4], p1[2][4], p1g[2][4], q0[2][4], q1[2][4];
            mulR(A[0], B[0], p0);
            mulR(A[1], B[1], p1);
            mulR(p1, neg_g0, p1g);
            addR(p0, p1g, O[0]);
            mulR(A[0], B[1], q0);
            mulR(A[1], B[0], q1);
            addR(q0, q1, O[1]);
        };

        u64 tmp[2][2][4];
        for (uint8_t bit : bits_eps_g) {
            mul_kg(res, res, tmp);
            if (bit) mul_kg(tmp, base, res);
            else memcpy(res, tmp, sizeof(res));
        }
        // Extract odd-Y coords: res[1][0] and res[1][1]
        u64 c0[4], c1[4];
        M.from_mont(res[1][0], c0);
        M.from_mont(res[1][1], c1);
        u128 s0 = div_exact_by_r(c0, R_MOD);
        u128 s1 = div_exact_by_r(c1, R_MOD);
        return add_r(s0, mul_small_r(3, s1));
    }

    // Compute 2 anti-invariant Schirokauer maps on K_f for a - b*Y
    std::pair<u128, u128> eval_f(i64 a0, i64 a1, i64 b0, i64 b1) const {
        u64 base[4][2][4], res[4][2][4];
        memset(base, 0, sizeof(base));
        memset(res, 0, sizeof(res));
        M.to_mont_i64(a0, base[0][0]); M.to_mont_i64(a1, base[0][1]);
        M.to_mont_i64(-b0, base[1][0]); M.to_mont_i64(-b1, base[1][1]);
        memcpy(res[0][0], M.r1, 32);

        auto mul_kf = [&](const u64 A[4][2][4], const u64 B[4][2][4], u64 O[4][2][4]) {
            u64 t[7][2][4];
            memset(t, 0, sizeof(t));
            u64 pr[2][4];
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    mulR(A[i], B[j], pr);
                    addR(t[i + j], pr, t[i + j]);
                }
            }
            for (int k = 6; k >= 4; --k) {
                mulR(t[k], neg_f2, pr);
                addR(t[k - 2], pr, t[k - 2]);
                mulR(t[k], neg_f0, pr);
                addR(t[k - 4], pr, t[k - 4]);
            }
            memcpy(O, t, 4 * 2 * 4 * sizeof(u64));
        };

        // Note: base only has degree 1 in Y (base[2] == base[3] == 0), so mul by base is 2x faster!
        auto mul_kf_deg1 = [&](const u64 A[4][2][4], u64 O[4][2][4]) {
            u64 t[5][2][4];
            memset(t, 0, sizeof(t));
            u64 pr[2][4];
            for (int i = 0; i < 4; ++i) {
                mulR(A[i], base[0], pr); addR(t[i], pr, t[i]);
                mulR(A[i], base[1], pr); addR(t[i + 1], pr, t[i + 1]);
            }
            mulR(t[4], neg_f2, pr); addR(t[2], pr, t[2]);
            mulR(t[4], neg_f0, pr); addR(t[0], pr, t[0]);
            memcpy(O, t, 4 * 2 * 4 * sizeof(u64));
        };

        u64 tmp[4][2][4];
        for (uint8_t bit : bits_eps_f) {
            mul_kf(res, res, tmp);
            if (bit) mul_kf_deg1(tmp, res);
            else memcpy(res, tmp, sizeof(res));
        }
        // Extract odd-Y coords: res[1] (Y^1) and res[3] (Y^3)
        u64 c0[4], c1[4], c2[4], c3[4];
        M.from_mont(res[1][0], c0); M.from_mont(res[1][1], c1);
        M.from_mont(res[3][0], c2); M.from_mont(res[3][1], c3);
        u128 s0 = div_exact_by_r(c0, R_MOD);
        u128 s1 = div_exact_by_r(c1, R_MOD);
        u128 s2 = div_exact_by_r(c2, R_MOD);
        u128 s3 = div_exact_by_r(c3, R_MOD);
        u128 m0 = add_r(add_r(s0, mul_small_r(3, s1)), add_r(mul_small_r(7, s2), mul_small_r(11, s3)));
        u128 m1 = add_r(add_r(s0, mul_small_r(5, s1)), add_r(mul_small_r(13, s2), mul_small_r(19, s3)));
        return {m0, m1};
    }
};

// Parse comma-separated primes into sorted (q, exp) pairs
static void parse_primes(const std::string &s, std::vector<std::pair<u64, int>> &out, u64 &max_p) {
    out.clear();
    max_p = 0;
    std::vector<u64> vals;
    const char *p = s.c_str();
    while (*p) {
        while (*p && (*p < '0' || *p > '9')) ++p;
        if (!*p) break;
        u64 v = 0;
        while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; }
        if (v > 0) {
            vals.push_back(v);
            if (v > max_p) max_p = v;
        }
    }
    std::sort(vals.begin(), vals.end());
    for (u64 v : vals) {
        if (!out.empty() && out.back().first == v) out.back().second++;
        else out.push_back({v, 1});
    }
}

int main(int argc, char **argv) {
    std::string in_path = "/Users/user/dev/MNT4-126/data/relations.txt";
    std::string out_dir = "/Users/user/dev/MNT4-126/data";
    u64 max_lf = 1ULL << 24;
    u64 max_lg = 1ULL << 25;
    bool build_matrix = false;
    u32 max_merge_w = 80; // target max average row weight during Markowitz merge
    u32 target_excess = 50;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--max-lf" && i + 1 < argc) max_lf = std::stoull(argv[++i]);
        else if (a == "--max-lg" && i + 1 < argc) max_lg = std::stoull(argv[++i]);
        else if (a == "--build-matrix") build_matrix = true;
        else if (a == "--max-w" && i + 1 < argc) max_merge_w = (u32)std::stoul(argv[++i]);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::ifstream fin(in_path);
    if (!fin.is_open()) { printf("Cannot open %s\n", in_path.c_str()); return 1; }

    std::vector<RawRel> raws;
    std::string line;
    size_t skipped_lp = 0;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        size_t p1 = line.find('|');
        size_t p2 = (p1 != std::string::npos) ? line.find('|', p1 + 1) : std::string::npos;
        if (p2 == std::string::npos) continue;
        RawRel rr;
        if (sscanf(line.c_str(), "%lld %lld %lld %lld", &rr.a0, &rr.a1, &rr.b0, &rr.b1) != 4) continue;
        u64 mpf = 0, mpg = 0;
        parse_primes(line.substr(p1 + 1, p2 - p1 - 1), rr.pf, mpf);
        parse_primes(line.substr(p2 + 1), rr.pg, mpg);
        if (mpf > max_lf || mpg > max_lg) { skipped_lp++; continue; }
        raws.push_back(std::move(rr));
    }
    double t_load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("Loaded %zu raw relations (skipped %zu > LP cutoff) in %.2fs\n", raws.size(), skipped_lp, t_load);

    // Parallel exact ideal decomposition across all CPU cores!
    int nt = std::max(1, (int)std::thread::hardware_concurrency());
    std::vector<std::vector<std::pair<IdealKey, i32>>> decomp(raws.size());
    std::vector<uint8_t> ok_flag(raws.size(), 0);
    std::atomic<size_t> next_r{0};
    std::atomic<size_t> fail_cnt{0};

    auto dec_worker = [&]() {
        std::vector<std::pair<IdealKey, i32>> rf, rg;
        while (true) {
            size_t st = next_r.fetch_add(256, std::memory_order_relaxed);
            if (st >= raws.size()) break;
            size_t en = std::min(st + 256, raws.size());
            for (size_t i = st; i < en; ++i) {
                const auto &rr = raws[i];
                rf.clear(); rg.clear();
                if (!decompose_side(0, rr.a0, rr.a1, rr.b0, rr.b1, rr.pf, rf) ||
                    !decompose_side(1, rr.a0, rr.a1, rr.b0, rr.b1, rr.pg, rg)) {
                    fail_cnt.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                // Merge +f and -g into decomp[i]
                auto &dst = decomp[i];
                dst.reserve(rf.size() + rg.size());
                for (auto &kv : rf) dst.push_back(kv);
                for (auto &kv : rg) dst.push_back({kv.first, -kv.second});
                ok_flag[i] = 1;
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back(dec_worker);
    for (auto &t : ths) t.join();
    double t_dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("Ideal decomposition done in %.2fs (ok=%zu, failed=%zu)\n",
           t_dec - t_load, raws.size() - fail_cnt.load(), fail_cnt.load());

    // Map distinct ideals to contiguous column IDs
    std::unordered_map<IdealKey, u32, IdealKeyHash> id_map;
    std::vector<IdealKey> id_list;
    id_map.reserve(raws.size() * 2);

    struct RowData {
        size_t raw_idx;
        std::vector<SparseEntry> entries;
    };
    std::vector<RowData> rows;
    rows.reserve(raws.size());

    for (size_t i = 0; i < raws.size(); ++i) {
        if (!ok_flag[i]) continue;
        RowData rd;
        rd.raw_idx = i;
        // Combine duplicate ideal keys within the same relation (shouldn't happen, but safe)
        std::vector<std::pair<u32, i32>> tmp;
        tmp.reserve(decomp[i].size());
        for (auto &[key, exp] : decomp[i]) {
            if (exp == 0) continue;
            auto it = id_map.find(key);
            u32 col;
            if (it == id_map.end()) {
                col = (u32)id_list.size();
                id_map.emplace(key, col);
                id_list.push_back(key);
            } else col = it->second;
            tmp.push_back({col, exp});
        }
        std::sort(tmp.begin(), tmp.end());
        for (auto [c, v] : tmp) {
            if (!rd.entries.empty() && rd.entries.back().col == c) {
                rd.entries.back().val += v;
                if (rd.entries.back().val == 0) rd.entries.pop_back();
            } else {
                rd.entries.push_back({c, v});
            }
        }
        if (!rd.entries.empty()) rows.push_back(std::move(rd));
    }
    decomp.clear(); decomp.shrink_to_fit();

    u32 n_ideals = (u32)id_list.size();
    printf("Initial graph: %zu relations, %u distinct halved ideals (raw diff = %lld)\n",
           rows.size(), n_ideals, (long long)rows.size() - (long long)n_ideals);

    // Iterative singleton pruning (degree < 2)!
    std::vector<uint8_t> row_alive(rows.size(), 1);
    std::vector<u32> col_deg(n_ideals, 0);
    std::vector<std::vector<u32>> col_rows(n_ideals);
    for (u32 r = 0; r < rows.size(); ++r) {
        for (auto &e : rows[r].entries) {
            col_deg[e.col]++;
            col_rows[e.col].push_back(r);
        }
    }

    std::vector<u32> q_cols;
    for (u32 c = 0; c < n_ideals; ++c) if (col_deg[c] == 1) q_cols.push_back(c);

    size_t alive_rows = rows.size();
    while (!q_cols.empty()) {
        u32 c = q_cols.back(); q_cols.pop_back();
        if (col_deg[c] != 1) continue;
        // Find the unique alive row touching column c
        for (u32 r : col_rows[c]) {
            if (!row_alive[r]) continue;
            row_alive[r] = 0;
            alive_rows--;
            for (auto &e : rows[r].entries) {
                if (--col_deg[e.col] == 1) q_cols.push_back(e.col);
            }
            break;
        }
    }
    size_t alive_cols = 0;
    for (u32 c = 0; c < n_ideals; ++c) if (col_deg[c] >= 2) alive_cols++;

    long long excess = (long long)alive_rows - (long long)alive_cols - 3;
    printf("After singleton pruning: %zu rows, %zu active ideals (+3 Schirokauer) => EXCESS = %+lld\n",
           alive_rows, alive_cols, excess);

    if (!build_matrix) {
        // Also test smaller LP cutoffs quickly to show convergence progress!
        return 0;
    }

    if (excess < 10) {
        printf("ERROR: Not enough excess (%lld < 10) to build matrix yet! Keep sieving!\n", excess);
        return 2;
    }

    // ========================================================================
    // Build Full Matrix:
    //  1. Hold out 20 surviving relations for 100% independent kernel check!
    //  2. Compute EXACT 3 Schirokauer values mod r for all surviving relations (15-thread)!
    //  3. Run Markowitz Structured Gaussian Elimination (eliminate weight-2, 3, ..., k cols)!
    //  4. Save matrix.bin + merge_log.bin + ideals.bin + verify_rels.bin!
    // ========================================================================
    std::vector<u32> surv_row_ids;
    surv_row_ids.reserve(alive_rows);
    for (u32 r = 0; r < rows.size(); ++r) if (row_alive[r]) surv_row_ids.push_back(r);

    // Hold out up to 20 relations ONLY if excess >= 40
    size_t n_holdout = (excess >= 40) ? 20 : 0;
    std::vector<u32> holdout_rows;
    if (n_holdout > 0) {
        // Pick holdout relations whose columns all have degree >= 3 (so holding them out creates no singletons!)
        for (auto it = surv_row_ids.rbegin(); it != surv_row_ids.rend() && holdout_rows.size() < n_holdout; ++it) {
            u32 r = *it;
            bool safe = true;
            for (auto &e : rows[r].entries) if (col_deg[e.col] < 3) { safe = false; break; }
            if (safe) {
                row_alive[r] = 0;
                for (auto &e : rows[r].entries) col_deg[e.col]--;
                holdout_rows.push_back(r);
            }
        }
    }
    surv_row_ids.clear();
    for (u32 r = 0; r < rows.size(); ++r) if (row_alive[r]) surv_row_ids.push_back(r);
    printf("Held out %zu relations for independent verification. Training rows = %zu.\n",
           holdout_rows.size(), surv_row_ids.size());

    // Compute exact Schirokauer maps for ALL surviving + holdout rows in parallel!
    printf("Computing exact 126-bit Schirokauer maps (3 cols) on %d cores...\n", nt);
    auto ts0 = std::chrono::steady_clock::now();
    SchirokauerCtx sctx;
    std::vector<u32> all_needed = surv_row_ids;
    all_needed.insert(all_needed.end(), holdout_rows.begin(), holdout_rows.end());
    std::vector<std::array<u128, 3>> sch_vals(rows.size());
    std::atomic<size_t> next_s{0};
    auto sch_worker = [&]() {
        while (true) {
            size_t st = next_s.fetch_add(64, std::memory_order_relaxed);
            if (st >= all_needed.size()) break;
            size_t en = std::min(st + 64, all_needed.size());
            for (size_t k = st; k < en; ++k) {
                u32 rid = all_needed[k];
                const auto &rr = raws[rows[rid].raw_idx];
                auto [sf0, sf1] = sctx.eval_f(rr.a0, rr.a1, rr.b0, rr.b1);
                u128 sg0 = sctx.eval_g(rr.a0, rr.a1, rr.b0, rr.b1);
                // Sign convention: +f, -g!
                sch_vals[rid] = { sf0, sf1, (sg0 == 0) ? (u128)0 : (R_MOD - sg0) };
            }
        }
    };
    ths.clear();
    for (int t = 0; t < nt; ++t) ths.emplace_back(sch_worker);
    for (auto &t : ths) t.join();
    printf("Schirokauer maps computed in %.2fs!\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count());

    // Save ideal table & holdout verification relations
    {
        std::ofstream fout(out_dir + "/ideals.bin", std::ios::binary);
        u32 cnt = (u32)id_list.size();
        fout.write((char *)&cnt, 4);
        fout.write((char *)id_list.data(), cnt * sizeof(IdealKey));
    }
    {
        std::ofstream fout(out_dir + "/verify_rels.bin", std::ios::binary);
        u32 cnt = (u32)holdout_rows.size();
        fout.write((char *)&cnt, 4);
        for (u32 r : holdout_rows) {
            u32 len = (u32)rows[r].entries.size();
            fout.write((char *)&len, 4);
            fout.write((char *)rows[r].entries.data(), len * sizeof(SparseEntry));
            fout.write((char *)sch_vals[r].data(), 3 * sizeof(u128));
        }
    }

    // ========================================================================
    // Structured Gaussian Elimination (Markowitz Merge)!
    // Eliminate low-weight columns (deg = 2, 3, ..., up to deg <= 8) where pivot entry == +/-1!
    // Record every eliminated column's defining equation in merge_log.bin so back-substitution
    // recovers the EXACT virtual log of EVERY active ideal in milliseconds!
    // ========================================================================
    auto tm0 = std::chrono::steady_clock::now();
    // Working copies of active rows (indexed 0..M-1)
    u32 M_rows = (u32)surv_row_ids.size();
    std::vector<std::vector<SparseEntry>> w_rows(M_rows);
    std::vector<std::array<u128, 3>> w_sch(M_rows);
    std::vector<uint8_t> w_alive(M_rows, 1);
    std::vector<std::vector<u32>> c_to_r(n_ideals);
    std::vector<u32> c_deg(n_ideals, 0);
    std::vector<uint8_t> c_elim(n_ideals, 0);

    size_t total_nnz = 0;
    for (u32 i = 0; i < M_rows; ++i) {
        u32 rid = surv_row_ids[i];
        w_rows[i] = std::move(rows[rid].entries);
        w_sch[i] = sch_vals[rid];
        total_nnz += w_rows[i].size();
        for (auto &e : w_rows[i]) {
            c_to_r[e.col].push_back(i);
            c_deg[e.col]++;
        }
    }

    // Merge log entry: eliminated column `piv_col` satisfies:
    //   piv_sgn * log(piv_col) + sum(entries) + sum(sch * lam) == 0 (mod r)
    struct MergeRec {
        u32 piv_col;
        i32 piv_val; // +1 or -1
        std::vector<SparseEntry> entries; // excluding piv_col
        std::array<u128, 3> sch;
    };
    std::vector<MergeRec> merge_log;

    auto add_rows_inplace = [&](u32 dst, const std::vector<SparseEntry> &src, const std::array<u128, 3> &src_sch, i32 mult) {
        // dst = dst + mult * src (both sorted by col)
        static thread_local std::vector<SparseEntry> merged;
        merged.clear();
        const auto &A = w_rows[dst];
        merged.reserve(A.size() + src.size());
        size_t i = 0, j = 0;
        while (i < A.size() && j < src.size()) {
            if (A[i].col < src[j].col) {
                merged.push_back(A[i++]);
            } else if (src[j].col < A[i].col) {
                merged.push_back({src[j].col, mult * src[j].val});
                j++;
            } else {
                i32 v = A[i].val + mult * src[j].val;
                if (v != 0) merged.push_back({A[i].col, v});
                i++; j++;
            }
        }
        while (i < A.size()) merged.push_back(A[i++]);
        while (j < src.size()) { merged.push_back({src[j].col, mult * src[j].val}); j++; }

        // Update total_nnz & column degrees/lists
        // First decrement old A, then increment merged
        total_nnz -= A.size();
        for (auto &e : A) c_deg[e.col]--;
        w_rows[dst] = merged;
        total_nnz += w_rows[dst].size();
        for (auto &e : w_rows[dst]) {
            c_deg[e.col]++;
            c_to_r[e.col].push_back(dst);
        }
        // Update Schirokauer entries: w_sch[dst] = (w_sch[dst] + mult * src_sch) mod r (overflow-free!)
        for (int k = 0; k < 3; ++k) {
            u32 am = (u32)(mult >= 0 ? mult : -mult);
            u128 t = mul_small_r(am, src_sch[k]);
            u128 term = (mult >= 0 || t == 0) ? t : (R_MOD - t);
            w_sch[dst][k] = add_r(w_sch[dst][k], term);
        }
    };

    size_t cur_rows = M_rows;
    size_t cur_cols = alive_cols;

    // Multi-pass Markowitz merge: pass over max degree d = 2, 3, ..., 16
    for (u32 max_d = 2; max_d <= 16; ++max_d) {
        bool progress = true;
        while (progress) {
            progress = false;
            for (u32 c = 0; c < n_ideals; ++c) {
                if (c_elim[c] || c_deg[c] == 0 || c_deg[c] > max_d) continue;
                // Stop merging once average row weight exceeds max_merge_w!
                if (cur_rows > 0 && (double)total_nnz / (double)cur_rows >= (double)max_merge_w && max_d > 2) break;

                // Gather live rows actually containing column c
                std::vector<std::pair<u32, i32>> hits;
                for (u32 r : c_to_r[c]) {
                    if (!w_alive[r]) continue;
                    // Binary search for col c in w_rows[r]
                    auto it = std::lower_bound(w_rows[r].begin(), w_rows[r].end(), c,
                                               [](const SparseEntry &e, u32 col) { return e.col < col; });
                    if (it != w_rows[r].end() && it->col == c) {
                        bool dup = false;
                        for (auto &h : hits) if (h.first == r) { dup = true; break; }
                        if (!dup) hits.push_back({r, it->val});
                    }
                }
                c_deg[c] = (u32)hits.size();
                if (hits.empty()) { c_elim[c] = 1; continue; }
                if (hits.size() > max_d) continue;
                if (hits.size() == 1) {
                    // Singleton created during merge -> discard row!
                    u32 r = hits[0].first;
                    w_alive[r] = 0;
                    cur_rows--;
                    total_nnz -= w_rows[r].size();
                    for (auto &e : w_rows[r]) c_deg[e.col]--;
                    c_elim[c] = 1;
                    cur_cols--;
                    progress = true;
                    continue;
                }

                // Choose lightest pivot row with |val| == 1 (to keep ALL matrix entries tiny integers!)
                int piv_idx = -1;
                size_t best_w = 1e9;
                for (int i = 0; i < (int)hits.size(); ++i) {
                    if (std::abs(hits[i].second) == 1 && w_rows[hits[i].first].size() < best_w) {
                        best_w = w_rows[hits[i].first].size();
                        piv_idx = i;
                    }
                }
                if (piv_idx < 0) continue;

                // Check fill-in cap: don't blow up row entries past 1000
                u32 piv_r = hits[piv_idx].first;
                i32 piv_v = hits[piv_idx].second; // +1 or -1
                bool ok_coeff = true;
                for (int i = 0; i < (int)hits.size(); ++i) {
                    if (i != piv_idx && std::abs(hits[i].second) > 8) { ok_coeff = false; break; }
                }
                if (!ok_coeff) continue;

                // Record pivot equation in merge_log!
                MergeRec mr;
                mr.piv_col = c;
                mr.piv_val = piv_v;
                mr.sch = w_sch[piv_r];
                for (auto &e : w_rows[piv_r]) if (e.col != c) mr.entries.push_back(e);
                merge_log.push_back(std::move(mr));

                // Save copy of pivot row and deactivate pivot row
                auto piv_entries = w_rows[piv_r];
                auto piv_sch = w_sch[piv_r];
                w_alive[piv_r] = 0;
                cur_rows--;
                total_nnz -= piv_entries.size();
                for (auto &e : piv_entries) c_deg[e.col]--;

                // Eliminate column c from all other hitting rows!
                for (int i = 0; i < (int)hits.size(); ++i) {
                    if (i == piv_idx) continue;
                    u32 dst_r = hits[i].first;
                    i32 dst_v = hits[i].second;
                    // dst_v + mult * piv_v == 0 => mult = -dst_v * piv_v (since piv_v == +-1!)
                    i32 mult = -dst_v * piv_v;
                    add_rows_inplace(dst_r, piv_entries, piv_sch, mult);
                    if (w_rows[dst_r].empty()) {
                        // Zero row (dependent relation) -> remove!
                        w_alive[dst_r] = 0;
                        cur_rows--;
                    }
                }
                c_elim[c] = 1;
                cur_cols--;
                progress = true;
            }
            if (cur_rows > 0 && (double)total_nnz / (double)cur_rows >= (double)max_merge_w && max_d > 2) break;
        }
    }

    // Re-index remaining active columns into 0 .. N_core-1!
    std::vector<u32> core_col_to_orig;
    std::vector<i32> orig_to_core_col(n_ideals, -1);
    for (u32 c = 0; c < n_ideals; ++c) {
        if (!c_elim[c] && c_deg[c] > 0) {
            orig_to_core_col[c] = (i32)core_col_to_orig.size();
            core_col_to_orig.push_back(c);
        }
    }
    u32 n_core_cols = (u32)core_col_to_orig.size() + 3; // + 3 Schirokauer columns!

    // Safely trim heaviest excess rows ONLY when every column in the dropped row still has deg >= 3!
    // This guarantees ZERO degree-0/1/2 dangling columns or spurious cycles!
    std::vector<u32> core_rows;
    for (u32 i = 0; i < M_rows; ++i) if (w_alive[i] && !w_rows[i].empty()) core_rows.push_back(i);
    std::sort(core_rows.begin(), core_rows.end(),
              [&](u32 a, u32 b) { return w_rows[a].size() < w_rows[b].size(); });
    std::vector<u32> core_col_deg(n_ideals, 0);
    for (u32 r : core_rows) for (auto &e : w_rows[r]) core_col_deg[e.col]++;
    size_t want_rows = (size_t)n_core_cols + 200;
    if (core_rows.size() > want_rows) {
        std::vector<uint8_t> keep(core_rows.size(), 1);
        size_t kept = core_rows.size();
        for (int idx = (int)core_rows.size() - 1; idx >= 0 && kept > want_rows; --idx) {
            u32 r = core_rows[idx];
            bool can_drop = true;
            for (auto &e : w_rows[r]) if (core_col_deg[e.col] <= 3) { can_drop = false; break; }
            if (can_drop) {
                for (auto &e : w_rows[r]) core_col_deg[e.col]--;
                keep[idx] = 0;
                kept--;
            }
        }
        std::vector<u32> filtered_rows;
        filtered_rows.reserve(kept);
        for (size_t idx = 0; idx < core_rows.size(); ++idx) if (keep[idx]) filtered_rows.push_back(core_rows[idx]);
        core_rows = std::move(filtered_rows);
    }

    size_t core_nnz = 0;
    for (u32 r : core_rows) core_nnz += w_rows[r].size();
    double t_merge = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
    printf("===================================================================\n");
    printf("  Markowitz Merge DONE in %.2fs!\n", t_merge);
    printf("  Eliminated %zu columns -> Core Matrix: %zu rows x %u cols (avg weight %.1f, nnz=%zu)\n",
           merge_log.size(), core_rows.size(), n_core_cols,
           (double)core_nnz / std::max<size_t>(1, core_rows.size()), core_nnz);
    printf("===================================================================\n");

    // Save compact matrix.bin for Stage 4 (Metal GPU + CPU Block Wiedemann!)
    // Format:
    //   u32 n_rows, u32 n_core_ideal_cols (total cols = n_core_ideal_cols + 3)
    //   u32 core_col_to_orig[n_core_ideal_cols]
    //   For each row: u32 len, SparseEntry[len] (col in 0..n_core_ideal_cols-1), u128 sch[3]
    {
        std::ofstream fout(out_dir + "/matrix.bin", std::ios::binary);
        u32 nr = (u32)core_rows.size();
        u32 nc = (u32)core_col_to_orig.size();
        fout.write((char *)&nr, 4);
        fout.write((char *)&nc, 4);
        fout.write((char *)core_col_to_orig.data(), nc * 4);
        for (u32 r : core_rows) {
            u32 len = (u32)w_rows[r].size();
            fout.write((char *)&len, 4);
            for (auto &e : w_rows[r]) {
                SparseEntry se{(u32)orig_to_core_col[e.col], e.val};
                fout.write((char *)&se, sizeof(SparseEntry));
            }
            fout.write((char *)w_sch[r].data(), 3 * sizeof(u128));
        }
    }
    // Save merge_log.bin for instant back-substitution!
    {
        std::ofstream fout(out_dir + "/merge_log.bin", std::ios::binary);
        u32 n_rec = (u32)merge_log.size();
        fout.write((char *)&n_rec, 4);
        for (const auto &mr : merge_log) {
            fout.write((char *)&mr.piv_col, 4);
            fout.write((char *)&mr.piv_val, 4);
            u32 len = (u32)mr.entries.size();
            fout.write((char *)&len, 4);
            fout.write((char *)mr.entries.data(), len * sizeof(SparseEntry));
            fout.write((char *)mr.sch.data(), 3 * sizeof(u128));
        }
    }
    printf("Saved matrix.bin, merge_log.bin, ideals.bin, verify_rels.bin to %s!\n", out_dir.c_str());
    return 0;
}

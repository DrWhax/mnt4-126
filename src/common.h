#pragma once
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <cstring>

using u32 = uint32_t;
using i32 = int32_t;
using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using i128 = __int128;

// ============================================================================
// Exact MNT4-126 Parameters & Championship SexTNFS Polynomials
//   p = x_abs^2 - x_abs + 1 = 0x33596ba8606bb014d1f9f66e65d97751 (126-bit)
//   r = x_abs^2 + 1         = 0x33596ba8606bb01544a140ea0926d901 (126-bit)
//   x_abs = 8261653936315654576
//   h(t)  = t^2 + t + 2  (D = -7, PID/Euclidean domain R = Z[t]/(h))
//   g(Y)  = Y^2 + (x_abs + 5*t)
//   f(Y)  = (Y^2 + 5*t)^2 + (Y^2 + 5*t) + 1 = Y^4 + (1 + 10*t)*Y^2 + (-49 - 20*t)
// ============================================================================
static constexpr u64 X_ABS = 8261653936315654576ULL;
static constexpr i64 F2_0 = 1,   F2_1 = 10;
static constexpr i64 F0_0 = -49, F0_1 = -20;
static constexpr i64 G0_0 = (i64)X_ABS; // +8261653936315654576 (fits in signed 64-bit!)
static constexpr i64 G0_1 = 5;

// 256-bit unsigned integer for exact norm_g (~160 bits) & 126-bit modular math
struct u256 {
    u64 w[4]; // little-endian limbs

    static u256 from_u128(u128 v) {
        return {{(u64)v, (u64)(v >> 64), 0, 0}};
    }
    static u256 from_u64(u64 v) { return {{v, 0, 0, 0}}; }
    bool is_zero() const { return (w[0] | w[1] | w[2] | w[3]) == 0; }
    bool fits_u64() const { return (w[1] | w[2] | w[3]) == 0; }
    bool fits_u128() const { return (w[2] | w[3]) == 0; }
    u128 to_u128() const { return ((u128)w[1] << 64) | w[0]; }
    int bit_length() const {
        for (int i = 3; i >= 0; --i) {
            if (w[i]) return i * 64 + (64 - __builtin_clzll(w[i]));
        }
        return 0;
    }
};

// Signed 256-bit helper (two's complement)
struct i256 {
    u64 w[4];
    static i256 from_i128(i128 v) {
        u64 ext = (v < 0) ? ~0ULL : 0ULL;
        return {{(u64)v, (u64)((u128)v >> 64), ext, ext}};
    }
    bool is_neg() const { return (w[3] >> 63) != 0; }
};

inline i256 i256_add(i256 a, i256 b) {
    i256 r;
    u128 c = 0;
    for (int i = 0; i < 4; ++i) {
        c = (u128)a.w[i] + b.w[i] + c;
        r.w[i] = (u64)c;
        c >>= 64;
    }
    return r;
}

inline i256 i256_sub(i256 a, i256 b) {
    i256 r;
    u128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        u128 av = a.w[i];
        u128 bv = (u128)b.w[i] + borrow;
        r.w[i] = (u64)(av - bv);
        borrow = (av < bv) ? 1 : 0;
    }
    return r;
}

inline u256 i256_abs(i256 a) {
    if (!a.is_neg()) return {{a.w[0], a.w[1], a.w[2], a.w[3]}};
    i256 z = {{0, 0, 0, 0}};
    i256 p = i256_sub(z, a);
    return {{p.w[0], p.w[1], p.w[2], p.w[3]}};
}

// Signed 128 x 128 -> 256
inline i256 mul_i128_i128(i128 a, i128 b) {
    bool neg = (a < 0) ^ (b < 0);
    u128 ua = (a < 0) ? (u128)(-a) : (u128)a;
    u128 ub = (b < 0) ? (u128)(-b) : (u128)b;
    u64 a0 = (u64)ua, a1 = (u64)(ua >> 64);
    u64 b0 = (u64)ub, b1 = (u64)(ub >> 64);
    u128 p00 = (u128)a0 * b0;
    u128 p01 = (u128)a0 * b1;
    u128 p10 = (u128)a1 * b0;
    u128 p11 = (u128)a1 * b1;
    u64 r0 = (u64)p00;
    u128 mid = (p00 >> 64) + (u64)p01 + (u64)p10;
    u64 r1 = (u64)mid;
    u128 hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + (u64)p11;
    u64 r2 = (u64)hi;
    u64 r3 = (u64)((hi >> 64) + (p11 >> 64));
    i256 res = {{r0, r1, r2, r3}};
    if (neg) {
        i256 z = {{0, 0, 0, 0}};
        res = i256_sub(z, res);
    }
    return res;
}

// Divide u256 by u64, returning quotient and remainder
inline u64 u256_div_u64(u256 &v, u64 d) {
    u128 rem = 0;
    for (int i = 3; i >= 0; --i) {
        u128 cur = (rem << 64) | v.w[i];
        v.w[i] = (u64)(cur / d);
        rem = cur % d;
    }
    return (u64)rem;
}

inline u64 u256_mod_u64(const u256 &v, u64 d) {
    u128 rem = 0;
    for (int i = 3; i >= 0; --i) {
        rem = ((rem << 64) | v.w[i]) % d;
    }
    return (u64)rem;
}

// ============================================================================
// Ring R = Z[t]/(t^2 + t + 2) helpers
// ============================================================================
struct R128 { i128 c0, c1; };

inline R128 mul_R(R128 a, R128 b) {
    return {a.c0 * b.c0 - 2 * a.c1 * b.c1,
            a.c0 * b.c1 + a.c1 * b.c0 - a.c1 * b.c1};
}
inline R128 add_R(R128 a, R128 b) { return {a.c0 + b.c0, a.c1 + b.c1}; }

// Norm in R: u0^2 - u0*u1 + 2*u1^2 (always >= 0!)
inline u256 norm_R_u256(R128 u) {
    i256 t0 = mul_i128_i128(u.c0, u.c0);
    i256 t1 = mul_i128_i128(u.c0, u.c1);
    i256 t2 = mul_i128_i128(u.c1, u.c1);
    i256 res = i256_sub(t0, t1);
    res = i256_add(res, t2);
    res = i256_add(res, t2);
    return i256_abs(res);
}

// Fast gcd_R((a0, a1), (b0, b1)) == unit check in Z[(1+sqrt(-7))/2]
inline bool gcd_R_is_unit(i64 a0, i64 a1, i64 b0, i64 b1) {
    // Quick rational gcd check first
    if (b0 == 0 && b1 == 0) return false;
    if (a0 == 0 && a1 == 0) return false;
    i64 g = std::gcd(std::gcd(std::abs(a0), std::abs(a1)),
                     std::gcd(std::abs(b0), std::abs(b1)));
    if (g != 1) return false;
    i128 x0 = a0, x1 = a1, y0 = b0, y1 = b1;
    while (y0 != 0 || y1 != 0) {
        i128 ny = y0 * y0 - y0 * y1 + 2 * y1 * y1;
        // conj(y) = (y0 - y1) - y1*t
        i128 cy0 = y0 - y1, cy1 = -y1;
        i128 num0 = x0 * cy0 - 2 * x1 * cy1;
        i128 num1 = x0 * cy1 + x1 * cy0 - x1 * cy1;
        // Nearest integer rounding
        i128 q0 = (num0 >= 0) ? (num0 + ny / 2) / ny : -((-num0 + ny / 2) / ny);
        i128 q1 = (num1 >= 0) ? (num1 + ny / 2) / ny : -((-num1 + ny / 2) / ny);
        i128 py0 = q0 * y0 - 2 * q1 * y1;
        i128 py1 = q0 * y1 + q1 * y0 - q1 * y1;
        i128 r0 = x0 - py0, r1 = x1 - py1;
        x0 = y0; x1 = y1; y0 = r0; y1 = r1;
    }
    return (x0 * x0 - x0 * x1 + 2 * x1 * x1) == 1;
}

// Exact N_f(a0, a1, b0, b1) (up to ~110 bits, fits cleanly in u256 / u128)
inline u256 eval_norm_f(i64 a0, i64 a1, i64 b0, i64 b1) {
    R128 a = {a0, a1}, b = {b0, b1};
    R128 a2 = mul_R(a, a), b2 = mul_R(b, b);
    R128 a4 = mul_R(a2, a2), b4 = mul_R(b2, b2), a2b2 = mul_R(a2, b2);
    R128 f2 = {F2_0, F2_1}, f0 = {F0_0, F0_1};
    R128 val = add_R(add_R(a4, mul_R(f2, a2b2)), mul_R(f0, b4));
    return norm_R_u256(val);
}

// Exact N_g(a0, a1, b0, b1) (~155-170 bits, fits cleanly in u256!)
inline u256 eval_norm_g(i64 a0, i64 a1, i64 b0, i64 b1) {
    R128 a = {a0, a1}, b = {b0, b1};
    R128 a2 = mul_R(a, a), b2 = mul_R(b, b);
    R128 g0 = {G0_0, G0_1};
    R128 val = add_R(a2, mul_R(g0, b2));
    return norm_R_u256(val);
}

// ============================================================================
// Modular arithmetic helpers (64-bit)
// ============================================================================
inline u64 mul_mod64(u64 a, u64 b, u64 m) {
    return (u64)(((u128)a * b) % m);
}

inline u64 pow_mod64(u64 a, u64 e, u64 m) {
    u64 res = 1;
    a %= m;
    while (e) {
        if (e & 1) res = mul_mod64(res, a, m);
        a = mul_mod64(a, a, m);
        e >>= 1;
    }
    return res;
}

inline u64 inv_mod64(u64 a, u64 m) {
    i64 t = 0, nt = 1, r = (i64)m, nr = (i64)(a % m);
    while (nr != 0) {
        i64 q = r / nr;
        i64 tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    return (u64)(t < 0 ? t + (i64)m : t);
}

inline bool is_prime64(u64 n) {
    if (n < 2) return false;
    static const u64 small[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (u64 p : small) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = __builtin_ctzll(d);
    d >>= s;
    static const u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = pow_mod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod64(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

// Tonelli-Shanks sqrt mod odd prime q, returns -1 if non-residue
inline i64 sqrt_mod64(u64 a, u64 q) {
    a %= q;
    if (a == 0) return 0;
    if (q == 2) return (i64)a;
    if (pow_mod64(a, (q - 1) >> 1, q) != 1) return -1;
    if ((q & 3) == 3) return (i64)pow_mod64(a, (q + 1) >> 2, q);
    u64 t = q - 1;
    int s = __builtin_ctzll(t);
    t >>= s;
    u64 z = 2;
    while (pow_mod64(z, (q - 1) >> 1, q) != q - 1) ++z;
    u64 c = pow_mod64(z, t, q);
    u64 r = pow_mod64(a, (t + 1) >> 1, q);
    u64 m = pow_mod64(a, t, q);
    int k = s;
    while (m != 1) {
        int i = 1;
        u64 tmp = mul_mod64(m, m, q);
        while (tmp != 1) { tmp = mul_mod64(tmp, tmp, q); ++i; }
        u64 b = pow_mod64(c, 1ULL << (k - i - 1), q);
        r = mul_mod64(r, b, q);
        c = mul_mod64(b, b, q);
        m = mul_mod64(m, c, q);
        k = i;
    }
    return (i64)r;
}

// ============================================================================
// 4D LLL with column weights (for special-q lattice reduction)
// ============================================================================
inline void lll_4d(i64 B[4][4], const double w[4], double delta = 0.99) {
    double Bs[4][4], mu[4][4], Bn[4];
    auto wdot = [&](const double a[4], const double b[4]) {
        return a[0]*b[0]*w[0]*w[0] + a[1]*b[1]*w[1]*w[1] +
               a[2]*b[2]*w[2]*w[2] + a[3]*b[3]*w[3]*w[3];
    };
    auto gs = [&]() {
        for (int i = 0; i < 4; ++i) {
            double v[4] = {(double)B[i][0], (double)B[i][1], (double)B[i][2], (double)B[i][3]};
            double bi[4] = {v[0], v[1], v[2], v[3]};
            for (int j = 0; j < i; ++j) {
                mu[i][j] = wdot(bi, Bs[j]) / Bn[j];
                for (int k = 0; k < 4; ++k) v[k] -= mu[i][j] * Bs[j][k];
            }
            for (int k = 0; k < 4; ++k) Bs[i][k] = v[k];
            Bn[i] = wdot(v, v);
        }
    };
    gs();
    int k = 1;
    while (k < 4) {
        for (int j = k - 1; j >= 0; --j) {
            if (std::fabs(mu[k][j]) > 0.5) {
                i64 r = (i64)std::llround(mu[k][j]);
                for (int i = 0; i < 4; ++i) B[k][i] -= r * B[j][i];
                gs();
            }
        }
        if (Bn[k] >= (delta - mu[k][k-1]*mu[k][k-1]) * Bn[k-1]) {
            ++k;
        } else {
            for (int i = 0; i < 4; ++i) std::swap(B[k][i], B[k-1][i]);
            gs();
            k = std::max(k - 1, 1);
        }
    }
}

// ============================================================================
// Factor base ideal representation (shared with Metal GPU!)
// ============================================================================
struct FBIdeal {
    u32 ell;   // prime ell
    u32 t0;    // root of t^2+t+2 mod ell
    u32 y0;    // root of f(Y) or g(Y) mod (ell, t-t0), Note: BOTH +y0 and -y0 are sieved!
    u32 logp;  // rounded log2(ell)
};

// Build split degree-1 ideals (including BOTH +y0 and -y0 for sieving!)
// Note: for linear algebra we canonicalize {y0, ell-y0}, but during SIEVING
// BOTH +y0 and -y0 can divide a - b*Y, so both MUST be in the sieve FB!
inline void build_sieve_fb(u32 Bf, u32 Bg, std::vector<FBIdeal> &fb_f, std::vector<FBIdeal> &fb_g) {
    u32 Bmax = std::max(Bf, Bg);
    std::vector<uint8_t> is_comp(Bmax + 1, 0);
    for (u32 i = 2; (u64)i * i <= Bmax; ++i) {
        if (!is_comp[i]) {
            for (u32 j = i * i; j <= Bmax; j += i) is_comp[j] = 1;
        }
    }
    fb_f.clear();
    fb_g.clear();
    for (u32 ell = 3; ell <= Bmax; ++ell) {
        if (is_comp[ell]) continue;
        u32 lp = (u32)std::llround(std::log2((double)ell));
        if (lp < 1) lp = 1;

        u32 t_roots[2];
        int nt = 0;
        if (ell == 7) {
            t_roots[nt++] = 3;
        } else {
            i64 s7 = sqrt_mod64((u64)(ell - (7 % ell)) % ell, ell);
            if (s7 < 0) continue; // inert in R (handled separately or ignored if > B2)
            u64 inv2 = (ell + 1) >> 1;
            u64 r1 = ((ell - 1 + (u64)s7) * inv2) % ell;
            u64 r2 = ((ell - 1 + ell - (u64)s7) * inv2) % ell;
            t_roots[nt++] = (u32)r1;
            if (r2 != r1) t_roots[nt++] = (u32)r2;
        }

        for (int ti = 0; ti < nt; ++ti) {
            u64 t0 = t_roots[ti];
            if (ell <= Bf) {
                // f(Y) = Y^4 + (1 + 10*t0)Y^2 + (-49 - 20*t0) = 0 mod ell
                // disc in u = Y^2 is -3!
                i64 s3 = sqrt_mod64((u64)(ell - (3 % ell)) % ell, ell);
                if (s3 >= 0) {
                    u64 inv2 = (ell + 1) >> 1;
                    u64 A2 = (1 + 10 * t0) % ell;
                    u64 us[2];
                    int nu = 0;
                    us[nu++] = ((ell - A2 + (u64)s3) * inv2) % ell;
                    u64 u2 = ((ell - A2 + ell - (u64)s3) * inv2) % ell;
                    if (u2 != us[0]) us[nu++] = u2;
                    for (int ui = 0; ui < nu; ++ui) {
                        i64 y = sqrt_mod64(us[ui], ell);
                        if (y < 0) continue;
                        fb_f.push_back({ell, (u32)t0, (u32)y, lp});
                        if (y != 0) fb_f.push_back({ell, (u32)t0, (u32)(ell - (u64)y), lp});
                    }
                }
            }
            if (ell <= Bg) {
                // g(Y) = Y^2 + (X_ABS + 5*t0) = 0 mod ell => Y^2 = -(X_ABS + 5*t0) mod ell
                u64 gval = (X_ABS % ell + 5 * t0) % ell;
                u64 rhs = (gval == 0) ? 0 : (ell - gval);
                i64 y = sqrt_mod64(rhs, ell);
                if (y >= 0) {
                    fb_g.push_back({ell, (u32)t0, (u32)y, lp});
                    if (y != 0) fb_g.push_back({ell, (u32)t0, (u32)(ell - (u64)y), lp});
                }
            }
        }
    }
}

// ============================================================================
// Ultra-Fast ARM64 128-bit Montgomery Arithmetic for Miller-Rabin & Pollard-Rho
// ============================================================================
struct Mont128 {
    u128 n;
    u64 n0, n1;
    u64 ninv; // -n0^{-1} mod 2^64
    u128 r1;  // 2^128 mod n
    u128 r2;  // 2^256 mod n

    explicit Mont128(u128 mod) : n(mod), n0((u64)mod), n1((u64)(mod >> 64)) {
        // Newton-Raphson for n0^{-1} mod 2^64
        u64 inv = n0;
        inv *= 2 - n0 * inv;
        inv *= 2 - n0 * inv;
        inv *= 2 - n0 * inv;
        inv *= 2 - n0 * inv;
        inv *= 2 - n0 * inv;
        ninv = (u64)(0ULL - inv);
        // Compute 2^128 mod n = (-n) mod n (since n < 2^128, (2^128 - n) % n)
        r1 = (u128)(0) - n;
        if (r1 >= n) r1 %= n;
        // Compute r2 = 2^256 mod n by doubling r1 128 times? Wait: 128 shifts is ~60ns, fine!
        u128 t = r1;
        for (int i = 0; i < 128; ++i) {
            u128 hi = t >> 127;
            t <<= 1;
            if (hi || t >= n) t -= n;
        }
        r2 = t;
    }

    // Montgomery multiply: a * b * 2^{-128} mod n (takes ~6ns on ARM64!)
    inline u128 mul(u128 a, u128 b) const {
        u64 a0 = (u64)a, a1 = (u64)(a >> 64);
        u64 b0 = (u64)b, b1 = (u64)(b >> 64);
        // 128x128 -> 256 product: (t0, t1, t2, t3)
        u128 p00 = (u128)a0 * b0;
        u128 p01 = (u128)a0 * b1;
        u128 p10 = (u128)a1 * b0;
        u128 p11 = (u128)a1 * b1;
        u64 t0 = (u64)p00;
        u128 mid = (p00 >> 64) + (u64)p01 + (u64)p10;
        u64 t1 = (u64)mid;
        u128 hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + (u64)p11;
        u64 t2 = (u64)hi;
        u64 t3 = (u64)((hi >> 64) + (p11 >> 64));

        // Reduction step 1: eliminate t0
        u64 m0 = t0 * ninv;
        u128 c = (u128)m0 * n0 + t0; // low 64 bits == 0
        c = (c >> 64) + (u128)m0 * n1 + t1;
        t1 = (u64)c;
        c = (c >> 64) + t2;
        t2 = (u64)c;
        c = (c >> 64) + t3;
        t3 = (u64)c;
        u64 t4 = (u64)(c >> 64);

        // Reduction step 2: eliminate t1
        u64 m1 = t1 * ninv;
        c = (u128)m1 * n0 + t1; // low 64 bits == 0
        c = (c >> 64) + (u128)m1 * n1 + t2;
        u64 r_lo = (u64)c;
        c = (c >> 64) + t3;
        u64 r_hi = (u64)c;
        u64 ov = (u64)(c >> 64) + t4;

        u128 res = ((u128)r_hi << 64) | r_lo;
        if (ov || res >= n) res -= n;
        return res;
    }

    inline u128 to_mont(u128 x) const { return mul(x % n, r2); }
    inline u128 from_mont(u128 x) const { return mul(x, 1); }

    inline u128 pow_mont(u128 base_m, u128 e) const {
        u128 res = r1;
        while (e) {
            if (e & 1) res = mul(res, base_m);
            base_m = mul(base_m, base_m);
            e >>= 1;
        }
        return res;
    }
};

inline bool is_prime128(u128 n) {
    if (n <= 0xFFFFFFFFFFFFFFFFULL) return is_prime64((u64)n);
    if ((n & 1) == 0) return false;
    Mont128 M(n);
    u128 d = n - 1;
    int s = 0;
    while ((d & 1) == 0) { d >>= 1; ++s; }
    u128 one_m = M.r1;
    u128 neg1_m = n - M.r1;
    static const u64 bases[] = {2, 3, 5, 7, 11};
    for (u64 a : bases) {
        u128 x = M.pow_mont(M.to_mont(a), d);
        if (x == one_m || x == neg1_m) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = M.mul(x, x);
            if (x == neg1_m) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

inline u64 gcd64(u64 a, u64 b) {
    while (b) { u64 t = a % b; a = b; b = t; }
    return a;
}

inline u128 gcd128(u128 a, u128 b) {
    // Fast binary GCD (Stein's algorithm) avoids slow 128-bit division!
    if (a == 0) return b;
    if (b == 0) return a;
    auto ctz128 = [](u128 v) -> int {
        u64 lo = (u64)v;
        return lo ? __builtin_ctzll(lo) : (64 + __builtin_ctzll((u64)(v >> 64)));
    };
    int shift = ctz128(a | b);
    a >>= ctz128(a);
    do {
        b >>= ctz128(b);
        if (a > b) std::swap(a, b);
        b -= a;
    } while (b != 0);
    return a << shift;
}

// Brent's Pollard-Rho for 64-bit composite cofactor
inline u64 pollard_rho64(u64 n, int max_steps = 4096) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (u64 c = 1; c <= 6; ++c) {
        u64 y = 2, r = 1, q = 1, g = 1, x = 2, ys = 2;
        const u64 m = 64;
        int steps = 0;
        auto f = [&](u64 v) { return (mul_mod64(v, v, n) + c) % n; };
        while (g == 1 && steps < max_steps) {
            x = y;
            for (u64 i = 0; i < r; ++i) y = f(y);
            u64 k = 0;
            while (k < r && g == 1 && steps < max_steps) {
                ys = y;
                u64 lim = std::min(m, r - k);
                for (u64 i = 0; i < lim; ++i) {
                    y = f(y);
                    u64 diff = (x > y) ? (x - y) : (y - x);
                    q = mul_mod64(q, diff, n);
                }
                g = gcd64(q, n);
                k += m;
                steps += (int)lim;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = f(ys);
                u64 diff = (x > ys) ? (x - ys) : (ys - x);
                g = gcd64(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
        if (g == 1) return 0; // Timed out: no small factor, do NOT waste 5x more c values!
    }
    return 0;
}

// Ultra-fast 128-bit Montgomery Brent Pollard-Rho!
inline u128 pollard_rho128(u128 n, int max_steps = 8192) {
    if (n <= 0xFFFFFFFFFFFFFFFFULL) return pollard_rho64((u64)n, max_steps);
    if ((n & 1) == 0) return 2;
    Mont128 M(n);
    for (u64 c_val = 1; c_val <= 4; ++c_val) {
        u128 cm = M.to_mont(c_val);
        u128 y = M.to_mont(2), x = y, ys = y, q = M.r1, d = 1;
        int r = 1, steps = 0;
        const int m = 64;
        while (d == 1 && steps < max_steps) {
            x = y;
            for (int i = 0; i < r; ++i) {
                y = M.mul(y, y) + cm;
                if (y >= n) y -= n;
            }
            int k = 0;
            while (k < r && d == 1 && steps < max_steps) {
                ys = y;
                int lim = std::min(m, r - k);
                for (int i = 0; i < lim; ++i) {
                    y = M.mul(y, y) + cm;
                    if (y >= n) y -= n;
                    u128 diff = (x > y) ? (x - y) : (y - x);
                    q = M.mul(q, diff);
                }
                d = gcd128(q, n);
                k += m;
                steps += lim;
            }
            r <<= 1;
        }
        if (d == n) {
            do {
                ys = M.mul(ys, ys) + cm;
                if (ys >= n) ys -= n;
                u128 diff = (x > ys) ? (x - ys) : (ys - x);
                d = gcd128(diff, n);
            } while (d == 1);
        }
        if (d > 1 && d < n) return d;
        if (d == 1) return 0; // Timed out: no small factor, do NOT waste 3x more c values!
    }
    return 0;
}

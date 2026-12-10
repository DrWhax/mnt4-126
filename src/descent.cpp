// ============================================================================
// MNT4-126 SexTNFS Stage 5: Individual Logarithm Descent!
//   5A. 8D LLL Initial Splitting in K_f mod p^2 -> 2^{44}-smooth lift A(t, Y)
//   5B. 15-Core Recursive 4D Special-q Descent into vlogs.bin
//   5C. Exact 126-bit Private Key Recovery d = vlog(h_T) / vlog(g_T) mod r
// ============================================================================
#include "common.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static constexpr u128 P_MOD = (((u128)0x33596ba8606bb014ULL) << 64) | 0xd1f9f66e65d97751ULL;
static constexpr u128 R_MOD = (((u128)0x33596ba8606bb015ULL) << 64) | 0x44a140ea0926d901ULL;

// Verified MNT4-126 pairing targets from pairing_mnt4_126.py (round 34628212):
//   g_T = e_T(G, Q_2), h_T = e_T(Q, Q_2) in F_{p^4} = F_p[t, Y] / (t^2+t+2, Y^2 + x_abs + 5t)
struct Fp2 { u128 c0, c1; };
struct Fp4 { Fp2 e0, e1; };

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
    size_t operator()(const IdealKey &k) const {
        u64 h = k.q * 0x9e3779b97f4a7c15ULL;
        h ^= (k.a * 0xbf58476d1ce4e5b9ULL) ^ (k.b * 0x94d049bb133111ebULL);
        h ^= ((u64)k.side << 1) | k.kind;
        h ^= (h >> 30); h *= 0xbf58476d1ce4e5b9ULL; h ^= (h >> 27);
        return (size_t)h;
    }
};

// Mod P_MOD helpers via Mont128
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
// Exact Arbitrary-Size BigInt (512-bit signed/unsigned) for N_{K_f}(A) (~260b)
// ============================================================================
struct BigU {
    std::vector<u64> w; // little-endian
    BigU() {}
    explicit BigU(u64 v) { if (v) w.push_back(v); }
    static BigU from_u128(u128 v) {
        BigU r;
        if (v) { r.w.push_back((u64)v); if (v >> 64) r.w.push_back((u64)(v >> 64)); }
        return r;
    }
    void trim() { while (!w.empty() && w.back() == 0) w.pop_back(); }
    bool is_zero() const { return w.empty(); }
    int bit_length() const {
        if (w.empty()) return 0;
        return (int)(w.size() - 1) * 64 + (64 - __builtin_clzll(w.back()));
    }
    bool fits_u128() const { return w.size() <= 2; }
    u128 to_u128() const {
        u128 r = 0;
        if (w.size() >= 1) r |= w[0];
        if (w.size() >= 2) r |= ((u128)w[1] << 64);
        return r;
    }
    u64 mod_u64(u64 d) const {
        u128 rem = 0;
        for (int i = (int)w.size() - 1; i >= 0; --i) rem = ((rem << 64) | w[i]) % d;
        return (u64)rem;
    }
    u64 div_u64(u64 d) {
        u128 rem = 0;
        for (int i = (int)w.size() - 1; i >= 0; --i) {
            u128 cur = (rem << 64) | w[i];
            w[i] = (u64)(cur / d);
            rem = cur % d;
        }
        trim();
        return (u64)rem;
    }
};

struct BigI {
    bool neg = false;
    BigU mag;
    BigI() {}
    BigI(i64 v) {
        if (v < 0) { neg = true; mag = BigU((u64)(-(i128)v)); }
        else mag = BigU((u64)v);
    }
    BigI(i128 v) {
        if (v < 0) { neg = true; mag = BigU::from_u128((u128)(-v)); }
        else mag = BigU::from_u128((u128)v);
    }
};

static int cmp_u(const BigU &a, const BigU &b) {
    if (a.w.size() != b.w.size()) return a.w.size() < b.w.size() ? -1 : 1;
    for (int i = (int)a.w.size() - 1; i >= 0; --i)
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
    return 0;
}
static BigU add_u(const BigU &a, const BigU &b) {
    BigU r; size_t n = std::max(a.w.size(), b.w.size());
    r.w.resize(n, 0);
    u128 c = 0;
    for (size_t i = 0; i < n; ++i) {
        if (i < a.w.size()) c += a.w[i];
        if (i < b.w.size()) c += b.w[i];
        r.w[i] = (u64)c; c >>= 64;
    }
    if (c) r.w.push_back((u64)c);
    return r;
}
static BigU sub_u(const BigU &a, const BigU &b) { // assumes a >= b
    BigU r; r.w.resize(a.w.size(), 0);
    u128 borrow = 0;
    for (size_t i = 0; i < a.w.size(); ++i) {
        u128 av = a.w[i], bv = (i < b.w.size() ? b.w[i] : 0) + borrow;
        r.w[i] = (u64)(av - bv);
        borrow = (av < bv) ? 1 : 0;
    }
    r.trim();
    return r;
}
static BigU mul_u(const BigU &a, const BigU &b) {
    if (a.is_zero() || b.is_zero()) return BigU();
    BigU r; r.w.assign(a.w.size() + b.w.size(), 0);
    for (size_t i = 0; i < a.w.size(); ++i) {
        u128 c = 0;
        for (size_t j = 0; j < b.w.size(); ++j) {
            c += (u128)a.w[i] * b.w[j] + r.w[i + j];
            r.w[i + j] = (u64)c; c >>= 64;
        }
        r.w[i + b.w.size()] += (u64)c;
    }
    r.trim();
    return r;
}
static BigI add_bi(const BigI &a, const BigI &b) {
    BigI r;
    if (a.neg == b.neg) { r.neg = a.neg; r.mag = add_u(a.mag, b.mag); }
    else {
        int c = cmp_u(a.mag, b.mag);
        if (c == 0) return BigI();
        if (c > 0) { r.neg = a.neg; r.mag = sub_u(a.mag, b.mag); }
        else { r.neg = b.neg; r.mag = sub_u(b.mag, a.mag); }
    }
    if (r.mag.is_zero()) r.neg = false;
    return r;
}
static BigI sub_bi(const BigI &a, const BigI &b) { BigI nb = b; if (!nb.mag.is_zero()) nb.neg = !nb.neg; return add_bi(a, nb); }
static BigI mul_bi(const BigI &a, const BigI &b) {
    BigI r; r.mag = mul_u(a.mag, b.mag); r.neg = (!r.mag.is_zero()) && (a.neg ^ b.neg); return r;
}

// Ring R = Z[t]/(t^2+t+2) over BigI
struct BigR { BigI c0, c1; };
static BigR add_br(const BigR &a, const BigR &b) { return {add_bi(a.c0, b.c0), add_bi(a.c1, b.c1)}; }
static BigR sub_br(const BigR &a, const BigR &b) { return {sub_bi(a.c0, b.c0), sub_bi(a.c1, b.c1)}; }
static BigR mul_br(const BigR &a, const BigR &b) {
    BigI a0b0 = mul_bi(a.c0, b.c0), a1b1 = mul_bi(a.c1, b.c1);
    BigI a0b1 = mul_bi(a.c0, b.c1), a1b0 = mul_bi(a.c1, b.c0);
    return {sub_bi(a0b0, add_bi(a1b1, a1b1)), sub_bi(add_bi(a0b1, a1b0), a1b1)};
}
static BigU norm_br(const BigR &a) {
    BigI t0 = mul_bi(a.c0, a.c0), t1 = mul_bi(a.c0, a.c1), t2 = mul_bi(a.c1, a.c1);
    return add_bi(sub_bi(t0, t1), add_bi(t2, t2)).mag;
}

// Exact norm N_{K_f / Q}(A0 + A1*Y + A2*Y^2 + A3*Y^3) = N_R(det(mult_matrix_by_A_in_Kf))!
// Multiplication by A in R[Y]/(Y^4 + f2*Y^2 + f0) is a 4x4 matrix over R -> exact 4x4 determinant!
static BigU norm_Kf_deg3(const i64 c[8]) {
    BigR A[4] = {{BigI(c[0]), BigI(c[1])}, {BigI(c[2]), BigI(c[3])},
                 {BigI(c[4]), BigI(c[5])}, {BigI(c[6]), BigI(c[7])}};
    BigR nf2 = {BigI(-F2_0), BigI(-F2_1)};
    BigR nf0 = {BigI(-F0_0), BigI(-F0_1)};

    // Build 4x4 matrix M where column j = A * Y^j mod (Y^4 + f2*Y^2 + f0)
    BigR M[4][4];
    BigR cur[4] = {A[0], A[1], A[2], A[3]};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) M[row][col] = cur[row];
        // Multiply cur by Y: shift up, reduce Y^4 -> -f2*Y^2 - f0
        BigR top = cur[3];
        cur[3] = cur[2];
        cur[2] = add_br(cur[1], mul_br(top, nf2));
        cur[1] = cur[0];
        cur[0] = mul_br(top, nf0);
    }
    // 4x4 determinant via 2x2 Laplace expansion (only 6 pairs -> 30 BigR muls!)
    auto det2 = [&](int r0, int r1, int c0, int c1) {
        return sub_br(mul_br(M[r0][c0], M[r1][c1]), mul_br(M[r0][c1], M[r1][c0]));
    };
    BigR d = mul_br(det2(0,1,0,1), det2(2,3,2,3));
    d = sub_br(d, mul_br(det2(0,1,0,2), det2(2,3,1,3)));
    d = add_br(d, mul_br(det2(0,1,0,3), det2(2,3,1,2)));
    d = add_br(d, mul_br(det2(0,1,1,2), det2(2,3,0,3)));
    d = sub_br(d, mul_br(det2(0,1,1,3), det2(2,3,0,2)));
    d = add_br(d, mul_br(det2(0,1,2,3), det2(2,3,0,1)));
    return norm_br(d);
}

// ============================================================================
// Multi-Stage Weight-Scheduled 8D LLL for 126-bit Lattice (exact i128 basis!)
// Stage weights keep all 8 column magnitudes within ~30 bits so 53-bit double GS
// is 100% accurate at every stage, reducing 126b -> 95b -> 63b -> 31.5b!
// Final stage weights (1,1, 2,2, 6,6, 16,16) also minimize N_{K_f}(A) directly!
// ============================================================================
static void lll_8d_i128(i128 B[8][8], double delta = 0.99) {
    static const double STAGES[5][8] = {
        {1.0, 1.0, 1e28, 1e28, 1e28, 1e28, 1e28, 1e28},
        {1.0, 1.0, 1e19, 1e19, 1e19, 1e19, 1e19, 1e19},
        {1.0, 1.0, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10},
        {1.0, 1.0, 1e4,  1e4,  1e4,  1e4,  1e4,  1e4 },
        {1.0, 1.0, 2.5,  2.5,  7.0,  7.0,  18.0, 18.0}, // exact Y^k root-magnitude weights!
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
// Fast Smoothness Test for 255-bit Initial Lift (bound B_init ~ 2^44)
// Uses trial division <= 65536 + fast Pollard-Rho (u128) + u256 check!
// ============================================================================
static std::vector<u32> g_primes_64k;
static void init_primes_64k() {
    std::vector<uint8_t> comp(65537, 0);
    for (u32 i = 2; i <= 65536; ++i) {
        if (!comp[i]) {
            g_primes_64k.push_back(i);
            for (u64 j = (u64)i * i; j <= 65536; j += i) comp[j] = 1;
        }
    }
}

// Factor BigU completely if B_lim-smooth (no inert primes > 1000)!
// Uses trial div <= 65536, then if <= 128 bits uses fast Mont128 Pollard-Rho!
//Wait: for 255-bit smooth number, after dividing out primes <= 65536, cofactor can be ~180 bits ->
// Use quick 256-bit Mont256 Pollard-Rho (or P-1) for 1000 steps to pull out factors <= 2^42!
// Actually, let us include Mont256 Pollard-Rho (~30 lines) so it factors ANY 255-bit B_init-smooth integer!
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

// Binary GCD on BigU (fast!)
static BigU gcd_bigu(BigU a, BigU b) {
    a.trim(); b.trim();
    if (a.is_zero()) return b;
    if (b.is_zero()) return a;
    auto ctz_bu = [](const BigU &x) {
        int s = 0;
        for (u64 l : x.w) { if (l) return s + __builtin_ctzll(l); s += 64; }
        return s;
    };
    auto shr_bu = [](BigU &x, int k) {
        int wsh = k / 64, bsh = k % 64;
        if (wsh >= (int)x.w.size()) { x.w.clear(); return; }
        if (wsh > 0) x.w.erase(x.w.begin(), x.w.begin() + wsh);
        if (bsh > 0) {
            u64 carry = 0;
            for (int i = (int)x.w.size() - 1; i >= 0; --i) {
                u64 nc = x.w[i] << (64 - bsh);
                x.w[i] = (x.w[i] >> bsh) | carry;
                carry = nc;
            }
        }
        x.trim();
    };
    int sa = ctz_bu(a), sb = ctz_bu(b);
    int sh = std::min(sa, sb);
    shr_bu(a, sa);
    do {
        shr_bu(b, ctz_bu(b));
        if (cmp_u(a, b) > 0) std::swap(a, b);
        b = sub_u(b, a);
    } while (!b.is_zero());
    // Shift left by sh
    if (sh > 0) {
        int wsh = sh / 64, bsh = sh % 64;
        if (bsh > 0) {
            u64 c = 0;
            for (size_t i = 0; i < a.w.size(); ++i) {
                u64 nc = a.w[i] >> (64 - bsh);
                a.w[i] = (a.w[i] << bsh) | c;
                c = nc;
            }
            if (c) a.w.push_back(c);
        }
        if (wsh > 0) a.w.insert(a.w.begin(), wsh, 0);
    }
    return a;
}

// Fast 256-bit Pollard-Rho to pull out medium factors <= 2^44 from a 129..255 bit cofactor!
static u64 pollard_rho_bigu_factor(const BigU &N, int max_steps = 8192) {
    if (N.w.size() > 4) return 0;
    u64 mod[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < N.w.size(); ++i) mod[i] = N.w[i];
    if ((mod[0] & 1) == 0) return 2;
    Mont256D M; M.init(mod);
    u64 x[4], y[4], q[4], diff[4], cm[4];
    for (u64 c_val = 1; c_val <= 2; ++c_val) {
        M.to_mont_i64((i64)c_val, cm);
        M.to_mont_i64(2, y);
        memcpy(x, y, 32);
        memcpy(q, M.r1, 32);
        int r = 1, steps = 0;
        while (steps < max_steps) {
            memcpy(x, y, 32);
            for (int i = 0; i < r; ++i) { M.mul(y, y, y); M.add(y, cm, y); }
            int k = 0;
            while (k < r && steps < max_steps) {
                int lim = std::min(64, r - k);
                for (int i = 0; i < lim; ++i) {
                    M.mul(y, y, y); M.add(y, cm, y);
                    M.sub(x, y, diff);
                    M.mul(q, diff, q);
                }
                BigU qb; qb.w.assign(q, q + 4); qb.trim();
                BigU g = gcd_bigu(qb, N);
                if (g.bit_length() > 1 && cmp_u(g, N) < 0) {
                    if (g.w.size() == 1) return g.w[0];
                    if (g.fits_u128()) return (u64)pollard_rho128(g.to_u128(), 8192);
                    return 0;
                }
                if (cmp_u(g, N) == 0) break;
                k += 64; steps += lim;
            }
            r <<= 1;
        }
    }
    return 0;
}

// Exact <=65536 trial division + strong Pollard-Rho for 2-sided sieved candidates!
static bool factor_smooth_bigu(BigU N, u64 B_lim, std::vector<u64> &primes_out, int rho_steps = 32768) {
    primes_out.clear();
    if (N.is_zero()) return false;
    for (u32 p : g_primes_64k) {
        if (N.fits_u128() && N.to_u128() == 1) return true;
        if (N.mod_u64(p) == 0) {
            if (is_inert_R(p) && p > 1000) return false;
            do { N.div_u64(p); primes_out.push_back(p); } while (N.mod_u64(p) == 0);
        }
    }
    if (N.bit_length() > 180) return false;
    while (!N.fits_u128()) {
        u64 d = pollard_rho_bigu_factor(N, 16384);
        if (d <= 1) return false;
        u64 tmp = d;
        while (tmp > 1) {
            u64 f = is_prime64(tmp) ? tmp : pollard_rho64(tmp, 16384);
            if (f <= 1) return false;
            if (f > B_lim || (is_inert_R(f) && f > 1000)) return false;
            while (N.mod_u64(f) == 0) { N.div_u64(f); primes_out.push_back(f); }
            while (tmp % f == 0) tmp /= f;
        }
    }
    u128 stack[32]; int sp = 0;
    stack[sp++] = N.to_u128();
    while (sp > 0) {
        u128 cur = stack[--sp];
        if (cur == 1) continue;
        if (cur <= B_lim) {
            if (is_prime128(cur)) {
                u64 pr = (u64)cur;
                if (is_inert_R(pr) && pr > 1000) return false;
                primes_out.push_back(pr);
                continue;
            }
        } else {
            if (is_prime128(cur)) return false;
        }
        u128 d = (cur <= 0xFFFFFFFFFFFFFFFFULL) ? (u128)pollard_rho64((u64)cur, rho_steps)
                                                : pollard_rho128(cur, rho_steps);
        if (d <= 1 || d == cur || sp + 2 > 32) return false;
        stack[sp++] = d; stack[sp++] = cur / d;
    }
    return true;
}

// ============================================================================
// Schirokauer Maps for BOTH deg-1 (a - bY) AND deg-3 A(t,Y) in K_f!
// ============================================================================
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

// Parse 128-bit hex string "0x..."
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
// Stage 5A: 15-Core 8D LLL Initial Smoothing for Target Z in mu_r subset F_{p^4}*
// Finds random e and deg-3 lift A(t,Y) in K_f with A == c * Z^e (mod P),
// c in F_{p^2}*, and N_{K_f}(A) completely B_init-smooth!
// ============================================================================
struct SmoothLift {
    u128 e;
    i64 c[8];
    std::vector<u64> primes;
};

static std::string bigu_to_hex(const BigU &N) {
    if (N.is_zero()) return "0";
    char buf[32];
    std::string s;
    snprintf(buf, sizeof(buf), "%llx", (unsigned long long)N.w.back());
    s += buf;
    for (int i = (int)N.w.size() - 2; i >= 0; --i) {
        snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)N.w[i]);
        s += buf;
    }
    return s;
}

static SmoothLift find_initial_smooth_lift(const Fp4 &Z, u64 B_init, u64 seed_base, const std::string &src_dir) {
    int nt = std::min(48, std::max(1, (int)std::thread::hardware_concurrency()));
    int max_bits = (int)std::llround(std::log2((double)B_init));
    int cof_max_bits = 220;
    const size_t BATCH_SZ = 64;
    auto t0 = std::chrono::steady_clock::now();
    u64 total_trials = 0;

    // Precompute deg-1 K_f primes <= 65536 (split in R AND p % 3 == 1!) and bad primes <= 1000
    std::vector<u32> split_p, inert_small;
    for (u32 p : g_primes_64k) {
        if (p == 2 || p == 3 || p == 7) continue;
        if (is_inert_R(p) || (p % 3 != 1)) { if (p <= 1000) inert_small.push_back(p); }
        else split_p.push_back(p);
    }

    Fp2 g0_p = {(u128)X_ABS, 5};

    struct Cand {
        u128 e;
        i64 c[8];
        std::vector<u64> small_primes;
        std::string cof_hex;
    };

    for (u64 batch_id = 0; ; ++batch_id) {
        std::atomic<bool> batch_full{false};
        std::atomic<u64> trials{0};
        std::mutex cand_mtx;
        std::vector<Cand> cands;
        cands.reserve(BATCH_SZ + 16);

        auto worker = [&](int tid) {
            std::mt19937_64 rng(seed_base + batch_id * 0x517cc1b727220a95ULL + (u64)tid * 0x9e3779b97f4a7c15ULL);
            std::vector<u64> sp;
            while (!batch_full.load(std::memory_order_relaxed)) {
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
                u64 tr = trials.fetch_add(1, std::memory_order_relaxed) + 1;
                if (batch_id == 0 && tr == 1) {
                    i64 cv0[8];
                    for (int m = 0; m < 8; ++m) cv0[m] = (i64)B[0][m];
                    BigU nf0 = norm_Kf_deg3(cv0);
                    printf("  [diag] 1st 8D LLL row0 max_coeff=%lld, N_f(A) = %d bits\n",
                           (long long)std::max({std::abs(cv0[0]),std::abs(cv0[1]),std::abs(cv0[2]),std::abs(cv0[3]),
                                               std::abs(cv0[4]),std::abs(cv0[5]),std::abs(cv0[6]),std::abs(cv0[7])}),
                           nf0.bit_length());
                    fflush(stdout);
                }

                auto test_vec = [&](const i128 v[8]) -> bool {
                    i64 cv[8];
                    for (int m = 0; m < 8; ++m) {
                        if (v[m] > 1e14 || v[m] < -1e14) return false;
                        cv[m] = (i64)v[m];
                    }
                    if ((cv[2] | cv[3] | cv[6] | cv[7]) == 0) return false;
                    BigU nf = norm_Kf_deg3(cv);
                    if (nf.is_zero() || nf.bit_length() > 305) return false;
                    if ((nf.w[0] & 1ULL) == 0) return false;
                    if (nf.mod_u64(3) == 0 || nf.mod_u64(7) == 0) return false;
                    for (u32 ip : inert_small) if (nf.mod_u64(ip) == 0) return false;

                    sp.clear();
                    for (u32 p : split_p) {
                        if (nf.mod_u64(p) == 0) {
                            int mult = 0;
                            do { nf.div_u64(p); sp.push_back(p); mult++; } while (nf.mod_u64(p) == 0);
                            if (mult > 1) return false;
                            if (nf.bit_length() <= 1) break;
                        }
                    }
                    if (nf.bit_length() > cof_max_bits) return false;

                    Cand cd;
                    cd.e = e;
                    memcpy(cd.c, cv, sizeof(cv));
                    cd.small_primes = sp;
                    cd.cof_hex = bigu_to_hex(nf);
                    std::lock_guard<std::mutex> lk(cand_mtx);
                    if (cands.size() < BATCH_SZ) {
                        cands.push_back(std::move(cd));
                        if (cands.size() >= BATCH_SZ) batch_full.store(true);
                    }
                    return batch_full.load();
                };

                for (int i = 0; i < 8 && !batch_full.load(std::memory_order_relaxed); ++i)
                    test_vec(B[i]);
                for (int i = 0; i < 6 && !batch_full.load(std::memory_order_relaxed); ++i) {
                    for (int j = i + 1; j < 6 && !batch_full.load(std::memory_order_relaxed); ++j) {
                        i128 s1[8], s2[8], s3[8], s4[8];
                        for (int m = 0; m < 8; ++m) {
                            s1[m] = B[i][m] + B[j][m];
                            s2[m] = B[i][m] - B[j][m];
                            s3[m] = B[i][m] + 2 * B[j][m];
                            s4[m] = B[i][m] - 2 * B[j][m];
                        }
                        if (test_vec(s1) || test_vec(s2) || test_vec(s3) || test_vec(s4)) break;
                    }
                }
            }
        };

        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
        for (auto &t : ths) t.join();
        total_trials += trials.load();

        std::string cand_in = "/tmp/mnt4_smooth_cands.txt";
        std::string cand_out = "/tmp/mnt4_smooth_hit.txt";
        {
            std::ofstream fo(cand_in);
            for (size_t i = 0; i < cands.size(); ++i)
                fo << i << " " << cands[i].cof_hex << "\n";
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("  [8D LLL batch %llu] %zu <=%db cofactors collected (%llu LLLs, %.2fs) -> FLINT factor_smooth(%d)...\n",
               (unsigned long long)batch_id, cands.size(), cof_max_bits, (unsigned long long)total_trials, dt, max_bits);
        fflush(stdout);

        std::string cmd = "python3 " + src_dir + "/flint_smooth.py " + std::to_string(max_bits) + " " + cand_in + " " + cand_out;
        int rc = system(cmd.c_str());
        if (rc == 0) {
            std::ifstream fi(cand_out);
            size_t idx = 0;
            if (fi >> idx && idx < cands.size()) {
                SmoothLift res;
                res.e = cands[idx].e;
                memcpy(res.c, cands[idx].c, sizeof(res.c));
                res.primes = cands[idx].small_primes;
                u64 p;
                while (fi >> p) res.primes.push_back(p);
                std::sort(res.primes.begin(), res.primes.end());
                double dt2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("  Found %d-bit-smooth deg-3 lift in %.2fs (%llu 8D LLL trials)! Max prime = %llu (%d primes)\n",
                       max_bits, dt2, (unsigned long long)total_trials,
                       res.primes.empty() ? 0ULL : (unsigned long long)res.primes.back(), (int)res.primes.size());
                fflush(stdout);
                return res;
            }
        }
    }
}

// ============================================================================
// Recursive 4D Special-q Descent Engine!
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

// Decompose deg-3 lift A(t,Y) into exact K_f split degree-1 ideals!
// (Guaranteed purely split, odd, coprime to 3 & 7, squarefree above 1000!)
static bool decompose_deg3_lift(const i64 c[8], const std::vector<u64> &primes,
                                std::vector<std::pair<IdealKey, i32>> &out) {
    out.clear();
    // Group primes into (q, e)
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
        // Find all degree-1 ideals (q, t0, y0) of K_f where A(t0, y0) == 0 mod q!
        int found_cnt = 0;
        IdealKey last_k{};
        i32 last_sgn = 1;
        for (int ti = 0; ti < 2; ++ti) {
            u64 t0 = ts[ti];
            // Roots of f(Y) mod (q, t-t0)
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
                    // Evaluate A(t0, y0) mod q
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
            if (found_cnt != 1) return false; // only accept unique ideal above q^e (100% exact!)
            if (last_k.q != 0) out.push_back({last_k, last_sgn * e});
        }
    }
    return true;
}

// Decompose a deg-1 relation (a - b*Y) cleanly (requires squarefree above 1000 for simplicity & speed!)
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
        if (matched != 1) return false; // unique ideal above q^e -> exact!
        if (last_k.q != 0) out.push_back({last_k, last_sgn * e});
    }
    return true;
}

// Pre-indexed relations from relations_final.txt for instant 0.001s lookup of singleton-pruned primes <= 2^26!
struct SavedRel {
    i64 a0, a1, b0, b1;
    std::vector<u64> pf, pg;
};
static std::vector<SavedRel> g_saved_rels;
static std::unordered_map<u64, std::vector<u32>> g_rel_by_q;

static void load_saved_relations(const std::string &path) {
    std::ifstream f(path);
    if (!f.is_open()) return;
    auto t0 = std::chrono::steady_clock::now();
    std::string line;
    g_saved_rels.reserve(2800000);
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        size_t p1 = line.find('|');
        if (p1 == std::string::npos) continue;
        size_t p2 = line.find('|', p1 + 1);
        if (p2 == std::string::npos) continue;
        SavedRel sr;
        if (sscanf(line.c_str(), "%lld %lld %lld %lld",
                   (long long *)&sr.a0, (long long *)&sr.a1,
                   (long long *)&sr.b0, (long long *)&sr.b1) != 4) continue;
        auto parse_list = [](const char *s, const char *e, std::vector<u64> &out) {
            u64 v = 0; bool in_n = false;
            for (const char *c = s; c < e; ++c) {
                if (*c >= '0' && *c <= '9') { v = v * 10 + (u64)(*c - '0'); in_n = true; }
                else if (in_n) { out.push_back(v); v = 0; in_n = false; }
            }
            if (in_n) out.push_back(v);
        };
        parse_list(line.data() + p1 + 1, line.data() + p2, sr.pf);
        parse_list(line.data() + p2 + 1, line.data() + line.size(), sr.pg);
        u32 id = (u32)g_saved_rels.size();
        // Index primes >= 100000 (the ones that could have been singleton-pruned!)
        for (u64 pr : sr.pf) if (pr >= 100000ULL) g_rel_by_q[pr].push_back(id);
        for (u64 pr : sr.pg) if (pr >= 100000ULL) g_rel_by_q[pr].push_back(id);
        g_saved_rels.push_back(std::move(sr));
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("Indexed %zu saved relations (%zu large primes) from %s in %.2fs!\n",
           g_saved_rels.size(), g_rel_by_q.size(), path.c_str(), dt);
    fflush(stdout);
}

static std::vector<FBIdeal> g_sieve_fb_f, g_sieve_fb_g;

struct LineSieveIdeal {
    u32 ell, d1, d2, d3;
    uint8_t logp;
};

static std::unordered_map<IdealKey, u32, IdealKeyHash> g_lazy_rel;
static std::unordered_set<IdealKey, IdealKeyHash> g_known_set;
static std::unordered_set<IdealKey, IdealKeyHash> g_dead_ideals;

static void build_lazy_backfill(const std::unordered_map<IdealKey, u128, IdealKeyHash> &vlogs) {
    auto t0 = std::chrono::steady_clock::now();
    g_known_set.reserve(3000000);
    for (const auto &kv : vlogs) g_known_set.insert(kv.first);

    // Parallel decompose all saved relations that have at least one prime >= 10000 (skip already-core rels)
    size_t n_rels = g_saved_rels.size();
    struct DecRel { u32 rid; std::vector<std::pair<IdealKey, i32>> rf, rg; };
    int nt = std::min(48, std::max(1, (int)std::thread::hardware_concurrency()));
    std::vector<std::vector<DecRel>> per_th(nt);
    std::atomic<size_t> next_r{0};
    auto worker = [&](int tid) {
        std::vector<std::pair<IdealKey, i32>> rf, rg;
        while (true) {
            size_t lo = next_r.fetch_add(4096);
            if (lo >= n_rels) break;
            size_t hi = std::min(n_rels, lo + 4096);
            for (size_t i = lo; i < hi; ++i) {
                const auto &sr = g_saved_rels[i];
                if (!decompose_deg1_side(0, sr.a0, sr.a1, sr.b0, sr.b1, sr.pf, rf)) continue;
                if (!decompose_deg1_side(1, sr.a0, sr.a1, sr.b0, sr.b1, sr.pg, rg)) continue;
                int miss = 0;
                for (auto &[k, e] : rf) if (!g_known_set.count(k)) miss++;
                for (auto &[k, e] : rg) if (!g_known_set.count(k)) miss++;
                if (miss > 0) per_th[tid].push_back({(u32)i, rf, rg});
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();

    std::vector<DecRel> cand;
    for (auto &v : per_th) {
        for (auto &d : v) cand.push_back(std::move(d));
        v.clear();
    }
    size_t added_total = 0;
    for (int pass = 0; pass < 30; ++pass) {
        size_t added = 0;
        for (const auto &d : cand) {
            int miss = 0;
            IdealKey mk{}; i32 me = 0;
            for (const auto &[k, e] : d.rf) if (!g_known_set.count(k)) { miss++; mk = k; me = e; if (miss > 1) break; }
            if (miss <= 1) for (const auto &[k, e] : d.rg) if (!g_known_set.count(k)) { miss++; mk = k; me = e; if (miss > 1) break; }
            if (miss == 1 && std::abs(me) == 1) {
                g_known_set.insert(mk);
                g_lazy_rel[mk] = d.rid;
                added++;
            }
        }
        added_total += added;
        if (added == 0) break;
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("Lazy singleton back-fill DONE in %.2fs: +%zu pruned ideals -> %zu TOTAL INSTANTLY KNOWN IDEALS!\n",
           dt, added_total, g_known_set.size());
    fflush(stdout);
}

// Recursive descent for ANY unknown split ideal target_id (returns false on dead-end so caller can backtrack!)
static bool descend_ideal(const IdealKey &target,
                          std::unordered_map<IdealKey, u128, IdealKeyHash> &vlogs,
                          const std::array<u128, 3> &lam,
                          const SchCtx &sctx,
                          int depth,
                          std::unordered_set<IdealKey, IdealKeyHash> &visiting,
                          u128 &out_val) {
    auto it = vlogs.find(target);
    if (it != vlogs.end()) { out_val = it->second; return true; }
    if (g_dead_ideals.count(target)) return false;
    if (depth > 24 || visiting.count(target)) return false;
    visiting.insert(target);

    u64 q = target.q;
    u64 t0 = target.a, y0 = target.b;
    int side = target.side;

    auto finish_relation = [&](const i64 best_v[4],
                               const std::vector<std::pair<IdealKey, i32>> &best_rf,
                               const std::vector<std::pair<IdealKey, i32>> &best_rg) -> bool {
        u128 dummy = 0;
        for (auto &[k, e] : best_rf) if (!(k == target)) if (!descend_ideal(k, vlogs, lam, sctx, depth + 1, visiting, dummy)) return false;
        for (auto &[k, e] : best_rg) if (!(k == target)) if (!descend_ideal(k, vlogs, lam, sctx, depth + 1, visiting, dummy)) return false;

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
                u128 v = vlogs[k];
                acc = (e >= 0) ? add_r(acc, mul_r((u128)e, v)) : sub_r(acc, mul_r((u128)(-e), v));
            }
        }
        for (auto &[k, e] : best_rg) {
            if (k == target) t_coeff -= e;
            else {
                u128 v = vlogs[k];
                acc = (e >= 0) ? sub_r(acc, mul_r((u128)e, v)) : add_r(acc, mul_r((u128)(-e), v));
            }
        }
        u128 res = (t_coeff == 1) ? (acc ? (R_MOD - acc) : 0) : acc;
        vlogs[target] = res;
        g_known_set.insert(target);
        out_val = res;
        visiting.erase(target);
        return true;
    };

    // Fast path 00: exact lazy back-fill from relations_final.txt (ZERO search, 0.001s!)
    auto lit = g_lazy_rel.find(target);
    if (lit != g_lazy_rel.end()) {
        const auto &sr = g_saved_rels[lit->second];
        std::vector<std::pair<IdealKey, i32>> rf, rg;
        if (decompose_deg1_side(0, sr.a0, sr.a1, sr.b0, sr.b1, sr.pf, rf) &&
            decompose_deg1_side(1, sr.a0, sr.a1, sr.b0, sr.b1, sr.pg, rg)) {
            i64 bv[4] = {sr.a0, sr.a1, sr.b0, sr.b1};
            if (finish_relation(bv, rf, rg)) return true;
        }
    }

    printf("%*s[depth %d] Descending %c-side ideal q=%llu (2^%.1f)...\n",
           depth * 2, "", depth, side == 0 ? 'f' : 'g', (unsigned long long)q, std::log2((double)q));
    fflush(stdout);

    // Fast path 0: check saved relations from relations_final.txt (instant for singleton-pruned primes <= 2^26!)
    auto rit = g_rel_by_q.find(q);
    if (rit != g_rel_by_q.end()) {
        for (int pass = 0; pass < 2; ++pass) {
            for (u32 rid : rit->second) {
                const auto &sr = g_saved_rels[rid];
                std::vector<std::pair<IdealKey, i32>> rf, rg;
                if (!decompose_deg1_side(0, sr.a0, sr.a1, sr.b0, sr.b1, sr.pf, rf)) continue;
                if (!decompose_deg1_side(1, sr.a0, sr.a1, sr.b0, sr.b1, sr.pg, rg)) continue;
                i32 t_exp = 0;
                for (auto &[k, e] : (side == 0 ? rf : rg)) if (k == target) t_exp += e;
                if (std::abs(t_exp) != 1) continue;
                bool ok = true;
                for (auto &[k, e] : rf) if (!(k == target) && vlogs.find(k) == vlogs.end()) {
                    if (pass == 0 || k.q >= q || visiting.count(k)) { ok = false; break; }
                }
                if (ok) for (auto &[k, e] : rg) if (!(k == target) && vlogs.find(k) == vlogs.end()) {
                    if (pass == 0 || k.q >= q || visiting.count(k)) { ok = false; break; }
                }
                if (ok) {
                    i64 bv[4] = {sr.a0, sr.a1, sr.b0, sr.b1};
                    printf("%*s  -> HIT directly in relations_final.txt (pass=%d)!\n", depth * 2, "", pass);
                    fflush(stdout);
                    if (finish_relation(bv, rf, rg)) return true;
                }
            }
        }
    }

    // Build 4D special-q lattice for (q, t - t0, Y - y0)
    u64 c1 = (q - t0) % q, c2 = y0 % q, c3 = mul_mod64(t0, y0, q);
    double skews[2] = {(side == 0) ? 5.2 : 3.5, (side == 0) ? 3.0 : 5.5};
    for (int sk_i = 0; sk_i < 2; ++sk_i) {
    i64 M[4][4] = {{(i64)q, 0, 0, 0}, {(i64)c1, 1, 0, 0}, {(i64)c2, 0, 1, 0}, {(i64)c3, 0, 0, 1}};
    double w[4] = {1.0, 1.0, skews[sk_i], skews[sk_i]};
    lll_4d_ld(M, w, 0.99);

    // Precompute 2-sided zero-div line-sieve roots along u0 for fb_f <= 16384 and fb_g <= 32768!
    auto prep_side = [&](const std::vector<FBIdeal> &fb_list) {
        std::vector<LineSieveIdeal> out;
        out.reserve(fb_list.size());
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
            out.push_back({(u32)ell, d1, d2, d3, (uint8_t)fb.logp});
        }
        return out;
    };
    auto sf = prep_side(g_sieve_fb_f);
    auto sg = prep_side(g_sieve_fb_g);

    // Strictly monotonic SexTNFS descent bounds (mathematically IMPOSSIBLE to ping-pong!):
    //  - Any ideal ALREADY in g_known_set (2.45M ideals up to Lf=2^25, Lg=2^26) is always accepted!
    //  - Any UNKNOWN child (on EITHER side!) MUST have k.q < q (and <= 3*q/4 when q > 2^27)!
    u64 child_Bf = std::max<u64>(1ULL << 25, std::min<u64>(q / 2, 1ULL << 32));
    u64 child_Bg = std::max<u64>(1ULL << 26, std::min<u64>(q / 2, 1ULL << 32));
    u64 max_unk_q = (q > (1ULL << 27)) ? (q * 3 / 4) : (q - 1);

    int nt = std::min(48, std::max(1, (int)std::thread::hardware_concurrency()));
    constexpr int R0 = 32;
    constexpr int LEN0 = 2 * R0;
    for (int rad : {24, 38, 54}) {
        std::atomic<bool> found{false};
        std::mutex mtx;
        i64 best_v[4] = {0};
        std::vector<std::pair<IdealKey, i32>> best_rf, best_rg;

        std::atomic<int> next_u3{0};
        auto worker = [&]() {
            std::vector<u64> pf, pg;
            std::vector<std::pair<IdealKey, i32>> rf, rg;
            uint8_t lf[LEN0], lg[LEN0];
            std::vector<u32> rf_cur(sf.size()), rg_cur(sg.size());
            while (!found.load(std::memory_order_relaxed)) {
                int u3 = next_u3.fetch_add(1);
                if (u3 > rad) break;
                for (int u2 = -rad; u2 <= rad && !found.load(std::memory_order_relaxed); ++u2) {
                    if (u3 == 0 && u2 < 0) continue;
                    for (size_t i = 0; i < sf.size(); ++i) {
                        i64 off = (i64)R0 + (i64)(-rad)*sf[i].d1 + (i64)u2*sf[i].d2 + (i64)u3*sf[i].d3;
                        i64 r = off % (i64)sf[i].ell; if (r < 0) r += sf[i].ell;
                        rf_cur[i] = (u32)r;
                    }
                    for (size_t i = 0; i < sg.size(); ++i) {
                        i64 off = (i64)R0 + (i64)(-rad)*sg[i].d1 + (i64)u2*sg[i].d2 + (i64)u3*sg[i].d3;
                        i64 r = off % (i64)sg[i].ell; if (r < 0) r += sg[i].ell;
                        rg_cur[i] = (u32)r;
                    }
                    for (int u1 = -rad; u1 <= rad && !found.load(std::memory_order_relaxed); ++u1) {
                        memset(lf, 0, LEN0);
                        memset(lg, 0, LEN0);
                        for (size_t i = 0; i < sf.size(); ++i) {
                            u32 r = rf_cur[i], ell = sf[i].ell; uint8_t lp = sf[i].logp;
                            for (u32 k = r; k < (u32)LEN0; k += ell) lf[k] += lp;
                            r += sf[i].d1; if (r >= ell) r -= ell; rf_cur[i] = r;
                        }
                        for (size_t i = 0; i < sg.size(); ++i) {
                            u32 r = rg_cur[i], ell = sg[i].ell; uint8_t lp = sg[i].logp;
                            for (u32 k = r; k < (u32)LEN0; k += ell) lg[k] += lp;
                            r += sg[i].d1; if (r >= ell) r -= ell; rg_cur[i] = r;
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
                            int tf_cur = (side == 0) ? std::max(0, 6 * log_rm - 12) : std::max(0, 7 * log_rm - 4);
                            int tg_cur = (side == 0) ? std::max(10, 4 * log_rm + 18) : std::max(8, 4 * log_rm + 12);
                            if ((int)lf[i0] < tf_cur || (int)lg[i0] < tg_cur) continue;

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

                            BigU bf, bg;
                            bf.w.assign(nf.w, nf.w + 4); bf.trim();
                            bg.w.assign(ng.w, ng.w + 4); bg.trim();

                            if (!factor_smooth_bigu(bf, child_Bf, pf, 16384)) continue;
                            if (!factor_smooth_bigu(bg, child_Bg, pg, 32768)) continue;
                            if (side == 0) pf.push_back(q); else pg.push_back(q);

                            if (!decompose_deg1_side(0, a0, a1, b0, b1, pf, rf)) continue;
                            if (!decompose_deg1_side(1, a0, a1, b0, b1, pg, rg)) continue;

                            i32 t_exp = 0;
                            for (auto &[k, e] : (side == 0 ? rf : rg)) if (k == target) t_exp += e;
                            if (std::abs(t_exp) != 1) continue;

                            bool ok_children = true;
                            for (auto &[k, e] : rf) {
                                if (k == target) continue;
                                if (!g_known_set.count(k)) {
                                    if (visiting.count(k) || g_dead_ideals.count(k) || k.q > max_unk_q) { ok_children = false; break; }
                                }
                            }
                            if (ok_children) {
                                for (auto &[k, e] : rg) {
                                    if (k == target) continue;
                                    if (!g_known_set.count(k)) {
                                        if (visiting.count(k) || g_dead_ideals.count(k) || k.q > max_unk_q) { ok_children = false; break; }
                                    }
                                }
                            }
                            if (!ok_children) continue;

                            std::lock_guard<std::mutex> lk(mtx);
                            if (!found.load()) {
                                found.store(true);
                                best_v[0] = a0; best_v[1] = a1; best_v[2] = b0; best_v[3] = b1;
                                best_rf = rf; best_rg = rg;
                            }
                            return;
                        }
                    }
                }
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker);
        for (auto &t : ths) t.join();

        if (found.load()) {
            if (finish_relation(best_v, best_rf, best_rg)) return true;
            printf("%*s  (backtracking from dead-end child of q=%llu...)\n", depth * 2, "", (unsigned long long)q);
            fflush(stdout);
        }
        child_Bf = std::max<u64>(child_Bf, std::min<u64>(q - 1, child_Bf * 2));
        child_Bg = std::max<u64>(child_Bg, std::min<u64>(q - 1, child_Bg * 2));
    }
    } // end skew loop
    g_dead_ideals.insert(target);
    visiting.erase(target);
    return false;
}

int main(int argc, char **argv) {
    std::string dir = "/Users/user/dev/MNT4-126/data";
    std::string src_dir = "/Users/user/dev/MNT4-126/src";
    bool test_smooth = false;
    u64 B_init = 1ULL << 48;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--src-dir" && i + 1 < argc) src_dir = argv[++i];
        else if (a == "--test-smooth") test_smooth = true;
        else if (a == "--b-init" && i + 1 < argc) B_init = std::stoull(argv[++i]);
    }

    init_primes_64k();
    build_sieve_fb(16384, 32768, g_sieve_fb_f, g_sieve_fb_g);

    // Load g_T and h_T from targets.json (simple key extractor)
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
        printf("=== Self-testing Stage 5A (8D LLL Initial Smoothing of real MNT4-126 g_T) ===\n");
        for (int attempt = 0; attempt < 10; ++attempt) {
            auto lift = find_initial_smooth_lift(g_T, B_init, 0x12345ULL + attempt * 7777ULL, src_dir);
            std::vector<std::pair<IdealKey, i32>> ideals;
            if (decompose_deg3_lift(lift.c, lift.primes, ideals)) {
                printf("  Deg-3 ideal decomposition: PASS (100%% EXACT!) (%zu split ideals, max q = %llu)\n",
                       ideals.size(), ideals.empty() ? 0ULL : (unsigned long long)ideals.back().first.q);
                return 0;
            }
            printf("  [attempt %d] non-deg-1 prime in lift, retrying...\n", attempt);
        }
        return 1;
    }

    // Load vlogs.bin from Stage 4!
    std::ifstream fv(dir + "/vlogs.bin", std::ios::binary);
    if (!fv.is_open()) { printf("Cannot open %s/vlogs.bin (run linalg first!)\n", dir.c_str()); return 1; }
    std::array<u128, 3> lam;
    fv.read((char *)lam.data(), 3 * sizeof(u128));
    u32 n_known = 0;
    fv.read((char *)&n_known, 4);
    std::unordered_map<IdealKey, u128, IdealKeyHash> vlogs;
    vlogs.reserve(n_known * 2);
    for (u32 i = 0; i < n_known; ++i) {
        IdealKeyDisk kd; u128 v;
        fv.read((char *)&kd, sizeof(IdealKeyDisk));
        fv.read((char *)&v, sizeof(u128));
        IdealKey k{kd.q, (u64)kd.a, (u64)kd.b, kd.side, kd.kind};
        vlogs.emplace(k, v);
    }
    printf("Loaded %u known virtual logarithms from %s/vlogs.bin!\n", n_known, dir.c_str());
    load_saved_relations(dir + "/relations_final.txt");
    build_lazy_backfill(vlogs);

    SchCtx sctx;
    auto compute_target_vlog = [&](const char *name, const Fp4 &Z, u64 seed) -> u128 {
        printf("\n=== Computing individual virtual log of %s ===\n", name);
        while (true) {
            auto lift = find_initial_smooth_lift(Z, B_init, seed++, src_dir);
            std::vector<std::pair<IdealKey, i32>> ideals;
            if (!decompose_deg3_lift(lift.c, lift.primes, ideals)) continue;
            auto [sf0, sf1] = sctx.eval_f_deg3(lift.c);
            u128 vl = add_r(mul_r(sf0, lam[0]), mul_r(sf1, lam[1]));
            bool all_ok = true;
            for (auto &[k, e] : ideals) {
                std::unordered_set<IdealKey, IdealKeyHash> visiting;
                u128 iv = 0;
                if (!descend_ideal(k, vlogs, lam, sctx, 0, visiting, iv)) {
                    printf("  Lift had a hard prime q=%llu, trying next smooth lift...\n", (unsigned long long)k.q);
                    fflush(stdout);
                    all_ok = false;
                    break;
                }
                vl = (e >= 0) ? add_r(vl, mul_r((u128)e, iv)) : sub_r(vl, mul_r((u128)(-e), iv));
            }
            if (!all_ok) continue;
            return mul_r(vl, inv_r(lift.e));
        }
    };

    u128 vl_g = compute_target_vlog("g_T = e_T(G, Q_2)", g_T, 0xAAAA1111ULL);
    u128 vl_h = compute_target_vlog("h_T = e_T(Q, Q_2)", h_T, 0xBBBB2222ULL);
    u128 d = mul_r(vl_h, inv_r(vl_g));

    printf("\n===================================================================\n");
    printf("  RECOVERED MNT4-126 PRIVATE KEY d:\n");
    printf("  d (hex) = 0x%016llx%016llx\n", (unsigned long long)(d >> 64), (unsigned long long)d);
    printf("===================================================================\n");
    return 0;
}

// ============================================================================
// MNT4-126 SexTNFS Multi-GPU CUDA 4D Special-q Lattice Siever + CPU Cofactorizer
// Direct high-performance CUDA port of sieve.metal + siever.mm!
// Drives ALL available NVIDIA GPUs concurrently (e.g. 4x RTX PRO 4500 Blackwell!)
// with double-buffered CUDA streams + multi-threaded CPU 128-bit Montgomery cofactorizer!
// Compile: nvcc -std=c++20 -O3 -arch=native sieve_cuda.cu -o siever_cuda -lpthread
// ============================================================================
#include "common.h"
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static constexpr u32 BOX_SIZE = 64 * 64 * 64 * 32; // 8,388,608 = 2^23 (isotropic radius 32 mega-box!)
static constexpr u32 BOX_U32  = BOX_SIZE / 4;      // 2,097,152
static constexpr u32 N_LINES  = 64 * 64 * 32;      // 131,072 lines of 64 bytes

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
    u32 sq_side;
    i32 off0, off1, off2, off3;
};

struct Survivor {
    u32 sq_idx;
    u32 cell_idx;
};

struct NF64Task {
    Survivor sv;
    u64 v;
};

struct NF128Task {
    Survivor sv;
    u64 lo;
    u64 hi;
};

// ============================================================================
// GPU Fast Division-Free Cofactorization (Granlund-Montgomery + Brent's Rho!)
// Split into zero-divergence stages: k_filter_nf_td -> (nf64 + nf128) -> k_filter_ng
// ============================================================================
__device__ __forceinline__ bool d_is_inert_R(u64 q) {
    if (q == 2 || q == 7) return false;
    u64 r7 = q % 7;
    return (r7 == 3 || r7 == 5 || r7 == 6);
}

__device__ __forceinline__ u64 d_gcd64(u64 a, u64 b) {
    if (a == 0ULL) return b;
    if (b == 0ULL) return a;
    int sa = __ffsll((long long)a) - 1;
    int sb = __ffsll((long long)b) - 1;
    int sh = (sa < sb) ? sa : sb;
    a >>= sa;
    b >>= sb;
    while (a != b) {
        if (a > b) { a -= b; a >>= (__ffsll((long long)a) - 1); }
        else       { b -= a; b >>= (__ffsll((long long)b) - 1); }
    }
    return a << sh;
}

__device__ __forceinline__ u64 d_div_exact_odd64(u64 n, u64 d) {
    u64 inv = 1ULL;
    #pragma unroll
    for (int i = 0; i < 6; ++i) inv *= 2ULL - d * inv;
    return n * inv;
}

__device__ __forceinline__ u128 d_div_exact_odd128(u128 n, u128 d) {
    u128 inv = 1;
    #pragma unroll
    for (int i = 0; i < 7; ++i) inv *= (u128)2 - d * inv;
    return n * inv;
}

__device__ __forceinline__ bool d_gcd_R_is_unit(i64 a0, i64 a1, i64 b0, i64 b1) {
    if ((b0 == 0 && b1 == 0) || (a0 == 0 && a1 == 0)) return false;
    u64 ua0 = a0 < 0 ? (u64)(-a0) : (u64)a0;
    u64 ua1 = a1 < 0 ? (u64)(-a1) : (u64)a1;
    u64 ub0 = b0 < 0 ? (u64)(-b0) : (u64)b0;
    u64 ub1 = b1 < 0 ? (u64)(-b1) : (u64)b1;
    if (d_gcd64(d_gcd64(ua0, ua1), d_gcd64(ub0, ub1)) != 1ULL) return false;
    i128 x0 = a0, x1 = a1, y0 = b0, y1 = b1;
    while (y0 != 0 || y1 != 0) {
        i128 ny = y0 * y0 - y0 * y1 + 2 * y1 * y1;
        i128 cy0 = y0 - y1, cy1 = -y1;
        i128 num0 = x0 * cy0 - 2 * x1 * cy1;
        i128 num1 = x0 * cy1 + x1 * cy0 - x1 * cy1;
        i128 q0 = (num0 >= 0) ? (num0 + ny / 2) / ny : -((-num0 + ny / 2) / ny);
        i128 q1 = (num1 >= 0) ? (num1 + ny / 2) / ny : -((-num1 + ny / 2) / ny);
        i128 py0 = q0 * y0 - 2 * q1 * y1;
        i128 py1 = q0 * y1 + q1 * y0 - q1 * y1;
        i128 r0 = x0 - py0, r1 = x1 - py1;
        x0 = y0; x1 = y1; y0 = r0; y1 = r1;
    }
    return (x0 * x0 - x0 * x1 + 2 * x1 * x1) == 1;
}

__device__ __forceinline__ bool d_eval_norm_f_u128(i64 a0, i64 a1, i64 b0, i64 b1, u128 &out_nf) {
    i128 ac0 = a0, ac1 = a1, bc0 = b0, bc1 = b1;
    i128 a2_0 = ac0 * ac0 - 2 * ac1 * ac1;
    i128 a2_1 = 2 * ac0 * ac1 - ac1 * ac1;
    i128 b2_0 = bc0 * bc0 - 2 * bc1 * bc1;
    i128 b2_1 = 2 * bc0 * bc1 - bc1 * bc1;

    i128 a4_0 = a2_0 * a2_0 - 2 * a2_1 * a2_1;
    i128 a4_1 = 2 * a2_0 * a2_1 - a2_1 * a2_1;
    i128 b4_0 = b2_0 * b2_0 - 2 * b2_1 * b2_1;
    i128 b4_1 = 2 * b2_0 * b2_1 - b2_1 * b2_1;
    i128 ab_0 = a2_0 * b2_0 - 2 * a2_1 * b2_1;
    i128 ab_1 = a2_0 * b2_1 + a2_1 * b2_0 - a2_1 * b2_1;

    // f2 = (1, 10), f0 = (-49, -20)
    i128 t2_0 = ab_0 - 20 * ab_1;
    i128 t2_1 = 10 * ab_0 + ab_1 - 10 * ab_1;
    i128 t0_0 = -49 * b4_0 + 40 * b4_1;
    i128 t0_1 = -20 * b4_0 - 49 * b4_1 + 20 * b4_1;

    i128 v0 = a4_0 + t2_0 + t0_0;
    i128 v1 = a4_1 + t2_1 + t0_1;
    const i128 LIM = (i128)1 << 62;
    if (v0 <= -LIM || v0 >= LIM || v1 <= -LIM || v1 >= LIM) return false;
    i128 n = v0 * v0 - v0 * v1 + 2 * v1 * v1;
    out_nf = (u128)(n < 0 ? -n : n);
    return true;
}

// Fast 64-bit Montgomery using Blackwell's 1-cycle __umul64hi (ZERO divisions!)
struct DevMont64 {
    u64 n, ninv, one, two;
    __device__ __forceinline__ void init(u64 mod) {
        n = mod;
        u64 inv = 1ULL;
        #pragma unroll
        for (int i = 0; i < 6; ++i) inv *= 2ULL - n * inv;
        ninv = 0ULL - inv;
        int lz = __clzll(n);
        u64 m = n << lz;
        u64 r = 0ULL - m;
        for (int k = lz - 1; k >= 0; --k) {
            u64 sh = n << k;
            if (r >= sh) r -= sh;
        }
        one = r;
        two = (one >= n - one) ? (one - (n - one)) : (one + one);
    }
    __device__ __forceinline__ u64 mul(u64 a, u64 b) const {
        u64 lo = a * b;
        u64 hi = __umul64hi(a, b);
        u64 m  = lo * ninv;
        u64 mn_lo = m * n;
        u64 mn_hi = __umul64hi(m, n);
        u64 carry = (lo + mn_lo < lo) ? 1ULL : 0ULL;
        u64 res = hi + mn_hi + carry;
        bool ovf = (res < hi) || (carry && res == hi);
        if (ovf || res >= n) res -= n;
        return res;
    }
    __device__ __forceinline__ u64 pow_mont(u64 bm, u64 e) const {
        u64 res = one;
        while (e) {
            if (e & 1ULL) res = mul(res, bm);
            bm = mul(bm, bm);
            e >>= 1;
        }
        return res;
    }
};

__device__ __forceinline__ bool d_is_prime64(u64 n) {
    if (n < 2ULL) return false;
    if ((n & 1ULL) == 0ULL) return n == 2ULL;
    if (n <= 7ULL) return (n == 3ULL || n == 5ULL || n == 7ULL);
    u64 d = n - 1ULL;
    int s = __ffsll((long long)d) - 1;
    d >>= s;
    DevMont64 M; M.init(n);
    u64 nm1 = n - M.one;
    u64 x = M.pow_mont(M.two, d);
    if (x == M.one || x == nm1) return true;
    for (int r = 1; r < s; ++r) {
        x = M.mul(x, x);
        if (x == nm1) return true;
    }
    return false;
}

// Brent's Pollard-Rho (1.5 muls/step vs 4.0 in Floyd = 2.6x faster!)
__device__ __forceinline__ u64 d_pollard_rho64(u64 n, int max_steps) {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    DevMont64 M; M.init(n);
    u64 cm = M.one;
    for (int c = 1; c < 3; ++c) {
        u64 y = M.two, ys = y, x = y, d = 1ULL;
        int r = 1, steps = 0;
        const int m = 64;
        while (d == 1ULL && steps < max_steps) {
            x = y;
            int k = 0;
            while (k < r && d == 1ULL && steps < max_steps) {
                ys = y;
                u64 prod = M.one;
                int lim = (m < r - k) ? m : (r - k);
                for (int i = 0; i < lim && steps < max_steps; ++i, ++steps) {
                    y = M.mul(y, y) + cm; if (y >= n) y -= n;
                    u64 diff = (x > y) ? (x - y) : (y - x);
                    if (diff == 0ULL) { prod = 0ULL; break; }
                    prod = M.mul(prod, diff);
                }
                if (prod == 0ULL) {
                    y = ys;
                    for (int i = 0; i < lim; ++i) {
                        y = M.mul(y, y) + cm; if (y >= n) y -= n;
                        u64 diff = (x > y) ? (x - y) : (y - x);
                        d = d_gcd64(diff, n);
                        if (d > 1ULL) break;
                    }
                } else {
                    d = d_gcd64(prod, n);
                }
                k += lim;
            }
            r <<= 1;
        }
        if (d > 1ULL && d < n) return d;
        if (d == 1ULL) return 0ULL;
        cm += M.one; if (cm >= n) cm -= n;
    }
    return 0ULL;
}

// Fast 128-bit Montgomery (ZERO 128-bit division, ZERO r2 loop!)
struct DevMont128 {
    u128 n, ninv, one, two;
    __device__ __forceinline__ void init(u128 mod) {
        n = mod;
        u128 inv = 1;
        #pragma unroll
        for (int i = 0; i < 7; ++i) inv *= (u128)2 - n * inv;
        ninv = (u128)0 - inv;
        int lz = __clzll((u64)(n >> 64));
        u128 m = n << lz;
        u128 r = (u128)0 - m;
        for (int k = lz - 1; k >= 0; --k) {
            u128 sh = n << k;
            if (r >= sh) r -= sh;
        }
        one = r;
        two = (one >= n - one) ? (one - (n - one)) : (one + one);
    }
    __device__ __forceinline__ u128 mul(u128 a, u128 b) const {
        u64 a0 = (u64)a, a1 = (u64)(a >> 64);
        u64 b0 = (u64)b, b1 = (u64)(b >> 64);
        u128 p00 = (u128)a0 * b0, p01 = (u128)a0 * b1;
        u128 p10 = (u128)a1 * b0, p11 = (u128)a1 * b1;
        u64 lo0 = (u64)p00;
        u128 mid = (p00 >> 64) + (u64)p01 + (u64)p10;
        u64 lo1 = (u64)mid;
        u128 hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + p11;
        u128 T_lo = ((u128)lo1 << 64) | lo0;
        u128 m = T_lo * ninv;
        u64 m0 = (u64)m, m1 = (u64)(m >> 64);
        u64 n0 = (u64)n, n1 = (u64)(n >> 64);
        u128 q00 = (u128)m0 * n0, q01 = (u128)m0 * n1;
        u128 q10 = (u128)m1 * n0, q11 = (u128)m1 * n1;
        u64 mn_lo0 = (u64)q00;
        u128 qmid = (q00 >> 64) + (u64)q01 + (u64)q10;
        u64 mn_lo1 = (u64)qmid;
        u128 mn_hi = (qmid >> 64) + (q01 >> 64) + (q10 >> 64) + q11;
        u128 mn_lo = ((u128)mn_lo1 << 64) | mn_lo0;
        u128 carry = (T_lo + mn_lo < T_lo) ? 1 : 0;
        u128 res = hi + mn_hi + carry;
        bool ovf = (res < hi) || (carry && res == hi);
        if (ovf || res >= n) res -= n;
        return res;
    }
    __device__ __forceinline__ u128 pow_mont(u128 base_m, u128 exp) const {
        u128 res = one;
        while (exp) {
            if ((u64)exp & 1ULL) res = mul(res, base_m);
            base_m = mul(base_m, base_m);
            exp >>= 1;
        }
        return res;
    }
};

__device__ __forceinline__ u128 d_gcd128(u128 a, u128 b) {
    if (a == 0) return b;
    if (b == 0) return a;
    int sa = ((u64)a == 0) ? (64 + __ffsll((long long)(u64)(a >> 64)) - 1) : (__ffsll((long long)(u64)a) - 1);
    int sb = ((u64)b == 0) ? (64 + __ffsll((long long)(u64)(b >> 64)) - 1) : (__ffsll((long long)(u64)b) - 1);
    int shift = (sa < sb) ? sa : sb;
    a >>= sa;
    b >>= sb;
    while (a != b) {
        if (a > b) {
            a -= b;
            int tz = ((u64)a == 0) ? (64 + __ffsll((long long)(u64)(a >> 64)) - 1) : (__ffsll((long long)(u64)a) - 1);
            a >>= tz;
        } else {
            b -= a;
            int tz = ((u64)b == 0) ? (64 + __ffsll((long long)(u64)(b >> 64)) - 1) : (__ffsll((long long)(u64)b) - 1);
            b >>= tz;
        }
    }
    return a << shift;
}

__device__ __forceinline__ u128 d_pollard_rho128(u128 n, int max_steps) {
    if (((u64)n & 1ULL) == 0ULL) return 2;
    DevMont128 M; M.init(n);
    u128 cm = M.one;
    for (int c = 1; c < 3; ++c) {
        u128 y = M.two, ys = y, x = y, d = 1;
        int r = 1, steps = 0;
        const int m = 64;
        while (d == 1 && steps < max_steps) {
            x = y;
            int k = 0;
            while (k < r && d == 1 && steps < max_steps) {
                ys = y;
                u128 prod = M.one;
                int lim = (m < r - k) ? m : (r - k);
                for (int i = 0; i < lim && steps < max_steps; ++i, ++steps) {
                    y = M.mul(y, y) + cm; if (y >= n) y -= n;
                    u128 diff = (x > y) ? (x - y) : (y - x);
                    if (diff == 0) { prod = 0; break; }
                    prod = M.mul(prod, diff);
                }
                if (prod == 0) {
                    y = ys;
                    for (int i = 0; i < lim; ++i) {
                        y = M.mul(y, y) + cm; if (y >= n) y -= n;
                        u128 diff = (x > y) ? (x - y) : (y - x);
                        d = d_gcd128(diff, n);
                        if (d > 1) break;
                    }
                } else {
                    d = d_gcd128(prod, n);
                }
                k += lim;
            }
            r <<= 1;
        }
        if (d > 1 && d < n) return d;
        if (d == 1) return (u128)0;
        cm += M.one; if (cm >= n) cm -= n;
    }
    return (u128)0;
}

// Device 256-bit arithmetic for exact N_g(a,b)/q on GPU!
struct DevU256 {
    u64 w[4];
    __device__ __forceinline__ bool is_zero() const { return (w[0] | w[1] | w[2] | w[3]) == 0ULL; }
    __device__ __forceinline__ bool fits_u128() const { return (w[2] | w[3]) == 0ULL; }
    __device__ __forceinline__ u128 to_u128() const { return ((u128)w[1] << 64) | w[0]; }
};

__device__ __forceinline__ DevU256 d_i256_add(DevU256 a, DevU256 b) {
    DevU256 r; u128 c = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { c = (u128)a.w[i] + b.w[i] + c; r.w[i] = (u64)c; c >>= 64; }
    return r;
}

__device__ __forceinline__ DevU256 d_i256_sub(DevU256 a, DevU256 b) {
    DevU256 r; u128 borrow = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        u128 av = a.w[i], bv = (u128)b.w[i] + borrow;
        r.w[i] = (u64)(av - bv);
        borrow = (av < bv) ? 1 : 0;
    }
    return r;
}

__device__ __forceinline__ DevU256 d_mul_i128_i128(i128 a, i128 b) {
    bool neg = (a < 0) ^ (b < 0);
    u128 ua = (a < 0) ? (u128)(-a) : (u128)a;
    u128 ub = (b < 0) ? (u128)(-b) : (u128)b;
    u64 a0 = (u64)ua, a1 = (u64)(ua >> 64);
    u64 b0 = (u64)ub, b1 = (u64)(ub >> 64);
    u128 p00 = (u128)a0 * b0, p01 = (u128)a0 * b1;
    u128 p10 = (u128)a1 * b0, p11 = (u128)a1 * b1;
    u64 r0 = (u64)p00;
    u128 mid = (p00 >> 64) + (u64)p01 + (u64)p10;
    u64 r1 = (u64)mid;
    u128 hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + (u64)p11;
    u64 r2 = (u64)hi;
    u64 r3 = (u64)((hi >> 64) + (p11 >> 64));
    DevU256 res = {{r0, r1, r2, r3}};
    if (neg) { DevU256 z = {{0,0,0,0}}; res = d_i256_sub(z, res); }
    return res;
}

__device__ __forceinline__ DevU256 d_eval_norm_g(i64 a0, i64 a1, i64 b0, i64 b1) {
    i128 ac0 = a0, ac1 = a1, bc0 = b0, bc1 = b1;
    i128 a2_0 = ac0 * ac0 - 2 * ac1 * ac1;
    i128 a2_1 = 2 * ac0 * ac1 - ac1 * ac1;
    i128 b2_0 = bc0 * bc0 - 2 * bc1 * bc1;
    i128 b2_1 = 2 * bc0 * bc1 - bc1 * bc1;
    i128 gb0 = (i128)G0_0 * b2_0 - (i128)(2 * G0_1) * b2_1;
    i128 gb1 = (i128)G0_0 * b2_1 + (i128)G0_1 * b2_0 - (i128)G0_1 * b2_1;
    i128 v0 = a2_0 + gb0, v1 = a2_1 + gb1;
    DevU256 t0 = d_mul_i128_i128(v0, v0);
    DevU256 t1 = d_mul_i128_i128(v0, v1);
    DevU256 t2 = d_mul_i128_i128(v1, v1);
    DevU256 res = d_i256_add(d_i256_add(d_i256_sub(t0, t1), t2), t2);
    if ((res.w[3] >> 63) != 0ULL) { DevU256 z = {{0,0,0,0}}; res = d_i256_sub(z, res); }
    return res;
}

// Granlund-Montgomery ZERO-DIVISION exact divisibility + quotient!
__device__ __forceinline__ void d_u256_strip2(DevU256 &N) {
    while ((N.w[0] & 1ULL) == 0ULL) {
        if (N.w[0] == 0ULL) {
            N.w[0] = N.w[1]; N.w[1] = N.w[2]; N.w[2] = N.w[3]; N.w[3] = 0ULL;
        } else {
            int sh = __ffsll((long long)N.w[0]) - 1;
            N.w[0] = (N.w[0] >> sh) | (N.w[1] << (64 - sh));
            N.w[1] = (N.w[1] >> sh) | (N.w[2] << (64 - sh));
            N.w[2] = (N.w[2] >> sh) | (N.w[3] << (64 - sh));
            N.w[3] >>= sh;
            break;
        }
    }
}

__device__ __forceinline__ bool d_u256_try_div_odd(DevU256 &N, u32 p, u64 pinv, u64 maxq) {
    u64 q0 = N.w[0] * pinv;
    u64 c0 = __umul64hi(q0, (u64)p);
    u64 b1 = (N.w[1] < c0) ? 1ULL : 0ULL;
    u64 t1 = N.w[1] - c0;
    u64 q1 = t1 * pinv;
    u64 c1 = __umul64hi(q1, (u64)p) + b1;
    u64 b2 = (N.w[2] < c1) ? 1ULL : 0ULL;
    u64 t2 = N.w[2] - c1;
    u64 q2 = t2 * pinv;
    u64 c2 = __umul64hi(q2, (u64)p) + b2;
    if (N.w[3] < c2) return false;
    u64 q3 = (N.w[3] - c2) * pinv;
    if (q3 > maxq) return false;
    N.w[0] = q0; N.w[1] = q1; N.w[2] = q2; N.w[3] = q3;
    return true;
}

__device__ __forceinline__ bool d_u128_try_div_odd(u128 &v, u32 p, u64 pinv, u64 maxq) {
    u64 lo = (u64)v, hi = (u64)(v >> 64);
    u64 q0 = lo * pinv;
    u64 c0 = __umul64hi(q0, (u64)p);
    if (hi < c0) return false;
    u64 q1 = (hi - c0) * pinv;
    if (q1 > maxq) return false;
    v = ((u128)q1 << 64) | q0;
    return true;
}

__device__ __forceinline__ bool d_is_prp128_base2(u128 n) {
    if (((u64)n & 1ULL) == 0ULL) return false;
    u128 d = n - 1;
    int s = ((u64)d == 0) ? (64 + __ffsll((long long)(u64)(d >> 64)) - 1) : (__ffsll((long long)(u64)d) - 1);
    d >>= s;
    DevMont128 M; M.init(n);
    u128 nm1 = n - M.one;
    u128 x = M.pow_mont(M.two, d);
    if (x == M.one || x == nm1) return true;
    for (int r = 1; r < s; ++r) {
        x = M.mul(x, x);
        if (x == nm1) return true;
    }
    return false;
}

// ============================================================================
// Stage 1: Division-Free N_f Trial-Div + Primality + Compaction into 64/128 Queues
// ============================================================================
__global__ void k_filter_nf_td(
    const Survivor *__restrict__ in_surv,
    const u32 *__restrict__ in_cnt,
    const SQBasis *__restrict__ sqs,
    const u32 *__restrict__ td_p,
    const u64 *__restrict__ td_pinv,
    const u64 *__restrict__ td_maxq,
    u32 n_td,
    u32 Bf, u32 Lf, int max_lpf, u32 sq_side,
    i32 off0, i32 off1, i32 off2, i32 off3,
    u32 max_in_surv,
    Survivor *__restrict__ out_pass,
    u32 *__restrict__ out_pass_cnt,
    NF64Task *__restrict__ out_nf64,
    u32 *__restrict__ out_nf64_cnt,
    NF128Task *__restrict__ out_nf128,
    u32 *__restrict__ out_nf128_cnt)
{
    __shared__ u32 s_p[512];
    __shared__ u64 s_pinv[512];
    __shared__ u64 s_maxq[512];
    for (u32 j = threadIdx.x; j < n_td; j += blockDim.x) {
        s_p[j]    = td_p[j];
        s_pinv[j] = td_pinv[j];
        s_maxq[j] = td_maxq[j];
    }
    __syncthreads();

    u32 total = *in_cnt;
    if (total > max_in_surv) total = max_in_surv;
    for (u32 tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += gridDim.x * blockDim.x) {
        Survivor sv = in_surv[tid];
        SQBasis sq = sqs[sv.sq_idx];
        u32 idx = sv.cell_idx;
        i64 u0 = (i64)(idx & 63u) + off0;
        i64 u1 = (i64)((idx >> 6) & 63u) + off1;
        i64 u2 = (i64)((idx >> 12) & 63u) + off2;
        i64 u3 = (i64)((idx >> 18) & 31u) + off3;

        i64 a0 = u0*sq.v[0][0] + u1*sq.v[1][0] + u2*sq.v[2][0] + u3*sq.v[3][0];
        i64 a1 = u0*sq.v[0][1] + u1*sq.v[1][1] + u2*sq.v[2][1] + u3*sq.v[3][1];
        i64 b0 = u0*sq.v[0][2] + u1*sq.v[1][2] + u2*sq.v[2][2] + u3*sq.v[3][2];
        i64 b1 = u0*sq.v[0][3] + u1*sq.v[1][3] + u2*sq.v[2][3] + u3*sq.v[3][3];
        if (!d_gcd_R_is_unit(a0, a1, b0, b1)) continue;

        u128 nf = 0;
        if (!d_eval_norm_f_u128(a0, a1, b0, b1, nf)) {
            u32 slot = atomicAdd(out_pass_cnt, 1u);
            if (slot < max_in_surv) out_pass[slot] = sv;
            continue;
        }
        if (nf == 0) continue;
        if (sq_side == 0u || sq_side == 2u) {
            u64 q1_inv = 1ULL;
            #pragma unroll
            for (int k = 0; k < 6; ++k) q1_inv *= 2ULL - (u64)sq.q1 * q1_inv;
            u64 q1_maxq = (~0ULL) / (u64)sq.q1;
            if (!d_u128_try_div_odd(nf, sq.q1, q1_inv, q1_maxq)) continue;
            if (sq_side == 0u && sq.q2 > 1u) {
                u64 q2_inv = 1ULL;
                #pragma unroll
                for (int k = 0; k < 6; ++k) q2_inv *= 2ULL - (u64)sq.q2 * q2_inv;
                u64 q2_maxq = (~0ULL) / (u64)sq.q2;
                if (!d_u128_try_div_odd(nf, sq.q2, q2_inv, q2_maxq)) continue;
            }
        }

        // Strip factors of 2 in 2 cycles
        int tz = ((u64)nf == 0) ? (64 + __ffsll((long long)(u64)(nf >> 64)) - 1) : (__ffsll((long long)(u64)nf) - 1);
        nf >>= tz;

        // Division-free Granlund-Montgomery trial division on u128 -> u64
        u32 i = 0;
        while (i < n_td && nf > 0xFFFFFFFFFFFFFFFFULL) {
            u32 p = s_p[i]; u64 pinv = s_pinv[i], maxq = s_maxq[i];
            ++i;
            if (d_u128_try_div_odd(nf, p, pinv, maxq)) {
                while (nf > 0xFFFFFFFFFFFFFFFFULL && d_u128_try_div_odd(nf, p, pinv, maxq)) {}
                if (nf <= 0xFFFFFFFFFFFFFFFFULL) {
                    u64 v = (u64)nf;
                    for (u64 q = v * pinv; q <= maxq; q = v * pinv) v = q;
                    nf = v;
                }
            }
        }

        if (nf > 0xFFFFFFFFFFFFFFFFULL) {
            if (d_is_prp128_base2(nf)) continue;
            u32 slot = atomicAdd(out_nf128_cnt, 1u);
            if (slot < max_in_surv) out_nf128[slot] = {sv, (u64)nf, (u64)(nf >> 64)};
            continue;
        }

        u64 v = (u64)nf;
        bool done = false, ok = true;
        while (i < n_td && v > 1ULL) {
            u32 p = s_p[i]; u64 pinv = s_pinv[i], maxq = s_maxq[i];
            ++i;
            if ((u64)p * (u64)p > v) {
                if (v > (u64)Lf || (d_is_inert_R(v) && v > 1000ULL) || (v > (u64)Bf && max_lpf < 1)) ok = false;
                done = true;
                break;
            }
            u64 q = v * pinv;
            if (q <= maxq) {
                do { v = q; q = v * pinv; } while (q <= maxq);
            }
        }
        if (!ok) continue;
        if (done || v == 1ULL) {
            u32 slot = atomicAdd(out_pass_cnt, 1u);
            if (slot < max_in_surv) out_pass[slot] = sv;
            continue;
        }
        if (d_is_prime64(v)) {
            if (v <= (u64)Lf && !(d_is_inert_R(v) && v > 1000ULL) && !(v > (u64)Bf && max_lpf < 1)) {
                u32 slot = atomicAdd(out_pass_cnt, 1u);
                if (slot < max_in_surv) out_pass[slot] = sv;
            }
            continue;
        }
        u32 slot = atomicAdd(out_nf64_cnt, 1u);
        if (slot < max_in_surv) out_nf64[slot] = {sv, v};
    }
}

// ============================================================================
// Stage 2a: Pure 64-bit Brent's Rho on Compact d_nf64 (ZERO 128-bit divergence!)
// ============================================================================
__global__ void k_factor_nf64(
    const NF64Task *__restrict__ tasks,
    const u32 *__restrict__ in_cnt,
    u32 Bf, u32 Lf, int max_lpf,
    u32 max_in_surv,
    Survivor *__restrict__ out_pass,
    u32 *__restrict__ out_pass_cnt)
{
    u32 total = *in_cnt;
    if (total > max_in_surv) total = max_in_surv;
    u64 Lf2 = (u64)Lf * (u64)Lf;
    for (u32 tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += gridDim.x * blockDim.x) {
        NF64Task tk = tasks[tid];
        u64 st[12]; int sp = 0; st[sp++] = tk.v;
        int lp_cnt = 0;
        bool ok = true;
        while (sp > 0) {
            u64 cur = st[--sp];
            if (cur == 1ULL) continue;
            if (cur <= (u64)Lf) {
                if (d_is_prime64(cur)) {
                    if (d_is_inert_R(cur) && cur > 1000ULL) { ok = false; break; }
                    if (cur > (u64)Bf && ++lp_cnt > max_lpf) { ok = false; break; }
                    continue;
                }
            } else {
                if (d_is_prime64(cur)) { ok = false; break; }
            }
            // Adaptive Brent budget: >Lf^2 needs >=3 factors -> smallest <= cur^(1/3) <= 2^21.3!
            int budget = (cur > Lf2) ? 2000 : 5000;
            u64 d = d_pollard_rho64(cur, budget);
            if (d == 0ULL || d == cur || sp + 2 > 12) { ok = false; break; }
            st[sp++] = d;
            st[sp++] = d_div_exact_odd64(cur, d);
        }
        if (ok) {
            u32 slot = atomicAdd(out_pass_cnt, 1u);
            if (slot < max_in_surv) out_pass[slot] = tk.sv;
        }
    }
}

// ============================================================================
// Stage 2b: Compact 128-bit Brent's Rho on d_nf128 (ONLY >64-bit composites!)
// ============================================================================
__global__ void k_factor_nf128(
    const NF128Task *__restrict__ tasks,
    const u32 *__restrict__ in_cnt,
    u32 Bf, u32 Lf, int max_lpf,
    u32 max_in_surv,
    Survivor *__restrict__ out_pass,
    u32 *__restrict__ out_pass_cnt)
{
    u32 total = *in_cnt;
    if (total > max_in_surv) total = max_in_surv;
    u64 Lf2 = (u64)Lf * (u64)Lf;
    for (u32 tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += gridDim.x * blockDim.x) {
        NF128Task tk = tasks[tid];
        u128 st[12]; int sp = 0; st[sp++] = ((u128)tk.hi << 64) | tk.lo;
        int lp_cnt = 0;
        bool ok = true;
        while (sp > 0) {
            u128 cur = st[--sp];
            if (cur == 1) continue;
            if (cur <= 0xFFFFFFFFFFFFFFFFULL) {
                u64 c64 = (u64)cur;
                if (c64 <= (u64)Lf) {
                    if (d_is_prime64(c64)) {
                        if (d_is_inert_R(c64) && c64 > 1000ULL) { ok = false; break; }
                        if (c64 > (u64)Bf && ++lp_cnt > max_lpf) { ok = false; break; }
                        continue;
                    }
                } else {
                    if (d_is_prime64(c64)) { ok = false; break; }
                }
                int budget = (c64 > Lf2) ? 2000 : 5000;
                u64 d = d_pollard_rho64(c64, budget);
                if (d == 0ULL || d == c64 || sp + 2 > 12) { ok = false; break; }
                st[sp++] = d;
                st[sp++] = d_div_exact_odd64(c64, d);
            } else {
                if (d_is_prp128_base2(cur)) { ok = false; break; }
                // Any >64-bit Lf-smooth number has >=3 factors (usually sieved <2^17!), smallest <= 2^21!
                u128 d = d_pollard_rho128(cur, 1800);
                if (d == 0 || d == cur || sp + 2 > 12) { ok = false; break; }
                st[sp++] = d;
                st[sp++] = d_div_exact_odd128(cur, d);
            }
        }
        if (ok) {
            u32 slot = atomicAdd(out_pass_cnt, 1u);
            if (slot < max_in_surv) out_pass[slot] = tk.sv;
        }
    }
}

// ============================================================================
// Stage 3: Division-Free GPU N_g/q Cofactorization (Granlund-Mont + Brent's Rho!)
// ============================================================================
__global__ void k_filter_ng(
    const Survivor *__restrict__ in_surv,
    const u32 *__restrict__ in_cnt,
    const SQBasis *__restrict__ sqs,
    const u32 *__restrict__ td_p,
    const u64 *__restrict__ td_pinv,
    const u64 *__restrict__ td_maxq,
    u32 n_td,
    const u32 *__restrict__ med_p,
    const u64 *__restrict__ med_pinv,
    const u64 *__restrict__ med_maxq,
    u32 n_med,
    u32 Bg, u32 Lg, int max_lpg, u32 sq_side,
    i32 off0, i32 off1, i32 off2, i32 off3,
    u32 max_in_surv,
    Survivor *__restrict__ out_surv,
    u32 *__restrict__ out_cnt)
{
    __shared__ u32 s_p[512];
    __shared__ u64 s_pinv[512];
    __shared__ u64 s_maxq[512];
    for (u32 j = threadIdx.x; j < n_td; j += blockDim.x) {
        s_p[j]    = td_p[j];
        s_pinv[j] = td_pinv[j];
        s_maxq[j] = td_maxq[j];
    }
    __syncthreads();

    u32 total = *in_cnt;
    if (total > max_in_surv) total = max_in_surv;
    u64 Lg2 = (u64)Lg * (u64)Lg;
    const u128 BIT78 = (u128)1 << 78;
    for (u32 tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += gridDim.x * blockDim.x) {
        Survivor sv = in_surv[tid];
        SQBasis sq = sqs[sv.sq_idx];
        u32 idx = sv.cell_idx;
        i64 u0 = (i64)(idx & 63u) + off0;
        i64 u1 = (i64)((idx >> 6) & 63u) + off1;
        i64 u2 = (i64)((idx >> 12) & 63u) + off2;
        i64 u3 = (i64)((idx >> 18) & 31u) + off3;

        i64 a0 = u0*sq.v[0][0] + u1*sq.v[1][0] + u2*sq.v[2][0] + u3*sq.v[3][0];
        i64 a1 = u0*sq.v[0][1] + u1*sq.v[1][1] + u2*sq.v[2][1] + u3*sq.v[3][1];
        i64 b0 = u0*sq.v[0][2] + u1*sq.v[1][2] + u2*sq.v[2][2] + u3*sq.v[3][2];
        i64 b1 = u0*sq.v[0][3] + u1*sq.v[1][3] + u2*sq.v[2][3] + u3*sq.v[3][3];

        DevU256 N = d_eval_norm_g(a0, a1, b0, b1);
        if (N.is_zero()) continue;
        if (sq_side == 1u) {
            // Exact division by odd special-q prime sq.q1 (zero hardware div!)
            u64 q1_inv = 1ULL;
            #pragma unroll
            for (int k = 0; k < 6; ++k) q1_inv *= 2ULL - (u64)sq.q1 * q1_inv;
            u64 q1_maxq = (~0ULL) / (u64)sq.q1;
            if (!d_u256_try_div_odd(N, sq.q1, q1_inv, q1_maxq)) continue;
            if (sq.q2 > 1u) {
                u64 q2_inv = 1ULL;
                #pragma unroll
                for (int k = 0; k < 6; ++k) q2_inv *= 2ULL - (u64)sq.q2 * q2_inv;
                u64 q2_maxq = (~0ULL) / (u64)sq.q2;
                if (!d_u256_try_div_odd(N, sq.q2, q2_inv, q2_maxq)) continue;
            }
        } else if (sq_side == 2u) {
            u64 q2_inv = 1ULL;
            #pragma unroll
            for (int k = 0; k < 6; ++k) q2_inv *= 2ULL - (u64)sq.q2 * q2_inv;
            u64 q2_maxq = (~0ULL) / (u64)sq.q2;
            if (!d_u256_try_div_odd(N, sq.q2, q2_inv, q2_maxq)) continue;
        }

        d_u256_strip2(N);

        u32 i = 0;
        while (i < n_td && !N.fits_u128()) {
            u32 p = s_p[i]; u64 pinv = s_pinv[i], maxq = s_maxq[i];
            ++i;
            while (!N.fits_u128() && d_u256_try_div_odd(N, p, pinv, maxq)) {}
        }
        if (!N.fits_u128()) {
            for (u32 m = 0; m < n_med; ++m) {
                u32 p = med_p[m];
                if (p > Bg) break;
                u64 pinv = med_pinv[m], maxq = med_maxq[m];
                if (d_u256_try_div_odd(N, p, pinv, maxq)) {
                    while (!N.fits_u128() && d_u256_try_div_odd(N, p, pinv, maxq)) {}
                    if (N.fits_u128()) break;
                }
            }
            if (!N.fits_u128()) continue;
        }

        u128 ng = N.to_u128();
        while (i < n_td && ng > 0xFFFFFFFFFFFFFFFFULL) {
            u32 p = s_p[i]; u64 pinv = s_pinv[i], maxq = s_maxq[i];
            ++i;
            if (d_u128_try_div_odd(ng, p, pinv, maxq)) {
                while (ng > 0xFFFFFFFFFFFFFFFFULL && d_u128_try_div_odd(ng, p, pinv, maxq)) {}
                if (ng <= 0xFFFFFFFFFFFFFFFFULL) {
                    u64 v = (u64)ng;
                    for (u64 q = v * pinv; q <= maxq; q = v * pinv) v = q;
                    ng = v;
                }
            }
        }

        int lp_cnt = 0;
        bool ok = true;
        if (ng <= 0xFFFFFFFFFFFFFFFFULL) {
            u64 v = (u64)ng;
            while (i < n_td && v > 1ULL) {
                u32 p = s_p[i]; u64 pinv = s_pinv[i], maxq = s_maxq[i];
                ++i;
                if ((u64)p * (u64)p > v) {
                    if (v > (u64)Lg || (d_is_inert_R(v) && v > 1000ULL)) { ok = false; break; }
                    if (v > (u64)Bg) lp_cnt++;
                    v = 1ULL;
                    break;
                }
                u64 q = v * pinv;
                if (q <= maxq) {
                    do { v = q; q = v * pinv; } while (q <= maxq);
                }
            }
            ng = v;
        }
        if (!ok || lp_cnt > max_lpg) continue;

        if (ng > 1) {
            u128 st[16]; int sp = 0; st[sp++] = ng;
            while (sp > 0) {
                u128 cur = st[--sp];
                if (cur == 1) continue;
                if (cur <= 0xFFFFFFFFFFFFFFFFULL) {
                    u64 c64 = (u64)cur;
                    if (c64 <= (u64)Lg) {
                        if (d_is_prime64(c64)) {
                            if (d_is_inert_R(c64) && c64 > 1000ULL) { ok = false; break; }
                            if (c64 > (u64)Bg && ++lp_cnt > max_lpg) { ok = false; break; }
                            continue;
                        }
                    } else {
                        if (d_is_prime64(c64)) { ok = false; break; }
                    }
                    int budget = (c64 > Lg2) ? 3500 : 8000;
                    u64 d = d_pollard_rho64(c64, budget);
                    if (d == 0ULL || d == c64 || sp + 2 > 16) { ok = false; break; }
                    st[sp++] = d;
                    st[sp++] = d_div_exact_odd64(c64, d);
                } else {
                    if (d_is_prp128_base2(cur)) { ok = false; break; }
                    int budget = (cur > BIT78) ? 2800 : 5000;
                    u128 d = d_pollard_rho128(cur, budget);
                    if (d == 0 || d == cur || sp + 2 > 16) { ok = false; break; }
                    st[sp++] = d;
                    st[sp++] = d_div_exact_odd128(cur, d);
                }
            }
        }
        if (!ok) continue;

        u32 slot = atomicAdd(out_cnt, 1u);
        if (slot < max_in_surv) out_surv[slot] = sv;
    }
}

// ============================================================================
// CUDA Device Helpers & 4D Lattice Sieve Kernels
// ============================================================================
__device__ __forceinline__ u32 d_mod_mul(u32 a, u32 b, u32 m) {
    return (u32)(((unsigned long long)a * (unsigned long long)b) % (unsigned long long)m);
}

__device__ __forceinline__ u32 d_mod_from_i64(long long x, u32 m) {
    long long r = x % (long long)m;
    return (u32)(r < 0 ? r + (long long)m : r);
}

__device__ __forceinline__ u32 d_mod_inv(u32 a, u32 m) {
    int t = 0, nt = 1;
    int r = (int)m, nr = (int)a;
    while (nr != 0) {
        int q = r / nr;
        int tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    return (u32)(t < 0 ? t + (int)m : t);
}

__device__ __forceinline__ void d_compute_coeffs(const SQBasis &sq, u32 ell, u32 t0, u32 y0, u32 c[4]) {
    u32 ty = d_mod_mul(t0, y0, ell);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        long long s = (long long)sq.v[k][0]
                    + (long long)t0 * (long long)sq.v[k][1]
                    - (long long)y0 * (long long)sq.v[k][2]
                    - (long long)ty * (long long)sq.v[k][3];
        c[k] = d_mod_from_i64(s, ell);
    }
}

__global__ void k_prep_small_primes(
    const FBIdeal *__restrict__ fb,
    const SQBasis *__restrict__ sqs,
    SmallPrimePrep *__restrict__ out_prep,
    SieveParams params)
{
    u32 pidx = blockIdx.x * blockDim.x + threadIdx.x;
    u32 sqi  = blockIdx.y;
    if (pidx >= params.n_small || sqi >= params.batch_size) return;

    FBIdeal id = fb[pidx];
    SQBasis sq = sqs[sqi];
    u32 ell = id.ell;

    SmallPrimePrep pr;
    pr.ell = ell;
    pr.inv_ell = (u32)((0x100000000ULL + ell - 1ULL) / (unsigned long long)ell);
    pr.logp = id.logp;

    if ((params.side == params.sq_side && (ell == sq.q1 || ell == sq.q2)) ||
        (params.sq_side == 2u && ((params.side == 0u && ell == sq.q1) || (params.side == 1u && ell == sq.q2)))) {
        pr.mode = 2; pr.off = pr.r1 = pr.r2 = pr.r3 = 0;
        out_prep[sqi * params.n_small + pidx] = pr;
        return;
    }

    u32 c[4];
    d_compute_coeffs(sq, ell, id.t0, id.y0, c);
    if (c[0] != 0) {
        u32 inv0 = d_mod_inv(c[0], ell);
        u32 r1 = d_mod_mul(c[1], inv0, ell);
        u32 r2 = d_mod_mul(c[2], inv0, ell);
        u32 r3 = d_mod_mul(c[3], inv0, ell);
        long long sum_off = (long long)params.off0
                          + (long long)r1 * (long long)params.off1
                          + (long long)r2 * (long long)params.off2
                          + (long long)r3 * (long long)params.off3;
        pr.off = d_mod_from_i64(sum_off, ell);
        pr.r1 = r1; pr.r2 = r2; pr.r3 = r3; pr.mode = 0;
    } else if ((c[1] | c[2] | c[3]) != 0) {
        long long sum_off = (long long)c[1] * (long long)params.off1
                          + (long long)c[2] * (long long)params.off2
                          + (long long)c[3] * (long long)params.off3;
        pr.off = d_mod_from_i64(sum_off, ell);
        pr.r1 = c[1]; pr.r2 = c[2]; pr.r3 = c[3]; pr.mode = 1;
    } else {
        pr.mode = 2; pr.off = pr.r1 = pr.r2 = pr.r3 = 0;
    }
    out_prep[sqi * params.n_small + pidx] = pr;
}

__global__ void k_sieve_small_primes(
    const SmallPrimePrep *__restrict__ preps,
    uint4 *__restrict__ sieve_out,
    SieveParams params)
{
    u32 line_id = blockIdx.x * blockDim.x + threadIdx.x;
    u32 sqi     = blockIdx.y;
    if (line_id >= N_LINES || sqi >= params.batch_size) return;

    u32 i1 = line_id & 63u;
    u32 i2 = (line_id >> 6) & 63u;
    u32 i3 = (line_id >> 12) & 31u;

    uint8_t line[64];
    #pragma unroll
    for (int k = 0; k < 64; ++k) line[k] = 0;

    u32 base_p = sqi * params.n_small;
    u32 n_sm = params.n_small;

    for (u32 p = 0; p < n_sm; ++p) {
        SmallPrimePrep pr = preps[base_p + p];
        u32 ell = pr.ell;
        u32 num = pr.off + pr.r1 * i1 + pr.r2 * i2 + pr.r3 * i3;
        u32 q_est = __umulhi(num, pr.inv_ell);
        int rem = (int)num - (int)(q_est * ell);
        if (rem < 0) rem += (int)ell;
        else if (rem >= (int)ell) rem -= (int)ell;
        u32 s = (u32)rem;

        if (pr.mode == 0) {
            u32 i0 = (s == 0u) ? 0u : (ell - s);
            uint8_t lp = (uint8_t)pr.logp;
            while (i0 < 64u) {
                line[i0] += lp;
                i0 += ell;
            }
        } else if (pr.mode == 1 && s == 0u) {
            uint8_t lp = (uint8_t)pr.logp;
            #pragma unroll
            for (int k = 0; k < 64; ++k) line[k] += lp;
        }
    }

    uint4 w0, w1, w2, w3;
    w0.x = (u32)line[0]  | ((u32)line[1]  << 8) | ((u32)line[2]  << 16) | ((u32)line[3]  << 24);
    w0.y = (u32)line[4]  | ((u32)line[5]  << 8) | ((u32)line[6]  << 16) | ((u32)line[7]  << 24);
    w0.z = (u32)line[8]  | ((u32)line[9]  << 8) | ((u32)line[10] << 16) | ((u32)line[11] << 24);
    w0.w = (u32)line[12] | ((u32)line[13] << 8) | ((u32)line[14] << 16) | ((u32)line[15] << 24);
    w1.x = (u32)line[16] | ((u32)line[17] << 8) | ((u32)line[18] << 16) | ((u32)line[19] << 24);
    w1.y = (u32)line[20] | ((u32)line[21] << 8) | ((u32)line[22] << 16) | ((u32)line[23] << 24);
    w1.z = (u32)line[24] | ((u32)line[25] << 8) | ((u32)line[26] << 16) | ((u32)line[27] << 24);
    w1.w = (u32)line[28] | ((u32)line[29] << 8) | ((u32)line[30] << 16) | ((u32)line[31] << 24);
    w2.x = (u32)line[32] | ((u32)line[33] << 8) | ((u32)line[34] << 16) | ((u32)line[35] << 24);
    w2.y = (u32)line[36] | ((u32)line[37] << 8) | ((u32)line[38] << 16) | ((u32)line[39] << 24);
    w2.z = (u32)line[40] | ((u32)line[41] << 8) | ((u32)line[42] << 16) | ((u32)line[43] << 24);
    w2.w = (u32)line[44] | ((u32)line[45] << 8) | ((u32)line[46] << 16) | ((u32)line[47] << 24);
    w3.x = (u32)line[48] | ((u32)line[49] << 8) | ((u32)line[50] << 16) | ((u32)line[51] << 24);
    w3.y = (u32)line[52] | ((u32)line[53] << 8) | ((u32)line[54] << 16) | ((u32)line[55] << 24);
    w3.z = (u32)line[56] | ((u32)line[57] << 8) | ((u32)line[58] << 16) | ((u32)line[59] << 24);
    w3.w = (u32)line[60] | ((u32)line[61] << 8) | ((u32)line[62] << 16) | ((u32)line[63] << 24);

    u32 out_idx = (sqi * N_LINES + line_id) * 4u;
    sieve_out[out_idx]     = w0;
    sieve_out[out_idx + 1] = w1;
    sieve_out[out_idx + 2] = w2;
    sieve_out[out_idx + 3] = w3;
}

__device__ __forceinline__ float d_det3(float a00, float a01, float a02,
                                        float a10, float a11, float a12,
                                        float a20, float a21, float a22) {
    return a00 * (a11 * a22 - a12 * a21)
         - a01 * (a10 * a22 - a12 * a20)
         + a02 * (a10 * a21 - a11 * a20);
}

__device__ __forceinline__ bool d_invert_4x4(const int E[4][4], float inv[4][4]) {
    float m[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            m[i][j] = (float)E[i][j];

    float cof[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int r0 = (r == 0) ? 1 : 0;
        int r1 = (r <= 1) ? 2 : 1;
        int r2 = (r <= 2) ? 3 : 2;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int c0 = (c == 0) ? 1 : 0;
            int c1 = (c <= 1) ? 2 : 1;
            int c2 = (c <= 2) ? 3 : 2;
            float d = d_det3(m[r0][c0], m[r0][c1], m[r0][c2],
                             m[r1][c0], m[r1][c1], m[r1][c2],
                             m[r2][c0], m[r2][c1], m[r2][c2]);
            cof[r][c] = (((r + c) & 1) ? -d : d);
        }
    }
    float det = m[0][0]*cof[0][0] + m[0][1]*cof[0][1] + m[0][2]*cof[0][2] + m[0][3]*cof[0][3];
    if (fabsf(det) < 0.5f) return false;
    float idet = 1.0f / det;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            inv[i][j] = cof[j][i] * idet;
    return true;
}

__device__ __forceinline__ void d_recompute_gs_range(const int E[4][4], int from_row, int to_row,
                                                     float Bs[4][4], float mu[4][4], float Bn[4]) {
    for (int i = from_row; i <= to_row; ++i) {
        float v0 = (float)E[i][0], v1 = (float)E[i][1], v2 = (float)E[i][2], v3 = (float)E[i][3];
        float b0 = v0, b1 = v1, b2 = v2, b3 = v3;
        for (int j = 0; j < i; ++j) {
            float m = (b0*Bs[j][0] + b1*Bs[j][1] + b2*Bs[j][2] + b3*Bs[j][3]) / Bn[j];
            mu[i][j] = m;
            v0 -= m * Bs[j][0]; v1 -= m * Bs[j][1]; v2 -= m * Bs[j][2]; v3 -= m * Bs[j][3];
        }
        Bs[i][0] = v0; Bs[i][1] = v1; Bs[i][2] = v2; Bs[i][3] = v3;
        Bn[i] = v0*v0 + v1*v1 + v2*v2 + v3*v3;
    }
}

__device__ __forceinline__ void d_clamp_k0(int p, int e, int cmin, int cmax, int &lo, int &hi) {
    if (e == 0) {
        if (p < cmin || p > cmax) { lo = 1; hi = 0; }
    } else if (e > 0) {
        int nl = cmin - p, nh = cmax - p;
        int cl = (nl >= 0) ? ((nl + e - 1) / e) : (nl / e);
        int fl = (nh >= 0) ? (nh / e) : ((nh - e + 1) / e);
        if (cl > lo) lo = cl;
        if (fl < hi) hi = fl;
    } else {
        int ae = -e;
        int nl = p - cmax, nh = p - cmin;
        int cl = (nl >= 0) ? ((nl + ae - 1) / ae) : (nl / ae);
        int fl = (nh >= 0) ? (nh / ae) : ((nh - ae + 1) / ae);
        if (cl > lo) lo = cl;
        if (fl < hi) hi = fl;
    }
}

__global__ void k_sieve_large_primes(
    const FBIdeal *__restrict__ fb_large,
    const SQBasis *__restrict__ sqs,
    u32 *__restrict__ sieve_u32,
    SieveParams params)
{
    __shared__ SQBasis s_sq;
    u32 sqi = blockIdx.y;
    if (sqi >= params.batch_size) return;
    if (threadIdx.x == 0) s_sq = sqs[sqi];
    __syncthreads();

    u32 pidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pidx >= params.n_large) return;

    FBIdeal id = fb_large[pidx];
    u32 ell = id.ell;
    if ((params.side == params.sq_side && (ell == s_sq.q1 || ell == s_sq.q2)) ||
        (params.sq_side == 2u && ((params.side == 0u && ell == s_sq.q1) || (params.side == 1u && ell == s_sq.q2)))) return;

    u32 c[4];
    d_compute_coeffs(s_sq, ell, id.t0, id.y0, c);
    int piv = -1;
    for (int i = 0; i < 4; ++i) if (c[i] != 0u) { piv = i; break; }
    if (piv < 0) return;

    u32 inv_p = d_mod_inv(c[piv], ell);
    int half_l = (int)(ell >> 1);

    int E[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            E[i][j] = 0;

    E[0][piv] = (int)ell;
    int row = 1;
    for (int j = 0; j < 4; ++j) {
        if (j == piv) continue;
        u32 rj = d_mod_mul(c[j], inv_p, ell);
        int val = (rj == 0u) ? 0 : (int)(ell - rj);
        if (val > half_l) val -= (int)ell;
        E[row][piv] = val;
        E[row][j]   = 1;
        row++;
    }

    float Bs[4][4], mu[4][4], Bn[4];
    d_recompute_gs_range(E, 0, 3, Bs, mu, Bn);
    int k = 1, iter = 0;
    while (k < 4 && iter < 28) {
        iter++;
        bool changed = false;
        for (int j = k - 1; j >= 0; --j) {
            if (fabsf(mu[k][j]) > 0.5f) {
                int r = (int)rintf(mu[k][j]);
                if (r != 0) {
                    for (int m = 0; m < 4; ++m) E[k][m] -= r * E[j][m];
                    changed = true;
                    for (int t = 0; t < j; ++t) mu[k][t] -= (float)r * mu[j][t];
                    mu[k][j] -= (float)r;
                }
            }
        }
        if (changed) d_recompute_gs_range(E, k, k, Bs, mu, Bn);
        if (Bn[k] >= (0.60f - mu[k][k-1]*mu[k][k-1]) * Bn[k-1]) {
            k++;
        } else {
            for (int m = 0; m < 4; ++m) { int tmp = E[k][m]; E[k][m] = E[k-1][m]; E[k-1][m] = tmp; }
            d_recompute_gs_range(E, k - 1, 3, Bs, mu, Bn);
            k = (k > 1) ? (k - 1) : 1;
        }
    }

    float Einv[4][4];
    if (!d_invert_4x4(E, Einv)) return;

    const int lo0 = params.off0, hi0 = params.off0 + 63;
    const int lo1 = params.off1, hi1 = params.off1 + 63;
    const int lo2 = params.off2, hi2 = params.off2 + 63;
    const int lo3 = params.off3, hi3 = params.off3 + 31;
    const float L[4] = {(float)lo0, (float)lo1, (float)lo2, (float)lo3};
    const float U[4] = {(float)hi0, (float)hi1, (float)hi2, (float)hi3};

    int kmin[4], kmax[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float mn = 0.0f, mx = 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float a = L[m] * Einv[m][j], b = U[m] * Einv[m][j];
            mn += fminf(a, b); mx += fmaxf(a, b);
        }
        kmin[j] = (int)ceilf(mn - 0.05f);
        kmax[j] = (int)floorf(mx + 0.05f);
    }

    u32 vol = (u32)(max(0, kmax[1]-kmin[1]+1)) * (u32)(max(0, kmax[2]-kmin[2]+1)) * (u32)(max(0, kmax[3]-kmin[3]+1));
    if (vol == 0u || vol > 32768u) return;

    u32 base_u32 = sqi * BOX_U32;
    u32 lp = id.logp;
    int e00 = E[0][0], e01 = E[0][1], e02 = E[0][2], e03 = E[0][3];

    for (int k3 = kmin[3]; k3 <= kmax[3]; ++k3) {
        int b3_0 = k3*E[3][0], b3_1 = k3*E[3][1], b3_2 = k3*E[3][2], b3_3 = k3*E[3][3];
        for (int k2 = kmin[2]; k2 <= kmax[2]; ++k2) {
            int b2_0 = b3_0 + k2*E[2][0], b2_1 = b3_1 + k2*E[2][1];
            int b2_2 = b3_2 + k2*E[2][2], b2_3 = b3_3 + k2*E[2][3];
            for (int k1 = kmin[1]; k1 <= kmax[1]; ++k1) {
                int p0 = b2_0 + k1*E[1][0], p1 = b2_1 + k1*E[1][1];
                int p2 = b2_2 + k1*E[1][2], p3 = b2_3 + k1*E[1][3];
                int lo = kmin[0], hi = kmax[0];
                d_clamp_k0(p0, e00, lo0, hi0, lo, hi); if (lo > hi) continue;
                d_clamp_k0(p1, e01, lo1, hi1, lo, hi); if (lo > hi) continue;
                d_clamp_k0(p2, e02, lo2, hi2, lo, hi); if (lo > hi) continue;
                d_clamp_k0(p3, e03, lo3, hi3, lo, hi); if (lo > hi) continue;

                int u0 = p0 + lo*e00, u1 = p1 + lo*e01, u2 = p2 + lo*e02, u3 = p3 + lo*e03;
                for (int k0 = lo; k0 <= hi; ++k0) {
                    u32 idx = ((((u32)(u3 - lo3) << 6) | (u32)(u2 - lo2)) << 6 | (u32)(u1 - lo1)) << 6 | (u32)(u0 - lo0);
                    atomicAdd(&sieve_u32[base_u32 + (idx >> 2)], lp << ((idx & 3u) << 3));
                    u0 += e00; u1 += e01; u2 += e02; u3 += e03;
                }
            }
        }
    }
}

__global__ void k_extract_survivors(
    const u32 *__restrict__ sieve_f,
    const u32 *__restrict__ sieve_g,
    const SQBasis *__restrict__ sqs,
    Survivor *__restrict__ out_surv,
    u32 *__restrict__ out_count,
    SieveParams params)
{
    __shared__ SQBasis sq;
    u32 sqi = blockIdx.y;
    if (sqi >= params.batch_size) return;
    if (threadIdx.x == 0) sq = sqs[sqi];
    __syncthreads();

    u32 word_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (word_idx >= BOX_U32) return;

    u32 pos = sqi * BOX_U32 + word_idx;
    u32 wf = sieve_f[pos];
    u32 wg = sieve_g[pos];

    // Fast skip if no byte passes min coarse floor (14 on f, 36 on g)
    // Check per byte
    u32 cell0 = word_idx << 2;
    int u0_base = (int)(cell0 & 63u) + params.off0;
    int u1      = (int)((cell0 >> 6) & 63u) + params.off1;
    int u2      = (int)((cell0 >> 12) & 63u) + params.off2;
    int u3      = (int)((cell0 >> 18) & 31u) + params.off3;

    float log2_q = __log2f((float)sq.q);
    float lq_f = (params.sq_side == 0u) ? log2_q : ((params.sq_side == 2u) ? __log2f((float)sq.q1) : 0.0f);
    float lq_g = (params.sq_side == 1u) ? log2_q : ((params.sq_side == 2u) ? __log2f((float)sq.q2) : 0.0f);
    float base_a0 = (float)(u1*sq.v[1][0] + u2*sq.v[2][0] + u3*sq.v[3][0]);
    float base_a1 = (float)(u1*sq.v[1][1] + u2*sq.v[2][1] + u3*sq.v[3][1]);
    float base_b0 = (float)(u1*sq.v[1][2] + u2*sq.v[2][2] + u3*sq.v[3][2]);
    float base_b1 = (float)(u1*sq.v[1][3] + u2*sq.v[2][3] + u3*sq.v[3][3]);
    float v00 = (float)sq.v[0][0], v01 = (float)sq.v[0][1];
    float v02 = (float)sq.v[0][2], v03 = (float)sq.v[0][3];

    float a0 = base_a0 + (float)u0_base * v00;
    float a1 = base_a1 + (float)u0_base * v01;
    float b0 = base_b0 + (float)u0_base * v02;
    float b1 = base_b1 + (float)u0_base * v03;

    float sf_slack = (float)params.thresh_f;
    float sg_slack = (float)params.thresh_g;

    #pragma unroll
    for (u32 b = 0; b < 4u; ++b) {
        u32 sf = (wf >> (b << 3)) & 0xFFu;
        u32 sg = (wg >> (b << 3)) & 0xFFu;
        if (sf >= 14u && sg >= 36u) {
            float nb = b0*b0 - b0*b1 + 2.0f*b1*b1;
            float na = a0*a0 - a0*a1 + 2.0f*a1*a1;
            if (nb >= 0.5f && na >= 0.5f) {
                float est_g = 125.74f + 2.0f * __log2f(nb) - lq_g;
                float est_f = 4.0f * __log2f(na + 7.1f * nb) - lq_f;
                if ((float)sf + sf_slack >= est_f && (float)sg + sg_slack >= est_g) {
                    u32 slot = atomicAdd(out_count, 1u);
                    if (slot < params.max_survivors) {
                        out_surv[slot] = { sqi, cell0 | b };
                    }
                }
            }
        }
        a0 += v00; a1 += v01; b0 += v02; b1 += v03;
    }
}

// ============================================================================
// CPU Cofactorizer (identical to siever.mm!)
// ============================================================================
static std::vector<u32> g_td_small, g_td_med;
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
            } else if (!is_inert_R(i)) g_td_med.push_back(i);
            for (u64 j = (u64)i * i; j <= med_lim; j += i) comp[j] = 1;
        }
    }
}

static bool factor_candidate(u256 N, u32 B, u32 L, int max_lp, std::vector<u64> &primes_out) {
    primes_out.clear();
    if (N.is_zero()) return false;
    size_t idx = 0, n_td = g_td_small.size();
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
            if (v % p == 0) do { v /= p; primes_out.push_back(p); } while (v % p == 0);
        }
        N = u256::from_u128(v);
    }
    if (N.fits_u64()) {
        u64 v = N.w[0];
        while (idx < n_td && v > 1) {
            u32 p = g_td_small[idx++];
            if ((u64)p * p > v) {
                if (v > L || (is_inert_R(v) && v > B2_INERT)) return false;
                primes_out.push_back(v); v = 1; break;
            }
            if (v % p == 0) do { v /= p; primes_out.push_back(p); } while (v % p == 0);
        }
        if (v == 1) {
            int lp_cnt = 0; for (u64 pr : primes_out) if (pr > B) lp_cnt++;
            return lp_cnt <= max_lp;
        }
        N = u256::from_u64(v);
    }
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
    u128 stack[24]; int sp = 0; stack[sp++] = N.to_u128();
    int lp_cnt = 0; for (u64 pr : primes_out) if (pr > B) lp_cnt++;
    while (sp > 0) {
        u128 cur = stack[--sp];
        if (cur == 1) continue;
        if (cur <= L) {
            if (is_prime128(cur)) {
                u64 pr = (u64)cur;
                if (is_inert_R(pr) && pr > B2_INERT) return false;
                if (pr > B && ++lp_cnt > max_lp) return false;
                primes_out.push_back(pr); continue;
            }
        } else {
            if (is_prime128(cur)) return false;
        }
        u128 d = (cur <= 0xFFFFFFFFFFFFFFFFULL) ? (u128)pollard_rho64((u64)cur, 8192) : pollard_rho128(cur, 8192);
        if (d == 0 || d == cur || sp + 2 > 24) return false;
        stack[sp++] = d; stack[sp++] = cur / d;
    }
    return true;
}

struct RelKey {
    i32 a0, a1, b0, b1;
    bool operator==(const RelKey &o) const { return a0==o.a0 && a1==o.a1 && b0==o.b0 && b1==o.b1; }
};
struct RelKeyHash {
    size_t operator()(const RelKey &k) const {
        u64 h1 = ((u64)(u32)k.a0 << 32) | (u32)k.a1;
        u64 h2 = ((u64)(u32)k.b0 << 32) | (u32)k.b1;
        h1 ^= h2 * 0x9e3779b97f4a7c15ULL; h1 ^= (h1 >> 30); h1 *= 0xbf58476d1ce4e5b9ULL; h1 ^= (h1 >> 27);
        return (size_t)h1;
    }
};

// Parallel special-q 4D LLL generator!
static std::vector<SQBasis> generate_prime_sqs(u32 q_min, u32 q_max, double skew_w) {
    std::vector<uint8_t> comp(q_max + 1, 0);
    for (u32 i = 2; (u64)i * i <= q_max; ++i)
        if (!comp[i]) for (u32 j = i * i; j <= q_max; j += i) comp[j] = 1;
    std::vector<u32> primes;
    for (u32 q = std::max(q_min, 11u); q <= q_max; ++q)
        if (!comp[q] && !is_inert_R(q)) primes.push_back(q);

    int nt = std::max(1, (int)std::thread::hardware_concurrency());
    std::vector<std::vector<SQBasis>> local(nt);
    std::atomic<size_t> next_i{0};
    const double weights[4] = {1.0, 1.0, skew_w, skew_w};
    auto worker = [&](int tid) {
        while (true) {
            size_t st = next_i.fetch_add(512, std::memory_order_relaxed);
            if (st >= primes.size()) break;
            size_t en = std::min(st + 512, primes.size());
            for (size_t i = st; i < en; ++i) {
                u32 q = primes[i];
                i64 s7 = sqrt_mod64((u64)(q - (7 % q)) % q, q);
                if (s7 < 0) continue;
                u64 inv2 = (q + 1) >> 1;
                u64 ts[2] = { ((q - 1 + (u64)s7) * inv2) % q, ((q - 1 + q - (u64)s7) * inv2) % q };
                int nt_r = (ts[0] == ts[1]) ? 1 : 2;
                for (int ti = 0; ti < nt_r; ++ti) {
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
                    local[tid].push_back(sq);
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();

    std::vector<SQBasis> out;
    for (auto &v : local) out.insert(out.end(), v.begin(), v.end());
    std::sort(out.begin(), out.end(), [](const SQBasis &a, const SQBasis &b) { return a.q < b.q; });
    return out;
}

// Parallel f-side prime special-q 4D LLL generator!
static std::vector<SQBasis> generate_prime_f_sqs(u32 q_min, u32 q_max, double skew_w) {
    std::vector<uint8_t> comp(q_max + 1, 0);
    for (u32 i = 2; (u64)i * i <= q_max; ++i)
        if (!comp[i]) for (u32 j = i * i; j <= q_max; j += i) comp[j] = 1;
    std::vector<u32> primes;
    for (u32 q = std::max(q_min, 11u); q <= q_max; ++q)
        if (!comp[q] && !is_inert_R(q)) primes.push_back(q);

    int nt = std::max(1, (int)std::thread::hardware_concurrency());
    std::vector<std::vector<SQBasis>> local(nt);
    std::atomic<size_t> next_i{0};
    const double weights[4] = {1.0, 1.0, skew_w, skew_w};
    auto worker = [&](int tid) {
        while (true) {
            size_t st = next_i.fetch_add(512, std::memory_order_relaxed);
            if (st >= primes.size()) break;
            size_t en = std::min(st + 512, primes.size());
            for (size_t i = st; i < en; ++i) {
                u32 q = primes[i];
                i64 s7 = sqrt_mod64((u64)(q - (7 % q)) % q, q);
                if (s7 < 0) continue;
                u64 inv2 = (q + 1) >> 1;
                u64 ts[2] = { ((q - 1 + (u64)s7) * inv2) % q, ((q - 1 + q - (u64)s7) * inv2) % q };
                int nt_r = (ts[0] == ts[1]) ? 1 : 2;
                for (int ti = 0; ti < nt_r; ++ti) {
                    u64 t0 = ts[ti];
                    u64 A2 = (1 + 10 * t0) % q;
                    i64 f0s = (-49 - 20 * (i64)t0) % (i64)q;
                    u64 A0 = (u64)(f0s < 0 ? f0s + (i64)q : f0s);
                    u64 disc = (mul_mod64(A2, A2, q) + q - mul_mod64(4, A0, q)) % q;
                    i64 sd = sqrt_mod64(disc, q);
                    if (sd < 0) continue;
                    u64 zs[2] = {
                        mul_mod64((q - A2 + (u64)sd) % q, inv2, q),
                        mul_mod64((q - A2 + q - (u64)sd) % q, inv2, q)
                    };
                    int nz = (zs[0] == zs[1]) ? 1 : 2;
                    for (int zi = 0; zi < nz; ++zi) {
                        i64 y = sqrt_mod64(zs[zi], q);
                        if (y <= 0) continue;
                        u64 y0 = std::min((u64)y, (u64)q - (u64)y);
                        u64 c1 = (q - t0) % q, c2 = y0 % q, c3 = mul_mod64(t0, y0, q);
                        i64 M[4][4] = {{(i64)q,0,0,0}, {(i64)c1,1,0,0}, {(i64)c2,0,1,0}, {(i64)c3,0,0,1}};
                        lll_4d(M, weights, 0.99);
                        SQBasis sq{}; sq.q = q; sq.q1 = q; sq.q2 = 1;
                        for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) sq.v[r][c] = (i32)M[r][c];
                        local[tid].push_back(sq);
                    }
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();

    std::vector<SQBasis> out;
    for (auto &v : local) out.insert(out.end(), v.begin(), v.end());
    std::sort(out.begin(), out.end(), [](const SQBasis &a, const SQBasis &b) { return a.q < b.q; });
    return out;
}

// Parallel composite special-q = q1 * q2 (f-side, g-side, or mixed f*g CRT) 4D LLL generator!
static std::vector<SQBasis> generate_composite_sqs(
    u32 sq_side, u32 p1_min, u32 p1_max, u32 p2_min, u32 p2_max,
    u32 q_min, u32 q_max, double skew_w, size_t max_sqs)
{
    u32 pmax = std::max(p1_max, p2_max);
    std::vector<uint8_t> comp(pmax + 1, 0);
    for (u32 i = 2; (u64)i * i <= pmax; ++i)
        if (!comp[i]) for (u32 j = i * i; j <= pmax; j += i) comp[j] = 1;

    struct GId { u32 p, t0, y0; };
    auto collect_side = [&](int side, u32 lo, u32 hi) {
        std::vector<GId> res;
        for (u32 p = std::max(11u, lo); p <= hi; ++p) {
            if (comp[p] || is_inert_R(p)) continue;
            i64 s7 = sqrt_mod64((u64)(p - (7 % p)) % p, p);
            if (s7 < 0) continue;
            u64 inv2 = (p + 1) >> 1;
            u64 ts[2] = { ((p - 1 + (u64)s7) * inv2) % p, ((p - 1 + p - (u64)s7) * inv2) % p };
            int nt_r = (ts[0] == ts[1]) ? 1 : 2;
            for (int ti = 0; ti < nt_r; ++ti) {
                u64 t0 = ts[ti];
                if (side == 1) {
                    u64 gval = (X_ABS % p + 5 * t0) % p;
                    u64 rhs = (gval == 0) ? 0 : (p - gval);
                    i64 y = sqrt_mod64(rhs, p);
                    if (y <= 0) continue;
                    res.push_back({p, (u32)t0, (u32)std::min((u64)y, (u64)p - (u64)y)});
                } else {
                    u64 A2 = (1 + 10 * t0) % p;
                    i64 f0s = (-49 - 20 * (i64)t0) % (i64)p;
                    u64 A0 = (u64)(f0s < 0 ? f0s + (i64)p : f0s);
                    u64 disc = (mul_mod64(A2, A2, p) + p - mul_mod64(4, A0, p)) % p;
                    i64 sd = sqrt_mod64(disc, p);
                    if (sd < 0) continue;
                    u64 zs[2] = {
                        mul_mod64((p - A2 + (u64)sd) % p, inv2, p),
                        mul_mod64((p - A2 + p - (u64)sd) % p, inv2, p)
                    };
                    int nz = (zs[0] == zs[1]) ? 1 : 2;
                    for (int zi = 0; zi < nz; ++zi) {
                        i64 y = sqrt_mod64(zs[zi], p);
                        if (y <= 0) continue;
                        res.push_back({p, (u32)t0, (u32)std::min((u64)y, (u64)p - (u64)y)});
                    }
                }
            }
        }
        return res;
    };
    std::vector<GId> g1 = collect_side(sq_side == 1u ? 1 : 0, p1_min, p1_max);
    std::vector<GId> g2 = collect_side(sq_side == 0u ? 0 : 1, p2_min, p2_max);

    struct PairJob { u32 i1, i2; uint8_t flip; u32 q; };
    std::vector<PairJob> jobs;
    jobs.reserve(std::min<size_t>(max_sqs, 4000000));
    for (u32 i = 0; i < (u32)g1.size(); ++i) {
        u64 q1 = g1[i].p;
        for (u32 j = 0; j < (u32)g2.size(); ++j) {
            u64 q2 = g2[j].p;
            if (sq_side != 2u) { if (q2 <= q1) continue; }
            else { if (q2 == q1) continue; }
            u64 q = q1 * q2;
            if (q < (u64)q_min) continue;
            if (q > (u64)q_max) break;
            jobs.push_back({i, j, 0, (u32)q});
            jobs.push_back({i, j, 1, (u32)q});
        }
    }
    std::sort(jobs.begin(), jobs.end(), [](const PairJob &a, const PairJob &b) { return a.q < b.q; });
    if (jobs.size() > max_sqs) jobs.resize(max_sqs);

    int nt = std::max(1, (int)std::thread::hardware_concurrency());
    std::vector<SQBasis> out(jobs.size());
    std::atomic<size_t> next_i{0};
    const double weights[4] = {1.0, 1.0, skew_w, skew_w};
    auto worker = [&]() {
        while (true) {
            size_t st = next_i.fetch_add(1024, std::memory_order_relaxed);
            if (st >= jobs.size()) break;
            size_t en = std::min(st + 1024, jobs.size());
            for (size_t k = st; k < en; ++k) {
                const auto &jb = jobs[k];
                const GId &a = g1[jb.i1], &b = g2[jb.i2];
                u64 q1 = a.p, q2 = b.p, q = (u64)jb.q;
                u64 inv_q1 = inv_mod64(q1 % q2, q2);
                u64 t1 = a.t0, t2 = b.t0;
                u64 dt = (t2 + q2 - (t1 % q2)) % q2;
                u64 T0 = t1 + q1 * ((dt * inv_q1) % q2);
                u64 y1 = a.y0, y2 = jb.flip ? (q2 - b.y0) : b.y0;
                u64 dy = (y2 + q2 - (y1 % q2)) % q2;
                u64 Y0 = y1 + q1 * ((dy * inv_q1) % q2);
                u64 c1 = (q - T0) % q;
                u64 c2 = Y0 % q;
                u64 c3 = (u64)(((u128)T0 * (u128)Y0) % q);
                i64 M[4][4] = {{(i64)q,0,0,0}, {(i64)c1,1,0,0}, {(i64)c2,0,1,0}, {(i64)c3,0,0,1}};
                lll_4d(M, weights, 0.99);
                SQBasis sq{}; sq.q = (u32)q; sq.q1 = (u32)q1; sq.q2 = (u32)q2;
                for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) sq.v[r][c] = (i32)M[r][c];
                out[k] = sq;
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back(worker);
    for (auto &t : ths) t.join();
    return out;
}

int main(int argc, char **argv) {
    u32 Bf = 1u << 18, Bg = 1u << 19;
    u32 sieve_Bf = 1u << 17, sieve_Bg = 1u << 18;
    u32 Lf = 1u << 24, Lg = 1u << 25;
    u32 q_min = 16384, q_max = 16777216;
    u32 small_lim = 2048;
    u32 thresh_f = 52, thresh_g = 87;
    int max_lpf = 2, max_lpg = 3;
    u32 batch_size = 16;
    u32 max_rels = 4000000;
    double skew_w = 6.0;
    int tile_id = 0;
    int req_threads = 56;
    bool do_profile = false;
    bool comp_q = false;
    u32 sq_side = 1; // 1 = g-side special-q, 0 = f-side special-q
    u32 p1_min = 500, p1_max = 16384, p2_min = 1000, p2_max = 65536;
    size_t max_sqs = 2000000;
    std::string out_path = "/workspace/relations.txt";
    std::string seed_keys_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bf" && i+1 < argc) Bf = std::stoul(argv[++i]);
        else if (a == "--bg" && i+1 < argc) Bg = std::stoul(argv[++i]);
        else if (a == "--sieve-bf" && i+1 < argc) sieve_Bf = std::stoul(argv[++i]);
        else if (a == "--sieve-bg" && i+1 < argc) sieve_Bg = std::stoul(argv[++i]);
        else if (a == "--lf" && i+1 < argc) Lf = std::stoul(argv[++i]);
        else if (a == "--lg" && i+1 < argc) Lg = std::stoul(argv[++i]);
        else if (a == "--qmin" && i+1 < argc) q_min = std::stoul(argv[++i]);
        else if (a == "--qmax" && i+1 < argc) q_max = std::stoul(argv[++i]);
        else if (a == "--tf" && i+1 < argc) thresh_f = std::stoul(argv[++i]);
        else if (a == "--tg" && i+1 < argc) thresh_g = std::stoul(argv[++i]);
        else if (a == "--lpf" && i+1 < argc) max_lpf = std::stoi(argv[++i]);
        else if (a == "--lpg" && i+1 < argc) max_lpg = std::stoi(argv[++i]);
        else if (a == "--batch" && i+1 < argc) batch_size = std::stoul(argv[++i]);
        else if (a == "--max-rels" && i+1 < argc) max_rels = std::stoul(argv[++i]);
        else if (a == "--profile") do_profile = true;
        else if (a == "--comp-q") comp_q = true;
        else if (a == "--f-side") sq_side = 0;
        else if (a == "--fg-q") { comp_q = true; sq_side = 2; }
        else if (a == "--p1min" && i+1 < argc) p1_min = std::stoul(argv[++i]);
        else if (a == "--p1max" && i+1 < argc) p1_max = std::stoul(argv[++i]);
        else if (a == "--p2min" && i+1 < argc) p2_min = std::stoul(argv[++i]);
        else if (a == "--p2max" && i+1 < argc) p2_max = std::stoul(argv[++i]);
        else if (a == "--max-sqs" && i+1 < argc) max_sqs = std::stoull(argv[++i]);
        else if (a == "--skew" && i+1 < argc) skew_w = std::stod(argv[++i]);
        else if (a == "--tile" && i+1 < argc) tile_id = std::stoi(argv[++i]);
        else if (a == "--threads" && i+1 < argc) req_threads = std::stoi(argv[++i]);
        else if (a == "--out" && i+1 < argc) out_path = argv[++i];
        else if (a == "--seed-keys" && i+1 < argc) seed_keys_path = argv[++i];
    }

    // Mega-box 64x64x64x32 (2^23) isotropic radius-32 tiles!
    static const i32 TILES[32][4] = {
        // 0: center [-32,31]^3 x [0,31]; 1-7: 7 face neighbors (u3>=0)
        {-32,-32,-32, 0}, { 32,-32,-32, 0}, {-96,-32,-32, 0}, {-32, 32,-32, 0},
        {-32,-96,-32, 0}, {-32,-32, 32, 0}, {-32,-32,-96, 0}, {-32,-32,-32,32},
        // 8-25: 18 edge neighbors
        { 32, 32,-32, 0}, { 32,-96,-32, 0}, {-96, 32,-32, 0}, {-96,-96,-32, 0},
        { 32,-32, 32, 0}, { 32,-32,-96, 0}, {-96,-32, 32, 0}, {-96,-32,-96, 0},
        {-32, 32, 32, 0}, {-32, 32,-96, 0}, {-32,-96, 32, 0}, {-32,-96,-96, 0},
        { 32,-32,-32,32}, {-96,-32,-32,32}, {-32, 32,-32,32}, {-32,-96,-32,32},
        {-32,-32, 32,32}, {-32,-32,-96,32},
        // 26-31: 6 3D-corner neighbors
        { 32, 32, 32, 0}, { 32, 32,-96, 0}, { 32,-96, 32, 0}, { 32,-96,-96, 0},
        {-96, 32, 32, 0}, {-96, 32,-96, 0},
    };
    i32 off0 = TILES[tile_id & 31][0], off1 = TILES[tile_id & 31][1];
    i32 off2 = TILES[tile_id & 31][2], off3 = TILES[tile_id & 31][3];

    int n_gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_gpus));
    int hw_cpus = std::max(1, (int)std::thread::hardware_concurrency());
    int total_cpus = std::min(req_threads, hw_cpus);
    printf("===================================================================\n");
    printf("  MNT4-126 SexTNFS Multi-GPU CUDA Siever (%d GPUs + %d vCPUs, GPU N_f filter ON!)\n", n_gpus, total_cpus);
    printf("===================================================================\n");
    for (int g = 0; g < n_gpus; ++g) {
        cudaDeviceProp prop; cudaGetDeviceProperties(&prop, g);
        printf("  GPU %d: %s (SM %d.%d, %d SMs, %.1f GB VRAM)\n",
               g, prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / 1e9);
    }

    init_td_primes(2048, 32768);
    std::vector<FBIdeal> fb_f_all, fb_g_all, fb_f_sm, fb_f_lg, fb_g_sm, fb_g_lg;
    build_sieve_fb(sieve_Bf, sieve_Bg, fb_f_all, fb_g_all);
    for (auto &id : fb_f_all) (id.ell <= small_lim ? fb_f_sm : fb_f_lg).push_back(id);
    for (auto &id : fb_g_all) (id.ell <= small_lim ? fb_g_sm : fb_g_lg).push_back(id);

    auto t0 = std::chrono::steady_clock::now();
    auto sqs = comp_q
        ? generate_composite_sqs(sq_side, p1_min, p1_max, p2_min, p2_max, q_min, q_max, skew_w, max_sqs)
        : (sq_side == 0u ? generate_prime_f_sqs(q_min, q_max, skew_w) : generate_prime_sqs(q_min, q_max, skew_w));
    if (sqs.empty()) { printf("  Generated 0 special-q lattices! Exiting.\n"); return 0; }
    const char *side_str = (sq_side == 0u) ? "f-side" : ((sq_side == 1u) ? "g-side" : "f*g");
    printf("  Generated %zu %s %s special-q LLL lattices (tile=%d, q in [%u, %u]) in %.2fs\n",
           sqs.size(), comp_q ? "composite" : "prime", side_str, tile_id, sqs.front().q, sqs.back().q,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    std::unordered_set<RelKey, RelKeyHash> seen;
    seen.reserve(max_rels * 2);
    if (!seed_keys_path.empty()) {
        std::ifstream fseed(seed_keys_path, std::ios::binary);
        if (fseed.is_open()) {
            RelKey rk;
            while (fseed.read((char*)&rk, sizeof(RelKey))) seen.insert(rk);
            printf("  Seeded %zu pre-existing unique keys from %s (dedup-only)\n", seen.size(), seed_keys_path.c_str());
        }
    }
    {
        std::ifstream fin(out_path);
        if (fin.is_open()) {
            std::string line;
            size_t n_out = 0;
            while (std::getline(fin, line)) {
                i32 a0, a1, b0, b1;
                if (sscanf(line.c_str(), "%d %d %d %d", &a0, &a1, &b0, &b1) == 4) { seen.insert({a0,a1,b0,b1}); n_out++; }
            }
            if (n_out) printf("  Resumed %zu existing relations from %s (total seen=%zu)\n", n_out, out_path.c_str(), seen.size());
        }
    }
    std::ofstream fout(out_path, std::ios::app);
    std::mutex io_mtx;

    std::atomic<size_t> next_sq_off{0};
    std::atomic<u64> total_sqs_done{0}, total_surv{0}, total_new{0}, total_dupes{0};
    std::atomic<bool> stop_flag{false};
    auto t_run0 = std::chrono::steady_clock::now();
    auto t_last_log = t_run0;

    int cpus_per_gpu = std::max(1, total_cpus / std::max(1, n_gpus));
    const u32 max_surv = batch_size * 262144u;

    auto gpu_worker = [&](int gid) {
        CUDA_CHECK(cudaSetDevice(gid));
        int num_sms = 82;
        CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, gid));
        int grid_cof = num_sms * 4;
        constexpr int NS = 4;
        cudaStream_t streams[NS];
        for (int s = 0; s < NS; ++s) CUDA_CHECK(cudaStreamCreate(&streams[s]));

        FBIdeal *d_f_sm, *d_f_lg, *d_g_sm, *d_g_lg;
        auto modinv64 = [](u64 p) -> u64 {
            u64 inv = 1ULL;
            for (int k = 0; k < 6; ++k) inv *= 2ULL - p * inv;
            return inv;
        };
        std::vector<u32> h_td_p, h_med_p;
        std::vector<u64> h_td_pinv, h_td_maxq, h_med_pinv, h_med_maxq;
        for (u32 p : g_td_small) {
            if (p == 2u) continue;
            h_td_p.push_back(p);
            h_td_pinv.push_back(modinv64(p));
            h_td_maxq.push_back((~0ULL) / (u64)p);
        }
        for (u32 p : g_td_med) {
            if (p == 2u) continue;
            h_med_p.push_back(p);
            h_med_pinv.push_back(modinv64(p));
            h_med_maxq.push_back((~0ULL) / (u64)p);
        }
        u32 *d_td_p, *d_med_p;
        u64 *d_td_pinv, *d_td_maxq, *d_med_pinv, *d_med_maxq;
        CUDA_CHECK(cudaMalloc(&d_td_p, h_td_p.size() * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_td_pinv, h_td_pinv.size() * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_td_maxq, h_td_maxq.size() * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_med_p, h_med_p.size() * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_med_pinv, h_med_pinv.size() * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_med_maxq, h_med_maxq.size() * sizeof(u64)));
        CUDA_CHECK(cudaMemcpy(d_td_p, h_td_p.data(), h_td_p.size()*sizeof(u32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_td_pinv, h_td_pinv.data(), h_td_pinv.size()*sizeof(u64), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_td_maxq, h_td_maxq.data(), h_td_maxq.size()*sizeof(u64), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_med_p, h_med_p.data(), h_med_p.size()*sizeof(u32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_med_pinv, h_med_pinv.data(), h_med_pinv.size()*sizeof(u64), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_med_maxq, h_med_maxq.data(), h_med_maxq.size()*sizeof(u64), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&d_f_sm, fb_f_sm.size() * sizeof(FBIdeal)));
        CUDA_CHECK(cudaMalloc(&d_f_lg, fb_f_lg.size() * sizeof(FBIdeal)));
        CUDA_CHECK(cudaMalloc(&d_g_sm, fb_g_sm.size() * sizeof(FBIdeal)));
        CUDA_CHECK(cudaMalloc(&d_g_lg, fb_g_lg.size() * sizeof(FBIdeal)));
        CUDA_CHECK(cudaMemcpy(d_f_sm, fb_f_sm.data(), fb_f_sm.size()*sizeof(FBIdeal), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_f_lg, fb_f_lg.data(), fb_f_lg.size()*sizeof(FBIdeal), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g_sm, fb_g_sm.data(), fb_g_sm.size()*sizeof(FBIdeal), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g_lg, fb_g_lg.data(), fb_g_lg.size()*sizeof(FBIdeal), cudaMemcpyHostToDevice));

        SQBasis *d_sqs[NS], *h_sqs[NS];
        SmallPrimePrep *d_prep_f[NS], *d_prep_g[NS];
        u32 *d_sieve_f[NS], *d_sieve_g[NS], *d_cnt[NS], *d_cnt2[NS], *d_cnt3[NS], *h_cnt[NS];
        u32 *d_cnt_nf64[NS], *d_cnt_nf128[NS];
        Survivor *d_surv[NS], *d_surv2[NS], *d_surv3[NS], *h_surv[NS];
        NF64Task *d_nf64[NS];
        NF128Task *d_nf128[NS];
        for (int s = 0; s < NS; ++s) {
            CUDA_CHECK(cudaMalloc(&d_sqs[s], batch_size * sizeof(SQBasis)));
            CUDA_CHECK(cudaMallocHost(&h_sqs[s], batch_size * sizeof(SQBasis)));
            CUDA_CHECK(cudaMalloc(&d_prep_f[s], batch_size * fb_f_sm.size() * sizeof(SmallPrimePrep)));
            CUDA_CHECK(cudaMalloc(&d_prep_g[s], batch_size * fb_g_sm.size() * sizeof(SmallPrimePrep)));
            CUDA_CHECK(cudaMalloc(&d_sieve_f[s], (size_t)batch_size * BOX_SIZE));
            CUDA_CHECK(cudaMalloc(&d_sieve_g[s], (size_t)batch_size * BOX_SIZE));
            CUDA_CHECK(cudaMalloc(&d_surv[s], max_surv * sizeof(Survivor)));
            CUDA_CHECK(cudaMalloc(&d_surv2[s], max_surv * sizeof(Survivor)));
            CUDA_CHECK(cudaMalloc(&d_surv3[s], max_surv * sizeof(Survivor)));
            CUDA_CHECK(cudaMalloc(&d_nf64[s], max_surv * sizeof(NF64Task)));
            CUDA_CHECK(cudaMalloc(&d_nf128[s], max_surv * sizeof(NF128Task)));
            CUDA_CHECK(cudaMallocHost(&h_surv[s], max_surv * sizeof(Survivor)));
            CUDA_CHECK(cudaMalloc(&d_cnt[s], sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_cnt2[s], sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_cnt3[s], sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_cnt_nf64[s], sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_cnt_nf128[s], sizeof(u32)));
            CUDA_CHECK(cudaMallocHost(&h_cnt[s], sizeof(u32)));
        }

        bool prof_printed = false;
        auto launch = [&](int s, size_t off, u32 bsz) {
            memcpy(h_sqs[s], &sqs[off], bsz * sizeof(SQBasis));
            CUDA_CHECK(cudaMemcpyAsync(d_sqs[s], h_sqs[s], bsz*sizeof(SQBasis), cudaMemcpyHostToDevice, streams[s]));
            CUDA_CHECK(cudaMemsetAsync(d_cnt[s], 0, sizeof(u32), streams[s]));
            CUDA_CHECK(cudaMemsetAsync(d_cnt2[s], 0, sizeof(u32), streams[s]));
            CUDA_CHECK(cudaMemsetAsync(d_cnt3[s], 0, sizeof(u32), streams[s]));
            CUDA_CHECK(cudaMemsetAsync(d_cnt_nf64[s], 0, sizeof(u32), streams[s]));
            CUDA_CHECK(cudaMemsetAsync(d_cnt_nf128[s], 0, sizeof(u32), streams[s]));

            bool prof = (do_profile && !prof_printed && gid == 0 && s == 0);
            cudaEvent_t ev[8];
            if (prof) {
                prof_printed = true;
                for (int k = 0; k < 8; ++k) CUDA_CHECK(cudaEventCreate(&ev[k]));
                CUDA_CHECK(cudaEventRecord(ev[0], streams[s]));
            }

            SieveParams pf{bsz, (u32)fb_f_sm.size(), (u32)fb_f_lg.size(), thresh_f, thresh_g, max_surv, 0, sq_side, off0, off1, off2, off3};
            k_prep_small_primes<<<dim3((pf.n_small+255)/256, bsz), 256, 0, streams[s]>>>(d_f_sm, d_sqs[s], d_prep_f[s], pf);
            k_sieve_small_primes<<<dim3((N_LINES+255)/256, bsz), 256, 0, streams[s]>>>(d_prep_f[s], (uint4*)d_sieve_f[s], pf);
            k_sieve_large_primes<<<dim3((pf.n_large+255)/256, bsz), 256, 0, streams[s]>>>(d_f_lg, d_sqs[s], d_sieve_f[s], pf);
            if (prof) CUDA_CHECK(cudaEventRecord(ev[1], streams[s]));

            SieveParams pg{bsz, (u32)fb_g_sm.size(), (u32)fb_g_lg.size(), thresh_f, thresh_g, max_surv, 1, sq_side, off0, off1, off2, off3};
            k_prep_small_primes<<<dim3((pg.n_small+255)/256, bsz), 256, 0, streams[s]>>>(d_g_sm, d_sqs[s], d_prep_g[s], pg);
            k_sieve_small_primes<<<dim3((N_LINES+255)/256, bsz), 256, 0, streams[s]>>>(d_prep_g[s], (uint4*)d_sieve_g[s], pg);
            k_sieve_large_primes<<<dim3((pg.n_large+255)/256, bsz), 256, 0, streams[s]>>>(d_g_lg, d_sqs[s], d_sieve_g[s], pg);
            if (prof) CUDA_CHECK(cudaEventRecord(ev[2], streams[s]));

            k_extract_survivors<<<dim3((BOX_U32+255)/256, bsz), 256, 0, streams[s]>>>(d_sieve_f[s], d_sieve_g[s], d_sqs[s], d_surv[s], d_cnt[s], pg);
            if (prof) CUDA_CHECK(cudaEventRecord(ev[3], streams[s]));

            // Stage 1: Division-free N_f trial-div + primality + compaction into 64/128 queues
            k_filter_nf_td<<<grid_cof, 128, 0, streams[s]>>>(
                d_surv[s], d_cnt[s], d_sqs[s], d_td_p, d_td_pinv, d_td_maxq, (u32)h_td_p.size(),
                Bf, Lf, max_lpf, sq_side, off0, off1, off2, off3, max_surv,
                d_surv2[s], d_cnt2[s], d_nf64[s], d_cnt_nf64[s], d_nf128[s], d_cnt_nf128[s]);
            if (prof) CUDA_CHECK(cudaEventRecord(ev[4], streams[s]));

            // Stage 2a: Pure 64-bit Brent's Rho (zero 128-bit divergence!)
            k_factor_nf64<<<grid_cof, 128, 0, streams[s]>>>(
                d_nf64[s], d_cnt_nf64[s], Bf, Lf, max_lpf, max_surv, d_surv2[s], d_cnt2[s]);
            if (prof) CUDA_CHECK(cudaEventRecord(ev[5], streams[s]));

            // Stage 2b: Compact 128-bit Brent's Rho (only >64-bit composites!)
            k_factor_nf128<<<grid_cof, 64, 0, streams[s]>>>(
                d_nf128[s], d_cnt_nf128[s], Bf, Lf, max_lpf, max_surv, d_surv2[s], d_cnt2[s]);
            if (prof) CUDA_CHECK(cudaEventRecord(ev[6], streams[s]));

            // Stage 3: Division-free GPU N_g/q cofactorization
            k_filter_ng<<<grid_cof, 64, 0, streams[s]>>>(
                d_surv2[s], d_cnt2[s], d_sqs[s], d_td_p, d_td_pinv, d_td_maxq, (u32)h_td_p.size(),
                d_med_p, d_med_pinv, d_med_maxq, (u32)h_med_p.size(),
                Bg, Lg, max_lpg, sq_side, off0, off1, off2, off3, max_surv, d_surv3[s], d_cnt3[s]);
            if (prof) {
                CUDA_CHECK(cudaEventRecord(ev[7], streams[s]));
                CUDA_CHECK(cudaStreamSynchronize(streams[s]));
                u32 c1=0, c64=0, c128=0, c2=0, c3=0;
                cudaMemcpy(&c1, d_cnt[s], 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&c64, d_cnt_nf64[s], 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&c128, d_cnt_nf128[s], 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&c2, d_cnt2[s], 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&c3, d_cnt3[s], 4, cudaMemcpyDeviceToHost);
                float dt[7];
                for (int k = 0; k < 7; ++k) cudaEventElapsedTime(&dt[k], ev[k], ev[k+1]);
                printf("PROFILE(bsz=%u): c1=%u (nf64=%u, nf128=%u) -> c2=%u -> c3=%u | sf=%.2f sg=%.2f ext=%.2f td=%.2f r64=%.2f r128=%.2f ng=%.2f TOTAL=%.2fms\n",
                       bsz, c1, c64, c128, c2, c3, dt[0], dt[1], dt[2], dt[3], dt[4], dt[5], dt[6],
                       dt[0]+dt[1]+dt[2]+dt[3]+dt[4]+dt[5]+dt[6]);
                fflush(stdout);
                for (int k = 0; k < 8; ++k) cudaEventDestroy(ev[k]);
            }

            CUDA_CHECK(cudaMemcpyAsync(h_cnt[s], d_cnt3[s], sizeof(u32), cudaMemcpyDeviceToHost, streams[s]));
        };

        auto grab_batch = [&](size_t &off, u32 &bsz) -> bool {
            if (stop_flag.load(std::memory_order_relaxed)) return false;
            off = next_sq_off.fetch_add(batch_size, std::memory_order_relaxed);
            if (off >= sqs.size()) return false;
            bsz = (u32)std::min((size_t)batch_size, sqs.size() - off);
            return true;
        };

        size_t p_off[NS] = {}; u32 p_bsz[NS] = {}; bool p_act[NS] = {};
        for (int s = 0; s < NS; ++s) {
            if (grab_batch(p_off[s], p_bsz[s])) { launch(s, p_off[s], p_bsz[s]); p_act[s] = true; }
        }

        int cur = 0;
        while (p_act[cur]) {
            CUDA_CHECK(cudaStreamSynchronize(streams[cur]));
            u32 n_surv = std::min(*h_cnt[cur], max_surv);
            if (n_surv > 0) {
                CUDA_CHECK(cudaMemcpyAsync(h_surv[cur], d_surv3[cur], n_surv*sizeof(Survivor), cudaMemcpyDeviceToHost, streams[cur]));
                CUDA_CHECK(cudaStreamSynchronize(streams[cur]));
            }
            total_surv.fetch_add(n_surv, std::memory_order_relaxed);
            total_sqs_done.fetch_add(p_bsz[cur], std::memory_order_relaxed);

            // Only ~100% smooth relations cross PCIe -> 4 CPU threads format them in <0.1ms (no 28-thread spawn overhead!)
            int n_fmt = std::min(cpus_per_gpu, std::max(1, (int)((n_surv + 31) / 32)));
            std::atomic<u32> s_idx{0};
            std::vector<std::string> outs(n_fmt);
            std::vector<std::vector<RelKey>> keys(n_fmt);
            auto cof_fn = [&](int tid) {
                std::vector<u64> pf, pg; pf.reserve(32); pg.reserve(32);
                std::ostringstream oss;
                while (true) {
                    u32 st = s_idx.fetch_add(32, std::memory_order_relaxed);
                    if (st >= n_surv) break;
                    u32 en = std::min(st + 32, n_surv);
                    for (u32 i = st; i < en; ++i) {
                        Survivor sv = h_surv[cur][i];
                        const SQBasis &sq = h_sqs[cur][sv.sq_idx];
                        u32 idx = sv.cell_idx;
                        i64 u0 = (i64)(idx & 63u) + off0;
                        i64 u1 = (i64)((idx >> 6) & 63u) + off1;
                        i64 u2 = (i64)((idx >> 12) & 63u) + off2;
                        i64 u3 = (i64)((idx >> 18) & 31u) + off3;
                        i64 a0 = u0*sq.v[0][0] + u1*sq.v[1][0] + u2*sq.v[2][0] + u3*sq.v[3][0];
                        i64 a1 = u0*sq.v[0][1] + u1*sq.v[1][1] + u2*sq.v[2][1] + u3*sq.v[3][1];
                        i64 b0 = u0*sq.v[0][2] + u1*sq.v[1][2] + u2*sq.v[2][2] + u3*sq.v[3][2];
                        i64 b1 = u0*sq.v[0][3] + u1*sq.v[1][3] + u2*sq.v[2][3] + u3*sq.v[3][3];
                        if (!gcd_R_is_unit(a0, a1, b0, b1)) continue;
                        if (a0 < 0 || (a0 == 0 && a1 < 0)) { a0=-a0; a1=-a1; b0=-b0; b1=-b1; }
                        if (b0 < 0 || (b0 == 0 && b1 < 0)) { b0=-b0; b1=-b1; }
                        u256 nf = eval_norm_f(a0, a1, b0, b1);
                        if (sq_side == 0u || sq_side == 2u) {
                            if (u256_div_u64(nf, sq.q1) != 0) continue;
                            if (sq_side == 0u && sq.q2 > 1u && u256_div_u64(nf, sq.q2) != 0) continue;
                        }
                        if (!factor_candidate(nf, Bf, Lf, max_lpf, pf)) continue;
                        if (sq_side == 0u || sq_side == 2u) {
                            pf.push_back(sq.q1);
                            if (sq_side == 0u && sq.q2 > 1u) pf.push_back(sq.q2);
                        }
                        u256 ng = eval_norm_g(a0, a1, b0, b1);
                        if (sq_side == 1u) {
                            if (u256_div_u64(ng, sq.q1) != 0) continue;
                            if (sq.q2 > 1u && u256_div_u64(ng, sq.q2) != 0) continue;
                        } else if (sq_side == 2u) {
                            if (u256_div_u64(ng, sq.q2) != 0) continue;
                        }
                        if (!factor_candidate(ng, Bg, Lg, max_lpg, pg)) continue;
                        if (sq_side == 1u) {
                            pg.push_back(sq.q1);
                            if (sq.q2 > 1u) pg.push_back(sq.q2);
                        } else if (sq_side == 2u) {
                            pg.push_back(sq.q2);
                        }
                        keys[tid].push_back({(i32)a0,(i32)a1,(i32)b0,(i32)b1});
                        oss << a0 << ' ' << a1 << ' ' << b0 << ' ' << b1 << " |";
                        for (size_t k = 0; k < pf.size(); ++k) oss << (k ? "," : " ") << pf[k];
                        oss << " |";
                        for (size_t k = 0; k < pg.size(); ++k) oss << (k ? "," : " ") << pg[k];
                        oss << '\n';
                    }
                }
                outs[tid] = oss.str();
            };
            if (n_fmt == 1) {
                cof_fn(0);
            } else {
                std::vector<std::thread> cw;
                for (int t = 0; t < n_fmt; ++t) cw.emplace_back(cof_fn, t);
                for (auto &w : cw) w.join();
            }

            // Write deduplicated relations
            {
                std::lock_guard<std::mutex> lk(io_mtx);
                for (int t = 0; t < n_fmt; ++t) {
                    if (keys[t].empty()) continue;
                    std::istringstream iss(outs[t]); std::string ln;
                    for (const auto &rk : keys[t]) {
                        std::getline(iss, ln);
                        if (seen.insert(rk).second) { fout << ln << '\n'; total_new++; }
                        else total_dupes++;
                    }
                }
                if (seen.size() >= max_rels) stop_flag.store(true);
                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration<double>(now - t_last_log).count() >= 5.0) {
                    fout.flush();
                    double el = std::chrono::duration<double>(now - t_run0).count();
                    u64 sqd = total_sqs_done.load(), nw = total_new.load(), dp = total_dupes.load();
                    printf("[%6.1fs] q=%u | sq=%llu/%zu (%.0f/s, %.2f Gpts/s) | surv/sq=%.0f | rels=%zu (+%llu, %.1f/s, dup=%.1f%%)\n",
                           el, h_sqs[cur][p_bsz[cur]-1].q, (unsigned long long)sqd, sqs.size(), sqd/el,
                           (sqd*(double)BOX_SIZE)/(el*1e9), (double)total_surv.load()/std::max<u64>(1,sqd),
                           seen.size(), (unsigned long long)nw, nw/el, 100.0*dp/std::max<u64>(1,nw+dp));
                    fflush(stdout);
                    t_last_log = now;
                }
            }
            if (grab_batch(p_off[cur], p_bsz[cur])) { launch(cur, p_off[cur], p_bsz[cur]); p_act[cur] = true; }
            else p_act[cur] = false;
            cur = (cur + 1) % NS;
        }
        for (int s = 0; s < NS; ++s) {
            cudaFree(d_sqs[s]); cudaFreeHost(h_sqs[s]);
            cudaFree(d_prep_f[s]); cudaFree(d_prep_g[s]);
            cudaFree(d_sieve_f[s]); cudaFree(d_sieve_g[s]);
            cudaFree(d_surv[s]); cudaFree(d_surv2[s]); cudaFree(d_surv3[s]); cudaFreeHost(h_surv[s]);
            cudaFree(d_nf64[s]); cudaFree(d_nf128[s]);
            cudaFree(d_cnt[s]); cudaFree(d_cnt2[s]); cudaFree(d_cnt3[s]); cudaFreeHost(h_cnt[s]);
            cudaFree(d_cnt_nf64[s]); cudaFree(d_cnt_nf128[s]);
            cudaStreamDestroy(streams[s]);
        }
        cudaFree(d_td_p); cudaFree(d_td_pinv); cudaFree(d_td_maxq);
        cudaFree(d_med_p); cudaFree(d_med_pinv); cudaFree(d_med_maxq);
        cudaFree(d_f_sm); cudaFree(d_f_lg); cudaFree(d_g_sm); cudaFree(d_g_lg);
    };

    std::vector<std::thread> gthreads;
    for (int g = 0; g < n_gpus; ++g) gthreads.emplace_back(gpu_worker, g);
    for (auto &th : gthreads) th.join();
    fout.flush();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run0).count();
    printf("Done in %.1fs! Total unique relations in %s: %zu (%.2f Gpts/s)\n",
           el, out_path.c_str(), seen.size(), (total_sqs_done.load()*(double)BOX_SIZE)/(el*1e9));
    return 0;
}

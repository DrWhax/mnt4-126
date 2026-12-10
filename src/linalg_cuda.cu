// ============================================================================
// MNT4-126 SexTNFS CUDA GPU Wiedemann Linear Algebra over 126-bit F_r!
// Direct port of proven spmv.metal + linalg.mm -> solves 60k-100k sparse matrix
// in ~15-30 seconds on NVIDIA Blackwell GPU!
// Compile: nvcc -std=c++20 -O3 -arch=native linalg_cuda.cu -o linalg_cuda -lpthread
// ============================================================================
#include "common.h"
#include <cuda_runtime.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static constexpr u128 R_MOD = (((u128)0x33596ba8606bb015ULL) << 64) | 0x44a140ea0926d901ULL;

struct Mont126Params {
    uint4 r, r1, r2;
    u32 ninv32, n_rows, n_ideal, pad;
};

struct SparseEntry { u32 col; i32 val; };
struct IdealKey { u64 q; u32 a; u32 b; uint8_t side; uint8_t kind; };

static inline uint4 u128_to_uint4(u128 v) {
    return make_uint4((u32)v, (u32)(v >> 32), (u32)(v >> 64), (u32)(v >> 96));
}
static inline u128 uint4_to_u128(uint4 v) {
    return ((u128)v.w << 96) | ((u128)v.z << 64) | ((u128)v.y << 32) | (u128)v.x;
}

__device__ __forceinline__ bool d_gte128(uint4 a, uint4 b) {
    if (a.w != b.w) return a.w > b.w;
    if (a.z != b.z) return a.z > b.z;
    if (a.y != b.y) return a.y > b.y;
    return a.x >= b.x;
}
__device__ __forceinline__ uint4 d_add128(uint4 a, uint4 b) {
    uint4 res;
    unsigned long long c = (unsigned long long)a.x + b.x; res.x = (u32)c; c >>= 32;
    c += (unsigned long long)a.y + b.y; res.y = (u32)c; c >>= 32;
    c += (unsigned long long)a.z + b.z; res.z = (u32)c; c >>= 32;
    c += (unsigned long long)a.w + b.w; res.w = (u32)c;
    return res;
}
__device__ __forceinline__ uint4 d_sub128(uint4 a, uint4 b) {
    uint4 res;
    long long br = 0, d;
    d = (long long)a.x - (long long)b.x - br; res.x = (u32)d; br = (d < 0) ? 1 : 0;
    d = (long long)a.y - (long long)b.y - br; res.y = (u32)d; br = (d < 0) ? 1 : 0;
    d = (long long)a.z - (long long)b.z - br; res.z = (u32)d; br = (d < 0) ? 1 : 0;
    d = (long long)a.w - (long long)b.w - br; res.w = (u32)d;
    return res;
}
__device__ __forceinline__ uint4 d_add_mod(uint4 a, uint4 b, uint4 r) {
    uint4 s = d_add128(a, b);
    return d_gte128(s, r) ? d_sub128(s, r) : s;
}
__device__ __forceinline__ uint4 d_sub_mod(uint4 a, uint4 b, uint4 r) {
    return d_gte128(a, b) ? d_sub128(a, b) : d_sub128(d_add128(a, r), b);
}
__device__ __forceinline__ uint4 d_mont_mul(uint4 a, uint4 b, uint4 r, u32 ninv32) {
    u32 t[6] = {0,0,0,0,0,0};
    u32 av[4] = {a.x,a.y,a.z,a.w}, bv[4] = {b.x,b.y,b.z,b.w}, rv[4] = {r.x,r.y,r.z,r.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned long long c = 0, bi = bv[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            c += (unsigned long long)av[j] * bi + t[j];
            t[j] = (u32)c; c >>= 32;
        }
        c += t[4]; t[4] = (u32)c; t[5] = (u32)(c >> 32);
        u32 m = t[0] * ninv32;
        unsigned long long ml = m;
        c = (ml * rv[0] + t[0]) >> 32;
        #pragma unroll
        for (int j = 1; j < 4; ++j) {
            c += ml * rv[j] + t[j];
            t[j - 1] = (u32)c; c >>= 32;
        }
        c += t[4]; t[3] = (u32)c; t[4] = t[5] + (u32)(c >> 32);
    }
    uint4 res = make_uint4(t[0], t[1], t[2], t[3]);
    if (t[4] != 0u || d_gte128(res, r)) res = d_sub128(res, r);
    return res;
}

template <int W>
__global__ void k_spmv_mont_subwarp(
    const u32 *__restrict__ row_ptr,
    const uint2 *__restrict__ entries_u2,
    const uint4 *__restrict__ sch,
    const uint4 *__restrict__ diag,
    const uint4 *__restrict__ x,
    uint4 *__restrict__ y,
    Mont126Params P)
{
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 row = tid / (u32)W;
    u32 lane = tid & (u32)(W - 1);
    uint4 r = P.r;
    uint4 acc = make_uint4(0, 0, 0, 0);
    if (row < P.n_rows) {
        u32 start = row_ptr[row], end = row_ptr[row + 1];
        for (u32 i = start + lane; i < end; i += (u32)W) {
            uint2 eu = __ldg(&entries_u2[i]);
            u32 col = eu.x;
            int v = (int)eu.y;
            uint4 xv = __ldg(&x[col]);
            if (v == 1) acc = d_add_mod(acc, xv, r);
            else if (v == -1) acc = d_sub_mod(acc, xv, r);
            else if (v > 0) {
                u32 av = (u32)v; uint4 tmp = xv;
                while (av) { if (av & 1u) acc = d_add_mod(acc, tmp, r); av >>= 1; if (av) tmp = d_add_mod(tmp, tmp, r); }
            } else if (v < 0) {
                u32 av = (u32)(-v); uint4 tmp = xv;
                while (av) { if (av & 1u) acc = d_sub_mod(acc, tmp, r); av >>= 1; if (av) tmp = d_add_mod(tmp, tmp, r); }
            }
        }
    }
    #pragma unroll
    for (int delta = W >> 1; delta >= 1; delta >>= 1) {
        uint4 o;
        o.x = __shfl_down_sync(0xffffffffu, acc.x, delta, W);
        o.y = __shfl_down_sync(0xffffffffu, acc.y, delta, W);
        o.z = __shfl_down_sync(0xffffffffu, acc.z, delta, W);
        o.w = __shfl_down_sync(0xffffffffu, acc.w, delta, W);
        acc = d_add_mod(acc, o, r);
    }
    if (lane == 0u && row < P.n_rows) {
        u32 sb = row * 3u, ni = P.n_ideal;
        acc = d_add_mod(acc, d_mont_mul(sch[sb+0], x[ni+0], r, P.ninv32), r);
        acc = d_add_mod(acc, d_mont_mul(sch[sb+1], x[ni+1], r, P.ninv32), r);
        acc = d_add_mod(acc, d_mont_mul(sch[sb+2], x[ni+2], r, P.ninv32), r);
        y[row] = d_mont_mul(acc, diag[row], r, P.ninv32);
    }
}

__global__ void k_spmv_mont(
    const u32 *__restrict__ row_ptr,
    const SparseEntry *__restrict__ entries,
    const uint4 *__restrict__ sch,
    const uint4 *__restrict__ diag,
    const uint4 *__restrict__ x,
    uint4 *__restrict__ y,
    Mont126Params P)
{
    u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= P.n_rows) return;
    uint4 r = P.r;
    u32 start = row_ptr[row], end = row_ptr[row + 1];
    uint4 acc = make_uint4(0,0,0,0);
    for (u32 i = start; i < end; ++i) {
        SparseEntry e = entries[i];
        uint4 xv = x[e.col];
        int v = e.val;
        if (v == 1) acc = d_add_mod(acc, xv, r);
        else if (v == -1) acc = d_sub_mod(acc, xv, r);
        else if (v > 0) {
            u32 av = (u32)v; uint4 tmp = xv;
            while (av) { if (av & 1u) acc = d_add_mod(acc, tmp, r); av >>= 1; if (av) tmp = d_add_mod(tmp, tmp, r); }
        } else if (v < 0) {
            u32 av = (u32)(-v); uint4 tmp = xv;
            while (av) { if (av & 1u) acc = d_sub_mod(acc, tmp, r); av >>= 1; if (av) tmp = d_add_mod(tmp, tmp, r); }
        }
    }
    u32 sb = row * 3u, ni = P.n_ideal;
    acc = d_add_mod(acc, d_mont_mul(sch[sb+0], x[ni+0], r, P.ninv32), r);
    acc = d_add_mod(acc, d_mont_mul(sch[sb+1], x[ni+1], r, P.ninv32), r);
    acc = d_add_mod(acc, d_mont_mul(sch[sb+2], x[ni+2], r, P.ninv32), r);
    y[row] = d_mont_mul(acc, diag[row], r, P.ninv32);
}

__global__ void k_dot1(const uint4 *__restrict__ u, const uint4 *__restrict__ x, uint4 *__restrict__ parts, Mont126Params P) {
    __shared__ uint4 sdata[256];
    uint4 r = P.r, acc = make_uint4(0,0,0,0);
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = blockDim.x * gridDim.x;
    for (u32 i = gid; i < P.n_rows; i += stride)
        acc = d_add_mod(acc, d_mont_mul(u[i], x[i], r, P.ninv32), r);
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (u32 s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] = d_add_mod(sdata[threadIdx.x], sdata[threadIdx.x + s], r);
        __syncthreads();
    }
    if (threadIdx.x == 0) parts[blockIdx.x] = sdata[0];
}

__global__ void k_dot2(const uint4 *__restrict__ parts, uint4 *__restrict__ seq_out, Mont126Params P, u32 seq_idx, u32 n_parts) {
    if (threadIdx.x != 0) return;
    uint4 r = P.r, acc = make_uint4(0,0,0,0);
    for (u32 i = 0; i < n_parts; ++i) acc = d_add_mod(acc, parts[i], r);
    seq_out[seq_idx] = acc;
}

__global__ void k_axpy(uint4 *__restrict__ v, const uint4 *__restrict__ x, uint4 scalar, Mont126Params P) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P.n_rows) return;
    v[i] = d_add_mod(v[i], d_mont_mul(scalar, x[i], P.r, P.ninv32), P.r);
}

static inline u128 add_r(u128 a, u128 b) { u128 s = a + b; return (s >= R_MOD) ? (s - R_MOD) : s; }
static inline u128 sub_r(u128 a, u128 b) { return (a >= b) ? (a - b) : (a + R_MOD - b); }
static u128 inv_r(u128 a) {
    i128 t = 0, nt = 1, r = (i128)R_MOD, nr = (i128)(a % R_MOD);
    while (nr != 0) {
        i128 q = r / nr;
        i128 tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    return (u128)(t < 0 ? t + (i128)R_MOD : t);
}

static std::vector<u128> berlekamp_massey(const std::vector<u128> &s_std, const Mont128 &M) {
    size_t n_seq = s_std.size();
    std::vector<u128> s(n_seq);
    for (size_t i = 0; i < n_seq; ++i) s[i] = M.to_mont(s_std[i]);
    std::vector<u128> C(1, M.r1), B(1, M.r1);
    size_t L = 0, m = 1;
    u128 b = M.r1;
    int nt = std::max(1, (int)std::thread::hardware_concurrency());
    auto t0 = std::chrono::steady_clock::now();

    for (size_t n = 0; n < n_seq; ++n) {
        u128 d = s[n];
        if (L >= 4096) {
            std::vector<u128> parts(nt, 0);
            std::vector<std::thread> ths;
            size_t chunk = (L + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                size_t lo = 1 + t * chunk, hi = std::min(L + 1, lo + chunk);
                if (lo >= hi) continue;
                ths.emplace_back([&, t, lo, hi]() {
                    u128 acc = 0;
                    for (size_t i = lo; i < hi; ++i) acc = add_r(acc, M.mul(C[i], s[n - i]));
                    parts[t] = acc;
                });
            }
            for (auto &th : ths) th.join();
            for (u128 pv : parts) d = add_r(d, pv);
        } else {
            for (size_t i = 1; i <= L; ++i) d = add_r(d, M.mul(C[i], s[n - i]));
        }
        if (d == 0) { m++; }
        else {
            u128 inv_b_m = M.to_mont(inv_r(M.from_mont(b)));
            u128 coef = M.mul(d, inv_b_m);
            std::vector<u128> T;
            bool grow = (2 * L <= n);
            if (grow) T = C;
            if (C.size() < B.size() + m) C.resize(B.size() + m, 0);
            if (B.size() >= 4096) {
                std::vector<std::thread> ths;
                size_t chunk = (B.size() + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    size_t lo = t * chunk, hi = std::min(B.size(), lo + chunk);
                    if (lo >= hi) continue;
                    ths.emplace_back([&, lo, hi]() {
                        for (size_t i = lo; i < hi; ++i) C[i + m] = sub_r(C[i + m], M.mul(coef, B[i]));
                    });
                }
                for (auto &th : ths) th.join();
            } else {
                for (size_t i = 0; i < B.size(); ++i) C[i + m] = sub_r(C[i + m], M.mul(coef, B[i]));
            }
            if (grow) { L = n + 1 - L; B = std::move(T); b = d; m = 1; } else m++;
        }
        if ((n + 1) % 20000 == 0) {
            printf("  BM step %zu/%zu (L=%zu, %.1fs)\n", n + 1, n_seq, L,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            fflush(stdout);
        }
    }
    std::vector<u128> f(L + 1);
    for (size_t k = 0; k <= L; ++k) f[k] = M.from_mont(C[L - k]);
    return f;
}

static inline u128 mul_small_r(u32 k, u128 x) {
    if (k == 0 || x == 0) return 0;
    if (k == 1) return x;
    if (k == 2) return add_r(x, x);
    u128 res = 0, cur = x;
    while (k) {
        if (k & 1u) res = add_r(res, cur);
        k >>= 1;
        if (k) cur = add_r(cur, cur);
    }
    return res;
}

static bool verify_kernel_rows(u32 n_ideal,
                               const std::vector<std::vector<SparseEntry>> &rows,
                               const std::vector<std::array<u128, 3>> &sch,
                               const std::vector<u128> &v, const Mont128 &M) {
    std::vector<u128> vm(v.size());
    for (size_t i = 0; i < v.size(); ++i) vm[i] = M.to_mont(v[i]);
    size_t bad = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
        u128 acc = 0;
        for (const auto &e : rows[r]) {
            u128 xv = v[e.col];
            if (e.val >= 0) acc = add_r(acc, mul_small_r((u32)e.val, xv));
            else acc = sub_r(acc, mul_small_r((u32)(-e.val), xv));
        }
        for (int k = 0; k < 3; ++k)
            acc = add_r(acc, M.from_mont(M.mul(M.to_mont(sch[r][k]), vm[n_ideal + k])));
        if (acc != 0) bad++;
    }
    if (bad > 0) printf("  WARNING: %zu/%zu rows failed!\n", bad, rows.size());
    return bad == 0;
}

int main(int argc, char **argv) {
    std::string dir = "/workspace";
    bool from_seq = false;
    bool from_minpoly = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (arg == "--from-seq") from_seq = true;
        else if (arg == "--from-minpoly") from_minpoly = true;
    }

    Mont128 M(R_MOD);
    std::ifstream fin(dir + "/matrix.bin", std::ios::binary);
    if (!fin.is_open()) { printf("Cannot open %s/matrix.bin\n", dir.c_str()); return 1; }
    u32 M_rows = 0, n_core_ideal = 0;
    fin.read((char *)&M_rows, 4); fin.read((char *)&n_core_ideal, 4);
    u32 N = n_core_ideal + 3;
    std::vector<u32> core_col_to_orig(n_core_ideal);
    fin.read((char *)core_col_to_orig.data(), n_core_ideal * 4);
    std::vector<std::vector<SparseEntry>> orig_rows(M_rows);
    std::vector<std::array<u128, 3>> orig_sch(M_rows);
    for (u32 r = 0; r < M_rows; ++r) {
        u32 len = 0; fin.read((char *)&len, 4);
        orig_rows[r].resize(len);
        fin.read((char *)orig_rows[r].data(), len * sizeof(SparseEntry));
        fin.read((char *)orig_sch[r].data(), 3 * sizeof(u128));
    }
    printf("Loaded core matrix: %u rows x %u cols\n", M_rows, N);

    std::vector<std::vector<SparseEntry>> sq_rows(orig_rows.begin(), orig_rows.begin() + N);
    std::vector<std::array<u128, 3>> sq_sch(orig_sch.begin(), orig_sch.begin() + N);
    std::mt19937_64 rng(0x123456789ABCDEF0ULL);
    for (u32 extra = N; extra < M_rows; ++extra) {
        for (int rep = 0; rep < 2; ++rep) {
            u32 dst = (u32)(rng() % N);
            i32 mult = (rng() & 1) ? 1 : -1;
            for (auto &e : orig_rows[extra]) sq_rows[dst].push_back({e.col, mult * e.val});
            for (int k = 0; k < 3; ++k)
                sq_sch[dst][k] = (mult == 1) ? add_r(sq_sch[dst][k], orig_sch[extra][k])
                                             : sub_r(sq_sch[dst][k], orig_sch[extra][k]);
        }
    }
    std::vector<u32> row_ptr(N + 1, 0);
    std::vector<SparseEntry> entries;
    for (u32 r = 0; r < N; ++r) {
        row_ptr[r] = (u32)entries.size();
        std::sort(sq_rows[r].begin(), sq_rows[r].end(),
                  [](const SparseEntry &a, const SparseEntry &b) { return a.col < b.col; });
        for (auto &e : sq_rows[r]) {
            if (entries.size() > row_ptr[r] && entries.back().col == e.col) {
                entries.back().val += e.val;
                if (entries.back().val == 0) entries.pop_back();
            } else if (e.val != 0) entries.push_back(e);
        }
    }
    row_ptr[N] = (u32)entries.size();

    auto rand_r = [&]() -> u128 {
        while (true) {
            u128 v = (((u128)rng() << 64) | rng()) & (((u128)1 << 126) - 1);
            if (v > 0 && v < R_MOD) return v;
        }
    };
    std::vector<uint4> diag_m(N), x0_m(N), u_m(N), sch_m(3 * N);
    for (u32 i = 0; i < N; ++i) {
        diag_m[i] = u128_to_uint4(M.to_mont(rand_r()));
        x0_m[i]   = u128_to_uint4(M.to_mont(rand_r()));
        u_m[i]    = u128_to_uint4(M.to_mont(rand_r()));
        for (int k = 0; k < 3; ++k) sch_m[3*i + k] = u128_to_uint4(M.to_mont(sq_sch[i][k]));
    }

    u32 r0 = (u32)R_MOD, inv32 = r0;
    for (int i = 0; i < 4; ++i) inv32 *= 2u - r0 * inv32;
    Mont126Params P{u128_to_uint4(R_MOD), u128_to_uint4(M.r1), u128_to_uint4(M.r2), 0u - inv32, N, n_core_ideal, 0};

    u32 n_seq = 2 * N + 4, n_dot_tg = std::min(256u, (N + 255u) / 256u);
    u32 *d_rptr; SparseEntry *d_ent; uint4 *d_sch, *d_diag, *d_u, *d_x0, *d_x1, *d_part, *d_seq, *d_v;
    CUDA_CHECK(cudaMalloc(&d_rptr, row_ptr.size()*4));
    CUDA_CHECK(cudaMalloc(&d_ent,  entries.size()*sizeof(SparseEntry)));
    CUDA_CHECK(cudaMalloc(&d_sch,  sch_m.size()*sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_diag, N*sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_u,    N*sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_x0,   N*sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_x1,   N*sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_part, n_dot_tg*sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_seq,  n_seq*sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_v,    N*sizeof(uint4)));

    CUDA_CHECK(cudaMemcpy(d_rptr, row_ptr.data(), row_ptr.size()*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ent,  entries.data(), entries.size()*sizeof(SparseEntry), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sch,  sch_m.data(),   sch_m.size()*sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_diag, diag_m.data(),  N*sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u,    u_m.data(),     N*sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x0,   x0_m.data(),    N*sizeof(uint4), cudaMemcpyHostToDevice));

    u32 spmv_grid = (N + 255u) / 256u;
    u32 spmv_grid8  = (N * 8u  + 255u) / 256u;
    u32 spmv_grid16 = (N * 16u + 255u) / 256u;
    u32 spmv_grid32 = (N * 32u + 255u) / 256u;

    // Auto-benchmark and bit-exact verify SpMV subwarp widths (1, 8, 16, 32)!
    int best_w = 1;
    {
        std::vector<uint4> ref_y(N), test_y(N);
        k_spmv_mont<<<spmv_grid, 256>>>(d_rptr, d_ent, d_sch, d_diag, d_x0, d_x1, P);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(ref_y.data(), d_x1, N * sizeof(uint4), cudaMemcpyDeviceToHost));

        auto bench_w = [&](int W) -> double {
            CUDA_CHECK(cudaMemset(d_v, 0, N * sizeof(uint4)));
            auto launch = [&](uint4 *in, uint4 *out) {
                if (W == 1) k_spmv_mont<<<spmv_grid, 256>>>(d_rptr, d_ent, d_sch, d_diag, in, out, P);
                else if (W == 8) k_spmv_mont_subwarp<8><<<spmv_grid8, 256>>>(d_rptr, (const uint2*)d_ent, d_sch, d_diag, in, out, P);
                else if (W == 16) k_spmv_mont_subwarp<16><<<spmv_grid16, 256>>>(d_rptr, (const uint2*)d_ent, d_sch, d_diag, in, out, P);
                else if (W == 32) k_spmv_mont_subwarp<32><<<spmv_grid32, 256>>>(d_rptr, (const uint2*)d_ent, d_sch, d_diag, in, out, P);
            };
            launch(d_x0, d_v);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(test_y.data(), d_v, N * sizeof(uint4), cudaMemcpyDeviceToHost));
            for (u32 i = 0; i < N; ++i) {
                if (test_y[i].x != ref_y[i].x || test_y[i].y != ref_y[i].y ||
                    test_y[i].z != ref_y[i].z || test_y[i].w != ref_y[i].w) {
                    printf("  ERROR: SpMV W=%d mismatch at row %u!\n", W, i);
                    return 0.0;
                }
            }
            auto tb0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 200; ++it) launch(d_x0, d_v);
            CUDA_CHECK(cudaDeviceSynchronize());
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
            double rate = 200.0 / dt;
            printf("  [SpMV Bench] W=%2d: %.0f SpMV/s (bit-exact PASS)\n", W, rate);
            fflush(stdout);
            return rate;
        };
        double best_rate = 0.0;
        for (int W : {1, 8, 16, 32}) {
            double r = bench_w(W);
            if (r > best_rate) { best_rate = r; best_w = W; }
        }
        printf("  [SpMV Bench] Selected W=%d (%.0f SpMV/s)!\n", best_w, best_rate);
        fflush(stdout);
    }

    auto launch_spmv = [&](uint4 *cur, uint4 *nxt) {
        if (best_w == 8) k_spmv_mont_subwarp<8><<<spmv_grid8, 256>>>(d_rptr, (const uint2*)d_ent, d_sch, d_diag, cur, nxt, P);
        else if (best_w == 16) k_spmv_mont_subwarp<16><<<spmv_grid16, 256>>>(d_rptr, (const uint2*)d_ent, d_sch, d_diag, cur, nxt, P);
        else if (best_w == 32) k_spmv_mont_subwarp<32><<<spmv_grid32, 256>>>(d_rptr, (const uint2*)d_ent, d_sch, d_diag, cur, nxt, P);
        else k_spmv_mont<<<spmv_grid, 256>>>(d_rptr, d_ent, d_sch, d_diag, cur, nxt, P);
    };

    std::string seq_path = dir + "/seq.bin";
    std::string minpoly_path = dir + "/minpoly.bin";

    if (!from_seq && !from_minpoly) {
        printf("[CUDA Wiedemann 1/3] Generating %u Krylov terms (N=%u, nnz=%zu, W=%d)...\n", n_seq, N, entries.size(), best_w);
        fflush(stdout);
        auto t0 = std::chrono::steady_clock::now();
        for (u32 k = 0; k < n_seq; ++k) {
            uint4 *cur = (k & 1) ? d_x1 : d_x0, *nxt = (k & 1) ? d_x0 : d_x1;
            k_dot1<<<n_dot_tg, 256>>>(d_u, cur, d_part, P);
            k_dot2<<<1, 1>>>(d_part, d_seq, P, k, n_dot_tg);
            if (k + 1 < n_seq) launch_spmv(cur, nxt);
            if ((k + 1) % 20000 == 0 || k + 1 == n_seq) {
                CUDA_CHECK(cudaDeviceSynchronize());
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("  Krylov %u/%u (%.1fs, %.0f SpMV/s)\n", k + 1, n_seq, dt, (k + 1) / dt);
                fflush(stdout);
            }
        }

        std::vector<uint4> h_seq(n_seq);
        CUDA_CHECK(cudaMemcpy(h_seq.data(), d_seq, n_seq*sizeof(uint4), cudaMemcpyDeviceToHost));
        std::vector<u128> s_std(n_seq);
        for (u32 k = 0; k < n_seq; ++k) s_std[k] = M.from_mont(uint4_to_u128(h_seq[k]));

        std::ofstream fseq(seq_path, std::ios::binary);
        u64 n_seq64 = n_seq;
        fseq.write((const char *)&n_seq64, 8);
        fseq.write((const char *)s_std.data(), n_seq * sizeof(u128));
        fseq.close();
        printf("  Saved Krylov sequence (%u terms) to %s!\n", n_seq, seq_path.c_str());
        fflush(stdout);
    }

    if (!from_minpoly) {
        printf("[CUDA Wiedemann 2/3] Fast FLINT Half-GCD Berlekamp-Massey...\n"); fflush(stdout);
        std::string cmd = "python3 " + dir + "/flint_bm.py " + seq_path + " " + minpoly_path;
        int rc = system(cmd.c_str());
        if (rc != 0) {
            printf("ERROR: flint_bm.py failed with rc=%d!\n", rc);
            return 1;
        }
    }

    std::vector<u128> minpoly;
    {
        std::ifstream fmp(minpoly_path, std::ios::binary);
        if (!fmp.is_open()) { printf("Cannot open %s\n", minpoly_path.c_str()); return 1; }
        u64 n_c = 0;
        fmp.read((char *)&n_c, 8);
        minpoly.resize((size_t)n_c);
        fmp.read((char *)minpoly.data(), n_c * sizeof(u128));
    }
    size_t deg = minpoly.size() - 1;
    printf("  Minpoly degree = %zu (N=%u), f(0) = %llu\n", deg, N, (unsigned long long)minpoly[0]);
    fflush(stdout);
    if (minpoly[0] != 0) {
        printf("ERROR: Matrix is non-singular (f(0) != 0)!\n");
        return 1;
    }
    size_t p0 = 1; while (p0 <= deg && minpoly[p0] == 0) p0++;
    printf("  Zero-root multiplicity p0 = %zu\n", p0);
    fflush(stdout);

    printf("[CUDA Wiedemann 3/3] Evaluating kernel vector (%zu steps, W=%d)...\n", deg - p0 + 1, best_w); fflush(stdout);
    auto t3 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(d_x0, x0_m.data(), N*sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_v, 0, N*sizeof(uint4)));
    u32 n_steps = (u32)(deg - p0 + 1);
    for (u32 j = 0; j < n_steps; ++j) {
        uint4 *cur = (j & 1) ? d_x1 : d_x0, *nxt = (j & 1) ? d_x0 : d_x1;
        k_axpy<<<spmv_grid, 256>>>(d_v, cur, u128_to_uint4(M.to_mont(minpoly[p0 + j])), P);
        if (j + 1 < n_steps) launch_spmv(cur, nxt);
        if ((j + 1) % 20000 == 0 || j + 1 == n_steps) {
            CUDA_CHECK(cudaDeviceSynchronize());
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count();
            printf("  Eval %u/%u (%.1fs, %.0f SpMV/s)\n", j + 1, n_steps, dt, (j + 1) / dt);
            fflush(stdout);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // If p0 > 1, apply A repeatedly until A*v == 0 while v != 0
    for (size_t step = 1; step < p0; ++step) {
        launch_spmv(d_v, d_x0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint4> tmp(N);
        CUDA_CHECK(cudaMemcpy(tmp.data(), d_x0, N * sizeof(uint4), cudaMemcpyDeviceToHost));
        bool nz = false;
        for (u32 i = 0; i < N; ++i) if (tmp[i].x | tmp[i].y | tmp[i].z | tmp[i].w) { nz = true; break; }
        if (!nz) break;
        CUDA_CHECK(cudaMemcpy(d_v, d_x0, N * sizeof(uint4), cudaMemcpyDeviceToDevice));
        printf("  Applied extra A-step %zu/%zu for p0=%zu\n", step, p0 - 1, p0);
    }

    std::vector<uint4> h_v(N);
    CUDA_CHECK(cudaMemcpy(h_v.data(), d_v, N*sizeof(uint4), cudaMemcpyDeviceToHost));
    std::vector<u128> v_core(N);
    for (u32 i = 0; i < N; ++i) v_core[i] = M.from_mont(uint4_to_u128(h_v[i]));

    bool ok_all = verify_kernel_rows(n_core_ideal, orig_rows, orig_sch, v_core, M);
    printf("Core matrix verification on ALL %u rows: %s!\n", M_rows, ok_all ? "PASS" : "FAIL");
    if (!ok_all) return 1;

    // Back-substitution through merge_log.bin!
    std::ifstream fideals(dir + "/ideals.bin", std::ios::binary);
    u32 n_all = 0; fideals.read((char *)&n_all, 4);
    std::vector<IdealKey> all_ideals(n_all);
    fideals.read((char *)all_ideals.data(), n_all * sizeof(IdealKey));

    std::vector<u128> vlogs(n_all, 0);
    std::vector<uint8_t> has_v(n_all, 0);
    for (u32 i = 0; i < n_core_ideal; ++i) { vlogs[core_col_to_orig[i]] = v_core[i]; has_v[core_col_to_orig[i]] = 1; }
    std::array<u128, 3> lam = {v_core[n_core_ideal], v_core[n_core_ideal+1], v_core[n_core_ideal+2]};

    struct MergeRec { u32 piv_col; i32 piv_val; std::vector<SparseEntry> entries; std::array<u128, 3> sch; };
    std::ifstream fml(dir + "/merge_log.bin", std::ios::binary);
    u32 n_rec = 0; fml.read((char *)&n_rec, 4);
    std::vector<MergeRec> mlog(n_rec);
    for (u32 i = 0; i < n_rec; ++i) {
        fml.read((char *)&mlog[i].piv_col, 4); fml.read((char *)&mlog[i].piv_val, 4);
        u32 len = 0; fml.read((char *)&len, 4);
        mlog[i].entries.resize(len);
        fml.read((char *)mlog[i].entries.data(), len * sizeof(SparseEntry));
        fml.read((char *)mlog[i].sch.data(), 3 * sizeof(u128));
    }
    for (int i = (int)n_rec - 1; i >= 0; --i) {
        const auto &mr = mlog[i];
        u128 rhs = 0;
        for (const auto &e : mr.entries) {
            u128 xv = vlogs[e.col];
            rhs = (e.val >= 0) ? add_r(rhs, mul_small_r((u32)e.val, xv)) : sub_r(rhs, mul_small_r((u32)(-e.val), xv));
        }
        for (int k = 0; k < 3; ++k)
            rhs = add_r(rhs, M.from_mont(M.mul(M.to_mont(mr.sch[k]), M.to_mont(lam[k]))));
        vlogs[mr.piv_col] = (mr.piv_val == 1) ? (rhs ? (R_MOD - rhs) : 0) : rhs;
        has_v[mr.piv_col] = 1;
    }

    u32 n_known = 0; for (u32 i = 0; i < n_all; ++i) if (has_v[i]) n_known++;
    printf("Back-substitution DONE! Recovered %u exact virtual logs!\n", n_known);

    std::ifstream fver(dir + "/verify_rels.bin", std::ios::binary);
    if (fver.is_open()) {
        u32 nv = 0; fver.read((char *)&nv, 4);
        u32 ok_v = 0, tot_v = 0;
        for (u32 i = 0; i < nv; ++i) {
            u32 len = 0; fver.read((char *)&len, 4);
            std::vector<SparseEntry> ents(len); fver.read((char *)ents.data(), len*sizeof(SparseEntry));
            std::array<u128, 3> sc; fver.read((char *)sc.data(), 3*sizeof(u128));
            bool all_k = true; for (auto &e : ents) if (!has_v[e.col]) { all_k = false; break; }
            if (!all_k) continue;
            tot_v++;
            u128 acc = 0;
            for (auto &e : ents) {
                u128 xv = vlogs[e.col];
                acc = (e.val >= 0) ? add_r(acc, mul_small_r((u32)e.val, xv)) : sub_r(acc, mul_small_r((u32)(-e.val), xv));
            }
            for (int k = 0; k < 3; ++k)
                acc = add_r(acc, M.from_mont(M.mul(M.to_mont(sc[k]), M.to_mont(lam[k]))));
            if (acc == 0) ok_v++;
        }
        printf("HELD-OUT VERIFICATION: %u / %u PASSED!\n", ok_v, tot_v);
        if (tot_v > 0 && ok_v != tot_v) return 1;
    }

    std::ofstream fout(dir + "/vlogs.bin", std::ios::binary);
    fout.write((char *)lam.data(), 3 * sizeof(u128));
    fout.write((char *)&n_known, 4);
    for (u32 i = 0; i < n_all; ++i) {
        if (has_v[i]) {
            fout.write((char *)&all_ideals[i], sizeof(IdealKey));
            fout.write((char *)&vlogs[i], sizeof(u128));
        }
    }
    printf("Saved %u exact virtual logs to %s/vlogs.bin!\n", n_known, dir.c_str());
    return 0;
}

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "common.h"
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

static constexpr u128 R_MOD = (((u128)0x33596ba8606bb015ULL) << 64) | 0x44a140ea0926d901ULL;

struct uint4_host {
    u32 x, y, z, w;
    static uint4_host from_u128(u128 v) {
        return {(u32)v, (u32)(v >> 32), (u32)(v >> 64), (u32)(v >> 96)};
    }
    u128 to_u128() const {
        return ((u128)w << 96) | ((u128)z << 64) | ((u128)y << 32) | (u128)x;
    }
};

struct Mont126Params {
    uint4_host r;
    uint4_host r1;
    uint4_host r2;
    u32 ninv32;
    u32 n_rows;
    u32 n_ideal;
    u32 pad;
};

struct SparseEntry {
    u32 col;
    i32 val;
};

struct IdealKey {
    u64 q;
    u32 a;
    u32 b;
    uint8_t side;
    uint8_t kind;
};

// CPU modular arithmetic mod 126-bit R_MOD using Mont128!
static inline u128 add_r(u128 a, u128 b) {
    u128 s = a + b;
    return (s >= R_MOD) ? (s - R_MOD) : s;
}
static inline u128 sub_r(u128 a, u128 b) {
    return (a >= b) ? (a - b) : (a + R_MOD - b);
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
static void print_hex128(u128 v) {
    printf("0x%016llx%016llx", (unsigned long long)(v >> 64), (unsigned long long)v);
}
static u128 inv_r(u128 a) {
    i128 t = 0, nt = 1, r = (i128)R_MOD, nr = (i128)(a % R_MOD);
    while (nr != 0) {
        i128 q = r / nr;
        i128 tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    return (u128)(t < 0 ? t + (i128)R_MOD : t);
}

// ============================================================================
// Parallel Berlekamp-Massey over F_r (126-bit prime, Montgomery form!)
// Input: s[0..2N-1] in standard form mod R_MOD.
// Output: connection polynomial C[0..L] (C[0] = 1) such that
//   sum_{j=0}^{L} C[j] * s[n - j] == 0 (mod R_MOD) for all n >= L!
// Note: Minimal polynomial of W is f(X) = sum_{k=0}^{L} C[L - k] * X^k = sum f_k X^k!
// ============================================================================
static std::vector<u128> berlekamp_massey(const std::vector<u128> &s_std, const Mont128 &M) {
    size_t n_seq = s_std.size();
    std::vector<u128> s(n_seq);
    for (size_t i = 0; i < n_seq; ++i) s[i] = M.to_mont(s_std[i]);

    std::vector<u128> C(1, M.r1); // C(x) = 1
    std::vector<u128> B(1, M.r1); // B(x) = 1
    size_t L = 0;
    size_t m = 1;
    u128 b = M.r1; // last nonzero discrepancy (in Mont form)

    int nt = std::max(1, (int)std::thread::hardware_concurrency());
    auto t0 = std::chrono::steady_clock::now();

    for (size_t n = 0; n < n_seq; ++n) {
        // Compute discrepancy d = s[n] + sum_{i=1}^{L} C[i] * s[n - i]
        u128 d = s[n];
        if (L >= 4096) {
            // Parallel dot product across CPU cores!
            std::vector<u128> parts(nt, 0);
            std::vector<std::thread> ths;
            size_t chunk = (L + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                size_t lo = 1 + t * chunk;
                size_t hi = std::min(L + 1, lo + chunk);
                if (lo >= hi) continue;
                ths.emplace_back([&, t, lo, hi]() {
                    u128 acc = 0;
                    for (size_t i = lo; i < hi; ++i) {
                        acc = add_r(acc, M.mul(C[i], s[n - i]));
                    }
                    parts[t] = acc;
                });
            }
            for (auto &th : ths) th.join();
            for (u128 pv : parts) d = add_r(d, pv);
        } else {
            for (size_t i = 1; i <= L; ++i) {
                d = add_r(d, M.mul(C[i], s[n - i]));
            }
        }

        if (d == 0) {
            m++;
        } else {
            // coef = d * b^{-1} mod r (in Mont form: to_mont(from_mont(d) * inv(from_mont(b))))
            u128 b_std = M.from_mont(b);
            u128 d_std = M.from_mont(d);
            u128 coef = M.to_mont(M.mul(M.to_mont(d_std), M.to_mont(inv_r(b_std))));
            // Wait: simpler & exact:
            u128 inv_b_m = M.to_mont(inv_r(b_std));
            coef = M.mul(d, inv_b_m);

            std::vector<u128> T;
            bool grow = (2 * L <= n);
            if (grow) T = C;

            size_t need = B.size() + m;
            if (C.size() < need) C.resize(need, 0);

            if (B.size() >= 4096) {
                std::vector<std::thread> ths;
                size_t chunk = (B.size() + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    size_t lo = t * chunk;
                    size_t hi = std::min(B.size(), lo + chunk);
                    if (lo >= hi) continue;
                    ths.emplace_back([&, lo, hi]() {
                        for (size_t i = lo; i < hi; ++i) {
                            C[i + m] = sub_r(C[i + m], M.mul(coef, B[i]));
                        }
                    });
                }
                for (auto &th : ths) th.join();
            } else {
                for (size_t i = 0; i < B.size(); ++i) {
                    C[i + m] = sub_r(C[i + m], M.mul(coef, B[i]));
                }
            }

            if (grow) {
                L = n + 1 - L;
                B = std::move(T);
                b = d;
                m = 1;
            } else {
                m++;
            }
        }
        if ((n + 1) % 20000 == 0) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("  BM step %zu/%zu (L=%zu, %.1fs)\n", n + 1, n_seq, L, dt);
            fflush(stdout);
        }
    }

    // Reverse C[0..L] -> minpoly f(X) = sum_{k=0}^{L} f[k] X^k (in standard form!)
    std::vector<u128> f(L + 1);
    for (size_t k = 0; k <= L; ++k) {
        f[k] = M.from_mont(C[L - k]);
    }
    return f;
}

// Compute Metal Mont126Params matching our CPU Mont128!
static Mont126Params make_metal_params(const Mont128 &M, u32 N, u32 n_ideal) {
    u32 r0 = (u32)R_MOD;
    u32 inv = r0;
    for (int i = 0; i < 4; ++i) inv *= 2u - r0 * inv;
    u32 ninv32 = 0u - inv;
    Mont126Params P{};
    P.r = uint4_host::from_u128(R_MOD);
    P.r1 = uint4_host::from_u128(M.r1);
    P.r2 = uint4_host::from_u128(M.r2);
    P.ninv32 = ninv32;
    P.n_rows = N;
    P.n_ideal = n_ideal;
    return P;
}

// Run Metal GPU Wiedemann to find right-kernel vector v of square N x N matrix W = D * B!
static std::vector<u128> metal_wiedemann(
    id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> queue,
    u32 N, u32 n_ideal,
    const std::vector<u32> &row_ptr,
    const std::vector<SparseEntry> &entries,
    const std::vector<std::array<u128, 3>> &sch_std,
    const Mont128 &M,
    const std::string &flint_script,
    const std::string &python_bin,
    const std::string &seq_path,
    const std::string &minpoly_path,
    bool from_seq,
    bool from_minpoly)
{
    auto make_pso = [&](const char *name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        NSError *pe = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
        if (!pso) { printf("PSO error %s: %s\n", name, [[pe localizedDescription] UTF8String]); exit(1); }
        return pso;
    };

    id<MTLComputePipelineState> pso_spmv_ref = make_pso("spmv_mont");
    id<MTLComputePipelineState> pso_dot1     = make_pso("dot_reduce_stage1");
    id<MTLComputePipelineState> pso_dot2     = make_pso("dot_reduce_stage2");
    id<MTLComputePipelineState> pso_axpy     = make_pso("axpy_mont");

    auto make_buf = [&](const void *data, size_t bytes) -> id<MTLBuffer> {
        if (bytes == 0) bytes = 16;
        if (data) return [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    };

    // Random diagonal D, starting vector x0, left vector u (all nonzero in F_r, converted to Mont form!)
    std::mt19937_64 rng(0xC0FFEE20261208ULL);
    auto rand_r = [&]() -> u128 {
        while (true) {
            u128 v = (((u128)rng() << 64) | rng()) & (((u128)1 << 126) - 1);
            if (v > 0 && v < R_MOD) return v;
        }
    };

    std::vector<uint4_host> diag_m(N), x0_m(N), u_m(N), sch_m(3 * N);
    for (u32 i = 0; i < N; ++i) {
        diag_m[i] = uint4_host::from_u128(M.to_mont(rand_r()));
        x0_m[i]   = uint4_host::from_u128(M.to_mont(rand_r()));
        u_m[i]    = uint4_host::from_u128(M.to_mont(rand_r()));
        for (int k = 0; k < 3; ++k) sch_m[3 * i + k] = uint4_host::from_u128(M.to_mont(sch_std[i][k]));
    }

    // Check if 4-byte packed entries (20-bit col + 12-bit signed val) are exact!
    i32 max_abs_val = 0;
    for (const auto &e : entries) {
        i32 av = e.val < 0 ? -e.val : e.val;
        if (av > max_abs_val) max_abs_val = av;
    }
    bool can_pack = (n_ideal < (1u << 20)) && (max_abs_val <= 2047);
    std::vector<u32> packed_entries;
    if (can_pack) {
        packed_entries.resize(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            packed_entries[i] = (entries[i].col & 0xFFFFFu) | ((u32)(entries[i].val) << 20);
        }
    }
    printf("  Matrix stats: N=%u, nnz=%zu (avg %.1f/row), max|val|=%d, packed4B=%s\n",
           N, entries.size(), (double)entries.size() / N, max_abs_val, can_pack ? "YES" : "NO");
    fflush(stdout);

    u32 n_seq = 2 * N + 4;
    u32 n_dot_tg = std::min(256u, (N + 255u) / 256u);
    Mont126Params P = make_metal_params(M, N, n_ideal);

    id<MTLBuffer> b_rptr  = make_buf(row_ptr.data(), row_ptr.size() * sizeof(u32));
    id<MTLBuffer> b_ent   = make_buf(entries.data(), entries.size() * sizeof(SparseEntry));
    id<MTLBuffer> b_pent  = can_pack ? make_buf(packed_entries.data(), packed_entries.size() * sizeof(u32)) : nil;
    id<MTLBuffer> b_sch   = make_buf(sch_m.data(), sch_m.size() * sizeof(uint4_host));
    id<MTLBuffer> b_diag  = make_buf(diag_m.data(), diag_m.size() * sizeof(uint4_host));
    id<MTLBuffer> b_u     = make_buf(u_m.data(), u_m.size() * sizeof(uint4_host));
    id<MTLBuffer> b_x0    = make_buf(x0_m.data(), N * sizeof(uint4_host));
    id<MTLBuffer> b_x1    = make_buf(nullptr, N * sizeof(uint4_host));
    id<MTLBuffer> b_part  = make_buf(nullptr, n_dot_tg * sizeof(uint4_host));
    id<MTLBuffer> b_seq   = make_buf(nullptr, n_seq * sizeof(uint4_host));
    id<MTLBuffer> b_v     = make_buf(nullptr, N * sizeof(uint4_host));

    // ---- Auto-benchmark and bit-exact verify SpMV kernels on Metal GPU! ----
    struct SpmvVariant {
        const char *name;
        u32 W;
        bool packed;
        id<MTLComputePipelineState> pso;
    };
    std::vector<SpmvVariant> variants = {
        {"spmv_mont",     1,  false, pso_spmv_ref},
        {"spmv_mont_w4",  4,  false, make_pso("spmv_mont_w4")},
        {"spmv_mont_w8",  8,  false, make_pso("spmv_mont_w8")},
        {"spmv_mont_w16", 16, false, make_pso("spmv_mont_w16")},
        {"spmv_mont_w32", 32, false, make_pso("spmv_mont_w32")},
    };
    if (can_pack) {
        variants.push_back({"spmv_mont_p1",  1,  true, make_pso("spmv_mont_p1")});
        variants.push_back({"spmv_mont_p4",  4,  true, make_pso("spmv_mont_p4")});
        variants.push_back({"spmv_mont_p8",  8,  true, make_pso("spmv_mont_p8")});
        variants.push_back({"spmv_mont_p16", 16, true, make_pso("spmv_mont_p16")});
        variants.push_back({"spmv_mont_p32", 32, true, make_pso("spmv_mont_p32")});
    }

    auto encode_spmv = [&](id<MTLComputeCommandEncoder> enc, const SpmvVariant &sv,
                           id<MTLBuffer> in_x, id<MTLBuffer> out_y) {
        u32 n_tg = (N * sv.W + 255u) / 256u;
        [enc setComputePipelineState:sv.pso];
        [enc setBuffer:b_rptr offset:0 atIndex:0];
        [enc setBuffer:(sv.packed ? b_pent : b_ent) offset:0 atIndex:1];
        [enc setBuffer:b_sch offset:0 atIndex:2];
        [enc setBuffer:b_diag offset:0 atIndex:3];
        [enc setBuffer:in_x offset:0 atIndex:4];
        [enc setBuffer:out_y offset:0 atIndex:5];
        [enc setBytes:&P length:sizeof(P) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };

    // Reference output from spmv_mont
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_spmv(enc, variants[0], b_x0, b_x1);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    std::vector<uint4_host> ref_y(N);
    memcpy(ref_y.data(), [b_x1 contents], N * sizeof(uint4_host));

    size_t best_idx = 0;
    double best_rate = 0.0;
    const u32 bench_iters = (N >= 10000) ? 100u : 50u;
    for (size_t vi = 0; vi < variants.size(); ++vi) {
        memset([b_v contents], 0, N * sizeof(uint4_host));
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_spmv(enc, variants[vi], b_x0, b_v);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const uint4_host *ty = (const uint4_host *)[b_v contents];
        bool ok = true;
        for (u32 i = 0; i < N; ++i) {
            if (ty[i].x != ref_y[i].x || ty[i].y != ref_y[i].y ||
                ty[i].z != ref_y[i].z || ty[i].w != ref_y[i].w) {
                printf("  [SpMV Bench] %-14s MISMATCH at row %u!\n", variants[vi].name, i);
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        auto tb0 = std::chrono::steady_clock::now();
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (u32 it = 0; it < bench_iters; ++it) {
                encode_spmv(enc, variants[vi], b_x0, b_v);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
        double rate = bench_iters / std::max(dt, 1e-6);
        printf("  [SpMV Bench] %-14s: %7.0f SpMV/s (bit-exact PASS)\n", variants[vi].name, rate);
        fflush(stdout);
        if (rate > best_rate) { best_rate = rate; best_idx = vi; }
    }
    const SpmvVariant &best_sv = variants[best_idx];
    printf("  [SpMV Bench] Selected %s (%.0f SpMV/s)!\n", best_sv.name, best_rate);
    fflush(stdout);

    // Restore b_x0 cleanly before Stage A
    memcpy([b_x0 contents], x0_m.data(), N * sizeof(uint4_host));

    const u32 CHUNK = 512;

    // ---- Stage A: Generate Krylov sequence s_k = <u, W^k x0> mod r on Metal GPU! ----
    if (!from_seq && !from_minpoly) {
        printf("[Wiedemann 1/3] Generating %u Krylov terms on Metal GPU (N=%u, nnz=%zu, kernel=%s)...\n",
               n_seq, N, entries.size(), best_sv.name);
        fflush(stdout);
        auto t0 = std::chrono::steady_clock::now();

        for (u32 base = 0; base < n_seq; base += CHUNK) {
            u32 end = std::min(base + CHUNK, n_seq);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            for (u32 k = base; k < end; ++k) {
                id<MTLBuffer> cur_x = (k & 1) ? b_x1 : b_x0;
                id<MTLBuffer> nxt_x = (k & 1) ? b_x0 : b_x1;

                [enc setComputePipelineState:pso_dot1];
                [enc setBuffer:b_u offset:0 atIndex:0];
                [enc setBuffer:cur_x offset:0 atIndex:1];
                [enc setBuffer:b_part offset:0 atIndex:2];
                [enc setBytes:&P length:sizeof(P) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_dot_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_dot2];
                [enc setBuffer:b_part offset:0 atIndex:0];
                [enc setBuffer:b_seq offset:0 atIndex:1];
                [enc setBytes:&P length:sizeof(P) atIndex:2];
                [enc setBytes:&k length:sizeof(k) atIndex:3];
                [enc setBytes:&n_dot_tg length:sizeof(n_dot_tg) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                if (k + 1 < n_seq) {
                    encode_spmv(enc, best_sv, cur_x, nxt_x);
                }
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if ((end % 10240 == 0) || end == n_seq) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double rate = end / std::max(dt, 1e-6);
                printf("  Krylov %u/%u (%.1fs, %.0f SpMV/s, ETA %.1fm)\n",
                       end, n_seq, dt, rate, (n_seq - end) / rate / 60.0);
                fflush(stdout);
            }
        }

        const uint4_host *seq_ptr = (const uint4_host *)[b_seq contents];
        std::vector<u128> s_std(n_seq);
        for (u32 k = 0; k < n_seq; ++k) s_std[k] = M.from_mont(seq_ptr[k].to_u128());

        std::ofstream fseq(seq_path, std::ios::binary);
        u64 n_seq64 = n_seq;
        fseq.write((const char *)&n_seq64, 8);
        fseq.write((const char *)s_std.data(), n_seq * sizeof(u128));
        fseq.close();
        printf("  Saved Krylov sequence (%u terms) to %s!\n", n_seq, seq_path.c_str());
        fflush(stdout);
    }

    // ---- Stage B: O(N log^2 N) FLINT Half-GCD Berlekamp-Massey ----
    if (!from_minpoly) {
        printf("[Wiedemann 2/3] Running FLINT Half-GCD Berlekamp-Massey...\n");
        fflush(stdout);
        std::string cmd = "\"" + python_bin + "\" \"" + flint_script + "\" \"" + seq_path + "\" \"" + minpoly_path + "\"";
        int rc = system(cmd.c_str());
        if (rc != 0) {
            printf("ERROR: flint_bm.py failed with rc=%d! cmd=%s\n", rc, cmd.c_str());
            return {};
        }
    }

    std::vector<u128> minpoly;
    {
        std::ifstream fmp(minpoly_path, std::ios::binary);
        if (!fmp.is_open()) { printf("ERROR: Cannot open %s\n", minpoly_path.c_str()); return {}; }
        u64 n_c = 0;
        fmp.read((char *)&n_c, 8);
        minpoly.resize((size_t)n_c);
        fmp.read((char *)minpoly.data(), n_c * sizeof(u128));
    }
    if (minpoly.size() < 2) { printf("ERROR: Empty minpoly!\n"); return {}; }
    size_t deg = minpoly.size() - 1;
    printf("  Minpoly degree = %zu (N=%u), f(0) = %llu (MUST BE 0!)\n",
           deg, N, (unsigned long long)minpoly[0]);
    fflush(stdout);
    if (minpoly[0] != 0) {
        printf("ERROR: Matrix appears nonsingular (f(0) != 0)!\n");
        return {};
    }

    size_t p0 = 1;
    while (p0 <= deg && minpoly[p0] == 0) p0++;
    printf("  Zero-root multiplicity p0 = %zu\n", p0);
    fflush(stdout);

    // ---- Stage C: Evaluate v = sum_{k=p0}^{deg} minpoly[k] * W^{k - p0} * x0 on Metal GPU! ----
    printf("[Wiedemann 3/3] Evaluating kernel vector on Metal GPU (%zu steps, kernel=%s)...\n",
           deg - p0 + 1, best_sv.name);
    fflush(stdout);
    auto tev = std::chrono::steady_clock::now();

    memcpy([b_x0 contents], x0_m.data(), N * sizeof(uint4_host));
    memset([b_v contents], 0, N * sizeof(uint4_host));

    u32 n_steps = (u32)(deg - p0 + 1);
    u32 axpy_tg = (N + 255u) / 256u;
    for (u32 base = 0; base < n_steps; base += CHUNK) {
        u32 end = std::min(base + CHUNK, n_steps);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        for (u32 j = base; j < end; ++j) {
            id<MTLBuffer> cur_x = (j & 1) ? b_x1 : b_x0;
            id<MTLBuffer> nxt_x = (j & 1) ? b_x0 : b_x1;

            uint4_host sc = uint4_host::from_u128(M.to_mont(minpoly[p0 + j]));
            [enc setComputePipelineState:pso_axpy];
            [enc setBuffer:b_v offset:0 atIndex:0];
            [enc setBuffer:cur_x offset:0 atIndex:1];
            [enc setBytes:&sc length:sizeof(sc) atIndex:2];
            [enc setBytes:&P length:sizeof(P) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(axpy_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (j + 1 < n_steps) {
                encode_spmv(enc, best_sv, cur_x, nxt_x);
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if ((end % 10240 == 0) || end == n_steps) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tev).count();
            double rate = end / std::max(dt, 1e-6);
            printf("  Eval %u/%u (%.1fs, %.0f SpMV/s, ETA %.1fm)\n",
                   end, n_steps, dt, rate, (n_steps - end) / rate / 60.0);
            fflush(stdout);
        }
    }

    // If p0 > 1 (Jordan block at 0), multiply v by W until W*v == 0 (at most p0-1 times)
    for (size_t step = 1; step < p0; ++step) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_spmv(enc, best_sv, b_v, b_x0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const uint4_host *tmp = (const uint4_host *)[b_x0 contents];
        bool nz = false;
        for (u32 i = 0; i < N; ++i) {
            if (tmp[i].x | tmp[i].y | tmp[i].z | tmp[i].w) { nz = true; break; }
        }
        if (!nz) break;
        memcpy([b_v contents], tmp, N * sizeof(uint4_host));
        printf("  Applied extra W-step %zu/%zu for p0=%zu\n", step, p0 - 1, p0);
        fflush(stdout);
    }

    const uint4_host *v_ptr = (const uint4_host *)[b_v contents];
    std::vector<u128> v_std(N);
    for (u32 i = 0; i < N; ++i) v_std[i] = M.from_mont(v_ptr[i].to_u128());
    printf("  Kernel evaluation done in %.2fs!\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - tev).count());
    fflush(stdout);
    return v_std;
}

// Verify A * v == 0 (mod R_MOD) on CPU (100% overflow-free!)
static bool verify_kernel_rows(u32 n_ideal,
                               const std::vector<std::vector<SparseEntry>> &rows,
                               const std::vector<std::array<u128, 3>> &sch,
                               const std::vector<u128> &v,
                               const Mont128 &M) {
    std::vector<u128> vm(v.size());
    for (size_t i = 0; i < v.size(); ++i) vm[i] = M.to_mont(v[i]);
    size_t bad = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
        u128 acc = 0;
        for (const auto &e : rows[r]) {
            u128 xv = v[e.col];
            if (e.val >= 0) acc = add_r(acc, mul_small_r((u32)e.val, xv));
            else            acc = sub_r(acc, mul_small_r((u32)(-e.val), xv));
        }
        for (int k = 0; k < 3; ++k) {
            u128 term = M.from_mont(M.mul(M.to_mont(sch[r][k]), vm[n_ideal + k]));
            acc = add_r(acc, term);
        }
        if (acc != 0) bad++;
    }
    if (bad > 0) printf("  WARNING: %zu/%zu rows failed A*v == 0!\n", bad, rows.size());
    return bad == 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        std::string dir = "/Users/user/dev/MNT4-126/data";
        std::string src_dir = "/Users/user/dev/MNT4-126/src";
        std::string metal_path = "/Users/user/dev/MNT4-126/src/spmv.metal";
        std::string python_bin = "python3";
        u32 self_test_n = 0;
        bool from_seq = false;
        bool from_minpoly = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--dir" && i + 1 < argc) dir = argv[++i];
            else if (a == "--src-dir" && i + 1 < argc) { src_dir = argv[++i]; metal_path = src_dir + "/spmv.metal"; }
            else if (a == "--self-test" && i + 1 < argc) self_test_n = (u32)std::stoul(argv[++i]);
            else if (a == "--python" && i + 1 < argc) python_bin = argv[++i];
            else if (a == "--from-seq") from_seq = true;
            else if (a == "--from-minpoly") from_minpoly = true;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("ERROR: No Metal device!\n"); return 1; }
        printf("Metal GPU: %s\n", [[dev name] UTF8String]);
        fflush(stdout);
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path.c_str()]
                                                  encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) { printf("Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        Mont128 M(R_MOD);

        if (self_test_n > 0) {
            printf("=== Self-test Metal GPU Wiedemann mod 126-bit r (N=%u) ===\n", self_test_n);
            u32 N = self_test_n;
            u32 n_ideal = N - 3;
            std::mt19937_64 rng(42);
            auto rand_r = [&]() -> u128 {
                while (true) {
                    u128 v = (((u128)rng() << 64) | rng()) & (((u128)1 << 126) - 1);
                    if (v > 0 && v < R_MOD) return v;
                }
            };
            // Plant a secret kernel vector v_true!
            std::vector<u128> v_true(N);
            for (u32 i = 0; i < N; ++i) v_true[i] = rand_r();
            // Build random sparse rows of weight 40 (including |val| > 4!) + 3 Schirokauer cols!
            std::vector<u32> row_ptr(N + 1, 0);
            std::vector<SparseEntry> entries;
            std::vector<std::vector<SparseEntry>> rows(N);
            std::vector<std::array<u128, 3>> sch(N);
            u128 inv_v_last = inv_r(v_true[N - 1]);
            const i32 test_vals[6] = {1, -1, 2, -3, 7, -11};
            for (u32 r = 0; r < N; ++r) {
                row_ptr[r] = (u32)entries.size();
                u128 acc = 0;
                for (int k = 0; k < 40; ++k) {
                    u32 col = (u32)(rng() % n_ideal);
                    i32 val = test_vals[rng() % 6];
                    entries.push_back({col, val});
                    rows[r].push_back({col, val});
                    if (val >= 0) acc = add_r(acc, mul_small_r((u32)val, v_true[col]));
                    else          acc = sub_r(acc, mul_small_r((u32)(-val), v_true[col]));
                }
                sch[r][0] = rand_r();
                sch[r][1] = rand_r();
                acc = add_r(acc, M.from_mont(M.mul(M.to_mont(sch[r][0]), M.to_mont(v_true[n_ideal]))));
                acc = add_r(acc, M.from_mont(M.mul(M.to_mont(sch[r][1]), M.to_mont(v_true[n_ideal + 1]))));
                u128 neg_acc = (acc == 0) ? 0 : (R_MOD - acc);
                sch[r][2] = M.from_mont(M.mul(M.to_mont(neg_acc), M.to_mont(inv_v_last)));
            }
            row_ptr[N] = (u32)entries.size();
            auto v_sol = metal_wiedemann(dev, lib, queue, N, n_ideal, row_ptr, entries, sch, M,
                                         src_dir + "/flint_bm.py", python_bin,
                                         "/tmp/selftest_seq.bin", "/tmp/selftest_minpoly.bin",
                                         false, false);
            if (v_sol.empty()) return 1;
            bool ok = verify_kernel_rows(n_ideal, rows, sch, v_sol, M);
            u128 scale = M.from_mont(M.mul(M.to_mont(v_sol[0]), M.to_mont(inv_r(v_true[0]))));
            bool match = true;
            for (u32 i = 0; i < N; ++i) {
                if (M.from_mont(M.mul(M.to_mont(v_true[i]), M.to_mont(scale))) != v_sol[i]) { match = false; break; }
            }
            printf("SELF-TEST RESULT: verify_rows=%s, exact_kernel_match=%s!\n",
                   ok ? "PASS" : "FAIL", match ? "PASS" : "FAIL");
            return (ok && match) ? 0 : 1;
        }

        // ---- Production Mode: Read matrix.bin ----
        std::ifstream fin(dir + "/matrix.bin", std::ios::binary);
        if (!fin.is_open()) { printf("Cannot open %s/matrix.bin\n", dir.c_str()); return 1; }
        u32 M_rows = 0, n_core_ideal = 0;
        fin.read((char *)&M_rows, 4);
        fin.read((char *)&n_core_ideal, 4);
        u32 N = n_core_ideal + 3;
        std::vector<u32> core_col_to_orig(n_core_ideal);
        fin.read((char *)core_col_to_orig.data(), n_core_ideal * 4);

        std::vector<std::vector<SparseEntry>> orig_rows(M_rows);
        std::vector<std::array<u128, 3>> orig_sch(M_rows);
        for (u32 r = 0; r < M_rows; ++r) {
            u32 len = 0;
            fin.read((char *)&len, 4);
            orig_rows[r].resize(len);
            fin.read((char *)orig_rows[r].data(), len * sizeof(SparseEntry));
            fin.read((char *)orig_sch[r].data(), 3 * sizeof(u128));
        }
        printf("Loaded core matrix: %u rows x %u cols (%u ideals + 3 Schirokauer)\n", M_rows, N, n_core_ideal);
        fflush(stdout);
        if (M_rows < N) { printf("ERROR: M_rows < N!\n"); return 1; }

        // Fold extra M_rows - N rows into rows 0..N-1 with small random multipliers so square B has ker(B) == ker(A)!
        std::vector<std::vector<SparseEntry>> sq_rows(orig_rows.begin(), orig_rows.begin() + N);
        std::vector<std::array<u128, 3>> sq_sch(orig_sch.begin(), orig_sch.begin() + N);
        std::mt19937_64 rng(0x123456789ABCDEF0ULL);
        for (u32 extra = N; extra < M_rows; ++extra) {
            for (int rep = 0; rep < 2; ++rep) {
                u32 dst = (u32)(rng() % N);
                i32 mult = (rng() & 1) ? 1 : -1;
                for (auto &e : orig_rows[extra]) sq_rows[dst].push_back({e.col, mult * e.val});
                for (int k = 0; k < 3; ++k) {
                    sq_sch[dst][k] = (mult == 1) ? add_r(sq_sch[dst][k], orig_sch[extra][k])
                                                 : sub_r(sq_sch[dst][k], orig_sch[extra][k]);
                }
            }
        }
        // Compact into CSR
        std::vector<u32> row_ptr(N + 1, 0);
        std::vector<SparseEntry> entries;
        for (u32 r = 0; r < N; ++r) {
            row_ptr[r] = (u32)entries.size();
            std::sort(sq_rows[r].begin(), sq_rows[r].end(),
                      [](const SparseEntry &a, const SparseEntry &b) { return a.col < b.col; });
            for (auto &e : sq_rows[r]) {
                if (!entries.empty() && entries.size() > row_ptr[r] && entries.back().col == e.col) {
                    entries.back().val += e.val;
                    if (entries.back().val == 0) entries.pop_back();
                } else if (e.val != 0) {
                    entries.push_back(e);
                }
            }
        }
        row_ptr[N] = (u32)entries.size();

        auto v_core = metal_wiedemann(dev, lib, queue, N, n_core_ideal, row_ptr, entries, sq_sch, M,
                                      src_dir + "/flint_bm.py", python_bin,
                                      dir + "/seq.bin", dir + "/minpoly.bin",
                                      from_seq, from_minpoly);
        if (v_core.empty()) return 1;

        bool ok_all = verify_kernel_rows(n_core_ideal, orig_rows, orig_sch, v_core, M);
        printf("Core matrix verification on ALL %u original rows: %s!\n", M_rows, ok_all ? "PASS (100% EXACT!)" : "FAIL!");
        if (!ok_all) return 1;

        // Sanity guard against trivial/spurious kernel vectors!
        u32 nz_core = 0;
        for (u32 i = 0; i < n_core_ideal; ++i) if (v_core[i] != 0) nz_core++;
        std::array<u128, 3> lam = { v_core[n_core_ideal], v_core[n_core_ideal + 1], v_core[n_core_ideal + 2] };
        printf("Core kernel sanity: nonzero_ideals=%u/%u (%.2f%%)\n",
               nz_core, n_core_ideal, 100.0 * nz_core / n_core_ideal);
        printf("  lam[0]="); print_hex128(lam[0]);
        printf("  lam[1]="); print_hex128(lam[1]);
        printf("  lam[2]="); print_hex128(lam[2]); printf("\n");
        fflush(stdout);
        if (lam[0] == 0 || lam[1] == 0 || lam[2] == 0 || nz_core <= n_core_ideal / 2) {
            printf("ERROR: Spurious/degenerate kernel vector detected (lam==0 or sparse)! Aborting!\n");
            return 1;
        }

        // ---- Back-substitute through merge_log.bin to recover ALL active ideal virtual logs! ----
        std::ifstream fideals(dir + "/ideals.bin", std::ios::binary);
        u32 n_all_ideals = 0;
        fideals.read((char *)&n_all_ideals, 4);
        std::vector<IdealKey> all_ideals(n_all_ideals);
        fideals.read((char *)all_ideals.data(), n_all_ideals * sizeof(IdealKey));

        std::vector<u128> vlogs(n_all_ideals, 0);
        std::vector<uint8_t> has_vlog(n_all_ideals, 0);
        for (u32 i = 0; i < n_core_ideal; ++i) {
            vlogs[core_col_to_orig[i]] = v_core[i];
            has_vlog[core_col_to_orig[i]] = 1;
        }

        struct MergeRec {
            u32 piv_col; i32 piv_val;
            std::vector<SparseEntry> entries;
            std::array<u128, 3> sch;
        };
        std::ifstream fml(dir + "/merge_log.bin", std::ios::binary);
        u32 n_rec = 0;
        fml.read((char *)&n_rec, 4);
        std::vector<MergeRec> mlog(n_rec);
        for (u32 i = 0; i < n_rec; ++i) {
            fml.read((char *)&mlog[i].piv_col, 4);
            fml.read((char *)&mlog[i].piv_val, 4);
            u32 len = 0; fml.read((char *)&len, 4);
            mlog[i].entries.resize(len);
            fml.read((char *)mlog[i].entries.data(), len * sizeof(SparseEntry));
            fml.read((char *)mlog[i].sch.data(), 3 * sizeof(u128));
        }

        // Unwind in reverse order (100% overflow-free!)
        for (int i = (int)n_rec - 1; i >= 0; --i) {
            const auto &mr = mlog[i];
            u128 rhs = 0;
            for (const auto &e : mr.entries) {
                u128 xv = vlogs[e.col];
                if (e.val >= 0) rhs = add_r(rhs, mul_small_r((u32)e.val, xv));
                else            rhs = sub_r(rhs, mul_small_r((u32)(-e.val), xv));
            }
            for (int k = 0; k < 3; ++k) {
                rhs = add_r(rhs, M.from_mont(M.mul(M.to_mont(mr.sch[k]), M.to_mont(lam[k]))));
            }
            // piv_val * log(piv_col) + rhs == 0 mod r  (piv_val == +1 or -1)
            u128 val = (mr.piv_val == 1) ? ((rhs == 0) ? 0 : (R_MOD - rhs)) : rhs;
            vlogs[mr.piv_col] = val;
            has_vlog[mr.piv_col] = 1;
        }

        u32 n_known = 0, n_nz = 0;
        for (u32 i = 0; i < n_all_ideals; ++i) {
            if (has_vlog[i]) {
                n_known++;
                if (vlogs[i] != 0) n_nz++;
            }
        }
        printf("Back-substitution DONE! Recovered exact virtual logs for %u ideals (%u nonzero, %.2f%%)!\n",
               n_known, n_nz, 100.0 * n_nz / std::max(1u, n_known));

        // ---- Independent Verification on Held-Out Unseen Relations (verify_rels.bin)! ----
        std::ifstream fver(dir + "/verify_rels.bin", std::ios::binary);
        if (fver.is_open()) {
            u32 n_ver = 0; fver.read((char *)&n_ver, 4);
            u32 ok_v = 0, tot_v = 0;
            for (u32 i = 0; i < n_ver; ++i) {
                u32 len = 0; fver.read((char *)&len, 4);
                std::vector<SparseEntry> ents(len);
                fver.read((char *)ents.data(), len * sizeof(SparseEntry));
                std::array<u128, 3> sc;
                fver.read((char *)sc.data(), 3 * sizeof(u128));
                bool all_known = true;
                for (auto &e : ents) if (!has_vlog[e.col]) { all_known = false; break; }
                if (!all_known) continue;
                tot_v++;
                u128 acc = 0;
                for (auto &e : ents) {
                    u128 xv = vlogs[e.col];
                    if (e.val >= 0) acc = add_r(acc, mul_small_r((u32)e.val, xv));
                    else            acc = sub_r(acc, mul_small_r((u32)(-e.val), xv));
                }
                for (int k = 0; k < 3; ++k) {
                    acc = add_r(acc, M.from_mont(M.mul(M.to_mont(sc[k]), M.to_mont(lam[k]))));
                }
                if (acc == 0) ok_v++;
            }
            printf("HELD-OUT UNSEEN RELATIONS CHECK: %u / %u PASSED (100%% EXACT)!\n", ok_v, tot_v);
            if (tot_v > 0 && ok_v != tot_v) return 1;
        }

        // Save vlogs.bin for Stage 5 (Individual Logarithm Descent)!
        {
            std::ofstream fout(dir + "/vlogs.bin", std::ios::binary);
            fout.write((char *)lam.data(), 3 * sizeof(u128));
            fout.write((char *)&n_known, 4);
            for (u32 i = 0; i < n_all_ideals; ++i) {
                if (has_vlog[i]) {
                    fout.write((char *)&all_ideals[i], sizeof(IdealKey));
                    fout.write((char *)&vlogs[i], sizeof(u128));
                }
            }
        }
        printf("Saved %u exact virtual logarithms to %s/vlogs.bin!\n", n_known, dir.c_str());
    }
    return 0;
}

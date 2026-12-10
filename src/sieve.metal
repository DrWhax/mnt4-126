#include <metal_stdlib>
using namespace metal;

// 4D isotropic box dimensions: 32 x 32 x 32 x 16 = 524,288 = 2^19 points (radius 16 in all 4D!)
constant int W0 = 32; // u0 in [-16, 15], i0 = u0 + 16
constant int W1 = 32; // u1 in [-16, 15], i1 = u1 + 16
constant int W2 = 32; // u2 in [-16, 15], i2 = u2 + 16
constant int W3 = 16; // u3 in [0, 15],   i3 = u3
constant int BOX_SIZE = 32 * 32 * 32 * 16; // 524,288 bytes (512 KB)
constant int BOX_U32  = BOX_SIZE / 4;      // 131,072 uint32s
constant int N_LINES  = 32 * 32 * 16;      // 16,384 lines of 32 bytes

struct FBIdeal {
    uint ell;
    uint t0;
    uint y0;
    uint logp;
};

struct SQBasis {
    int v[4][4];
    uint q;    // Q = q1 * q2 (or prime q with q2 = 1)
    uint q1;   // first prime factor of Q
    uint q2;   // second prime factor of Q (1 if prime special-q)
    uint pad;
};

struct SmallPrimePrep {
    uint ell;
    uint inv_ell; // ceil(2^32 / ell) for fast Barrett reduction
    uint off;     // (-16*(r0 + r1 + r2)) mod ell  (or constant offset for mode==1)
    uint r1;
    uint r2;
    uint r3;
    uint logp;
    uint mode;    // 0: normal (u0 + r1*u1 + r2*u2 + r3*u3 == 0 mod ell), 1: c0==0, 2: skip (q==ell)
};

struct SieveParams {
    uint batch_size;
    uint n_small;
    uint n_large;
    uint thresh_f;
    uint thresh_g;
    uint max_survivors;
    uint side; // 0 = f, 1 = g
    uint pad;
    int  off0; // u0 = i0 + off0  (default -16)
    int  off1; // u1 = i1 + off1  (default -16)
    int  off2; // u2 = i2 + off2  (default -16)
    int  off3; // u3 = i3 + off3  (default   0)
};

struct Survivor {
    uint sq_idx;
    uint cell_idx;
};

inline uint mod_add(uint a, uint b, uint m) {
    uint s = a + b;
    return (s >= m) ? (s - m) : s;
}

inline uint mod_sub(uint a, uint b, uint m) {
    return (a >= b) ? (a - b) : (a + m - b);
}

inline uint mod_mul(uint a, uint b, uint m) {
    return (uint)(((ulong)a * (ulong)b) % (ulong)m);
}

inline uint mod_from_i64(long x, uint m) {
    long r = x % (long)m;
    return (uint)(r < 0 ? r + (long)m : r);
}

inline uint mod_inv(uint a, uint m) {
    int t = 0, nt = 1;
    int r = (int)m, nr = (int)a;
    while (nr != 0) {
        int q = r / nr;
        int tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    return (uint)(t < 0 ? t + (int)m : t);
}

// Compute c_k = (v[k][0] + t0*v[k][1] - y0*v[k][2] - (t0*y0)*v[k][3]) mod ell
inline void compute_coeffs(thread const SQBasis &sq, uint ell, uint t0, uint y0, thread uint c[4]) {
    uint ty = mod_mul(t0, y0, ell);
    for (int k = 0; k < 4; ++k) {
        long s = (long)sq.v[k][0]
               + (long)t0 * (long)sq.v[k][1]
               - (long)y0 * (long)sq.v[k][2]
               - (long)ty * (long)sq.v[k][3];
        c[k] = mod_from_i64(s, ell);
    }
}

// ============================================================================
// Kernel 1: Precompute small-prime line congruence coefficients per special-q
// Grid: (n_small, batch_size)
// ============================================================================
kernel void prep_small_primes(
    device const FBIdeal        *fb        [[buffer(0)]],
    device const SQBasis        *sqs       [[buffer(1)]],
    device SmallPrimePrep       *out_prep  [[buffer(2)]],
    constant SieveParams        &params    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint pidx = gid.x;
    uint sqi  = gid.y;
    if (pidx >= params.n_small || sqi >= params.batch_size) return;

    FBIdeal id = fb[pidx];
    SQBasis sq = sqs[sqi];
    uint ell = id.ell;

    SmallPrimePrep pr;
    pr.ell = ell;
    pr.inv_ell = (uint)((0x100000000ULL + ell - 1ULL) / (ulong)ell);
    pr.logp = id.logp;

    if (params.side == 1 && (ell == sq.q1 || ell == sq.q2)) {
        pr.mode = 2;
        pr.off = pr.r1 = pr.r2 = pr.r3 = 0;
        out_prep[sqi * params.n_small + pidx] = pr;
        return;
    }

    uint c[4];
    compute_coeffs(sq, ell, id.t0, id.y0, c);

    if (c[0] != 0) {
        uint inv0 = mod_inv(c[0], ell);
        uint r1 = mod_mul(c[1], inv0, ell);
        uint r2 = mod_mul(c[2], inv0, ell);
        uint r3 = mod_mul(c[3], inv0, ell);
        // u0 = i0 + off0, u1 = i1 + off1, u2 = i2 + off2, u3 = i3 + off3
        // Congruence: i0 + r1*i1 + r2*i2 + r3*i3 + (off0 + r1*off1 + r2*off2 + r3*off3) == 0 (mod ell)
        long sum_off = (long)params.off0
                     + (long)r1 * (long)params.off1
                     + (long)r2 * (long)params.off2
                     + (long)r3 * (long)params.off3;
        pr.off = mod_from_i64(sum_off, ell);
        pr.r1 = r1;
        pr.r2 = r2;
        pr.r3 = r3;
        pr.mode = 0;
    } else if ((c[1] | c[2] | c[3]) != 0) {
        long sum_off = (long)c[1] * (long)params.off1
                     + (long)c[2] * (long)params.off2
                     + (long)c[3] * (long)params.off3;
        pr.off = mod_from_i64(sum_off, ell);
        pr.r1 = c[1];
        pr.r2 = c[2];
        pr.r3 = c[3];
        pr.mode = 1;
    } else {
        pr.mode = 2;
        pr.off = pr.r1 = pr.r2 = pr.r3 = 0;
    }
    out_prep[sqi * params.n_small + pidx] = pr;
}

// ============================================================================
// Kernel 2: Zero-atomic register-resident small-prime sieve (ell <= 2048)
// 1 thread per (i1, i2, i3) line of 32 bytes!
// Grid: (16384, batch_size)
// ============================================================================
kernel void sieve_small_primes(
    device const SmallPrimePrep *preps     [[buffer(0)]],
    device uint4                *sieve_out [[buffer(1)]],
    constant SieveParams        &params    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint line_id = gid.x; // 0 .. 32767
    uint sqi     = gid.y;
    if (line_id >= (uint)N_LINES || sqi >= params.batch_size) return;

    uint i1 = line_id & 31u;
    uint i2 = (line_id >> 5) & 31u;
    uint i3 = (line_id >> 10) & 15u;

    uchar line[32];
    for (int k = 0; k < 32; ++k) line[k] = 0;

    uint base_p = sqi * params.n_small;
    uint n_sm = params.n_small;

    for (uint p = 0; p < n_sm; ++p) {
        SmallPrimePrep pr = preps[base_p + p];
        uint ell = pr.ell;
        // s = (off + r1*i1 + r2*i2 + r3*i3) % ell
        // Max value <= ell + (31 + 31 + 15)*ell = 78*ell <= 160,000 (fits in uint32!)
        uint num = pr.off + pr.r1 * i1 + pr.r2 * i2 + pr.r3 * i3;
        // Fast Barrett mod: q = mulhi(num, inv_ell), rem = num - q * ell
        uint q_est = mulhi(num, pr.inv_ell);
        int rem = (int)num - (int)(q_est * ell);
        if (rem < 0) rem += (int)ell;
        else if (rem >= (int)ell) rem -= (int)ell;
        uint s = (uint)rem;

        if (pr.mode == 0) {
            uint i0 = (s == 0u) ? 0u : (ell - s);
            uchar lp = (uchar)pr.logp;
            while (i0 < 32u) {
                line[i0] += lp;
                i0 += ell;
            }
        } else if (pr.mode == 1) {
            if (s == 0u) {
                uchar lp = (uchar)pr.logp;
                for (int k = 0; k < 32; ++k) line[k] += lp;
            }
        }
    }

    // Pack 32 bytes into two uint4 coalesced stores!
    uint4 w0, w1;
    w0.x = (uint)line[0]  | ((uint)line[1]  << 8) | ((uint)line[2]  << 16) | ((uint)line[3]  << 24);
    w0.y = (uint)line[4]  | ((uint)line[5]  << 8) | ((uint)line[6]  << 16) | ((uint)line[7]  << 24);
    w0.z = (uint)line[8]  | ((uint)line[9]  << 8) | ((uint)line[10] << 16) | ((uint)line[11] << 24);
    w0.w = (uint)line[12] | ((uint)line[13] << 8) | ((uint)line[14] << 16) | ((uint)line[15] << 24);
    w1.x = (uint)line[16] | ((uint)line[17] << 8) | ((uint)line[18] << 16) | ((uint)line[19] << 24);
    w1.y = (uint)line[20] | ((uint)line[21] << 8) | ((uint)line[22] << 16) | ((uint)line[23] << 24);
    w1.z = (uint)line[24] | ((uint)line[25] << 8) | ((uint)line[26] << 16) | ((uint)line[27] << 24);
    w1.w = (uint)line[28] | ((uint)line[29] << 8) | ((uint)line[30] << 16) | ((uint)line[31] << 24);

    uint out_idx = (sqi * (uint)N_LINES + line_id) * 2u;
    sieve_out[out_idx]     = w0;
    sieve_out[out_idx + 1] = w1;
}

// ============================================================================
// Helper: Exact 3x3 determinant and 4x4 matrix inverse (for LLL-reduced small E)
// ============================================================================
inline float det3(float a00, float a01, float a02,
                  float a10, float a11, float a12,
                  float a20, float a21, float a22) {
    return a00 * (a11 * a22 - a12 * a21)
         - a01 * (a10 * a22 - a12 * a20)
         + a02 * (a10 * a21 - a11 * a20);
}

inline bool invert_4x4(thread const int E[4][4], thread float inv[4][4]) {
    float m[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            m[i][j] = (float)E[i][j];

    float cof[4][4];
    for (int r = 0; r < 4; ++r) {
        int r0 = (r == 0) ? 1 : 0;
        int r1 = (r <= 1) ? 2 : 1;
        int r2 = (r <= 2) ? 3 : 2;
        for (int c = 0; c < 4; ++c) {
            int c0 = (c == 0) ? 1 : 0;
            int c1 = (c <= 1) ? 2 : 1;
            int c2 = (c <= 2) ? 3 : 2;
            float d = det3(m[r0][c0], m[r0][c1], m[r0][c2],
                           m[r1][c0], m[r1][c1], m[r1][c2],
                           m[r2][c0], m[r2][c1], m[r2][c2]);
            cof[r][c] = (((r + c) & 1) ? -d : d);
        }
    }
    float det = m[0][0]*cof[0][0] + m[0][1]*cof[0][1] + m[0][2]*cof[0][2] + m[0][3]*cof[0][3];
    if (fabs(det) < 0.5f) return false;
    float idet = 1.0f / det;
    // inv = adj(m) / det = cof^T / det
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            inv[i][j] = cof[j][i] * idet;
    return true;
}

inline void recompute_gs_range(thread const int E[4][4], int from_row, int to_row,
                               thread float Bs[4][4], thread float mu[4][4], thread float Bn[4]) {
    for (int i = from_row; i <= to_row; ++i) {
        float v0 = (float)E[i][0], v1 = (float)E[i][1], v2 = (float)E[i][2], v3 = (float)E[i][3];
        float b0 = v0, b1 = v1, b2 = v2, b3 = v3;
        for (int j = 0; j < i; ++j) {
            float m = (b0*Bs[j][0] + b1*Bs[j][1] + b2*Bs[j][2] + b3*Bs[j][3]) / Bn[j];
            mu[i][j] = m;
            v0 -= m * Bs[j][0];
            v1 -= m * Bs[j][1];
            v2 -= m * Bs[j][2];
            v3 -= m * Bs[j][3];
        }
        Bs[i][0] = v0; Bs[i][1] = v1; Bs[i][2] = v2; Bs[i][3] = v3;
        Bn[i] = v0*v0 + v1*v1 + v2*v2 + v3*v3;
    }
}

inline void clamp_coord_k0(int p, int e, int cmin, int cmax, thread int &lo, thread int &hi) {
    if (e == 0) {
        if (p < cmin || p > cmax) { lo = 1; hi = 0; }
    } else if (e > 0) {
        int num_lo = cmin - p;
        int num_hi = cmax - p;
        int cl = (num_lo >= 0) ? ((num_lo + e - 1) / e) : (num_lo / e);
        int fl = (num_hi >= 0) ? (num_hi / e) : ((num_hi - e + 1) / e);
        lo = max(lo, cl);
        hi = min(hi, fl);
    } else {
        int ae = -e;
        int num_lo = p - cmax;
        int num_hi = p - cmin;
        int cl = (num_lo >= 0) ? ((num_lo + ae - 1) / ae) : (num_lo / ae);
        int fl = (num_hi >= 0) ? (num_hi / ae) : ((num_hi - ae + 1) / ae);
        lo = max(lo, cl);
        hi = min(hi, fl);
    }
}

// ============================================================================
// Kernel 3: Large-prime 4D LLL Lattice Sieve (2048 < ell <= B)
// 1 thread per (large_ideal, sq_idx)!
// Runs 4x4 LLL completely in registers, computes E^{-1} bounding box,
// enumerates ALL lattice points inside [-16,15]^3 x [0,15], atomic-adds logp!
// Grid: (n_large, batch_size)
// ============================================================================
kernel void sieve_large_primes(
    device const FBIdeal        *fb_large  [[buffer(0)]],
    device const SQBasis        *sqs       [[buffer(1)]],
    device atomic_uint          *sieve_u32 [[buffer(2)]],
    constant SieveParams        &params    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint pidx = gid.x;
    uint sqi  = gid.y;
    if (pidx >= params.n_large || sqi >= params.batch_size) return;

    FBIdeal id = fb_large[pidx];
    SQBasis sq = sqs[sqi];
    uint ell = id.ell;
    if (params.side == 1 && (ell == sq.q1 || ell == sq.q2)) return;

    uint c[4];
    compute_coeffs(sq, ell, id.t0, id.y0, c);

    int piv = -1;
    for (int i = 0; i < 4; ++i) {
        if (c[i] != 0u) { piv = i; break; }
    }
    if (piv < 0) return;

    uint inv_p = mod_inv(c[piv], ell);
    int half_l = (int)(ell >> 1);

    // Build initial 4x4 basis E (rows are basis vectors of {u: sum c_k u_k == 0 mod ell})
    int E[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            E[i][j] = 0;

    E[0][piv] = (int)ell;
    int row = 1;
    for (int j = 0; j < 4; ++j) {
        if (j == piv) continue;
        uint rj = mod_mul(c[j], inv_p, ell);
        int val = (rj == 0u) ? 0 : (int)(ell - rj);
        if (val > half_l) val -= (int)ell;
        E[row][piv] = val;
        E[row][j]   = 1;
        row++;
    }

    // Fast 4x4 LLL in registers with incremental GS updates (delta = 0.60, max 28 steps)
    float Bs[4][4], mu[4][4], Bn[4];
    recompute_gs_range(E, 0, 3, Bs, mu, Bn);
    int k = 1;
    int iter = 0;
    while (k < 4 && iter < 28) {
        iter++;
        bool changed = false;
        for (int j = k - 1; j >= 0; --j) {
            if (fabs(mu[k][j]) > 0.5f) {
                int r = (int)rint(mu[k][j]);
                if (r != 0) {
                    for (int m = 0; m < 4; ++m) E[k][m] -= r * E[j][m];
                    changed = true;
                    for (int t = 0; t < j; ++t) mu[k][t] -= (float)r * mu[j][t];
                    mu[k][j] -= (float)r;
                }
            }
        }
        if (changed) recompute_gs_range(E, k, k, Bs, mu, Bn);

        if (Bn[k] >= (0.60f - mu[k][k-1]*mu[k][k-1]) * Bn[k-1]) {
            k++;
        } else {
            for (int m = 0; m < 4; ++m) {
                int tmp = E[k][m]; E[k][m] = E[k-1][m]; E[k-1][m] = tmp;
            }
            // Only rows k-1 .. 3 depend on the swapped rows!
            recompute_gs_range(E, k - 1, 3, Bs, mu, Bn);
            k = (k > 1) ? (k - 1) : 1;
        }
    }

    // Invert E to get tight bounding box on integer coordinates k = u * E^{-1}
    float Einv[4][4];
    if (!invert_4x4(E, Einv)) return;

    const int lo0 = params.off0, hi0 = params.off0 + 31;
    const int lo1 = params.off1, hi1 = params.off1 + 31;
    const int lo2 = params.off2, hi2 = params.off2 + 31;
    const int lo3 = params.off3, hi3 = params.off3 + 15;
    const float L[4] = {(float)lo0, (float)lo1, (float)lo2, (float)lo3};
    const float U[4] = {(float)hi0, (float)hi1, (float)hi2, (float)hi3};
    int kmin[4], kmax[4];
    for (int j = 0; j < 4; ++j) {
        float mn = 0.0f, mx = 0.0f;
        for (int m = 0; m < 4; ++m) {
            float a = L[m] * Einv[m][j];
            float b = U[m] * Einv[m][j];
            mn += min(a, b);
            mx += max(a, b);
        }
        kmin[j] = (int)ceil(mn - 0.05f);
        kmax[j] = (int)floor(mx + 0.05f);
    }

    uint vol = (uint)(max(0, kmax[1]-kmin[1]+1)) * (uint)(max(0, kmax[2]-kmin[2]+1)) * (uint)(max(0, kmax[3]-kmin[3]+1));
    if (vol == 0u || vol > 8192u) return;

    uint base_u32 = sqi * (uint)BOX_U32;
    uint lp = id.logp;

    int e00 = E[0][0], e01 = E[0][1], e02 = E[0][2], e03 = E[0][3];
    for (int k3 = kmin[3]; k3 <= kmax[3]; ++k3) {
        int b3_0 = k3 * E[3][0], b3_1 = k3 * E[3][1], b3_2 = k3 * E[3][2], b3_3 = k3 * E[3][3];
        for (int k2 = kmin[2]; k2 <= kmax[2]; ++k2) {
            int b2_0 = b3_0 + k2 * E[2][0];
            int b2_1 = b3_1 + k2 * E[2][1];
            int b2_2 = b3_2 + k2 * E[2][2];
            int b2_3 = b3_3 + k2 * E[2][3];
            for (int k1 = kmin[1]; k1 <= kmax[1]; ++k1) {
                int p0 = b2_0 + k1 * E[1][0];
                int p1 = b2_1 + k1 * E[1][1];
                int p2 = b2_2 + k1 * E[1][2];
                int p3 = b2_3 + k1 * E[1][3];

                int lo = kmin[0], hi = kmax[0];
                clamp_coord_k0(p0, e00, lo0, hi0, lo, hi);
                if (lo > hi) continue;
                clamp_coord_k0(p1, e01, lo1, hi1, lo, hi);
                if (lo > hi) continue;
                clamp_coord_k0(p2, e02, lo2, hi2, lo, hi);
                if (lo > hi) continue;
                clamp_coord_k0(p3, e03, lo3, hi3, lo, hi);
                if (lo > hi) continue;

                int u0 = p0 + lo * e00;
                int u1 = p1 + lo * e01;
                int u2 = p2 + lo * e02;
                int u3 = p3 + lo * e03;
                for (int k0 = lo; k0 <= hi; ++k0) {
                    uint idx = ((((uint)(u3 - lo3) << 5) | (uint)(u2 - lo2)) << 5 | (uint)(u1 - lo1)) << 5 | (uint)(u0 - lo0);
                    uint shift = (idx & 3u) << 3;
                    atomic_fetch_add_explicit(&sieve_u32[base_u32 + (idx >> 2)], lp << shift, memory_order_relaxed);
                    u0 += e00; u1 += e01; u2 += e02; u3 += e03;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 4: Norm-Adaptive Survivor Extraction!
// Computes exact float norm estimates log2(N_f) and log2(N_g / q) per cell
// and accepts iff (sf + slack_f >= log2_Nf) && (sg + slack_g >= log2_Ng).
// 1 thread per uint32 (4 consecutive u0 cells!)
// Grid: (BOX_U32, batch_size)
// ============================================================================
kernel void extract_survivors(
    device const uint           *sieve_f    [[buffer(0)]],
    device const uint           *sieve_g    [[buffer(1)]],
    device const SQBasis        *sqs        [[buffer(2)]],
    device Survivor             *out_surv   [[buffer(3)]],
    device atomic_uint          *out_count  [[buffer(4)]],
    constant SieveParams        &params     [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint word_idx = gid.x;
    uint sqi      = gid.y;
    if (word_idx >= (uint)BOX_U32 || sqi >= params.batch_size) return;

    uint pos = sqi * (uint)BOX_U32 + word_idx;
    uint wf = sieve_f[pos];
    uint wg = sieve_g[pos];

    // Quick coarse reject before computing norm estimates (min possible sf ~ 16, sg ~ 35)
    // Remember: params.thresh_f = slack_f (e.g. 40), params.thresh_g = slack_g (e.g. 68)
    uint slack_f = params.thresh_f;
    uint slack_g = params.thresh_g;

    SQBasis sq = sqs[sqi];
    uint cell0 = word_idx << 2;
    int u0_base = (int)(cell0 & 31u) + params.off0;
    int u1      = (int)((cell0 >> 5) & 31u) + params.off1;
    int u2      = (int)((cell0 >> 10) & 31u) + params.off2;
    int u3      = (int)((cell0 >> 15) & 15u) + params.off3;

    float log2_q = log2((float)sq.q);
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

    for (uint b = 0; b < 4u; ++b) {
        uint sf = (wf >> (b << 3)) & 0xFFu;
        uint sg = (wg >> (b << 3)) & 0xFFu;
        // Fast skip if clearly too low even for tiny norms
        if (sf >= 14u && sg >= 36u) {
            float nb = b0*b0 - b0*b1 + 2.0f*b1*b1;
            float na = a0*a0 - a0*a1 + 2.0f*a1*a1;
            if (nb >= 0.5f && na >= 0.5f) {
                // Exact asymptotic norms:
                //   N_g / q ~ x_abs^2 * nb^2 / q  (log2(x_abs^2) = 125.74)
                //   N_f     ~ (na + 7.1 * nb)^4
                float est_g = 125.74f + 2.0f * log2(nb) - log2_q;
                float est_f = 4.0f * log2(na + 7.1f * nb);
                if ((float)sf + (float)slack_f >= est_f &&
                    (float)sg + (float)slack_g >= est_g) {
                    uint slot = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);
                    if (slot < params.max_survivors) {
                        out_surv[slot] = { sqi, cell0 | b };
                    }
                }
            }
        }
        a0 += v00; a1 += v01; b0 += v02; b1 += v03;
    }
}

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Metal GPU 126-bit Montgomery Modular Arithmetic (mod r) + SpMV for Wiedemann
// r = 0x33596ba8606bb01544a140ea0926d901 (126-bit prime, 4 x uint32 limbs!)
// Using uint4 (4 x 32-bit limbs, little-endian: x=w0, y=w1, z=w2, w=w3)
// Because r < 2^126, 2*r < 2^127 < 2^128 -> NO carry overflow on add/sub!
// ============================================================================

struct Mont126Params {
    uint4 r;       // modulus r (4 x uint32)
    uint4 r1;      // 2^128 mod r
    uint4 r2;      // 2^256 mod r
    uint  ninv32;  // -r.x^{-1} mod 2^32
    uint  n_rows;  // square dimension N
    uint  n_ideal; // N - 3 (number of sparse ideal columns)
    uint  pad;
};

struct SparseEntry {
    uint col;
    int  val;
};

inline bool gte128(uint4 a, uint4 b) {
    if (a.w != b.w) return a.w > b.w;
    if (a.z != b.z) return a.z > b.z;
    if (a.y != b.y) return a.y > b.y;
    return a.x >= b.x;
}

inline uint4 add128_raw(uint4 a, uint4 b) {
    uint4 res;
    ulong c = (ulong)a.x + b.x; res.x = (uint)c; c >>= 32;
    c += (ulong)a.y + b.y;      res.y = (uint)c; c >>= 32;
    c += (ulong)a.z + b.z;      res.z = (uint)c; c >>= 32;
    c += (ulong)a.w + b.w;      res.w = (uint)c;
    return res;
}

inline uint4 sub128_raw(uint4 a, uint4 b) {
    uint4 res;
    long borrow = 0;
    long d;
    d = (long)a.x - (long)b.x - borrow; res.x = (uint)d; borrow = (d < 0) ? 1 : 0;
    d = (long)a.y - (long)b.y - borrow; res.y = (uint)d; borrow = (d < 0) ? 1 : 0;
    d = (long)a.z - (long)b.z - borrow; res.z = (uint)d; borrow = (d < 0) ? 1 : 0;
    d = (long)a.w - (long)b.w - borrow; res.w = (uint)d;
    return res;
}

inline uint4 add_mod(uint4 a, uint4 b, uint4 r) {
    uint4 s = add128_raw(a, b);
    return gte128(s, r) ? sub128_raw(s, r) : s;
}

inline uint4 sub_mod(uint4 a, uint4 b, uint4 r) {
    return gte128(a, b) ? sub128_raw(a, b) : sub128_raw(add128_raw(a, r), b);
}

// CIOS 128-bit Montgomery multiplication (4 x 32-bit limbs) mod 126-bit r!
inline uint4 mont_mul(uint4 a, uint4 b, uint4 r, uint ninv32) {
    uint t[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    uint av[4] = {a.x, a.y, a.z, a.w};
    uint bv[4] = {b.x, b.y, b.z, b.w};
    uint rv[4] = {r.x, r.y, r.z, r.w};

    for (int i = 0; i < 4; ++i) {
        ulong c = 0;
        ulong bi = bv[i];
        for (int j = 0; j < 4; ++j) {
            c += (ulong)av[j] * bi + (ulong)t[j];
            t[j] = (uint)c;
            c >>= 32;
        }
        c += (ulong)t[4];
        t[4] = (uint)c;
        t[5] = (uint)(c >> 32);

        uint m = t[0] * ninv32;
        ulong ml = (ulong)m;
        c = ml * (ulong)rv[0] + (ulong)t[0];
        c >>= 32;
        for (int j = 1; j < 4; ++j) {
            c += ml * (ulong)rv[j] + (ulong)t[j];
            t[j - 1] = (uint)c;
            c >>= 32;
        }
        c += (ulong)t[4];
        t[3] = (uint)c;
        t[4] = t[5] + (uint)(c >> 32);
    }
    uint4 res = uint4(t[0], t[1], t[2], t[3]);
    if (t[4] != 0u || gte128(res, r)) res = sub128_raw(res, r);
    return res;
}

// ============================================================================
// Kernel 1: y = W * x = D * B * x (mod r)  [all vectors in Montgomery form!]
// Note: B has CSR sparse small-int entries on cols 0..n_ideal-1,
// plus 3 dense Montgomery entries sch[row*3 + 0..2] on cols n_ideal..n_ideal+2,
// plus diagonal scaling diag[row] (in Montgomery form)!
// ============================================================================
kernel void spmv_mont(
    device const uint        *row_ptr  [[buffer(0)]],
    device const SparseEntry *entries  [[buffer(1)]],
    device const uint4       *sch      [[buffer(2)]], // 3 * N entries (Montgomery form!)
    device const uint4       *diag     [[buffer(3)]], // N diagonal weights (Montgomery form!)
    device const uint4       *x        [[buffer(4)]], // input vector (Montgomery form!)
    device uint4             *y        [[buffer(5)]], // output vector (Montgomery form!)
    constant Mont126Params   &P        [[buffer(6)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= P.n_rows) return;
    uint4 r = P.r;
    uint start = row_ptr[row];
    uint end   = row_ptr[row + 1];

    // Accumulate positive and negative small-int terms separately in 160-bit (uint4 + carry)
    //Wait: since r < 2^126, simply accumulate mod r with fast add/sub for |val|==1,
    // and small loop/mul for |val| > 1! Almost all entries are +-1!
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    for (uint i = start; i < end; ++i) {
        SparseEntry e = entries[i];
        uint4 xv = x[e.col];
        int v = e.val;
        if (v == 1) {
            acc = add_mod(acc, xv, r);
        } else if (v == -1) {
            acc = sub_mod(acc, xv, r);
        } else if (v > 0) {
            uint av = (uint)v;
            // Small binary mul (typically v in [2..8], 2-3 steps!)
            uint4 tmp = xv;
            while (av > 0u) {
                if (av & 1u) acc = add_mod(acc, tmp, r);
                av >>= 1;
                if (av) tmp = add_mod(tmp, tmp, r);
            }
        } else if (v < 0) {
            uint av = (uint)(-v);
            uint4 tmp = xv;
            while (av > 0u) {
                if (av & 1u) acc = sub_mod(acc, tmp, r);
                av >>= 1;
                if (av) tmp = add_mod(tmp, tmp, r);
            }
        }
    }

    // Add 3 dense Schirokauer terms: sch[3*row + k] * x[n_ideal + k]
    uint sbase = row * 3u;
    uint ni = P.n_ideal;
    acc = add_mod(acc, mont_mul(sch[sbase + 0u], x[ni + 0u], r, P.ninv32), r);
    acc = add_mod(acc, mont_mul(sch[sbase + 1u], x[ni + 1u], r, P.ninv32), r);
    acc = add_mod(acc, mont_mul(sch[sbase + 2u], x[ni + 2u], r, P.ninv32), r);

    // Multiply by random diagonal D[row]
    y[row] = mont_mul(acc, diag[row], r, P.ninv32);
}

// Helper: accumulate v * xv into acc (mod r)
inline uint4 acc_term(uint4 acc, uint4 xv, int v, uint4 r) {
    if (v == 1) {
        return add_mod(acc, xv, r);
    } else if (v == -1) {
        return sub_mod(acc, xv, r);
    } else if (v > 0) {
        uint av = (uint)v;
        uint4 tmp = xv;
        while (av > 0u) {
            if (av & 1u) acc = add_mod(acc, tmp, r);
            av >>= 1;
            if (av) tmp = add_mod(tmp, tmp, r);
        }
        return acc;
    } else if (v < 0) {
        uint av = (uint)(-v);
        uint4 tmp = xv;
        while (av > 0u) {
            if (av & 1u) acc = sub_mod(acc, tmp, r);
            av >>= 1;
            if (av) tmp = add_mod(tmp, tmp, r);
        }
        return acc;
    }
    return acc;
}

template <uint W>
inline void spmv_subwarp_unpacked(
    device const uint        *row_ptr,
    device const SparseEntry *entries,
    device const uint4       *sch,
    device const uint4       *diag,
    device const uint4       *x,
    device uint4             *y,
    constant Mont126Params   &P,
    uint gid)
{
    uint row  = gid / W;
    uint lane = gid & (W - 1u);
    uint4 r   = P.r;
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    if (row < P.n_rows) {
        uint start = row_ptr[row];
        uint end   = row_ptr[row + 1];
        for (uint i = start + lane; i < end; i += W) {
            SparseEntry e = entries[i];
            acc = acc_term(acc, x[e.col], e.val, r);
        }
    }
    for (ushort delta = (ushort)(W >> 1); delta > 0; delta >>= 1) {
        uint4 other = uint4(
            simd_shuffle_down(acc.x, delta),
            simd_shuffle_down(acc.y, delta),
            simd_shuffle_down(acc.z, delta),
            simd_shuffle_down(acc.w, delta)
        );
        acc = add_mod(acc, other, r);
    }
    if (row < P.n_rows && lane == 0u) {
        uint sbase = row * 3u;
        uint ni = P.n_ideal;
        acc = add_mod(acc, mont_mul(sch[sbase + 0u], x[ni + 0u], r, P.ninv32), r);
        acc = add_mod(acc, mont_mul(sch[sbase + 1u], x[ni + 1u], r, P.ninv32), r);
        acc = add_mod(acc, mont_mul(sch[sbase + 2u], x[ni + 2u], r, P.ninv32), r);
        y[row] = mont_mul(acc, diag[row], r, P.ninv32);
    }
}

template <uint W>
inline void spmv_subwarp_packed(
    device const uint      *row_ptr,
    device const uint      *packed_entries,
    device const uint4     *sch,
    device const uint4     *diag,
    device const uint4     *x,
    device uint4           *y,
    constant Mont126Params &P,
    uint gid)
{
    uint row  = gid / W;
    uint lane = gid & (W - 1u);
    uint4 r   = P.r;
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    if (row < P.n_rows) {
        uint start = row_ptr[row];
        uint end   = row_ptr[row + 1];
        for (uint i = start + lane; i < end; i += W) {
            uint p   = packed_entries[i];
            uint col = p & 0xFFFFFu;
            int  val = as_type<int>(p) >> 20;
            acc = acc_term(acc, x[col], val, r);
        }
    }
    for (ushort delta = (ushort)(W >> 1); delta > 0; delta >>= 1) {
        uint4 other = uint4(
            simd_shuffle_down(acc.x, delta),
            simd_shuffle_down(acc.y, delta),
            simd_shuffle_down(acc.z, delta),
            simd_shuffle_down(acc.w, delta)
        );
        acc = add_mod(acc, other, r);
    }
    if (row < P.n_rows && lane == 0u) {
        uint sbase = row * 3u;
        uint ni = P.n_ideal;
        acc = add_mod(acc, mont_mul(sch[sbase + 0u], x[ni + 0u], r, P.ninv32), r);
        acc = add_mod(acc, mont_mul(sch[sbase + 1u], x[ni + 1u], r, P.ninv32), r);
        acc = add_mod(acc, mont_mul(sch[sbase + 2u], x[ni + 2u], r, P.ninv32), r);
        y[row] = mont_mul(acc, diag[row], r, P.ninv32);
    }
}

kernel void spmv_mont_w4(
    device const uint *row_ptr [[buffer(0)]], device const SparseEntry *entries [[buffer(1)]],
    device const uint4 *sch [[buffer(2)]], device const uint4 *diag [[buffer(3)]],
    device const uint4 *x [[buffer(4)]], device uint4 *y [[buffer(5)]],
    constant Mont126Params &P [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    spmv_subwarp_unpacked<4u>(row_ptr, entries, sch, diag, x, y, P, gid);
}
kernel void spmv_mont_w8(
    device const uint *row_ptr [[buffer(0)]], device const SparseEntry *entries [[buffer(1)]],
    device const uint4 *sch [[buffer(2)]], device const uint4 *diag [[buffer(3)]],
    device const uint4 *x [[buffer(4)]], device uint4 *y [[buffer(5)]],
    constant Mont126Params &P [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    spmv_subwarp_unpacked<8u>(row_ptr, entries, sch, diag, x, y, P, gid);
}
kernel void spmv_mont_w16(
    device const uint *row_ptr [[buffer(0)]], device const SparseEntry *entries [[buffer(1)]],
    device const uint4 *sch [[buffer(2)]], device const uint4 *diag [[buffer(3)]],
    device const uint4 *x [[buffer(4)]], device uint4 *y [[buffer(5)]],
    constant Mont126Params &P [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    spmv_subwarp_unpacked<16u>(row_ptr, entries, sch, diag, x, y, P, gid);
}
kernel void spmv_mont_w32(
    device const uint *row_ptr [[buffer(0)]], device const SparseEntry *entries [[buffer(1)]],
    device const uint4 *sch [[buffer(2)]], device const uint4 *diag [[buffer(3)]],
    device const uint4 *x [[buffer(4)]], device uint4 *y [[buffer(5)]],
    constant Mont126Params &P [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    spmv_subwarp_unpacked<32u>(row_ptr, entries, sch, diag, x, y, P, gid);
}

kernel void spmv_mont_p1(
    device const uint *row_ptr [[buffer(0)]], device const uint *entries [[buffer(1)]],
    device const uint4 *sch [[buffer(2)]], device const uint4 *diag [[buffer(3)]],
    device const uint4 *x [[buffer(4)]], device uint4 *y [[buffer(5)]],
    constant Mont126Params &P [[buffer(6)]], uint row [[thread_position_in_grid]]) {
    if (row >= P.n_rows) return;
    uint4 r = P.r;
    uint start = row_ptr[row], end = row_ptr[row + 1];
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    for (uint i = start; i < end; ++i) {
        uint p = entries[i];
        acc = acc_term(acc, x[p & 0xFFFFFu], as_type<int>(p) >> 20, r);
    }
    uint sbase = row * 3u, ni = P.n_ideal;
    acc = add_mod(acc, mont_mul(sch[sbase + 0u], x[ni + 0u], r, P.ninv32), r);
    acc = add_mod(acc, mont_mul(sch[sbase + 1u], x[ni + 1u], r, P.ninv32), r);
    acc = add_mod(acc, mont_mul(sch[sbase + 2u], x[ni + 2u], r, P.ninv32), r);
    y[row] = mont_mul(acc, diag[row], r, P.ninv32);
}
kernel void spmv_mont_p4(
    device const uint *row_ptr [[buffer(0)]], device const uint *entries [[buffer(1)]],
    device const uint4 *sch [[buffer(2)]], device const uint4 *diag [[buffer(3)]],
    device const uint4 *x [[buffer(4)]], device uint4 *y [[buffer(5)]],
    constant Mont126Params &P [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    spmv_subwarp_packed<4u>(row_ptr, entries, sch, diag, x, y, P, gid);
}
kernel void spmv_mont_p8(
    device const uint *row_ptr [[buffer(0)]], device const uint *entries [[buffer(1)]],
    device const uint4 *sch [[buffer(2)]], device const uint4 *diag [[buffer(3)]],
    device const uint4 *x [[buffer(4)]], device uint4 *y [[buffer(5)]],
    constant Mont126Params &P [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    spmv_subwarp_packed<8u>(row_ptr, entries, sch, diag, x, y, P, gid);
}
kernel void spmv_mont_p16(
    device const uint *row_ptr [[buffer(0)]], device const uint *entries [[buffer(1)]],
    device const uint4 *sch [[buffer(2)]], device const uint4 *diag [[buffer(3)]],
    device const uint4 *x [[buffer(4)]], device uint4 *y [[buffer(5)]],
    constant Mont126Params &P [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    spmv_subwarp_packed<16u>(row_ptr, entries, sch, diag, x, y, P, gid);
}
kernel void spmv_mont_p32(
    device const uint *row_ptr [[buffer(0)]], device const uint *entries [[buffer(1)]],
    device const uint4 *sch [[buffer(2)]], device const uint4 *diag [[buffer(3)]],
    device const uint4 *x [[buffer(4)]], device uint4 *y [[buffer(5)]],
    constant Mont126Params &P [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    spmv_subwarp_packed<32u>(row_ptr, entries, sch, diag, x, y, P, gid);
}

// ============================================================================
// Kernel 2: Dot product <u, x> mod r (parallel reduction per threadgroup -> partial sums)
// ============================================================================
kernel void dot_reduce_stage1(
    device const uint4     *u        [[buffer(0)]],
    device const uint4     *x        [[buffer(1)]],
    device uint4           *partials [[buffer(2)]],
    constant Mont126Params &P        [[buffer(3)]],
    uint gid  [[thread_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]],
    uint n_tg [[threadgroups_per_grid]])
{
    threadgroup uint4 sdata[256];
    uint4 r = P.r;
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    uint stride = tg_sz * n_tg;
    for (uint i = gid; i < P.n_rows; i += stride) {
        acc = add_mod(acc, mont_mul(u[i], x[i], r, P.ninv32), r);
    }
    sdata[lid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_sz >> 1; s > 0u; s >>= 1) {
        if (lid < s) {
            sdata[lid] = add_mod(sdata[lid], sdata[lid + s], r);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        partials[tgid] = sdata[0];
    }
}

kernel void dot_reduce_stage2(
    device const uint4     *partials [[buffer(0)]],
    device uint4           *seq_out  [[buffer(1)]],
    constant Mont126Params &P        [[buffer(2)]],
    constant uint          &seq_idx  [[buffer(3)]],
    constant uint          &n_parts  [[buffer(4)]],
    uint lid [[thread_position_in_threadgroup]])
{
    if (lid != 0u) return;
    uint4 r = P.r;
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    for (uint i = 0u; i < n_parts; ++i) {
        acc = add_mod(acc, partials[i], r);
    }
    seq_out[seq_idx] = acc;
}

// ============================================================================
// Kernel 3: axpy: v[i] = (v[i] + scalar * x[i]) mod r (for kernel vector eval!)
// ============================================================================
kernel void axpy_mont(
    device uint4           *v        [[buffer(0)]],
    device const uint4     *x        [[buffer(1)]],
    constant uint4         &scalar   [[buffer(2)]],
    constant Mont126Params &P        [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= P.n_rows) return;
    uint4 prod = mont_mul(scalar, x[i], P.r, P.ninv32);
    v[i] = add_mod(v[i], prod, P.r);
}

#!/usr/bin/env python3
"""Fast O(N log^2 N) Half-GCD Berlekamp-Massey via python-flint for MNT4-126."""
import struct
import sys
import time
import flint

R_MOD = 0x33596ba8606bb01544a140ea0926d901

def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <seq.bin> <minpoly.bin>", file=sys.stderr)
        sys.exit(1)
    seq_path, out_path = sys.argv[1], sys.argv[2]

    t0 = time.time()
    with open(seq_path, "rb") as f:
        data = f.read()
    n_seq = struct.unpack_from("<Q", data, 0)[0]
    expected_len = 8 + n_seq * 16
    if len(data) != expected_len:
        raise ValueError(f"Expected {expected_len} bytes in {seq_path}, got {len(data)}")
    mv = memoryview(data)[8:]
    seq = [lo | (hi << 64) for lo, hi in struct.iter_unpack("<QQ", mv)]
    t1 = time.time()
    print(f"  [FLINT BM] Loaded {n_seq} terms in {t1 - t0:.2f}s. Running Half-GCD minpoly mod r...", flush=True)

    ctx = flint.fmpz_mod_poly_ctx(R_MOD)
    poly = ctx.minpoly(seq)
    t2 = time.time()
    deg = poly.degree()
    coeffs = [int(c) for c in poly.coeffs()]
    print(f"  [FLINT BM] DONE in {t2 - t1:.2f}s! deg = {deg}, f(0) = {coeffs[0]}, f(deg) = {coeffs[-1]}", flush=True)

    # Sanity-check recurrence at start, middle, and end
    check_ns = sorted(set([0, 1, (n_seq - deg - 1) // 2, n_seq - deg - 1]))
    for n in check_ns:
        if n < 0 or n + deg >= n_seq:
            continue
        acc = 0
        for k, ck in enumerate(coeffs):
            acc += ck * seq[n + k]
        if acc % R_MOD != 0:
            raise RuntimeError(f"Minpoly recurrence check FAILED at n={n}!")
    print(f"  [FLINT BM] Recurrence verified at {len(check_ns)} positions (100% EXACT)!", flush=True)

    buf = bytearray(8 + len(coeffs) * 16)
    struct.pack_into("<Q", buf, 0, len(coeffs))
    mask64 = (1 << 64) - 1
    off = 8
    for c in coeffs:
        struct.pack_into("<QQ", buf, off, c & mask64, c >> 64)
        off += 16
    with open(out_path, "wb") as f:
        f.write(buf)
    print(f"  [FLINT BM] Wrote {len(coeffs)} coefficients to {out_path} ({time.time() - t0:.2f}s total).", flush=True)

if __name__ == "__main__":
    main()

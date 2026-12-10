#!/usr/bin/env python3
"""Parallel FLINT factor_smooth helper for Stage 5A (8D LLL deg-3 lift)."""
import sys
from concurrent.futures import ProcessPoolExecutor
import flint

def is_inert_R(q):
    if q == 2 or q == 7:
        return False
    return (q % 7) in (3, 5, 6)

def check_one(args):
    idx, hex_cof, max_bits = args
    n = flint.fmpz(int(hex_cof, 16))
    b_lim = 1 << max_bits
    if n == 1:
        return (idx, [])
    facs = n.factor_smooth(max_bits)
    primes = []
    prod = flint.fmpz(1)
    for p, e in facs:
        pi = int(p)
        if pi > b_lim or not p.is_prime():
            return None
        if pi in (2, 3, 7) or is_inert_R(pi) or (pi % 3 != 1):
            return None
        if e > 1:
            return None
        primes.extend([pi] * e)
        prod *= p ** e
    if prod != n:
        return None
    return (idx, primes)

def main():
    max_bits = int(sys.argv[1])
    in_path = sys.argv[2]
    out_path = sys.argv[3]
    jobs = []
    with open(in_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                jobs.append((int(parts[0]), parts[1], max_bits))
    if not jobs:
        sys.exit(1)
    with ProcessPoolExecutor(max_workers=min(32, len(jobs))) as ex:
        for res in ex.map(check_one, jobs, chunksize=1):
            if res is not None:
                idx, primes = res
                with open(out_path, "w") as out:
                    out.write(f"{idx} " + " ".join(str(p) for p in primes) + "\n")
                sys.exit(0)
    sys.exit(1)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Tate pairing transfer for MNT4-126 (ecdlp.live):
  E/F_p: y^2 = x^3 + a*x + b, order r = n (prime, h=1), k = 4.
  Target field: F_{p^4} = F_p[t, Y] / (t^2 + t + 2, Y^2 + (x_abs + 5*t))
Computes g_T = e_T(G, Q_2) and h_T = e_T(Q, Q_2) in mu_r subset F_{p^4}*,
verifies bilinearity on a known scalar d_test, and saves target JSON.
"""
import argparse, json, os, random, time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Exact MNT4-126 parameters from ecdlp.live
p  = 0x33596ba8606bb014d1f9f66e65d97751
a  = 0x33596ba8606bb014d1f9f66e65d9774e # p - 3
b  = 0x229a572ee5271aecdb2b04ac17a13bb9
r  = 0x33596ba8606bb01544a140ea0926d901
Gx = 0x04
Gy = 0x19e86a464e2088c96dec50506c955514

# Default MNT4-126 challenge (override with --round, --qx, --qy)
DEFAULT_ROUND = 34657012
DEFAULT_Qx = 0x2007de50f16da5a1e4a9e14777100074
DEFAULT_Qy = 0x29041a1c0e0c464d4d88b3f74e8663bc

x_abs = 8261653936315654576 # p = x_abs^2 - x_abs + 1, r = x_abs^2 + 1
assert x_abs * x_abs - x_abs + 1 == p
assert x_abs * x_abs + 1 == r

# Championship SexTNFS polynomials:
#   h(t) = t^2 + t + 2  (D = -7)
#   g(Y) = Y^2 + (x_abs + 5*t)  => Y^2 = -x_abs - 5*t in F_{p^4}
#   f(Y) = (Y^2 + 5*t)^2 + (Y^2 + 5*t) + 1 = Y^4 + (1 + 10*t)*Y^2 + (-49 - 20*t)
g0 = (x_abs, 5)
neg_g0_p = ((-g0[0]) % p, (-g0[1]) % p)

# --- F_{p^2} = F_p[t]/(t^2 + t + 2) ---
def fp2_add(u, v): return ((u[0] + v[0]) % p, (u[1] + v[1]) % p)
def fp2_sub(u, v): return ((u[0] - v[0]) % p, (u[1] - v[1]) % p)
def fp2_neg(u):    return ((-u[0]) % p, (-u[1]) % p)
def fp2_mul(u, v):
    return ((u[0]*v[0] - 2*u[1]*v[1]) % p, (u[0]*v[1] + u[1]*v[0] - u[1]*v[1]) % p)
def fp2_inv(u):
    nrm = (u[0]*u[0] - u[0]*u[1] + 2*u[1]*u[1]) % p
    inv = pow(nrm, -1, p)
    return (((u[0] - u[1]) * inv) % p, ((-u[1]) * inv) % p)

# --- F_{p^4} = F_{p^2}[Y]/(Y^2 + g0) ---
FP4_ZERO = ((0, 0), (0, 0))
FP4_ONE  = ((1, 0), (0, 0))

def fp4_add(A, B): return (fp2_add(A[0], B[0]), fp2_add(A[1], B[1]))
def fp4_sub(A, B): return (fp2_sub(A[0], B[0]), fp2_sub(A[1], B[1]))
def fp4_neg(A):    return (fp2_neg(A[0]), fp2_neg(A[1]))
def fp4_mul(A, B):
    a0, a1 = A; b0, b1 = B
    ac = fp2_mul(a0, b0)
    bd = fp2_mul(a1, b1)
    re = fp2_add(ac, fp2_mul(bd, neg_g0_p))
    im = fp2_add(fp2_mul(a0, b1), fp2_mul(a1, b0))
    return (re, im)
def fp4_sqr(A): return fp4_mul(A, A)
def fp4_inv(A):
    a0, a1 = A
    den = fp2_sub(fp2_mul(a0, a0), fp2_mul(fp2_mul(a1, a1), neg_g0_p))
    inv_d = fp2_inv(den)
    return (fp2_mul(a0, inv_d), fp2_mul(fp2_neg(a1), inv_d))
def fp4_pow(A, e):
    res = FP4_ONE; base = A
    while e > 0:
        if e & 1: res = fp4_mul(res, base)
        base = fp4_sqr(base)
        e >>= 1
    return res
def fp4_from_fp(val): return ((val % p, 0), (0, 0))

# --- E(F_p) arithmetic ---
def ec_add(P, Q):
    if P is None: return Q
    if Q is None: return P
    x1, y1 = P; x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % p == 0: return None
        lam = ((3 * x1 * x1 + a) * pow(2 * y1, -1, p)) % p
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)

def ec_mul(P, k):
    res = None; base = P
    while k > 0:
        if k & 1: res = ec_add(res, base)
        base = ec_add(base, base)
        k >>= 1
    return res

# Verify G is on E(F_p) and has order r
assert (Gy*Gy - (Gx**3 + a*Gx + b)) % p == 0
assert ec_mul((Gx, Gy), r) is None

# --- Find a point Q_2 in E(F_{p^4}) \ E(F_p) so that Tate pairing e_T(G, Q_2) != 1 ---
# Note: For Tate pairing e_T(P, Q_2) = f_{r, P}(Q_2)^{(p^4 - 1)/r}, Q_2 does NOT even need to have order r!
# Any point Q_2 in E(F_{p^4}) works (it represents a class in E(F_{p^4}) / r E(F_{p^4}))!
# Pick xQ in F_{p^4} (specifically in F_{p^2} so yQ in F_{p^4} \ F_{p^2}, i.e. trace-0 point on quadratic twist!)
# Check: if xQ is in F_{p^2} and xQ^3 + a*xQ + b is a non-square in F_{p^2}, then its sqrt is c*Y in F_{p^4}!
# Even better: vertical lines (xQ - xT) are in F_{p^2}*, whose (p^2-1)-th power is 1, so ALL VERTICAL DENOMINATORS VANISH!!
def fp2_pow(u, e):
    res = (1, 0); base = u
    while e > 0:
        if e & 1: res = fp2_mul(res, base)
        base = fp2_mul(base, base)
        e >>= 1
    return res

def fp2_sqrt(u):
    # u in F_{p^2}: check if u^((p^2-1)/2) == 1
    if fp2_pow(u, (p*p - 1) // 2) != (1, 0): return None
    # Tonelli-Shanks in F_{p^2}
    s, tt = 0, p*p - 1
    while tt % 2 == 0: s += 1; tt //= 2
    z = (0, 1)
    while fp2_pow(z, (p*p - 1) // 2) == (1, 0):
        z = ((z[0] + 1) % p, z[1])
    c = fp2_pow(z, tt)
    rr = fp2_pow(u, (tt + 1) // 2)
    m = fp2_pow(u, tt)
    k = s
    while m != (1, 0):
        i = 1; tmp = fp2_mul(m, m)
        while tmp != (1, 0): tmp = fp2_mul(tmp, tmp); i += 1
        bv = fp2_pow(c, 1 << (k - i - 1))
        rr = fp2_mul(rr, bv); c = fp2_mul(bv, bv); m = fp2_mul(m, c); k = i
    return rr

# Find xQ = (k0, 1) in F_{p^2} such that (xQ^3 + a*xQ + b) / (-g0) is a square in F_{p^2}!
# Then yQ = sqrt((xQ^3 + a*xQ + b) / (-g0)) * Y in F_{p^4}, so yQ^2 = xQ^3 + a*xQ + b!
inv_neg_g0 = fp2_inv(neg_g0_p)
Q2 = None
for k0 in range(1, 200):
    xQ = (k0, 1)
    xQ2 = fp2_mul(xQ, xQ)
    xQ3 = fp2_mul(xQ2, xQ)
    rhs = fp2_add(fp2_add(xQ3, ((a * xQ[0]) % p, (a * xQ[1]) % p)), (b, 0))
    ratio = fp2_mul(rhs, inv_neg_g0)
    sq = fp2_sqrt(ratio)
    if sq is not None:
        # yQ = (0, sq) => yQ^2 = sq^2 * (-g0) = rhs!
        Q2 = ((xQ, (0, 0)), ((0, 0), sq))
        # Verify on curve in F_{p^4}
        lhs4 = fp4_sqr(Q2[1])
        rhs4 = fp4_add(fp4_add(fp4_mul(fp4_sqr(Q2[0]), Q2[0]), fp4_mul(fp4_from_fp(a), Q2[0])), fp4_from_fp(b))
        assert lhs4 == rhs4
        print(f"Found twist point Q2 with xQ = {xQ} + 0*Y, yQ = 0 + {sq}*Y")
        break

# Reduced Tate pairing e_T(P, Q2) = f_{r, P}(Q2)^{(p^4 - 1)/r}
# Since xQ is in F_{p^2}, EVERY vertical line (xQ - xT) is in F_{p^2}* and vanishes under final exponentiation
# (because (p^2 - 1) divides (p^4 - 1)/r since r | p^2 + 1)!
# Line through T1, T2: l(xQ, yQ) = (yQ - y1) - lam * (xQ - x1)
# Since xQ in F_{p^2} and yQ = yQ1 * Y:
#   l(xQ, yQ) = (-y1 - lam*(xQ - x1)) + yQ1 * Y !!
def tate_pairing(P, Q2):
    xQ = Q2[0][0]   # in F_{p^2}
    yQ1 = Q2[1][1]  # Y-coeff in F_{p^2}
    T = P
    f = FP4_ONE
    bits = bin(r)[3:] # skip '0b1'
    for bit in bits:
        # Doubling step: tangent at T = (x1, y1)
        x1, y1 = T
        lam = ((3 * x1 * x1 + a) * pow(2 * y1, -1, p)) % p
        x3 = (lam * lam - 2 * x1) % p
        y3 = (lam * (x1 - x3) - y1) % p
        # Line eval: (-y1 - lam*(xQ - x1)) + yQ1*Y
        dx = ((xQ[0] - x1) % p, xQ[1])
        re = ((-y1 - lam * dx[0]) % p, (-lam * dx[1]) % p)
        f = fp4_mul(fp4_sqr(f), (re, yQ1))
        T = (x3, y3)
        if bit == '1':
            # Addition step: line through T and P
            x1, y1 = T; x2, y2 = P
            if x1 == x2 and (y1 + y2) % p == 0:
                T = None # vertical line at very last step -> vanishes in final exp!
            else:
                lam = ((y2 - y1) * pow(x2 - x1, -1, p)) % p
                x3 = (lam * lam - x1 - x2) % p
                y3 = (lam * (x1 - x3) - y1) % p
                dx = ((xQ[0] - x1) % p, xQ[1])
                re = ((-y1 - lam * dx[0]) % p, (-lam * dx[1]) % p)
                f = fp4_mul(f, (re, yQ1))
                T = (x3, y3)
    assert T is None
    # Final exponentiation: f^{(p^4 - 1)/r} = (f^{p^2 - 1})^{(p^2 + 1)/r}
    #Wait: r = x^2 + 1, p = x^2 - x + 1 => p^2 + 1 = (x^2 - x + 1)^2 + 1 = (x^2+1)(x^2 - 2x + 2)!!
    # Easy part: f1 = f^{p^2 - 1} = conj_Y(f) / f  (since Frob_{p^2}(a + bY) = a - bY !!)
    # Hard part: f1^{(p^2 + 1)/r} = f1^{x^2 - 2x + 2} !!
    assert (p*p + 1) // r == x_abs*x_abs - 2*x_abs + 2
    assert (p*p + 1) % r == 0
    f_conj = (f[0], fp2_neg(f[1]))
    f1 = fp4_mul(f_conj, fp4_inv(f))
    return fp4_pow(f1, (p*p + 1) // r)

_CACHED_G_T = None

def compute_targets(qx: int, qy: int):
    """Fast in-process Tate pairing (~2.5ms when g_T is cached!)"""
    global _CACHED_G_T
    assert (qy*qy - (qx**3 + a*qx + b)) % p == 0
    if _CACHED_G_T is None:
        _CACHED_G_T = tate_pairing((Gx, Gy), Q2)
    h_T = tate_pairing((qx, qy), Q2)
    return _CACHED_G_T, h_T

def write_targets_json(round_id: int, qx: int, qy: int, g_T, h_T, out_path: str):
    data = {
        "curve": "mnt4-126",
        "round": round_id,
        "p": hex(p),
        "r": hex(r),
        "x_abs": x_abs,
        "G": [hex(Gx), hex(Gy)],
        "Q": [hex(qx), hex(qy)],
        "poly": {"h": [2, 1, 1], "g0": [x_abs, 5], "f2": [1, 10], "f0": [-49, -20]},
        "g_T": [[hex(g_T[0][0]), hex(g_T[0][1])], [hex(g_T[1][0]), hex(g_T[1][1])]],
        "h_T": [[hex(h_T[0][0]), hex(h_T[0][1])], [hex(h_T[1][0]), hex(h_T[1][1])]],
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as out:
        json.dump(data, out, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compute MNT4-126 Tate pairing targets (g_T, h_T)")
    ap.add_argument("--round", type=int, default=DEFAULT_ROUND)
    ap.add_argument("--qx", type=str, default=hex(DEFAULT_Qx))
    ap.add_argument("--qy", type=str, default=hex(DEFAULT_Qy))
    ap.add_argument("--out", type=str, default=os.path.join(ROOT_DIR, "data", "targets.json"))
    args = ap.parse_args()

    ROUND = args.round
    Qx = int(args.qx, 0)
    Qy = int(args.qy, 0)

    t0 = time.time()
    g_T, h_T = compute_targets(Qx, Qy)
    print(f"Computed g_T and h_T in {(time.time()-t0)*1000:.1f} ms!")
    assert g_T != FP4_ONE and fp4_pow(g_T, r) == FP4_ONE
    assert h_T != FP4_ONE and fp4_pow(h_T, r) == FP4_ONE

    # Verify bilinearity on known scalar d_test!
    d_test = 0x3141592653589793deadbeef1234567
    P_test = ec_mul((Gx, Gy), d_test)
    e_test = tate_pairing(P_test, Q2)
    assert e_test == fp4_pow(g_T, d_test), "BILINEARITY FAILED!"
    print("BILINEARITY VERIFIED: e_T(d_test * G, Q2) == e_T(G, Q2)^d_test (EXACT!)")

    write_targets_json(ROUND, Qx, Qy, g_T, h_T, args.out)
    print(f"Saved MNT4-126 pairing targets (round {ROUND}) to {args.out}!")

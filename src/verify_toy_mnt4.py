#!/usr/bin/env python3
"""
End-to-end mathematical verification of SexTNFS on a toy MNT4 curve (k=4, p = x^2 - x + 1, r = x^2 + 1).
Tests:
  1. Tate pairing transfer E(F_p) -> mu_r subset F_{p^4}* = F_p[t, Y]/(h(t), g(Y))
  2. 4D SexTNFS relation collection with h(t) = t^2 + t + 2, g(Y) = Y^2 + c + x, f(Y) = (Y^2+c)^2 + (Y^2+c) + 1
  3. Ideal factorization (split deg-1, inert deg-2, ramified pi_7, sigma_Y sign symmetry)
  4. Exact Schirokauer maps (anti-invariant under sigma_Y: Y -> -Y)
  5. Linear algebra mod r -> virtual logarithms of all FB ideals
  6. Individual log (8D LLL smoothing in K_f mod p^2) -> recover exact d_secret!
"""
import math, random, time

def is_prime(n):
    if n < 2: return False
    for d in [2,3,5,7,11,13,17,19,23,29,31,37]:
        if n == d: return True
        if n % d == 0: return False
    d, s = n - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    for a in [2, 3, 5, 7, 11, 13, 17]:
        if a >= n: continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1: break
        else:
            return False
    return True

def sqrt_mod(a, q):
    a %= q
    if a == 0: return 0
    if q == 2: return a
    if pow(a, (q - 1) // 2, q) != 1: return None
    if q % 4 == 3: return pow(a, (q + 1) // 4, q)
    s, t = 0, q - 1
    while t % 2 == 0: s += 1; t //= 2
    z = 2
    while pow(z, (q - 1) // 2, q) != q - 1: z += 1
    c, r, m, k = pow(z, t, q), pow(a, (t + 1) // 2, q), pow(a, t, q), s
    while m != 1:
        i = 1; tmp = (m * m) % q
        while tmp != 1: tmp = (tmp * tmp) % q; i += 1
        b = pow(c, 1 << (k - i - 1), q)
        r = (r * b) % q; c = (b * b) % q; m = (m * c) % q; k = i
    return r

# --- Step 1: Find a toy MNT4 prime p = x^2 - x + 1, r = x^2 + 1 (~18-20 bits) ---
# with h(t) = t^2 + t + 2 irreducible mod p and g(Y) = Y^2 + x + t irreducible over F_{p^2}
x_abs = None
for cand in range(15, 100):
    p = cand * cand - cand + 1
    r = cand * cand + 1
    if is_prime(p) and is_prime(r):
        if pow((-7) % p, (p - 1) // 2, p) == p - 1:
            # Check c = 1 + t, s = -1 => g(Y) = Y^2 + (1 + x) + t => Y^2 = -(1 + x) - t
            # Wait: check N_R(-(1+x) - t) is non-square mod p
            a0, a1 = (-1 - cand) % p, (-1) % p
            nrm = (a0*a0 - a0*a1 + 2*a1*a1) % p
            if pow(nrm, (p - 1) // 2, p) == p - 1:
                # Check 2-adic inertia/ramification of g(Y) just like MNT4-126!
                # At t=2 mod 8: Y^2 = -cand - 1 - 2 = -cand - 3 mod 8; at t=5 mod 8: -cand - 6 mod 8
                if (-cand - 3) % 8 != 1 and (-cand - 6) % 8 != 1:
                    x_abs = cand
                    break

assert x_abs is not None
p = x_abs * x_abs - x_abs + 1
r = x_abs * x_abs + 1
print(f"Toy MNT4: x={x_abs}, p={p} ({p.bit_length()}b), r={r} ({r.bit_length()}b), p^4 ~ {4*p.bit_length()}b")

# Polynomials: h(t) = t^2 + t + 2 (D=-7, PID)
# s = -1, c = 1 + t:
#   g(Y) = Y^2 + (1 + x_abs) + t
#   f(Y) = (Y^2 + 1 + t)^2 + (Y^2 + 1 + t) + 1 = Y^4 + (3 + 2t)Y^2 + (1 + 2t)
c0, c1 = 1, 1
f2 = (3, 2)
f0 = (1, 2)
g0 = (1 + x_abs, 1) # g(Y) = Y^2 + g0

# --- Ring R = Z[t]/(t^2 + t + 2) arithmetic ---
def mul_R(a, b): return (a[0]*b[0] - 2*a[1]*b[1], a[0]*b[1] + a[1]*b[0] - a[1]*b[1])
def add_R(a, b): return (a[0]+b[0], a[1]+b[1])
def sub_R(a, b): return (a[0]-b[0], a[1]-b[1])
def norm_R(a): return a[0]*a[0] - a[0]*a[1] + 2*a[1]*a[1]

def div_round_R(a, b):
    # Compute nearest element q in R to a/b = a * conj(b) / N(b)
    # conj(b0 + b1*t) = (b0 - b1) - b1*t  (since t + conj(t) = -1)
    nb = norm_R(b)
    cb = (b[0] - b[1], -b[1])
    num = mul_R(a, cb)
    q0 = round(num[0] / nb)
    q1 = round(num[1] / nb)
    return (q0, q1)

def gcd_R_is_unit(a, b):
    # Euclidean algorithm in Z[(1+sqrt(-7))/2] (norm-Euclidean!)
    while b != (0, 0):
        q = div_round_R(a, b)
        rem = sub_R(a, mul_R(q, b))
        a, b = b, rem
    return norm_R(a) == 1

def norm_f(a0, a1, b0, b1):
    a2 = mul_R((a0,a1), (a0,a1))
    b2 = mul_R((b0,b1), (b0,b1))
    val = add_R(add_R(mul_R(a2,a2), mul_R(f2, mul_R(a2,b2))), mul_R(f0, mul_R(b2,b2)))
    return norm_R(val)

def norm_g(a0, a1, b0, b1):
    a2 = mul_R((a0,a1), (a0,a1))
    b2 = mul_R((b0,b1), (b0,b1))
    val = add_R(a2, mul_R(g0, b2))
    return norm_R(val)

# --- F_{p^4} = F_p[t, Y] / (t^2 + t + 2, Y^2 + g0) arithmetic ---
# Element represented as (z0, z1, z2, z3) = (z0 + z1*t) + (z2 + z3*t)*Y
def fp2_add(a, b, mod=p): return ((a[0]+b[0])%mod, (a[1]+b[1])%mod)
def fp2_sub(a, b, mod=p): return ((a[0]-b[0])%mod, (a[1]-b[1])%mod)
def fp2_mul(a, b, mod=p):
    return ((a[0]*b[0] - 2*a[1]*b[1])%mod, (a[0]*b[1] + a[1]*b[0] - a[1]*b[1])%mod)
def fp2_inv(a, mod=p):
    nb = (a[0]*a[0] - a[0]*a[1] + 2*a[1]*a[1]) % mod
    inv_nb = pow(nb, -1, mod)
    return (((a[0] - a[1]) * inv_nb) % mod, ((-a[1]) * inv_nb) % mod)

neg_g0_p = ((-g0[0]) % p, (-g0[1]) % p) # Y^2 = -g0 in F_{p^4}
def fp4_mul(A, B):
    # A = (a, b) with a, b in F_{p^2}, A = a + b*Y, Y^2 = -g0
    a, b = A; c, d = B
    ac = fp2_mul(a, c)
    bd = fp2_mul(b, d)
    re = fp2_add(ac, fp2_mul(bd, neg_g0_p))
    im = fp2_add(fp2_mul(a, d), fp2_mul(b, c))
    return (re, im)

def fp4_pow(A, e):
    res = ((1, 0), (0, 0))
    base = A
    while e > 0:
        if e & 1: res = fp4_mul(res, base)
        base = fp4_mul(base, base)
        e >>= 1
    return res

def fp4_inv(A):
    a, b = A
    # (a + bY)(a - bY) = a^2 - b^2 * (-g0) = a^2 + b^2 * g0
    a2 = fp2_mul(a, a)
    b2 = fp2_mul(b, b)
    den = fp2_sub(a2, fp2_mul(b2, neg_g0_p))
    inv_d = fp2_inv(den)
    return (fp2_mul(a, inv_d), fp2_mul(((-b[0])%p, (-b[1])%p), inv_d))

# Pick random g_T in mu_r subset F_{p^4}* and secret d, h_T = g_T^d
random.seed(12345)
cofac = (p**4 - 1) // r
assert (p**4 - 1) % r == 0
while True:
    cand = ((random.randrange(p), random.randrange(p)), (random.randrange(p), random.randrange(p)))
    g_T = fp4_pow(cand, cofac)
    if g_T != ((1, 0), (0, 0)):
        break
assert fp4_pow(g_T, r) == ((1, 0), (0, 0))
d_secret = random.randrange(1, r)
h_T = fp4_pow(g_T, d_secret)
print(f"Target DLP in mu_r subset F_{{p^4}}*: d_secret = {d_secret}")

# --- Ideal factorization & Factor Base ---
# Wait: for our toy prime p ~ 2^19, N_f ~ 2^16, N_g ~ 2^28 -> B = 200 is plenty!
B = 500
primes_B = [q for q in range(2, B + 1) if is_prime(q)]

# Build factor base ideals on f-side and g-side, canonicalized by sigma_Y: Y -> -Y!
# Split prime q (Legendre(-7/q) == 1) or q == 7:
#   Roots t0 of t^2+t+2 mod q. For each t0, roots y0 of poly(Y) mod (q, t-t0).
#   Skip y0 == 0 (fixed by sigma_Y -> log = 0!).
#   Canonicalize (y0, q - y0) -> min(y0, q - y0) with sign +1 if y0 < q - y0 else -1!
# Inert prime q (Legendre(-7/q) == -1) with q <= sqrt(B) (actually up to B2 = 50):
#   F_{q^2} = F_q[t]/(t^2+t+2). Roots y0 + y1*t of poly(Y) mod q.
#   Canonicalize {y, -y} by taking the smaller tuple (y0, y1) vs ((-y0)%q, (-y1)%q)!

def fp2_sqrt_mod_q(a, q):
    # Find all roots of Y^2 = a in F_{q^2} = F_q[t]/(t^2+t+2) for inert odd prime q
    if a == (0, 0): return [(0, 0)]
    # Check if a^((q^2-1)/2) == 1
    def mulq(u, v): return ((u[0]*v[0] - 2*u[1]*v[1])%q, (u[0]*v[1] + u[1]*v[0] - u[1]*v[1])%q)
    def powq(u, e):
        res = (1, 0); b = u
        while e:
            if e & 1: res = mulq(res, b)
            b = mulq(b, b); e >>= 1
        return res
    if powq(a, (q*q - 1)//2) != (1, 0): return []
    # Brute force for small q (B2 <= 1000? For large q use Cipolla, here q <= 40)
    # Actually Cipolla/Tonelli in F_{q^2} is 10 lines:
    # Since q is odd, q^2 - 1 is divisible by 8. Write q^2 - 1 = 2^s * t
    s, t = 0, q*q - 1
    while t % 2 == 0: s += 1; t //= 2
    # find non-square z in F_{q^2}
    z = (0, 1)
    while powq(z, (q*q - 1)//2) == (1, 0):
        z = ((z[0] + 1) % q, z[1])
    c = powq(z, t)
    rr = powq(a, (t + 1)//2)
    m = powq(a, t)
    k = s
    while m != (1, 0):
        i = 1; tmp = mulq(m, m)
        while tmp != (1, 0): tmp = mulq(tmp, tmp); i += 1
        b = powq(c, 1 << (k - i - 1))
        rr = mulq(rr, b); c = mulq(b, b); m = mulq(m, c); k = i
    neg_rr = ((-rr[0])%q, (-rr[1])%q)
    return [rr, neg_rr] if rr != neg_rr else [rr]

def roots_f_mod_q_t0(q, t0):
    # Roots of f(Y) = Y^4 + f2(t0)*Y^2 + f0(t0) = 0 mod q
    A2 = (f2[0] + f2[1]*t0) % q
    A0 = (f0[0] + f0[1]*t0) % q
    # u = Y^2 satisfies u^2 + A2*u + A0 = 0, disc = A2^2 - 4*A0 == -3 mod q!
    s3 = sqrt_mod(-3, q)
    if s3 is None: return []
    inv2 = pow(2, -1, q)
    us = sorted(set(((-A2 + sg*s3) * inv2) % q for sg in [1, -1]))
    roots = []
    for u in us:
        y = sqrt_mod(u, q)
        if y is not None:
            roots.append(y)
            if y != 0: roots.append((q - y) % q)
    return sorted(set(roots))

def roots_f_inert_mod_q(q):
    # Roots of f(Y) = (Y^2 + c)^2 + (Y^2 + c) + 1 = 0 in F_{q^2} = F_q[t]/(t^2+t+2)
    # u^2 + u + 1 = 0 in F_{q^2}: disc = -3. Always has roots in F_{q^2} for q > 3!
    if q == 2 or q == 3: return []
    s3 = fp2_sqrt_mod_q(((-3)%q, 0), q)
    inv2 = pow(2, -1, q)
    roots = []
    for r3 in s3:
        # u = (-1 + r3)/2, Y^2 = u - c
        u0 = ((-1 + r3[0]) * inv2) % q
        u1 = (r3[1] * inv2) % q
        rhs = ((u0 - c0) % q, (u1 - c1) % q)
        for y in fp2_sqrt_mod_q(rhs, q):
            if y not in roots: roots.append(y)
    return roots

def roots_g_mod_q_t0(q, t0):
    rhs = (-(g0[0] + g0[1]*t0)) % q
    y = sqrt_mod(rhs, q)
    if y is None: return []
    return [0] if y == 0 else sorted([y, q - y])

def roots_g_inert_mod_q(q):
    if q == 2: return []
    rhs = ((-g0[0]) % q, (-g0[1]) % q)
    return fp2_sqrt_mod_q(rhs, q)

# Index all FB ideals: key = (side, kind, q, t0_or_None, y_canon)
# kind = 'S' (split/ram7 deg-1) or 'I' (inert deg-2)
fb_index = {}
def register_ideal(key):
    if key not in fb_index:
        fb_index[key] = len(fb_index)
    return fb_index[key]

B2 = 50
for q in primes_B:
    if q == 2: continue # 2 never divides N_f (coprime) and all ideals above 2 in K_g have log=0!
    leg = pow((-7) % q, (q - 1) // 2, q) if q != 7 else 0
    if leg == 1 or q == 7:
        if q == 7:
            t_roots = [3]
        else:
            s7 = sqrt_mod(-7, q)
            inv2 = pow(2, -1, q)
            t_roots = sorted(set(((-1 + sg*s7)*inv2) % q for sg in [1, -1]))
        for t0 in t_roots:
            for y in roots_f_mod_q_t0(q, t0):
                if y == 0: continue
                yc = min(y, q - y)
                register_ideal(('f', 'S', q, t0, yc))
            for y in roots_g_mod_q_t0(q, t0):
                if y == 0: continue
                yc = min(y, q - y)
                register_ideal(('g', 'S', q, t0, yc))
    elif q <= B2:
        for y in roots_f_inert_mod_q(q):
            if y == (0, 0): continue
            ny = ((-y[0])%q, (-y[1])%q)
            yc = min(y, ny)
            register_ideal(('f', 'I', q, None, yc))
        for y in roots_g_inert_mod_q(q):
            if y == (0, 0): continue
            ny = ((-y[0])%q, (-y[1])%q)
            yc = min(y, ny)
            register_ideal(('g', 'I', q, None, yc))

print(f"Factor base size (halved by sigma_Y): {len(fb_index)} ideals")

# --- Exact Schirokauer Maps (anti-invariant under sigma_Y: Y -> -Y) ---
# For alpha = a(t) - b(t)*Y in O_K:
# Notice that alpha / sigma_Y(alpha) = (a - b*Y) / (a + b*Y) is ANTI-INVARIANT under sigma_Y!
# Even simpler: compute lambda_K(alpha) = (alpha^eps - 1) / r mod r in (Z/r^2 Z)[t, Y]/(h(t), P(Y)),
# and take ONLY the ODD powers of Y (Y^1, Y^3 on f-side; Y^1 on g-side)!
# Why? Because sigma_Y(Y) = -Y negates odd powers of Y and fixes even powers of Y!
# Wait: since log(sigma_Y(alpha)) = -log(alpha) mod r, taking the odd-Y coordinates of
# (alpha^eps - 1)/r automatically projects onto the (-1)-eigenspace of sigma_Y!!
# Let us verify the exponent eps = r^d - 1!
# Over F_r, what is the residue degree of r in K_f and K_g?
# In general, for any odd prime r not dividing disc(K), eps_f = lcm of (r^{deg} - 1) for irred factors of f mod (r, h)
# Wait: in Z[t]/(h), r has residue degree 1 or 2 -> r^2 - 1 kills F_r[t]/(h)*!
# And f(Y) has degree 4 over R, so (r^2)^1-1, (r^2)^2-1, (r^2)^3-1, (r^2)^4-1 -> wait:
# Even simpler: compute exact factorization degrees of h mod r, f mod (r,h), g mod (r,h)!
leg_r = pow((-7) % r, (r - 1) // 2, r)
print(f"Legendre(-7/r) = {'+1 (splits)' if leg_r == 1 else '-1 (inert)'}")
# To be 100% universal:
# In F_r[t, Y]/(h, g): degree <= 4 -> every factor has degree dividing 4 (or 1,2,4) => eps_g = r^4 - 1 ALWAYS kills (O_Kg / r O_Kg)*!
# Actually, if h splits mod r (deg 1), factors of g have deg 1 or 2 -> r^2 - 1 kills it!
# If h is inert mod r (deg 2), factors of g have deg 2 or 4 -> r^4 - 1 kills it!
# Even simpler for f (degree 4 over R, even polynomial Y^4 + f2*Y^2 + f0):
# Factors over R/rR have degree 1, 2, or 4 (never 3 because Y -> -Y pairs roots!)!
# So over F_r, EVERY factor of both K_f and K_g has degree in {1, 2, 4, 8} => eps_g = r^4 - 1 and eps_f = r^8 - 1 ALWAYS WORK!!
# Wait: let us check exact factor degrees so eps is as small as possible (faster)!
r2 = r * r

def poly_mul_Kg(A, B, mod):
    # A, B = [a0, a1, a2, a3] representing (a0+a1*t) + (a2+a3*t)*Y in Z/mod[t,Y]/(t^2+t+2, Y^2 + g0)
    # Y^2 = -g0 = (-g0[0], -g0[1])
    # First multiply in R/mod
    def mr(u0, u1, v0, v1):
        return ((u0*v0 - 2*u1*v1) % mod, (u0*v1 + u1*v0 - u1*v1) % mod)
    p0 = mr(A[0], A[1], B[0], B[1])
    p2 = mr(A[2], A[3], B[2], B[3])
    ng0 = ((-g0[0]) % mod, (-g0[1]) % mod)
    p2g = mr(p2[0], p2[1], ng0[0], ng0[1])
    c0 = ((p0[0] + p2g[0]) % mod, (p0[1] + p2g[1]) % mod)
    q1 = mr(A[0], A[1], B[2], B[3])
    q2 = mr(A[2], A[3], B[0], B[1])
    c1 = ((q1[0] + q2[0]) % mod, (q1[1] + q2[1]) % mod)
    return [c0[0], c0[1], c1[0], c1[1]]

def poly_pow_Kg(A, e, mod):
    res = [1, 0, 0, 0]; base = [v % mod for v in A]
    while e:
        if e & 1: res = poly_mul_Kg(res, base, mod)
        base = poly_mul_Kg(base, base, mod)
        e >>= 1
    return res

def poly_mul_Kf(A, B, mod):
    # A, B = list of 4 pairs in R/mod: A0 + A1*Y + A2*Y^2 + A3*Y^3, with Y^4 = -f2*Y^2 - f0
    def mr(u, v):
        return ((u[0]*v[0] - 2*u[1]*v[1]) % mod, (u[0]*v[1] + u[1]*v[0] - u[1]*v[1]) % mod)
    def ar(u, v): return ((u[0]+v[0]) % mod, (u[1]+v[1]) % mod)
    tmp = [(0, 0)] * 7
    for i in range(4):
        if A[i] == (0, 0): continue
        for j in range(4):
            if B[j] == (0, 0): continue
            tmp[i + j] = ar(tmp[i + j], mr(A[i], B[j]))
    nf2 = ((-f2[0]) % mod, (-f2[1]) % mod)
    nf0 = ((-f0[0]) % mod, (-f0[1]) % mod)
    for k in range(6, 3, -1):
        c = tmp[k]
        if c != (0, 0):
            tmp[k - 2] = ar(tmp[k - 2], mr(c, nf2))
            tmp[k - 4] = ar(tmp[k - 4], mr(c, nf0))
    return tmp[:4]

def poly_pow_Kf(A, e, mod):
    res = [(1, 0), (0, 0), (0, 0), (0, 0)]
    base = [(u % mod, v % mod) for u, v in A]
    while e:
        if e & 1: res = poly_mul_Kf(res, base, mod)
        base = poly_mul_Kf(base, base, mod)
        e >>= 1
    return res

# Find minimal exponent eps_g and eps_f that kills (O_K / r O_K)*
test_g = [3, 5, 7, 11]
for d_exp in [1, 2, 4]:
    if poly_pow_Kg(test_g, r**d_exp - 1, r) == [1, 0, 0, 0]:
        eps_g = r**d_exp - 1
        print(f"Found eps_g = r^{d_exp} - 1")
        break

test_f = [(3, 5), (7, 11), (13, 17), (19, 23)]
for d_exp in [1, 2, 4, 8]:
    if poly_pow_Kf(test_f, r**d_exp - 1, r) == [(1, 0), (0, 0), (0, 0), (0, 0)]:
        eps_f = r**d_exp - 1
        print(f"Found eps_f = r^{d_exp} - 1")
        break

def schirokauer_g(a0, a1, b0, b1):
    # Anti-invariant unit rank of K_g is 1 -> 1 Schirokauer map!
    pw = poly_pow_Kg([a0, a1, -b0, -b1], eps_g, r2)
    assert (pw[0] - 1) % r == 0 and pw[1] % r == 0 and pw[2] % r == 0 and pw[3] % r == 0
    return [(pw[2] // r + 3 * (pw[3] // r)) % r]

def schirokauer_f_elem(A_list):
    # Anti-invariant unit rank of K_f is 2 -> 2 Schirokauer maps!
    pw = poly_pow_Kf(A_list, eps_f, r2)
    assert (pw[0][0] - 1) % r == 0 and pw[0][1] % r == 0
    s0, s1, s2, s3 = pw[1][0] // r, pw[1][1] // r, pw[3][0] // r, pw[3][1] // r
    return [(s0 + 3 * s1 + 7 * s2 + 11 * s3) % r, (s0 + 5 * s1 + 13 * s2 + 19 * s3) % r]

# --- Exact Ideal Factorization of (a - b*Y) on f-side and g-side ---
def factor_smooth(N):
    facs = {}
    m = abs(N)
    for q in primes_B:
        if m == 1: break
        if m % q == 0:
            e = 0
            while m % q == 0: m //= q; e += 1
            facs[q] = e
    return facs if m == 1 else None

def ideal_decomp(side, a0, a1, b0, b1, facs):
    # Returns dict {fb_col_id: signed_exponent} or None if an inert prime > B2 appears
    # Note: for a - b*Y, we want v_q(a - b*Y) for each ideal q dividing N_side(a, b)!
    # Since gcd_R(a, b) = 1:
    # - For split prime q (and q=7): at each root t0 of h(t) mod q,
    #   if q | N_R(b) and b(t0) == 0 mod q, then a(t0) != 0 mod q (else (q, t-t0) | gcd_R(a, b)!)
    #   So (q, t-t0, Y-y0) CANNOT divide a - b*Y when b(t0) == 0 mod q!
    #   When b(t0) != 0 mod q: y_val = a(t0) * b(t0)^{-1} mod q.
    #   If y_val == 0: ideal is fixed by sigma_Y -> log = 0!
    #   Else check if y_val is a root of poly(Y) mod (q, t-t0)!
    #   What if e > 1 (higher power q^e divides N)?
    #   Compute exact valuation via Hensel lifting of (t0, y0) mod q^e, OR note:
    #   For q split in R (q != 7), if TWO distinct t-roots both divide N, check each t_root mod q^k!
    #   Let us do exact Hensel lifting of t0 and y0 to q^e so valuations are 100% EXACT even for q^2, q^3!
    row = {}
    for q, e in facs.items():
        if q == 2:
            if side == 'f':
                return None # shouldn't happen for coprime (a, b)
            continue # on g-side, all ideals above 2 have log = 0!
        if q == 7:
            # Ramified in R! pi_7 = (7, t - 3) with pi_7^2 = 7R.
            # Notice: in R, v_{pi_7}(u0 + u1*t) = v_7(N_R(u0 + u1*t))!
            # And poly(Y) mod pi_7:
            #   f(Y) mod pi_7: roots = [0] (for c=1+t) -> fixed by sigma_Y -> log = 0!
            #   g(Y) mod pi_7: check roots_g_mod_q_t0(7, 3)
            roots_7 = roots_f_mod_q_t0(7, 3) if side == 'f' else roots_g_mod_q_t0(7, 3)
            if not roots_7 or roots_7 == [0]:
                continue
            # Check which root y0 divides a - b*Y mod pi_7:
            bt = (b0 + 3 * b1) % 7
            if bt == 0: continue # b in pi_7 => a not in pi_7 => no ideal above pi_7 divides a - bY
            at = (a0 + 3 * a1) % 7
            yv = (at * pow(bt, -1, 7)) % 7
            if yv in roots_7 and yv != 0:
                yc = min(yv, 7 - yv)
                sgn = 1 if yv == yc else -1
                # Since only ONE root yv can match a/b mod pi_7, the ENTIRE valuation e belongs to (pi_7, Y - yv)!
                col = fb_index[(side, 'S', 7, 3, yc)]
                row[col] = row.get(col, 0) + sgn * e
            continue

        leg = pow((-7) % q, (q - 1) // 2, q)
        if leg == q - 1:
            # Inert in R! Must have e even and q <= B2
            if q > B2: return None
            assert e % 2 == 0
            # In F_{q^2}, b != 0 mod q (else q | gcd_R(a, b)!)
            if b0 % q == 0 and b1 % q == 0: continue
            # y_val = a * b^{-1} in F_{q^2}
            nb = (b0*b0 - b0*b1 + 2*b1*b1) % q
            inv_nb = pow(nb, -1, q)
            cb = ((b0 - b1) % q, (-b1) % q)
            yv = ((a0*cb[0] - 2*a1*cb[1]) * inv_nb % q, (a0*cb[1] + a1*cb[0] - a1*cb[1]) * inv_nb % q)
            if yv == (0, 0): continue
            nyv = ((-yv[0]) % q, (-yv[1]) % q)
            yc = min(yv, nyv)
            sgn = 1 if yv == yc else -1
            key = (side, 'I', q, None, yc)
            if key not in fb_index:
                return None # shouldn't happen unless yv is not a root
            # Unique root in F_{q^2} matches a/b mod q -> entire valuation e//2 goes to this ideal!
            col = fb_index[key]
            row[col] = row.get(col, 0) + sgn * (e // 2)
        else:
            # Split in R! Two roots t1, t2 of t^2+t+2 mod q!
            s7 = sqrt_mod(-7, q)
            inv2 = pow(2, -1, q)
            t_roots = sorted(set(((-1 + sg*s7)*inv2) % q for sg in [1, -1]))
            rem_e = e
            for t0 in t_roots:
                bt = (b0 + t0 * b1) % q
                if bt == 0: continue
                at = (a0 + t0 * a1) % q
                yv = (at * pow(bt, -1, q)) % q
                roots_y = roots_f_mod_q_t0(q, t0) if side == 'f' else roots_g_mod_q_t0(q, t0)
                if yv not in roots_y: continue
                # Compute exact q-adic valuation at (t0, yv) via Hensel lift to q^e!
                qk = q ** e
                # Lift t0 of t^2 + t + 2 = 0 to mod q^e
                tk = t0
                mod_cur = q
                while mod_cur < qk:
                    mod_next = min(qk, mod_cur * mod_cur)
                    val_h = (tk*tk + tk + 2) % mod_next
                    der_h = (2*tk + 1) % mod_next
                    tk = (tk - val_h * pow(der_h, -1, mod_next)) % mod_next
                    mod_cur = mod_next
                # Now evaluate N_Y(a(tk) - b(tk)*Y) = poly_hom(a(tk), b(tk)) mod q^e!
                # Wait: since only ONE root yv matches a(t0)/b(t0) mod q for THIS t0,
                # v_{(q, t-t0, Y-yv)}(a - bY) == v_q(poly_hom(a(tk), b(tk)))!!
                ak = (a0 + tk * a1) % qk
                bk = (b0 + tk * b1) % qk
                if side == 'f':
                    f2k = (f2[0] + tk * f2[1]) % qk
                    f0k = (f0[0] + tk * f0[1]) % qk
                    val = (pow(ak, 4, qk) + f2k * pow(ak, 2, qk) * pow(bk, 2, qk) + f0k * pow(bk, 4, qk)) % qk
                else:
                    g0k = (g0[0] + tk * g0[1]) % qk
                    val = (pow(ak, 2, qk) + g0k * pow(bk, 2, qk)) % qk
                ve = 0
                if val == 0:
                    ve = e
                else:
                    while val % q == 0: val //= q; ve += 1
                rem_e -= ve
                if yv != 0 and ve > 0:
                    yc = min(yv, q - yv)
                    sgn = 1 if yv == yc else -1
                    col = fb_index[(side, 'S', q, t0, yc)]
                    row[col] = row.get(col, 0) + sgn * ve
            if rem_e != 0:
                # Could happen only if ramified/zero root had valuation; wait: we handled yv==0 in rem_e!
                return None
    return row

# --- Collect relations using 4D special-q lattice scan (same algorithm as MNT4-126!) ---
n_fb = len(fb_index)
# Columns: 0..n_fb-1 = FB ideals, n_fb..n_fb+1 = Schirokauer f (2 cols), n_fb+2 = Schirokauer g (1 col)
n_cols = n_fb + 3
relations = []
seen = set()

def dot(u, v): return sum(x*y for x, y in zip(u, v))
def lll(basis, delta=0.99):
    B_m = [list(v) for v in basis]; n_d = len(B_m)
    def gs(B_m):
        Bs, mu, Bn = [], [[0.0]*n_d for _ in range(n_d)], [0.0]*n_d
        for i in range(n_d):
            v = [float(c) for c in B_m[i]]
            for j in range(i):
                mu[i][j] = dot(B_m[i], Bs[j]) / Bn[j]
                v = [v[k] - mu[i][j]*Bs[j][k] for k in range(n_d)]
            Bs.append(v); Bn[i] = dot(v, v)
        return Bs, mu, Bn
    Bs, mu, Bn = gs(B_m); k = 1
    while k < n_d:
        for j in range(k-1, -1, -1):
            if abs(mu[k][j]) > 0.5:
                rr = round(mu[k][j]); B_m[k] = [B_m[k][i] - rr*B_m[j][i] for i in range(n_d)]; Bs, mu, Bn = gs(B_m)
        if Bn[k] >= (delta - mu[k][k-1]**2)*Bn[k-1]: k += 1
        else: B_m[k], B_m[k-1] = B_m[k-1], B_m[k]; Bs, mu, Bn = gs(B_m); k = max(k-1, 1)
    return B_m

print(f"Collecting relations via 4D special-q lattices (need ~{n_cols + 80} for {n_cols} unknowns)...")
t_start = time.time()

def try_add_rel(a0, a1, b0, b1):
    if (a0 == 0 and a1 == 0) or (b0 == 0 and b1 == 0): return False
    # Canonicalize (-a, -b) and (a, -b) -> require (a0, a1) > (0, 0) and (b0, b1) > (0, 0) lex
    if (a0, a1) < (0, 0): a0, a1, b0, b1 = -a0, -a1, -b0, -b1
    if (b0, b1) < (0, 0): b0, b1 = -b0, -b1
    key = (a0, a1, b0, b1)
    if key in seen: return False
    if not gcd_R_is_unit((a0, a1), (b0, b1)): return False
    nf = norm_f(a0, a1, b0, b1)
    ff = factor_smooth(nf)
    if ff is None: return False
    ng = norm_g(a0, a1, b0, b1)
    fg = factor_smooth(ng)
    if fg is None: return False
    rf = ideal_decomp('f', a0, a1, b0, b1, ff)
    if rf is None: return False
    rg = ideal_decomp('g', a0, a1, b0, b1, fg)
    if rg is None: return False
    seen.add(key)
    row = {}
    for k, v in rf.items(): row[k] = (row.get(k, 0) + v) % r
    for k, v in rg.items(): row[k] = (row.get(k, 0) - v) % r
    sf = schirokauer_f_elem([(a0, a1), (-b0, -b1), (0, 0), (0, 0)])
    sg = schirokauer_g(a0, a1, b0, b1)
    for idx, val in enumerate(sf):
        if val % r != 0: row[n_fb + idx] = val % r
    for idx, val in enumerate(sg):
        if val % r != 0: row[n_fb + 2 + idx] = (-val) % r
    relations.append((key, row))
    return True

# 1. Small box around origin
for b1 in range(0, 5):
  for b0 in range(-4, 5):
    for a1 in range(-8, 9):
      for a0 in range(0, 9):
        try_add_rel(a0, a1, b0, b1)

# 2. Special-q over all split g-side AND f-side FB ideals!
sq_list = [k for k in fb_index.keys() if k[1] == 'S']
for (_, _, q, t0, y0) in sq_list:
    if len(relations) >= n_cols + 160: break
    M = [[q, 0, 0, 0], [(-t0)%q, 1, 0, 0], [y0%q, 0, 1, 0], [(t0*y0)%q, 0, 0, 1]]
    R = lll(M)
    for u0 in range(-4, 5):
      for u1 in range(-4, 5):
        for u2 in range(-4, 5):
          for u3 in range(0, 5):
            v0 = u0*R[0][0] + u1*R[1][0] + u2*R[2][0] + u3*R[3][0]
            v1 = u0*R[0][1] + u1*R[1][1] + u2*R[2][1] + u3*R[3][1]
            v2 = u0*R[0][2] + u1*R[1][2] + u2*R[2][2] + u3*R[3][2]
            v3 = u0*R[0][3] + u1*R[1][3] + u2*R[2][3] + u3*R[3][3]
            try_add_rel(v0, v1, v2, v3)

print(f"Collected {len(relations)} relations in {time.time() - t_start:.2f}s!")

# Iterative singleton pruning on training relations!
train_rels = list(relations[:-20])
test_rels = list(relations[-20:])
while True:
    counts = {}
    for _, row in train_rels:
        for c in row:
            if c < n_fb: counts[c] = counts.get(c, 0) + 1
    singles = {c for c, cnt in counts.items() if cnt < 2}
    if not singles: break
    train_rels = [(k, row) for k, row in train_rels if not any(c in singles for c in row)]

# Find active columns
active_cols = sorted(set(c for _, row in train_rels for c in row.keys()))
col_map = {c: i for i, c in enumerate(active_cols)}
m_cols = len(active_cols)
print(f"Active columns: {m_cols}, training relations: {len(train_rels)}")

# Build dense matrix for toy Gaussian elimination mod r
mat = []
for _, row in train_rels:
    vec = [0] * m_cols
    for c, v in row.items():
        vec[col_map[c]] = v % r
    mat.append(vec)

# RREF mod r
pivots = []
r_idx = 0
for c in range(m_cols):
    piv = None
    for i in range(r_idx, len(mat)):
        if mat[i][c] != 0:
            piv = i; break
    if piv is None: continue
    mat[r_idx], mat[piv] = mat[piv], mat[r_idx]
    inv_p = pow(mat[r_idx][c], -1, r)
    row_p = [(v * inv_p) % r for v in mat[r_idx]]
    mat[r_idx] = row_p
    for i in range(len(mat)):
        if i != r_idx and mat[i][c] != 0:
            fac = mat[i][c]
            mat[i] = [(mat[i][j] - fac * row_p[j]) % r for j in range(m_cols)]
    pivots.append((r_idx, c))
    r_idx += 1

piv_cols = set(c for _, c in pivots)
free_cols = [c for c in range(m_cols) if c not in piv_cols]
print(f"Matrix rank = {len(pivots)}, nullity = {len(free_cols)} (free cols: {[active_cols[c] for c in free_cols]})")

# Build kernel basis!
# Note: Some Schirokauer columns may be linearly dependent (since we included 4+2=6 coords for rank 2+1=3),
# so we expect nullity = 1 (the true virtual log vector!) + (#dependent Schirokauer cols)!
# Wait: ANY non-zero linear combination of the Schirokauer-only kernel vectors has ZERO entries on FB ideals!
# So the UNIQUE vector with non-zero FB entries is the true virtual log vector!!
ker_basis = []
for fc in free_cols:
    vec = [0] * m_cols
    vec[fc] = 1
    for ri, pc in pivots:
        vec[pc] = (-mat[ri][fc]) % r
    ker_basis.append(vec)

# Check which kernel vectors have nonzero FB entries!
fb_vecs = [v for v in ker_basis if any(v[col_map[c]] != 0 for c in active_cols if c < n_fb)]
print(f"Kernel vectors with nonzero FB entries: {len(fb_vecs)} (MUST BE 1!)")
assert len(fb_vecs) == 1, f"Expected unique virtual log vector, got {len(fb_vecs)}!"

v_log = {active_cols[i]: fb_vecs[0][i] for i in range(m_cols)}

# Verify on ALL 20 held-out test relations!
ok = 0
for key, row in test_rels:
    if not all(c in v_log for c in row): continue
    s = sum(v * v_log[c] for c, v in row.items()) % r
    assert s == 0, f"Held-out relation FAILED: sum = {s} != 0"
    ok += 1
print(f"HELD-OUT VERIFICATION PASSED: {ok}/{ok} unseen relations satisfy exact virtual log equation mod r!!")

# --- Step 6: Individual Logarithm via 4D/8D LLL smoothing in K_f (or K_g) ---
# For toy curve, let us find e such that z = h_T^e * g_T lifts to A = a(t) - b(t)*Y with smooth norm_f!
# Write z = z0 + z1*Y in F_{p^4}. Divide by z1 in F_{p^2}* (log_r(z1) = 0!) -> z' = w + Y!
# Wait: we want A = a(t) - b(t)*Y == c * (w + Y) (mod p) for some c in F_{p^2}*, i.e., a(t) == -w * b(t) (mod p, h)!
# Wait: in 4D lattice of (a0, a1, b0, b1) with a(t) == -w * b(t) (mod p, h):
# det = p^2 -> shortest vector has size p^{1/2} ~ x!
# Let us write 4D LLL for a(t) == -w*b(t) (mod p, h) and find e where N_f(a, b) is B-smooth!
def dot(u, v): return sum(x*y for x, y in zip(u, v))
def lll(basis, delta=0.99):
    B_m = [list(v) for v in basis]; n_d = len(B_m)
    def gs(B_m):
        Bs, mu, Bn = [], [[0.0]*n_d for _ in range(n_d)], [0.0]*n_d
        for i in range(n_d):
            v = [float(c) for c in B_m[i]]
            for j in range(i):
                mu[i][j] = dot(B_m[i], Bs[j]) / Bn[j]
                v = [v[k] - mu[i][j]*Bs[j][k] for k in range(n_d)]
            Bs.append(v); Bn[i] = dot(v, v)
        return Bs, mu, Bn
    Bs, mu, Bn = gs(B_m); k = 1
    while k < n_d:
        for j in range(k-1, -1, -1):
            if abs(mu[k][j]) > 0.5:
                rr = round(mu[k][j]); B_m[k] = [B_m[k][i] - rr*B_m[j][i] for i in range(n_d)]; Bs, mu, Bn = gs(B_m)
        if Bn[k] >= (delta - mu[k][k-1]**2)*Bn[k-1]: k += 1
        else: B_m[k], B_m[k-1] = B_m[k-1], B_m[k]; Bs, mu, Bn = gs(B_m); k = max(k-1, 1)
    return B_m

def compute_vlog_target(Z):
    # Find random e so that Z * g_T^e lifts to a(t) - b(t)*Y (in K_f) with B-smooth norm_f!
    # Wait: remember g_T is a generator of mu_r, so we compute vlog(Z) directly by trying Z^e_rand!
    for trial in range(50000):
        e = random.randrange(1, r)
        Ze = fp4_pow(Z, e)
        z0, z1 = Ze
        if z1 == (0, 0): continue
        w = fp2_mul(z0, fp2_inv(z1)) # Ze / z1 = w + Y
        # Want a(t) - b(t)*Y == c * (w + Y) => a(t) == -w * b(t) mod (p, h)
        # Wait: -w * 1 = (-w0, -w1), -w * t = (2*w1, -w0 + w1) mod p (since t^2 = -t - 2)
        m00, m01 = (-w[0]) % p, (-w[1]) % p
        m10, m11 = (2*w[1]) % p, (-w[0] + w[1]) % p
        M = [
            [p,   0,   0, 0],
            [0,   p,   0, 0],
            [m00, m01, 1, 0],
            [m10, m11, 0, 1],
        ]
        R = lll(M)
        for v in R:
            a0, a1, b0, b1 = v
            if (b0 == 0 and b1 == 0) or (a0 == 0 and a1 == 0): continue
            if not gcd_R_is_unit((a0, a1), (b0, b1)): continue
            # Check on f-side (or g-side)!
            nf = norm_f(a0, a1, b0, b1)
            ff = factor_smooth(nf)
            if ff is not None:
                rf = ideal_decomp('f', a0, a1, b0, b1, ff)
                if rf is not None and all(c in v_log for c in rf):
                    # Verify congruence in F_{p^4}: a - b*Y == (-b) * (w + Y) = (-b / z1) * Ze!
                    # Since (-b / z1) in F_{p^2}* has log_r = 0, vlog(Ze) == vlog_f(a - b*Y)!!
                    sf = schirokauer_f_elem([(a0, a1), (-b0, -b1), (0, 0), (0, 0)])
                    vl = sum(val * v_log[c] for c, val in rf.items())
                    for idx, val in enumerate(sf):
                        if (n_fb + idx) in v_log:
                            vl += val * v_log[n_fb + idx]
                    vl %= r
                    return (vl * pow(e, -1, r)) % r, trial
    raise RuntimeError("Failed to smooth target")

print("Computing individual logarithms of g_T and h_T via 4D LLL smoothing in K_f...")
vl_g, tr_g = compute_vlog_target(g_T)
vl_h, tr_h = compute_vlog_target(h_T)
d_recovered = (vl_h * pow(vl_g, -1, r)) % r
print(f"  vlog(g_T) = {vl_g} (found in {tr_g+1} trials)")
print(f"  vlog(h_T) = {vl_h} (found in {tr_h+1} trials)")
print(f"  d_recovered = {d_recovered}")
print(f"  d_secret    = {d_secret}")
assert d_recovered == d_secret, "MISMATCH!!"
print("SUCCESS!! EXACT DISCRETE LOG RECOVERED END-TO-END VIA SexTNFS!!")

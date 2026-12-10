#!/usr/bin/env python3
"""
MNT4-126 ECDSA-SHA256 Proof Signer (RFC 6979 + IEEE P1363 + low-s) & Verifier for ecdlp.live.
Matches crates/ecdlp-core/src/big_weierstrass.rs and rfc6979.rs.
Usage:
  python3 prove.py --self-test
  python3 prove.py --d <hex_or_dec_private_key> --handle <your_handle> [--round 34628212]
"""
import argparse, hashlib, hmac, json, os, sys, urllib.request, urllib.error

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Exact MNT4-126 parameters from ecdlp.live
p  = 0x33596ba8606bb014d1f9f66e65d97751
a  = 0x33596ba8606bb014d1f9f66e65d9774e
b  = 0x229a572ee5271aecdb2b04ac17a13bb9
n  = 0x33596ba8606bb01544a140ea0926d901
Gx = 0x04
Gy = 0x19e86a464e2088c96dec50506c955514
COORD_BYTES = 16

# Today's MNT4-126 challenge (2026-12-09, round 34657012)
DEFAULT_ROUND = 34657012
DEFAULT_Qx = 0x2007de50f16da5a1e4a9e14777100074
DEFAULT_Qy = 0x29041a1c0e0c464d4d88b3f74e8663bc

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

def bits2int(data: bytes, qlen: int) -> int:
    v = int.from_bytes(data, "big")
    blen = len(data) * 8
    if blen > qlen:
        v >>= (blen - qlen)
    return v

def int2octets(v: int, rlen: int) -> bytes:
    return v.to_bytes(rlen, "big")

def bits2octets(data: bytes, q: int, qlen: int, rlen: int) -> bytes:
    z1 = bits2int(data, qlen)
    z2 = z1 - q if z1 >= q else z1
    return int2octets(z2, rlen)

def rfc6979_k(d: int, msg_hash: bytes) -> int:
    qlen = n.bit_length()
    rlen = (qlen + 7) // 8
    bx = int2octets(d, rlen) + bits2octets(msg_hash, n, qlen, rlen)
    V = b"\x01" * 32
    K = b"\x00" * 32
    K = hmac.new(K, V + b"\x00" + bx, hashlib.sha256).digest()
    V = hmac.new(K, V, hashlib.sha256).digest()
    K = hmac.new(K, V + b"\x01" + bx, hashlib.sha256).digest()
    V = hmac.new(K, V, hashlib.sha256).digest()
    while True:
        T = b""
        while len(T) < rlen:
            V = hmac.new(K, V, hashlib.sha256).digest()
            T += V
        k = bits2int(T, qlen)
        if 1 <= k < n:
            return k
        K = hmac.new(K, V + b"\x00", hashlib.sha256).digest()
        V = hmac.new(K, V, hashlib.sha256).digest()

def ecdsa_sign(d: int, msg: bytes):
    h = hashlib.sha256(msg).digest()
    z = bits2int(h, n.bit_length()) % n
    k = rfc6979_k(d, h)
    R = ec_mul((Gx, Gy), k)
    r_sig = R[0] % n
    assert r_sig != 0
    s_sig = (pow(k, -1, n) * (z + r_sig * d)) % n
    assert s_sig != 0
    # Low-s canonicalization (1 <= s <= floor(n/2))
    if s_sig > n // 2:
        s_sig = n - s_sig
    return r_sig, s_sig

def ecdsa_verify(Q, msg: bytes, r_sig: int, s_sig: int) -> bool:
    if not (1 <= r_sig < n and 1 <= s_sig <= n // 2):
        return False
    h = hashlib.sha256(msg).digest()
    z = bits2int(h, n.bit_length()) % n
    w = pow(s_sig, -1, n)
    u1 = (z * w) % n
    u2 = (r_sig * w) % n
    P = ec_add(ec_mul((Gx, Gy), u1), ec_mul(Q, u2))
    return P is not None and (P[0] % n) == r_sig

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--d", type=str, default=None)
    ap.add_argument("--handle", type=str, default="DrWhax")
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--qx", type=str, default=None)
    ap.add_argument("--qy", type=str, default=None)
    ap.add_argument("--targets", type=str, default=os.path.join(ROOT_DIR, "data", "targets.json"))
    ap.add_argument("--proofs-dir", type=str, default=os.path.join(ROOT_DIR, "proofs"))
    ap.add_argument("--keys-dir", type=str, default=os.path.join(ROOT_DIR, "keys"))
    ap.add_argument("--submit", action="store_true", help="Auto-submit verified proof to https://ecdlp.live/api/submissions")
    ap.add_argument("--compute-ms", type=int, default=0)
    args = ap.parse_args()

    round_id = DEFAULT_ROUND
    qx_val, qy_val = DEFAULT_Qx, DEFAULT_Qy
    if args.targets and os.path.exists(args.targets):
        with open(args.targets) as tf:
            tdata = json.load(tf)
        if "round" in tdata:
            round_id = int(tdata["round"])
        if "Q" in tdata and len(tdata["Q"]) == 2:
            qx_val = int(tdata["Q"][0], 0)
            qy_val = int(tdata["Q"][1], 0)
    if args.round is not None:
        round_id = args.round
    if args.qx is not None:
        qx_val = int(args.qx, 0)
    if args.qy is not None:
        qy_val = int(args.qy, 0)

    if args.self_test:
        d_test = 0x3141592653589793
        Q_test = ec_mul((Gx, Gy), d_test)
        msg = f"ecdlp.live|v1|mnt4-126|{round_id}|alice".encode()
        rs, ss = ecdsa_sign(d_test, msg)
        assert ecdsa_verify(Q_test, msg, rs, ss)
        assert not ecdsa_verify(Q_test, msg, rs, n - ss)
        assert not ecdsa_verify(Q_test, b"wrong", rs, ss)
        sig_hex = rs.to_bytes(COORD_BYTES, "big").hex() + ss.to_bytes(COORD_BYTES, "big").hex()
        print(f"SELF-TEST PASSED! P1363 sig ({len(sig_hex)//2}B): {sig_hex}")
        return

    if not args.d:
        print("Provide --d <private_key_hex_or_dec>"); sys.exit(1)
    d = int(args.d, 0) % n
    Q_calc = ec_mul((Gx, Gy), d)
    Q_target = (qx_val, qy_val)
    if Q_calc != Q_target:
        # Also check n - d just in case of sign flip
        if ec_mul((Gx, Gy), n - d) == Q_target:
            d = n - d
            Q_calc = Q_target
        else:
            print(f"ERROR: d*G != Q!\n  d*G = ({hex(Q_calc[0])}, {hex(Q_calc[1])})\n  Q   = ({hex(Q_target[0])}, {hex(Q_target[1])})")
            sys.exit(1)

    print(f"VERIFIED EXACT PRIVATE KEY FOR MNT4-126 ROUND {round_id}!!")
    print(f"  d = {hex(d)} ({d})")
    msg = f"ecdlp.live|v1|mnt4-126|{round_id}|{args.handle}".encode()
    rs, ss = ecdsa_sign(d, msg)
    assert ecdsa_verify(Q_target, msg, rs, ss)
    sig_hex = rs.to_bytes(COORD_BYTES, "big").hex() + ss.to_bytes(COORD_BYTES, "big").hex()
    payload = {
        "curve_id": "mnt4-126",
        "round": round_id,
        "handle": args.handle,
        "signature_hex": sig_hex,
        "client_meta": "solved by DrWhax (SexTNFS CUDA + M5 Pro Metal)",
    }
    if args.compute_ms > 0:
        payload["compute_ms"] = args.compute_ms
    print(f"Canonical message: {msg.decode()}")
    print(f"Verified IEEE P1363 low-s signature: {sig_hex}")
    print("Submission JSON:")
    print(json.dumps(payload, indent=2))

    # Save proof and recovered key locally first
    os.makedirs(args.proofs_dir, exist_ok=True)
    os.makedirs(args.keys_dir, exist_ok=True)
    proof_path = os.path.join(args.proofs_dir, f"proof_mnt4_126_{round_id}.json")
    with open(proof_path, "w") as pf:
        json.dump({"d_hex": hex(d), "payload": payload}, pf, indent=2)
    key_text = f"curve=mnt4-126\nround={round_id}\nd_hex={hex(d)}\nhandle={args.handle}\n"
    with open(os.path.join(args.keys_dir, f"recovered_key_{round_id}.txt"), "w") as kf:
        kf.write(key_text)
    with open(os.path.join(args.keys_dir, "recovered_key.txt"), "w") as kf:
        kf.write(key_text)

    if args.submit:
        url = "https://ecdlp.live/api/submissions"
        print(f"Submitting verified proof to {url} ...")
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "mnt4-126-sextnfs-metal/1.0"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                resp_body = resp.read().decode("utf-8", errors="replace")
                print(f"SUBMISSION ACCEPTED (HTTP {resp.status}): {resp_body}")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            print(f"SUBMISSION HTTP ERROR {e.code}: {err_body}")
            sys.exit(2)
        except Exception as e:
            print(f"SUBMISSION NETWORK ERROR: {e}")
            sys.exit(2)

if __name__ == "__main__":
    main()

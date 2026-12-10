#!/usr/bin/env python3
"""
Fast automated MNT4-126 daily solver & pre-warmed sniper for https://ecdlp.live/curve/mnt4-126.

Usage:
  python3 src/daily_solve.py                      # Fetch live round, solve, verify, save (no submit)
  python3 src/daily_solve.py --submit             # Fetch live round, solve, verify, and submit
  python3 src/daily_solve.py --wait-next --submit # Pre-warm Metal + vlogs + trees before 00:00 UTC, snipe & submit
"""
import argparse, json, os, subprocess, sys, time, urllib.request, urllib.error

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR  = os.path.join(ROOT_DIR, "src")
BIN_DIR  = os.path.join(ROOT_DIR, "bin")
DATA_DIR = os.path.join(ROOT_DIR, "data")
PROOFS_DIR = os.path.join(ROOT_DIR, "proofs")
KEYS_DIR   = os.path.join(ROOT_DIR, "keys")
API_URL  = "https://ecdlp.live/api/curve/mnt4-126"
SUBMIT_URL = "https://ecdlp.live/api/submissions"

sys.path.insert(0, SRC_DIR)
import pairing_mnt4_126 as pairing
import prove


def fetch_live_round(bust_cache=False):
    url = f"{API_URL}?_={int(time.time() * 1000)}" if bust_cache else API_URL
    headers = {"User-Agent": "mnt4-126-sextnfs/2.0"}
    if bust_cache:
        headers["Cache-Control"] = "no-cache"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pk = data["curve"]["publicKey"]
    round_id = int(pk["round"])
    qx = int("0x" + pk["xHex"].lstrip("0x"), 16)
    qy = int("0x" + pk["yHex"].lstrip("0x"), 16)
    utc_date = data["beacon"].get("utcDate", "unknown")
    next_drop = int(data.get("nextDropSec", 0))
    return round_id, qx, qy, utc_date, next_drop


def launch_prewarmed_descent(args):
    cmd = [os.path.join(BIN_DIR, "descent"), "--dir", DATA_DIR, "--src-dir", SRC_DIR, "--snipe-stdin"]
    if args.b_init is not None:
        cmd += ["--b-init", str(args.b_init)]
    if args.cof_bits is not None:
        cmd += ["--cof-bits", str(args.cof_bits)]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    superrun = os.path.expanduser("~/dev/scheduler/superrun")
    if not args.no_superrun and os.path.isfile(superrun) and os.access(superrun, os.X_OK):
        cmd = [superrun, "-q", "--"] + cmd

    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if line.strip() == "READY":
            return proc
    rc = proc.wait()
    raise RuntimeError(f"Pre-warmed descent exited before READY (rc={rc})")


def main():
    ap = argparse.ArgumentParser(description="Automated MNT4-126 daily solver for ecdlp.live")
    ap.add_argument("--handle", type=str, default="DrWhax")
    ap.add_argument("--submit", action="store_true", help="Submit verified proof to ecdlp.live")
    ap.add_argument("--wait-next", action="store_true", help="Wait for next midnight UTC round drop before solving")
    ap.add_argument("--b-init", type=int, default=None, help="Optional Stage 5A smoothness bound")
    ap.add_argument("--cof-bits", type=int, default=None, help="Optional Stage 5A cofactor cutoff bits")
    ap.add_argument("--seed", type=int, default=None, help="Optional Stage 5A RNG seed")
    ap.add_argument("--no-superrun", action="store_true", help="Do not wrap descent with ~/dev/scheduler/superrun")
    args = ap.parse_args()

    round_id, qx, qy, utc_date, next_drop = fetch_live_round()
    print(f"[ecdlp.live] Current live round: {round_id} ({utc_date})")
    print(f"  Qx = {hex(qx)}")
    print(f"  Qy = {hex(qy)}")

    # Precompute universal g_T = e_T(G, Q_2) in-process (~2.5ms) so post-drop pairing only computes h_T!
    pairing.compute_targets(qx, qy)

    proc = None
    if args.wait_next:
        old_round = round_id
        target_epoch = (time.time() + next_drop) if (0 < next_drop < 1_000_000_000) else float(next_drop)
        print(f"[sniper] Waiting for round > {old_round} (nextDropSec={next_drop}, ~{max(0.0, target_epoch - time.time()):.0f}s remaining)...")
        while True:
            rem = target_epoch - time.time()
            # Pre-warm Metal GPU, vlogs_full.bin, P(2^23), P_g(2^18), and 15-thread pool 15s before midnight!
            if proc is None and rem <= 15.0:
                print("\n[sniper] Pre-warming Metal GPU + vlogs + Bernstein trees...")
                proc = launch_prewarmed_descent(args)
                print("[sniper] Engine HOT and armed for 00:00:00 UTC!\n")
            if rem > 1.0:
                time.sleep(min(rem - 0.5, 10.0 if proc is None else 0.5))
                continue
            try:
                r2, qx2, qy2, d2, nd2 = fetch_live_round(bust_cache=True)
                if r2 > old_round:
                    round_id, qx, qy, utc_date, next_drop = r2, qx2, qy2, d2, nd2
                    print(f"[sniper] NEW ROUND DROPPED: {round_id} ({utc_date})!")
                    break
            except Exception as e:
                print(f"[sniper] poll retry: {e}", file=sys.stderr)
            time.sleep(0.25)
    else:
        print("\n=== Pre-warming Metal GPU + vlogs + Bernstein trees ===")
        proc = launch_prewarmed_descent(args)

    # Pure post-drop solve timer starts here!
    t0 = time.monotonic()

    # Step 1: In-process Tate pairing (~2.5 ms!)
    g_T, h_T = pairing.compute_targets(qx, qy)
    solve_line = (
        f"SOLVE {hex(g_T[0][0])} {hex(g_T[0][1])} {hex(g_T[1][0])} {hex(g_T[1][1])} "
        f"{hex(h_T[0][0])} {hex(h_T[0][1])} {hex(h_T[1][0])} {hex(h_T[1][1])}\n"
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(solve_line)
    proc.stdin.flush()

    # Step 2: Receive recovered private key from hot Metal descent process
    d_hex = None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if line.startswith("RESULT "):
            parts = line.strip().split()
            d_hex = parts[1]
            break
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait()

    if not d_hex:
        print("ERROR: descent did not return RESULT", file=sys.stderr)
        sys.exit(1)

    # Step 3: In-process exact verification d*G == Q + RFC 6979 low-s ECDSA-SHA256 signing!
    d = int(d_hex, 0) % prove.n
    Q_target = (qx, qy)
    Q_calc = prove.ec_mul((prove.Gx, prove.Gy), d)
    if Q_calc != Q_target:
        if prove.ec_mul((prove.Gx, prove.Gy), prove.n - d) == Q_target:
            d = prove.n - d
        else:
            print(f"ERROR: d*G != Q!\n  d*G = ({hex(Q_calc[0])}, {hex(Q_calc[1])})\n  Q   = ({hex(qx)}, {hex(qy)})", file=sys.stderr)
            sys.exit(1)

    msg = f"ecdlp.live|v1|mnt4-126|{round_id}|{args.handle}".encode()
    rs, ss = prove.ecdsa_sign(d, msg)
    assert prove.ecdsa_verify(Q_target, msg, rs, ss)
    sig_hex = rs.to_bytes(prove.COORD_BYTES, "big").hex() + ss.to_bytes(prove.COORD_BYTES, "big").hex()

    compute_ms = int((time.monotonic() - t0) * 1000)
    payload = {
        "curve_id": "mnt4-126",
        "round": round_id,
        "handle": args.handle,
        "signature_hex": sig_hex,
        "client_meta": "solved by DrWhax (SexTNFS Bernstein+Metal M5 Pro)",
        "compute_ms": compute_ms,
    }

    print(f"\nVERIFIED EXACT PRIVATE KEY FOR MNT4-126 ROUND {round_id}!! (compute_ms={compute_ms} ms)")
    print(f"  d = {hex(d)} ({d})")
    print(f"Verified IEEE P1363 low-s signature: {sig_hex}")

    # Persist targets.json, proof, and key
    pairing.write_targets_json(round_id, qx, qy, g_T, h_T, os.path.join(DATA_DIR, "targets.json"))
    os.makedirs(PROOFS_DIR, exist_ok=True)
    os.makedirs(KEYS_DIR, exist_ok=True)
    with open(os.path.join(PROOFS_DIR, f"proof_mnt4_126_{round_id}.json"), "w") as pf:
        json.dump({"d_hex": hex(d), "payload": payload}, pf, indent=2)
    key_text = f"curve=mnt4-126\nround={round_id}\nd_hex={hex(d)}\nhandle={args.handle}\n"
    with open(os.path.join(KEYS_DIR, f"recovered_key_{round_id}.txt"), "w") as kf:
        kf.write(key_text)
    with open(os.path.join(KEYS_DIR, "recovered_key.txt"), "w") as kf:
        kf.write(key_text)

    if args.submit:
        print(f"Submitting verified proof to {SUBMIT_URL} ...")
        req = urllib.request.Request(
            SUBMIT_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "mnt4-126-sextnfs-metal/2.0"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                resp_body = resp.read().decode("utf-8", errors="replace")
                print(f"SUBMISSION ACCEPTED (HTTP {resp.status}): {resp_body}")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            print(f"SUBMISSION HTTP ERROR {e.code}: {err_body}", file=sys.stderr)
            sys.exit(2)
        except Exception as e:
            print(f"SUBMISSION NETWORK ERROR: {e}", file=sys.stderr)
            sys.exit(2)

    print(f"\nDONE! Pure solve+verify+sign wall-clock time: {compute_ms / 1000.0:.2f}s")


if __name__ == "__main__":
    main()

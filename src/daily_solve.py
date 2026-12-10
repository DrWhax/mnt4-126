#!/usr/bin/env python3
"""
Fast automated MNT4-126 daily solver & sniper for https://ecdlp.live/curve/mnt4-126.

Usage:
  python3 src/daily_solve.py                      # Fetch live round, solve, verify, save (no submit)
  python3 src/daily_solve.py --submit             # Fetch live round, solve, verify, and submit
  python3 src/daily_solve.py --wait-next --submit # Poll until a new round drops, then solve & submit
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request, urllib.error

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR  = os.path.join(ROOT_DIR, "src")
BIN_DIR  = os.path.join(ROOT_DIR, "bin")
DATA_DIR = os.path.join(ROOT_DIR, "data")
API_URL  = "https://ecdlp.live/api/curve/mnt4-126"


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
    qx = "0x" + pk["xHex"].lstrip("0x")
    qy = "0x" + pk["yHex"].lstrip("0x")
    utc_date = data["beacon"].get("utcDate", "unknown")
    next_drop = int(data.get("nextDropSec", 0))
    return round_id, qx, qy, utc_date, next_drop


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
    print(f"  Qx = {qx}")
    print(f"  Qy = {qy}")

    if args.wait_next:
        old_round = round_id
        target_epoch = (time.time() + next_drop) if (0 < next_drop < 1_000_000_000) else float(next_drop)
        print(f"[sniper] Waiting for round > {old_round} (nextDropSec={next_drop}, ~{max(0.0, target_epoch - time.time()):.0f}s remaining)...")
        while True:
            rem = target_epoch - time.time()
            if rem > 1.0:
                time.sleep(min(rem - 0.5, 30.0))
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

    t0 = time.monotonic()

    # Step 1: Compute Tate pairing targets (g_T, h_T) and write data/targets.json
    print("\n=== [1/3] Computing Tate Pairing Targets ===")
    subprocess.run(
        [sys.executable, os.path.join(SRC_DIR, "pairing_mnt4_126.py"),
         "--round", str(round_id), "--qx", qx, "--qy", qy,
         "--out", os.path.join(DATA_DIR, "targets.json")],
        check=True,
    )

    # Step 2: Run Stage 5 Individual Logarithm Descent (via superrun if present for Super-core priority)
    print("\n=== [2/3] Running Ultra-Fast Stage 5 Descent ===")
    cmd = [os.path.join(BIN_DIR, "descent"), "--dir", DATA_DIR, "--src-dir", SRC_DIR]
    if args.b_init is not None:
        cmd += ["--b-init", str(args.b_init)]
    if args.cof_bits is not None:
        cmd += ["--cof-bits", str(args.cof_bits)]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    superrun = os.path.expanduser("~/dev/scheduler/superrun")
    if not args.no_superrun and os.path.isfile(superrun) and os.access(superrun, os.X_OK):
        cmd = [superrun, "-q", "--"] + cmd

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    d_hex = None
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        m = re.search(r"d \(hex\)\s*=\s*(0x[0-9a-fA-F]+)", line)
        if m:
            d_hex = m.group(1)
    rc = proc.wait()
    if rc != 0 or not d_hex:
        print(f"ERROR: descent failed (rc={rc}, d_hex={d_hex})", file=sys.stderr)
        sys.exit(1)

    compute_ms = int((time.monotonic() - t0) * 1000)
    print(f"\n=== [3/3] Verifying d*G == Q & Signing Proof (compute_ms={compute_ms} ms) ===")
    prove_cmd = [
        sys.executable, os.path.join(SRC_DIR, "prove.py"),
        "--d", d_hex,
        "--handle", args.handle,
        "--round", str(round_id),
        "--compute-ms", str(compute_ms),
    ]
    if args.submit:
        prove_cmd.append("--submit")
    subprocess.run(prove_cmd, check=True)
    print(f"\nDONE! Total wall-clock time: {compute_ms / 1000.0:.2f}s")


if __name__ == "__main__":
    main()

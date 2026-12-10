---
name: mnt4-126-daily-solve
description: >-
  Solve a new daily MNT4-126 challenge round on ecdlp.live in ~5-10 minutes on CPU
  by reusing the precomputed virtual logarithms (vlogs.bin) and relation set
  (relations_final.txt), verifying d * G == Q, and submitting the signed proof as DrWhax.
---

# MNT4-126 Daily Round Solve (CPU-Only, ~10 min)

Stages 1-4 (sieving, filtering, and linear algebra) are permanently complete for MNT4-126.
Do **not** re-sieve or re-run `filter`/`linalg`; reuse `data/vlogs.bin` and `data/relations_final.txt`.

## Steps

1. **Fetch the live round target**:
   - Retrieve today's `round`, `Qx`, and `Qy` for `mnt4-126` from `ecdlp.live`.
2. **Compute and verify pairing targets (`data/targets.json`)**:
   - Run `python3 /Users/user/dev/MNT4-126/src/pairing_mnt4_126.py --round <round> --qx <Qx> --qy <Qy>` to compute `g_T = e_T(G, Q_2)` and `h_T = e_T(Q, Q_2)`, verify bilinearity, and update `/Users/user/dev/MNT4-126/data/targets.json`.
3. **Run Stage 5 individual logarithm descent**:
   - Execute `/Users/user/dev/MNT4-126/bin/descent --dir /Users/user/dev/MNT4-126/data --src-dir /Users/user/dev/MNT4-126/src` with `BypassSandbox: true` (required for `python-flint` in `/Users/user/Library/Application Support/IDA Pro/venv/bin/python3`).
   - Confirm it loads `1,919,916` vlogs, back-fills `2,454,358` known ideals, and outputs a nonzero 126-bit `d (hex)`.
4. **Verify and submit proof**:
   - Run `python3 /Users/user/dev/MNT4-126/src/prove.py --d <d_hex> --handle DrWhax --round <round> --submit` (`BypassSandbox: true`).
   - Verify `d * G == Q` prints `VERIFIED EXACT PRIVATE KEY`, the key/proof are saved to `keys/` and `proofs/`, and the server returns HTTP `200`/`201`.

---
name: mnt4-126-daily-solve
description: >-
  Solve a new daily MNT4-126 challenge round on ecdlp.live in ~5-15 seconds on Apple Silicon
  by reusing the precomputed virtual logarithms (vlogs_full.bin + vl_g_cache.bin),
  Metal GPU 4D lattice descent, verifying d * G == Q, and submitting the signed proof as DrWhax.
---

# MNT4-126 Daily Round Solve (Metal GPU + Bernstein Tree, ~5–15s)

Stages 1–4 (sieving, filtering, and linear algebra) are permanently complete for MNT4-126.
Do **not** re-sieve or re-run `filter`/`linalg`; reuse `data/vlogs_full.bin` (2,454,358 ideals, loads in `0.06s`) and `data/vl_g_cache.bin` (universal `vl_g`, loads in `0.00s`).

## Fast Automated Path

Run `src/daily_solve.py` with `BypassSandbox: true` (required for `ecdlp.live` network access and `libflint.24.0.dylib` in `/Users/user/Library/Application Support/IDA Pro/venv/...`):

```bash
python3 /Users/user/dev/MNT4-126/src/daily_solve.py --submit
```

- Automatically fetches the live round from `https://ecdlp.live/api/curve/mnt4-126`, computes `data/targets.json`, runs `bin/descent` (via `~/dev/scheduler/superrun` if present), verifies `d * G == Q`, signs the RFC 6979 low-$s$ proof, saves to `keys/` and `proofs/`, and submits as `DrWhax` with exact `compute_ms`.
- Use `--wait-next --submit` (under `caffeinate -is`) to snipe the next midnight UTC round drop.
- If `data/vlogs_full.bin` is ever missing, rebuild it once with `/Users/user/dev/MNT4-126/bin/descent --dir /Users/user/dev/MNT4-126/data --build-cache`.

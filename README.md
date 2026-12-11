# LLM 

This was made with Gemini Neon on high reasoning.

# MNT4-126 SexTNFS Solver

End-to-end **Special Extended Tower Number Field Sieve (SexTNFS)** solver for the [ecdlp.live](https://ecdlp.live/curve/mnt4-126) **MNT4-126** pairing-friendly curve ($k = 4$, 126-bit prime order $r$, 504-bit target field $\mathbb{F}_{p^4}^*$).

Because Stages 1–4 depend only on the curve and target field (not the daily public key $Q$), the precomputed virtual logarithm database (`data/vlogs_full.bin`, 2,457,196 ideals) and universal generator cache (`data/vl_g_cache.bin`) can be reused to break any new daily round on Apple Silicon in **~5–10 seconds** (ARM64 NEON 8D LLL + Bernstein $P(2^{23})$ product tree in Stage 5A, double-buffered Metal GPU 4D lattice siever + Bernstein $P_g(2^{18})$ survivor tree in Stage 5B).

## Directory Layout

```text
MNT4-126/
├── README.md
├── src/        # C++20, Metal, CUDA, Python, and shell source files
├── bin/        # Compiled macOS native binaries (siever, filter, linalg, descent)
├── data/       # Precomputed SexTNFS artifacts (vlogs.bin, relations_final.txt, targets.json, ...)
├── keys/       # Recovered private keys (d_hex per round)
├── proofs/     # Verified RFC 6979 ECDSA-SHA256 submission payloads
└── backup/     # Archival backup of precomputed Stage 3-4 artifacts
```

## Curve & Polynomial Setup

- **Curve**: $E/\mathbb{F}_p: y^2 = x^3 - 3x + b$, embedding degree $k = 4$, prime order $r = x^2 + 1$, $p = x^2 - x + 1$ with $x = 8261653936315654576$.
- **Tower field**: $\mathbb{F}_{p^4} = \mathbb{F}_p[t, Y] / (h(t),\, g(Y))$ where:
  - $h(t) = t^2 + t + 2$ ($D = -7$)
  - $g(Y) = Y^2 + (x + 5t)$
  - $f(Y) = Y^4 + (1 + 10t)Y^2 + (-49 - 20t)$

## Walkthrough: Full Pipeline (One-Time Precomputation)

Stages 1–4 are already complete for MNT4-126; the steps below document how the precomputation is built from scratch.

### 1. Build Binaries (macOS Apple Silicon)

```bash
clang++ -std=c++20 -O3 -mcpu=native -Isrc src/siever.mm  -o bin/siever  -framework Metal -framework Foundation -lpthread
clang++ -std=c++20 -O3 -mcpu=native -Isrc src/filter.cpp -o bin/filter  -lpthread
clang++ -std=c++20 -O3 -mcpu=native -Isrc src/linalg.mm  -o bin/linalg  -framework Metal -framework Foundation -lpthread
clang++ -std=c++20 -O3 -mcpu=native -Isrc src/descent.mm -o bin/descent -framework Metal -framework Foundation -lpthread
```

*(CUDA ports `src/sieve_cuda.cu`, `src/linalg_cuda.cu`, and `src/run_cuda_burst.sh` are also included for multi-GPU bursts.)*

### 2. Stage 1–2: 4D Special-$q$ Lattice Sieving

Collect smooth relations $(a_0 + a_1 t) + (b_0 + b_1 t)Y$ across disjoint 4D lattice tiles until filtering shows positive excess:

```bash
./src/run_sieve.sh
```

### 3. Stage 3: Filtering, Ideal Decomposition & Schirokauer Maps

Prune singletons, run Markowitz structured Gaussian elimination (SGE), and append 126-bit Schirokauer map columns mod $r$:

```bash
./bin/filter --in data/relations_final.txt --max-lf 16777216 --max-lg 33554432 --build-matrix --out-dir data
```

### 4. Stage 4: Sparse Linear Algebra mod $r$

Run GPU Wiedemann + FLINT Half-GCD Berlekamp-Massey (`src/flint_bm.py`) and back-substitute all virtual logarithms into `data/vlogs.bin` (1,919,916 ideals):

```bash
./bin/linalg --dir data --src-dir src
```

### One-Time GPU Compute & Cost (Runpod)

Stages 1–4 were executed via a one-time CUDA burst on Runpod Secure Cloud (Dec 8–9, 2026) alongside local Apple Silicon sieving:

| GPU | Pods (GPUs) | Rate | GPU-Hours | Cost (incl. disk) |
| --- | --- | --- | --- | --- |
| NVIDIA RTX 5090 | 5 (5) | $1.39/hr | 9.80 | $13.69 |
| NVIDIA RTX PRO 6000 Blackwell (Server) | 3 (4) | $2.69/hr | 5.19 | $14.00 |
| NVIDIA RTX 4090 | 1 (1) | $0.89/hr | 1.83 | $1.64 |
| NVIDIA RTX PRO 4500 Blackwell (Server) | 1 (1) | $0.72/hr | 0.96 | $0.70 |
| **Total** | **10 (11)** | — | **17.78** | **$30.03** |

*(GPU compute: $29.91; pod disk: $0.12. Daily Stage 5 solves run 100% locally on Apple Silicon at $0.)*

---

## Fast Daily Solve (~5–10 Seconds on Apple Silicon)

With `data/vlogs_full.bin` (2,457,196 resolved ideals, built once via `./bin/descent --build-cache` and incrementally enrichable via `--enrich-rels <file>`) and `data/vl_g_cache.bin` precomputed, solving any new daily challenge from [ecdlp.live/curve/mnt4-126](https://ecdlp.live/curve/mnt4-126) is a single command:

```bash
python3 src/daily_solve.py --submit
```

To snipe the next midnight UTC round drop automatically (pre-warms Metal shaders, `vlogs_full.bin`, Bernstein trees, and the 15-thread pool 15s before `00:00:00 UTC`, polls with cache-busting at `23:59:59 UTC`, and solves + verifies + signs in-process with `< 15 ms` overhead):

```bash
caffeinate -is python3 src/daily_solve.py --wait-next --submit
```

### Manual 3-Step Pipeline

1. **Compute Tate Pairing Targets** (`data/targets.json`):
   ```bash
   python3 src/pairing_mnt4_126.py --round <ROUND> --qx <Qx_HEX> --qy <Qy_HEX>
   ```
2. **Stage 5 Individual Logarithm Descent** (ARM64 NEON 8D LLL + Bernstein $P(2^{23})$ product tree + in-process `libflint` Stage 5A; double-buffered Metal GPU 4D special-$q$ lattice siever `src/descent_sieve.metal` + persistent thread pool + Bernstein $P_g(2^{18})$ survivor tree Stage 5B):
   ```bash
   ./bin/descent --dir data --src-dir src
   ```
   *(Run `./bin/descent --verify-math` to self-test modular arithmetic, degree-3 norms, FLINT, $P(2^{23})$, and $P_g(2^{18})$ with $p^2$ multiplicity.)*
3. **Verify $d \cdot G = Q$ and Submit Proof**:
   ```bash
   python3 src/prove.py --d <D_HEX> --handle DrWhax --round <ROUND> --submit
   ```

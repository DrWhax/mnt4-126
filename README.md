# MNT4-126 SexTNFS Solver

End-to-end **Special Extended Tower Number Field Sieve (SexTNFS)** solver for the [ecdlp.live](https://ecdlp.live/curve/mnt4-126) **MNT4-126** pairing-friendly curve ($k = 4$, 126-bit prime order $r$, 504-bit target field $\mathbb{F}_{p^4}^*$).

Because Stages 1–4 depend only on the curve and target field (not the daily public key $Q$), the precomputed virtual logarithm database (`data/vlogs.bin`) and relation set (`data/relations_final.txt`) can be reused to break any new daily round on CPU in **~5–10 minutes**.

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
clang++ -std=c++20 -O3 -Isrc src/siever.mm  -o bin/siever  -framework Metal -framework Foundation -lpthread
clang++ -std=c++20 -O3 -Isrc src/filter.cpp -o bin/filter  -lpthread
clang++ -std=c++20 -O3 -Isrc src/linalg.mm  -o bin/linalg  -framework Metal -framework Foundation -lpthread
clang++ -std=c++20 -O3 -Isrc src/descent.cpp -o bin/descent -lpthread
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

---

## Fast Daily Solve (~5–10 Minutes on CPU)

With `data/vlogs.bin` and `data/relations_final.txt` already precomputed, solving a new daily challenge from [ecdlp.live/curve/mnt4-126](https://ecdlp.live/curve/mnt4-126) takes 3 steps:

### Step 1: Compute Tate Pairing Targets

Map $G, Q \in E(\mathbb{F}_p)[r]$ into $\mu_r \subset \mathbb{F}_{p^4}^*$ via $g_T = e_T(G, Q_2)$ and $h_T = e_T(Q, Q_2)$, verify bilinearity, and write `data/targets.json`:

```bash
python3 src/pairing_mnt4_126.py --round <ROUND> --qx <Qx_HEX> --qy <Qy_HEX>
```

### Step 2: Stage 5 Individual Logarithm Descent

Run 8D LLL degree-3 initial smoothing (assisted by `python-flint` via `src/flint_smooth.py`) and recursive 4D special-$q$ descent into `data/vlogs.bin`:

```bash
./bin/descent --dir data --src-dir src
```

This prints the recovered 126-bit private key `d (hex)`.

### Step 3: Verify $d \cdot G = Q$ and Submit Proof

Verify the key on-curve, sign the canonical `ecdlp.live` message using RFC 6979 low-$s$ ECDSA-SHA256 (IEEE P1363), archive the key in `keys/` and proof in `proofs/`, and submit:

```bash
python3 src/prove.py --d <D_HEX> --handle DrWhax --round <ROUND> --submit
```

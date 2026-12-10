#!/usr/bin/env bash
# End-to-end MNT4-126 SexTNFS solver pipeline (Apple M5 Pro Metal GPU + 15-Core CPU)
# 1. Multi-tile Metal+CPU 4D Special-q Lattice Siever -> relations.txt (stops at EXCESS >= +100)
# 2. Exact Ideal Decomposition + Markowitz SGE + 126-bit Schirokauer Maps -> matrix.bin
# 3. Metal GPU Wiedemann Linear Algebra mod r + Back-substitution -> vlogs.bin
# 4. 8D LLL Initial Smoothing + Recursive 4D Special-q Descent -> private key d
# 5. RFC 6979 ECDSA-SHA256 P1363 Proof Generation & Local Verification
set -euo pipefail

DIR="/Users/user/dev/MNT4-126"
SRC="$DIR/src"
BIN="$DIR/bin"
DATA="$DIR/data"
HANDLE="${1:-DrWhax}"
T_START=$(date +%s)

echo "=== [Stage 1-2] Running Multi-Tile Metal+CPU 4D Lattice Siever ==="
"$SRC/run_sieve.sh"

# Pick whichever LP cutoff has EXCESS >= 100 (prefer tighter 8M/16M for smaller matrix!)
LF=16777216
LG=33554432
out_small=$("$BIN/filter" --in "$DATA/relations.txt" --max-lf 8388608 --max-lg 16777216 | grep "EXCESS" || true)
ex_small=$(echo "$out_small" | sed -E 's/.*EXCESS = ([+-]?[0-9]+).*/\1/')
if [ -n "$ex_small" ] && [ "$ex_small" -ge 100 ] 2>/dev/null; then
    LF=8388608
    LG=16777216
fi

echo "=== [Stage 3] Building Core Matrix & 126-bit Schirokauer Maps (Lf=$LF, Lg=$LG) ==="
"$BIN/filter" --in "$DATA/relations.txt" --max-lf "$LF" --max-lg "$LG" --build-matrix --out-dir "$DATA"

echo "=== [Stage 4] Running Metal GPU Wiedemann Linear Algebra mod r ==="
"$BIN/linalg" --dir "$DATA" --src-dir "$SRC"

echo "=== [Stage 5] Running Individual Logarithm Descent ==="
DESCENT_OUT=$("$BIN/descent" --dir "$DATA" --src-dir "$SRC" | tee /dev/tty)
D_HEX=$(echo "$DESCENT_OUT" | grep "d (hex)" | awk '{print $4}')
if [ -z "$D_HEX" ]; then
    echo "ERROR: Failed to parse recovered private key d!"
    exit 1
fi

echo "=== [Stage 6] Verifying d*G == Q and Auto-Submitting Proof (handle=$HANDLE) ==="
T_END=$(date +%s)
COMP_MS=$(( (T_END - T_START) * 1000 ))
python3 "$SRC/prove.py" --d "$D_HEX" --handle "$HANDLE" --compute-ms "$COMP_MS" --submit

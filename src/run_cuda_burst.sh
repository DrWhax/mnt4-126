#!/usr/bin/env bash
# Full automated MNT4-126 SexTNFS Multi-GPU CUDA Burst Solver on Runpod!
set -euo pipefail

DIR="/workspace/mnt4"
cd "$DIR"
HANDLE="${1:-DrWhax}"
T_START=$(date +%s)

echo "=== [1/6] Compiling CUDA & C++20 Binaries ==="
[ -x ./siever_cuda ] && [ ./siever_cuda -nt sieve_cuda.cu ] || nvcc -std=c++20 -O3 -arch=sm_120 sieve_cuda.cu -o siever_cuda -lpthread
[ -x ./linalg_cuda ] && [ ./linalg_cuda -nt linalg_cuda.cu ] || nvcc -std=c++20 -O3 -arch=sm_120 linalg_cuda.cu -o linalg_cuda -lpthread
[ -x ./filter ] && [ ./filter -nt filter.cpp ] || g++ -std=c++20 -O3 -march=native filter.cpp -o filter -lpthread
[ -x ./descent ] && [ ./descent -nt descent.cpp ] || g++ -std=c++20 -O3 -march=native descent.cpp -o descent -lpthread
echo "=== Compilation complete! ==="

RELS="$DIR/relations.txt"
touch "$RELS"

check_excess() {
    echo ">>> Checking filter excess on $(wc -l < "$RELS") unique relations..."
    for pair in "8388608 16777216" "16777216 33554432" "25165824 50331648" "33554432 67108864"; do
        lf=${pair% *}; lg=${pair#* }
        out=$(./filter --in "$RELS" --max-lf "$lf" --max-lg "$lg" | grep "EXCESS" || true)
        echo "  [Lf=$lf Lg=$lg] $out"
        ex=$(echo "$out" | sed -E 's/.*EXCESS = ([+-]?[0-9]+).*/\1/')
        if [ -n "$ex" ] && [ "$ex" -ge 100 ] 2>/dev/null; then
            echo ">>> TARGET EXCESS REACHED ($ex >= 100) at Lf=$lf Lg=$lg!"
            echo "$lf $lg" > "$DIR/.winning_lp"
            return 0
        fi
    done
    return 1
}

NTHREADS=$(nproc 2>/dev/null || echo 16)
if [ "$NTHREADS" -gt 32 ]; then NTHREADS=32; fi
COMMON="--skew 4.5 --sieve-bf 131072 --sieve-bg 262144 --bf 262144 --bg 524288 --lf 33554432 --lg 67108864 --lpf 4 --lpg 5 --tf 57 --tg 97 --batch 64 --threads $NTHREADS --max-rels 3000000 --out $RELS"

echo "=== [2/6] Multi-GPU CUDA 4D Lattice Sieving ==="
rm -f "$DIR/.winning_lp"
for pass in \
  "0 16384 33554432" \
  "0 33554433 67108864" \
  "1 4000000 33554432" \
  "1 33554433 67108864" \
  "3 4000000 33554432" \
  "3 33554433 67108864" \
  "5 4000000 33554432" \
  "5 33554433 67108864" \
  "7 4000000 33554432" \
  "7 33554433 67108864" \
  "2 4000000 33554432" \
  "2 33554433 67108864" \
  "4 4000000 33554432" \
  "4 33554433 67108864" \
  "6 4000000 33554432" \
  "6 33554433 67108864" \
  "8 8000000 67108864" \
  "9 8000000 67108864" \
  "10 8000000 67108864" \
  "11 8000000 67108864" \
  "12 8000000 67108864" \
  "13 8000000 67108864" \
  "14 8000000 67108864" \
  "15 8000000 67108864"
do
    read -r tile qmin qmax <<< "$pass"
    echo ">>> Running Tile $tile, q in [$qmin, $qmax]..."
    ./siever_cuda $COMMON --tile "$tile" --qmin "$qmin" --qmax "$qmax"
    if check_excess; then
        break
    fi
done

if [ ! -f "$DIR/.winning_lp" ]; then
    echo "ERROR: Completed all passes without reaching EXCESS >= 100!"
    exit 1
fi

read -r LF LG < "$DIR/.winning_lp"
echo "=== [3/6] Building Core Matrix & Schirokauer Maps (Lf=$LF, Lg=$LG) ==="
./filter --in "$RELS" --max-lf "$LF" --max-lg "$LG" --build-matrix --out-dir "$DIR"

echo "=== [4/6] CUDA GPU Wiedemann Linear Algebra mod r ==="
./linalg_cuda --dir "$DIR"

echo "=== [5/6] Individual Logarithm Descent ==="
DESCENT_OUT=$(./descent --dir "$DIR" 2>&1 | tee "$DIR/descent.log")
echo "$DESCENT_OUT"
D_HEX=$(echo "$DESCENT_OUT" | grep "d (hex)" | awk '{print $4}')
echo "RECOVERED_D=$D_HEX" > "$DIR/recovered_key.txt"

echo "=== [6/6] Verifying d*G == Q and Auto-Submitting Proof (handle=$HANDLE) ==="
T_END=$(date +%s)
COMP_MS=$(( (T_END - T_START) * 1000 ))
sed -i 's|/Users/user/dev/MNT4-126|/workspace/mnt4|g' prove.py
python3 prove.py --d "$D_HEX" --handle "$HANDLE" --compute-ms "$COMP_MS" --submit
echo "=== ALL DONE! MNT4-126 BROKEN & SUBMITTED! ==="

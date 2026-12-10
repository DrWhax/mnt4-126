#!/usr/bin/env bash
set -euo pipefail

DIR="/Users/user/dev/MNT4-126"
RELS="$DIR/data/relations.txt"
SIEVER="$DIR/bin/siever"
FILTER="$DIR/bin/filter"
DONE_FILE="$DIR/.sieve_passes_done"
touch "$DONE_FILE"

check_excess() {
    echo ">>> Checking filter excess on $(wc -l < "$RELS") unique relations..."
    for pair in "8388608 16777216" "16777216 33554432"; do
        lf=${pair% *}; lg=${pair#* }
        out=$("$FILTER" --in "$RELS" --max-lf "$lf" --max-lg "$lg" | grep "EXCESS" || true)
        echo "  [Lf=$lf Lg=$lg] $out"
        ex=$(echo "$out" | sed -E 's/.*EXCESS = ([+-]?[0-9]+).*/\1/')
        if [ -n "$ex" ] && [ "$ex" -ge 100 ] 2>/dev/null; then
            echo ">>> TARGET EXCESS REACHED ($ex >= 100) at Lf=$lf Lg=$lg! STOPPING SIEVE!"
            exit 0
        fi
    done
}

COMMON="--prime-sq --skew 1.5 --sieve-bf 131072 --sieve-bg 262144 --bf 262144 --bg 524288 --lf 16777216 --lg 33554432 --lpf 2 --lpg 3 --tf 52 --tg 87 --batch 64 --max-rels 2000000 --max-sq 2000000 --out $RELS"

run_pass() {
    local tag="$1"
    local tile="$2"
    local qmin="$3"
    local qmax="$4"
    if grep -qx "$tag" "$DONE_FILE" 2>/dev/null; then
        echo "=== SKIP (already done): $tag ==="
        return
    fi
    echo "=== PASS [$tag]: Tile $tile, q in [$qmin, $qmax] ==="
    "$SIEVER" $COMMON --tile "$tile" --qmin "$qmin" --qmax "$qmax"
    echo "$tag" >> "$DONE_FILE"
    check_excess
}

# Resume Pass 1 (Tile 0 already completed up to q=12,112,447!)
run_pass "t0_12M_16M" 0 12100000 16777216
run_pass "t0_16M_32M" 0 16777217 33554432

# Face-adjacent tiles 1..7 (0% overlap with Tile 0!)
for t in 1 2 3 4 5 6 7; do
    run_pass "t${t}_16k_16M" "$t" 16384 16777216
done
for t in 1 2 3 4 5 6 7; do
    run_pass "t${t}_16M_32M" "$t" 16777217 33554432
done

# Edge-adjacent tiles 8..15
for t in 8 9 10 11 12 13 14 15; do
    run_pass "t${t}_16k_16M" "$t" 16384 16777216
done
for t in 8 9 10 11 12 13 14 15; do
    run_pass "t${t}_16M_32M" "$t" 16777217 33554432
done

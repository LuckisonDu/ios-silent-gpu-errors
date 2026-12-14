#!/bin/bash
# Klaxon overhead on a Mac: per model, alternate processes without / with Klaxon (ABAB...), each process
# loads the model, runs WARMUP untimed and N timed calls (cpuAndGPU), and writes one JSONL file.
# Run on the Mac from the bench directory (pkg/ = this package, models/<name>/{probe,compiled}).
# Note: written with AI assistance (Claude).
# ======== edit here ========
OUT=${OUT:-runs/$(date +%m%d_%H%M)}
PROCS=${PROCS:-5}                 # processes per arm
WARMUP=${WARMUP:-5}
N=${N:-30}
MODELS=${MODELS:-"depthanything_v2_small detr_r50_seg mobileclip_blt whisper_medium_enc sd21base_pal_unet"}
# SAM2.1-L takes ~7.6 s per call on the M4; it gets a reduced design (same process count, fewer calls)
SAM_WARMUP=${SAM_WARMUP:-1}
SAM_N=${SAM_N:-2}
# ===========================
BIN=./pkg/.build/release/klaxon-bench
mkdir -p "$OUT"
sw_vers > "$OUT/sw_vers.txt"; sysctl -n machdep.cpu.brand_string > "$OUT/cpu.txt"; date -u '+%F %T' > "$OUT/start_utc.txt"
wait_idle() {   # do not compete with an iOS build on this machine
  while pgrep -q xcodebuild || pgrep -q swift-frontend; do echo "  build running, waiting $(date +%T)"; sleep 30; done
}
run_model() {   # $1 = model, $2 = warmup, $3 = n
  local m=$1 M=models/$1/compiled/model.mlmodelc
  [ -d "$M" ] || M=models/$1/probe/model.mlmodelc
  mkdir -p "$OUT/$m"
  local t0=$(date +%s)
  for p in $(seq 1 $PROCS); do
    for hook in 0 1; do
      wait_idle
      KB_DIR=models/$m/probe KB_MODEL=$PWD/$M KB_HOOK=$hook KB_WARMUP=$2 KB_N=$3 \
        KB_OUT="$OUT/$m/p${p}_h${hook}.jsonl" KB_TAG="$m p$p" $BIN >> "$OUT/$m/log.txt" 2>&1
    done
  done
  echo "$m wall $(( $(date +%s) - t0 )) s" | tee -a "$OUT/wall.txt"
}
for m in $MODELS; do run_model $m $WARMUP $N; done
run_model sam21_large $SAM_WARMUP $SAM_N
date -u '+%F %T' > "$OUT/end_utc.txt"
echo "done -> $OUT"

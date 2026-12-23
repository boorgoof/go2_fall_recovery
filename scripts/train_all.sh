#!/usr/bin/env bash
# P3.3: train every (variant, seed) of the study, one after the other.
#   scripts/train_all.sh                      # Priv + Sym, seeds 0 1 2
#   VARIANTS="Priv" SEEDS="0" scripts/train_all.sh
#   INIT=priv ITERS=1500 VARIANTS="DR DRGentle" scripts/train_all.sh   # P3.7, two-stage DR (docs/dr_plan.md)
# Same task (reward v2, docs/reward_log.md), number of environments and iterations for every run;
# only the critic's observations (variant) and the seed change.  Runs whose final checkpoint
# already exists are skipped, so the queue can be restarted.  Seeds are interleaved across variants.
set -uo pipefail
cd "$(dirname "$0")/.."
VARIANTS="${VARIANTS:-Priv Sym}"
SEEDS="${SEEDS:-0 1 2}"
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-2500}"
# INIT=priv: start seed k from results/policies/priv_seed<k>/model_2499.pt and train ITERS more
# iterations (two-stage DR, docs/dr_plan.md); the iteration count continues from 2499.
INIT="${INIT:-}"
LAST=$(( ${INIT:+2499} + ITERS - 1 ))   # the loaded checkpoint is iteration 2499
mkdir -p results/train_logs
for seed in $SEEDS; do
  for v in $VARIANTS; do
    case "$v" in Priv) exp=getup_go2_priv ;; Sym) exp=getup_go2_sym ;;
      DR) exp=getup_go2_dr ;; DRGentle) exp=getup_go2_dr_gentle ;; esac
    run="seed${seed}"
    if ls logs/rsl_rl/$exp/*_"$run"/model_${LAST}.pt >/dev/null 2>&1; then
      echo "[train_all] $exp $run: done, skipping"; continue
    fi
    echo "[train_all] $(date -Is) start $exp $run"
    start=$(date +%s)
    ./run.sh isaaclab:train --rl_library rsl_rl --task "Getup-Go2-$v" \
        --external_callback getup.register \
        --num_envs "$NUM_ENVS" --max_iterations "$ITERS" --seed "$seed" --run_name "$run" \
        ${INIT:+--checkpoint results/policies/${INIT}_seed${seed}/model_2499.pt} \
        > "results/train_logs/${exp}_${run}.log" 2>&1
    code=$?
    echo "[train_all] $(date -Is) end $exp $run exit=$code wall_s=$(( $(date +%s) - start ))"
  done
done
echo "[train_all] queue finished"

#!/bin/bash
# Step-acceptance experiment (docs/2026-12-06_step_accept_rl_design.md), in order:
#
#   ./steprl.sh gate01    gates 0 and 1: cache check, model pair
#   ./steprl.sh gate2     fixed-threshold sweep (also gives gate 5)
#   ./steprl.sh gate34    gates 3 and 4: where S fails, and whether features predict it
#   ./steprl.sh cost      (optional) time model for the training reward
#   ./steprl.sh train     PPO, 3 lambdas x 3 seeds
#   ./steprl.sh final     test-set comparison of all methods
#
# Do not go on when a gate fails. Raw outputs go to $OUT (git-ignored); copy the
# summary.md / results.json of each stage into results/<date>_<name>/ by hand.
set -e

S=${S:-Qwen/Qwen2.5-VL-3B-Instruct}
L=${L:-Qwen/Qwen2.5-VL-7B-Instruct}
GPU=${GPU:-cuda:0}
DATA=${DATA:-chartqa}
OUT=${OUT:-vispec_data/steprl}
CKPT=${CKPT:-rl_ckpt/steprl}
N_GATE=${N_GATE:-300}      # questions per dataset for gates 0-2
N_CF=${N_CF:-1000}         # questions for gate 3 (needs 100-200 where S is wrong and L is right)
N_TEST=${N_TEST:-1000}
TAUS=${TAUS:-"1 3 5 7 9"}
LAMS=${LAMS:-"0.1 0.3 1.0"}
SEEDS=${SEEDS:-"0 1 2"}
M="--small $S --large $L --device $GPU"
FIXED=$(for t in $TAUS; do printf "fixed:%s," "$t"; done)

case "${1:-help}" in
gate01)
    python -m vispec.steprl.run $M --datasets $DATA --split val --num $N_GATE \
        --methods s_only,l_only,accept_all --out $OUT/gate01
    python -m vispec.steprl.report --records $OUT/gate01/records.jsonl --out $OUT/gate01
    ;;
gate2)
    python -m vispec.steprl.run $M --datasets $DATA --split val --num $N_GATE \
        --methods "${FIXED%,}" --out $OUT/gate2
    python -m vispec.steprl.report --records $OUT/gate01/records.jsonl $OUT/gate2/records.jsonl --out $OUT/gate2
    ;;
gate34)
    # train split: the gate-4 classifier is later used as a baseline, so it must not see val/test
    python -m vispec.steprl.run $M --datasets $DATA --split train --num $N_CF --counterfactual --out $OUT/gate34
    python -m vispec.steprl.report --records $OUT/gate34/records.jsonl --out $OUT/gate34
    ;;
cost)
    python -m vispec.steprl.cost --records $OUT/gate01/records.jsonl $OUT/gate2/records.jsonl --out $OUT/cost.json
    ;;
train)
    for lam in $LAMS; do for seed in $SEEDS; do
        python -m vispec.steprl.train $M --datasets $DATA --lam $lam --seed $seed \
            --ref-cache $CKPT/ref_l_only.jsonl --save-dir $CKPT/lam${lam}_s${seed}
    done; done
    ;;
final)
    # Fill in what was chosen on the validation split before running this:
    #   POLICIES  comma separated "policy:<path>" entries (best checkpoint per lambda)
    #   EXTRA     e.g. "type_rule:8:5,router:-0.3"
    METHODS="s_only,l_only,${FIXED%,},clf:$OUT/gate34/clf.json${EXTRA:+,$EXTRA}${POLICIES:+,$POLICIES}"
    python -m vispec.steprl.run $M --datasets $DATA --split test --num $N_TEST --methods "$METHODS" --out $OUT/final
    python -m vispec.steprl.report --records $OUT/final/records.jsonl --ref ${REF:-fixed:7} --out $OUT/final
    ;;
*)
    sed -n '2,12p' "$0"
    ;;
esac

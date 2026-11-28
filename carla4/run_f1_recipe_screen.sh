#!/usr/bin/env bash
# Screen ghost-detector training recipes against an F1 objective.
#
# The official RGD test split is never touched here. Training and validation
# both come from the scenario-disjoint split built by make_scenario_split.py,
# whose validation scenarios are held out of training: that is the only way
# to compare recipes on *unseen scenes* before spending the test split on a
# single final number.
#
#   ./run_f1_recipe_screen.sh train <recipe> <seed>
#   ./run_f1_recipe_screen.sh summary
#
# Recipes differ only in epochs, checkpoint-selection metric and loss, so any
# difference between them is attributable to the recipe and not to the data.
#
# Run inside tmux with the PCLA environment:
#   tmux new -d -s screen './run_f1_recipe_screen.sh train long80 42'

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

DATA="${DATA:-/storage/vaibhav/s2r_results/ghost_real_scenario_val}"
PRETRAINED="${PRETRAINED:-/storage/vaibhav/s2r_results/ft_matched_v1/best_detector.pt}"
OUT="${OUT:-/storage/vaibhav/s2r_results/f1_study/screen}"
PYTHON="${PYTHON:-/home/iiitd/anaconda3/envs/PCLA/bin/python}"
WORKERS="${WORKERS:-4}"
CACHE="${CACHE:-96}"

recipe_args() {
    case "$1" in
        base30)
            EPOCHS=30
            SELECT_METRIC=auroc
            LOSS=bce
            ;;
        long80)
            EPOCHS=80
            SELECT_METRIC=auroc
            LOSS=bce
            ;;
        long80auprc)
            EPOCHS=80
            SELECT_METRIC=auprc
            LOSS=bce
            ;;
        long80f1)
            EPOCHS=80
            SELECT_METRIC=best_f1
            LOSS=bce
            ;;
        long80focal)
            EPOCHS=80
            SELECT_METRIC=auroc
            LOSS=focal
            ;;
        *)
            echo "[fail] unknown recipe '$1'" >&2
            exit 2
            ;;
    esac
}

train_recipe() {
    local recipe="$1"
    local seed="$2"
    recipe_args "$recipe"
    local run="$OUT/${recipe}_s${seed}"
    mkdir -p "$run"

    if [[ -f "$run/best_detector.pt" ]]; then
        echo "[skip] $recipe seed $seed already trained"
    else
        echo "[train] $recipe seed $seed -> $run"
        "$PYTHON" -u train_radar_ghost_detector.py \
            --data "$DATA" \
            --output "$run" \
            --pretrained "$PRETRAINED" \
            --seed "$seed" \
            --epochs "$EPOCHS" \
            --batch-size 16 \
            --num-workers "$WORKERS" \
            --cache-sequences "$CACHE" \
            --learning-rate 0.0003 \
            --backbone-lr-scale 0.1 \
            --freeze-backbone-epochs 3 \
            --select-metric "$SELECT_METRIC" \
            --loss "$LOSS" \
            --label-smoothing 0.02 \
            --weight-decay 0.0001 \
            --max-real-fpr 0.99 \
            --early-stop-patience 0 \
            > "$run/train.log" 2>&1 \
            || { echo "[fail] $recipe seed $seed (see $run/train.log)" >&2; return 1; }
    fi

    # Score with the same azimuth-mirror TTA the final dump uses, so recipe
    # numbers are comparable with the leaderboard rather than with the
    # untransformed train-time validation.
    if [[ -f "$run/val_tta.json" ]]; then
        echo "[skip] $recipe seed $seed already scored"
    else
        echo "[eval ] $recipe seed $seed"
        "$PYTHON" -u evaluate_radar_ghost_detector.py \
            --data "$DATA" \
            --checkpoint "$run/best_detector.pt" \
            --split val \
            --tta \
            --batch-size 32 \
            --num-workers 2 \
            --output "$run/val_tta.json" \
            > "$run/eval.log" 2>&1 \
            || { echo "[fail] eval $recipe seed $seed" >&2; return 1; }
    fi
}

summary() {
    "$PYTHON" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
runs = sorted(root.glob("*_s*/training_summary.json"))
if not runs:
    raise SystemExit(f"no runs under {root}")

print(f"{'run':22s} {'epochs':>6s} {'auprc':>7s} {'auroc':>7s} "
      f"{'bestF1':>7s} {'TTA_auprc':>9s} {'TTA_auroc':>9s} {'TTA_bestF1':>10s} {'min':>5s}")
for path in runs:
    summary = json.loads(path.read_text())
    arguments = summary.get("arguments", {})
    confusion = summary.get("best_validation_confusion_matrix", {})
    best_f1 = confusion.get("best_f1", {}).get("f1", float("nan"))
    tta = path.parent / "val_tta.json"
    tta_auprc = tta_auroc = tta_best = float("nan")
    if tta.exists():
        block = json.loads(tta.read_text())
        tta_auprc = block["auprc"]
        tta_auroc = block["auroc"]
        tta_best = block["best_f1"]
    print(
        f"{path.parent.name:22s} {arguments.get('epochs', 0):6d} "
        f"{summary['best_validation_auprc']:7.4f} "
        f"{summary['best_validation_auroc']:7.4f} {best_f1:7.4f} "
        f"{tta_auprc:9.4f} {tta_auroc:9.4f} {tta_best:10.4f} "
        f"{summary.get('elapsed_seconds', 0) / 60.0:5.1f}"
    )
PY
}

case "${1:-}" in
    train)
        train_recipe "${2:?recipe required}" "${3:?seed required}"
        ;;
    summary)
        summary
        ;;
    *)
        echo "usage: $0 train <recipe> <seed> | summary" >&2
        exit 1
        ;;
esac

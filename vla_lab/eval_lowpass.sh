#!/usr/bin/env bash
# Evaluate a SmolVLA checkpoint with a causal low-pass filter (EMA) on the arm joint targets.
# Same arguments as vla_lab/eval_smolvla.sh, plus --alpha (weight of the new target; 1 disables the filter).
#   ./vla_lab/eval_lowpass.sh --policy-path <pretrained_model> --output <EVAL_DIR> --alpha 0.45
#   ./vla_lab/eval_lowpass.sh --policy-path ... --output ... --alpha 0.45 --tasks "T1 T4" --episodes 3
# The scene, robot, cameras, 15 fps, success check, step limits and seeds are those of eval_smolvla.py:
# eval_lowpass.py runs that evaluator and only filters the arm target it sends to the robot.
set -euo pipefail
RBY_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RBY1_TRANSFER_ROOT="$RBY_PROJECT_DIR"
export PYTHONPATH="$RBY_PROJECT_DIR/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}"
TASKS="T1 T2 T3 T4 T5 T6 T7 T8 T9 T10"
OUTPUT=""
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tasks) TASKS="$2"; shift 2 ;;
        --output) OUTPUT="$2"; ARGS+=("$1" "$2"); shift 2 ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
[[ -n "$OUTPUT" ]] || { echo "--output is required" >&2; exit 2; }
for T in $TASKS; do
    "$RBY_PROJECT_DIR/run_python.sh" "$RBY_PROJECT_DIR/vla_lab/scripts/eval_lowpass.py" --task "$T" "${ARGS[@]}" \
        2>&1 | grep --line-buffered -E "^(POLICY|\[T|TASK_SUMMARY)|Error|Traceback" || true
    [[ -f "$OUTPUT/$T/summary.json" ]] || { echo "evaluation of $T failed (no $OUTPUT/$T/summary.json)" >&2; exit 1; }
done
"$RBY_PROJECT_DIR/run_python.sh" "$RBY_PROJECT_DIR/vla_lab/scripts/eval_summary.py" --output "$OUTPUT"

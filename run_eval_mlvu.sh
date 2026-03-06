#!/bin/bash
# ScoutSampler MLVU Evaluation Script
# Runs two parallel shards: GPU0 (first half) + GPU1 (second half), each with both models on same card.

cd /jiangwenjia/LongVideo/TrainSampler1

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export TOKENIZERS_PARALLELISM=false

# ── Defaults ──────────────────────────────────────────────────────────────────
CHECKPOINT="outputs/full_train_20260306_131611/epoch_20.pt"
DATASET="mlvu"    # mlvu | mlvu_test
MAX_SAMPLES=""    # limit for quick tests (empty = all)
OUTPUT_DIR=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --checkpoint)  CHECKPOINT="$2";  shift 2 ;;
        --dataset)     DATASET="$2";     shift 2 ;;
        --max-samples) MAX_SAMPLES="$2"; shift 2 ;;
        --output-dir)  OUTPUT_DIR="$2";  shift 2 ;;
        --help)
            echo "Usage: bash run_eval_mlvu.sh [OPTIONS]"
            echo "  --checkpoint PATH   checkpoint to evaluate"
            echo "  --dataset NAME      mlvu | mlvu_test  (default: mlvu)"
            echo "  --max-samples N     limit samples for quick tests"
            echo "  --output-dir DIR    output directory (default: auto)"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ ! -f "$CHECKPOINT" ]; then
    echo "Error: checkpoint not found: $CHECKPOINT"; exit 1
fi

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="${OUTPUT_DIR:-eval_results/${DATASET}_${TIMESTAMP}}"
mkdir -p "$OUTPUT_DIR"

# ── Get dataset size ───────────────────────────────────────────────────────────
TOTAL=$(python - <<PYEOF 2>/dev/null | tail -1
import sys
sys.path.insert(0, '/jiangwenjia/LongVideo/BaselineDesign')
if '${DATASET}' == 'mlvu':
    from mlvu_dataset import MLVUDataset
    print(len(MLVUDataset('/jiangwenjia/data/MLVU/MLVU/json', '/jiangwenjia/data/MLVU/MLVU/video')))
else:
    from mlvu_test_dataset import MLVUTestDataset
    print(len(MLVUTestDataset()))
PYEOF
)

# Apply --max-samples cap
if [ -n "$MAX_SAMPLES" ] && [ "$MAX_SAMPLES" -lt "$TOTAL" ]; then
    TOTAL=$MAX_SAMPLES
fi

SPLIT=$((TOTAL / 2))

echo "========================================="
echo "ScoutSampler MLVU Parallel Evaluation"
echo "========================================="
echo "Checkpoint : $CHECKPOINT"
echo "Dataset    : $DATASET  ($TOTAL samples)"
echo "GPU 0      : samples   0 ~ $((SPLIT-1))  (ScoutSampler+Qwen on cuda:0)"
echo "GPU 1      : samples $SPLIT ~ $((TOTAL-1))  (ScoutSampler+Qwen on cuda:1)"
echo "Output     : $OUTPUT_DIR"
echo "========================================="

# ── Launch both shards in parallel ────────────────────────────────────────────
python eval_mlvu.py \
    --checkpoint "$CHECKPOINT" --dataset "$DATASET" \
    --scout-device cuda:0 --qwen-device cuda:0 \
    --start-idx 0 --max-samples $SPLIT \
    --no-visualizations --output-dir "${OUTPUT_DIR}/shard0" \
    > "${OUTPUT_DIR}/log_gpu0.txt" 2>&1 &
PID0=$!

python eval_mlvu.py \
    --checkpoint "$CHECKPOINT" --dataset "$DATASET" \
    --scout-device cuda:1 --qwen-device cuda:1 \
    --start-idx $SPLIT --max-samples $((TOTAL - SPLIT)) \
    --no-visualizations --output-dir "${OUTPUT_DIR}/shard1" \
    > "${OUTPUT_DIR}/log_gpu1.txt" 2>&1 &
PID1=$!

echo "Running  PID0=$PID0  PID1=$PID1"
echo "Logs: ${OUTPUT_DIR}/log_gpu0.txt  |  log_gpu1.txt"
echo ""

wait $PID0; E0=$?
wait $PID1; E1=$?

[ $E0 -ne 0 ] && echo "GPU0 shard failed (exit=$E0)"
[ $E1 -ne 0 ] && echo "GPU1 shard failed (exit=$E1)"
[ $((E0 + E1)) -ne 0 ] && exit 1

# ── Merge results ─────────────────────────────────────────────────────────────
python - "$OUTPUT_DIR" <<'PYEOF'
import json, sys
from pathlib import Path

base = Path(sys.argv[1])
samples = []
for shard in ["shard0", "shard1"]:
    f = base / shard / "results.json"
    if f.exists():
        samples.extend(json.load(open(f)).get("per_sample_results", []))

correct = sum(1 for s in samples if s.get("correct"))
errors  = sum(1 for s in samples if s.get("error"))
total   = len(samples)

per_task = {}
for s in samples:
    t = s.get("task_type", "unknown")
    per_task.setdefault(t, {"correct": 0, "total": 0})
    per_task[t]["total"] += 1
    if s.get("correct"):
        per_task[t]["correct"] += 1

merged = {
    "overall_accuracy": correct / total * 100 if total else 0,
    "correct_samples": correct, "total_samples": total, "error_samples": errors,
    "per_task_accuracy": {t: v["correct"]/v["total"]*100 for t, v in per_task.items()},
    "per_task_counts": per_task,
    "per_sample_results": samples,
}
json.dump(merged, open(base / "results.json", "w"), indent=2, ensure_ascii=False)

print(f"\n{'='*50}")
print(f"Overall : {merged['overall_accuracy']:.2f}%  ({correct}/{total})")
if errors:
    print(f"Errors  : {errors}")
print("Per-task:")
for t, v in sorted(per_task.items()):
    print(f"  {t:20s}  {v['correct']/v['total']*100:.2f}%  ({v['correct']}/{v['total']})")
print(f"\nResults : {base / 'results.json'}")
print(f"{'='*50}")
PYEOF

echo ""
echo "Done. Output: $OUTPUT_DIR"

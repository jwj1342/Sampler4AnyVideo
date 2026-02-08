#!/bin/bash
# ScoutSampler MLVU Evaluation Script
# Evaluates trained ScoutSampler models on MLVU and MLVU_test benchmarks

cd /jiangwenjia/LongVideo/TrainSampler1

# Environment variables
export CUDA_VISIBLE_DEVICES=0,1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export TOKENIZERS_PARALLELISM=false
export DECORD_EOF_RETRY_MAX=40960

# Configuration
CHECKPOINT_PATH="outputs/full_train_20260129_033717/epoch_2.pt"  # Path to checkpoint
DATASET="mlvu"           # Dataset: "mlvu" or "mlvu_test"
SCOUT_DEVICE="cuda:0"    # Device for ScoutSampler
QWEN_DEVICE="cuda:1"     # Device for Qwen2.5-VL
TOP_K=16                 # Number of buckets to select
TARGET_FPS=1.0           # Frame extraction FPS
MIN_BUCKET_DIST=10       # Minimum frames between buckets
MAX_SAMPLES=""           # Limit samples for testing (empty = all)

# Output directory (default: auto-generated with timestamp)
OUTPUT_DIR=""

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --checkpoint)
            CHECKPOINT_PATH="$2"
            shift 2
            ;;
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --max-samples)
            MAX_SAMPLES="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --help)
            echo "Usage: bash run_eval_mlvu.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --checkpoint PATH    Path to checkpoint (default: outputs/full_train_20260129_033717/epoch_2.pt)"
            echo "  --dataset NAME       Dataset: mlvu or mlvu_test (default: mlvu)"
            echo "  --max-samples N      Limit number of samples (default: all)"
            echo "  --output-dir DIR     Output directory (default: auto-generated)"
            echo "  --help               Show this help message"
            echo ""
            echo "Examples:"
            echo "  # Evaluate on MLVU dev set"
            echo "  bash run_eval_mlvu.sh --dataset mlvu"
            echo ""
            echo "  # Evaluate on MLVU test set"
            echo "  bash run_eval_mlvu.sh --dataset mlvu_test"
            echo ""
            echo "  # Quick test with 10 samples"
            echo "  bash run_eval_mlvu.sh --dataset mlvu --max-samples 10"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

echo "========================================="
echo "ScoutSampler MLVU Evaluation"
echo "========================================="
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Dataset: $DATASET"
echo "Scout device: $SCOUT_DEVICE"
echo "Qwen device: $QWEN_DEVICE"
echo "Top-k buckets: $TOP_K"
echo "Target FPS: $TARGET_FPS"
if [ -n "$MAX_SAMPLES" ]; then
    echo "Max samples: $MAX_SAMPLES"
else
    echo "Max samples: all"
fi
if [ -n "$OUTPUT_DIR" ]; then
    echo "Output dir: $OUTPUT_DIR"
else
    echo "Output dir: auto-generated"
fi
echo "========================================="
echo ""

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "Error: Checkpoint not found: $CHECKPOINT_PATH"
    exit 1
fi

# Build command
CMD="python eval_mlvu.py \
    --checkpoint $CHECKPOINT_PATH \
    --dataset $DATASET \
    --scout-device $SCOUT_DEVICE \
    --qwen-device $QWEN_DEVICE \
    --top-k $TOP_K \
    --target-fps $TARGET_FPS \
    --min-bucket-distance $MIN_BUCKET_DIST"

# Add optional arguments
if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max-samples $MAX_SAMPLES"
fi

if [ -n "$OUTPUT_DIR" ]; then
    CMD="$CMD --output-dir $OUTPUT_DIR"
fi

# Run evaluation
echo "Running evaluation..."
echo "Command: $CMD"
echo ""

eval $CMD

EXIT_CODE=$?

echo ""
echo "========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "Evaluation completed successfully!"
else
    echo "Evaluation failed with exit code: $EXIT_CODE"
fi
echo "========================================="

exit $EXIT_CODE

# Usage Examples:
#
# 1. Evaluate on MLVU dev set with default checkpoint
#    bash run_eval_mlvu.sh --dataset mlvu
#
# 2. Evaluate on MLVU test set
#    bash run_eval_mlvu.sh --dataset mlvu_test
#
# 3. Quick test with 10 samples
#    bash run_eval_mlvu.sh --dataset mlvu --max-samples 10
#
# 4. Evaluate specific checkpoint
#    bash run_eval_mlvu.sh --checkpoint outputs/best.pt --dataset mlvu
#
# 5. Custom output directory
#    bash run_eval_mlvu.sh --dataset mlvu --output-dir my_results

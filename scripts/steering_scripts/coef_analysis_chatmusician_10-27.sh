#!/bin/bash
set -e

# ====== Configuration ======
WORKSPACE_DIR="/home/xunyijiang/projects/music/Continues"
VECTORS_PATH="/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v4_prompt_context/chatmusician/vector_analysis_500/vectors_by_layer.pt"
MODEL_PATH="/deepfreeze/xunyijiang/models/ChatMusician"
OUTPUT_ROOT="/deepfreeze/xunyijiang/projects/composerito/results1026/coef_chatmusician"

# ====== Steering composers ======
STEERING_COMPOSERS='Bach Mozart Beethoven Chopin Rachmaninoff'

# ====== Coefficient range for analysis ======
ALPHAS='0.0 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.9 1.0'

# ====== Other parameters ======
STRENGTH=1.0
LAYER=29
MAX_NEW_TOKENS=1024
GPU_ID=2
SAMPLES_PER_GROUP=10

# ====== Prompt files for parallel processing (2 files, not 4) ======
PROMPT_FILES=(
    "composerito/utils/prompts/ChatMusicianPrompt_part1.txt"
    "composerito/utils/prompts/ChatMusicianPrompt_part2.txt"
)

mkdir -p "$WORKSPACE_DIR/logs"
cd "$WORKSPACE_DIR"

echo "=== ChatMusician Coefficient Analysis ==="
echo "GPU ID: $GPU_ID"
echo "Steering composers: $STEERING_COMPOSERS"
echo "Alpha range: $ALPHAS"
echo "Strength: $STRENGTH"
echo "Layer: $LAYER"
echo "Max new tokens: $MAX_NEW_TOKENS"
echo "Output root: $OUTPUT_ROOT"
echo ""

# Split prompts into 2 files if they don't exist
if [[ ! -f "${PROMPT_FILES[0]}" ]]; then
    echo "Splitting ChatMusicianPrompt.txt into 2 parts..."
    
    ORIGINAL_PROMPT="composerito/utils/prompts/ChatMusicianPrompt.txt"
    if [[ ! -f "$ORIGINAL_PROMPT" ]]; then
        echo "Error: $ORIGINAL_PROMPT not found!"
        exit 1
    fi
    
    # Count total lines (prompts)
    TOTAL_LINES=$(wc -l < "$ORIGINAL_PROMPT")
    LINES_PER_FILE=$(( (TOTAL_LINES + 1) / 2 ))  # Round up division by 2
    
    split -l "$LINES_PER_FILE" -d -a 1 "$ORIGINAL_PROMPT" "composerito/utils/prompts/ChatMusicianPrompt_part"
    
    # Rename files to match expected pattern
    for i in {0..1}; do
        if [[ -f "composerito/utils/prompts/ChatMusicianPrompt_part$i" ]]; then
            mv "composerito/utils/prompts/ChatMusicianPrompt_part$i" "composerito/utils/prompts/ChatMusicianPrompt_part$((i+1)).txt"
        fi
    done
    
    echo "Created 2 prompt files with ~$LINES_PER_FILE prompts each"
fi

# Verify prompt files exist and show line counts
echo "Prompt files:"
for i in "${!PROMPT_FILES[@]}"; do
    file="${PROMPT_FILES[$i]}"
    if [[ ! -f "$file" ]]; then
        echo "Error: Prompt file not found: $file"
        exit 1
    fi
    lines=$(wc -l < "$file")
    echo "  Part $((i+1)): $file ($lines prompts)"
done
echo ""

# Function to run one part
run_part() {
    local part_num=$1
    local prompts_file=$2
    local log_file="$WORKSPACE_DIR/logs/chatmusician_coef_part_${part_num}.log"
    
    echo "[Part $part_num] Processing $prompts_file"
    echo "[Part $part_num] Log file: $log_file"

    CUDA_VISIBLE_DEVICES=$GPU_ID python -m composerito.steer.chatmusician_steer_text \
        --model "$MODEL_PATH" \
        --vectors "$VECTORS_PATH" \
        --layer "$LAYER" \
        --steering-composers $STEERING_COMPOSERS \
        --alpha $ALPHAS \
        --strength "$STRENGTH" \
        --max-new "$MAX_NEW_TOKENS" \
        --prompts-path "$prompts_file" \
        --output-root "$OUTPUT_ROOT" \
        --samples-per-group "$SAMPLES_PER_GROUP" \
        --use-cache \
        > "$log_file" 2>&1

    echo "[Part $part_num] Finished"
}

# Export function and variables for parallel execution
export -f run_part
export WORKSPACE_DIR MODEL_PATH VECTORS_PATH OUTPUT_ROOT STEERING_COMPOSERS GPU_ID ALPHAS STRENGTH LAYER MAX_NEW_TOKENS

# Start 2 parallel processes
echo "Starting 2 parallel processes..."
PIDS=()

for i in {1..2}; do
    run_part $i "${PROMPT_FILES[$((i-1))]}" &
    PIDS+=($!)
    echo "Started Part $i (PID: ${PIDS[$((i-1))]})"
done

echo ""
echo "All processes started. PIDs: ${PIDS[@]}"
echo ""
echo "Monitor progress:"
echo "  # View all logs"
echo "  tail -f logs/chatmusician_coef_part_*.log"
echo ""
echo "  # View individual logs"
echo "  tail -f logs/chatmusician_coef_part_1.log"
echo "  tail -f logs/chatmusician_coef_part_2.log"
echo ""

# Wait for all processes to complete
echo "Waiting for all processes to complete..."
for i in "${!PIDS[@]}"; do
    pid=${PIDS[$i]}
    part_num=$((i + 1))
    echo "Waiting for Part $part_num (PID: $pid)..."
    wait $pid
    exit_code=$?
    if [[ $exit_code -eq 0 ]]; then
        echo "✓ Part $part_num completed successfully"
    else
        echo "✗ Part $part_num failed (exit code: $exit_code)"
    fi
done

echo ""
echo "🎉 All ChatMusician coefficient analysis experiments completed!"
echo ""

# Log file summary
echo "Log file summary:"
for i in {1..2}; do
    log_file="$WORKSPACE_DIR/logs/chatmusician_coef_part_${i}.log"
    if [[ -f "$log_file" ]]; then
        lines=$(wc -l < "$log_file")
        size=$(du -h "$log_file" | cut -f1)
        echo "  Part $i: $lines lines, $size"
    fi
done

echo ""
echo "Result file structure:"
echo "  $OUTPUT_ROOT/<timestamp>/composer=<prompt_composer>/steer_by_<steering_composer>/L${LAYER}_a<alpha>_s${STRENGTH}_maxnew${MAX_NEW_TOKENS}/"
echo "    ├── generated_<composer>.abc"
echo "    ├── generated_<composer>_raw.abc"
echo "    ├── generated_<composer>.xml"
echo "    ├── gen_meta.json"
echo "    └── pid.txt"
echo ""
echo "View logs:"
echo "  less logs/chatmusician_coef_part_N.log"
echo ""
echo "Next steps:"
echo "  1. Extract M3 embeddings:"
echo "     python -m composerito.utils.get_m3_embeddings_chatmusician --run_dir $OUTPUT_ROOT/<timestamp>"
echo ""
echo "  2. Extract baseline embeddings:"
echo "     python -m composerito.utils.extract_baselines_chatmusician --run_dir $OUTPUT_ROOT/<timestamp> --output baselines.pth"
echo ""
echo "  3. Run one-vs-all evaluation:"
echo "     python -m composerito.utils.one_vs_all_eval_chatmusician --run_dir $OUTPUT_ROOT/<timestamp> --baseline_dict baselines.pth"
echo "  3. Run one-vs-all evaluation:"
echo "     python -m composerito.utils.one_vs_all_eval_chatmusician --run_dir $OUTPUT_ROOT/<timestamp> --baseline_dict baselines.pth"

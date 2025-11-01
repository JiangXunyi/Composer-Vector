#!/bin/bash


set -e


WORKSPACE_DIR="/home/xunyijiang/projects/music/Continues"
EMBEDDING_PATH="/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v4_prompt_context/notagen/vector_analysis/vectors_by_layer.pt"
OUTPUT_ROOT="/deepfreeze/xunyijiang/projects/composerito/results1019/all_runs_notagen"
STEERING_COMPOSERS='Bach Beethoven Chopin Debussy Haydn Liszt Mozart Rachmaninoff Ravel Schubert Schumann'
GPU_ID=3
STRENGTHS="0.1 0.3 0.5 0.8"
LAYER=19
SAMPLES_PER_GROUP=10


mkdir -p "$WORKSPACE_DIR/logs"

cd "$WORKSPACE_DIR"

echo "GPU ID: $GPU_ID"
echo "Steering composers: $STEERING_COMPOSERS" 
echo "Strengths: $STRENGTHS"
echo "Output root: $OUTPUT_ROOT"
echo ""

# check files
PROMPT_FILES=(
    "composerito/utils/prompts/prompts_part1_simple.txt"
    "composerito/utils/prompts/prompts_part2_simple.txt"
    "composerito/utils/prompts/prompts_part3_simple.txt"
    "composerito/utils/prompts/prompts_part4_simple.txt"
)

for i in "${!PROMPT_FILES[@]}"; do
    file="${PROMPT_FILES[$i]}"
    if [[ ! -f "$file" ]]; then
        echo "error: no file found $file"
        exit 1
    fi
    lines=$(wc -l < "$file")
    echo "Part $((i+1)): $file ($lines prompts)"
done

echo ""

# 运行函数
run_part() {
    local part_num=$1
    local prompts_file=$2
    local log_file="$WORKSPACE_DIR/logs/steering_part_${part_num}.log"
    
    echo "[Part $part_num] process $prompts_file"
    echo "[Part $part_num] log file: $log_file"

    CUDA_VISIBLE_DEVICES=$GPU_ID python -m composerito.steer.steering_notagen_text \
    --strengths $STRENGTHS \
    --prompts-path "$prompts_file" \
    --steering-composers $STEERING_COMPOSERS \
    --use-mean \
    --embedding-path "$EMBEDDING_PATH" \
    --output-root "$OUTPUT_ROOT" \
    --abc-protected \
    --layer $LAYER \
    --samples-per-group $SAMPLES_PER_GROUP \
    --use-cache \
    > "$log_file" 2>&1

    echo "[Part $part_num] finished"
}

# 导出函数和变量
export -f run_part
export WORKSPACE_DIR EMBEDDING_PATH OUTPUT_ROOT STEERING_COMPOSERS GPU_ID STRENGTHS LAYER SAMPLES_PER_GROUP

# 并行启动4个进程
echo "Starting 4 parallel processes..."
PIDS=()

for i in {1..4}; do
    run_part $i "${PROMPT_FILES[$((i-1))]}" &
    PIDS+=($!)
    echo "Start Part $i (PID: ${PIDS[$((i-1))]})"
done

echo ""
echo "All processes started. PIDs: ${PIDS[@]}"
echo ""
echo "Monitoring progress:"
echo "  # View all logs"
echo "  tail -f logs/steering_part_*.log"
echo ""
echo "  # View individual logs"
echo "  tail -f logs/steering_part_1.log"
echo "  tail -f logs/steering_part_2.log" 
echo "  tail -f logs/steering_part_3.log"
echo "  tail -f logs/steering_part_4.log"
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
echo "🎉 All parallel experiments completed!"
echo ""

# Log file summary
echo "Log file summary:"
for i in {1..4}; do
    log_file="$WORKSPACE_DIR/logs/steering_part_${i}.log"
    if [[ -f "$log_file" ]]; then
        lines=$(wc -l < "$log_file")
        size=$(du -h "$log_file" | cut -f1)
        echo "  Part $i: $lines 行, $size"
    fi
done

echo ""
echo "Result file locations:"
echo "  $OUTPUT_ROOT/<timestamp>/composer=*/instrumental_*/steer_by_*/*/sample_*/generated_*.{abc,xml}"
echo ""
echo "View logs:"
echo "  less logs/steering_part_N.log"

#!/bin/bash
set -e

# ====== 基本路径 ======
WORKSPACE_DIR="/home/xunyijiang/projects/music/Continues"
EMBEDDING_PATH="/deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_12_composer.pth"
OUTPUT_ROOT="/deepfreeze/xunyijiang/projects/composerito/results/all_runs_steering"

# ====== 传“列表”给程序（空格分隔）======
STEERING_COMPOSERS='Bach Beethoven Chopin Debussy Haydn Liszt Mozart Rachmaninoff Ravel Schubert Schumann Scriabin'
STRENGTHS='0.2 0.5'
LAYER=4

# ====== 两张卡，每张跑两个 ======
GPU_MAP=(0 1 0 1)

# ====== prompts（4 个 job）======
PROMPT_FILES=(
  "composerito/utils/prompts/prompts_part1_simple.txt"
  "composerito/utils/prompts/prompts_part2_simple.txt"
  "composerito/utils/prompts/prompts_part3_simple.txt"
  "composerito/utils/prompts/prompts_part4_simple.txt"
)

mkdir -p "$WORKSPACE_DIR/logs"
cd "$WORKSPACE_DIR"

echo "GPUs map: part1->${GPU_MAP[0]}, part2->${GPU_MAP[1]}, part3->${GPU_MAP[2]}, part4->${GPU_MAP[3]}"
echo "Steering composers: $STEERING_COMPOSERS"
echo "Strengths: $STRENGTHS"
echo "Layer: $LAYER"
echo "Output root: $OUTPUT_ROOT"
echo ""

# 检查文件
for i in "${!PROMPT_FILES[@]}"; do
  f="${PROMPT_FILES[$i]}"
  [[ -f "$f" ]] || { echo "error: no file found $f"; exit 1; }
  echo "Part $((i+1)): $f ($(wc -l < "$f") prompts)"
done
echo ""

run_part() {
  local part_num="$1"
  local prompts_file="$2"
  local gpu_id="$3"
  local log_file="$WORKSPACE_DIR/logs/steering_part_${part_num}.log"

  echo "[Part $part_num][GPU:$gpu_id] -> $prompts_file"
  CUDA_VISIBLE_DEVICES="$gpu_id" python -m composerito.steer.steering_notagen_text \
    --prompts-path "$prompts_file" \
    --steering-composers $STEERING_COMPOSERS \
    --strengths $STRENGTHS \
    --use-mean \
    --embedding-path "$EMBEDDING_PATH" \
    --abc-protected \
    --layer "$LAYER" \
    --output-root "$OUTPUT_ROOT" \
    > "$log_file" 2>&1 &
  echo "  log: $log_file"
}

# 启动 4 个进程（仅按 part 分配 GPU，不对 composer/coef 做循环）
PIDS=()
for i in {1..4}; do
  run_part "$i" "${PROMPT_FILES[$((i-1))]}" "${GPU_MAP[$((i-1))]}"
  PIDS+=($!)
done

echo ""
echo "All processes started. PIDs: ${PIDS[*]}"
echo "Tail logs with: tail -f logs/steering_part_{1..4}.log"
echo ""

# 等待全部结束
for i in "${!PIDS[@]}"; do
  pid=${PIDS[$i]}
  part_num=$((i+1))
  echo "Waiting Part $part_num (PID: $pid)..."
  if wait "$pid"; then
    echo "✓ Part $part_num done"
  else
    echo "✗ Part $part_num failed"
  fi
done

echo ""
echo "🎉 All parallel experiments completed!"
echo "Results: $OUTPUT_ROOT/<timestamp>/composer=*/instrumental_*/steer_by_*/*/output.{abc,xml}"
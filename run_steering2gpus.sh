#!/bin/bash
set -euo pipefail
# 把临时目录和缓存指到 /deepfreeze
export TMPDIR=/deepfreeze/xunyijiang/tmp
export HF_HOME=/deepfreeze/xunyijiang/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export TORCH_HOME=/deepfreeze/xunyijiang/.cache/torch
mkdir -p "$TMPDIR" "$HF_HOME" "$TORCH_HOME"

########################################
# Config
########################################
# 三块 GPU 的 ID（按需修改）
GPU_IDS=(0 1 2)

WORKSPACE_DIR="/home/xunyijiang/projects/music/Continues"
EMBEDDING_PATH="/deepfreeze/xunyijiang/projects/composerito/embedding_composer/text_embeddings/text_notagen_12_composer.pth"
OUTPUT_ROOT="/deepfreeze/xunyijiang/projects/composerito/results/all_runs_steering"

# 文本 steering 配置
STEERING_COMPOSERS='Debussy' 'Haydn' 'Liszt' 'Mozart' 'Rachmaninoff' 'Ravel' 'Schubert' 'Schumann' 'Scriabin'
STRENGTHS='0.2' '0.5'
LAYER=4
USE_MEAN="--use-mean"
ABC_PROTECTED="--abc-protected"

# 四个分片的 prompts（每个作为一个并行作业）
PROMPT_FILES=(
  "composerito/utils/prompts/prompts_part1_simple.txt"
  "composerito/utils/prompts/prompts_part2_simple.txt"
  "composerito/utils/prompts/prompts_part3_simple.txt"
  "composerito/utils/prompts/prompts_part4_simple.txt"
)

########################################
# Prep
########################################
mkdir -p "$WORKSPACE_DIR/logs"
cd "$WORKSPACE_DIR"

echo "GPUs: ${GPU_IDS[*]}"
echo "Layer: $LAYER"
echo "Embedding: $EMBEDDING_PATH"
echo "Output root: $OUTPUT_ROOT"
echo "Composers: ${STEERING_COMPOSERS[*]}"
echo "Strengths: ${STRENGTHS[*]}"
echo ""

# Check files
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

########################################
# One job = one prompt part on one GPU
# Inside: iterate all composers × strengths (sequentially)
########################################
run_part() {
  local part_num="$1"
  local prompts_path="$2"
  local gpu_id="$3"

  local log_file="$WORKSPACE_DIR/logs/text_steer_part${part_num}.log"
  echo "[Part $part_num][GPU:$gpu_id] start -> $prompts_path"
  echo "[Part $part_num][GPU:$gpu_id] log: $log_file"

  {
    echo "==== Part $part_num | GPU $gpu_id | $(date '+%F %T') ===="
    echo "Prompts: $prompts_path"
    echo "Layer: $LAYER"
    echo "Embedding: $EMBEDDING_PATH"
    echo "Composers: ${STEERING_COMPOSERS[*]}"
    echo "Strengths: ${STRENGTHS[*]}"
    echo ""

    for composer in "${STEERING_COMPOSERS[@]}"; do
      for strength in "${STRENGTHS[@]}"; do
        echo "[Part $part_num][GPU:$gpu_id] >>> composer=${composer} strength=${strength}"
        CUDA_VISIBLE_DEVICES="$gpu_id" python -m composerito.steer.steering_notagen_text \
          --strengths "$strength" \
          --prompts-path "$prompts_path" \
          --steering-composer "$composer" \
          $USE_MEAN \
          --embedding-path "$EMBEDDING_PATH" \
          $ABC_PROTECTED \
          --layer "$LAYER" \
          --output-root "$OUTPUT_ROOT"
        echo "[Part $part_num][GPU:$gpu_id] <<< done composer=${composer} strength=${strength}"
        echo ""
      done
    done

    echo "==== Part $part_num | GPU $gpu_id DONE | $(date '+%F %T') ===="
  } >"$log_file" 2>&1

  echo "[Part $part_num][GPU:$gpu_id] finished"
}

export -f run_part
export WORKSPACE_DIR EMBEDDING_PATH OUTPUT_ROOT LAYER USE_MEAN ABC_PROTECTED
export STEERING_COMPOSERS STRENGTHS

########################################
# Dispatch: three GPUs (round-robin)
########################################
echo "Starting 4 parallel jobs (round-robin on 3 GPUs)..."
PIDS=()

for idx in "${!PROMPT_FILES[@]}"; do
  part_num=$((idx + 1))
  prompts_path="${PROMPT_FILES[$idx]}"
  # 轮转分配：idx % 3
  gpu_id="${GPU_IDS[$(( idx % ${#GPU_IDS[@]} ))]}"

  run_part "$part_num" "$prompts_path" "$gpu_id" &
  PIDS+=($!)
  echo "Launched Part $part_num on GPU $gpu_id (PID ${PIDS[-1]})"
done

echo ""
echo "All jobs launched. Tail logs with:"
echo "  tail -f logs/text_steer_part{1..4}.log"
echo ""

########################################
# Wait and summarize
########################################
echo "Waiting for jobs..."
for i in "${!PIDS[@]}"; do
  pid=${PIDS[$i]}
  part_num=$((i + 1))
  echo "Waiting Part $part_num (PID: $pid)..."
  if wait "$pid"; then
    echo "✓ Part $part_num succeeded"
  else
    echo "✗ Part $part_num failed"
  fi
done

echo ""
echo "🎉 All experiments completed!"
echo "Log summary:"
for i in {1..4}; do
  log_file="$WORKSPACE_DIR/logs/text_steer_part${i}.log"
  if [[ -f "$log_file" ]]; then
    lines=$(wc -l < "$log_file")
    size=$(du -h "$log_file" | cut -f1)
    echo "  Part $i: ${lines}行, ${size}, $log_file"
  fi
done

echo ""
echo "Results under:"
echo "  $OUTPUT_ROOT/<timestamp>/composer=*/instrumental_*/steer_by_*/*/output.{abc,xml}"
echo "Use: less logs/text_steer_partN.log"

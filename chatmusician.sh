#!/bin/bash
set -e

# ====== 基本路径 ======
WORKSPACE_DIR="/home/xunyijiang/projects/music/Continues"
VECTORS_PATH="/home/xunyijiang/projects/music/Continues/composerito/data/composer_vectors_by_layer.pt"
MODEL_PATH="/deepfreeze/xunyijiang/models/ChatMusician"
OUTPUT_ROOT="/deepfreeze/xunyijiang/projects/composerito/results/chatmusician_steering"

# ====== 传"列表"给程序（空格分隔）======
STEERING_COMPOSERS='Bach Beethoven Chopin Debussy Haydn Liszt Mozart Rachmaninoff Ravel Schubert Schumann Scriabin'
TARGET_COMPOSERS='Bach Beethoven Chopin Mozart'  # 目标作曲家列表
ALPHAS='0.2 0.5 0.8'
STRENGTHS='0.5 1.0'
LAYER=20
MAX_NEW_TOKENS=2048

# ====== 两张卡，循环使用 ======
GPUS=(0 1)

# ====== 基础 prompts 模板 ======
PROMPT_TEMPLATES=(
  "Human: Provide a musical piece that draws inspiration from Bach's compositions. </s> Assistant:"
  "Human: Provide a musical piece that draws inspiration from Beethoven's compositions. </s> Assistant:"
  "Human: Provide a musical piece that draws inspiration from Chopin's compositions. </s> Assistant:"
  "Human: Provide a musical piece that draws inspiration from Mozart's compositions. </s> Assistant:"
)

mkdir -p "$WORKSPACE_DIR/logs"
cd "$WORKSPACE_DIR"

echo "GPUs available: ${GPUS[*]}"
echo "Steering composers: $STEERING_COMPOSERS"
echo "Target composers: $TARGET_COMPOSERS"
echo "Alphas: $ALPHAS"
echo "Strengths: $STRENGTHS"
echo "Layer: $LAYER"
echo "Max new tokens: $MAX_NEW_TOKENS"
echo "Output root: $OUTPUT_ROOT"
echo ""

# 计算总的作业数
STEERING_ARRAY=($STEERING_COMPOSERS)
TARGET_ARRAY=($TARGET_COMPOSERS)
ALPHA_ARRAY=($ALPHAS)
STRENGTH_ARRAY=($STRENGTHS)

TOTAL_JOBS=$((${#STEERING_ARRAY[@]} * ${#TARGET_ARRAY[@]} * ${#ALPHA_ARRAY[@]} * ${#STRENGTH_ARRAY[@]}))
echo "Total jobs to run: $TOTAL_JOBS"
echo ""

run_chatmusician_job() {
  local steering_composer="$1"
  local target_composer="$2"
  local alpha="$3"
  local strength="$4"
  local gpu_id="$5"
  local job_id="$6"
  
  # 构建对应的prompt
  local prompt=""
  case "$target_composer" in
    "Bach")     prompt="${PROMPT_TEMPLATES[0]}" ;;
    "Beethoven") prompt="${PROMPT_TEMPLATES[1]}" ;;
    "Chopin")   prompt="${PROMPT_TEMPLATES[2]}" ;;
    "Mozart")   prompt="${PROMPT_TEMPLATES[3]}" ;;
    *)          prompt="Human: Provide a musical piece that draws inspiration from ${target_composer}'s compositions. </s> Assistant:" ;;
  esac
  
  local log_file="$WORKSPACE_DIR/logs/chatmusician_${job_id}_${target_composer}_steer_${steering_composer}_L${LAYER}_a${alpha}_s${strength}.log"
  
  echo "[Job $job_id][GPU:$gpu_id] Target:$target_composer, Steer:$steering_composer, α=$alpha, s=$strength"
  
  CUDA_VISIBLE_DEVICES="$gpu_id" python -m composerito.steer.chatmusician_steer_text \
    --model "$MODEL_PATH" \
    --vectors "$VECTORS_PATH" \
    --layer "$LAYER" \
    --composer "$steering_composer" \
    --target-composer "$target_composer" \
    --alpha "$alpha" \
    --strength "$strength" \
    --max-new "$MAX_NEW_TOKENS" \
    --prompt "$prompt" \
    --save-dir "$OUTPUT_ROOT" \
    > "$log_file" 2>&1 &
    
  echo "  log: $log_file"
  return $!
}

# 启动所有作业
PIDS=()
job_counter=1
gpu_counter=0

for target_composer in $TARGET_COMPOSERS; do
  for steering_composer in $STEERING_COMPOSERS; do
    # 跳过自己对自己的steering（可选）
    # if [[ "$target_composer" == "$steering_composer" ]]; then
    #   continue
    # fi
    
    for alpha in $ALPHAS; do
      for strength in $STRENGTHS; do
        # 选择GPU
        gpu_id=${GPUS[$gpu_counter]}
        gpu_counter=$(((gpu_counter + 1) % ${#GPUS[@]}))
        
        # 启动作业
        run_chatmusician_job "$steering_composer" "$target_composer" "$alpha" "$strength" "$gpu_id" "$job_counter"
        PIDS+=($!)
        
        job_counter=$((job_counter + 1))
        
        # 控制并发数量，避免GPU过载
        if (( ${#PIDS[@]} >= 4 )); then
          echo "Waiting for some jobs to complete before starting more..."
          # 等待最早的几个作业完成
          wait ${PIDS[0]}
          PIDS=("${PIDS[@]:1}")  # 移除第一个PID
        fi
        
        # 添加小延迟避免同时启动过多进程
        sleep 2
      done
    done
  done
done

echo ""
echo "All jobs started. Total PIDs: ${#PIDS[@]}"
echo "Monitor logs with: tail -f logs/chatmusician_*.log"
echo ""

# 等待所有作业完成
job_num=1
for pid in "${PIDS[@]}"; do
  echo "Waiting for job $job_num (PID: $pid)..."
  if wait "$pid"; then
    echo "✓ Job $job_num completed successfully"
  else
    echo "✗ Job $job_num failed"
  fi
  job_num=$((job_num + 1))
done

echo ""
echo "🎉 All ChatMusician steering experiments completed!"
echo "Results structure:"
echo "  $OUTPUT_ROOT/<timestamp>/composer=<target>/steer_by_<steering>/<coef>/generated.{abc,xml}"
echo ""
echo "Summary:"
echo "  - Target composers: ${#TARGET_ARRAY[@]}"
echo "  - Steering composers: ${#STEERING_ARRAY[@]}"
echo "  - Alpha values: ${#ALPHA_ARRAY[@]}"  
echo "  - Strength values: ${#STRENGTH_ARRAY[@]}"
echo "  - Total experiments: $TOTAL_JOBS"

composerito.steer.chatmusician_steer_text  \
--model /deepfreeze/xunyijiang/models/ChatMusician  \
--vectors composerito/data/composer_vectors_by_layer.pt  \
--layer 29  \
--steering-composers Bach Beethoven Chopin Debussy Haydn Liszt Mozart Rachmaninoff Ravel Schubert Schumann Scriabin  \
--alpha 0.1 0.2 0.5 \
--strength 1.0 \
--max-new 1024 \
--prompts-path /home/xunyijiang/projects/music/Continues/composerito/utils/prompts/ChatMusicianPromp1.txt \
--output-root /deepfreeze/xunyijiang/projects/composerito/results/chatmusician_steering
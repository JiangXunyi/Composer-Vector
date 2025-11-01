#!/usr/bin/env bash
set -euo pipefail

# ===== 基本配置（按需修改）=====
PYTHON="/home/xunyijiang/miniconda3/envs/yue/bin/python"
EMBEDDING_PATH="/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v4_prompt_context/notagen/vector_analysis/vectors_by_layer.pt"
BASE_OUT="/deepfreeze/xunyijiang/projects/composerito/results1026/combo_steering_notagen"
LAYER=19
STRENGTHS=(0.1 0.3 0.5 0.8)
SAMPLES_PER_GROUP=10

# 同一块 GPU（如果想改卡号，改这里）
CUDA_DEV=0

# 为了减少多进程争抢（可选）
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# ===== 四个 prompt 文件（按你的实际路径）=====
PROMPTS_DIR="/home/xunyijiang/projects/music/Continues/composerito/utils/prompts"
PROMPTS=(
  "${PROMPTS_DIR}/prompts_part1_simple.txt"
  "${PROMPTS_DIR}/prompts_part2_simple.txt"
  "${PROMPTS_DIR}/prompts_part3_simple.txt"
  "${PROMPTS_DIR}/prompts_part4_simple.txt"
)

# ===== 目标作曲家集合 & 权重（四组进程共用同一套 combos）=====
TARGETS=(Mozart Debussy Rachmaninoff)
W_LIST=(0.1 0.3 0.5 0.7 0.9)

# ===== 统一的时间戳输出根目录 =====
TS="$(date +%Y-%m-%d_%H-%M-%S)"
OUT_ROOT="${BASE_OUT}/${TS}"
mkdir -p "${OUT_ROOT}"

# ===== 生成一次全量 combos（30 个）=====
COMBOS=()
for P in "${TARGETS[@]}"; do
  for T in "${TARGETS[@]}"; do
    [[ "$P" == "$T" ]] && continue
    for w in "${W_LIST[@]}"; do
      # 计算 1-w，保留一位小数
      wT="$(
        python - <<PY
w=${w}
print(f"{1.0 - w:.1f}")
PY
      )"
      COMBOS+=("${P}:${w}+${T}:${wT}")
    done
  done
done
echo "==> combos 总数: ${#COMBOS[@]}（应为 30）"

# 小工具：把数组展开为参数列表
args_join() { printf "%s " "$@"; }

# ===== 启动 4 个并行进程，每个用不同 prompt，落在同一时间戳目录下 =====
pids=()
for i in "${!PROMPTS[@]}"; do
  prompts_path="${PROMPTS[$i]}"
  sub_out="${OUT_ROOT}/run$((i+1))"

  mkdir -p "${sub_out}"
  log_file="${sub_out}/steer_combo.log"

  echo "----> run$((i+1)): $(basename "${prompts_path}") -> ${sub_out}"
  CUDA_VISIBLE_DEVICES="${CUDA_DEV}" \
  "${PYTHON}" -m composerito.steer.steer_combo \
    --prompts-path "${prompts_path}" \
    --steering-combos $(args_join "${COMBOS[@]}") \
    --strengths      $(args_join "${STRENGTHS[@]}") \
    --embedding-path "${EMBEDDING_PATH}" \
    --abc-protected \
    --output-root "${sub_out}" \
    --layer "${LAYER}" \
    --samples-per-group "${SAMPLES_PER_GROUP}" \
    --use-cache \
    > "${log_file}" 2>&1 &

  pids+=($!)
done

# 等待全部完成
for pid in "${pids[@]}"; do
  wait "$pid"
done

echo "✅ All done. Outputs under: ${OUT_ROOT}"

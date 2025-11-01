#!/usr/bin/env bash
set -euo pipefail

# ===== Configuration =====
PYTHON="/home/xunyijiang/miniconda3/envs/yue/bin/python"
MODEL_PATH="/deepfreeze/xunyijiang/models/ChatMusician"
VECTORS_PATH="/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v4_prompt_context/chatmusician/vector_analysis_500/vectors_by_layer.pt"
BASE_OUT="/deepfreeze/xunyijiang/projects/composerito/results1026/combo_steering_chatmusician"
LAYER=29  # ChatMusician uses layer 2
ALPHAS=(0.1 0.3 0.5 0.8)
SAMPLES_PER_GROUP=10

# GPU device
CUDA_DEV=1

# Environment
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# ===== Prompt files =====
PROMPTS_DIR="/home/xunyijiang/projects/music/Continues/composerito/utils/prompts"

PROMPTS=(
  "${PROMPTS_DIR}/ChatMusicianPrompt1.txt"
  "${PROMPTS_DIR}/ChatMusicianPrompt2.txt"
)

# ===== Target composers & weights =====
TARGETS=(Mozart Debussy Rachmaninoff)
W_LIST=(0.1 0.3 0.5 0.7 0.9)

# ===== Unified timestamp =====
TS="$(date +%Y-%m-%d_%H-%M-%S)"
OUT_ROOT="${BASE_OUT}/${TS}"
mkdir -p "${OUT_ROOT}"

# ===== Generate all combos (30 total) =====
COMBOS=()
for P in "${TARGETS[@]}"; do
  for T in "${TARGETS[@]}"; do
    [[ "$P" == "$T" ]] && continue
    for w in "${W_LIST[@]}"; do
      wT="$(python - <<PY
w=${w}
print(f"{1.0 - w:.1f}")
PY
      )"
      COMBOS+=("${P}:${w}+${T}:${wT}")
    done
  done
done
echo "==> Total combos: ${#COMBOS[@]} (expected 30)"

# Helper function
args_join() { printf "%s " "$@"; }

# ===== Run parallel processes (one per prompt file) =====
pids=()
for i in "${!PROMPTS[@]}"; do
  prompts_path="${PROMPTS[$i]}"
  sub_out="${OUT_ROOT}/run$((i+1))"
  mkdir -p "${sub_out}"
  log_file="${sub_out}/chatmusician_combo.log"

  echo "----> run$((i+1)): $(basename "${prompts_path}") -> ${sub_out}"
  
  CUDA_VISIBLE_DEVICES="${CUDA_DEV}" \
  "${PYTHON}" -m composerito.steer.chatmusician_steer_combo \
    --model "${MODEL_PATH}" \
    --vectors "${VECTORS_PATH}" \
    --layer "${LAYER}" \
    --prompts-path "${prompts_path}" \
    --output-root "${sub_out}" \
    --steering-combos $(args_join "${COMBOS[@]}") \
    --alphas $(args_join "${ALPHAS[@]}") \
    --samples-per-group "${SAMPLES_PER_GROUP}" \
    > "${log_file}" 2>&1 &

  pids+=($!)
done

# Wait for all processes
for pid in "${pids[@]}"; do
  wait "$pid"
done

echo "✅ All done. Outputs under: ${OUT_ROOT}"

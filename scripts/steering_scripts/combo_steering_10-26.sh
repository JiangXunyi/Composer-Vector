#!/usr/bin/env bash
set -euo pipefail

# ===== Basic Paths =====
PYTHON="your_python_executable"  # e.g., /home/user/miniconda3/envs/your_env/bin/python
EMBEDDING_PATH="your_embedding_path"
BASE_OUT="your_output_root"
LAYER=19
STRENGTHS=(0.1 0.3 0.5 0.8)
SAMPLES_PER_GROUP=10

CUDA_DEV=0

export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

PROMPTS_DIR="your_path/utils/prompts"
PROMPTS=(
  "${PROMPTS_DIR}/prompts_part1_simple.txt"
  "${PROMPTS_DIR}/prompts_part2_simple.txt"
  "${PROMPTS_DIR}/prompts_part3_simple.txt"
  "${PROMPTS_DIR}/prompts_part4_simple.txt"
)


TARGETS=(Mozart Debussy Rachmaninoff)
W_LIST=(0.1 0.3 0.5 0.7 0.9)

TS="$(date +%Y-%m-%d_%H-%M-%S)"
OUT_ROOT="${BASE_OUT}/${TS}"
mkdir -p "${OUT_ROOT}"

COMBOS=()
for P in "${TARGETS[@]}"; do
  for T in "${TARGETS[@]}"; do
    [[ "$P" == "$T" ]] && continue
    for w in "${W_LIST[@]}"; do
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

args_join() { printf "%s " "$@"; }

pids=()
for i in "${!PROMPTS[@]}"; do
  prompts_path="${PROMPTS[$i]}"
  sub_out="${OUT_ROOT}/run$((i+1))"

  mkdir -p "${sub_out}"
  log_file="${sub_out}/steer_combo.log"

  echo "----> run$((i+1)): $(basename "${prompts_path}") -> ${sub_out}"
  CUDA_VISIBLE_DEVICES="${CUDA_DEV}" \
  "${PYTHON}" -m composervector.steer.steer_combo \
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

for pid in "${pids[@]}"; do
  wait "$pid"
done

echo "✅ All done. Outputs under: ${OUT_ROOT}"

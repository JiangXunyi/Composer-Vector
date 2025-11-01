#!/bin/bash
# 分批运行 ChatMusician 分析以避免 OOM
# 将 32 层分成多个批次处理

MODEL_PATH="/deepfreeze/xunyijiang/models/ChatMusician"
PROMPTS_PATH="/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v4_prompt_context/combined_prompts_chatmusician_asap.json"
OUT_DIR="/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v4_prompt_context/chatmusician/vector_analysis_500"

# 创建输出目录
mkdir -p "$OUT_DIR"

echo "=== ChatMusician Layer Analysis - Batch Mode ==="
echo "Model: $MODEL_PATH"
echo "Output: $OUT_DIR"
echo ""

# 批次 1: 层 0-7
echo "Processing Batch 1: Layers 0-7..."
CUDA_VISIBLE_DEVICES=2 python -m composerito.steer.embeddings.get_embeddings_chatmusician \
    --model "$MODEL_PATH" \
    --composer-prompts "$PROMPTS_PATH" \
    --layers 0 1 2 3 4 5 6 7 \
    --max-prompts-per-class 100 \
    --max-length 2048 \
    --out-dir "${OUT_DIR}/batch1"

# 批次 2: 层 8-15
echo "Processing Batch 2: Layers 8-15..."
CUDA_VISIBLE_DEVICES=2 python -m composerito.steer.embeddings.get_embeddings_chatmusician \
    --model "$MODEL_PATH" \
    --composer-prompts "$PROMPTS_PATH" \
    --layers 8 9 10 11 12 13 14 15 \
    --max-prompts-per-class 100 \
    --max-length 2048 \
    --out-dir "${OUT_DIR}/batch2"

# 批次 3: 层 16-23
echo "Processing Batch 3: Layers 16-23..."
CUDA_VISIBLE_DEVICES=2 python -m composerito.steer.embeddings.get_embeddings_chatmusician \
    --model "$MODEL_PATH" \
    --composer-prompts "$PROMPTS_PATH" \
    --layers 16 17 18 19 20 21 22 23 \
    --max-prompts-per-class 100 \
    --max-length 2048 \
    --out-dir "${OUT_DIR}/batch3"

# 批次 4: 层 24-31
echo "Processing Batch 4: Layers 24-31..."
CUDA_VISIBLE_DEVICES=2 python -m composerito.steer.embeddings.get_embeddings_chatmusician \
    --model "$MODEL_PATH" \
    --composer-prompts "$PROMPTS_PATH" \
    --layers 24 25 26 27 28 29 30 31 \
    --max-prompts-per-class 100 \
    --max-length 2048 \
    --out-dir "${OUT_DIR}/batch4"

# 合并结果
echo ""
echo "=== Merging Results ==="
python -m composerito.steer.embeddings.merge_batch_results \
    --batch-dirs "${OUT_DIR}/batch1" "${OUT_DIR}/batch2" "${OUT_DIR}/batch3" "${OUT_DIR}/batch4" \
    --out-dir "$OUT_DIR"

echo ""
echo "=== All Done! ==="
echo "Results saved to: $OUT_DIR"

#!/bin/bash

MODEL_PATH="./ChatMusician"
PROMPTS_PATH="./combined_prompts_chatmusician_asap.json"
OUT_DIR="./chatmusician/vector_analysis_500"
mkdir -p "$OUT_DIR"

echo "=== ChatMusician Layer Analysis - Batch Mode ==="
echo "Model: $MODEL_PATH"
echo "Output: $OUT_DIR"
echo ""

# batch 1: Layers 0-7
echo "Processing Batch 1: Layers 0-7..."
CUDA_VISIBLE_DEVICES=2 python -m composervector.steer.embeddings.get_embeddings_chatmusician \
    --model "$MODEL_PATH" \
    --composer-prompts "$PROMPTS_PATH" \
    --layers 0 1 2 3 4 5 6 7 \
    --max-prompts-per-class 100 \
    --max-length 2048 \
    --out-dir "${OUT_DIR}/batch1"

# batch 2: Layers 8-15
echo "Processing Batch 2: Layers 8-15..."
CUDA_VISIBLE_DEVICES=2 python -m composervector.steer.embeddings.get_embeddings_chatmusician \
    --model "$MODEL_PATH" \
    --composer-prompts "$PROMPTS_PATH" \
    --layers 8 9 10 11 12 13 14 15 \
    --max-prompts-per-class 100 \
    --max-length 2048 \
    --out-dir "${OUT_DIR}/batch2"

# batch 3: Layers 16-23
echo "Processing Batch 3: Layers 16-23..."
CUDA_VISIBLE_DEVICES=2 python -m composervector.steer.embeddings.get_embeddings_chatmusician \
    --model "$MODEL_PATH" \
    --composer-prompts "$PROMPTS_PATH" \
    --layers 16 17 18 19 20 21 22 23 \
    --max-prompts-per-class 100 \
    --max-length 2048 \
    --out-dir "${OUT_DIR}/batch3"

# batch 4: Layers 24-31
echo "Processing Batch 4: Layers 24-31..."
CUDA_VISIBLE_DEVICES=2 python -m composervector.steer.embeddings.get_embeddings_chatmusician \
    --model "$MODEL_PATH" \
    --composer-prompts "$PROMPTS_PATH" \
    --layers 24 25 26 27 28 29 30 31 \
    --max-prompts-per-class 100 \
    --max-length 2048 \
    --out-dir "${OUT_DIR}/batch4"

# merge results
echo ""
echo "=== Merging Results ==="
python -m composervector.steer.embeddings.merge_batch_results \
    --batch-dirs "${OUT_DIR}/batch1" "${OUT_DIR}/batch2" "${OUT_DIR}/batch3" "${OUT_DIR}/batch4" \
    --out-dir "$OUT_DIR"

echo ""
echo "=== All Done! ==="
echo "Results saved to: $OUT_DIR"

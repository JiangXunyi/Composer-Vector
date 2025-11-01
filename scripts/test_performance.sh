#!/bin/bash
# Performance comparison script for ChatMusician steering

set -e

# Configuration
VECTORS_PATH="/deepfreeze/xunyijiang/projects/composerito/embedding_composer/v3_prompt_context/chatmusician/vector_analysis_500/individual_vectors_by_layer.pt"
LAYER=19
COMPOSERS=("Bach" "Mozart")
ALPHAS=(0.2 0.5)
SAMPLES_PER_GROUP=1
MAX_NEW=256  # Reduced for faster testing
TEST_PROMPTS=3
OUTPUT_DIR="/tmp/chatmusician_performance_test"

echo "🔬 ChatMusician Performance Comparison Test"
echo "============================================"
echo "Vectors: $VECTORS_PATH"
echo "Layer: $LAYER"
echo "Composers: ${COMPOSERS[@]}"
echo "Alphas: ${ALPHAS[@]}"
echo "Samples per group: $SAMPLES_PER_GROUP"
echo "Max tokens: $MAX_NEW"
echo "Test prompts: $TEST_PROMPTS"
echo "Output: $OUTPUT_DIR"
echo ""

# Check if vLLM is available
if python -c "import vllm" 2>/dev/null; then
    echo "✅ vLLM is available"
    VLLM_AVAILABLE=true
else
    echo "❌ vLLM not available. Install with: pip install vllm"
    VLLM_AVAILABLE=false
fi

# Prepare arguments
ALPHA_ARGS=""
for alpha in "${ALPHAS[@]}"; do
    ALPHA_ARGS="$ALPHA_ARGS --alpha $alpha"
done

COMPOSER_ARGS=""
for composer in "${COMPOSERS[@]}"; do
    COMPOSER_ARGS="$COMPOSER_ARGS $composer"
done

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "Starting benchmark tests..."
echo ""

# Test 1: Quick validation run (1 sample)
echo "🧪 Test 1: Quick Validation (1 sample each method)"
echo "================================================="

python -m composerito.utils.benchmark_performance \
    --vectors "$VECTORS_PATH" \
    --layer $LAYER \
    --steering-composers $COMPOSER_ARGS \
    $ALPHA_ARGS \
    --samples-per-group 1 \
    --max-new 128 \
    --test-prompts 1 \
    --output-dir "$OUTPUT_DIR/quick_test" \
    --run-standard \
    $([ "$VLLM_AVAILABLE" = true ] && echo "--run-vllm --batch-size 8")

echo ""
echo "✅ Quick validation completed!"
echo ""

if [ "$VLLM_AVAILABLE" = true ]; then
    # Test 2: Full comparison
    echo "🚀 Test 2: Full Performance Comparison"
    echo "======================================"
    
    python -m composerito.utils.benchmark_performance \
        --vectors "$VECTORS_PATH" \
        --layer $LAYER \
        --steering-composers $COMPOSER_ARGS \
        $ALPHA_ARGS \
        --samples-per-group $SAMPLES_PER_GROUP \
        --max-new $MAX_NEW \
        --test-prompts $TEST_PROMPTS \
        --output-dir "$OUTPUT_DIR/full_comparison" \
        --run-standard \
        --run-vllm \
        --batch-size 16

    echo ""
    echo "🎯 Full comparison completed!"
    echo ""

    # Test 3: Batch size scaling
    echo "📈 Test 3: Batch Size Scaling Analysis"
    echo "====================================="
    
    for batch_size in 8 16 32; do
        echo "Testing batch size: $batch_size"
        
        python -m composerito.utils.benchmark_performance \
            --vectors "$VECTORS_PATH" \
            --layer $LAYER \
            --steering-composers $COMPOSER_ARGS \
            $ALPHA_ARGS \
            --samples-per-group 1 \
            --max-new 256 \
            --test-prompts 2 \
            --output-dir "$OUTPUT_DIR/batch_scaling/batch_$batch_size" \
            --run-vllm \
            --batch-size $batch_size
    done
    
    echo ""
    echo "📊 Batch scaling analysis completed!"
fi

echo ""
echo "🎉 All tests completed!"
echo ""
echo "Results saved to: $OUTPUT_DIR"
echo ""
echo "📋 Summary of available results:"
find "$OUTPUT_DIR" -name "benchmark_report.md" | while read -r report; do
    echo "  - $report"
done
echo ""
echo "📈 Performance plots:"
find "$OUTPUT_DIR" -name "performance_comparison.png" | while read -r plot; do
    echo "  - $plot"
done
echo ""
echo "💡 To analyze results:"
echo "  1. Check the markdown reports for detailed metrics"
echo "  2. View the PNG plots for visual comparison"
echo "  3. Examine JSON files for raw data"
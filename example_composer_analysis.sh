#!/bin/bash
# example_usage.sh
# Example usage of the composer similarity analysis with coefficient filtering

echo "Composer Similarity Analysis - Example Usage"
echo "============================================"

# Example 1: Analyze all coefficients for all default composers
echo "Example 1: Analyze all coefficients"
echo "python composerito/utils/analyze_composer_similarity.py \\"
echo "  --run_dir /path/to/your/run_directory \\"
echo "  --target_instrument Keyboard \\"
echo "  --device auto"
echo

# Example 2: Analyze only specific coefficients
echo "Example 2: Analyze only specific coefficients (0.5, 1.0, 1.5)"
echo "python composerito/utils/analyze_composer_similarity.py \\"
echo "  --run_dir /path/to/your/run_directory \\"
echo "  --target_coefficients 0.5 1.0 1.5 \\"
echo "  --target_instrument Keyboard \\"
echo "  --device auto"
echo

# Example 3: Analyze specific composers with specific coefficients
echo "Example 3: Analyze specific composers with specific coefficients"
echo "python composerito/utils/analyze_composer_similarity.py \\"
echo "  --run_dir /path/to/your/run_directory \\"
echo "  --target_composers Bach Mozart Beethoven \\"
echo "  --target_coefficients 1.0 2.0 \\"
echo "  --target_instrument Keyboard \\"
echo "  --device cuda"
echo

# Example 4: Different instrument
echo "Example 4: Analyze for different instrument"
echo "python composerito/utils/analyze_composer_similarity.py \\"
echo "  --run_dir /path/to/your/run_directory \\"
echo "  --target_instrument Orchestra \\"
echo "  --target_coefficients 0.8 1.2 \\"
echo "  --device auto"
echo

echo "Note: Replace '/path/to/your/run_directory' with the actual path to your experimental results."

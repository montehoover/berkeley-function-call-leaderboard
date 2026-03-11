#!/bin/bash
# Minimal BFCL test: 3 categories (2 single-turn, 1 multi-turn), using gpt-5-nano

set -e

# Create the run-ids JSON file
cat > test_case_ids_to_generate.json << 'EOF'
{
    "simple_python": ["simple_python_0", "simple_python_1"],
    "parallel": ["parallel_0", "parallel_1"],
    "multi_turn_base": ["multi_turn_base_0", "multi_turn_base_1"]
}
EOF

echo "Created test_case_ids_to_generate.json"
echo "Running bfcl generate..."

bfcl generate --model gpt-5-mini-2025-08-07-FC --run-ids --num-threads 1

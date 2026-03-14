#!/bin/bash
# Quick progress checker for build and test

LOG_FILE="/workspace/OOD-ANNS/Ours/data/motivation_test/build_and_test.log"
EASY_INDEX="/workspace/OOD-ANNS/Ours/data/motivation_test/easy_query_base.index"
HARD_INDEX="/workspace/OOD-ANNS/Ours/data/motivation_test/hard_query_base.index"
EASY_RESULT="/workspace/OOD-ANNS/Ours/data/motivation_test/easy_query_test_results.csv"
HARD_RESULT="/workspace/OOD-ANNS/Ours/data/motivation_test/hard_query_test_results.csv"

echo "=== Progress Check ==="
echo ""

# Check if processes are running
if pgrep -f "test_motivation_build_index" > /dev/null; then
    echo "✓ Build process is running"
else
    echo "✗ Build process not running"
fi

if pgrep -f "test_motivation_test_index" > /dev/null; then
    echo "✓ Test process is running"
else
    echo "✗ Test process not running"
fi

echo ""

# Check file status
if [ -f "$EASY_INDEX" ]; then
    SIZE=$(du -h "$EASY_INDEX" | cut -f1)
    echo "✓ Easy index exists: $SIZE"
else
    echo "✗ Easy index not created yet"
fi

if [ -f "$HARD_INDEX" ]; then
    SIZE=$(du -h "$HARD_INDEX" | cut -f1)
    echo "✓ Hard index exists: $SIZE"
else
    echo "✗ Hard index not created yet"
fi

if [ -f "$EASY_RESULT" ]; then
    LINES=$(wc -l < "$EASY_RESULT")
    echo "✓ Easy results: $LINES lines"
else
    echo "✗ Easy results not ready"
fi

if [ -f "$HARD_RESULT" ]; then
    LINES=$(wc -l < "$HARD_RESULT")
    echo "✓ Hard results: $LINES lines"
else
    echo "✗ Hard results not ready"
fi

echo ""
echo "=== Recent Log (last 10 lines) ==="
if [ -f "$LOG_FILE" ]; then
    tail -10 "$LOG_FILE"
else
    echo "Log file not found"
fi


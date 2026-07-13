#!/usr/bin/env bash
# Q4 一键运行：性能预测 + 校准 + 外推
set -euo pipefail
cd "$(dirname "$0")"

echo "=========================================="
echo "Q4: Projection - 性能预测与校准"
echo "=========================================="

# 1. 目标大模型预测 (未校准)
echo ""
echo "[1/3] Qwen3-32B on H20 性能预测 (SLO: 4K输入/3s TTFT, 100ms TPOT):"
python projection.py --model Qwen3-32B --gpu H20 \
    --input-len 4096 --output-len 256 --ttft-slo 3.0 --tpot-slo 0.1

# 2. DeepSeek-V3 预测
echo ""
echo "[2/3] DeepSeek-V3 on H20 性能预测:"
python projection.py --model DeepSeek-V3 --gpu H20 \
    --input-len 4096 --output-len 256 --ttft-slo 3.0 --tpot-slo 0.1

# 3. 用实测数据校准并外推
echo ""
echo "[3/3] 预测-实测校准 + 外推:"
echo "  (使用 Q2/Q3 实测数据；如无实测则用示例值)"
MEASURED_TTFT="${MEASURED_TTFT:-150}"
MEASURED_TPOT="${MEASURED_TPOT:-35}"
python calibrate.py \
    --measured-ttft-ms "$MEASURED_TTFT" \
    --measured-tpot-ms "$MEASURED_TPOT" \
    --input-len 128 --model Qwen2.5-7B --gpu RTX3090

echo ""
echo "Q4 完成!"

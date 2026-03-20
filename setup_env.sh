#!/bin/bash
# setup_env.sh - 设置 score_sde 运行环境变量
# 每次运行训练/评估前 source 此脚本: source setup_env.sh

export TF_ENABLE_ONEDNN_OPTS=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 禁用 TensorFlow GPU（仅用 JAX 使用 GPU）
export TF_FORCE_GPU_ALLOW_GROWTH=true

# 项目根目录
export SCORE_SDE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/score_sde" && pwd)"
export PYTHONPATH="$(dirname "${BASH_SOURCE[0]}"):${SCORE_SDE_DIR}:${PYTHONPATH}"

echo "[setup_env] Environment configured."
echo "  SCORE_SDE_DIR=${SCORE_SDE_DIR}"
echo "  PYTHONPATH includes compat_patch and score_sde"
